"""Fan-out orchestration: many small subagents → one targeted PR review.

The orchestrator does all the deterministic, context-free work (fetch via gh,
parse the diff, chunk it, validate findings, post via gh) and uses the LLM only
inside narrow subagents. Each (dimension × file-group) is one subagent with its
own fresh context, so nothing ever accumulates a large window.
"""

from __future__ import annotations

import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

from . import github
from .diff import FileDiff, is_code_file
from .findings import Finding, Note, coerce_notes, validate_and_dedupe
from .llmconfig import LLMConfig
from .manifest import (
    build_change_manifest,
    has_altitude_signal,
    has_cross_file_signal,
    render_manifest,
    render_pr_summary,
)
from .reviewers import (
    ALTITUDE,
    COMBINED,
    DIMENSIONS,
    INTEGRATION,
    Dimension,
    build_altitude_message,
    build_combined_task_message,
    build_integration_message,
)
from .subagent import run_subagent
from .ui import _DONE_STATES, StatusBoard, TallyApp, console, extract_step_record, live


@dataclass
class Chunk:
    files: list[FileDiff]
    annotated: str
    scope: str  # human label, e.g. "src/foo.py" or "3 files"

    @property
    def default_path(self) -> str | None:
        return self.files[0].path if len(self.files) == 1 else None


def build_chunks(file_diffs: list[FileDiff], char_budget: int = 9000, skip_docs: bool = True) -> list[Chunk]:
    """Group reviewable files so each subagent sees a small, bounded diff.

    Large files become their own chunk; small files are batched together up to
    ``char_budget`` so we don't spawn a subagent per trivial change. With
    ``skip_docs`` (the default), prose/lock files are dropped — the code-bug
    dimensions have nothing to do there and reviewing them only starves the
    local model with low-value calls.
    """
    reviewable = [fd for fd in file_diffs if fd.is_reviewable]
    if skip_docs:
        reviewable = [fd for fd in reviewable if is_code_file(fd.path)]
    chunks: list[Chunk] = []
    cur: list[FileDiff] = []
    cur_text: list[str] = []
    cur_len = 0

    def flush() -> None:
        nonlocal cur, cur_text, cur_len
        if not cur:
            return
        scope = cur[0].path if len(cur) == 1 else f"{len(cur)} files"
        chunks.append(Chunk(files=cur, annotated="\n".join(cur_text), scope=scope))
        cur, cur_text, cur_len = [], [], 0

    for fd in reviewable:
        block = f"### {fd.path}\n{fd.annotated()}"
        if cur and cur_len + len(block) > char_budget:
            flush()
        cur.append(fd)
        cur_text.append(block)
        cur_len += len(block)
        if cur_len > char_budget:  # a single big file: ship it alone
            flush()
    flush()
    return chunks


@dataclass
class ReviewConfig:
    llm: LLMConfig
    dimensions: list[Dimension] = field(default_factory=lambda: list(DIMENSIONS))
    # Peak number of subagents (hence in-flight completions) hitting the local
    # server at once; the rest queue in the thread pool. Kept low on purpose: a
    # single local model mostly serializes requests, so over-subscribing it just
    # time-slices every request, blows past the per-call timeout, and triggers
    # retries that pile on more load. Prefer slower-but-precise over starving it.
    concurrency: int = 2
    max_iterations: int = 20
    use_terminal: bool = False
    max_comments: int = 50
    min_severity: str | None = None
    dry_run: bool = False
    # One extra subagent that checks whether changes across files fit together
    # (renamed/removed symbols still used, signature changes callers missed). It
    # shares the same concurrency cap, so it's queued like any other subagent.
    integration: bool = True
    # One extra subagent that judges the change's overall shape/coherence from a
    # computed PR summary (does the structure make sense as a whole). Off by
    # default: it's the highest-variance pass for a small local model, and its
    # findings land in the review summary body rather than as inline comments.
    altitude: bool = False
    # Extra attempts for a subagent that produced no usable answer (dropped the
    # protocol, or a transient error) — each retry is a fresh context at a higher
    # temperature. Successful subagents never retry, so load only grows where a
    # real file got no review.
    retries: int = 5
    # Review prose/lock files too (off by default; they're low-value for the
    # code-bug dimensions and burn local-model calls).
    review_docs: bool = False
    # Fold all dimensions into one subagent per chunk instead of one per
    # (dimension × chunk). Fewer LLM calls; each finding gets a "category" tag
    # from the model rather than being separated by the fan-out.
    combined: bool = False


@dataclass
class ReviewOutcome:
    posted: list[Finding]
    all_findings: list[Finding]
    snapped: int
    dropped: int
    errors: list[str]
    review_url: str | None = None
    notes: list[Note] = field(default_factory=list)  # whole-PR altitude observations


def _task_id(dim_key: str, idx: int) -> str:
    return f"{dim_key}#{idx}"


def _short_error(err: str) -> str:
    """Condense a noisy exception string into a readable table note."""
    low = err.lower()
    if "invalid api key" in low or "authenticationerror" in low:
        return "invalid API key"
    if "notfounderror" in low or ("model" in low and "not" in low and "found" in low):
        return "model not found"
    if "apiconnectionerror" in low or "refused" in low or "connection" in low:
        return "connection error"
    if "timeout" in low or "timed out" in low:
        return "timeout"
    return err.strip().splitlines()[-1][:60]


def _needs_retry(res) -> bool:
    """A subagent is worth retrying only when it yielded no usable answer: an
    error, or it never reported and nothing was salvaged. A clean (reported,
    empty) or a found/recovered result is terminal and never retried."""
    return res.error is not None or (not res.reported and not res.findings)


def _retry_temperature(base: float, attempt: int) -> float:
    """Warm the sampler on each retry so a fresh attempt can actually differ.

    ``attempt`` is 1 for the first retry, 2 for the second, … Capped so the
    review doesn't drift far from the deterministic baseline.
    """
    return round(min(0.6, max(base, 0.0) + 0.3 * attempt), 2)


def _setup_review(
    file_diffs: list[FileDiff], cfg: ReviewConfig, board: StatusBoard
) -> tuple[list[tuple[str, "Dimension", "Chunk"]], str | None, str | None, object, dict]:
    """Populate *board* with task rows and return
    (jobs, integration_tid, altitude_tid, manifest, file_map).

    Returns ([], None, None, None, {}) when there is nothing to review (caller
    should check for an empty jobs list and return early).
    """
    chunks = build_chunks(file_diffs, skip_docs=not cfg.review_docs)
    if not chunks:
        return [], None, None, None, {}

    jobs: list[tuple[str, Dimension, Chunk]] = []
    if cfg.combined:
        # One subagent per chunk covers all active dimensions in a single pass.
        for i, chunk in enumerate(chunks):
            tid = _task_id(COMBINED.key, i)
            jobs.append((tid, COMBINED, chunk))
            board.add(tid, COMBINED.title, chunk.scope)
    else:
        for dim in cfg.dimensions:
            for i, chunk in enumerate(chunks):
                tid = _task_id(dim.key, i)
                jobs.append((tid, dim, chunk))
                board.add(tid, dim.title, chunk.scope)

    manifest = build_change_manifest(file_diffs)
    integration_tid: str | None = None
    if cfg.integration and has_cross_file_signal(manifest):
        integration_tid = _task_id(INTEGRATION.key, 0)
        board.add(integration_tid, INTEGRATION.title, f"{manifest.file_count} files")

    altitude_tid: str | None = None
    if cfg.altitude and has_altitude_signal(manifest):
        altitude_tid = _task_id(ALTITUDE.key, 0)
        board.add(altitude_tid, ALTITUDE.title, f"{manifest.file_count} files")

    file_map = {fd.path: fd for fd in file_diffs}
    return jobs, integration_tid, altitude_tid, manifest, file_map


class _Review:
    """Owns the subagent jobs, shared results, and the board for one review.

    ``run_all`` executes every job once (with the configured auto-retries) via a
    thread pool. ``rerun`` re-runs a single *finished* job on demand — the TUI's
    manual-retry key — on its own thread, starting warm. ``finalize`` validates,
    dedupes, filters, and posts; it is called once, after ``run_all`` (plain
    path) or after the user quits the TUI (interactive path), so any manual
    reruns are reflected in what gets posted.
    """

    def __init__(
        self,
        board: StatusBoard,
        jobs: list[tuple[str, "Dimension", "Chunk"]],
        integration_tid: str | None,
        altitude_tid: str | None,
        manifest,
        cfg: ReviewConfig,
        workspace: str,
        info: "github.PRInfo",
        file_map: dict,
    ) -> None:
        self.board = board
        self.jobs = jobs
        self.integration_tid = integration_tid
        self.altitude_tid = altitude_tid
        self.manifest = manifest
        self.cfg = cfg
        self.workspace = workspace
        self.info = info
        self.file_map = file_map
        self.results: dict[str, list[Finding]] = {}
        self.notes: list[Note] = []  # altitude observations (rerun replaces wholesale)
        self.tid_errors: dict[str, str] = {}  # per-task error, overwritten on rerun
        self.errors: list[str] = []  # global errors (worker crash, posting)
        self._lock = threading.Lock()
        self._active: set[str] = set()  # tids currently (re)running
        self._dims: dict[str, tuple[Dimension, Chunk]] = {
            tid: (dim, chunk) for tid, dim, chunk in jobs
        }

    # ── board / result recording ───────────────────────────────────────────
    def _record(self, tid: str, res, attempts: int) -> None:
        tries = f" · {attempts} tries" if attempts > 1 else ""
        if res.error:
            self.board.update(tid, state="failed", findings=len(res.findings), note=_short_error(res.error) + tries)
        elif res.findings:
            note = "recovered from prose" if res.recovered else ""
            if attempts > 1:
                note = f"{note}{tries}" if note else f"ok on try {attempts}"
            self.board.update(tid, state="done", findings=len(res.findings), steps=res.steps, note=note)
        elif res.reported:
            self.board.update(tid, state="empty", findings=0, steps=res.steps,
                              note=(f"clean on try {attempts}" if attempts > 1 else ""))
        else:
            note = f"no report after {attempts} tries" if attempts > 1 else "model didn't call the tool"
            self.board.update(tid, state="noreport", findings=0, steps=res.steps, note=note)

    def _record_notes(self, tid: str, res, notes: list, attempts: int) -> None:
        """Board recording for the altitude job, whose answer is a note count
        rather than line-anchored findings."""
        tries = f" · {attempts} tries" if attempts > 1 else ""
        if res.error:
            self.board.update(tid, state="failed", findings=len(notes), note=_short_error(res.error) + tries)
        elif notes:
            self.board.update(tid, state="done", findings=len(notes), steps=res.steps,
                              note=(f"ok on try {attempts}" if attempts > 1 else ""))
        elif res.reported:
            self.board.update(tid, state="empty", findings=0, steps=res.steps,
                              note=(f"sound on try {attempts}" if attempts > 1 else "structure sound"))
        else:
            note = f"no report after {attempts} tries" if attempts > 1 else "model didn't call the tool"
            self.board.update(tid, state="noreport", findings=0, steps=res.steps, note=note)

    def _run_with_retries(self, tid: str, run_one, *, warm: bool = False) -> tuple[object, int]:
        """Call ``run_one(temp_attempt)`` until it yields a usable answer, up to
        ``cfg.retries`` extra times. Each retry runs in a fresh context at a
        warmer temperature. A ``warm`` run (manual retry) never uses the base
        temperature — even its first attempt samples off zero, since the
        deterministic attempt already failed."""
        total = 1 + max(0, self.cfg.retries)
        res = None
        for i in range(total):
            if warm and i == 0:
                note = "manual retry…"
            elif i:
                note = f"retrying ({i}/{total - 1})…"
            else:
                note = ""
            self.board.update(tid, state="running", note=note)
            res = run_one(i + 1 if warm else i)  # temp-attempt: warm shifts off zero
            if not _needs_retry(res):
                return res, i + 1
        return res, total

    def _on_step(self, event, _step_num: int, tid: str) -> None:
        self.board.bump_step(tid)
        rec = extract_step_record(event)
        if rec is not None:
            self.board.append_step(tid, rec)

    # ── job execution ──────────────────────────────────────────────────────
    def _run_job(self, tid: str, *, warm: bool = False) -> None:
        """Run one job (regular or integration) to a usable answer, record it to
        the board, and store its findings/error for finalize."""
        if tid == self.altitude_tid:
            summary = render_pr_summary(self.manifest, self.info.title, self.info.body)
            def run_one(attempt: int):
                return run_subagent(
                    dimension=ALTITUDE,
                    annotated_diff="",
                    default_path=None,
                    llm_config=self.cfg.llm,
                    workspace=self.workspace,
                    use_terminal=self.cfg.use_terminal,
                    max_iterations=self.cfg.max_iterations,
                    task_message=lambda rt: build_altitude_message(summary, rt),
                    temperature=_retry_temperature(self.cfg.llm.temperature, attempt) if attempt else None,
                    on_step=lambda e, n, _tid=tid: self._on_step(e, n, _tid),
                )
            res, attempts = self._run_with_retries(tid, run_one, warm=warm)
            notes = coerce_notes(res.raw_items)
            self._record_notes(tid, res, notes, attempts)
            with self._lock:
                self.notes = notes  # rerun replaces the previous altitude answer
                self.tid_errors[tid] = res.error or ""
            return
        if tid == self.integration_tid:
            manifest_text = render_manifest(self.manifest)
            def run_one(attempt: int):
                return run_subagent(
                    dimension=INTEGRATION,
                    annotated_diff="",
                    default_path=None,
                    llm_config=self.cfg.llm,
                    workspace=self.workspace,
                    use_terminal=self.cfg.use_terminal,
                    max_iterations=self.cfg.max_iterations,
                    task_message=lambda rt: build_integration_message(manifest_text, rt),
                    temperature=_retry_temperature(self.cfg.llm.temperature, attempt) if attempt else None,
                    on_step=lambda e, n, _tid=tid: self._on_step(e, n, _tid),
                )
        else:
            dim, chunk = self._dims[tid]
            # In combined mode the task message covers all active dimensions at
            # once and asks the model to tag each finding with a "category" field.
            task_msg = None
            if dim.key == COMBINED.key:
                task_msg = lambda rt, _a=chunk.annotated: build_combined_task_message(self.cfg.dimensions, _a, rt)
            def run_one(attempt: int):
                return run_subagent(
                    dimension=dim,
                    annotated_diff=chunk.annotated,
                    default_path=chunk.default_path,
                    llm_config=self.cfg.llm,
                    workspace=self.workspace,
                    use_terminal=self.cfg.use_terminal,
                    max_iterations=self.cfg.max_iterations,
                    temperature=_retry_temperature(self.cfg.llm.temperature, attempt) if attempt else None,
                    task_message=task_msg,
                    on_step=lambda e, n, _tid=tid: self._on_step(e, n, _tid),
                )
        res, attempts = self._run_with_retries(tid, run_one, warm=warm)
        self._record(tid, res, attempts)
        with self._lock:
            self.results[tid] = res.findings
            self.tid_errors[tid] = res.error or ""

    def run_all(self) -> None:
        """Run every job once, blocking until all are done."""
        with ThreadPoolExecutor(max_workers=max(1, self.cfg.concurrency)) as pool:
            futures = {pool.submit(self._run_job, tid): tid for tid, _, _ in self.jobs}
            if self.integration_tid:
                futures[pool.submit(self._run_job, self.integration_tid)] = self.integration_tid
            if self.altitude_tid:
                futures[pool.submit(self._run_job, self.altitude_tid)] = self.altitude_tid
            for fut in as_completed(futures):
                try:
                    fut.result()
                except Exception as e:
                    with self._lock:
                        self.errors.append(f"worker crashed: {type(e).__name__}: {e}")

    def rerun(self, tid: str) -> bool:
        """Re-run a finished job on a background thread, starting warm. Returns
        False (a no-op) if the job is unknown or still in flight."""
        if tid not in self._dims and tid not in (self.integration_tid, self.altitude_tid):
            return False
        with self._lock:
            if tid in self._active:
                return False
            row = self.board.rows.get(tid)
            if row is None or row.state not in _DONE_STATES:
                return False
            self._active.add(tid)

        def _go() -> None:
            try:
                self.board.reset_for_rerun(tid)
                self._run_job(tid, warm=True)
            except Exception as e:
                with self._lock:
                    self.errors.append(f"rerun {tid}: {type(e).__name__}: {e}")
            finally:
                with self._lock:
                    self._active.discard(tid)

        threading.Thread(target=_go, daemon=True).start()
        return True

    # ── finalize ───────────────────────────────────────────────────────────
    def finalize(self) -> ReviewOutcome:
        """Validate, dedupe, filter, and (unless dry-run) post the review."""
        with self._lock:
            all_findings = [f for fs in self.results.values() for f in fs]
            notes = list(self.notes)
            errors = list(self.errors) + [f"{tid}: {e}" for tid, e in self.tid_errors.items() if e]
        vr = validate_and_dedupe(all_findings, self.file_map)

        from .findings import _SEV_RANK, filter_min_severity
        valid = filter_min_severity(vr.valid, self.cfg.min_severity)
        valid.sort(key=lambda f: _SEV_RANK.get(f.normalized_severity(), 9))
        posted = valid[: self.cfg.max_comments]

        review_url = None
        # Post when there is anything to say — inline comments OR altitude notes
        # (a notes-only review is a valid COMMENT review carrying just the body).
        if (posted or notes) and not self.cfg.dry_run:
            comments = [
                {"path": f.path, "line": f.line, "side": f.side, "body": f.comment_body()}
                for f in posted
            ]
            body = _summary_body(self.info, posted, self.cfg, notes)
            try:
                resp = github.post_review(
                    self.info.ref, commit_id=self.info.head_sha, comments=comments, body=body
                )
                review_url = resp.get("html_url")
            except github.GhError as e:
                errors.append(f"posting review: {e}")

        return ReviewOutcome(
            posted=posted,
            all_findings=valid,
            snapped=len(vr.snapped),
            dropped=len(vr.dropped),
            errors=errors,
            review_url=review_url,
            notes=notes,
        )


def _execute_review(
    board: StatusBoard,
    jobs: list[tuple[str, "Dimension", "Chunk"]],
    integration_tid: str | None,
    altitude_tid: str | None,
    manifest,
    cfg: ReviewConfig,
    workspace: str,
    info: "github.PRInfo",
    file_map: dict,
) -> ReviewOutcome:
    """Run all subagent jobs and return the final outcome. No UI concerns."""
    review = _Review(board, jobs, integration_tid, altitude_tid, manifest, cfg, workspace, info, file_map)
    review.run_all()
    return review.finalize()


def run_review(info: github.PRInfo, file_diffs: list[FileDiff], cfg: ReviewConfig, workspace: str) -> ReviewOutcome:
    """Run the review with a plain rich.live status table (no interactivity)."""
    board = StatusBoard()
    jobs, integration_tid, altitude_tid, manifest, file_map = _setup_review(file_diffs, cfg, board)
    if not jobs:
        _print_no_chunks(file_diffs, cfg)
        return ReviewOutcome([], [], 0, 0, [])

    with live(board):
        return _execute_review(
            board, jobs, integration_tid, altitude_tid, manifest, cfg, workspace, info, file_map
        )


def run_review_with_tui(
    info: github.PRInfo, file_diffs: list[FileDiff], cfg: ReviewConfig, workspace: str
) -> ReviewOutcome:
    """Run the review with the interactive Textual TUI.

    The TUI runs in the main thread (textual owns the event loop); orchestration
    runs in a background thread and posts updates to the shared StatusBoard.
    The TUI stays alive after the review finishes so the user can browse results
    and manually retry any subagent (the `r` key); it exits when they press q.
    Validation and posting happen once, on quit, so those retries are included.
    """
    board = StatusBoard()
    jobs, integration_tid, altitude_tid, manifest, file_map = _setup_review(file_diffs, cfg, board)
    if not jobs:
        _print_no_chunks(file_diffs, cfg)
        return ReviewOutcome([], [], 0, 0, [])

    review = _Review(
        board, jobs, integration_tid, altitude_tid, manifest, cfg, workspace, info, file_map
    )

    # Flag to signal that all initial subagents have completed (manual retries
    # may still be in flight, but the initial batch is done).
    all_initial_done = threading.Event()
    final_result: ReviewOutcome | None = None

    def _check_completion() -> None:
        """Periodically check if all initial tasks are in a terminal state.
        When they are, finalize and post the review immediately."""
        nonlocal final_result
        while not all_initial_done.is_set():
            with board._lock:
                if not board.rows:
                    continue
                all_terminal = all(
                    row.state in _DONE_STATES for row in board.rows.values()
                )
                if all_terminal:
                    all_initial_done.set()
                    # Finalize and post the review now, don't wait for user quit
                    final_result = review.finalize()
                    break
            time.sleep(0.5)  # Check every 500ms

    t = threading.Thread(target=review.run_all, daemon=True)
    t.start()

    # Start a watcher thread that posts the review as soon as all subagents are done
    completion_thread = threading.Thread(target=_check_completion, daemon=True)
    completion_thread.start()

    app = TallyApp(
        board=board,
        pr_title=f"{info.ref.slug}#{info.ref.number}",
        pr_subject=info.title,
        controller=review,
    )
    app.run()

    # Wait for the initial batch to complete and post.
    # Manual retries (the `r` key) can still happen after posting, but the
    # initial review is already submitted to GitHub.
    all_initial_done.wait(timeout=60)  # Wait up to 60s for completion
    t.join(timeout=10)
    # Return the result from the watcher thread if it posted, otherwise finalize again
    return final_result if final_result is not None else review.finalize()


def _print_no_chunks(file_diffs: list[FileDiff], cfg: ReviewConfig) -> None:
    skipped_docs = [fd for fd in file_diffs if fd.is_reviewable and not is_code_file(fd.path)]
    if skipped_docs and not cfg.review_docs:
        console.print(
            f"[yellow]No code changes to review — skipped {len(skipped_docs)} "
            "doc/lock file(s). Pass [bold]--include-docs[/] to review them.[/]"
        )
    else:
        console.print("[yellow]No reviewable changes in this PR (binary/removed only).[/]")


def _severity_rank(sev: str) -> int:
    from .findings import _SEV_RANK

    return _SEV_RANK.get((sev or "medium").strip().lower(), 9)


def _notes_section(notes: list[Note]) -> str:
    """Render altitude observations as a summary-body section, worst-first.

    Altitude findings have no line anchor, so this is their only home in the
    posted review.
    """
    if not notes:
        return ""
    ordered = sorted(notes, key=lambda n: _severity_rank(n.severity))
    lines = ["", "### 🛰️ Structure & design", ""]
    for n in ordered:
        sev = n.normalized_severity().upper()
        head = f"- **[{sev}]** {n.title.strip()}" if n.title else f"- **[{sev}]**"
        lines.append(head)
        body = n.body.strip()
        if body:
            lines.append(f"  {body}")
    return "\n".join(lines)


def _summary_body(
    info: github.PRInfo, posted: list[Finding], cfg: ReviewConfig, notes: list[Note] | None = None
) -> str:
    by_dim: dict[str, int] = {}
    for f in posted:
        by_dim[f.dimension] = by_dim.get(f.dimension, 0) + 1
    lines = [f"- **{k}**: {v}" for k, v in sorted(by_dim.items())]
    breakdown = "\n".join(lines) if lines else "- none"
    return (
        f"🔍 **tally** local multi-agent review — {len(posted)} inline comment(s).\n\n"
        f"Model: `{cfg.llm.display_model()}` · "
        f"dimensions: {', '.join(d.key for d in cfg.dimensions)}\n\n"
        f"{breakdown}\n"
        f"{_notes_section(notes or [])}\n\n"
        "<sub>Each comment was produced by an independent local subagent.</sub>"
    )


def cleanup_workspace(path: str | None) -> None:
    if path:
        # We cloned into <tmp>/repo; remove the parent temp dir.
        import os

        parent = os.path.dirname(path)
        shutil.rmtree(parent, ignore_errors=True)
