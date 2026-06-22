"""Fan-out orchestration: many small subagents → one targeted PR review.

The orchestrator does all the deterministic, context-free work (fetch via gh,
parse the diff, chunk it, validate findings, post via gh) and uses the LLM only
inside narrow subagents. Each (dimension × file-group) is one subagent with its
own fresh context, so nothing ever accumulates a large window.
"""

from __future__ import annotations

import shutil
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

from . import github
from .diff import FileDiff, is_code_file
from .findings import Finding, validate_and_dedupe
from .llmconfig import LLMConfig
from .manifest import build_change_manifest, has_cross_file_signal, render_manifest
from .reviewers import COMBINED, DIMENSIONS, INTEGRATION, Dimension, build_combined_task_message, build_integration_message
from .subagent import run_subagent
from .ui import StatusBoard, TallyApp, console, extract_step_record, live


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
    max_iterations: int = 8
    use_terminal: bool = False
    max_comments: int = 50
    min_severity: str | None = None
    dry_run: bool = False
    # One extra subagent that checks whether changes across files fit together
    # (renamed/removed symbols still used, signature changes callers missed). It
    # shares the same concurrency cap, so it's queued like any other subagent.
    integration: bool = True
    # Extra attempts for a subagent that produced no usable answer (dropped the
    # protocol, or a transient error) — each retry is a fresh context at a higher
    # temperature. Successful subagents never retry, so load only grows where a
    # real file got no review.
    retries: int = 1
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
) -> tuple[list[tuple[str, "Dimension", "Chunk"]], str | None, object, dict]:
    """Populate *board* with task rows and return (jobs, integration_tid, manifest, file_map).

    Returns ([], None, None, {}) when there is nothing to review (caller should
    check for an empty jobs list and return early).
    """
    chunks = build_chunks(file_diffs, skip_docs=not cfg.review_docs)
    if not chunks:
        return [], None, None, {}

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

    file_map = {fd.path: fd for fd in file_diffs}
    return jobs, integration_tid, manifest, file_map


def _execute_review(
    board: StatusBoard,
    jobs: list[tuple[str, "Dimension", "Chunk"]],
    integration_tid: str | None,
    manifest,
    cfg: ReviewConfig,
    workspace: str,
    info: "github.PRInfo",
    file_map: dict,
) -> ReviewOutcome:
    """Run all subagent jobs and return the final outcome. No UI concerns."""
    results: dict[str, list[Finding]] = {}
    errors: list[str] = []

    def _record(tid: str, res, attempts: int) -> None:
        tries = f" · {attempts} tries" if attempts > 1 else ""
        if res.error:
            board.update(tid, state="failed", findings=len(res.findings), note=_short_error(res.error) + tries)
        elif res.findings:
            note = "recovered from prose" if res.recovered else ""
            if attempts > 1:
                note = f"{note}{tries}" if note else f"ok on try {attempts}"
            board.update(tid, state="done", findings=len(res.findings), steps=res.steps, note=note)
        elif res.reported:
            board.update(tid, state="empty", findings=0, steps=res.steps,
                         note=(f"clean on try {attempts}" if attempts > 1 else ""))
        else:
            note = f"no report after {attempts} tries" if attempts > 1 else "model didn't call the tool"
            board.update(tid, state="noreport", findings=0, steps=res.steps, note=note)

    def _run_with_retries(tid: str, run_one) -> tuple[object, int]:
        """Call ``run_one(attempt)`` until it yields a usable answer, up to
        ``cfg.retries`` extra times. Each retry runs in a fresh context at a
        warmer temperature."""
        total = 1 + max(0, cfg.retries)
        res = None
        for attempt in range(total):
            board.update(tid, state="running",
                         note=(f"retrying ({attempt}/{total - 1})…" if attempt else ""))
            res = run_one(attempt)
            if not _needs_retry(res):
                return res, attempt + 1
        return res, total

    def _on_step(event, _step_num: int, tid: str) -> None:
        board.bump_step(tid)
        rec = extract_step_record(event)
        if rec is not None:
            board.append_step(tid, rec)

    def work(tid: str, dim: Dimension, chunk: Chunk) -> tuple[str, list[Finding], str | None]:
        # In combined mode the task message covers all active dimensions at once
        # and asks the model to tag each finding with a "category" field.
        task_msg = None
        if dim.key == COMBINED.key:
            task_msg = lambda rt, _a=chunk.annotated: build_combined_task_message(cfg.dimensions, _a, rt)

        def run_one(attempt: int):
            return run_subagent(
                dimension=dim,
                annotated_diff=chunk.annotated,
                default_path=chunk.default_path,
                llm_config=cfg.llm,
                workspace=workspace,
                use_terminal=cfg.use_terminal,
                max_iterations=cfg.max_iterations,
                temperature=_retry_temperature(cfg.llm.temperature, attempt) if attempt else None,
                task_message=task_msg,
                on_step=lambda e, n, _tid=tid: _on_step(e, n, _tid),
            )
        res, attempts = _run_with_retries(tid, run_one)
        _record(tid, res, attempts)
        return tid, res.findings, res.error

    def integration_work(tid: str) -> tuple[str, list[Finding], str | None]:
        manifest_text = render_manifest(manifest)
        def run_one(attempt: int):
            return run_subagent(
                dimension=INTEGRATION,
                annotated_diff="",
                default_path=None,
                llm_config=cfg.llm,
                workspace=workspace,
                use_terminal=cfg.use_terminal,
                max_iterations=cfg.max_iterations,
                task_message=lambda rt: build_integration_message(manifest_text, rt),
                temperature=_retry_temperature(cfg.llm.temperature, attempt) if attempt else None,
                on_step=lambda e, n, _tid=tid: _on_step(e, n, _tid),
            )
        res, attempts = _run_with_retries(tid, run_one)
        _record(tid, res, attempts)
        return tid, res.findings, res.error

    with ThreadPoolExecutor(max_workers=max(1, cfg.concurrency)) as pool:
        futures = [pool.submit(work, tid, dim, chunk) for tid, dim, chunk in jobs]
        if integration_tid:
            futures.append(pool.submit(integration_work, integration_tid))
        pending = set(futures)
        while pending:
            done_futs, pending = _wait_some(pending)
            for fut in done_futs:
                try:
                    tid, findings, err = fut.result()
                except Exception as e:
                    errors.append(f"worker crashed: {type(e).__name__}: {e}")
                    continue
                results[tid] = findings
                if err:
                    errors.append(f"{tid}: {err}")

    all_findings = [f for fs in results.values() for f in fs]
    vr = validate_and_dedupe(all_findings, file_map)

    from .findings import _SEV_RANK, filter_min_severity
    valid = filter_min_severity(vr.valid, cfg.min_severity)
    valid.sort(key=lambda f: _SEV_RANK.get(f.normalized_severity(), 9))
    posted = valid[: cfg.max_comments]

    review_url = None
    if posted and not cfg.dry_run:
        comments = [
            {"path": f.path, "line": f.line, "side": f.side, "body": f.comment_body()}
            for f in posted
        ]
        body = _summary_body(info, posted, cfg)
        try:
            resp = github.post_review(
                info.ref, commit_id=info.head_sha, comments=comments, body=body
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
    )


def run_review(info: github.PRInfo, file_diffs: list[FileDiff], cfg: ReviewConfig, workspace: str) -> ReviewOutcome:
    """Run the review with a plain rich.live status table (no interactivity)."""
    board = StatusBoard()
    jobs, integration_tid, manifest, file_map = _setup_review(file_diffs, cfg, board)
    if not jobs:
        _print_no_chunks(file_diffs, cfg)
        return ReviewOutcome([], [], 0, 0, [])

    with live(board):
        return _execute_review(board, jobs, integration_tid, manifest, cfg, workspace, info, file_map)


def run_review_with_tui(
    info: github.PRInfo, file_diffs: list[FileDiff], cfg: ReviewConfig, workspace: str
) -> ReviewOutcome:
    """Run the review with the interactive Textual TUI.

    The TUI runs in the main thread (textual owns the event loop); orchestration
    runs in a background thread and posts updates to the shared StatusBoard.
    The TUI stays alive after the review finishes so the user can browse results;
    it exits when they press q.
    """
    board = StatusBoard()
    jobs, integration_tid, manifest, file_map = _setup_review(file_diffs, cfg, board)
    if not jobs:
        _print_no_chunks(file_diffs, cfg)
        return ReviewOutcome([], [], 0, 0, [])

    outcome_ref: list[ReviewOutcome | None] = [None]

    def _background() -> None:
        outcome_ref[0] = _execute_review(
            board, jobs, integration_tid, manifest, cfg, workspace, info, file_map
        )

    t = threading.Thread(target=_background, daemon=True)
    t.start()

    app = TallyApp(board=board, pr_title=f"{info.ref.slug}#{info.ref.number}")
    app.run()

    t.join(timeout=10)
    return outcome_ref[0] or ReviewOutcome([], [], 0, 0, ["TUI exited before review finished"])


def _print_no_chunks(file_diffs: list[FileDiff], cfg: ReviewConfig) -> None:
    skipped_docs = [fd for fd in file_diffs if fd.is_reviewable and not is_code_file(fd.path)]
    if skipped_docs and not cfg.review_docs:
        console.print(
            f"[yellow]No code changes to review — skipped {len(skipped_docs)} "
            "doc/lock file(s). Pass [bold]--include-docs[/] to review them.[/]"
        )
    else:
        console.print("[yellow]No reviewable changes in this PR (binary/removed only).[/]")


def _wait_some(pending):
    """Return (done, still_pending) as soon as at least one future completes."""
    done = set()
    for fut in as_completed(pending, timeout=None):
        done.add(fut)
        break
    return done, pending - done


def _summary_body(info: github.PRInfo, posted: list[Finding], cfg: ReviewConfig) -> str:
    by_dim: dict[str, int] = {}
    for f in posted:
        by_dim[f.dimension] = by_dim.get(f.dimension, 0) + 1
    lines = [f"- **{k}**: {v}" for k, v in sorted(by_dim.items())]
    breakdown = "\n".join(lines) if lines else "- none"
    return (
        f"🔍 **tally** local multi-agent review — {len(posted)} inline comment(s).\n\n"
        f"Model: `{cfg.llm.normalized_model()}` · "
        f"dimensions: {', '.join(d.key for d in cfg.dimensions)}\n\n"
        f"{breakdown}\n\n"
        "<sub>Each comment was produced by an independent local subagent.</sub>"
    )


def cleanup_workspace(path: str | None) -> None:
    if path:
        # We cloned into <tmp>/repo; remove the parent temp dir.
        import os

        parent = os.path.dirname(path)
        shutil.rmtree(parent, ignore_errors=True)
