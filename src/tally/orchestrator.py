"""Fan-out orchestration: many small subagents → one targeted PR review.

The orchestrator does all the deterministic, context-free work (fetch via gh,
parse the diff, chunk it, validate findings, post via gh) and uses the LLM only
inside narrow subagents. Each (dimension × file-group) is one subagent with its
own fresh context, so nothing ever accumulates a large window.
"""

from __future__ import annotations

import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

from . import github
from .diff import FileDiff
from .findings import Finding, validate_and_dedupe
from .llmconfig import LLMConfig
from .manifest import build_change_manifest, has_cross_file_signal, render_manifest
from .reviewers import DIMENSIONS, INTEGRATION, Dimension, build_integration_message
from .subagent import run_subagent
from .ui import StatusBoard, console, live


@dataclass
class Chunk:
    files: list[FileDiff]
    annotated: str
    scope: str  # human label, e.g. "src/foo.py" or "3 files"

    @property
    def default_path(self) -> str | None:
        return self.files[0].path if len(self.files) == 1 else None


def build_chunks(file_diffs: list[FileDiff], char_budget: int = 9000) -> list[Chunk]:
    """Group reviewable files so each subagent sees a small, bounded diff.

    Large files become their own chunk; small files are batched together up to
    ``char_budget`` so we don't spawn a subagent per trivial change.
    """
    reviewable = [fd for fd in file_diffs if fd.is_reviewable]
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


def run_review(info: github.PRInfo, file_diffs: list[FileDiff], cfg: ReviewConfig, workspace: str) -> ReviewOutcome:
    chunks = build_chunks(file_diffs)
    if not chunks:
        console.print("[yellow]No reviewable changes in this PR (binary/removed only).[/]")
        return ReviewOutcome([], [], 0, 0, [])

    board = StatusBoard()
    jobs: list[tuple[str, Dimension, Chunk]] = []
    for dim in cfg.dimensions:
        for i, chunk in enumerate(chunks):
            tid = _task_id(dim.key, i)
            jobs.append((tid, dim, chunk))
            board.add(tid, dim.title, chunk.scope)

    # The cross-file pass is one extra subagent fed a whole-PR manifest rather
    # than a diff slice. It only runs when ≥2 files changed and we found a
    # concrete cross-file lead — otherwise there's nothing for it to verify.
    manifest = build_change_manifest(file_diffs)
    integration_tid: str | None = None
    if cfg.integration and has_cross_file_signal(manifest):
        integration_tid = _task_id(INTEGRATION.key, 0)
        board.add(integration_tid, INTEGRATION.title, f"{manifest.file_count} files")

    results: dict[str, list[Finding]] = {}
    errors: list[str] = []
    file_map = {fd.path: fd for fd in file_diffs}

    def _record(tid: str, res) -> None:
        if res.error:
            board.update(tid, state="failed", findings=len(res.findings), note=_short_error(res.error))
        elif res.findings:
            note = "recovered from prose" if res.recovered else ""
            board.update(tid, state="done", findings=len(res.findings), steps=res.steps, note=note)
        elif res.reported:
            board.update(tid, state="empty", findings=0, steps=res.steps)
        else:
            # Finished without ever calling the tool and nothing salvageable.
            board.update(tid, state="noreport", findings=0, steps=res.steps,
                         note="model didn't call the tool")

    def work(tid: str, dim: Dimension, chunk: Chunk) -> tuple[str, list[Finding], str | None]:
        board.update(tid, state="running")
        res = run_subagent(
            dimension=dim,
            annotated_diff=chunk.annotated,
            default_path=chunk.default_path,
            llm_config=cfg.llm,
            workspace=workspace,
            use_terminal=cfg.use_terminal,
            max_iterations=cfg.max_iterations,
            on_step=lambda _e, _tid=tid: board.bump_step(_tid),
        )
        _record(tid, res)
        return tid, res.findings, res.error

    def integration_work(tid: str) -> tuple[str, list[Finding], str | None]:
        board.update(tid, state="running")
        manifest_text = render_manifest(manifest)
        res = run_subagent(
            dimension=INTEGRATION,
            annotated_diff="",
            default_path=None,  # cross-file findings must each name their own file
            llm_config=cfg.llm,
            workspace=workspace,
            use_terminal=cfg.use_terminal,
            max_iterations=cfg.max_iterations,
            task_message=lambda rt: build_integration_message(manifest_text, rt),
            on_step=lambda _e, _tid=tid: board.bump_step(_tid),
        )
        _record(tid, res)
        return tid, res.findings, res.error

    with live(board) as lv:
        with ThreadPoolExecutor(max_workers=max(1, cfg.concurrency)) as pool:
            futures = [pool.submit(work, tid, dim, chunk) for tid, dim, chunk in jobs]
            if integration_tid:
                futures.append(pool.submit(integration_work, integration_tid))
            pending = set(futures)
            while pending:
                done, pending = _wait_some(pending)
                for fut in done:
                    try:
                        tid, findings, err = fut.result()
                    except Exception as e:  # never let one worker crash the run
                        errors.append(f"worker crashed: {type(e).__name__}: {e}")
                        continue
                    results[tid] = findings
                    if err:
                        errors.append(f"{tid}: {err}")
                lv.update(board.render())
        lv.update(board.render())

    all_findings = [f for fs in results.values() for f in fs]
    vr = validate_and_dedupe(all_findings, file_map)

    # Drop low-value findings (small models over-report), prioritize by
    # severity, then cap to avoid spamming the PR.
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
