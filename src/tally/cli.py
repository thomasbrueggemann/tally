"""``tally <PR>`` — review a GitHub pull request with local subagents."""

from __future__ import annotations

import argparse
import io
import logging
import os
import sys
import tempfile
import warnings

# Bootstrap: OpenHands resets the warnings filters while it imports (and emits an
# authlib DeprecationWarning on the way). Load it once with stderr swallowed,
# then pin an ignore filter — which now sticks and also silences runtime litellm
# noise. Must run before any tally submodule that imports openhands.
_stderr = sys.stderr
sys.stderr = io.StringIO()
try:
    import openhands.sdk  # noqa: F401
finally:
    sys.stderr = _stderr
warnings.filterwarnings("ignore")

from rich.text import Text

from . import github
from .findings import SEVERITIES, Finding, Note
from .interactive import is_interactive, setup_llm_interactively
from .llmconfig import LLMConfig
from .orchestrator import ReviewConfig, cleanup_workspace, run_review_with_tui as run_review
from .reviewers import DIMENSIONS, DIMENSIONS_BY_KEY
from .ui import console


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="tally",
        description="Local, multi-subagent code reviewer for GitHub PRs "
        "(OpenHands SDK + locally hosted LLMs). Posts targeted inline comments.",
    )
    p.add_argument("pr", help="PR URL (https://github.com/owner/repo/pull/123) or owner/repo#123")
    p.add_argument("--model", help="LLM model (litellm name). Env: TALLY_MODEL / LLM_MODEL")
    p.add_argument("--base-url", help="OpenAI-compatible endpoint. Env: TALLY_BASE_URL (default http://localhost:8000/v1)")
    p.add_argument("--api-key", help="API key for the endpoint (usually ignored locally). Env: TALLY_API_KEY")
    p.add_argument(
        "--dimensions",
        help="Comma-separated subset of: " + ", ".join(d.key for d in DIMENSIONS),
    )
    p.add_argument("--concurrency", type=int, default=2, help="Max subagents hitting the local model at once; the rest queue (default 2). Use 1 for a strictly serial server; raise it only for batching backends like vLLM")
    p.add_argument("--max-iterations", type=int, default=20, help="Max agent steps per subagent (default 20)")
    p.add_argument("--retries", type=int, default=5, help="Extra attempts for a subagent that returns no usable answer; each retry uses a fresh context at a higher temperature (default 5). Press 'r' in the TUI to kick another retry by hand.")
    p.add_argument("--include-docs", action="store_true", help="Also review prose/lock files (.md, .lock, …); skipped by default")
    p.add_argument("--max-comments", type=int, default=50, help="Cap on inline comments posted (default 50)")
    p.add_argument("--min-severity", choices=SEVERITIES, help="Drop findings weaker than this (e.g. 'medium' to cut nits)")
    p.add_argument("--no-integration", action="store_true", help="Skip the cross-file integration pass (checks that changes across files fit together)")
    p.add_argument("--altitude", action="store_true", help="Add an altitude pass: one subagent judges whether the change's overall structure/design makes sense (off by default). Its notes go in the review summary, not as inline comments")
    p.add_argument("--no-combined", dest="combined", action="store_false", help="Run one subagent per dimension per file chunk instead of folding all dimensions into a single subagent (more LLM calls). Combined mode is the default")
    p.add_argument("--no-native-tools", action="store_true", help="Use prompt-based tool calling (for models without native tool support)")
    p.add_argument("--no-clone", action="store_true", help="Do not clone the branch; review from the diff only")
    p.add_argument("--explore", action="store_true", help="Give subagents a terminal to read the cloned code (off by default; can make small models wander)")
    p.add_argument("--no-preflight", action="store_true", help="Skip the local-model reachability check")
    p.add_argument("--dry-run", action="store_true", help="Run the review but print findings instead of posting")
    return p.parse_args(argv)


def _env_set(*names: str) -> bool:
    return any(os.getenv(n) for n in names)


def _resolve_llm(args: argparse.Namespace) -> tuple[LLMConfig, dict[str, bool]]:
    """Build the LLM config and record which fields the user actually supplied
    (via flag or env), so interactive setup only prompts for the rest."""
    cfg = LLMConfig.from_env()
    provided = {
        "base_url": bool(args.base_url) or _env_set("TALLY_BASE_URL", "LLM_BASE_URL", "OPENAI_BASE_URL"),
        "api_key": bool(args.api_key) or _env_set("TALLY_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY"),
        "model": bool(args.model) or _env_set("TALLY_MODEL", "LLM_MODEL"),
    }
    if args.model:
        cfg.model = args.model
    if args.base_url:
        cfg.base_url = args.base_url
    if args.api_key:
        cfg.api_key = args.api_key
    if args.no_native_tools:
        cfg.native_tool_calling = False
    return cfg, provided


def _print_findings(findings: list[Finding]) -> None:
    if not findings:
        console.print("[green]No issues found.[/]")
        return
    for f in findings:
        sev = f.normalized_severity().upper()
        console.print(
            Text(f"\n{f.path}:{f.line} ", style="bold cyan")
            + Text(f"[{sev}] ", style="magenta")
            + Text(f"({f.dimension})", style="dim")
        )
        if f.title:
            console.print(Text(f"  {f.title}", style="bold"))
        console.print(Text(f"  {f.body.strip()}", style="white"))


def _print_notes(notes: list[Note]) -> None:
    """Altitude notes never become inline comments, so echo them to the console
    (they're also included in the posted review's summary body)."""
    if not notes:
        return
    from .findings import _SEV_RANK

    console.print("\n[bold]🛰️  Structure & design[/] — whole-PR notes:")
    for n in sorted(notes, key=lambda x: _SEV_RANK.get(x.normalized_severity(), 9)):
        sev = n.normalized_severity().upper()
        console.print(Text(f"\n  [{sev}] ", style="magenta") + Text(n.title or "(untitled)", style="bold"))
        console.print(Text(f"  {n.body.strip()}", style="white"))


def _quiet_logging() -> None:
    # The SDK logs full conversation state at INFO and litellm chatters; keep
    # only real errors so the live status table is the focus.
    for name in ("openhands", "LiteLLM", "litellm", "httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.ERROR)


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("OPENHANDS_SUPPRESS_BANNER", "1")
    _quiet_logging()
    args = _parse_args(argv if argv is not None else sys.argv[1:])

    try:
        github.ensure_gh_ready()
        ref = github.parse_pr_url(args.pr)
    except github.GhError as e:
        console.print(f"[red]error:[/] {e}")
        return 2

    if args.dimensions:
        keys = [k.strip() for k in args.dimensions.split(",") if k.strip()]
        unknown = [k for k in keys if k not in DIMENSIONS_BY_KEY]
        if unknown:
            console.print(f"[red]unknown dimension(s):[/] {', '.join(unknown)}")
            return 2
        dimensions = [DIMENSIONS_BY_KEY[k] for k in keys]
    else:
        dimensions = list(DIMENSIONS)

    llm, provided = _resolve_llm(args)

    # Ask for anything not supplied (flag/env) when running interactively.
    if is_interactive() and not all(provided.values()):
        setup_llm_interactively(llm, provided, console)

    if not args.no_preflight:
        console.print(f"[bold]Checking model[/] [cyan]{llm.normalized_model()}[/] at [cyan]{llm.base_url}[/] …")
        ok, detail = llm.preflight()
        if not ok:
            console.print(
                f"[red]preflight failed:[/] {detail}\n"
                "  Fix the above, or skip this check with [bold]--no-preflight[/]."
            )
            return 2

    console.print(f"[bold]Fetching PR[/] {ref.slug}#{ref.number} …")
    try:
        info = github.get_pr_info(ref)
        file_diffs = github.get_file_diffs(ref)
    except github.GhError as e:
        console.print(f"[red]error:[/] {e}")
        return 2

    console.print(
        f"  [bold]{info.title}[/]  ([cyan]{info.state}[/], {info.changed_files} files, "
        f"head [yellow]{info.head_sha[:8]}[/])"
    )

    # The cloned worktree is only read when subagents can explore it, so only
    # pay for the clone when --explore is on.
    workspace: str | None = None
    cloned = False
    if args.explore and not args.no_clone:
        console.print("[bold]Cloning branch[/] for code exploration …")
        workspace = github.clone_pr_worktree(info)
        cloned = workspace is not None
        if not cloned:
            console.print("[yellow]  clone failed; reviewing from the diff only.[/]")
    if workspace is None:
        workspace = tempfile.mkdtemp(prefix="tally-ws-")

    cfg = ReviewConfig(
        llm=llm,
        dimensions=dimensions,
        concurrency=args.concurrency,
        max_iterations=args.max_iterations,
        max_comments=args.max_comments,
        min_severity=args.min_severity,
        use_terminal=cloned and args.explore,
        dry_run=args.dry_run,
        integration=not args.no_integration,
        altitude=args.altitude,
        retries=args.retries,
        review_docs=args.include_docs,
        combined=args.combined,
    )

    mode = "combined" if cfg.combined else f"{len(dimensions)} dimensions"
    console.print(
        f"[bold]Reviewing[/] with [cyan]{llm.normalized_model()}[/] at "
        f"[cyan]{llm.base_url}[/] · {mode}"
        f"{' + integration' if cfg.integration else ''}"
        f"{' + altitude' if cfg.altitude else ''} · "
        f"{'explore on' if cfg.use_terminal else 'diff-only'}\n"
    )

    try:
        outcome = run_review(info, file_diffs, cfg, workspace)
    finally:
        cleanup_workspace(workspace if cloned else None)
        if not cloned:
            import shutil

            shutil.rmtree(workspace, ignore_errors=True)

    console.print()
    if outcome.errors:
        console.print("[red]Some subagents/steps reported errors:[/]")
        for e in outcome.errors[:10]:
            console.print(f"  [red]·[/] {e}")

    note = []
    if outcome.snapped:
        note.append(f"{outcome.snapped} snapped to nearest line")
    if outcome.dropped:
        note.append(f"{outcome.dropped} dropped (off-diff)")
    suffix = f"  ({'; '.join(note)})" if note else ""
    console.print(
        f"[bold]{len(outcome.all_findings)} valid finding(s)[/], "
        f"posting up to {cfg.max_comments}.{suffix}"
    )

    _print_notes(outcome.notes)

    if args.dry_run:
        console.print("\n[bold yellow]DRY RUN[/] — would post these inline comments:")
        _print_findings(outcome.posted)
    elif outcome.review_url:
        console.print(f"\n[green]✓ Posted review:[/] {outcome.review_url}")
    elif outcome.posted or outcome.notes:
        console.print("\n[yellow]Findings ready but review was not posted (see errors above).[/]")
    else:
        console.print("\n[green]✓ No issues to post. Clean PR![/]")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
