"""All GitHub I/O, exclusively through the local ``gh`` CLI.

The harness never touches GitHub's REST API directly with a token; every
interaction (read PR metadata, read the diff, clone the branch, post the
review) shells out to the already-authenticated ``gh`` binary. This keeps auth
out of our code and matches whatever the user is already logged into.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass

from .diff import FileDiff, parse_patch

_PR_URL_RE = re.compile(
    r"(?:https?://)?github\.com/(?P<owner>[^/]+)/(?P<repo>[^/]+)/pull/(?P<num>\d+)"
)
_SHORT_RE = re.compile(r"^(?P<owner>[^/\s]+)/(?P<repo>[^/#\s]+)#(?P<num>\d+)$")


class GhError(RuntimeError):
    pass


@dataclass(frozen=True)
class PRRef:
    owner: str
    repo: str
    number: int

    @property
    def slug(self) -> str:
        return f"{self.owner}/{self.repo}"


@dataclass
class PRInfo:
    ref: PRRef
    title: str
    head_sha: str
    head_ref: str
    head_repo: str  # "owner/repo" of the head (may be a fork)
    base_ref: str
    state: str
    changed_files: int
    body: str = ""  # PR description — the author's stated intent, used by the altitude pass


def parse_pr_url(value: str) -> PRRef:
    value = value.strip()
    m = _PR_URL_RE.search(value) or _SHORT_RE.match(value)
    if not m:
        raise GhError(
            f"Could not parse a PR reference from {value!r}. "
            "Expected e.g. https://github.com/owner/repo/pull/123 or owner/repo#123."
        )
    return PRRef(owner=m.group("owner"), repo=m.group("repo"), number=int(m.group("num")))


def _run(args: list[str], *, cwd: str | None = None, timeout: int = 120) -> str:
    try:
        proc = subprocess.run(
            args,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except FileNotFoundError as e:  # gh / git missing
        raise GhError(f"`{args[0]}` not found on PATH. Is it installed?") from e
    except subprocess.TimeoutExpired as e:
        raise GhError(f"`{' '.join(args[:3])} …` timed out after {timeout}s") from e
    if proc.returncode != 0:
        raise GhError(
            f"`{' '.join(args[:4])} …` failed (exit {proc.returncode}):\n{proc.stderr.strip()}"
        )
    return proc.stdout


def ensure_gh_ready() -> None:
    """Fail fast with a friendly message if gh is missing or unauthenticated."""
    if shutil.which("gh") is None:
        raise GhError("The GitHub CLI `gh` is not installed. See https://cli.github.com/.")
    try:
        _run(["gh", "auth", "status"], timeout=30)
    except GhError as e:
        raise GhError("`gh` is not authenticated. Run `gh auth login` first.") from e


def _api(path: str, *, paginate: bool = False, extra: list[str] | None = None) -> str:
    args = ["gh", "api"]
    if paginate:
        args.append("--paginate")
    args.append(path)
    if extra:
        args += extra
    return _run(args, timeout=120)


def get_pr_info(ref: PRRef) -> PRInfo:
    data = json.loads(_api(f"repos/{ref.owner}/{ref.repo}/pulls/{ref.number}"))
    head = data.get("head") or {}
    head_repo = (head.get("repo") or {}).get("full_name") or ref.slug
    return PRInfo(
        ref=ref,
        title=data.get("title", ""),
        body=data.get("body") or "",
        head_sha=head.get("sha", ""),
        head_ref=head.get("ref", ""),
        head_repo=head_repo,
        base_ref=(data.get("base") or {}).get("ref", ""),
        state=data.get("state", ""),
        changed_files=data.get("changed_files", 0),
    )


def get_file_diffs(ref: PRRef) -> list[FileDiff]:
    """Fetch per-file patches and parse them into FileDiff objects."""
    raw = _api(
        f"repos/{ref.owner}/{ref.repo}/pulls/{ref.number}/files",
        paginate=True,
        extra=["--slurp"],  # combine paginated arrays into one JSON array of pages
    )
    pages = json.loads(raw)
    # With --slurp + --paginate, gh returns a list of pages (each a list of files).
    files: list[dict] = []
    for page in pages:
        if isinstance(page, list):
            files.extend(page)
        elif isinstance(page, dict):
            files.append(page)
    diffs: list[FileDiff] = []
    for f in files:
        diffs.append(
            parse_patch(
                path=f.get("filename", ""),
                status=f.get("status", "modified"),
                patch=f.get("patch"),
                old_path=f.get("previous_filename"),
            )
        )
    return diffs


def clone_pr_worktree(info: PRInfo, *, depth: int = 1) -> str | None:
    """Clone the base repo and check out the PR head into a fresh temp dir.

    Returns the directory path (caller is responsible for cleanup), or ``None``
    if cloning fails — in which case reviewers fall back to diff-only context.
    """
    tmp = tempfile.mkdtemp(prefix="tally-pr-")
    repo_dir = os.path.join(tmp, "repo")
    ref = info.ref
    try:
        # Shallow clone of the base repo, then let gh fetch + check out the PR
        # head (it transparently handles forks).
        _run(
            ["gh", "repo", "clone", ref.slug, repo_dir, "--", f"--depth={depth}", "--no-single-branch"],
            timeout=300,
        )
        _run(["gh", "pr", "checkout", str(ref.number)], cwd=repo_dir, timeout=300)
        return repo_dir
    except GhError:
        # Retry once with a full clone (some PRs/forks need full history).
        shutil.rmtree(repo_dir, ignore_errors=True)
        try:
            _run(["gh", "repo", "clone", ref.slug, repo_dir], timeout=600)
            _run(["gh", "pr", "checkout", str(ref.number)], cwd=repo_dir, timeout=300)
            return repo_dir
        except GhError:
            shutil.rmtree(tmp, ignore_errors=True)
            return None


def post_review(
    ref: PRRef,
    *,
    commit_id: str,
    comments: list[dict],
    body: str,
    event: str = "COMMENT",
) -> dict:
    """Create a single PR review carrying all inline comments via ``gh api``.

    ``comments`` items are ``{path, line, side, body}``. Posting them as one
    review (rather than N standalone comments) is one network call and shows up
    as a single, coherent review on the PR.
    """
    payload: dict = {"event": event, "body": body, "comments": comments}
    if commit_id:
        payload["commit_id"] = commit_id

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(payload, fh)
        fh.flush()
        payload_path = fh.name
    try:
        out = _run(
            [
                "gh",
                "api",
                "--method",
                "POST",
                f"repos/{ref.owner}/{ref.repo}/pulls/{ref.number}/reviews",
                "--input",
                payload_path,
            ],
            timeout=120,
        )
        return json.loads(out) if out.strip() else {}
    finally:
        os.unlink(payload_path)
