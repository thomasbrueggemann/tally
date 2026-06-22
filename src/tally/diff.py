"""Unified-diff parsing for precise inline PR comments.

GitHub's ``GET /repos/{owner}/{repo}/pulls/{n}/files`` endpoint returns, per
file, a ``patch`` string: the unified-diff body for that file (a sequence of
``@@`` hunks, with no ``diff --git`` / ``---`` / ``+++`` header lines).

We parse those hunks so we can:

1. Render an *annotated* diff where every commentable line is prefixed with the
   exact line number to cite — local models are bad at counting lines from
   ``@@`` headers, so we do the arithmetic for them.
2. Compute the set of valid comment *anchors* ``(line, side)``. GitHub rejects
   an entire review if any single inline comment points at a line that is not
   part of the diff, so we validate every finding against this set before
   posting.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

# Prose / generated files where the code-bug dimensions have nothing useful to
# do — reviewing them just burns local-model calls and tends to make small
# models drop the protocol ("no report"). Skipped from the fan-out by default.
_DOC_EXTENSIONS = {".md", ".markdown", ".rst", ".txt", ".adoc", ".org", ".tex"}
_LOCK_FILENAMES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "npm-shrinkwrap.json",
    "poetry.lock", "uv.lock", "pdm.lock", "cargo.lock", "gemfile.lock",
    "composer.lock", "go.sum", "flake.lock", "pubspec.lock", "podfile.lock",
}


def is_code_file(path: str) -> bool:
    """Whether ``path`` is worth handing to a code reviewer.

    Conservative on purpose: only clearly-prose docs and dependency lock files
    are excluded, so an unusual or extensionless source file is still reviewed.
    """
    name = path.rsplit("/", 1)[-1].lower()
    if name in _LOCK_FILENAMES or name.endswith(".lock"):
        return False
    dot = name.rfind(".")
    ext = name[dot:] if dot > 0 else ""
    return ext not in _DOC_EXTENSIONS


class Side(str, Enum):
    """Which side of the diff a line/comment lives on."""

    RIGHT = "RIGHT"  # the new file (added + context lines)
    LEFT = "LEFT"  # the old file (removed + context lines)


class LineKind(str, Enum):
    CONTEXT = "context"
    ADD = "add"
    DEL = "del"


@dataclass
class DiffLine:
    kind: LineKind
    text: str
    old_lineno: int | None  # line number in the old file (None for additions)
    new_lineno: int | None  # line number in the new file (None for deletions)


@dataclass
class FileDiff:
    path: str
    status: str  # added | modified | removed | renamed | ...
    lines: list[DiffLine] = field(default_factory=list)
    old_path: str | None = None
    too_large: bool = False  # patch omitted by GitHub (binary / huge)

    @property
    def is_reviewable(self) -> bool:
        return bool(self.lines) and self.status != "removed"

    @property
    def added_count(self) -> int:
        return sum(1 for ln in self.lines if ln.kind is LineKind.ADD)

    def anchors(self) -> set[tuple[int, str]]:
        """Valid ``(line, side)`` pairs that GitHub will accept as comment anchors.

        RIGHT side: added + context lines (they exist in the new file).
        LEFT side: removed lines (they exist only in the old file).
        """
        anchors: set[tuple[int, str]] = set()
        for ln in self.lines:
            if ln.new_lineno is not None and ln.kind in (LineKind.ADD, LineKind.CONTEXT):
                anchors.add((ln.new_lineno, Side.RIGHT.value))
            if ln.old_lineno is not None and ln.kind is LineKind.DEL:
                anchors.add((ln.old_lineno, Side.LEFT.value))
        return anchors

    def nearest_anchor(self, line: int, side: str = Side.RIGHT.value) -> int | None:
        """Snap a model-reported line to the closest valid anchor on ``side``.

        Local models occasionally cite a line that is just off (e.g. the blank
        line after the bug). Snapping to the nearest in-diff line keeps the
        comment useful instead of dropping it — but only within a small window.
        """
        candidates = [ln for (ln, sd) in self.anchors() if sd == side]
        if not candidates:
            return None
        best = min(candidates, key=lambda c: abs(c - line))
        return best if abs(best - line) <= 3 else None

    def annotated(self, max_lines: int = 1200) -> str:
        """Render a line-numbered diff for the model prompt.

        Format per line: ``<flag><newlineno> | <code>`` where ``flag`` is
        ``+`` (added), ``-`` (removed) or a space (context). Removed lines have
        no new-file number. The model is told to cite the number shown.
        """
        out: list[str] = []
        last_was_gap = False
        emitted = 0
        for ln in self.lines:
            if emitted >= max_lines:
                out.append("        | … (diff truncated for length)")
                break
            if ln.kind is LineKind.ADD:
                flag, num = "+", ln.new_lineno
            elif ln.kind is LineKind.DEL:
                flag, num = "-", None
            else:
                flag, num = " ", ln.new_lineno
            numtxt = f"{num:>5}" if num is not None else "    -"
            out.append(f"{flag}{numtxt} | {ln.text}")
            emitted += 1
            last_was_gap = False
        return "\n".join(out)


def parse_patch(path: str, status: str, patch: str | None, old_path: str | None = None) -> FileDiff:
    """Parse a single file's GitHub ``patch`` string into a :class:`FileDiff`."""
    fd = FileDiff(path=path, status=status, old_path=old_path)
    if not patch:
        fd.too_large = status not in ("removed",)
        return fd

    old_ln = new_ln = 0
    for raw in patch.splitlines():
        m = _HUNK_RE.match(raw)
        if m:
            old_ln = int(m.group(1))
            new_ln = int(m.group(3))
            continue
        if not raw:
            # An empty line inside a hunk is a context line (blank source line).
            fd.lines.append(DiffLine(LineKind.CONTEXT, "", old_ln, new_ln))
            old_ln += 1
            new_ln += 1
            continue
        marker, content = raw[0], raw[1:]
        if marker == "+":
            fd.lines.append(DiffLine(LineKind.ADD, content, None, new_ln))
            new_ln += 1
        elif marker == "-":
            fd.lines.append(DiffLine(LineKind.DEL, content, old_ln, None))
            old_ln += 1
        elif marker == "\\":
            # "\ No newline at end of file" — metadata, not a real line.
            continue
        else:  # ' ' context (and any stray lines)
            fd.lines.append(DiffLine(LineKind.CONTEXT, content, old_ln, new_ln))
            old_ln += 1
            new_ln += 1
    return fd
