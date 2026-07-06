"""Deterministic, whole-PR *change manifest* for the cross-file integration pass.

The per-chunk reviewers each see only a small slice of the diff, so nothing ever
checks whether the changes *fit together across files* — a renamed function whose
callers weren't updated, a signature change a caller still uses the old way, a
removed symbol that's still referenced. Feeding a whole PR to a small local model
would blow its context, so instead the orchestrator does the heavy lifting in
plain Python and hands the model a tiny, pre-digested manifest:

  * which definitions each file **added** vs **removed/changed**, and
  * for every removed/changed symbol, the exact ``path:line`` sites where it is
    **still used** elsewhere in this same PR (computed from the diff).

That last part is the key: we don't ask the model to *find* cross-file problems
(it can't see the repo), we compute concrete leads deterministically and ask it
only to *judge* which are real. Deterministic recall, model precision — and the
context stays a few hundred characters even for a large PR.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .diff import FileDiff, LineKind, Side, is_code_file

# Definition *detectors*, applied to a stripped source line. These intentionally
# only need to recognise "this line defines a named symbol" and capture the name
# — they are not a parser. Over-matching slightly is harmless (more candidate
# leads); the cross-reference step and the model supply the precision.
_DEF_PATTERNS: list[tuple[re.Pattern[str], str, bool]] = [
    # (regex, kind, only_when_top_level)
    (re.compile(r"^(?:async\s+)?def\s+([A-Za-z_]\w*)"), "func", False),  # Python
    (re.compile(r"^(?:export\s+)?(?:default\s+)?(?:public\s+|private\s+|protected\s+"
                r"|internal\s+|static\s+|final\s+|abstract\s+|sealed\s+)*class\s+([A-Za-z_]\w*)"),
     "class", False),
    (re.compile(r"^(?:export\s+)?(?:public\s+|private\s+|protected\s+|internal\s+|abstract\s+)*"
                r"interface\s+([A-Za-z_]\w*)"), "type", False),
    (re.compile(r"^(?:export\s+)?(?:public\s+|private\s+|protected\s+|internal\s+)*"
                r"enum\s+([A-Za-z_]\w*)"), "type", False),
    (re.compile(r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)"),
     "func", False),  # JS/TS
    (re.compile(r"^(?:pub\s+)?(?:pub\([^)]*\)\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+([A-Za-z_]\w*)"),
     "func", False),  # Rust
    (re.compile(r"^(?:pub\s+)?(?:struct|enum|trait|union)\s+([A-Za-z_]\w*)"), "type", False),  # Rust
    (re.compile(r"^func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)"), "func", False),  # Go
    (re.compile(r"^(?:export\s+)?type\s+([A-Za-z_]\w*)"), "type", False),  # Go/TS
    # Bare const/let/var bindings are only a cross-file symbol when exported or at
    # module top level — otherwise they're locals and pure noise.
    (re.compile(r"^(?:export\s+)?(?:default\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*[:=]"),
     "binding", True),
]

# Common short identifiers aren't worth cross-referencing — too many false hits.
_MIN_XREF_NAME_LEN = 3


def detect_definition(text: str) -> tuple[str, str] | None:
    """Return ``(kind, name)`` if ``text`` defines a named symbol, else ``None``."""
    stripped = text.lstrip()
    indent = len(text) - len(stripped)
    for rx, kind, top_level_only in _DEF_PATTERNS:
        m = rx.match(stripped)
        if not m:
            continue
        if top_level_only and indent > 1 and not stripped.startswith("export"):
            continue  # an indented local binding; not a cross-file symbol
        return kind, m.group(1)
    return None


@dataclass
class Definition:
    name: str
    kind: str  # func | class | type | binding
    path: str
    line: int  # new-file line for added, old-file line for removed
    side: str  # RIGHT for added, LEFT for removed
    text: str  # the source line, stripped, for display


@dataclass
class FileChanges:
    path: str
    added: list[Definition] = field(default_factory=list)
    removed: list[Definition] = field(default_factory=list)  # removed or changed-in-place


@dataclass
class CrossRef:
    """A removed/changed symbol that is still referenced elsewhere in the PR."""

    name: str
    kind: str
    origin_path: str
    status: str  # "removed" | "changed"
    refs: list[tuple[str, int, str]] = field(default_factory=list)  # (path, new_line, text)
    also_added_in: list[str] = field(default_factory=list)  # files that (re)define it


@dataclass
class ChangeManifest:
    files: list[FileChanges] = field(default_factory=list)
    crossrefs: list[CrossRef] = field(default_factory=list)
    file_count: int = 0


def extract_definitions(fd: FileDiff) -> tuple[list[Definition], list[Definition]]:
    """Pull added and removed/changed definition lines out of one file's diff."""
    added: list[Definition] = []
    removed: list[Definition] = []
    for ln in fd.lines:
        if ln.kind is LineKind.ADD and ln.new_lineno is not None:
            d = detect_definition(ln.text)
            if d:
                added.append(Definition(d[1], d[0], fd.path, ln.new_lineno, Side.RIGHT.value, ln.text.strip()))
        elif ln.kind is LineKind.DEL and ln.old_lineno is not None:
            d = detect_definition(ln.text)
            if d:
                removed.append(Definition(d[1], d[0], fd.path, ln.old_lineno, Side.LEFT.value, ln.text.strip()))
    return added, removed


def _new_side_lines(fd: FileDiff) -> list[tuple[int, str]]:
    """Lines present in the new file (added + context) — the only valid RIGHT anchors."""
    return [
        (ln.new_lineno, ln.text)
        for ln in fd.lines
        if ln.new_lineno is not None and ln.kind in (LineKind.ADD, LineKind.CONTEXT)
    ]


def build_change_manifest(file_diffs: list[FileDiff], max_refs: int = 6) -> ChangeManifest:
    """Summarise added/removed definitions per file and cross-reference the ones
    that were removed or changed against everywhere they're still used in the PR.
    """
    # Symbol analysis is code-only: a name mentioned in a markdown changelog is
    # not a real reference, so prose files would only add false positives.
    reviewable = [fd for fd in file_diffs if fd.is_reviewable and is_code_file(fd.path)]
    files: list[FileChanges] = []
    new_lines: dict[str, list[tuple[int, str]]] = {}
    all_added: list[Definition] = []

    for fd in reviewable:
        added, removed = extract_definitions(fd)
        new_lines[fd.path] = _new_side_lines(fd)
        all_added.extend(added)
        if added or removed:
            files.append(FileChanges(path=fd.path, added=added, removed=removed))

    added_names_by_file: dict[str, set[str]] = {}
    for d in all_added:
        added_names_by_file.setdefault(d.path, set()).add(d.name)
    added_lines_by_name: dict[str, set[tuple[str, int]]] = {}
    files_adding_name: dict[str, set[str]] = {}
    for d in all_added:
        added_lines_by_name.setdefault(d.name, set()).add((d.path, d.line))
        files_adding_name.setdefault(d.name, set()).add(d.path)

    crossrefs: list[CrossRef] = []
    seen: set[tuple[str, str]] = set()  # (name, origin_path) — one xref per removed symbol
    for fc in files:
        for d in fc.removed:
            if len(d.name) < _MIN_XREF_NAME_LEN:
                continue
            key = (d.name, d.path)
            if key in seen:
                continue
            seen.add(key)
            status = "changed" if d.name in added_names_by_file.get(d.path, set()) else "removed"
            refs = _find_references(d.name, new_lines, added_lines_by_name.get(d.name, set()))
            if not refs:
                continue  # no concrete in-PR usage → nothing the model could verify
            also = sorted(files_adding_name.get(d.name, set()) - {d.path})
            crossrefs.append(CrossRef(
                name=d.name, kind=d.kind, origin_path=d.path,
                status=status, refs=refs[:max_refs], also_added_in=also,
            ))

    return ChangeManifest(files=files, crossrefs=crossrefs, file_count=len(reviewable))


def _find_references(
    name: str,
    new_lines: dict[str, list[tuple[int, str]]],
    exclude: set[tuple[str, int]],
) -> list[tuple[str, int, str]]:
    """Find new-file lines that use ``name`` as a whole word, minus its own def lines."""
    rx = re.compile(r"(?<![\w$])" + re.escape(name) + r"(?![\w$])")
    out: list[tuple[str, int, str]] = []
    for path, lines in new_lines.items():
        for lineno, text in lines:
            if (path, lineno) in exclude:
                continue
            if rx.search(text):
                out.append((path, lineno, text.strip()))
    return out


def has_cross_file_signal(manifest: ChangeManifest) -> bool:
    """Worth spending a subagent on only when ≥2 files changed and we found a
    concrete cross-file lead — otherwise the model would just speculate."""
    return manifest.file_count >= 2 and bool(manifest.crossrefs)


def has_altitude_signal(manifest: ChangeManifest) -> bool:
    """Worth an altitude pass only when the PR actually changes *structure* —
    i.e. at least one file added or removed/changed a definition. A change with no
    definitional footprint (pure edits inside existing bodies) gives the model
    nothing but a file list to reason about, which is exactly where a small model
    hallucinates design concerns."""
    return bool(manifest.files)


def render_manifest(m: ChangeManifest, max_defs_per_file: int = 10, max_refs: int = 6) -> str:
    """Render the manifest as a compact prompt for the integration subagent."""
    out: list[str] = [
        f"This pull request touches {m.file_count} files. Below are the code "
        "DEFINITIONS each file added or removed/changed, then COMPUTED "
        "CROSS-REFERENCES: where removed or changed symbols are still used "
        "elsewhere in this same PR.",
        "",
    ]
    for fc in m.files:
        if not fc.added and not fc.removed:
            continue
        out.append(f"## {fc.path}")
        if fc.removed:
            out.append("  removed / changed definitions:")
            for d in fc.removed[:max_defs_per_file]:
                out.append(f"    - {d.text}")
            if len(fc.removed) > max_defs_per_file:
                out.append(f"    - … (+{len(fc.removed) - max_defs_per_file} more)")
        if fc.added:
            out.append("  added definitions:")
            for d in fc.added[:max_defs_per_file]:
                out.append(f"    + {d.text}")
            if len(fc.added) > max_defs_per_file:
                out.append(f"    + … (+{len(fc.added) - max_defs_per_file} more)")
        out.append("")
    if m.crossrefs:
        out.append("## Cross-references (computed from this PR's diff)")
        for cr in m.crossrefs:
            extra = f" — also (re)defined in {', '.join(cr.also_added_in)}" if cr.also_added_in else ""
            out.append(f"  `{cr.name}` was {cr.status} in {cr.origin_path}{extra}; still used at:")
            for path, lineno, text in cr.refs[:max_refs]:
                out.append(f"    - {path}:{lineno}   {text}")
        out.append("")
    return "\n".join(out).rstrip()


def render_pr_summary(
    m: ChangeManifest,
    title: str | None = None,
    description: str | None = None,
    max_defs_per_file: int = 12,
    max_description_chars: int = 800,
) -> str:
    """Render a compact whole-PR *structural* summary for the altitude pass.

    Unlike ``render_manifest`` (which leads with computed cross-references for a
    mechanical consistency check), this leads with the author's stated intent and
    lists what each file structurally adds/removes — the material an altitude
    reviewer needs to judge whether the change's shape matches its goal. It stays
    a few hundred characters even for a large PR.
    """
    out: list[str] = []
    if title:
        out.append(f"Title: {title.strip()}")
    if description and description.strip():
        desc = description.strip()
        if len(desc) > max_description_chars:
            desc = desc[:max_description_chars].rstrip() + " …"
        out.append("Description:")
        out.append(desc)
    out.append("")
    out.append(
        f"This PR touches {m.file_count} file(s). Definitions added / removed per "
        "file (structural footprint only):"
    )
    out.append("")
    any_defs = False
    for fc in m.files:
        if not fc.added and not fc.removed:
            continue
        any_defs = True
        out.append(f"## {fc.path}")
        if fc.removed:
            out.append("  removed / changed:")
            for d in fc.removed[:max_defs_per_file]:
                out.append(f"    - {d.text}")
            if len(fc.removed) > max_defs_per_file:
                out.append(f"    - … (+{len(fc.removed) - max_defs_per_file} more)")
        if fc.added:
            out.append("  added:")
            for d in fc.added[:max_defs_per_file]:
                out.append(f"    + {d.text}")
            if len(fc.added) > max_defs_per_file:
                out.append(f"    + … (+{len(fc.added) - max_defs_per_file} more)")
        out.append("")
    if not any_defs:
        out.append("(no top-level definitions added or removed)")
    return "\n".join(out).rstrip()
