"""Findings: the unit of work reported back by subagents and posted to GitHub."""

from __future__ import annotations

from dataclasses import dataclass

from .diff import FileDiff, Side

SEVERITIES = ("critical", "high", "medium", "low", "nit")
_SEV_RANK = {s: i for i, s in enumerate(SEVERITIES)}


@dataclass
class Finding:
    dimension: str  # which reviewer produced it (e.g. "logical-bugs")
    path: str
    line: int
    body: str
    severity: str = "medium"
    side: str = Side.RIGHT.value
    title: str = ""

    def normalized_severity(self) -> str:
        s = (self.severity or "medium").strip().lower()
        return s if s in _SEV_RANK else "medium"

    def comment_body(self) -> str:
        sev = self.normalized_severity().upper()
        head = f"**[{sev}] {self.dimension}**"
        if self.title:
            head += f" — {self.title}"
        return f"{head}\n\n{self.body.strip()}\n\n<sub>🔍 tally · local review</sub>"

    def dedupe_key(self) -> tuple[str, int, str]:
        return (self.path, self.line, self.side)


@dataclass
class Note:
    """A whole-PR observation with no single line to anchor to.

    The altitude/structure pass judges the shape of the change as a whole
    ("this PR does two unrelated things", "this abstraction duplicates X"), which
    rarely maps to one diff line. Notes render into the review *summary body*, not
    as inline comments, so they skip the line-anchoring pipeline entirely.
    """

    title: str
    body: str
    severity: str = "medium"

    def normalized_severity(self) -> str:
        s = (self.severity or "medium").strip().lower()
        return s if s in _SEV_RANK else "medium"


def coerce_notes(raw: list[dict]) -> list[Note]:
    """Turn the altitude subagent's loosely-typed tool output into Notes.

    Like ``coerce_findings`` but line/path-free: a note needs only a body. We
    still tolerate the many keys a small model reaches for, and ignore any
    ``path``/``line`` it volunteers (altitude findings are not line-anchored).
    """
    notes: list[Note] = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        body = (
            item.get("body")
            or item.get("comment")
            or item.get("message")
            or item.get("description")
            or item.get("detail")
            or ""
        )
        if not str(body).strip():
            continue
        notes.append(
            Note(
                title=str(item.get("title", "")).strip(),
                body=str(body).strip(),
                severity=str(item.get("severity", "medium")),
            )
        )
    return notes


def filter_min_severity(findings: list[Finding], min_severity: str | None) -> list[Finding]:
    """Drop findings weaker than ``min_severity`` (small models over-report nits)."""
    if not min_severity:
        return findings
    cutoff = _SEV_RANK.get(min_severity.lower())
    if cutoff is None:
        return findings
    return [f for f in findings if _SEV_RANK.get(f.normalized_severity(), 9) <= cutoff]


def coerce_findings(dimension: str, raw: list[dict], default_path: str | None) -> list[Finding]:
    """Turn loosely-typed tool output from a (small) local model into Findings.

    Tolerates the many ways a weak model phrases its JSON: ``line``/``lineno``/
    ``line_number``, ``body``/``comment``/``message``/``description``, etc.
    """
    findings: list[Finding] = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        path = item.get("path") or item.get("file") or item.get("filename") or default_path
        line = item.get("line", item.get("lineno", item.get("line_number")))
        body = (
            item.get("body")
            or item.get("comment")
            or item.get("message")
            or item.get("description")
            or item.get("detail")
            or ""
        )
        if path is None or line is None or not str(body).strip():
            continue
        try:
            line_i = int(line)
        except (TypeError, ValueError):
            continue
        side = str(item.get("side", Side.RIGHT.value)).upper()
        if side not in (Side.RIGHT.value, Side.LEFT.value):
            side = Side.RIGHT.value
        # In combined mode the model tags each finding with a "category" field.
        # Prefer that over the subagent's dimension key so the GitHub summary
        # groups findings correctly even when they all came from one agent.
        dim_label = str(item.get("category") or item.get("type") or dimension).strip() or dimension
        findings.append(
            Finding(
                dimension=dim_label,
                path=str(path),
                line=line_i,
                body=str(body),
                severity=str(item.get("severity", "medium")),
                side=side,
                title=str(item.get("title", "")).strip(),
            )
        )
    return findings


@dataclass
class ValidationResult:
    valid: list[Finding]
    snapped: list[Finding]  # line adjusted to nearest in-diff anchor
    dropped: list[tuple[Finding, str]]  # (finding, reason)


def validate_and_dedupe(
    findings: list[Finding], file_diffs: dict[str, FileDiff]
) -> ValidationResult:
    """Keep only findings anchored to a real diff line; snap near-misses; dedupe.

    GitHub rejects an entire review payload if *any* inline comment points off
    the diff, so this gate is what makes posting reliable.
    """
    valid: list[Finding] = []
    snapped: list[Finding] = []
    dropped: list[tuple[Finding, str]] = []
    seen: dict[tuple[str, int, str], Finding] = {}

    for f in findings:
        fd = file_diffs.get(f.path)
        if fd is None:
            # Tolerate path drift: match on basename if unique.
            matches = [d for p, d in file_diffs.items() if p.endswith("/" + f.path) or p == f.path]
            if len(matches) == 1:
                fd = matches[0]
                f.path = fd.path
            else:
                dropped.append((f, f"file '{f.path}' not in diff"))
                continue

        anchors = fd.anchors()
        if (f.line, f.side) in anchors:
            pass
        else:
            near = fd.nearest_anchor(f.line, f.side)
            if near is not None:
                f.line = near
                snapped.append(f)
            else:
                dropped.append((f, f"line {f.line} ({f.side}) not commentable in diff"))
                continue

        key = f.dedupe_key()
        existing = seen.get(key)
        if existing is None:
            seen[key] = f
            valid.append(f)
        else:
            # Merge duplicate comments on the same line from different reviewers.
            if f.dimension not in existing.body:
                existing.body = existing.body.rstrip() + f"\n\n---\n*{f.dimension}:* {f.body.strip()}"
            if _SEV_RANK.get(f.normalized_severity(), 9) < _SEV_RANK.get(
                existing.normalized_severity(), 9
            ):
                existing.severity = f.severity

    return ValidationResult(valid=valid, snapped=snapped, dropped=dropped)
