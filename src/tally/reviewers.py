"""Review dimensions and the (intentionally tiny) prompts that drive them.

The system prompt is kept deliberately short so a small local model is not
overloaded with instructions. Everything that varies per task — the focus and
the diff — goes in the user message, and the report-back contract is the single
tool the agent is given.
"""

from __future__ import annotations

from dataclasses import dataclass

# Short, generic, reusable across every subagent. Keeps each context lean while
# fencing a small local model in: stay on the changed lines, prove every claim,
# and only ever speak by calling a tool.
BASE_SYSTEM_PROMPT = (
    "You are a senior code reviewer examining ONE pull-request diff. Work only "
    "from the lines shown. Reason carefully about what each changed line does, "
    "then report only concrete, high-confidence problems, each anchored to an "
    "exact line number in the diff. A few real issues beat many shallow guesses: "
    "if the code is correct, report nothing. Never invent problems, never review "
    "unchanged code, never explain yourself in prose — your ONLY way to answer "
    "is to call the `report` tool."
)


@dataclass(frozen=True)
class Dimension:
    key: str
    title: str
    focus: str  # one or two sentences telling the agent what to hunt for


DIMENSIONS: list[Dimension] = [
    Dimension(
        key="logical-bugs",
        title="Logical bugs",
        focus=(
            "logic errors in the changed code. Trace the data and control flow of "
            "each changed line and check: conditions and boolean operators, "
            "off-by-one and loop bounds, None/empty/zero cases, inverted or missing "
            "guards, unhandled exceptions, and races. Report a line only when you "
            "can name the concrete input that makes it misbehave."
        ),
    ),
    Dimension(
        key="regressions",
        title="Regressions",
        focus=(
            "changes that break existing callers. Compare old vs new behavior on "
            "each changed line: altered function signatures or return types, "
            "removed or renamed symbols, changed defaults, and contracts callers "
            "rely on. Assume callers you cannot see exist; report the exact change "
            "that would break them."
        ),
    ),
    Dimension(
        key="code-quality",
        title="Code quality",
        focus=(
            "clarity and safety defects in the added code: misleading names, dead "
            "or unreachable code, missing input validation, unchecked return "
            "values, magic values, and structural anti-patterns. Ignore pure "
            "formatting a linter would fix."
        ),
    ),
    Dimension(
        key="test-coverage",
        title="Test coverage",
        focus=(
            "new or changed logic with no matching test. Point at the specific "
            "untested branch, boundary, or error path in the diff — not the "
            "general absence of tests."
        ),
    ),
    Dimension(
        key="redundancy",
        title="Redundancy",
        focus=(
            "code that repeats logic already present: copy-pasted blocks, "
            "reimplemented helpers, and duplicated constants. Name what each "
            "finding duplicates and the existing code that should be reused."
        ),
    ),
]

DIMENSIONS_BY_KEY = {d.key: d for d in DIMENSIONS}

# Not part of the per-chunk fan-out: this one subagent sees a whole-PR change
# manifest (built in plain Python) instead of a diff slice, so it can reason
# about how files fit together without ever holding a large context.
INTEGRATION = Dimension(
    key="integration",
    title="Cross-file integration",
    focus="Whether changes across multiple files are mutually consistent.",
)

# Sentinel used when --combined collapses all dimensions into one subagent per chunk.
# The actual task message is built at runtime from the active dimension list.
COMBINED = Dimension(
    key="combined",
    title="Full review",
    focus="",  # unused — task message is built by build_combined_task_message()
)

# The "altitude" pass: one subagent judges the SHAPE of the whole change, not any
# single line. Like INTEGRATION it sees a computed whole-PR summary (never a raw
# diff), but where INTEGRATION checks mechanical consistency, this asks the design
# question — do the changes and their structure make sense the way they are. Its
# findings rarely map to one line, so they render into the review summary body as
# Notes rather than inline comments.
ALTITUDE = Dimension(
    key="altitude",
    title="Structure & design",
    focus="Whether the change is coherent and well-structured as a whole.",
)


def build_combined_task_message(dimensions: list[Dimension], annotated_diff: str, report_tool: str) -> str:
    """Task message for --combined mode: one subagent covers all active dimensions.

    Each finding must include a ``category`` field so tally can attribute it to
    the right dimension in the GitHub review summary.
    """
    categories = "\n".join(f"  {d.key}: {d.focus}" for d in dimensions)
    valid_keys = " | ".join(d.key for d in dimensions)
    return f"""\
Review this diff for problems in ANY of these categories. Tag each finding with
the "category" field it belongs to.

Categories:
{categories}

Method: read every added or changed line in order. For each, ask whether it
introduces a problem in any category above, and only report it if you can point
to the exact line and name what goes wrong.

Each diff line is prefixed with a flag and its line number in the NEW file:
  `+<n>` = added line   ` <n>` = unchanged context   `-` = removed line

Record one finding per issue:
  - path: the file path (from the `### path` header above each file)
  - line: the exact NEW-file line number shown at the start of the line
  - severity: one of critical | high | medium | low | nit
  - category: one of {valid_keys}
  - title: a 3-8 word summary
  - body: 1-3 sentences — the problem and the concrete fix

Rules: comment only on lines present in the diff; do not restate the diff, do not
edit files. Report a line once under its best-fitting category.

Your only output is the `{report_tool}` tool: call it exactly once with all
findings (an empty list if the code is clean), then call `finish`. Never reply in
prose.

=== DIFF ===
{annotated_diff}

Now call `{report_tool}` exactly once with your findings, then `finish`.
"""


def build_task_message(dimension: Dimension, annotated_diff: str, report_tool: str) -> str:
    """The per-subagent user message: a single sharp focus + a review method +
    the reporting contract + the diff. The method line pushes the model to read
    every changed line (depth) while the focus and rails keep it from drifting
    into other concerns."""
    return f"""\
Review this diff for ONE thing only — {dimension.focus}

Method: read every added or changed line in order. For each, decide whether it
introduces a problem of the kind above, and only report it if you can point to
the exact line and name what goes wrong. Ignore anything outside this focus.

Each diff line is prefixed with a flag and its line number in the NEW file:
  `+<n>` = added line   ` <n>` = unchanged context   `-` = removed line

Record one finding per issue:
  - path: the file path (from the `### path` header above each file)
  - line: the exact NEW-file line number shown at the start of the line
  - severity: one of critical | high | medium | low | nit
  - title: a 3-8 word summary
  - body: 1-3 sentences — the problem and the concrete fix

Rules: comment only on lines present in the diff; do not restate the diff, do not
edit files, do not report issues outside the focus.

Your only output is the `{report_tool}` tool: call it exactly once with all
findings (an empty list if the code is clean), then call `finish`. Never reply in
prose.

=== DIFF ===
{annotated_diff}

Now call `{report_tool}` exactly once with your findings, then `finish`.
"""


def build_integration_message(manifest: str, report_tool: str) -> str:
    """The cross-file pass: judge a pre-computed manifest, don't go hunting.

    The model is given concrete leads (symbols that were removed/changed and the
    exact sites still using them) and asked only to decide which are real breaks
    — it must not speculate about code it cannot see.
    """
    return f"""\
You are checking whether changes across MULTIPLE files in one pull request fit
together. You are NOT reviewing any single file's internals — only whether the
changes are mutually consistent.

Below is a per-file summary of added and removed/changed definitions, plus
COMPUTED CROSS-REFERENCES: exact places where a removed or changed symbol is
still used elsewhere in this PR. Each cross-reference is a concrete lead.

Report a finding ONLY when a change breaks a usage, for example:
  - a function/class/symbol was removed or renamed but is still called at a
    listed site (and is not re-defined elsewhere); or
  - a signature changed (parameters / return) but a listed call site still uses
    the old form.
Do NOT speculate about code that is not shown. If a symbol was moved (re-defined
in another file) and the listed usage still resolves, that is fine — report
nothing for it.

For each real problem, record one finding anchored to the USE site:
  - path: the file path of the use site (from the cross-references)
  - line: the exact line number shown for that use site
  - severity: one of critical | high | medium | low | nit
  - title: a 3-8 word summary
  - body: 1-3 sentences naming the symbol and what no longer matches

Your only output is the `{report_tool}` tool: call it exactly once with all
findings (an empty list if the changes are consistent), then call `finish`. Never
reply in prose.

=== CHANGE MANIFEST ===
{manifest}

Now call `{report_tool}` exactly once with your findings, then `finish`.
"""


def build_altitude_message(summary: str, report_tool: str) -> str:
    """The altitude pass: judge the whole change's shape from a computed summary.

    Deliberately the opposite of the line-anchored dimensions — the model is
    asked to step back and assess coherence and structure, and to stay silent
    unless it sees a concrete, high-confidence design problem. It is fed a small
    per-PR summary (intent + each file's added/removed definitions), never a raw
    diff, so its context stays tiny. Findings carry no line number.
    """
    return f"""\
Step back from individual lines and judge this pull request as a WHOLE. You are
not hunting line-level bugs — other reviewers do that. Your one question: do these
changes, and the way they are structured, make sense together?

Below is a summary of the PR's stated intent and, per file, the definitions it
adds and removes/changes. Reason about the shape of the change and report a
concern only when you can name it concretely and are confident it is real. Look
for things like:
  - the PR doing several unrelated things that should be separate changes;
  - logic placed in the wrong layer or module (e.g. a concern that belongs
    elsewhere);
  - a new abstraction that does not earn its keep, or that duplicates a concept
    already defined elsewhere in this PR under a different name;
  - a materially simpler structure that would achieve the same goal.

If the change is coherent and reasonably structured, report NOTHING — an empty
list is the expected answer for most PRs. Do not invent problems, do not restate
what the PR does, and do not repeat line-level bugs.

Record one finding per distinct concern (these are whole-PR observations — do NOT
attach a line number):
  - severity: one of critical | high | medium | low | nit
  - title: a 3-8 word summary of the structural concern
  - body: 1-3 sentences — the concern and a concrete structural suggestion

Your only output is the `{report_tool}` tool: call it exactly once with all
findings (an empty list if the structure is sound), then call `finish`. Never
reply in prose.

=== PULL REQUEST SUMMARY ===
{summary}

Now call `{report_tool}` exactly once with your findings, then `finish`.
"""
