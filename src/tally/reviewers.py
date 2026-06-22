"""Review dimensions and the (intentionally tiny) prompts that drive them.

The system prompt is kept deliberately short so a small local model is not
overloaded with instructions. Everything that varies per task — the focus and
the diff — goes in the user message, and the report-back contract is the single
tool the agent is given.
"""

from __future__ import annotations

from dataclasses import dataclass

# Short, generic, reusable across every subagent. Keeps each context lean.
BASE_SYSTEM_PROMPT = (
    "You are a careful code reviewer. You are given a diff from a pull request. "
    "Find real, specific problems and report each one anchored to an exact line "
    "number shown in the diff. Be terse and concrete. Do not invent issues; if "
    "the code looks fine, report nothing. Always respond by calling a tool, "
    "never with prose."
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
            "Find logic errors: wrong conditions, off-by-one, null/None handling, "
            "incorrect operators, broken control flow, mishandled edge cases, "
            "race conditions, and incorrect error handling."
        ),
    ),
    Dimension(
        key="regressions",
        title="Regressions",
        focus=(
            "Find changes that could break existing behavior: altered function "
            "signatures or return types, removed/renamed symbols still used "
            "elsewhere, changed defaults, and behavior that callers may rely on."
        ),
    ),
    Dimension(
        key="code-quality",
        title="Code quality",
        focus=(
            "Find quality issues in the added code: unclear naming, dead code, "
            "missing input validation, poor structure, magic values, and obvious "
            "anti-patterns. Skip pure style nits a formatter would catch."
        ),
    ),
    Dimension(
        key="test-coverage",
        title="Test coverage",
        focus=(
            "Identify new or changed logic that lacks test coverage. Point at the "
            "specific untested branch, function, or edge case in the diff."
        ),
    ),
    Dimension(
        key="redundancy",
        title="Redundancy",
        focus=(
            "Find duplicated or redundant code: logic that repeats something "
            "already present, copy-paste blocks, and code that could reuse an "
            "existing helper instead of reimplementing it."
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


def build_combined_task_message(dimensions: list[Dimension], annotated_diff: str, report_tool: str) -> str:
    """Task message for --combined mode: one subagent covers all active dimensions.

    Each finding must include a ``category`` field so tally can attribute it to
    the right dimension in the GitHub review summary.
    """
    categories = "\n".join(f"  {d.key}: {d.focus}" for d in dimensions)
    valid_keys = " | ".join(d.key for d in dimensions)
    return f"""\
Review this diff for ALL of the following categories. For each finding, set the
"category" field to the matching category ID.

Categories:
{categories}

The diff below shows one or more changed files. Each line is prefixed with a
flag and its line number in the NEW file:
  `+<n>` = added line   ` <n>` = unchanged context   `-` = removed line

For every issue you find, record one finding with:
  - path: the file path (shown in the `### path` header above each file)
  - line: the exact NEW-file line number shown at the start of the line
  - severity: one of critical | high | medium | low | nit
  - category: one of {valid_keys}
  - title: a 3-8 word summary
  - body: 1-3 sentences explaining the problem and the fix

Only comment on lines that appear in the diff. Call the `{report_tool}` tool
exactly once with all findings (an empty list if none), then call `finish`.
Do not write any prose or explanation outside the tool call. Do not edit files.

=== DIFF ===
{annotated_diff}
"""


def build_task_message(dimension: Dimension, annotated_diff: str, report_tool: str) -> str:
    """The per-subagent user message: focus + reporting contract + the diff."""
    return f"""\
Review focus: {dimension.focus}

The diff below shows one or more changed files. Each line is prefixed with a
flag and its line number in the NEW file:
  `+<n>` = added line   ` <n>` = unchanged context   `-` = removed line

For every issue you find, record one finding with:
  - path: the file path (shown in the `### path` header above each file)
  - line: the exact NEW-file line number shown at the start of the line
  - severity: one of critical | high | medium | low | nit
  - title: a 3-8 word summary
  - body: 1-3 sentences explaining the problem and the fix

Only comment on lines that appear in the diff. Call the `{report_tool}` tool
exactly once with all findings (an empty list if none), then call `finish`.
Do not write any prose or explanation outside the tool call. Do not edit files.

=== DIFF ===
{annotated_diff}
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

Call the `{report_tool}` tool exactly once with all findings (an empty list if
the changes are consistent), then call `finish`. Never reply in prose.

=== CHANGE MANIFEST ===
{manifest}
"""
