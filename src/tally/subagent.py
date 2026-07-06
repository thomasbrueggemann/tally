"""A single review subagent: tiny system prompt, one report-back tool, clean context.

Each subagent is an independent OpenHands ``Conversation`` over a small slice of
the diff. Its only required output channel is the ``report`` tool, whose
arguments we capture into a per-subagent sink — nothing is parsed out of free
text. This is what keeps the design "report back, don't accumulate context":
every subagent starts empty, does one focused job, and hands back structured
findings.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic import Field

from openhands.sdk import Agent, Conversation, TextContent, Tool, register_tool
from openhands.sdk.event import MessageEvent
from openhands.sdk.tool import Action, Observation, ToolDefinition, ToolExecutor

from .findings import Finding, coerce_findings
from .llmconfig import LLMConfig
from .reviewers import BASE_SYSTEM_PROMPT, Dimension, build_task_message

# Sent when a small model "drops" the agentic protocol (answers in prose / stops
# without ever calling the tool). Re-sent for each bounded continuation attempt
# (see ``max_nudges``); kept firm and tiny so it steers without derailing.
NUDGE_MESSAGE = (
    "You did not call the `report` tool. Do not reply in prose. Call the "
    "`report` tool now with your findings as the `findings` list (use an empty "
    "list if there are no issues), then call `finish`."
)

_REPORT_DESC = (
    "Report all code-review findings for the given diff. Call exactly once, "
    "with an empty list if there are no issues."
)


class ReportAction(Action):
    findings: list[dict] = Field(
        default_factory=list,
        description=(
            "List of findings. Each: {path, line, severity, title, body}. "
            "line is the NEW-file line number shown in the diff."
        ),
    )


class ReportObservation(Observation):
    count: int = 0

    @property
    def to_llm_content(self) -> Sequence[TextContent]:
        return [TextContent(text=f"Recorded {self.count} finding(s). Now call `finish`.")]


@dataclass
class _Sink:
    """Shared capture point. ``called`` distinguishes "reported nothing" (a
    genuinely clean diff) from "never reported" (the model dropped the task)."""

    items: list[dict] = field(default_factory=list)
    called: bool = False


class _ReportExecutor(ToolExecutor):
    def __init__(self, sink: _Sink) -> None:
        self.sink = sink

    def __call__(self, action: ReportAction, conversation=None) -> ReportObservation:
        self.sink.called = True
        items = action.findings
        if isinstance(items, dict):  # tolerate a single dict from a small model
            items = [items]
        added = [x for x in (items or []) if isinstance(x, dict)]
        self.sink.items.extend(added)
        return ReportObservation(count=len(added))


class ReportTool(ToolDefinition):
    """The subagent's report-back channel. One instance per subagent, bound to its sink."""

    @classmethod
    def create(cls, conv_state=None, **params) -> Sequence["ReportTool"]:  # pragma: no cover
        raise NotImplementedError("Use _make_report_tool(sink) to create bound instances.")


_REPORT_TOOL_NAME = "report"


def report_tool_name() -> str:
    return _REPORT_TOOL_NAME


def _make_report_tool(sink: _Sink) -> ReportTool:
    return ReportTool(
        name=_REPORT_TOOL_NAME,
        description=_REPORT_DESC,
        action_type=ReportAction,
        observation_type=ReportObservation,
        executor=_ReportExecutor(sink),
    )


_JSON_FENCE = re.compile(r"```(?:json)?\s*(\[.*?\]|\{.*?\})\s*```", re.DOTALL)


def _assistant_text(conv) -> str:
    """Concatenate everything the model said in prose (across both turns)."""
    parts: list[str] = []
    try:
        events = list(conv.state.events)
    except Exception:
        return ""
    for e in events:
        if isinstance(e, MessageEvent):
            m = getattr(e, "llm_message", None)
            if m is not None and getattr(m, "role", None) == "assistant":
                for b in getattr(m, "content", None) or []:
                    t = getattr(b, "text", None)
                    if t:
                        parts.append(t)
    return "\n".join(parts)


def _findings_from_text(text: str) -> list[dict]:
    """Last-resort salvage: pull a JSON findings list out of a prose reply.

    Small models often ignore the tool and just print the answer. We try fenced
    ```json blocks first, then any bracketed JSON in the text.
    """
    if not text:
        return []
    candidates = [m.group(1) for m in _JSON_FENCE.finditer(text)]
    if not candidates:
        i, j = text.find("["), text.rfind("]")
        if 0 <= i < j:
            candidates.append(text[i : j + 1])
        i, j = text.find("{"), text.rfind("}")
        if 0 <= i < j:
            candidates.append(text[i : j + 1])
    for c in candidates:
        try:
            data = json.loads(c)
        except Exception:
            continue
        if isinstance(data, dict):
            data = data["findings"] if isinstance(data.get("findings"), list) else [data]
        if isinstance(data, list):
            out = [x for x in data if isinstance(x, dict)]
            if out:
                return out
    return []


@dataclass
class SubagentResult:
    findings: list[Finding] = field(default_factory=list)
    error: str | None = None
    steps: int = 0
    reported: bool = False  # the model actually called the report tool
    recovered: bool = False  # findings were salvaged from prose, not a tool call
    raw_items: list[dict] = field(default_factory=list)  # tool output before coercion
    # ^ lets a caller re-coerce differently (the altitude pass turns these into
    #   line-free Notes instead of line-anchored Findings).


def run_subagent(
    *,
    dimension: Dimension,
    annotated_diff: str,
    default_path: str | None,
    llm_config: LLMConfig,
    workspace: str,
    use_terminal: bool = False,
    max_iterations: int = 8,
    allow_recovery: bool = True,
    force_report_tool: bool = True,
    max_nudges: int = 2,
    on_step=None,
    task_message=None,
    temperature: float | None = None,
) -> SubagentResult:
    """Run one dimension over one diff slice and return structured findings.

    Control mechanisms for small/local models:
      * minimal toolset (report + finish only — no `think`) to limit wandering;
      * ``tool_choice`` forcing (``force_report_tool``): bind the model to the
        `report` tool at the provider level until it has actually reported, so it
        cannot answer in prose — prompting alone doesn't hold weak models;
      * up to ``max_nudges`` bounded continuations if the model never calls the
        tool (see the recovery block below for why a single step isn't enough);
      * prose salvage as a last resort so dropped-protocol answers aren't lost.

    The last three are layered fallbacks: forcing handles servers that honor
    ``tool_choice``; the nudges + salvage cover servers that ignore it.

    ``task_message`` lets a caller supply the opening user message instead of the
    default per-diff one — it's a callable ``(report_tool_name) -> str`` (used by
    the cross-file integration pass, which sends a manifest rather than a diff).
    """
    sink = _Sink()
    uid = uuid.uuid4().hex[:8]
    reg_name = f"tally_report_{uid}"
    register_tool(reg_name, _make_report_tool(sink))  # instance, not a callable factory

    tools = [Tool(name=reg_name)]
    if use_terminal:
        # Lets the agent read surrounding code in the cloned worktree for context.
        from openhands.tools.terminal import TerminalTool

        tools.append(Tool(name=TerminalTool.name))

    steps = {"n": 0}

    def _cb(event) -> None:
        steps["n"] += 1
        if on_step is not None:
            on_step(event, steps["n"])

    def _force_report():
        # Consulted before every completion: force the `report` tool until it has
        # been called, then release to the provider default so the model can call
        # `finish` and end the run cleanly.
        if sink.called:
            return None
        return {"type": "function", "function": {"name": report_tool_name()}}

    try:
        llm = llm_config.build(
            usage_id=f"{dimension.key}:{uid}",
            temperature=temperature,
            tool_choice=_force_report if force_report_tool else None,
        )
        agent = Agent(
            llm=llm,
            tools=tools,
            system_prompt=BASE_SYSTEM_PROMPT,
            # Drop the built-in `think` tool: one fewer way to stall instead of
            # acting. The agent still gets `finish` to end cleanly.
            include_default_tools=["FinishTool"],
        )
        conv = Conversation(
            agent=agent,
            workspace=workspace,
            visualizer=None,
            max_iteration_per_run=max_iterations,
            stuck_detection=True,
            callbacks=[_cb],
        )
        if task_message is not None:
            msg = task_message(report_tool_name())
        else:
            msg = build_task_message(dimension, annotated_diff, report_tool_name())
        conv.send_message(msg)
        conv.run()

        recovered = False
        if not sink.called and allow_recovery:
            # A prose (content) reply makes OpenHands mark the run FINISHED after
            # a single step — so a model that "thinks out loud" before acting is
            # cut off before it ever reaches the `report` tool. Rather than give
            # up (which triggers an expensive cold retry in the orchestrator),
            # nudge it to continue in the SAME conversation for a few rounds: this
            # keeps its own reasoning in context and is far cheaper than a fresh
            # attempt. With tool_choice forcing each nudged turn is a *forced*
            # `report`, so on a compliant server this lands on the first nudge.
            for _ in range(max(0, max_nudges)):
                try:
                    conv.send_message(NUDGE_MESSAGE)
                    conv.run()
                except Exception:
                    break
                if sink.called:
                    break
        if not sink.called:
            salvaged = _findings_from_text(_assistant_text(conv))
            if salvaged:
                sink.items.extend(salvaged)
                recovered = True

        try:
            conv.close()
        except Exception:
            pass
        findings = coerce_findings(dimension.key, sink.items, default_path)
        return SubagentResult(
            findings=findings, steps=steps["n"], reported=sink.called,
            recovered=recovered, raw_items=list(sink.items),
        )
    except Exception as e:  # local server down, timeout, protocol error, …
        return SubagentResult(
            findings=coerce_findings(dimension.key, sink.items, default_path),
            error=f"{type(e).__name__}: {e}",
            steps=steps["n"],
            reported=sink.called,
            raw_items=list(sink.items),
        )
