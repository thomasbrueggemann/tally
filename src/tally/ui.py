"""Interactive Textual TUI for the tally review status board.

Overview screen: running / queued / completed tasks in three sections,
keyboard-navigable with j/k or arrow keys, Enter to drill in.

Detail screen: step-by-step trace for one subagent (Claude-Code-like),
scrollable, Escape to go back.

Threading model:
  - TallyApp runs in the main thread (textual asyncio event loop)
  - Orchestration runs in a background thread (ThreadPoolExecutor inside)
  - StatusBoard is shared state, protected by a lock
  - Textual polls the board via set_interval at 8 fps
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import NamedTuple

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import Footer, Header, RichLog

console = Console()

# ── State display ──────────────────────────────────────────────────────────────

_STATE_LABEL = {
    "pending": ("·", "queued", "dim"),
    "running": ("●", "running", "yellow"),
    "done": ("✓", "done", "green"),
    "empty": ("✓", "clean", "green"),
    "noreport": ("⚠", "no report", "yellow"),
    "failed": ("✗", "failed", "red"),
}
_DONE_STATES = {"done", "empty", "noreport", "failed"}

# Severity → accent colour, used when listing report() findings.
_SEV_STYLE = {
    "critical": "bold red",
    "high": "red",
    "medium": "yellow",
    "low": "cyan",
    "nit": "dim",
}

# How much of each captured event we keep. The detail view scrolls, so these
# only exist to stop a pathological model response from ballooning memory —
# they are deliberately generous so tool calls and reasoning read in full.
_MAX_TEXT = 8000     # per action thought / observation / assistant message
_MAX_PROMPT = 24000  # the opening task message carries the whole diff slice

# Rendering caps for the transcript (kept navigable without hiding real content).
_MAX_BODY_LINES = 80     # max lines shown for one reasoning/observation block
_MAX_DIFF_LINES = 60     # max diff lines echoed in the prompt block (full diff is in the PR)
_MAX_FINDINGS_SHOWN = 20  # max findings listed under a single report() call

# Claude-Code transcript glyphs: ⏺ opens a turn (message / tool call),
# ⎿ hangs a result or finding beneath it.
_TURN = "⏺"
_BRANCH = "⎿"


def _fmt_elapsed(seconds: float | None) -> str:
    """Format a monotonic-clock duration as ``M:SS`` (``H:MM:SS`` past an hour)."""
    if seconds is None or seconds < 0:
        return ""
    total = int(seconds)
    m, s = divmod(total, 60)
    if m >= 60:
        h, m = divmod(m, 60)
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def _progress_bar(done: int, total: int, width: int = 34) -> Text:
    """A unicode fill bar. Green once everything is finished, else cyan."""
    if total <= 0:
        return Text("░" * width, style="dim")
    filled = round(width * done / total)
    filled = max(0, min(width, filled))
    style = "green" if done >= total else "cyan"
    bar = Text()
    bar.append("█" * filled, style=style)
    bar.append("░" * (width - filled), style="grey37")
    return bar


# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class StepRecord:
    kind: str        # "action" | "observation" | "message" | "error"
    label: str       # tool name or role
    content: str     # thought text (action) or result text (observation/message)
    detail: str = "" # raw action JSON for "action" kind; empty otherwise
    step_num: int = 0  # set by StatusBoard.append_step, sequential in filtered log


@dataclass
class TaskRow:
    task_id: str
    dimension: str
    scope: str
    state: str = "pending"
    steps: int = 0
    findings: int = 0
    note: str = ""
    started_at: float | None = None  # monotonic clock, stamped on first "running"
    ended_at: float | None = None    # monotonic clock, stamped on first terminal state

    def elapsed(self) -> str:
        """``M:SS`` wall time from first-running to done (or now, if still running)."""
        if self.started_at is None:
            return ""
        end = self.ended_at if self.ended_at is not None else time.monotonic()
        return _fmt_elapsed(end - self.started_at)


@dataclass
class StatusBoard:
    rows: dict[str, TaskRow] = field(default_factory=dict)
    _step_log: dict[str, list[StepRecord]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, task_id: str, dimension: str, scope: str) -> None:
        with self._lock:
            self.rows[task_id] = TaskRow(task_id=task_id, dimension=dimension, scope=scope)
            self._step_log[task_id] = []

    def update(self, task_id: str, **kw) -> None:
        with self._lock:
            row = self.rows.get(task_id)
            if row is None:
                return
            for k, v in kw.items():
                setattr(row, k, v)
            # Derive per-task timing from state transitions so the orchestrator
            # doesn't have to thread timestamps through every update() call.
            new_state = kw.get("state")
            if new_state == "running" and row.started_at is None:
                row.started_at = time.monotonic()
            elif new_state in _DONE_STATES and row.ended_at is None:
                row.ended_at = time.monotonic()

    def reset_for_rerun(self, task_id: str) -> None:
        """Clear a finished task's state and step log so a manual retry starts
        from a clean slate — fresh transcript, fresh timing, back in the queue."""
        with self._lock:
            row = self.rows.get(task_id)
            if row is None:
                return
            row.state = "pending"
            row.steps = 0
            row.findings = 0
            row.note = "queued for retry"
            row.started_at = None
            row.ended_at = None
            self._step_log[task_id] = []

    def bump_step(self, task_id: str) -> None:
        """Increment the raw event counter shown in the overview."""
        with self._lock:
            row = self.rows.get(task_id)
            if row:
                row.steps += 1

    def append_step(self, task_id: str, record: StepRecord) -> None:
        """Log one meaningful step to the detail view (does not touch row.steps)."""
        with self._lock:
            log = self._step_log.get(task_id)
            if log is not None:
                record.step_num = len(log) + 1
                log.append(record)

    # Keep old name for callers that haven't been updated yet
    def record_step(self, task_id: str, record: StepRecord) -> None:
        self.append_step(task_id, record)

    def get_steps(self, task_id: str) -> list[StepRecord]:
        with self._lock:
            return list(self._step_log.get(task_id, []))

    def snapshot(self) -> list[TaskRow]:
        with self._lock:
            return list(self.rows.values())

    def render(self) -> Table:
        """Rich table for the non-interactive (rich.live) path."""
        rows = self.snapshot()
        table = Table(title="tally · local PR review", expand=True, title_style="bold")
        table.add_column("dimension", style="cyan", no_wrap=True)
        table.add_column("scope")
        table.add_column("status", no_wrap=True)
        table.add_column("steps", justify="right", no_wrap=True)
        table.add_column("findings", justify="right", no_wrap=True)
        table.add_column("note", style="dim")
        for r in rows:
            icon, label, style = _STATE_LABEL.get(r.state, (r.state, r.state, "white"))
            table.add_row(
                r.dimension,
                r.scope,
                Text(f"{icon} {label}", style=style),
                str(r.steps or ""),
                str(r.findings) if r.state in _DONE_STATES else "",
                r.note,
            )
        done = sum(1 for r in rows if r.state in _DONE_STATES)
        table.caption = f"{done}/{len(rows)} subagents finished"
        return table


def live(board: StatusBoard) -> Live:
    """Rich Live context for the non-interactive fallback path."""
    return Live(board.render(), console=console, refresh_per_second=8, transient=False)


# ── Step extraction helper (used by subagent.py) ──────────────────────────────

def extract_step_record(event) -> StepRecord | None:
    """Turn an OpenHands event into a StepRecord, or None if not worth showing.

    Recorded, in the order a subagent produces them:
      * the opening user MessageEvent — the task prompt + diff ("prompt");
      * ActionEvent — tool calls, with the model's reasoning and raw arguments;
      * ObservationBaseEvent — tool results ("observation") or errors ("error");
      * assistant-role MessageEvent — prose the model wrote without a tool call.
    System messages, state updates, token events, and streaming deltas are
    discarded. Content is captured generously (the detail view scrolls) so tool
    calls and prompts read in full, with only a pathological upper bound applied.
    """
    try:
        from openhands.sdk.event import ActionEvent, MessageEvent, ObservationBaseEvent  # type: ignore

        if isinstance(event, ActionEvent):
            tool = event.tool_name or "tool"
            thought = " ".join(
                t.text for t in (event.thought or []) if hasattr(t, "text") and t.text
            )
            detail = ""
            if event.action:
                try:
                    raw = event.action.model_dump(exclude_none=True, exclude_unset=True)
                    for key in ("tool_call_id", "source", "id"):
                        raw.pop(key, None)
                    if raw:
                        detail = json.dumps(raw, indent=2)
                except Exception:
                    pass
            return StepRecord("action", tool, thought[:_MAX_TEXT], detail=detail)

        if isinstance(event, ObservationBaseEvent):
            tool = event.tool_name or "tool"
            if hasattr(event, "error"):
                return StepRecord("error", tool, str(event.error)[:_MAX_TEXT])
            if hasattr(event, "observation"):
                try:
                    texts = [
                        c.text
                        for c in event.observation.to_llm_content
                        if hasattr(c, "text") and c.text
                    ]
                    content = " ".join(texts)[:_MAX_TEXT]
                except Exception:
                    content = ""
                return StepRecord("observation", tool, content)
            return None

        if isinstance(event, MessageEvent):
            role = getattr(event.llm_message, "role", "")
            texts = [
                c.text
                for c in (event.llm_message.content or [])
                if hasattr(c, "text") and c.text
            ]
            content = "\n".join(texts).strip()
            if not content:
                return None  # skip empty messages
            if role == "user":
                # The opening task message (focus + diff) or a mid-run nudge.
                return StepRecord("prompt", "task", content[:_MAX_PROMPT])
            if role == "assistant":
                return StepRecord("message", "thinking", content[:_MAX_TEXT])
            return None  # system messages, etc.

    except Exception:
        pass

    return None  # unknown event type — skip


# ── Summary banner ─────────────────────────────────────────────────────────────

class SummaryBar(Widget):
    """A fixed-height overview banner: PR, live progress bar and state tally."""

    DEFAULT_CSS = """
    SummaryBar {
        height: 6;
        padding: 0 1;
    }
    """

    def __init__(self, board: StatusBoard, pr_slug: str = "", pr_subject: str = "") -> None:
        super().__init__()
        self._board = board
        self._pr_slug = pr_slug
        self._pr_subject = pr_subject

    def on_mount(self) -> None:
        self.set_interval(1 / 8, self.refresh)

    def render(self) -> Panel:
        rows = self._board.snapshot()
        total = len(rows)
        running = sum(1 for r in rows if r.state == "running")
        queued = sum(1 for r in rows if r.state == "pending")
        terminal = sum(1 for r in rows if r.state in _DONE_STATES)
        failed = sum(1 for r in rows if r.state == "failed")
        findings = sum(r.findings for r in rows if r.state in _DONE_STATES)

        title = Text()
        title.append(self._pr_slug or "—", style="bold")
        if self._pr_subject:
            title.append("  ·  ", style="dim")
            title.append(self._pr_subject, style="italic")

        progress = Text.assemble(_progress_bar(terminal, total), ("  ", ""))
        progress.append(f"{terminal}/{total} subagents", style="bold")
        if findings:
            noun = "finding" if findings == 1 else "findings"
            progress.append("  ·  ", style="dim")
            progress.append(f"{findings} {noun}", style="magenta")

        tally = Text()
        tally.append(f"● {running} running", style="yellow")
        tally.append("     ")
        tally.append(f"· {queued} queued", style="dim")
        tally.append("     ")
        tally.append(f"✓ {terminal - failed} done", style="green")
        if failed:
            tally.append("     ")
            tally.append(f"✗ {failed} failed", style="red")

        body = Group(title, Text(""), progress, tally)
        return Panel(
            body,
            title="tally · local PR review",
            title_align="left",
            border_style="cyan",
            padding=(0, 1),
        )


# ── Overview widget ────────────────────────────────────────────────────────────

class _TaskEntry(NamedTuple):
    is_header: bool
    task_id: str | None  # None for section headers
    header_label: str    # "" acts as a blank spacer row


def _row_status(row: "TaskRow") -> Text:
    """A single concise, coloured status cell for one task in the overview."""
    st = row.state
    if st == "running":
        t = Text(f"step {row.steps}", style="yellow")
        if row.note:
            t.append(f"  ·  {row.note}", style="dim")
        return t
    if st == "pending":
        return Text("")
    if st == "failed":
        t = Text("failed", style="red")
        if row.note:
            t.append(f"  ·  {row.note}", style="dim")
        return t
    if row.findings:
        noun = "finding" if row.findings == 1 else "findings"
        t = Text(f"{row.findings} {noun}", style="green")
        if row.note:
            t.append(f"  ·  {row.note}", style="dim")
        return t
    if st == "empty":
        return Text("clean", style="green")
    if st == "noreport":
        t = Text("no report", style="yellow")
        if row.note:
            t.append(f"  ·  {row.note}", style="dim")
        return t
    return Text(row.note, style="dim")


class OverviewWidget(Widget, can_focus=True):
    """Scrollable three-section task list with keyboard navigation."""

    DEFAULT_CSS = """
    OverviewWidget {
        height: 1fr;
    }
    """

    def __init__(self, board: StatusBoard) -> None:
        super().__init__()
        self._board = board
        self._selected_id: str | None = None
        self._entries: list[_TaskEntry] = []
        self._selectable: list[str] = []  # task_ids in display order

    def on_mount(self) -> None:
        self.set_interval(1 / 8, self._tick)

    def _tick(self) -> None:
        self._rebuild()
        self.refresh()

    def _rebuild(self) -> None:
        rows = self._board.snapshot()
        running = [r for r in rows if r.state == "running"]
        queued = [r for r in rows if r.state == "pending"]
        done = [r for r in rows if r.state in _DONE_STATES]

        entries: list[_TaskEntry] = []
        selectable: list[str] = []

        for label, group in [("Running", running), ("Queued", queued), ("Completed", done)]:
            if not group:
                continue
            if entries:  # blank spacer above every section after the first
                entries.append(_TaskEntry(True, None, ""))
            entries.append(_TaskEntry(True, None, label.upper()))
            for r in group:
                entries.append(_TaskEntry(False, r.task_id, ""))
                selectable.append(r.task_id)

        self._entries = entries
        self._selectable = selectable

        if self._selected_id not in selectable:
            self._selected_id = selectable[0] if selectable else None

    def render(self) -> Table:
        rows_by_id = {r.task_id: r for r in self._board.snapshot()}
        table = Table(
            show_header=False,
            box=None,
            padding=(0, 1),
            expand=True,
            caption_style="dim",
        )
        table.add_column(width=4, no_wrap=True)                    # cursor + icon
        table.add_column(no_wrap=True)                             # dimension
        table.add_column(no_wrap=True, overflow="ellipsis")       # scope
        table.add_column(no_wrap=True, overflow="ellipsis")       # status
        table.add_column(justify="right", width=7, no_wrap=True)  # elapsed

        for entry in self._entries:
            if entry.is_header:
                if not entry.header_label:
                    table.add_row("", "", "", "", "")  # spacer
                else:
                    table.add_row("", Text(entry.header_label, style="bold dim"),
                                  "", "", "")
                continue

            row = rows_by_id.get(entry.task_id or "")
            if row is None:
                continue

            icon, _, style = _STATE_LABEL.get(row.state, ("·", row.state, "white"))
            is_selected = row.task_id == self._selected_id
            row_style = "reverse" if is_selected else ""
            cursor = "▶ " if is_selected else "  "

            table.add_row(
                Text(cursor + icon, style=style),
                Text(row.dimension, style="bold" if is_selected else "cyan"),
                Text(row.scope, style="" if is_selected else "dim"),
                _row_status(row),
                Text(row.elapsed(), style="dim"),
                style=row_style,
            )

        if self._selectable:
            table.caption = "↑↓ / j k  navigate      ↵  open session      r  retry      q  quit"
        return table

    def on_key(self, event) -> None:
        key = event.key
        sel = self._selectable
        if not sel:
            return

        cur = self._selected_id
        cur_idx = sel.index(cur) if cur in sel else 0

        if key in ("up", "k"):
            self._selected_id = sel[max(0, cur_idx - 1)]
            self.refresh()
            event.stop()
        elif key in ("down", "j"):
            self._selected_id = sel[min(len(sel) - 1, cur_idx + 1)]
            self.refresh()
            event.stop()
        elif key in ("enter", "right"):
            if self._selected_id:
                self.app.push_screen(DetailScreen(self._selected_id, self._board))
            event.stop()


# ── Detail screen ──────────────────────────────────────────────────────────────

class SessionHeader(Widget):
    """The card at the top of a session: dimension · scope, state, elapsed."""

    def __init__(self, board: StatusBoard, task_id: str) -> None:
        super().__init__()
        self._board = board
        self._task_id = task_id

    def on_mount(self) -> None:
        self.set_interval(1 / 8, self.refresh)

    def render(self) -> Panel:
        with self._board._lock:
            row = self._board.rows.get(self._task_id)
        if row is None:
            return Panel(Text("…"), border_style="cyan", padding=(0, 1))

        icon, label, style = _STATE_LABEL.get(row.state, ("·", row.state, "white"))
        grid = Table.grid(expand=True)
        grid.add_column(justify="left", ratio=1)
        grid.add_column(justify="right", no_wrap=True)

        left = Text(f"{icon} {label}", style=style)
        right = Text()
        if row.state in _DONE_STATES and row.state not in ("failed", "noreport"):
            noun = "finding" if row.findings == 1 else "findings"
            right.append(f"{row.findings} {noun}", style="dim")
            right.append("   ·   ", style="dim")
        right.append(f"{row.steps} steps", style="dim")
        el = row.elapsed()
        if el:
            right.append("   ·   ", style="dim")
            right.append(f"elapsed {el}", style="dim")
        grid.add_row(left, right)

        border = {
            "done": "green", "empty": "green",
            "failed": "red", "noreport": "yellow",
        }.get(row.state, "cyan")
        return Panel(
            grid,
            title=f"{row.dimension} · {row.scope}",
            title_align="left",
            border_style=border,
            padding=(0, 1),
        )


class DetailScreen(Screen):
    """Full-screen session transcript for one subagent. Esc goes back."""

    BINDINGS = [
        Binding("escape", "pop_screen", "Back"),
        Binding("left", "pop_screen", ""),
        Binding("r", "rerun", "Retry"),
    ]

    DEFAULT_CSS = """
    DetailScreen {
        layers: base;
    }
    SessionHeader {
        height: 3;
        padding: 0 1;
    }
    RichLog {
        height: 1fr;
        border: none;
        padding: 1 1;
    }
    """

    def __init__(self, task_id: str, board: StatusBoard) -> None:
        super().__init__()
        self._task_id = task_id
        self._board = board
        self._shown = 0
        self._summary_written = False

    def compose(self) -> ComposeResult:
        yield SessionHeader(self._board, self._task_id)
        yield RichLog(id="steplog", markup=False, highlight=False, wrap=True)
        yield Footer()

    def on_mount(self) -> None:
        self._flush_steps()
        self.set_interval(1 / 8, self._tick)

    def _task_row(self) -> TaskRow | None:
        with self._board._lock:
            return self._board.rows.get(self._task_id)

    def _flush_steps(self) -> None:
        steps = self._board.get_steps(self._task_id)
        log: RichLog = self.query_one("#steplog")  # type: ignore
        if len(steps) < self._shown:
            # The step log shrank — the task was reset for a manual retry.
            # Wipe the transcript and re-render the fresh run from the top.
            log.clear()
            self._shown = 0
            self._summary_written = False
        for i, step in enumerate(steps[self._shown:]):
            _write_step(log, step, first=(self._shown == 0 and i == 0))
        self._shown = len(steps)

    def _maybe_write_summary(self) -> None:
        """Once the task reaches a terminal state, append a closing summary."""
        if self._summary_written:
            return
        row = self._task_row()
        if row is None or row.state not in _DONE_STATES:
            return
        log: RichLog = self.query_one("#steplog")  # type: ignore
        icon, label, style = _STATE_LABEL.get(row.state, ("·", row.state, "white"))
        log.write(Text(""))
        log.write(Text("  " + "─" * 60, style="grey37"))
        summ = Text("  ")
        summ.append(f"{icon} {label}", style=style)
        if row.state not in ("failed", "noreport"):
            noun = "finding" if row.findings == 1 else "findings"
            summ.append(f"   ·   {row.findings} {noun}", style="dim")
        summ.append(f"   ·   {row.steps} steps", style="dim")
        el = row.elapsed()
        if el:
            summ.append(f"   ·   {el}", style="dim")
        log.write(summ)
        self._summary_written = True

    def _tick(self) -> None:
        self._flush_steps()
        self._maybe_write_summary()

    def action_pop_screen(self) -> None:
        self.app.pop_screen()

    def action_rerun(self) -> None:
        self.app.rerun_task(self._task_id)  # type: ignore[attr-defined]


def _write_step(log: RichLog, step: StepRecord, *, first: bool = False) -> None:
    """Render one subagent turn, Claude-Code style.

    A turn that opens a new thought — the task prompt, the model's reasoning, or
    a tool call — is led by ``⏺`` and preceded by a blank line. Its results and
    errors hang directly beneath with a ``⎿`` branch and no blank line, so a
    call and its output read as one connected unit.
    """
    if step.kind in ("prompt", "message", "action") and not first:
        log.write(Text(""))

    if step.kind == "prompt":
        _write_prompt(log, step.content)
    elif step.kind == "message":
        _write_bullet(log, step.content, dot_style="bold white", text_style="white")
    elif step.kind == "action":
        _write_action(log, step.label, step.detail)
    elif step.kind == "observation":
        _write_result(log, step.content)
    elif step.kind == "error":
        _write_error(log, step.content)


def _branch(text: str, style: str = "dim", *, branch_style: str = "grey37") -> Text:
    """One ``⎿ …`` result line, hung two columns under the ⏺ it belongs to."""
    return Text.assemble((f"  {_BRANCH} ", branch_style), (text, style))


def _write_bullet(log: RichLog, text: str, *, dot_style: str, text_style: str) -> None:
    """A ``⏺``-led block: first line beside the dot, the rest aligned under it."""
    lines = text.strip().splitlines()
    if not lines:
        return
    log.write(Text.assemble((f"{_TURN} ", dot_style), (lines[0], text_style)))
    for ln in lines[1:_MAX_BODY_LINES]:
        log.write(Text("  " + ln, style=text_style))
    if len(lines) > _MAX_BODY_LINES:
        log.write(Text(f"  … +{len(lines) - _MAX_BODY_LINES} more lines", style="dim"))


def _write_action(log: RichLog, label: str, detail: str) -> None:
    """A tool call: ``⏺ tool(summary)`` with the full arguments as ⎿ children."""
    summary, children = _format_tool_call(label, detail)
    head = Text.assemble((f"{_TURN} ", "bold cyan"), (label, "bold"))
    if summary:
        head.append("(", style="dim")
        head.append(summary, style="cyan")
        head.append(")", style="dim")
    log.write(head)
    for child in children:
        log.write(child)


def _write_result(log: RichLog, content: str) -> None:
    """A tool result, hung under its call as ``⎿ …``."""
    lines = [ln for ln in content.strip().splitlines() if ln.strip()]
    if not lines:
        return
    log.write(_branch(lines[0], "dim"))
    for ln in lines[1:_MAX_BODY_LINES]:
        log.write(Text("     " + ln, style="dim"))
    if len(lines) > _MAX_BODY_LINES:
        log.write(Text(f"     … +{len(lines) - _MAX_BODY_LINES} more lines", style="dim"))


def _write_error(log: RichLog, content: str) -> None:
    """A tool error, hung under its call as a red ``⎿ …``."""
    lines = content.strip().splitlines() or [content.strip()]
    log.write(Text.assemble((f"  {_BRANCH} ", "red"), (lines[0], "red")))
    for ln in lines[1:_MAX_BODY_LINES]:
        log.write(Text("     " + ln, style="red"))


def _write_prompt(log: RichLog, text: str) -> None:
    """Render the opening task message like a Claude-Code user turn: the
    instructions with a ``>`` gutter, then the diff (or change manifest) as a
    syntax-highlighted, scrollable block."""
    head, payload, lang, kind = text, "", "text", ""
    for marker, mlang, mkind in (
        ("=== DIFF ===", "diff", "diff"),
        ("=== CHANGE MANIFEST ===", "text", "change manifest"),
    ):
        before, sep, after = text.partition(marker)
        if sep:
            head, payload, lang, kind = before, after, mlang, mkind
            break

    head_lines = head.strip().splitlines()
    if head_lines:
        log.write(Text.assemble(("> ", "bold cyan"), (head_lines[0], "bold")))
        for ln in head_lines[1:]:
            log.write(Text("  " + ln, style="dim") if ln.strip() else Text(""))

    payload = payload.strip()
    if not payload:
        return
    plines = payload.splitlines()
    shown = "\n".join(plines[:_MAX_DIFF_LINES])
    log.write(Text(""))
    log.write(Text(f"  {kind}", style="dim"))
    try:
        from rich.syntax import Syntax

        log.write(
            Syntax(shown, lang, theme="ansi_dark", background_color="default", word_wrap=True)
        )
    except Exception:
        for ln in plines[:_MAX_DIFF_LINES]:
            log.write(Text("  " + ln, style="dim"))
    if len(plines) > _MAX_DIFF_LINES:
        log.write(Text(f"  … +{len(plines) - _MAX_DIFF_LINES} more lines", style="dim"))


def _format_tool_call(label: str, detail: str) -> tuple[str, list[Text]]:
    """Return ``(header_summary, child_lines)`` for a tool call.

    ``header_summary`` goes in the ``tool(…)`` parens; ``child_lines`` are the
    fully-rendered ``⎿`` rows shown beneath it — the report finding list, or the
    complete argument JSON for any other tool.
    """
    if not detail.strip() or label == "finish":
        return "", []
    try:
        data = json.loads(detail)
    except Exception:
        return "", []

    if label == "report" and "findings" in data:
        findings = data["findings"] or []
        if isinstance(findings, dict):
            findings = [findings]
        n = len(findings)
        if n == 0:
            return "no findings", []
        lines: list[Text] = []
        for f in findings[:_MAX_FINDINGS_SHOWN]:
            if isinstance(f, dict):
                lines.extend(_finding_lines(f))
        if n > _MAX_FINDINGS_SHOWN:
            lines.append(_branch(f"+{n - _MAX_FINDINGS_SHOWN} more findings", "dim"))
        noun = "finding" if n == 1 else "findings"
        return f"{n} {noun}", lines

    # Any other tool (e.g. a shell command): surface the most useful argument in
    # the header and echo the full argument set as ⎿ children.
    primary = ""
    for key in ("command", "path", "file", "query", "content"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            primary = _oneline(val)[:80]
            break
    children = [_branch(ln, "dim") for ln in json.dumps(data, indent=2).splitlines()[:_MAX_BODY_LINES]]
    return primary, children


def _finding_lines(f: dict) -> list[Text]:
    """One finding rendered as ``⎿ path:line  severity  category`` plus an
    indented title and body — the full finding, the way it will be posted."""
    path = f.get("path", "?")
    line_no = f.get("line", "?")
    sev = (f.get("severity") or "").strip().lower()
    cat = (f.get("category") or "").strip()
    title = (f.get("title") or "").strip()
    body = str(f.get("body") or f.get("message") or f.get("description") or "").strip()

    head = Text.assemble((f"  {_BRANCH} ", "grey37"))
    head.append(f"{path}:{line_no}", style="cyan")
    if sev:
        head.append("  ")
        head.append(sev, style=_SEV_STYLE.get(sev, "dim"))
    if cat:
        head.append("  ")
        head.append(cat, style="dim")
    out = [head]
    if title:
        out.append(Text("     " + title, style="white"))
    for ln in body.splitlines()[:_MAX_BODY_LINES]:
        out.append(Text("     " + ln, style="dim"))
    return out


def _oneline(text: str) -> str:
    """Collapse whitespace so a value stays on a single tidy line."""
    return " ".join(text.split())


# ── Main app ───────────────────────────────────────────────────────────────────

class TallyApp(App):
    """The main interactive TUI application."""

    TITLE = "tally"

    CSS = """
    Screen {
        layers: base overlay;
    }
    SummaryBar {
        height: 6;
    }
    OverviewWidget {
        height: 1fr;
    }
    """

    BINDINGS = [
        Binding("r", "rerun", "Retry"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(
        self,
        board: StatusBoard,
        pr_title: str = "",
        pr_subject: str = "",
        controller=None,
    ) -> None:
        super().__init__()
        self._board = board
        self._pr_title = pr_title
        self._pr_subject = pr_subject
        self._controller = controller  # exposes .rerun(tid) -> bool; may be None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield SummaryBar(self._board, self._pr_title, self._pr_subject)
        yield OverviewWidget(self._board)
        yield Footer()

    def on_mount(self) -> None:
        self.sub_title = self._pr_title
        self.query_one(OverviewWidget).focus()

    def action_rerun(self) -> None:
        """Retry the task selected in the overview (bound to `r`)."""
        tid = self.query_one(OverviewWidget)._selected_id
        if tid:
            self.rerun_task(tid)

    def rerun_task(self, tid: str | None) -> None:
        """Kick a fresh attempt for one subagent. Only finished tasks can be
        retried; the controller refuses (and we say so) otherwise."""
        if not tid:
            return
        if self._controller is None:
            self.notify("Retry unavailable in this view.", severity="warning")
            return
        row = self._board.rows.get(tid)
        label = f"{row.dimension} · {row.scope}" if row else tid
        if self._controller.rerun(tid):
            self.notify(f"Retrying {label}…")
        else:
            self.notify("Can't retry — still running or not yet finished.",
                        severity="warning")
