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

    Only ActionEvent (tool calls), ObservationEvent (tool results), and
    assistant-role MessageEvent (prose the model wrote without calling a tool)
    are recorded. Everything else — user/system messages, state updates, token
    events, streaming deltas — is discarded.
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
            return StepRecord("action", tool, thought[:600], detail=detail)

        if isinstance(event, ObservationBaseEvent):
            tool = event.tool_name or "tool"
            if hasattr(event, "error"):
                return StepRecord("error", tool, str(event.error)[:400])
            if hasattr(event, "observation"):
                try:
                    texts = [
                        c.text
                        for c in event.observation.to_llm_content
                        if hasattr(c, "text") and c.text
                    ]
                    content = " ".join(texts)[:400]
                except Exception:
                    content = ""
                return StepRecord("observation", tool, content)
            return None

        if isinstance(event, MessageEvent):
            role = getattr(event.llm_message, "role", "")
            if role != "assistant":
                return None  # skip user/system messages (task prompt, diff, etc.)
            texts = [
                c.text
                for c in (event.llm_message.content or [])
                if hasattr(c, "text") and c.text
            ]
            content = " ".join(texts)[:500]
            if not content.strip():
                return None  # skip empty assistant messages
            return StepRecord("message", "thinking", content)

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
        for step in steps[self._shown:]:
            _write_step(log, step)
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


def _oneline(text: str) -> str:
    """Collapse whitespace so an observation stays on a single tidy line."""
    return " ".join(text.split())


def _write_step(log: RichLog, step: StepRecord) -> None:
    """Render one agent turn as a transcript entry."""
    if step.kind == "action":
        if step.content.strip():
            _write_thought(log, step.content)
        arg_text, detail_lines = _format_tool_call(step.label, step.detail)
        header = Text("     ⌐  ", style="cyan")
        header.append(step.label, style="bold")
        if arg_text:
            header.append("  ")
            header.append(arg_text, style="dim")
        log.write(header)
        for line in detail_lines:
            log.write(line)

    elif step.kind == "observation":
        text = _oneline(step.content)
        if text:
            log.write(Text.assemble(("        ✓  ", "green"), (text[:200], "dim")))

    elif step.kind == "message":
        if step.content.strip():
            _write_thought(log, step.content)

    elif step.kind == "error":
        log.write(Text.assemble(("     ✗  ", "bold red"), (step.content[:300], "red")))

    log.write(Text(""))  # blank line between turns


def _write_thought(log: RichLog, text: str) -> None:
    """Write agent reasoning as a ● bullet with indented continuation lines."""
    lines = text.strip().splitlines()
    if not lines:
        return
    log.write(Text.assemble(("  ●  ", "bold white"), (lines[0][:200], "white")))
    for line in lines[1:25]:
        if line.strip():
            log.write(Text(f"     {line[:200]}", style="white"))
    if len(lines) > 25:
        log.write(Text(f"     … (+{len(lines) - 25} lines)", style="dim"))


def _format_tool_call(label: str, detail: str) -> tuple[str, list[Text]]:
    """Return (inline_args, detail_lines) for a tool call display.

    ``inline_args`` renders dim after the bold tool name; ``detail_lines`` are
    pre-indented rich Text rows (used for the ``report`` finding list).
    """
    if not detail.strip() or label in ("finish",):
        return "", []
    try:
        data = json.loads(detail)

        if label == "report" and "findings" in data:
            findings = data["findings"] or []
            if isinstance(findings, dict):
                findings = [findings]
            n = len(findings)
            if n == 0:
                return "no findings", []
            noun = "finding" if n == 1 else "findings"
            lines: list[Text] = []
            for f in findings[:8]:
                path = f.get("path", "?")
                line_no = f.get("line", "?")
                sev = (f.get("severity") or "").lower()
                title = (f.get("title") or f.get("body", "")).strip()[:60]
                row = Text("        ")
                row.append(f"{path}:{line_no}", style="cyan")
                row.append("   ")
                if sev:
                    row.append(f"{sev:<8} ", style=_SEV_STYLE.get(sev, "dim"))
                row.append(title, style="white")
                lines.append(row)
            if n > 8:
                lines.append(Text(f"        … +{n - 8} more", style="dim"))
            return f"{n} {noun}", lines

        # Generic: show first few key: value pairs inline.
        keys = [k for k in data if data[k] not in (None, [], {})][:3]
        args = ", ".join(f"{k}: {json.dumps(data[k])[:40]}" for k in keys)
        return args, []

    except Exception:
        return "…", []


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
