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
from dataclasses import dataclass, field
from typing import NamedTuple

from rich.console import Console
from rich.live import Live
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

_STEP_ICON = {
    "action": ("▶", "bold cyan"),
    "observation": ("◀", "dim"),
    "message": ("✱", "dim"),
    "error": ("✗", "bold red"),
}


# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class StepRecord:
    kind: str       # "action" | "observation" | "message" | "error"
    label: str      # tool name or role
    content: str    # text to display (may be multi-line)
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
            parts: list[str] = []
            if thought:
                parts.append(thought[:500])
            if event.action:
                try:
                    raw = event.action.model_dump(exclude_none=True, exclude_unset=True)
                    for key in ("tool_call_id", "source", "id"):
                        raw.pop(key, None)
                    if raw:
                        parts.append(json.dumps(raw, indent=2)[:800])
                except Exception:
                    pass
            elif event.summary:
                parts.append(event.summary)
            return StepRecord("action", tool, "\n".join(parts))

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


# ── Overview widget ────────────────────────────────────────────────────────────

class _TaskEntry(NamedTuple):
    is_header: bool
    task_id: str | None  # None for section headers
    header_label: str    # only used when is_header=True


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
            entries.append(_TaskEntry(True, None, f"{label} ({len(group)})"))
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
        )
        table.add_column(width=2, no_wrap=True)  # icon
        table.add_column(no_wrap=True)            # dimension
        table.add_column()                         # scope
        table.add_column(justify="right", no_wrap=True)  # steps
        table.add_column(justify="right", no_wrap=True)  # findings
        table.add_column(style="dim")              # note

        for entry in self._entries:
            if entry.is_header:
                table.add_row(
                    "", Text(entry.header_label, style="bold dim"),
                    "", "", "", "",
                )
                continue

            row = rows_by_id.get(entry.task_id or "")
            if row is None:
                continue

            icon, _, style = _STATE_LABEL.get(row.state, ("·", row.state, "white"))
            is_selected = row.task_id == self._selected_id
            row_style = "reverse" if is_selected else ""

            findings_str = str(row.findings) if row.state in _DONE_STATES else ""
            cursor = "▶ " if is_selected else "  "

            table.add_row(
                Text(cursor + icon, style=style),
                row.dimension,
                row.scope,
                str(row.steps) if row.steps else "",
                findings_str,
                row.note,
                style=row_style,
            )

        total = len(self._selectable)
        done_count = sum(1 for tid in self._selectable
                         if rows_by_id.get(tid, TaskRow("", "", "")).state in _DONE_STATES)
        if total:
            table.caption = (
                f"{done_count}/{total} done  ·  "
                "↑↓ / j k navigate  ·  Enter / → step in  ·  q quit"
            )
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

class DetailScreen(Screen):
    """Full-screen step-by-step trace for one subagent. Esc goes back."""

    BINDINGS = [
        Binding("escape", "pop_screen", "Back"),
        Binding("left", "pop_screen", ""),
    ]

    DEFAULT_CSS = """
    DetailScreen {
        layers: base;
    }
    RichLog {
        height: 1fr;
        border: none;
        padding: 0 1;
    }
    """

    def __init__(self, task_id: str, board: StatusBoard) -> None:
        super().__init__()
        self._task_id = task_id
        self._board = board
        self._shown = 0

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        yield RichLog(id="steplog", markup=False, highlight=False, wrap=True)
        yield Footer()

    def on_mount(self) -> None:
        self._update_title()
        self._flush_header()
        self._flush_steps()
        self.set_interval(1 / 8, self._tick)

    def _task_row(self) -> TaskRow | None:
        with self._board._lock:
            return self._board.rows.get(self._task_id)

    def _update_title(self) -> None:
        row = self._task_row()
        if row:
            self.title = f"{row.dimension} · {row.scope}"
            icon, _, style = _STATE_LABEL.get(row.state, ("·", row.state, "dim"))
            self.sub_title = f"{icon} {row.state}  ·  step {row.steps}"

    def _flush_header(self) -> None:
        log: RichLog = self.query_one("#steplog")  # type: ignore
        row = self._task_row()
        if row is None:
            return
        icon, _, style_name = _STATE_LABEL.get(row.state, ("·", row.state, "dim"))
        log.write(
            Text.assemble(
                (row.dimension, "bold cyan"),
                "  ·  ",
                (row.scope, "white"),
                "   ",
                (f"{icon} {row.state}", style_name),
            )
        )
        log.write(Text("─" * 60, style="dim"))

    def _flush_steps(self) -> None:
        steps = self._board.get_steps(self._task_id)
        log: RichLog = self.query_one("#steplog")  # type: ignore
        for step in steps[self._shown:]:
            _write_step(log, step)
        self._shown = len(steps)

    def _tick(self) -> None:
        self._update_title()
        self._flush_steps()

    def action_pop_screen(self) -> None:
        self.app.pop_screen()


def _write_step(log: RichLog, step: StepRecord) -> None:
    """Append one step to a RichLog in Claude-Code-CLI style."""
    log.write(Text(""))

    # Step header line
    log.write(
        Text.assemble(
            (f"── Step {step.step_num} ", "bold dim"),
            ("─" * 40, "dim"),
        )
    )

    icon, icon_style = _STEP_ICON.get(step.kind, ("·", "dim"))
    label_style = "bold" if step.kind in ("action",) else "dim"

    # Icon + label
    log.write(
        Text.assemble(
            (f" {icon} ", icon_style),
            (step.label, label_style),
        )
    )

    # Content lines
    if step.content.strip():
        for i, line in enumerate(step.content.splitlines()):
            if i >= 30:  # cap display length
                log.write(Text("   … (truncated)", style="dim"))
                break
            prefix = "   "
            if step.kind == "action" and line.startswith(("{", "[")):
                log.write(Text(prefix + line, style="cyan"))
            elif step.kind == "observation":
                log.write(Text(prefix + line, style="dim"))
            else:
                log.write(Text(prefix + line))


# ── Main app ───────────────────────────────────────────────────────────────────

class TallyApp(App):
    """The main interactive TUI application."""

    TITLE = "tally"

    CSS = """
    Screen {
        layers: base overlay;
    }
    OverviewWidget {
        height: 1fr;
    }
    """

    BINDINGS = [
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self, board: StatusBoard, pr_title: str = "") -> None:
        super().__init__()
        self._board = board
        self._pr_title = pr_title

    def compose(self) -> ComposeResult:
        yield Header()
        yield OverviewWidget(self._board)
        yield Footer()

    def on_mount(self) -> None:
        self.sub_title = self._pr_title
        self.query_one(OverviewWidget).focus()
