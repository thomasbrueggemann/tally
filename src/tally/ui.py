"""Live command-line status for the fan-out of review subagents."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from rich.console import Console
from rich.live import Live
from rich.table import Table
from rich.text import Text

console = Console()

_STATE_STYLE = {
    "pending": ("· queued", "dim"),
    "running": ("● running", "yellow"),
    "done": ("✓ done", "green"),
    "empty": ("✓ clean", "green"),
    "noreport": ("⚠ no report", "yellow"),
    "failed": ("✗ failed", "red"),
}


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
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, task_id: str, dimension: str, scope: str) -> None:
        with self._lock:
            self.rows[task_id] = TaskRow(task_id=task_id, dimension=dimension, scope=scope)

    def update(self, task_id: str, **kw) -> None:
        with self._lock:
            row = self.rows.get(task_id)
            if row is None:
                return
            for k, v in kw.items():
                setattr(row, k, v)

    def bump_step(self, task_id: str) -> None:
        with self._lock:
            row = self.rows.get(task_id)
            if row:
                row.steps += 1

    def render(self) -> Table:
        with self._lock:
            rows = list(self.rows.values())
        table = Table(title="tally · local PR review", expand=True, title_style="bold")
        table.add_column("dimension", style="cyan", no_wrap=True)
        table.add_column("scope", style="white")
        table.add_column("status", no_wrap=True)
        table.add_column("steps", justify="right", no_wrap=True)
        table.add_column("findings", justify="right", no_wrap=True)
        table.add_column("note", style="dim")
        for r in rows:
            label, style = _STATE_STYLE.get(r.state, (r.state, "white"))
            table.add_row(
                r.dimension,
                r.scope,
                Text(label, style=style),
                str(r.steps or ""),
                str(r.findings) if r.state in ("done", "empty", "noreport", "failed") else "",
                r.note,
            )
        done = sum(1 for r in rows if r.state in ("done", "empty", "noreport", "failed"))
        table.caption = f"{done}/{len(rows)} subagents finished"
        return table


def live(board: StatusBoard) -> Live:
    return Live(board.render(), console=console, refresh_per_second=8, transient=False)
