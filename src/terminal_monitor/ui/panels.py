from __future__ import annotations

from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from textual.widgets import Static

from terminal_monitor.models import MetricSnapshot, Severity, format_age
from terminal_monitor.ui.theme import SEVERITY_COLORS


class MetricPanel(Static):
    """A reusable Textual widget for a metric snapshot."""

    def __init__(self, title: str, panel_name: str, **kwargs) -> None:
        super().__init__("", **kwargs)
        self.title = title
        self.panel_name = panel_name
        self.snapshot = MetricSnapshot(name=panel_name, title=title)

    def on_mount(self) -> None:
        self.update(render_snapshot(self.snapshot))

    def update_snapshot(self, snapshot: MetricSnapshot) -> None:
        self.snapshot = snapshot
        self.update(render_snapshot(snapshot.with_freshness()))


def render_snapshot(snapshot: MetricSnapshot) -> Panel:
    snap = snapshot.with_freshness()
    color = SEVERITY_COLORS.get(snap.severity, "white")
    age = format_age(snap.age_seconds) if snap.severity != Severity.UNKNOWN else "waiting"
    header = Text.assemble((snap.status_text, color), (f"  {age} ago", "dim"))

    table = Table.grid(expand=True)
    table.add_column("metric", ratio=1, no_wrap=True)
    table.add_column("value", ratio=4)
    if snap.rows:
        for label, value in snap.rows:
            table.add_row(Text(str(label), style="bold"), str(value))
    else:
        table.add_row("status", "waiting for first sample")

    footer_text = snap.message or (snap.errors[0] if snap.errors else "fresh")
    if len(footer_text) > 180:
        footer_text = footer_text[:177] + "..."
    footer_style = "red" if snap.severity in {Severity.DOWN, Severity.CRITICAL} else ("yellow" if snap.errors else "dim")
    footer = Text(f"footer  {footer_text}", style=footer_style)
    return Panel(Group(header, table, footer), title=snap.title, border_style=color, padding=(0, 1))
