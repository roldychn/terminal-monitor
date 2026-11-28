from __future__ import annotations

import asyncio
import os
import select
import sys
import termios
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from terminal_monitor.models import MetricSnapshot, Severity, format_age, worst_severity


MOCHA = {
    "main_bg": "#1e1e2e",
    "main_fg": "#cdd6f4",
    "title": "#cdd6f4",
    "hi": "#89b4fa",
    "inactive": "#7f849c",
    "meter_bg": "#45475a",
    "div": "#6c7086",
    "mauve": "#cba6f7",
    "green": "#a6e3a1",
    "blue": "#89b4fa",
    "yellow": "#f9e2af",
    "red": "#f38ba8",
    "sky": "#89dceb",
    "peach": "#fab387",
}

SEVERITY_COLORS: dict[Severity, str] = {
    Severity.OK: MOCHA["green"],
    Severity.UNKNOWN: MOCHA["inactive"],
    Severity.WARN: MOCHA["yellow"],
    Severity.DEGRADED: MOCHA["yellow"],
    Severity.STALE: MOCHA["yellow"],
    Severity.CRITICAL: MOCHA["red"],
    Severity.DOWN: f"bold {MOCHA['red']}",
}

PANEL_COLORS = {
    "workstation": MOCHA["mauve"],
    "spark": MOCHA["green"],
    "vllm": MOCHA["blue"],
    "codex": MOCHA["peach"],
}

PANEL_ORDER = ("spark", "workstation", "vllm", "codex")
PANEL_SHORT_NAMES = {
    "spark": "spark",
    "workstation": "ws",
    "vllm": "vllm",
    "codex": "codex",
}
TROUBLE_SEVERITIES = {Severity.WARN, Severity.DEGRADED, Severity.STALE, Severity.CRITICAL, Severity.DOWN}

_MOUSE_REPORTING_OFF = "\033[?9l\033[?1000l\033[?1001l\033[?1002l\033[?1003l\033[?1004l\033[?1005l\033[?1006l\033[?1007l\033[?1015l\033[?1016l"


@dataclass
class DashboardViewState:
    focused: str | None = None
    trouble_only: bool = False
    paused: bool = False
    help_visible: bool = False
    force_refresh: bool = False
    should_quit: bool = False


class _TerminalInputGuard:
    def __init__(self, console: Console) -> None:
        self.console = console
        self.fd: int | None = None
        self.original_attrs: list[int | bytes] | None = None

    def __enter__(self) -> "_TerminalInputGuard":
        self.disable_mouse_reporting()
        if sys.stdin.isatty():
            try:
                self.fd = sys.stdin.fileno()
                self.original_attrs = termios.tcgetattr(self.fd)
                attrs = list(self.original_attrs)
                attrs[3] = int(attrs[3]) & ~(termios.ECHO | termios.ICANON)
                attrs[6][termios.VMIN] = 0
                attrs[6][termios.VTIME] = 0
                termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
            except (OSError, termios.error):
                self.fd = None
                self.original_attrs = None
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.fd is not None and self.original_attrs is not None:
            try:
                termios.tcsetattr(self.fd, termios.TCSANOW, self.original_attrs)
            except (OSError, termios.error):
                pass
        self.disable_mouse_reporting()

    def disable_mouse_reporting(self) -> None:
        try:
            self.console.file.write(_MOUSE_REPORTING_OFF)
            self.console.file.flush()
        except OSError:
            pass


def run_rich_tui(config: dict, collectors: list) -> None:
    try:
        asyncio.run(_run_loop(config, collectors))
    except KeyboardInterrupt:
        pass


async def _run_loop(config: dict, collectors: list) -> None:
    console = Console()
    view = DashboardViewState()
    snapshots: dict[str, MetricSnapshot] = {
        collector.name: MetricSnapshot(name=collector.name, title=collector.title, interval_seconds=collector.interval_seconds)
        for collector in collectors
    }
    collector_by_name = {collector.name: collector for collector in collectors}
    next_due = {collector.name: 0.0 for collector in collectors}
    running: dict[str, asyncio.Task] = {}
    histories: dict[str, deque[float]] = {collector.name: deque(maxlen=48) for collector in collectors}
    ui_interval = float(config["refresh"].get("ui_repaint_seconds", 0.25))
    min_render_interval = max(1.0, ui_interval)
    last_render_size = (console.size.width, console.size.height)
    last_render_at = 0.0
    render_pending = True

    with _TerminalInputGuard(console) as terminal_guard, Live(
        render_dashboard(snapshots.values(), histories, console.size.width, console.size.height, view=view),
        console=console,
        auto_refresh=False,
        screen=True,
        refresh_per_second=max(4, int(1 / max(ui_interval, 0.1))),
    ) as live:
        terminal_guard.disable_mouse_reporting()
        while True:
            now = time.monotonic()
            if _handle_keys(view, _read_keys()):
                render_pending = True
            if view.should_quit:
                for task in running.values():
                    task.cancel()
                if running:
                    await asyncio.gather(*running.values(), return_exceptions=True)
                return
            if view.force_refresh:
                for collector in collectors:
                    if collector.name not in running:
                        running[collector.name] = asyncio.create_task(collector.sample(), name=f"sample-{collector.name}")
                view.force_refresh = False
                render_pending = True

            if not view.paused:
                for collector in collectors:
                    if collector.name not in running and now >= next_due[collector.name]:
                        running[collector.name] = asyncio.create_task(collector.sample(), name=f"sample-{collector.name}")

            for name, task in list(running.items()):
                if not task.done():
                    continue
                try:
                    snapshot = task.result()
                except Exception as exc:
                    snapshot = collector_by_name[name].error_snapshot(f"{type(exc).__name__}: {exc}")
                snapshots[name] = snapshot
                value = _history_value(snapshot)
                if value is not None:
                    histories[name].append(value)
                next_due[name] = time.monotonic() + collector_by_name[name].interval_seconds
                del running[name]
                render_pending = True

            render_size = (console.size.width, console.size.height)
            if render_size != last_render_size:
                last_render_size = render_size
                render_pending = True
            if time.monotonic() - last_render_at >= min_render_interval:
                render_pending = True

            if render_pending and time.monotonic() - last_render_at >= min_render_interval:
                live.update(render_dashboard(snapshots.values(), histories, console.size.width, console.size.height, view=view), refresh=True)
                terminal_guard.disable_mouse_reporting()
                last_render_at = time.monotonic()
                render_pending = False
            await asyncio.sleep(max(0.1, min(ui_interval, 0.5)))


def render_dashboard(
    snapshots: Iterable[MetricSnapshot],
    histories: dict[str, deque[float]],
    width: int = 120,
    height: int = 40,
    *,
    view: DashboardViewState | None = None,
) -> Group:
    view = view or DashboardViewState()
    fresh_snapshots = [snapshot.with_freshness() for snapshot in snapshots]
    visible_snapshots = _visible_snapshots(fresh_snapshots)
    status_snapshots = fresh_snapshots if os.environ.get("RT_DASHBOARD_STATUS_ALL") == "1" else visible_snapshots
    snap_list = _selected_snapshots(visible_snapshots, view)
    if width >= 118 and height >= 24:
        return _render_full_dashboard(snap_list, histories, width, view, status_snapshots)
    if height < 25:
        return _render_micro_dashboard(snap_list, histories, view, status_snapshots)
    if width < 100 and height >= 34:
        return _render_tall_dashboard(snap_list, histories, view, status_snapshots)
    if width < 100 or height < 34:
        return _render_compact_dashboard(snap_list, histories, view, status_snapshots)
    return _render_full_dashboard(snap_list, histories, width, view, status_snapshots)


def _read_keys() -> str:
    if not sys.stdin.isatty():
        return ""
    try:
        ready, _write, _error = select.select([sys.stdin], [], [], 0)
    except (OSError, ValueError):
        return ""
    if not ready:
        return ""
    try:
        return os.read(sys.stdin.fileno(), 32).decode("utf-8", "ignore")
    except OSError:
        return ""


def _handle_keys(view: DashboardViewState, keys: str) -> bool:
    changed = False
    for key in keys:
        lower = key.lower()
        if key == "\x03" or lower == "q":
            view.should_quit = True
            changed = True
        elif lower == "p":
            view.paused = not view.paused
            changed = True
        elif lower == "f":
            view.trouble_only = not view.trouble_only
            if view.trouble_only:
                view.focused = None
            changed = True
        elif lower == "r":
            view.force_refresh = True
            changed = True
        elif key == "?":
            view.help_visible = not view.help_visible
            changed = True
        elif key == "0":
            view.focused = None
            view.trouble_only = False
            changed = True
        elif key in "1234":
            panel_name = PANEL_ORDER[int(key) - 1]
            view.focused = None if view.focused == panel_name else panel_name
            view.trouble_only = False
            changed = True
    return changed


def _selected_snapshots(snapshots: list[MetricSnapshot], view: DashboardViewState) -> list[MetricSnapshot]:
    if view.focused:
        return [snapshot for snapshot in snapshots if snapshot.name == view.focused]
    if view.trouble_only:
        return [snapshot for snapshot in snapshots if _is_trouble(snapshot)]
    return snapshots


def _is_trouble(snapshot: MetricSnapshot) -> bool:
    return snapshot.severity in TROUBLE_SEVERITIES


def _render_micro_dashboard(
    snapshots: list[MetricSnapshot],
    histories: dict[str, deque[float]],
    view: DashboardViewState,
    all_snapshots: list[MetricSnapshot],
) -> Group:
    lines = [_micro_line(snapshot, histories.get(snapshot.name, deque())) for snapshot in snapshots]
    if not lines:
        lines = [Text("no active trouble", style=MOCHA["green"])]
    items: list[object] = [_status_line(all_snapshots, view, compact=True), *lines, _footer_line(view, compact=True)]
    if view.help_visible:
        items.append(_help_line(compact=True))
    return Group(*items)


def _micro_line(snapshot: MetricSnapshot, history: deque[float]) -> Text:
    color = PANEL_COLORS.get(snapshot.name, SEVERITY_COLORS.get(snapshot.severity, MOCHA["main_fg"]))
    severity_color = SEVERITY_COLORS.get(snapshot.severity, color)
    gauges = _gauges_for(snapshot)
    gauge_bits = []
    for label, value in gauges[:3]:
        pct = "n/a" if value is None else f"{float(value):.0f}%"
        gauge_bits.append(f"{label} {pct}")
    detail = _compact_details(snapshot)
    if snapshot.name == "codex":
        rows = {str(label): str(value) for label, value in snapshot.rows}
        limit_bits = [
            f"{view['short_label']} {rows.get(str(view['label']), 'n/a')}"
            for view in _codex_rate_limit_views(snapshot.metrics)
        ]
        detail = "  ".join(
            part
            for part in (
                f"Plan {rows.get('Plan', 'n/a')}",
                *limit_bits,
            )
            if part
        )
    text = Text()
    text.append(f"{snapshot.title:<14}", style=f"bold {color}")
    text.append(snapshot.status_text, style=f"bold {severity_color}")
    text.append(f" {format_age(snapshot.age_seconds):>5} ", style=MOCHA["inactive"])
    if gauge_bits:
        text.append(" ".join(gauge_bits), style=MOCHA["main_fg"])
        text.append("  ", style=MOCHA["div"])
    text.append(_trim(detail or "waiting", 110), style=MOCHA["main_fg"])
    spark = _sparkline(list(history), width=12)
    if spark != "n/a":
        text.append("  ", style=MOCHA["div"])
        text.append(spark, style=color)
    return text


def _render_compact_dashboard(
    snapshots: list[MetricSnapshot],
    histories: dict[str, deque[float]],
    view: DashboardViewState,
    all_snapshots: list[MetricSnapshot],
) -> Group:
    panels = [_render_compact_panel(snapshot, histories.get(snapshot.name, deque())) for snapshot in snapshots] or [_empty_state_panel(view)]
    items: list[object] = [_status_line(all_snapshots, view), *panels, _footer_line(view)]
    if view.help_visible:
        items.append(_help_panel())
    return Group(*items)


def _render_tall_dashboard(
    snapshots: list[MetricSnapshot],
    histories: dict[str, deque[float]],
    view: DashboardViewState,
    all_snapshots: list[MetricSnapshot],
) -> Group:
    panels = [_render_tall_panel(snapshot, histories.get(snapshot.name, deque())) for snapshot in snapshots] or [_empty_state_panel(view)]
    items: list[object] = [_status_line(all_snapshots, view), *panels, _footer_line(view)]
    if view.help_visible:
        items.append(_help_panel())
    return Group(*items)


def _render_full_dashboard(
    snapshots: list[MetricSnapshot],
    histories: dict[str, deque[float]],
    width: int,
    view: DashboardViewState,
    all_snapshots: list[MetricSnapshot],
) -> Group:
    panels = [_render_tall_panel(snapshot, histories.get(snapshot.name, deque())) for snapshot in snapshots] or [_empty_state_panel(view)]
    grid = Table.grid(expand=True)
    if width >= 118:
        grid.add_column(ratio=1)
        grid.add_column(ratio=1)
        for left, right in _pairs(panels):
            grid.add_row(left, right)
    else:
        grid.add_column(ratio=1)
        for panel in panels:
            grid.add_row(panel)
    footer = Panel(
        Text.assemble(
            ("Live polling", f"bold {MOCHA['main_fg']}"),
            (" | Spark SSH | Workstation psutil/nvidia-smi/sysfs | vLLM /metrics | Codex JSONL limits", MOCHA["inactive"]),
            (" | ", MOCHA["div"]),
            ("f", MOCHA["yellow"]),
            (" trouble  ", MOCHA["inactive"]),
            ("1-4", MOCHA["yellow"]),
            (" focus  ", MOCHA["inactive"]),
            ("p", MOCHA["yellow"]),
            (" pause  ", MOCHA["inactive"]),
            ("r", MOCHA["yellow"]),
            (" refresh  ", MOCHA["inactive"]),
            ("?", MOCHA["yellow"]),
            (" help  ", MOCHA["inactive"]),
            ("q", MOCHA["yellow"]),
            (" quit", MOCHA["inactive"]),
        ),
        border_style=MOCHA["div"],
        style=f"on {MOCHA['main_bg']}",
        padding=(0, 1),
    )
    items: list[object] = [_status_line(all_snapshots, view), grid, footer]
    if view.help_visible:
        items.append(_help_panel())
    return Group(*items)


def _status_line(snapshots: list[MetricSnapshot], view: DashboardViewState, *, compact: bool = False) -> Text:
    overall = worst_severity(snapshot.severity for snapshot in snapshots)
    overall_color = SEVERITY_COLORS.get(overall, MOCHA["main_fg"])
    trouble = [snapshot for snapshot in snapshots if _is_trouble(snapshot)]
    loading = [snapshot for snapshot in snapshots if snapshot.severity == Severity.UNKNOWN]
    summary = _trouble_summary(trouble, loading)
    mode_bits = _mode_bits(view)
    stamp = datetime.now().strftime("%H:%M:%S" if compact else "%Y-%m-%d %H:%M:%S")
    dashboard_title = os.environ.get("RT_DASHBOARD_TITLE", "rt-dashboard").strip()[:32] or "rt-dashboard"
    text = Text()
    text.append(dashboard_title, style=f"bold {MOCHA['mauve']}")
    text.append("  ")
    text.append(overall.value, style=f"bold {overall_color}")
    text.append("  ")
    text.append(stamp, style=MOCHA["inactive"])
    text.append("  ")
    text.append(summary, style=MOCHA["yellow"] if trouble else MOCHA["green"])
    if mode_bits:
        text.append("  ")
        text.append(" ".join(mode_bits), style=f"bold {MOCHA['sky']}")
    return text


def _trouble_summary(trouble: list[MetricSnapshot], loading: list[MetricSnapshot]) -> str:
    if trouble:
        parts = [f"{PANEL_SHORT_NAMES.get(snapshot.name, snapshot.name)} {snapshot.severity.value}" for snapshot in trouble[:4]]
        suffix = "" if len(trouble) <= 4 else f" +{len(trouble) - 4}"
        return f"trouble {len(trouble)}: {', '.join(parts)}{suffix}"
    if loading:
        return f"loading {len(loading)}"
    return "all checks OK"


def _mode_bits(view: DashboardViewState) -> list[str]:
    bits: list[str] = []
    if view.paused:
        bits.append("PAUSED")
    if view.trouble_only:
        bits.append("FILTER:trouble")
    if view.focused:
        bits.append(f"FOCUS:{PANEL_SHORT_NAMES.get(view.focused, view.focused)}")
    return bits


def _footer_line(view: DashboardViewState, *, compact: bool = False) -> Text:
    if compact:
        return Text.assemble(
            ("keys ", MOCHA["inactive"]),
            ("f", MOCHA["yellow"]),
            ("/", MOCHA["inactive"]),
            ("1-4", MOCHA["yellow"]),
            ("/", MOCHA["inactive"]),
            ("p", MOCHA["yellow"]),
            ("/", MOCHA["inactive"]),
            ("r", MOCHA["yellow"]),
            ("/", MOCHA["inactive"]),
            ("?", MOCHA["yellow"]),
            ("/", MOCHA["inactive"]),
            ("q", MOCHA["yellow"]),
        )
    return Text.assemble(
        ("keys ", MOCHA["inactive"]),
        ("f", MOCHA["yellow"]),
        (" trouble  ", MOCHA["inactive"]),
        ("1-4", MOCHA["yellow"]),
        (" focus  ", MOCHA["inactive"]),
        ("0", MOCHA["yellow"]),
        (" all  ", MOCHA["inactive"]),
        ("p", MOCHA["yellow"]),
        (" pause  ", MOCHA["inactive"]),
        ("r", MOCHA["yellow"]),
        (" refresh  ", MOCHA["inactive"]),
        ("?", MOCHA["yellow"]),
        (" help  ", MOCHA["inactive"]),
        ("q", MOCHA["yellow"]),
        (" quit", MOCHA["inactive"]),
    )


def _help_line(*, compact: bool) -> Text:
    if compact:
        return Text("1 spark  2 workstation  3 vllm  4 codex  0 all", style=MOCHA["inactive"])
    return Text("1 spark  2 workstation  3 vllm  4 codex  0 all", style=MOCHA["inactive"])


def _help_panel() -> Panel:
    return Panel(
        Text(
            "1 spark  2 workstation  3 vllm  4 codex  0 all\n"
            "f toggles trouble-only, p pauses new samples, r samples once now, q quits.\n"
            "All checks are read-only: no service restarts, no prompts, no image generation.",
            style=MOCHA["inactive"],
        ),
        title=f"[bold {MOCHA['sky']}]Controls[/]",
        border_style=MOCHA["div"],
        style=f"on {MOCHA['main_bg']}",
        padding=(0, 1),
    )


def _empty_state_panel(view: DashboardViewState) -> Panel:
    reason = "No active trouble" if view.trouble_only else "No panels match the current view"
    return Panel(
        Text(reason, style=MOCHA["green"]),
        title=f"[bold {MOCHA['green']}]Filtered view[/]",
        border_style=MOCHA["green"],
        style=f"{MOCHA['main_fg']} on {MOCHA['main_bg']}",
        padding=(0, 1),
    )


def _render_compact_panel(snapshot: MetricSnapshot, history: deque[float]) -> Panel:
    color = PANEL_COLORS.get(snapshot.name, SEVERITY_COLORS.get(snapshot.severity, MOCHA["main_fg"]))
    severity_color = SEVERITY_COLORS.get(snapshot.severity, color)
    gauges = _gauges_for(snapshot)[:3]
    gauge_line = Text()
    for idx, (label, value) in enumerate(gauges):
        if idx:
            gauge_line.append("  ", style=MOCHA["div"])
        gauge_line.append(f"{label} ", style=MOCHA["inactive"])
        gauge_line.append_text(_meter(value, width=9, show_percent=True, label=label))

    details = _compact_details(snapshot)
    if len(details) > 110:
        details = details[:107] + "..."
    status = Text.assemble(
        (snapshot.status_text, f"bold {severity_color}"),
        ("  "),
        (format_age(snapshot.age_seconds), MOCHA["inactive"]),
    )
    trend = Text.assemble((_trend_label(snapshot), MOCHA["inactive"]), (" ", MOCHA["inactive"]), (_sparkline(list(history), width=22), color))
    body = Group(status, gauge_line, Text(details or "waiting", style=MOCHA["main_fg"]), trend)
    return Panel(
        body,
        title=f"[bold {color}]{snapshot.title}[/]",
        border_style=color,
        style=f"{MOCHA['main_fg']} on {MOCHA['main_bg']}",
        padding=(0, 1),
    )


def _render_tall_panel(snapshot: MetricSnapshot, history: deque[float]) -> Panel:
    color = PANEL_COLORS.get(snapshot.name, SEVERITY_COLORS.get(snapshot.severity, MOCHA["main_fg"]))
    severity_color = SEVERITY_COLORS.get(snapshot.severity, color)
    gauges = _gauges_for(snapshot)
    status = Text.assemble(
        (snapshot.status_text, f"bold {severity_color}"),
        ("  "),
        (format_age(snapshot.age_seconds), MOCHA["inactive"]),
        ("  "),
        (snapshot.message or "fresh", MOCHA["inactive"] if not snapshot.errors else MOCHA["yellow"]),
    )
    body_items: list[object] = [status]
    if gauges:
        body_items.append(_gauge_line(gauges[:2]))
        if len(gauges) > 2:
            body_items.append(_gauge_line(gauges[2:4]))
    body_items.extend(_detail_lines(snapshot))
    if os.environ.get("RT_DASHBOARD_SPACIOUS_TALL") != "1":
        body_items.append(Text.assemble((_trend_label(snapshot), MOCHA["inactive"]), (" ", MOCHA["inactive"]), (_sparkline(list(history), width=48), color)))
    return Panel(
        Group(*body_items),
        title=f"[bold {color}]{snapshot.title}[/]",
        border_style=color,
        style=f"{MOCHA['main_fg']} on {MOCHA['main_bg']}",
        padding=(0, 1),
    )


def _visible_snapshots(snapshots: Iterable[MetricSnapshot]) -> list[MetricSnapshot]:
    hidden = {name.strip() for name in os.environ.get("RT_DASHBOARD_HIDE_PANELS", "").split(",") if name.strip()}
    visible = [snapshot for snapshot in snapshots if snapshot.name not in hidden]
    preferred = [name.strip() for name in os.environ.get("RT_DASHBOARD_PANEL_ORDER", "").split(",") if name.strip()]
    if not preferred:
        return visible
    rank = {name: index for index, name in enumerate(preferred)}
    original = {snapshot.name: index for index, snapshot in enumerate(visible)}
    return sorted(visible, key=lambda snapshot: (rank.get(snapshot.name, len(rank)), original[snapshot.name]))


def _render_panel(snapshot: MetricSnapshot, history: deque[float]) -> Panel:
    color = PANEL_COLORS.get(snapshot.name, SEVERITY_COLORS.get(snapshot.severity, MOCHA["main_fg"]))
    severity_color = SEVERITY_COLORS.get(snapshot.severity, color)
    age = "waiting" if snapshot.severity == Severity.UNKNOWN else f"{format_age(snapshot.age_seconds)} ago"
    status = Text.assemble((snapshot.status_text, f"bold {severity_color}"), ("  "), (age, MOCHA["inactive"]))

    gauges = _gauges_for(snapshot)
    gauge_table = Table.grid(expand=True)
    gauge_table.add_column("name", no_wrap=True, ratio=1)
    gauge_table.add_column("bar", ratio=4)
    for label, value in gauges:
        gauge_table.add_row(Text(label, style=f"bold {MOCHA['title']}"), _meter(value, width=22, show_percent=True, label=label))

    row_table = Table.grid(expand=True)
    row_table.add_column("metric", no_wrap=True, ratio=1)
    row_table.add_column("value", ratio=4)
    for label, value in snapshot.rows[:8]:
        row_table.add_row(Text(str(label), style=MOCHA["hi"]), str(value))
    if not snapshot.rows:
        row_table.add_row(Text("status", style=MOCHA["hi"]), "waiting for first sample")

    footer_text = snapshot.message or (snapshot.errors[0] if snapshot.errors else "fresh")
    if len(footer_text) > 140:
        footer_text = footer_text[:137] + "..."
    footer = Text.assemble(
        (_trend_label(snapshot), MOCHA["inactive"]),
        (" ", MOCHA["inactive"]),
        (_sparkline(list(history), width=36), color),
        ("  "),
        (footer_text, MOCHA["inactive"] if not snapshot.errors else MOCHA["yellow"]),
    )

    body = Group(status, gauge_table if gauges else Text(""), row_table, footer)
    return Panel(
        body,
        title=f"[bold {color}]{snapshot.title}[/]",
        border_style=color,
        style=f"{MOCHA['main_fg']} on {MOCHA['main_bg']}",
        padding=(0, 1),
    )


def _compact_details(snapshot: MetricSnapshot) -> str:
    rows = {str(label): str(value) for label, value in snapshot.rows}
    priority = {
        "vllm": ("Requests", "Throughput", "TTFT", "KV cache"),
        "workstation": ("GPU", "AMD iGPU", "Memory", "Disk"),
        "spark": ("GPU", "Network", "RAG", "FLUX", "Memory"),
        "codex": ("Plan", "Tokens today", "Tokens week", "Output"),
    }.get(snapshot.name, tuple(str(label) for label, _value in snapshot.rows[:3]))
    parts = [f"{label}: {rows[label]}" for label in priority if label in rows]
    if not parts:
        parts = [f"{label}: {value}" for label, value in snapshot.rows[:2]]
    return "  ".join(parts)


def _detail_lines(snapshot: MetricSnapshot) -> list[Text]:
    rows = {str(label): str(value) for label, value in snapshot.rows}
    if os.environ.get("RT_DASHBOARD_SPACIOUS_TALL") == "1":
        return _spacious_detail_lines(snapshot, rows)
    if snapshot.name == "spark":
        service_labels = [label for label in rows if label not in {"GPU", "CPU", "Memory", "Disk", "Network"}]
        first_service = service_labels[0] if service_labels else None
        second_service = service_labels[1] if len(service_labels) > 1 else None
        return [
            _kv_line("GPU", rows.get("GPU"), _short_label(first_service) if first_service else None, rows.get(first_service) if first_service else None),
            _kv_line("CPU", rows.get("CPU"), _short_label(second_service) if second_service else None, rows.get(second_service) if second_service else None),
            _kv_line("MEM", rows.get("Memory"), "DSK", rows.get("Disk")),
            _kv_line("NET", rows.get("Network"), None, None),
        ]
    if snapshot.name == "workstation":
        return [
            _kv_line("GPU", rows.get("GPU"), "iGPU", rows.get("AMD iGPU")),
            _kv_line("CPU", rows.get("CPU"), "MEM", rows.get("Memory")),
            _kv_line("DSK", rows.get("Disk"), "NET", rows.get("Network")),
        ]
    if snapshot.name == "vllm":
        return [
            _kv_line("REQ", rows.get("Requests"), "KV", rows.get("KV cache")),
            _kv_line("TPS", rows.get("Throughput"), "TTFT", rows.get("TTFT")),
            _kv_line("MODEL", rows.get("Model"), "API", rows.get("Endpoint")),
            _kv_line("ALIAS", rows.get("Aliases"), None, None),
        ]
    if snapshot.name == "codex":
        lines = [
            _kv_line("PLAN", rows.get("Plan"), "SESS", rows.get("Sessions")),
            _kv_line("TODAY", rows.get("Tokens today"), "OUT", rows.get("Output")),
            _kv_line("WEEK", rows.get("Tokens week"), "COV", rows.get("Coverage")),
        ]
        limit_views = _codex_rate_limit_views(snapshot.metrics)
        if limit_views:
            left = limit_views[0]
            right = limit_views[1] if len(limit_views) > 1 else None
            lines.append(
                _kv_line(
                    str(left["short_label"]),
                    rows.get(str(left["label"])),
                    str(right["short_label"]) if right else None,
                    rows.get(str(right["label"])) if right else None,
                )
            )
        return lines
    return [_kv_line(str(label), str(value), None, None) for label, value in snapshot.rows[:3]]


def _spacious_detail_lines(snapshot: MetricSnapshot, rows: dict[str, str]) -> list[Text]:
    if snapshot.errors and not rows:
        return [_wide_kv_line("ERROR", snapshot.errors[0])]
    labels = {
        "spark": tuple(rows),
        "workstation": ("GPU", "AMD iGPU", "CPU", "Memory", "Disk", "Network", "Processes"),
        "codex": (
            "Plan",
            "Sessions",
            "Tokens today",
            "Tokens week",
            "Output",
            "Coverage",
            *(str(view["label"]) for view in _codex_rate_limit_views(snapshot.metrics)),
            "Estimate",
        ),
    }.get(snapshot.name)
    if not labels:
        labels = tuple(str(label) for label, _value in snapshot.rows[:5])
    return [_wide_kv_line(_short_label(label), rows.get(label)) for label in labels if label in rows]


def _gauge_line(gauges: list[tuple[str, float | None]]) -> Text:
    text = Text()
    for index, (label, value) in enumerate(gauges):
        if index:
            text.append("  ", style=MOCHA["div"])
        text.append(f"{label:<4} ", style=MOCHA["inactive"])
        text.append_text(_meter(value, width=18, show_percent=True, label=label))
    return text


def _kv_line(left_key: str, left_value: str | None, right_key: str | None, right_value: str | None) -> Text:
    text = Text()
    text.append(f"{left_key:<5} ", style=MOCHA["hi"])
    text.append(_trim(left_value or "n/a", 30), style=MOCHA["main_fg"])
    if right_key is not None:
        text.append("  ", style=MOCHA["div"])
        text.append(f"{right_key:<5} ", style=MOCHA["hi"])
        text.append(_trim(right_value or "n/a", 22), style=MOCHA["main_fg"])
    return text


def _wide_kv_line(key: str, value: str | None) -> Text:
    text = Text()
    text.append(f"{key:<5} ", style=MOCHA["hi"])
    text.append(_trim(value or "n/a", 72), style=MOCHA["main_fg"])
    return text


def _short_label(label: str) -> str:
    return {
        "AMD iGPU": "iGPU",
        "Spark RAG": "RAG",
        "HiDream": "IMAGE",
        "Memory": "MEM",
        "Processes": "PROC",
        "Network": "NET",
        "5h limit": "5H",
        "Weekly": "7D",
        "Sessions": "SESS",
        "Tokens today": "TODAY",
        "Tokens week": "WEEK",
        "Output": "OUT",
        "Coverage": "COV",
        "Estimate": "COST",
    }.get(label, label.upper()[:5])


def _trim(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 1)] + "…"


def _pairs(items: list) -> Iterable[tuple[object, object]]:
    iterator = iter(items)
    for left in iterator:
        right = next(iterator, "")
        yield left, right


def _meter(value: float | int | None, *, width: int, show_percent: bool, label: str = "") -> Text:
    if value is None:
        return Text("n/a", style=MOCHA["inactive"])
    pct = max(0.0, min(100.0, float(value)))
    filled = int(round(width * pct / 100.0))
    color = _meter_color(label, pct)
    text = Text()
    text.append("━" * filled, style=f"bold {color}")
    text.append("━" * (width - filled), style=MOCHA["meter_bg"])
    if show_percent:
        text.append(f" {pct:>3.0f}%", style=f"bold {color}")
    return text


def _meter_color(label: str, pct: float) -> str:
    key = label.strip().upper()
    if key in {"GPU", "RUN"}:
        if pct >= 70:
            return MOCHA["blue"]
        if pct >= 25:
            return MOCHA["sky"]
        return MOCHA["inactive"]
    if key == "CPU":
        if pct >= 95:
            return MOCHA["red"]
        if pct >= 85:
            return MOCHA["yellow"]
        return MOCHA["green"]
    if pct >= 90:
        return MOCHA["red"]
    if pct >= 70:
        return MOCHA["yellow"]
    return MOCHA["green"]


def _sparkline(values: list[float], *, width: int) -> str:
    if not values:
        return "n/a"
    ticks = "▁▂▃▄▅▆▇█"
    values = values[-width:]
    low = min(values)
    high = max(values)
    if high <= low:
        return ticks[0] * min(len(values), width)
    chars = []
    for value in values:
        index = int((value - low) / (high - low) * (len(ticks) - 1))
        chars.append(ticks[index])
    return "".join(chars)


def _trend_label(snapshot: MetricSnapshot) -> str:
    return {
        "workstation": "pressure",
        "spark": "pressure",
        "vllm": "kv/queue",
        "codex": "quota",
    }.get(snapshot.name, "trend")


def _history_value(snapshot: MetricSnapshot) -> float | None:
    metrics = snapshot.metrics
    if snapshot.name == "workstation":
        memory = metrics.get("memory") if isinstance(metrics.get("memory"), dict) else {}
        gpu = metrics.get("gpu") if isinstance(metrics.get("gpu"), dict) else {}
        return _max_num(
            _num(metrics.get("cpu_percent")),
            _num(memory.get("percent")),
            _num(gpu.get("mem_percent")),
            _disk_percent(metrics),
        )
    if snapshot.name == "spark":
        memory = metrics.get("memory") if isinstance(metrics.get("memory"), dict) else {}
        gpu = metrics.get("gpu") if isinstance(metrics.get("gpu"), dict) else {}
        return _max_num(
            _num(metrics.get("cpu_percent")),
            _num(memory.get("percent")),
            _num(gpu.get("mem_percent")),
            _disk_percent(metrics),
        )
    if snapshot.name == "vllm":
        kv_cache = _num(metrics.get("kv_cache_usage_percent"))
        waiting = _num(metrics.get("waiting"))
        queue = None if waiting is None else min(100.0, waiting / 5.0 * 100.0)
        return _max_num(kv_cache, queue)
    if snapshot.name == "codex":
        return _max_num(*(_num(view.get("used_percent")) for view in _codex_rate_limit_views(metrics)))
    return None


def _gauges_for(snapshot: MetricSnapshot) -> list[tuple[str, float | None]]:
    metrics = snapshot.metrics
    if snapshot.name == "workstation":
        memory = metrics.get("memory") if isinstance(metrics.get("memory"), dict) else {}
        gpu = metrics.get("gpu") if isinstance(metrics.get("gpu"), dict) else {}
        return [
            ("CPU", _num(metrics.get("cpu_percent"))),
            ("RAM", _num(memory.get("percent"))),
            ("GPU", _num(gpu.get("util_percent"))),
            ("DSK", _disk_percent(metrics)),
        ]
    if snapshot.name == "spark":
        memory = metrics.get("memory") if isinstance(metrics.get("memory"), dict) else {}
        gpu = metrics.get("gpu") if isinstance(metrics.get("gpu"), dict) else {}
        disks = metrics.get("disks") if isinstance(metrics.get("disks"), dict) else {}
        root_disk = disks.get("/") if isinstance(disks.get("/"), dict) else {}
        return [
            ("GPU", _num(gpu.get("util_percent"))),
            ("RAM", _num(memory.get("percent"))),
            ("CPU", _num(metrics.get("cpu_percent"))),
            ("DSK", _num(root_disk.get("percent"))),
        ]
    if snapshot.name == "vllm":
        waiting = _num(metrics.get("waiting"))
        running = _num(metrics.get("running"))
        return [
            ("KV", _num(metrics.get("kv_cache_usage_percent"))),
            ("QUE", None if waiting is None else min(100.0, waiting / 5.0 * 100.0)),
            ("RUN", None if running is None else min(100.0, running / 8.0 * 100.0)),
        ]
    if snapshot.name == "codex":
        return [
            (str(view["short_label"]), _num(view.get("used_percent")))
            for view in _codex_rate_limit_views(metrics)
        ]
    return []


def _rate_limit_percent(limit: dict[str, object]) -> float | None:
    display = _num(limit.get("display_used_percent"))
    return display if display is not None else _num(limit.get("used_percent"))


def _codex_rate_limit_views(metrics: dict[str, object]) -> list[dict[str, object]]:
    configured = metrics.get("rate_limit_views")
    if isinstance(configured, list):
        valid = [view for view in configured if isinstance(view, dict) and view.get("label") and view.get("short_label")]
        if valid:
            return valid

    limits = metrics.get("rate_limits") if isinstance(metrics.get("rate_limits"), dict) else {}
    views: list[dict[str, object]] = []
    for index, key in enumerate(("primary", "secondary"), start=1):
        limit = limits.get(key)
        if not isinstance(limit, dict):
            continue
        window = _num(limit.get("window_minutes"))
        if window == 300:
            label, short_label = "5h limit", "5H"
        elif window == 1440:
            label, short_label = "Daily", "24H"
        elif window == 10080:
            label, short_label = "Weekly", "7D"
        else:
            label, short_label = f"Usage limit {index}", f"LIM{index}"
        views.append(
            {
                "key": key,
                "label": label,
                "short_label": short_label,
                "used_percent": _rate_limit_percent(limit),
            }
        )
    return views


def _num(value: object) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _max_num(*values: float | None) -> float | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return max(present)


def _disk_percent(metrics: dict[str, object]) -> float | None:
    disks = metrics.get("disks") if isinstance(metrics.get("disks"), dict) else {}
    values = [_num(disk.get("percent")) for disk in disks.values() if isinstance(disk, dict)]
    return max((value for value in values if value is not None), default=None)
