from __future__ import annotations

import asyncio
import sys
import termios
import time
from collections import deque
from typing import Iterable

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from terminal_monitor.models import MetricSnapshot, Severity, format_age


SEVERITY_COLORS: dict[Severity, str] = {
    Severity.OK: "green",
    Severity.UNKNOWN: "dim",
    Severity.WARN: "yellow",
    Severity.DEGRADED: "yellow",
    Severity.STALE: "yellow",
    Severity.CRITICAL: "red",
    Severity.DOWN: "bold red",
}

_MOUSE_REPORTING_OFF = "\033[?9l\033[?1000l\033[?1001l\033[?1002l\033[?1003l\033[?1004l\033[?1005l\033[?1006l\033[?1007l\033[?1015l\033[?1016l"


class _TerminalInputGuard:
    def __init__(self, console: Console) -> None:
        self.console = console
        self.fd: int | None = None
        self.original_attrs: list | None = None

    def __enter__(self) -> "_TerminalInputGuard":
        self.disable_mouse_reporting()
        if sys.stdin.isatty():
            try:
                self.fd = sys.stdin.fileno()
                self.original_attrs = termios.tcgetattr(self.fd)
                attrs = list(self.original_attrs)
                attrs[3] = int(attrs[3]) & ~termios.ECHO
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
    snapshots: dict[str, MetricSnapshot] = {
        collector.name: MetricSnapshot(name=collector.name, title=collector.title, interval_seconds=collector.interval_seconds)
        for collector in collectors
    }
    collector_by_name = {collector.name: collector for collector in collectors}
    next_due = {collector.name: 0.0 for collector in collectors}
    running: dict[str, asyncio.Task] = {}
    histories: dict[str, deque[float]] = {collector.name: deque(maxlen=36) for collector in collectors}
    ui_interval = float(config["refresh"].get("ui_repaint_seconds", 1))

    with _TerminalInputGuard(console) as terminal_guard, Live(
        render_dashboard(snapshots.values(), histories, console.size.width),
        console=console,
        screen=True,
        refresh_per_second=max(2, int(1 / max(ui_interval, 0.25))),
    ) as live:
        terminal_guard.disable_mouse_reporting()
        while True:
            now = time.monotonic()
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

            live.update(render_dashboard(snapshots.values(), histories, console.size.width))
            terminal_guard.disable_mouse_reporting()
            await asyncio.sleep(max(0.2, min(ui_interval, 1.0)))


def render_dashboard(snapshots: Iterable[MetricSnapshot], histories: dict[str, deque[float]], width: int = 120) -> Group:
    snap_list = [snapshot.with_freshness() for snapshot in snapshots]
    panels = [_render_panel(snapshot, histories.get(snapshot.name, deque())) for snapshot in snap_list]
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

    footer = Text.assemble(
        ("Live polling", "bold"),
        (" | Spark over SSH | workstation psutil/nvidia-smi/sysfs | vLLM /v1/models + /metrics | Codex local JSONL rate limits", "dim"),
        (" | Ctrl+C quit", "yellow"),
    )
    return Group(grid, Panel(footer, border_style="dim", padding=(0, 1)))


def _render_panel(snapshot: MetricSnapshot, history: deque[float]) -> Panel:
    color = SEVERITY_COLORS.get(snapshot.severity, "white")
    age = "waiting" if snapshot.severity == Severity.UNKNOWN else f"{format_age(snapshot.age_seconds)} ago"
    status = Text.assemble((snapshot.status_text, color), ("  "), (age, "dim"))

    gauges = _gauges_for(snapshot)
    gauge_table = Table.grid(expand=True)
    gauge_table.add_column("name", no_wrap=True, ratio=1)
    gauge_table.add_column("bar", ratio=4)
    for label, value in gauges:
        gauge_table.add_row(Text(label, style="bold"), _meter(value))

    row_table = Table.grid(expand=True)
    row_table.add_column("metric", no_wrap=True, ratio=1)
    row_table.add_column("value", ratio=4)
    for label, value in snapshot.rows[:8]:
        row_table.add_row(Text(str(label), style="cyan"), str(value))
    if not snapshot.rows:
        row_table.add_row(Text("status", style="cyan"), "waiting for first sample")

    trend = _sparkline(list(history))
    footer_text = snapshot.message or (snapshot.errors[0] if snapshot.errors else "fresh")
    if len(footer_text) > 140:
        footer_text = footer_text[:137] + "..."
    footer = Text.assemble(("trend ", "dim"), (trend or "n/a", color), ("  "), (footer_text, "dim" if not snapshot.errors else "yellow"))

    body = Group(status, gauge_table if gauges else Text(""), row_table, footer)
    return Panel(body, title=snapshot.title, border_style=color, padding=(0, 1))


def _pairs(items: list) -> Iterable[tuple[object, object]]:
    iterator = iter(items)
    for left in iterator:
        right = next(iterator, "")
        yield left, right


def _meter(value: float | int | None, *, width: int = 18) -> Text:
    if value is None:
        return Text("n/a", style="dim")
    pct = max(0.0, min(100.0, float(value)))
    filled = int(round(width * pct / 100.0))
    color = "green" if pct < 70 else "yellow" if pct < 90 else "red"
    return Text.assemble((("█" * filled), color), (("░" * (width - filled)), "dim"), (f" {pct:.0f}%", "bold"))


def _sparkline(values: list[float]) -> str:
    if not values:
        return ""
    ticks = "▁▂▃▄▅▆▇█"
    low = min(values)
    high = max(values)
    if high <= low:
        return ticks[0] * min(len(values), 36)
    chars = []
    for value in values[-36:]:
        index = int((value - low) / (high - low) * (len(ticks) - 1))
        chars.append(ticks[index])
    return "".join(chars)


def _history_value(snapshot: MetricSnapshot) -> float | None:
    metrics = snapshot.metrics
    if snapshot.name == "workstation":
        return _num(metrics.get("cpu_percent"))
    if snapshot.name == "spark":
        gpu = metrics.get("gpu") if isinstance(metrics.get("gpu"), dict) else {}
        gpu_util = _num(gpu.get("util_percent"))
        return gpu_util if gpu_util is not None else _num(metrics.get("cpu_percent"))
    if snapshot.name == "vllm":
        kv_cache = _num(metrics.get("kv_cache_usage_percent"))
        if kv_cache is not None:
            return kv_cache
        waiting = _num(metrics.get("waiting"))
        return waiting if waiting is not None else 0.0
    if snapshot.name == "codex":
        values = [value for _label, value in _codex_limit_gauges(metrics) if value is not None]
        return max(values) if values else None
    return None


def _gauges_for(snapshot: MetricSnapshot) -> list[tuple[str, float | None]]:
    metrics = snapshot.metrics
    if snapshot.name == "workstation":
        memory = metrics.get("memory") if isinstance(metrics.get("memory"), dict) else {}
        gpu = metrics.get("gpu") if isinstance(metrics.get("gpu"), dict) else {}
        return [
            ("CPU", _num(metrics.get("cpu_percent"))),
            ("RAM", _num(memory.get("percent"))),
            ("NVIDIA", _num(gpu.get("util_percent"))),
            ("Disk", _disk_percent(metrics)),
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
            ("Disk", _num(root_disk.get("percent"))),
        ]
    if snapshot.name == "vllm":
        waiting = _num(metrics.get("waiting"))
        return [
            ("KV", _num(metrics.get("kv_cache_usage_percent"))),
            ("Queue", None if waiting is None else min(100.0, waiting / 5.0 * 100.0)),
        ]
    if snapshot.name == "codex":
        return _codex_limit_gauges(metrics)
    return []


def _rate_limit_percent(limit: dict[str, object]) -> float | None:
    display = _num(limit.get("display_used_percent"))
    return display if display is not None else _num(limit.get("used_percent"))


def _codex_limit_gauges(metrics: dict[str, object]) -> list[tuple[str, float | None]]:
    configured = metrics.get("rate_limit_views")
    if isinstance(configured, list):
        gauges = [
            (str(view["short_label"]), _num(view.get("used_percent")))
            for view in configured
            if isinstance(view, dict) and view.get("short_label")
        ]
        if gauges:
            return gauges

    limits = metrics.get("rate_limits") if isinstance(metrics.get("rate_limits"), dict) else {}
    gauges: list[tuple[str, float | None]] = []
    for index, key in enumerate(("primary", "secondary"), start=1):
        limit = limits.get(key)
        if not isinstance(limit, dict):
            continue
        window = _num(limit.get("window_minutes"))
        label = "5H" if window == 300 else "7D" if window == 10080 else f"LIM{index}"
        gauges.append((label, _rate_limit_percent(limit)))
    return gauges


def _num(value: object) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _disk_percent(metrics: dict[str, object]) -> float | None:
    disks = metrics.get("disks") if isinstance(metrics.get("disks"), dict) else {}
    values = [_num(disk.get("percent")) for disk in disks.values() if isinstance(disk, dict)]
    return max((value for value in values if value is not None), default=None)
