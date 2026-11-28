from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime
from typing import Iterable

from terminal_monitor.collectors import CodexCollector, SparkCollector, VLLMCollector, WorkstationCollector
from terminal_monitor.config import default_interval, load_config
from terminal_monitor.models import MetricSnapshot, STATUS_DOT, Severity, worst_severity


def build_collectors(config: dict) -> list:
    return [
        SparkCollector(config),
        WorkstationCollector(config),
        VLLMCollector(config),
        CodexCollector(config),
    ]


async def collect_once(config_path: str | None = None) -> list[MetricSnapshot]:
    config = load_config(config_path)
    collectors = build_collectors(config)
    return await asyncio.gather(*(collector.sample() for collector in collectors))


async def print_once(config_path: str | None = None, *, as_json: bool = False) -> None:
    snapshots = await collect_once(config_path)
    if as_json:
        print(json.dumps([snapshot.to_dict() for snapshot in snapshots], indent=2, ensure_ascii=False, default=str))
        return
    for snapshot in snapshots:
        snap = snapshot.with_freshness()
        print(f"{snap.title}: {snap.status_text} ({snap.message or 'fresh'})")
        for label, value in snap.rows:
            print(f"  {label:12} {value}")
        if snap.errors:
            print(f"  errors       {'; '.join(snap.errors)}")


def run_tui(config_path: str | None = None, *, backend: str = "auto") -> None:
    if backend not in {"auto", "rich", "textual"}:
        raise ValueError(f"Unknown backend: {backend}")
    if backend == "rich":
        _run_rich_tui(config_path)
        return
    try:
        _run_textual_tui(config_path)
    except ModuleNotFoundError as exc:
        if backend == "textual" or exc.name != "textual":
            raise
        _run_rich_tui(config_path)


def _run_rich_tui(config_path: str | None = None) -> None:
    from terminal_monitor.ui.rich_dashboard_btop import run_rich_tui

    config = load_config(config_path)
    run_rich_tui(config, build_collectors(config))


def _run_textual_tui(config_path: str | None = None) -> None:
    # Import Textual lazily so `--once` and collector tests work before the dependency is installed.
    from textual.app import App, ComposeResult
    from textual.containers import Grid
    from textual.widgets import Footer, Header, Static

    from terminal_monitor.ui.panels import MetricPanel
    from terminal_monitor.ui.theme import APP_CSS

    class TerminalMonitorApp(App):
        CSS = APP_CSS
        BINDINGS = [
            ("q", "quit", "Quit"),
            ("ctrl+c", "quit", "Quit"),
            ("r", "refresh", "Refresh"),
            ("p", "pause", "Pause"),
            ("+", "interval_up", "Slower"),
            ("-", "interval_down", "Faster"),
            ("?", "help", "Help"),
            ("l", "help", "Details"),
        ]

        def __init__(self) -> None:
            super().__init__()
            self.config = load_config(config_path)
            self.collectors = build_collectors(self.config)
            self.snapshots: dict[str, MetricSnapshot] = {
                collector.name: MetricSnapshot(name=collector.name, title=collector.title, interval_seconds=collector.interval_seconds)
                for collector in self.collectors
            }
            self.panel_widgets: dict[str, MetricPanel] = {}
            self.poll_tasks: list[asyncio.Task] = []
            self.paused = False
            self.help_visible = False
            self.global_interval = default_interval(self.config)
            self._refresh_lock = asyncio.Lock()
            self._refresh_task: asyncio.Task | None = None

        def compose(self) -> ComposeResult:
            yield Header(show_clock=True)
            yield Static("Terminal Monitor starting...", id="status-line")
            with Grid(id="dashboard"):
                yield MetricPanel("Spark", "spark", id="spark")
                yield MetricPanel("Workstation", "workstation", id="workstation")
                yield MetricPanel("vLLM", "vllm", id="vllm")
                yield MetricPanel("Codex", "codex", id="codex")
            yield Footer()

        async def on_mount(self) -> None:
            self.panel_widgets = {
                "spark": self.query_one("#spark", MetricPanel),
                "workstation": self.query_one("#workstation", MetricPanel),
                "vllm": self.query_one("#vllm", MetricPanel),
                "codex": self.query_one("#codex", MetricPanel),
            }
            self.set_interval(float(self.config["refresh"].get("ui_repaint_seconds", 1)), self.refresh_panels)
            await self.force_refresh()
            self.poll_tasks = [asyncio.create_task(self.poll_loop(collector), name=f"poll-{collector.name}") for collector in self.collectors]

        async def on_unmount(self) -> None:
            for task in self.poll_tasks:
                task.cancel()
            if self._refresh_task is not None:
                self._refresh_task.cancel()
            await asyncio.gather(*self.poll_tasks, return_exceptions=True)

        async def poll_loop(self, collector) -> None:
            while True:
                if not self.paused:
                    await self.sample_collector(collector)
                await asyncio.sleep(max(1.0, collector.interval_seconds))

        async def sample_collector(self, collector) -> None:
            snapshot = await collector.sample()
            self.snapshots[collector.name] = snapshot
            widget = self.panel_widgets.get(collector.name)
            if widget is not None:
                widget.update_snapshot(snapshot)
            self.refresh_status_line()

        async def force_refresh(self) -> None:
            async with self._refresh_lock:
                await asyncio.gather(*(self.sample_collector(collector) for collector in self.collectors))
                self.refresh_panels()

        def refresh_panels(self) -> None:
            for name, snapshot in self.snapshots.items():
                widget = self.panel_widgets.get(name)
                if widget is not None:
                    widget.update_snapshot(snapshot.with_freshness())
            self.refresh_status_line()

        def refresh_status_line(self) -> None:
            overall = _overall_status(self.snapshots.values())
            updated = datetime.now().strftime("%H:%M:%S")
            paused = " | PAUSED" if self.paused else ""
            text = f"Terminal Monitor | {STATUS_DOT[overall]} | refresh {self.global_interval:.0f}s | updated {updated}{paused} | r refresh | p pause | +/- interval | ? help | q quit"
            if self.help_visible:
                text += "\nRead-only checks only: Spark over SSH, workstation psutil/nvidia-smi, vLLM GET /v1/models + /metrics, Codex local JSONL/session files. No restarts, no prompts, no image generation."
            self.query_one("#status-line", Static).update(text)

        def action_refresh(self) -> None:
            # Coalesce: skip if a manual refresh is already in progress
            if self._refresh_task is not None and not self._refresh_task.done():
                return
            self._refresh_task = asyncio.create_task(self.force_refresh())

        def action_pause(self) -> None:
            self.paused = not self.paused
            self.refresh_status_line()

        def action_interval_up(self) -> None:
            max_interval = float(self.config["refresh"].get("max_interval_seconds", 60))
            for collector in self.collectors:
                collector.interval_seconds = min(max_interval, collector.interval_seconds + 1)
            self.global_interval = min(max_interval, self.global_interval + 1)
            self.refresh_status_line()

        def action_interval_down(self) -> None:
            min_interval = float(self.config["refresh"].get("min_interval_seconds", 2))
            for collector in self.collectors:
                collector.interval_seconds = max(min_interval, collector.interval_seconds - 1)
            self.global_interval = max(min_interval, self.global_interval - 1)
            self.refresh_status_line()

        def action_help(self) -> None:
            self.help_visible = not self.help_visible
            self.refresh_status_line()

    TerminalMonitorApp().run()


def _overall_status(snapshots: Iterable[MetricSnapshot]) -> Severity:
    return worst_severity(snapshot.with_freshness().severity for snapshot in snapshots)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only terminal dashboard for Spark, workstation, vLLM, and Codex usage.")
    parser.add_argument("--config", help="Path to YAML config file. Defaults to ./config.yaml then ~/.config/terminal-monitor/config.yaml")
    parser.add_argument("--once", action="store_true", help="Collect one sample and print it without starting the TUI")
    parser.add_argument("--json", action="store_true", help="With --once, emit JSON")
    parser.add_argument("--backend", choices=["auto", "rich", "textual"], default="auto", help="TUI backend. auto uses Textual if installed, otherwise Rich.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.once:
        asyncio.run(print_once(args.config, as_json=args.json))
    else:
        run_tui(args.config, backend=args.backend)


if __name__ == "__main__":
    main()
