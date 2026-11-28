from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Sequence

from terminal_monitor.models import MetricSnapshot, Severity, utc_now


@dataclass(slots=True)
class CommandResult:
    args: Sequence[str]
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


class BaseCollector:
    name = "base"
    title = "Base"

    def __init__(self, config: dict, *, interval_seconds: float, timeout_seconds: float | None = None) -> None:
        self.config = config
        self.interval_seconds = float(interval_seconds)
        self.timeout_seconds = float(timeout_seconds or max(2.0, interval_seconds - 1.0))
        self.stale_after_seconds = self.interval_seconds * float(config["refresh"].get("stale_after_multiplier", 2))

    async def collect(self) -> MetricSnapshot:  # pragma: no cover - abstract
        raise NotImplementedError

    async def sample(self) -> MetricSnapshot:
        try:
            return await asyncio.wait_for(self.collect(), timeout=max(self.timeout_seconds + 1.0, 1.0))
        except asyncio.TimeoutError:
            return self.error_snapshot("collector timeout", severity=Severity.DOWN)
        except Exception as exc:  # collectors must not take down the TUI
            return self.error_snapshot(f"{type(exc).__name__}: {exc}", severity=Severity.DOWN)

    def snapshot(
        self,
        *,
        severity: Severity,
        metrics: dict | None = None,
        rows: list[tuple[str, str]] | None = None,
        errors: list[str] | None = None,
        message: str = "",
    ) -> MetricSnapshot:
        return MetricSnapshot(
            name=self.name,
            title=self.title,
            severity=severity,
            metrics=metrics or {},
            rows=rows or [],
            updated_at=utc_now(),
            interval_seconds=self.interval_seconds,
            stale_after_seconds=self.stale_after_seconds,
            errors=errors or [],
            message=message,
        )

    def error_snapshot(self, message: str, *, severity: Severity = Severity.DOWN) -> MetricSnapshot:
        return self.snapshot(severity=severity, rows=[("status", "n/a")], errors=[message], message=message)


async def run_command(args: Sequence[str], *, timeout: float) -> CommandResult:
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        return CommandResult(
            args=args,
            returncode=proc.returncode,
            stdout=stdout_b.decode("utf-8", errors="replace"),
            stderr=stderr_b.decode("utf-8", errors="replace"),
        )
    except asyncio.TimeoutError:
        proc.kill()
        stdout_b, stderr_b = await proc.communicate()
        return CommandResult(
            args=args,
            returncode=124,
            stdout=stdout_b.decode("utf-8", errors="replace"),
            stderr=stderr_b.decode("utf-8", errors="replace"),
            timed_out=True,
        )
