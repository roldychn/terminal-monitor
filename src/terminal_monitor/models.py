from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Iterable


class Severity(str, Enum):
    """Panel severity labels rendered by the dashboard."""

    UNKNOWN = "UNKNOWN"
    OK = "OK"
    WARN = "WARN"
    DEGRADED = "DEGRADED"
    STALE = "STALE"
    CRITICAL = "CRITICAL"
    DOWN = "DOWN"


_SEVERITY_RANK: dict[Severity, int] = {
    Severity.OK: 0,
    Severity.UNKNOWN: 1,
    Severity.DEGRADED: 2,
    Severity.WARN: 2,
    Severity.STALE: 2,
    Severity.CRITICAL: 3,
    Severity.DOWN: 4,
}


STATUS_DOT: dict[Severity, str] = {
    Severity.OK: "● OK",
    Severity.UNKNOWN: "○ loading",
    Severity.WARN: "● WARN",
    Severity.DEGRADED: "● DEGRADED",
    Severity.STALE: "● STALE",
    Severity.CRITICAL: "● CRITICAL",
    Severity.DOWN: "● DOWN",
}


def severity_rank(value: Severity | str) -> int:
    return _SEVERITY_RANK[Severity(value)]


def worst_severity(values: Iterable[Severity | str]) -> Severity:
    severities = [Severity(v) for v in values]
    if not severities:
        return Severity.UNKNOWN
    return max(severities, key=severity_rank)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def format_age(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{sec:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def format_bytes(num: float | int | None, *, suffix: str = "B") -> str:
    if num is None:
        return "n/a"
    value = float(num)
    for unit in ("", "Ki", "Mi", "Gi", "Ti", "Pi"):
        if abs(value) < 1024.0 or unit == "Pi":
            if unit in ("", "Ki"):
                return f"{value:.0f}{unit}{suffix}"
            return f"{value:.1f}{unit}{suffix}"
        value /= 1024.0
    return f"{value:.1f}Pi{suffix}"


def format_percent(value: float | int | None, *, precision: int = 0) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{precision}f}%"


@dataclass(slots=True)
class MetricSnapshot:
    """A collector result that can be rendered by any panel."""

    name: str
    title: str
    severity: Severity = Severity.UNKNOWN
    metrics: dict[str, Any] = field(default_factory=dict)
    rows: list[tuple[str, str]] = field(default_factory=list)
    updated_at: datetime = field(default_factory=utc_now)
    interval_seconds: float = 5.0
    stale_after_seconds: float = 10.0
    errors: list[str] = field(default_factory=list)
    message: str = ""

    @property
    def age_seconds(self) -> float:
        return (utc_now() - self.updated_at).total_seconds()

    @property
    def status_text(self) -> str:
        return STATUS_DOT.get(self.severity, self.severity.value)

    def with_freshness(self) -> "MetricSnapshot":
        """Return a stale-marked copy if the sample has aged past its budget."""
        if self.severity not in {Severity.DOWN, Severity.UNKNOWN} and self.age_seconds > self.stale_after_seconds:
            return MetricSnapshot(
                name=self.name,
                title=self.title,
                severity=Severity.STALE,
                metrics=self.metrics,
                rows=self.rows,
                updated_at=self.updated_at,
                interval_seconds=self.interval_seconds,
                stale_after_seconds=self.stale_after_seconds,
                errors=self.errors,
                message=self.message or "sample is stale",
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "severity": self.severity.value,
            "metrics": self.metrics,
            "rows": self.rows,
            "updated_at": self.updated_at.isoformat(),
            "age_seconds": round(self.age_seconds, 3),
            "interval_seconds": self.interval_seconds,
            "stale_after_seconds": self.stale_after_seconds,
            "errors": self.errors,
            "message": self.message,
        }
