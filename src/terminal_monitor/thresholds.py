from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from terminal_monitor.models import Severity, worst_severity


def threshold_severity(value: float | int | None, spec: dict[str, Any] | None, *, high_is_bad: bool = True) -> Severity:
    """Evaluate a numeric value against warn/critical thresholds."""
    if value is None or spec is None:
        return Severity.OK
    warn = spec.get("warn")
    critical = spec.get("critical")
    if warn is None and critical is None:
        return Severity.OK
    numeric = float(value)
    if high_is_bad:
        if critical is not None and numeric >= float(critical):
            return Severity.CRITICAL
        if warn is not None and numeric >= float(warn):
            return Severity.WARN
    else:
        if critical is not None and numeric <= float(critical):
            return Severity.CRITICAL
        if warn is not None and numeric <= float(warn):
            return Severity.WARN
    return Severity.OK


def worst_threshold(values: Iterable[Severity]) -> Severity:
    return worst_severity(values)


def percent(used: float | int | None, total: float | int | None) -> float | None:
    if used is None or total in (None, 0):
        return None
    return float(used) / float(total) * 100.0
