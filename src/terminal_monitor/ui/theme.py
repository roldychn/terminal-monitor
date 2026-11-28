from __future__ import annotations

from terminal_monitor.models import Severity

SEVERITY_COLORS = {
    Severity.OK: "green",
    Severity.UNKNOWN: "dim",
    Severity.WARN: "yellow",
    Severity.DEGRADED: "yellow",
    Severity.STALE: "yellow",
    Severity.CRITICAL: "red",
    Severity.DOWN: "red",
}

APP_CSS = """
Screen {
    background: $surface;
}

#status-line {
    dock: top;
    height: auto;
    padding: 0 1;
    background: $panel;
    color: $text;
}

#dashboard {
    layout: grid;
    grid-size: 2 2;
    grid-gutter: 1 2;
    padding: 1;
}

MetricPanel {
    height: 1fr;
    min-height: 8;
}

/* Note: Textual 8.x uses on_breakpoint() for responsive layout, not CSS @media.
   Responsive handling is done in MetricPanel.render() instead. */
"""
