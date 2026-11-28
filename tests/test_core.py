from __future__ import annotations

import asyncio
import copy
import os
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from terminal_monitor.collectors.codex import (
    CodexCollector,
    _format_limit,
    _last_token_event,
    _last_token_usage,
    _normalize_rate_limits,
    _normalize_usage,
    _rate_limit_views,
    _scan_rollouts,
)
from terminal_monitor.collectors.spark import _parse_net_dev, _remote_probe_script, _service_enabled, _service_label
from terminal_monitor.collectors.vllm import histogram_quantile, model_identity, parse_prometheus, sum_metric
from terminal_monitor.collectors.workstation import WorkstationCollector
from terminal_monitor.config import DEFAULT_CONFIG, load_config, validate_config
from terminal_monitor.thresholds import percent, threshold_severity
from terminal_monitor.models import MetricSnapshot, Severity


def test_threshold_severity() -> None:
    spec = {"warn": 80, "critical": 90}
    assert threshold_severity(20, spec) == Severity.OK
    assert threshold_severity(80, spec) == Severity.WARN
    assert threshold_severity(95, spec) == Severity.CRITICAL


def test_percent() -> None:
    assert percent(5, 20) == 25.0
    assert percent(1, 0) is None


def test_vllm_prometheus_parse_and_quantile() -> None:
    text = """
# HELP vllm:num_requests_running Active requests
vllm:num_requests_running{engine="0",model_name="Qwen"} 2.0
vllm:num_requests_waiting{engine="0",model_name="Qwen"} 1.0
vllm:time_to_first_token_seconds_bucket{le="0.5"} 5
vllm:time_to_first_token_seconds_bucket{le="1.0"} 10
vllm:time_to_first_token_seconds_bucket{le="+Inf"} 10
"""
    parsed = parse_prometheus(text)
    assert sum_metric(parsed, "vllm:num_requests_running") == 2.0
    assert sum_metric(parsed, "vllm:num_requests_waiting") == 1.0
    assert histogram_quantile(parsed, "vllm:time_to_first_token_seconds", 0.5) == 0.5


def test_vllm_gpu_cache_metric_name() -> None:
    parsed = parse_prometheus('vllm:gpu_cache_usage_perc{engine="0"} 0.42\n')
    assert sum_metric(parsed, "vllm:gpu_cache_usage_perc") == 0.42


def test_vllm_model_identity_separates_root_from_served_aliases() -> None:
    root, aliases = model_identity(
        [
            {"id": "nvidia/Qwen3.6-27B-NVFP4", "root": "nvidia/Qwen3.6-27B-NVFP4"},
            {"id": "Qwen/Qwen3.6-27B-FP8", "root": "nvidia/Qwen3.6-27B-NVFP4"},
        ]
    )

    assert root == "nvidia/Qwen3.6-27B-NVFP4"
    assert aliases == ["Qwen/Qwen3.6-27B-FP8"]


def test_vllm_histogram_quantile_aggregates_duplicate_bucket_series() -> None:
    text = """
vllm:time_to_first_token_seconds_bucket{model_name="a",le="1.0"} 5
vllm:time_to_first_token_seconds_bucket{model_name="a",le="2.0"} 10
vllm:time_to_first_token_seconds_bucket{model_name="a",le="+Inf"} 10
vllm:time_to_first_token_seconds_bucket{model_name="b",le="1.0"} 5
vllm:time_to_first_token_seconds_bucket{model_name="b",le="2.0"} 10
vllm:time_to_first_token_seconds_bucket{model_name="b",le="+Inf"} 10
"""
    parsed = parse_prometheus(text)
    assert histogram_quantile(parsed, "vllm:time_to_first_token_seconds", 0.5) == 1.0


def test_codex_last_cumulative_token_count(tmp_path: Path) -> None:
    fp = tmp_path / "rollout.jsonl"
    fp.write_text(
        '\n'.join(
            [
                '{"type":"event_msg","payload":{"type":"token_count","info":{"total_token_usage":{"input_tokens":100,"cached_input_tokens":80,"output_tokens":5,"reasoning_output_tokens":2,"total_tokens":105}}}}',
                '{"type":"event_msg","payload":{"type":"token_count","info":{"total_token_usage":{"input_tokens":300,"cached_input_tokens":200,"output_tokens":15,"reasoning_output_tokens":4,"total_tokens":315}}}}',
            ]
        ),
        encoding="utf-8",
    )
    usage, bad = _last_token_usage(fp)
    assert bad == 0
    normalized = _normalize_usage(usage or {})
    assert normalized["input_tokens"] == 300
    assert normalized["net_input_tokens"] == 100
    assert normalized["output_tokens"] == 15


def test_codex_last_rate_limits(tmp_path: Path) -> None:
    fp = tmp_path / "rollout.jsonl"
    fp.write_text(
        '\n'.join(
            [
                '{"timestamp":"2026-05-09T03:56:19.832Z","type":"event_msg","payload":{"type":"token_count","info":null,"rate_limits":{"limit_id":"codex","primary":{"used_percent":76.0,"window_minutes":300,"resets_at":1778303040},"secondary":{"used_percent":51.0,"window_minutes":10080,"resets_at":1778550007},"plan_type":"prolite"}}}',
                '{"timestamp":"2026-05-09T03:56:22.057Z","type":"event_msg","payload":{"type":"token_count","info":{"total_token_usage":{"input_tokens":31854,"cached_input_tokens":7040,"output_tokens":73,"reasoning_output_tokens":55,"total_tokens":31927},"model_context_window":258400},"rate_limits":{"limit_id":"codex","primary":{"used_percent":77.0,"window_minutes":300,"resets_at":1778303040},"secondary":{"used_percent":52.0,"window_minutes":10080,"resets_at":1778550007},"plan_type":"prolite"}}}',
            ]
        ),
        encoding="utf-8",
    )
    usage, limits, stamp, context_window, bad = _last_token_event(fp, ZoneInfo("Asia/Shanghai"))
    assert bad == 0
    assert usage is not None
    assert limits is not None
    assert limits["primary"]["used_percent"] == 77.0
    assert stamp is not None
    assert stamp.hour == 11
    assert context_window == 258400


def test_codex_latest_rate_limits_prefer_recent_file_write(tmp_path: Path) -> None:
    tz = ZoneInfo("Asia/Shanghai")
    today_start = datetime.now(tz).replace(hour=0, minute=0, second=0, microsecond=0)
    week_start = today_start - timedelta(days=today_start.weekday())
    session_dir = tmp_path / "sessions" / f"{today_start.year:04d}" / f"{today_start.month:02d}" / f"{today_start.day:02d}"
    session_dir.mkdir(parents=True)
    older = session_dir / "older.jsonl"
    newer = session_dir / "newer.jsonl"
    older_event = today_start + timedelta(hours=1)
    older_observed = today_start + timedelta(hours=1, minutes=1)
    newer_observed = today_start + timedelta(hours=2)
    older_timestamp = older_event.astimezone(ZoneInfo("UTC")).isoformat().replace("+00:00", "Z")
    older.write_text(
        f'{{"timestamp":"{older_timestamp}","type":"event_msg","payload":{{"type":"token_count","info":null,"rate_limits":{{"primary":{{"used_percent":15.0}},"secondary":{{"used_percent":65.0}}}}}}}}\n',
        encoding="utf-8",
    )
    newer.write_text(
        '{"type":"event_msg","payload":{"type":"token_count","info":null,"rate_limits":{"primary":{"used_percent":18.0},"secondary":{"used_percent":66.0}}}}\n',
        encoding="utf-8",
    )
    os.utime(older, (older_observed.timestamp(), older_observed.timestamp()))
    os.utime(newer, (newer_observed.timestamp(), newer_observed.timestamp()))

    rollout = _scan_rollouts(tmp_path / "sessions", tz, today_start, week_start)

    limits = rollout["latest_rate_limits"]
    assert limits["primary"]["used_percent"] == 18.0
    assert limits["secondary"]["used_percent"] == 66.0
    assert rollout["latest_rate_limit_file"] == str(newer)
    assert rollout["latest_rate_limit_observed_at"] == newer_observed.isoformat()


def test_codex_rate_limits_prefer_newer_reset_window_over_newer_write(tmp_path: Path) -> None:
    tz = ZoneInfo("Asia/Shanghai")
    today_start = datetime(2026, 5, 10, tzinfo=tz)
    week_start = today_start - timedelta(days=today_start.weekday())
    session_dir = tmp_path / "sessions" / "2026" / "05" / "10"
    session_dir.mkdir(parents=True)
    stale = session_dir / "stale.jsonl"
    fresh = session_dir / "fresh.jsonl"
    stale_observed = today_start + timedelta(hours=16, minutes=20)
    fresh_observed = today_start + timedelta(hours=16, minutes=8)
    stale.write_text(
        '{"type":"event_msg","payload":{"type":"token_count","info":null,"rate_limits":{"primary":{"used_percent":42.0,"resets_at":1778400434},"secondary":{"used_percent":69.0,"resets_at":1778550007}}}}\n',
        encoding="utf-8",
    )
    fresh.write_text(
        '{"type":"event_msg","payload":{"type":"token_count","info":null,"rate_limits":{"primary":{"used_percent":4.0,"resets_at":1778418437},"secondary":{"used_percent":70.0,"resets_at":1778550007}}}}\n',
        encoding="utf-8",
    )
    os.utime(stale, (stale_observed.timestamp(), stale_observed.timestamp()))
    os.utime(fresh, (fresh_observed.timestamp(), fresh_observed.timestamp()))

    rollout = _scan_rollouts(tmp_path / "sessions", tz, today_start, week_start)

    limits = rollout["latest_rate_limits"]
    assert limits["primary"]["used_percent"] == 4.0
    assert limits["primary"]["resets_at"] == 1778418437
    assert rollout["latest_rate_limit_file"] == str(fresh)


def test_codex_rate_limits_ignore_old_candidate_with_later_reset(tmp_path: Path) -> None:
    tz = ZoneInfo("Asia/Shanghai")
    today_start = datetime(2026, 8, 16, tzinfo=tz)
    week_start = today_start - timedelta(days=today_start.weekday())
    session_dir = tmp_path / "sessions" / "2026" / "08" / "16"
    session_dir.mkdir(parents=True)
    old = session_dir / "old.jsonl"
    current = session_dir / "current.jsonl"
    old_observed = today_start + timedelta(hours=10)
    current_observed = today_start + timedelta(hours=12)
    old.write_text(
        f'{{"type":"event_msg","payload":{{"type":"token_count","info":null,"rate_limits":{{"primary":{{"used_percent":0.0,"window_minutes":10080,"resets_at":{int((today_start + timedelta(days=7)).timestamp())}}}}}}}}}\n',
        encoding="utf-8",
    )
    current.write_text(
        f'{{"type":"event_msg","payload":{{"type":"token_count","info":null,"rate_limits":{{"primary":{{"used_percent":91.0,"window_minutes":10080,"resets_at":{int((today_start + timedelta(days=5)).timestamp())}}},"secondary":null}}}}}}\n',
        encoding="utf-8",
    )
    os.utime(old, (old_observed.timestamp(), old_observed.timestamp()))
    os.utime(current, (current_observed.timestamp(), current_observed.timestamp()))

    rollout = _scan_rollouts(tmp_path / "sessions", tz, today_start, week_start)

    assert rollout["latest_rate_limits"]["primary"]["used_percent"] == 91.0
    assert rollout["latest_rate_limit_file"] == str(current)


def test_codex_scan_rollouts_includes_active_session_from_previous_week_path(tmp_path: Path) -> None:
    tz = ZoneInfo("Asia/Shanghai")
    today_start = datetime(2026, 5, 11, tzinfo=tz)
    week_start = today_start - timedelta(days=today_start.weekday())
    stale_dir = tmp_path / "sessions" / "2026" / "05" / "11"
    active_dir = tmp_path / "sessions" / "2026" / "05" / "10"
    stale_dir.mkdir(parents=True)
    active_dir.mkdir(parents=True)
    stale = stale_dir / "stale.jsonl"
    active = active_dir / "active.jsonl"
    active_at = today_start + timedelta(hours=1, minutes=48)
    active_timestamp = active_at.astimezone(ZoneInfo("UTC")).isoformat().replace("+00:00", "Z")
    active_reset = int((today_start + timedelta(hours=6, minutes=48)).timestamp())
    stale.write_text(
        '{"timestamp":"2026-05-10T16:24:22.132Z","type":"event_msg","payload":{"type":"token_count","info":null,"rate_limits":{"primary":{"used_percent":1.0,"window_minutes":300,"resets_at":1778446018},"secondary":{"used_percent":71.0,"window_minutes":10080,"resets_at":1778550007}}}}\n',
        encoding="utf-8",
    )
    active.write_text(
        f'{{"timestamp":"{active_timestamp}","type":"event_msg","payload":{{"type":"token_count","info":{{"total_token_usage":{{"input_tokens":10,"cached_input_tokens":2,"output_tokens":3,"reasoning_output_tokens":1,"total_tokens":13}},"model_context_window":258400}},"rate_limits":{{"primary":{{"used_percent":2.0,"window_minutes":300,"resets_at":{active_reset}}},"secondary":{{"used_percent":71.0,"window_minutes":10080,"resets_at":1778550007}}}}}}}}\n',
        encoding="utf-8",
    )
    os.utime(stale, ((today_start + timedelta(minutes=24)).timestamp(), (today_start + timedelta(minutes=24)).timestamp()))
    os.utime(active, (active_at.timestamp(), active_at.timestamp()))

    rollout = _scan_rollouts(tmp_path / "sessions", tz, today_start, week_start)

    limits = rollout["latest_rate_limits"]
    assert limits["primary"]["used_percent"] == 2.0
    assert limits["primary"]["resets_at"] == active_reset
    assert rollout["latest_rate_limit_file"] == str(active)
    assert rollout["today_files"] == 2
    assert rollout["week_files"] == 2
    assert rollout["today_tokens"]["total_tokens"] == 13


def test_codex_expired_rate_limit_is_marked_stale() -> None:
    tz = ZoneInfo("Asia/Shanghai")
    now = datetime(2026, 5, 10, 16, 16, tzinfo=tz)
    limits = {
        "primary": {"used_percent": 42.0, "window_minutes": 300, "resets_at": now.timestamp() - 1200},
        "secondary": {"used_percent": 69.0, "window_minutes": 10080, "resets_at": now.timestamp() + 3600},
        "plan_type": "prolite",
    }

    normalized, stale, pending = _normalize_rate_limits(limits, now)

    assert stale == ["primary"]
    assert pending == []
    assert normalized["primary"]["used_percent"] is None
    assert normalized["primary"]["last_used_percent"] == 42.0
    assert normalized["primary"]["stale_after_reset"] is True
    assert normalized["secondary"]["used_percent"] == 69.0
    assert _format_limit(normalized["primary"], tz).startswith("stale 20m  last 42%")


def test_codex_recently_reset_rate_limit_stays_displayable_while_waiting_fresh() -> None:
    tz = ZoneInfo("Asia/Shanghai")
    now = datetime(2026, 5, 10, 16, 16, tzinfo=tz)
    limits = {
        "primary": {"used_percent": 42.0, "window_minutes": 300, "resets_at": now.timestamp() - 5},
        "secondary": {"used_percent": 69.0, "window_minutes": 10080, "resets_at": now.timestamp() + 3600},
        "plan_type": "prolite",
    }

    normalized, stale, pending = _normalize_rate_limits(limits, now)

    assert stale == []
    assert pending == ["primary"]
    assert normalized["primary"]["used_percent"] is None
    assert normalized["primary"]["display_used_percent"] == 0.0
    assert normalized["primary"]["last_used_percent"] == 42.0
    assert normalized["primary"]["reset_pending_refresh"] is True
    assert normalized["secondary"]["used_percent"] == 69.0
    assert _format_limit(normalized["primary"], tz).startswith("reset 5s ago  pending fresh  last 42%")


def test_codex_rate_limit_views_follow_reported_windows() -> None:
    tz = ZoneInfo("Asia/Shanghai")
    views = _rate_limit_views(
        {
            "primary": {"used_percent": 91.0, "window_minutes": 10080},
            "secondary": None,
        },
        tz,
    )

    assert [(view["label"], view["short_label"], view["used_percent"]) for view in views] == [
        ("Weekly", "7D", 91.0)
    ]


def test_codex_scan_cache_ttl_follows_poll_interval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tz = ZoneInfo("Asia/Shanghai")
    today_start = datetime.now(tz).replace(hour=0, minute=0, second=0, microsecond=0)
    week_start = today_start - timedelta(days=today_start.weekday())
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["codex"]["poll_interval_seconds"] = 1
    collector = CodexCollector(config)
    monkeypatch.setattr("terminal_monitor.collectors.codex.monotonic", lambda: 100.0)

    asyncio.run(
        collector._usage_from_cache_or_scan(
            tmp_path / "sessions",
            str(tmp_path / "profiles" / "*.json"),
            tz,
            today_start,
            week_start,
        )
    )

    assert collector._scan_cache is not None
    expires_at, _cache_key, _payload = collector._scan_cache
    assert expires_at == 100.5


def test_codex_ignores_partial_trailing_json_line(tmp_path: Path) -> None:
    fp = tmp_path / "rollout.jsonl"
    fp.write_text(
        '{"type":"event_msg","payload":{"type":"token_count","info":{"total_token_usage":{"input_tokens":10,"cached_input_tokens":5,"output_tokens":2,"reasoning_output_tokens":1,"total_tokens":12}}}}'
        '\n{"type":"event_msg","payload":',
        encoding="utf-8",
    )
    usage, bad = _last_token_usage(fp)
    assert bad == 0
    assert usage is not None
    assert usage["total_tokens"] == 12


def test_codex_malformed_jsonl_does_not_degrade_snapshot(tmp_path: Path) -> None:
    tz = ZoneInfo("Asia/Shanghai")
    now = datetime.now(tz)
    session_dir = tmp_path / "sessions" / f"{now.year:04d}" / f"{now.month:02d}" / f"{now.day:02d}"
    session_dir.mkdir(parents=True)
    (session_dir / "rollout.jsonl").write_text(
        '\n'.join(
            [
                '{"type":"event_msg","payload":{"type":"token_count","info":{"total_token_usage":{"input_tokens":10,"cached_input_tokens":5,"output_tokens":2,"reasoning_output_tokens":1,"total_tokens":12}}}}',
                '{"not valid"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["codex"]["sessions_dir"] = str(tmp_path / "sessions")
    config["codex"]["profile_sessions_glob"] = str(tmp_path / "profiles" / "*.json")
    config["codex"]["timezone"] = "Asia/Shanghai"

    snapshot = asyncio.run(CodexCollector(config).collect())
    assert snapshot.severity == Severity.OK
    assert snapshot.errors == []
    assert snapshot.message == "last token_count per session"
    assert snapshot.metrics["malformed_lines"] == 1


def test_load_config_rejects_explicit_missing_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")


def test_validate_config_rejects_null_service() -> None:
    config = DEFAULT_CONFIG.copy()
    config["services"] = dict(DEFAULT_CONFIG["services"], vllm=None)
    with pytest.raises(ValueError, match="vllm must be a mapping"):
        validate_config(config)


def test_validate_config_rejects_bad_threshold() -> None:
    config = DEFAULT_CONFIG.copy()
    config["thresholds"] = dict(DEFAULT_CONFIG["thresholds"])
    config["thresholds"]["gpu_temp_c"] = {"warn": "hot", "critical": 85}
    with pytest.raises(ValueError, match="thresholds.gpu_temp_c.warn"):
        validate_config(config)


def test_spark_remote_probe_uses_separate_rag_and_flux_timeouts() -> None:
    config = DEFAULT_CONFIG.copy()
    config["services"] = {
        **DEFAULT_CONFIG["services"],
        "rag": {**DEFAULT_CONFIG["services"]["rag"], "timeout_seconds": 7},
        "flux": {**DEFAULT_CONFIG["services"]["flux"], "timeout_seconds": 3},
    }
    script = _remote_probe_script(config)
    assert "--max-time 7 http://127.0.0.1:7861/api/status" in script
    assert "--max-time 3 http://127.0.0.1:8188/api/status" in script
    assert "__NET__" in script


def test_spark_remote_probe_skips_disabled_service() -> None:
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["services"]["flux"]["enabled"] = False

    script = _remote_probe_script(config)

    assert _service_enabled(config, "rag") is True
    assert _service_enabled(config, "flux") is False
    assert "__RAG__" in script
    assert "__FLUX__" not in script
    assert "127.0.0.1:8188" not in script


def test_spark_net_dev_excludes_local_and_container_interfaces() -> None:
    net = _parse_net_dev(
        """
Inter-|   Receive                                                | Transmit
 face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed
    lo: 100 1 0 0 0 0 0 0 100 1 0 0 0 0 0 0
 docker0: 200 2 0 0 0 0 0 0 300 3 0 0 0 0 0 0
  wlP9s9: 1000 10 0 1 0 0 0 0 2000 20 0 2 0 0 0 0
  enP7s7: 3000 30 0 0 0 0 0 0 4000 40 0 0 0 0 0 0
"""
    )

    assert set(net["interfaces"]) == {"wlP9s9", "enP7s7"}
    assert net["total_recv_bytes"] == 4000
    assert net["total_sent_bytes"] == 6000
    assert net["total_recv_drop"] == 1
    assert net["total_sent_drop"] == 2


def test_spark_service_labels_are_configurable() -> None:
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["services"]["rag"]["label"] = "Spark RAG"
    config["services"]["flux"]["label"] = "HiDream"

    assert _service_label(config, "rag", "RAG") == "Spark RAG"
    assert _service_label(config, "flux", "Image") == "HiDream"


def test_workstation_igpu_busy_does_not_drive_severity(monkeypatch: pytest.MonkeyPatch) -> None:
    class Stat:
        def __init__(self, **values):
            self.__dict__.update(values)

        def _asdict(self) -> dict:
            return dict(self.__dict__)

    config = copy.deepcopy(DEFAULT_CONFIG)
    config["hosts"]["workstation"]["label"] = "RTX Pro 6000 WS"
    config["hosts"]["workstation"]["disk_paths"] = []
    collector = WorkstationCollector(config)

    async def fake_gpu() -> dict:
        return {
            "available": True,
            "name": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
            "util_percent": 0,
            "temp_c": 30,
            "mem_percent": 40,
            "mem_used_mib": 4096,
            "mem_total_mib": 98304,
        }

    monkeypatch.setattr("terminal_monitor.collectors.workstation.psutil.cpu_percent", lambda interval=0.0: 5.0)
    monkeypatch.setattr("terminal_monitor.collectors.workstation.psutil.virtual_memory", lambda: Stat(percent=10, used=10, total=100))
    monkeypatch.setattr("terminal_monitor.collectors.workstation.psutil.swap_memory", lambda: Stat(percent=0))
    monkeypatch.setattr("terminal_monitor.collectors.workstation.psutil.net_io_counters", lambda: Stat(bytes_recv=1000, bytes_sent=2000))
    monkeypatch.setattr("terminal_monitor.collectors.workstation.psutil.pids", lambda: [1, 2, 3])
    monkeypatch.setattr("terminal_monitor.collectors.workstation.os.getloadavg", lambda: (0.1, 0.2, 0.3))
    monkeypatch.setattr(WorkstationCollector, "_collect_gpu", lambda self: fake_gpu())
    monkeypatch.setattr(
        "terminal_monitor.collectors.workstation._collect_amd_igpu",
        lambda: {"available": True, "card": "card2", "busy_percent": 100.0},
    )

    snapshot = asyncio.run(collector.collect())
    assert snapshot.severity == Severity.OK
    assert snapshot.title == "RTX Pro 6000 WS"


def test_workstation_gauge_uses_disk_instead_of_igpu() -> None:
    from terminal_monitor.ui.rich_dashboard_btop import _gauges_for

    snapshot = MetricSnapshot(
        name="workstation",
        title="RTX Pro 6000 WS",
        severity=Severity.OK,
        metrics={
            "cpu_percent": 12,
            "memory": {"percent": 34},
            "gpu": {"util_percent": 56},
            "amd_igpu": {"busy_percent": 99},
            "disks": {"/": {"percent": 45}, "/mnt/models": {"percent": 67}},
        },
    )

    gauges = _gauges_for(snapshot)
    assert ("DSK", 67.0) in gauges
    assert all(label != "iGPU" for label, _value in gauges)


def test_codex_gauge_uses_display_percent_during_reset_pending() -> None:
    from terminal_monitor.ui.rich_dashboard_btop import _gauges_for

    snapshot = MetricSnapshot(
        name="codex",
        title="Codex",
        severity=Severity.OK,
        metrics={
            "rate_limits": {
                "primary": {"used_percent": None, "display_used_percent": 0.0, "window_minutes": 300},
                "secondary": {"used_percent": 73.0, "window_minutes": 10080},
            }
        },
    )

    assert _gauges_for(snapshot) == [("5H", 0.0), ("7D", 73.0)]


def test_codex_gauge_shows_weekly_only_when_five_hour_window_is_absent() -> None:
    from terminal_monitor.ui.rich_dashboard_btop import _gauges_for

    snapshot = MetricSnapshot(
        name="codex",
        title="Codex",
        severity=Severity.WARN,
        metrics={
            "rate_limit_views": [
                {"key": "primary", "label": "Weekly", "short_label": "7D", "used_percent": 91.0}
            ]
        },
    )

    assert _gauges_for(snapshot) == [("7D", 91.0)]


def test_btop_dashboard_trouble_filter_only_renders_problem_panels() -> None:
    from rich.console import Console
    from terminal_monitor.ui.rich_dashboard_btop import DashboardViewState, render_dashboard

    snapshots = [
        MetricSnapshot(name="spark", title="DGX Spark", severity=Severity.OK, rows=[("GPU", "spark-ok-token")]),
        MetricSnapshot(name="workstation", title="RTX Workstation", severity=Severity.CRITICAL, rows=[("GPU", "workstation-hot-token")]),
        MetricSnapshot(name="vllm", title="vLLM", severity=Severity.OK, rows=[("KV cache", "vllm-ok-token")]),
        MetricSnapshot(name="codex", title="Codex", severity=Severity.OK, rows=[("Plan", "codex-plan-token")]),
    ]
    console = Console(width=120, record=True, color_system=None)
    console.print(render_dashboard(snapshots, {}, 120, 40, view=DashboardViewState(trouble_only=True)))
    rendered = console.export_text()

    assert "trouble 1: ws CRITICAL" in rendered
    assert "workstation-hot-token" in rendered
    assert "spark-ok-token" not in rendered
    assert "vllm-ok-token" not in rendered
    assert "codex-plan-token" not in rendered


def test_btop_dashboard_focus_mode_renders_one_panel() -> None:
    from rich.console import Console
    from terminal_monitor.ui.rich_dashboard_btop import DashboardViewState, render_dashboard

    snapshots = [
        MetricSnapshot(name="spark", title="DGX Spark", severity=Severity.OK, rows=[("GPU", "spark-ok-token")]),
        MetricSnapshot(name="workstation", title="RTX Workstation", severity=Severity.OK, rows=[("GPU", "workstation-ok-token")]),
        MetricSnapshot(name="vllm", title="vLLM", severity=Severity.OK, rows=[("KV cache", "vllm-focus-token")]),
        MetricSnapshot(name="codex", title="Codex", severity=Severity.OK, rows=[("Plan", "codex-plan-token")]),
    ]
    console = Console(width=120, record=True, color_system=None)
    console.print(render_dashboard(snapshots, {"vllm": deque([2.0, 3.0])}, 120, 40, view=DashboardViewState(focused="vllm")))
    rendered = console.export_text()

    assert "FOCUS:vllm" in rendered
    assert "vllm-focus-token" in rendered
    assert "spark-ok-token" not in rendered
    assert "workstation-ok-token" not in rendered
    assert "codex-plan-token" not in rendered


def test_btop_meter_color_treats_gpu_utilization_as_load_not_risk() -> None:
    from terminal_monitor.ui.rich_dashboard_btop import MOCHA, _meter_color

    assert _meter_color("GPU", 96) == MOCHA["blue"]
    assert _meter_color("RUN", 96) == MOCHA["blue"]
    assert _meter_color("DSK", 96) == MOCHA["red"]


def test_btop_history_value_tracks_pressure_not_only_cpu() -> None:
    from terminal_monitor.ui.rich_dashboard_btop import _history_value

    snapshot = MetricSnapshot(
        name="workstation",
        title="RTX Workstation",
        severity=Severity.OK,
        metrics={
            "cpu_percent": 5,
            "memory": {"percent": 8},
            "gpu": {"util_percent": 99, "mem_percent": 94},
            "disks": {"/": {"percent": 12}},
        },
    )

    assert _history_value(snapshot) == 94.0


def test_btop_dashboard_supports_qwen_title_and_panel_order(monkeypatch: pytest.MonkeyPatch) -> None:
    from rich.console import Console
    from terminal_monitor.ui.rich_dashboard_btop import render_dashboard

    monkeypatch.setenv("RT_DASHBOARD_TITLE", "qwen-dashboard")
    monkeypatch.setenv("RT_DASHBOARD_HIDE_PANELS", "vllm")
    monkeypatch.setenv("RT_DASHBOARD_PANEL_ORDER", "workstation,spark,codex")
    monkeypatch.setenv("RT_DASHBOARD_SPACIOUS_TALL", "1")
    monkeypatch.setenv("RT_DASHBOARD_STATUS_ALL", "1")
    snapshots = [
        MetricSnapshot(name="spark", title="DGX Spark", severity=Severity.OK, rows=[("GPU", "spark-order-token")]),
        MetricSnapshot(name="workstation", title="RTX Workstation", severity=Severity.OK, rows=[("GPU", "workstation-order-token")]),
        MetricSnapshot(name="vllm", title="vLLM", severity=Severity.DOWN, rows=[("Model", "hidden-vllm-token")]),
        MetricSnapshot(name="codex", title="Codex", severity=Severity.OK, rows=[("Plan", "codex-order-token")]),
    ]
    console = Console(width=86, record=True, color_system=None)
    console.print(render_dashboard(snapshots, {}, 86, 43))
    rendered = console.export_text()

    assert rendered.startswith("qwen-dashboard")
    assert "trouble 1: vllm DOWN" in rendered
    assert "hidden-vllm-token" not in rendered
    assert rendered.index("workstation-order-token") < rendered.index("spark-order-token") < rendered.index("codex-order-token")


def test_btop_spacious_error_panel_keeps_failure_detail(monkeypatch: pytest.MonkeyPatch) -> None:
    from rich.console import Console
    from terminal_monitor.ui.rich_dashboard_btop import render_dashboard

    monkeypatch.setenv("RT_DASHBOARD_SPACIOUS_TALL", "1")
    snapshot = MetricSnapshot(name="spark", title="DGX Spark", severity=Severity.DOWN, errors=["ssh route unavailable"])
    console = Console(width=86, record=True, color_system=None)
    console.print(render_dashboard([snapshot], {}, 86, 43))

    assert "ssh route unavailable" in console.export_text()
