from __future__ import annotations

import copy
import os
import pwd
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "refresh": {
        "ui_repaint_seconds": 1,
        "default_interval_seconds": 5,
        "stale_after_multiplier": 2,
        "min_interval_seconds": 2,
        "max_interval_seconds": 60,
    },
    "hosts": {
        "spark": {
            "label": "Remote GPU",
            "host": "spark.local",
            "ssh_user": None,
            "ssh_timeout_seconds": 5,
            "poll_interval_seconds": 5,
        },
        "workstation": {
            "label": "Workstation",
            "local": True,
            "poll_interval_seconds": 5,
            "disk_paths": ["/"],
        },
    },
    "services": {
        "rag": {
            "enabled": True,
            "label": "RAG",
            "required": True,
            "local_url": "http://127.0.0.1:7861/api/status",
            "timeout_seconds": 5,
        },
        "flux": {
            "enabled": True,
            "label": "Image",
            "required": False,
            "ssh_host": "spark.local",
            "ssh_user": None,
            "local_url": "http://127.0.0.1:8188/api/status",
            "timeout_seconds": 5,
        },
        "vllm": {
            "base_url": "http://127.0.0.1:8000",
            "models_path": "/v1/models",
            "metrics_path": "/metrics",
            "timeout_seconds": 2,
            "poll_interval_seconds": 5,
        },
    },
    "codex": {
        "sessions_dir": "~/.codex/sessions",
        "profile_sessions_glob": "~/.hermes/profiles/codex-*/sessions/*.json",
        "timezone": "Asia/Shanghai",
        "poll_interval_seconds": 30,
        "pricing": {
            "currency": "USD",
            "input_per_million": None,
            "cached_input_per_million": None,
            "output_per_million": None,
            "reasoning_output_per_million": None,
        },
    },
    "thresholds": {
        "gpu_util_percent": {"warn": 85, "critical": 95},
        "gpu_temp_c": {"warn": 75, "critical": 85},
        "gpu_mem_percent": {"warn": 85, "critical": 95},
        "cpu_percent": {"warn": 80, "critical": 95},
        "mem_percent": {"warn": 80, "critical": 92},
        "disk_percent": {"warn": 80, "critical": 90},
        "vllm_queue_size": {"warn": 1, "critical": 5},
        "vllm_ttft_seconds": {"warn": 2.0, "critical": 5.0},
    },
}


def real_home() -> Path:
    """Return the actual OS home, not a Hermes profile HOME shim."""
    return Path(pwd.getpwuid(os.getuid()).pw_dir)


def expand_real_user(path: str | os.PathLike[str]) -> Path:
    text = str(path)
    if text == "~":
        return real_home()
    if text.startswith("~/"):
        return real_home() / text[2:]
    return Path(text).expanduser()


def _deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Load YAML config and merge it onto safe defaults."""
    config = copy.deepcopy(DEFAULT_CONFIG)
    selected: Path | None = None
    if path:
        selected = expand_real_user(path)
        if not selected.exists():
            raise FileNotFoundError(f"Config file not found: {selected}")
    else:
        candidates = [Path.cwd() / "config.yaml", real_home() / ".config" / "terminal-monitor" / "config.yaml"]
        selected = next((p for p in candidates if p.exists()), None)
    if selected and selected.exists():
        data = yaml.safe_load(selected.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Config file must contain a YAML mapping: {selected}")
        _deep_update(config, data)
        config["_config_path"] = str(selected)
    else:
        config["_config_path"] = None
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    for key in ("refresh", "hosts", "services", "codex", "thresholds"):
        _require_mapping(config, key)

    refresh = _require_mapping(config, "refresh")
    for key in ("ui_repaint_seconds", "default_interval_seconds", "stale_after_multiplier"):
        _require_positive_number(refresh, f"refresh.{key}")
    min_interval = float(refresh.get("min_interval_seconds", 1))
    max_interval = float(refresh.get("max_interval_seconds", 3600))
    if min_interval <= 0 or max_interval < min_interval:
        raise ValueError("refresh min/max interval bounds are invalid")

    hosts = _require_mapping(config, "hosts")
    spark = _require_mapping(hosts, "spark")
    workstation = _require_mapping(hosts, "workstation")
    _require_string(spark, "host", "hosts.spark.host")
    if spark.get("ssh_user") is not None:
        _require_string(spark, "ssh_user", "hosts.spark.ssh_user")
    _require_positive_number(spark, "hosts.spark.ssh_timeout_seconds", default=5)
    _require_positive_number(spark, "hosts.spark.poll_interval_seconds", default=default_interval(config))
    _require_positive_number(workstation, "hosts.workstation.poll_interval_seconds", default=default_interval(config))
    disk_paths = workstation.get("disk_paths", [])
    if not isinstance(disk_paths, list) or any(not isinstance(path, str) for path in disk_paths):
        raise ValueError("hosts.workstation.disk_paths must be a list of strings")

    services = _require_mapping(config, "services")
    for name in ("rag", "flux", "vllm"):
        svc = _require_mapping(services, name)
        if "enabled" in svc and not isinstance(svc["enabled"], bool):
            raise ValueError(f"services.{name}.enabled must be boolean")
        if "label" in svc:
            _require_string(svc, "label", f"services.{name}.label")
        _require_positive_number(svc, f"services.{name}.timeout_seconds", default=5)
        for url_key in ("local_url", "base_url"):
            if url_key in svc and svc[url_key] is not None:
                _require_http_url(svc[url_key], f"services.{name}.{url_key}")
        if "poll_interval_seconds" in svc:
            _require_positive_number(svc, f"services.{name}.poll_interval_seconds")
    vllm = services["vllm"]
    for path_key in ("models_path", "metrics_path"):
        _require_string(vllm, path_key, f"services.vllm.{path_key}")
        if not str(vllm[path_key]).startswith("/"):
            raise ValueError(f"services.vllm.{path_key} must start with '/'")

    codex = _require_mapping(config, "codex")
    _require_string(codex, "sessions_dir", "codex.sessions_dir")
    _require_string(codex, "profile_sessions_glob", "codex.profile_sessions_glob")
    _require_positive_number(codex, "codex.poll_interval_seconds", default=30)
    try:
        ZoneInfo(str(codex.get("timezone", "UTC")))
    except Exception as exc:
        raise ValueError(f"codex.timezone is invalid: {codex.get('timezone')!r}") from exc
    pricing = _require_mapping(codex, "pricing")
    if pricing.get("currency") is not None and not isinstance(pricing["currency"], str):
        raise ValueError("codex.pricing.currency must be a string")
    for key in ("input_per_million", "cached_input_per_million", "output_per_million", "reasoning_output_per_million"):
        value = pricing.get(key)
        if value is not None and float(value) < 0:
            raise ValueError(f"codex.pricing.{key} must be non-negative")

    thresholds = _require_mapping(config, "thresholds")
    for key, value in thresholds.items():
        if not isinstance(value, dict):
            raise ValueError(f"thresholds.{key} must be a mapping")
        warn = _number(value.get("warn"), f"thresholds.{key}.warn")
        critical = _number(value.get("critical"), f"thresholds.{key}.critical")
        if warn > critical:
            raise ValueError(f"thresholds.{key}.warn must be <= critical")


def _require_mapping(parent: dict[str, Any], key: str) -> dict[str, Any]:
    value = parent.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a mapping")
    return value


def _require_string(parent: dict[str, Any], key: str, label: str) -> str:
    value = parent.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _number(value: Any, label: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric") from exc


def _require_positive_number(parent: dict[str, Any], label: str, *, default: float | None = None) -> float:
    key = label.rsplit(".", 1)[-1]
    value = parent.get(key, default)
    number = _number(value, label)
    if number <= 0:
        raise ValueError(f"{label} must be positive")
    return number


def _require_http_url(value: Any, label: str) -> None:
    if not isinstance(value, str) or not value.startswith(("http://", "https://")):
        raise ValueError(f"{label} must be an http(s) URL")


def default_interval(config: dict[str, Any]) -> float:
    return float(config["refresh"]["default_interval_seconds"])


def stale_after(config: dict[str, Any], interval: float) -> float:
    return float(interval) * float(config["refresh"].get("stale_after_multiplier", 2))


def collector_interval(config: dict[str, Any], section: str, key: str | None = None) -> float:
    if section == "hosts":
        value = config["hosts"].get(key or "", {}).get("poll_interval_seconds")
    elif section == "services":
        value = config["services"].get(key or "", {}).get("poll_interval_seconds")
    else:
        value = config.get(section, {}).get("poll_interval_seconds")
    return float(value or default_interval(config))
