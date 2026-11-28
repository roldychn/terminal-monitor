from __future__ import annotations

import asyncio
import copy
import json
import os
from collections import Counter
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from time import monotonic
from typing import Any
from zoneinfo import ZoneInfo

from terminal_monitor.collectors.base import BaseCollector
from terminal_monitor.config import collector_interval, expand_real_user, real_home
from terminal_monitor.models import Severity


TOKEN_KEYS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens", "total_tokens")
RESET_PENDING_GRACE_SECONDS = 10 * 60
RATE_LIMIT_OBSERVATION_GRACE_SECONDS = 15 * 60


class CodexCollector(BaseCollector):
    name = "codex"
    title = "Codex"

    def __init__(self, config: dict) -> None:
        interval = collector_interval(config, "codex")
        super().__init__(config, interval_seconds=interval, timeout_seconds=5)
        self._scan_cache: tuple[float, tuple[str, str, str, str], dict[str, Any]] | None = None
        self._rollout_file_cache: dict[str, tuple[int, int, dict[str, Any]]] = {}

    async def collect(self):
        cfg = self.config["codex"]
        tz = ZoneInfo(cfg.get("timezone", "Asia/Shanghai"))
        now = datetime.now(tz)
        today_start = datetime.combine(now.date(), time.min, tzinfo=tz)
        week_start = today_start - timedelta(days=today_start.weekday())
        cli_root = expand_real_user(cfg.get("sessions_dir", "~/.codex/sessions"))
        profile_glob = str(expand_real_user(cfg.get("profile_sessions_glob", "~/.hermes/profiles/codex-*/sessions/*.json")))

        usage = await self._usage_from_cache_or_scan(cli_root, profile_glob, tz, today_start, week_start)
        profile_counts = usage["profile_counts"]
        rollout = usage["rollout"]
        raw_rate_limits = rollout.get("latest_rate_limits") or {}
        rate_limits, stale_limits, pending_limits = _normalize_rate_limits(raw_rate_limits, now)
        pricing = _cost_estimate(rollout["today_tokens"], cfg.get("pricing", {}))
        errors: list[str] = []
        if not cli_root.exists():
            errors.append(f"sessions dir missing: {cli_root}")
        severities = [Severity.OK if not errors else Severity.DEGRADED]
        if stale_limits:
            severities.append(Severity.STALE)
        severities.extend(_rate_limit_severities(rate_limits))
        if rate_limits.get("rate_limit_reached_type"):
            severities.append(Severity.DOWN)
        severity = _worst_codex_severity(severities)
        latest_rate_at = rollout.get("latest_rate_limit_observed_at") or rollout.get("latest_rate_limit_at")
        rate_limit_views = _rate_limit_views(rate_limits, tz)
        rows = [
            ("Plan", _format_plan(rate_limits, latest_rate_at, tz)),
            *((view["label"], view["value"]) for view in rate_limit_views),
            ("Sessions", f"today {profile_counts['today'] + rollout['today_files']}  week {profile_counts['week'] + rollout['week_files']}"),
            ("Tokens today", _format_tokens(rollout["today_tokens"])),
            ("Tokens week", _format_tokens(rollout["week_tokens"])),
            ("Output", f"today {_compact(rollout['today_tokens'].get('output_tokens', 0))}  reasoning {_compact(rollout['today_tokens'].get('reasoning_output_tokens', 0))}"),
            ("Coverage", f"today {rollout['today_token_sessions']}/{rollout['today_files']}  week {rollout['week_token_sessions']}/{rollout['week_files']} files"),
            ("Estimate", pricing or "cost n/a"),
        ]
        if errors:
            message = "; ".join(errors[:2])
        elif stale_limits:
            message = f"stale {','.join(stale_limits)} quota; waiting fresh limit"
        elif pending_limits:
            message = f"reset {','.join(pending_limits)} quota; waiting fresh limit"
        else:
            message = "last token_count per session"
        return self.snapshot(
            severity=severity,
            metrics={
                "timezone": str(tz),
                "cli_sessions_dir": str(cli_root),
                "profile_sessions_glob": profile_glob,
                "profile_counts": profile_counts,
                "rollout": rollout,
                "rate_limits": rate_limits,
                "rate_limit_views": rate_limit_views,
                "raw_rate_limits": raw_rate_limits,
                "cost_estimate": pricing,
                "malformed_lines": rollout["malformed_lines"],
            },
            rows=rows,
            errors=errors,
            message=message,
        )

    async def _usage_from_cache_or_scan(
        self,
        cli_root: Path,
        profile_glob: str,
        tz: ZoneInfo,
        today_start: datetime,
        week_start: datetime,
    ) -> dict[str, Any]:
        cache_key = (str(cli_root), profile_glob, today_start.isoformat(), week_start.isoformat())
        now_mono = monotonic()
        if self._scan_cache is not None:
            expires_at, cached_key, payload = self._scan_cache
            if cached_key == cache_key and expires_at > now_mono:
                return payload

        profile_counts, rollout = await asyncio.gather(
            asyncio.to_thread(_count_profile_sessions, profile_glob, tz, today_start, week_start),
            asyncio.to_thread(_scan_rollouts, cli_root, tz, today_start, week_start, self._rollout_file_cache),
        )
        payload = {"profile_counts": profile_counts, "rollout": rollout}
        ttl = min(max(float(self.interval_seconds) / 2.0, 0.25), 30.0)
        self._scan_cache = (now_mono + ttl, cache_key, payload)
        return payload


def _count_profile_sessions(pattern: str, tz: ZoneInfo, today_start: datetime, week_start: datetime) -> dict[str, int]:
    today = week = total = 0
    for fp in Path(real_home()).glob(os.path.relpath(pattern, str(real_home()))) if pattern.startswith(str(real_home())) else Path("/").glob(pattern.lstrip("/")):
        if not fp.is_file():
            continue
        total += 1
        stamp = datetime.fromtimestamp(fp.stat().st_mtime, tz)
        if stamp >= week_start:
            week += 1
        if stamp >= today_start:
            today += 1
    return {"today": today, "week": week, "total": total}


def _scan_rollouts(
    root: Path,
    tz: ZoneInfo,
    today_start: datetime,
    week_start: datetime,
    file_cache: dict[str, tuple[int, int, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    today_tokens: Counter[str] = Counter()
    week_tokens: Counter[str] = Counter()
    today_files = week_files = today_token_sessions = week_token_sessions = malformed = 0
    rate_limit_candidates: list[dict[str, Any]] = []
    if not root.exists():
        return {
            "today_tokens": dict(today_tokens),
            "week_tokens": dict(week_tokens),
            "today_files": 0,
            "week_files": 0,
            "today_token_sessions": 0,
            "week_token_sessions": 0,
            "malformed_lines": 0,
            "latest_rate_limits": None,
            "latest_rate_limit_at": None,
            "latest_rate_limit_observed_at": None,
            "latest_context_window": None,
            "latest_rate_limit_file": None,
        }
    seen_files: set[str] = set()
    for fp in root.rglob("*.jsonl"):
        if not fp.is_file():
            continue
        cache_path = str(fp)
        seen_files.add(cache_path)
        try:
            stat = fp.stat()
        except OSError:
            malformed += 1
            continue
        cache_key = (stat.st_mtime_ns, stat.st_size)
        cached = file_cache.get(cache_path) if file_cache is not None else None
        if cached is not None and cached[:2] == cache_key:
            file_summary = cached[2]
        else:
            file_summary = _rollout_file_summary(fp, tz, stat.st_mtime)
            if file_cache is not None:
                file_cache[cache_path] = (cache_key[0], cache_key[1], file_summary)
        activity_at = file_summary["activity_at"]
        if activity_at < week_start:
            continue
        week_files += 1
        if activity_at >= today_start:
            today_files += 1
        last_usage = file_summary["last_usage"]
        last_rate_limits = file_summary["last_rate_limits"]
        last_rate_at = file_summary["last_rate_at"]
        context_window = file_summary["context_window"]
        malformed += int(file_summary["bad_lines"])
        if last_rate_limits:
            candidate_at = max(dt for dt in (last_rate_at, activity_at) if dt is not None)
            rate_limit_candidates.append(
                {
                    "rate_limits": last_rate_limits,
                    "rate_at": last_rate_at,
                    "observed_at": candidate_at,
                    "context_window": context_window,
                    "file": str(fp),
                }
            )
        if not last_usage:
            continue
        normalized = _normalize_usage(last_usage)
        week_token_sessions += 1
        week_tokens.update(normalized)
        if activity_at >= today_start:
            today_token_sessions += 1
            today_tokens.update(normalized)
    if file_cache is not None:
        for cache_path in set(file_cache) - seen_files:
            del file_cache[cache_path]
    latest_rate_limits: dict[str, Any] | None = None
    latest_rate_limit_at: datetime | None = None
    latest_rate_limit_observed_at: datetime | None = None
    latest_context_window: int | None = None
    latest_rate_limit_file: str | None = None
    if rate_limit_candidates:
        newest_observation = max(candidate["observed_at"] for candidate in rate_limit_candidates)
        freshness_cutoff = newest_observation - timedelta(seconds=RATE_LIMIT_OBSERVATION_GRACE_SECONDS)
        fresh_candidates = [candidate for candidate in rate_limit_candidates if candidate["observed_at"] >= freshness_cutoff]
        winner = max(
            fresh_candidates,
            key=lambda candidate: _rate_limit_rank(candidate["rate_limits"], candidate["observed_at"]),
        )
        latest_rate_limits = winner["rate_limits"]
        latest_rate_limit_at = winner["rate_at"]
        latest_rate_limit_observed_at = winner["observed_at"]
        latest_context_window = winner["context_window"]
        latest_rate_limit_file = winner["file"]
    return {
        "today_tokens": dict(today_tokens),
        "week_tokens": dict(week_tokens),
        "today_files": today_files,
        "week_files": week_files,
        "today_token_sessions": today_token_sessions,
        "week_token_sessions": week_token_sessions,
        "malformed_lines": malformed,
        "latest_rate_limits": latest_rate_limits,
        "latest_rate_limit_at": latest_rate_limit_at.isoformat() if latest_rate_limit_at else None,
        "latest_rate_limit_observed_at": latest_rate_limit_observed_at.isoformat() if latest_rate_limit_observed_at else None,
        "latest_context_window": latest_context_window,
        "latest_rate_limit_file": latest_rate_limit_file,
    }


def _rollout_file_summary(fp: Path, tz: ZoneInfo, fallback_mtime: float) -> dict[str, Any]:
    observed_at = datetime.fromtimestamp(fallback_mtime, tz)
    stamp = _rollout_datetime(fp, tz, fallback_mtime)
    last_usage, last_rate_limits, last_rate_at, context_window, bad_lines = _last_token_event(fp, tz)
    return {
        "activity_at": max(stamp, observed_at),
        "last_usage": last_usage,
        "last_rate_limits": last_rate_limits,
        "last_rate_at": last_rate_at,
        "context_window": context_window,
        "bad_lines": bad_lines,
    }


def _rollout_datetime(fp: Path, tz: ZoneInfo, fallback_mtime: float | None = None) -> datetime:
    parts = fp.parts
    try:
        year, month, day = int(parts[-4]), int(parts[-3]), int(parts[-2])
        return datetime(year, month, day, tzinfo=tz)
    except Exception:
        if fallback_mtime is None:
            fallback_mtime = fp.stat().st_mtime
        return datetime.fromtimestamp(fallback_mtime, tz)


def _last_token_usage(fp: Path) -> tuple[dict[str, Any] | None, int]:
    usage, _rate_limits, _stamp, _context_window, bad_lines = _last_token_event(fp, ZoneInfo("UTC"))
    return usage, bad_lines


def _rate_limit_rank(rate_limits: dict[str, Any], observed_at: datetime) -> tuple[float, float, float]:
    return (
        _limit_reset_ts(rate_limits, "primary"),
        _limit_reset_ts(rate_limits, "secondary"),
        observed_at.timestamp(),
    )


def _limit_reset_ts(rate_limits: dict[str, Any], key: str) -> float:
    limit = rate_limits.get(key)
    if not isinstance(limit, dict):
        return 0.0
    return _float_or_none(limit.get("resets_at")) or 0.0


def _last_token_event(fp: Path, tz: ZoneInfo) -> tuple[dict[str, Any] | None, dict[str, Any] | None, datetime | None, int | None, int]:
    last_usage: dict[str, Any] | None = None
    last_rate_limits: dict[str, Any] | None = None
    last_rate_at: datetime | None = None
    last_context_window: int | None = None
    bad_lines = 0
    try:
        with fp.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    if not line.endswith("\n"):
                        continue
                    bad_lines += 1
                    continue
                payload = obj.get("payload", {})
                if isinstance(payload, str):
                    try:
                        payload = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                if obj.get("type") == "event_msg" and isinstance(payload, dict) and payload.get("type") == "token_count":
                    event_at = _parse_event_timestamp(obj.get("timestamp"), tz)
                    info = payload.get("info") or {}
                    rate_limits = payload.get("rate_limits")
                    if isinstance(rate_limits, dict):
                        last_rate_limits = rate_limits
                        last_rate_at = event_at or last_rate_at
                    if isinstance(info, dict):
                        usage = info.get("total_token_usage")
                        if isinstance(usage, dict):
                            last_usage = usage
                        context_window = info.get("model_context_window")
                        if isinstance(context_window, int):
                            last_context_window = context_window
    except OSError:
        bad_lines += 1
    return last_usage, last_rate_limits, last_rate_at, last_context_window, bad_lines


def _parse_event_timestamp(value: Any, tz: ZoneInfo) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(tz)


def _normalize_usage(usage: dict[str, Any]) -> dict[str, int]:
    normalized = {key: int(usage.get(key, 0) or 0) for key in TOKEN_KEYS}
    normalized["net_input_tokens"] = max(normalized["input_tokens"] - normalized["cached_input_tokens"], 0)
    return normalized


def _cost_estimate(tokens: dict[str, int], pricing: dict[str, Any]) -> str | None:
    required = ["input_per_million", "cached_input_per_million", "output_per_million", "reasoning_output_per_million"]
    if not pricing or any(pricing.get(key) is None for key in required):
        return None
    cost = (
        tokens.get("net_input_tokens", 0) / 1_000_000 * float(pricing["input_per_million"])
        + tokens.get("cached_input_tokens", 0) / 1_000_000 * float(pricing["cached_input_per_million"])
        + tokens.get("output_tokens", 0) / 1_000_000 * float(pricing["output_per_million"])
        + tokens.get("reasoning_output_tokens", 0) / 1_000_000 * float(pricing["reasoning_output_per_million"])
    )
    currency = pricing.get("currency", "USD")
    symbol = "$" if currency == "USD" else f"{currency} "
    return f"{symbol}{cost:.2f} estimated"


def _worst_codex_severity(values: list[Severity]) -> Severity:
    order = {
        Severity.OK: 0,
        Severity.UNKNOWN: 1,
        Severity.DEGRADED: 2,
        Severity.WARN: 2,
        Severity.STALE: 2,
        Severity.CRITICAL: 3,
        Severity.DOWN: 4,
    }
    return max(values, key=lambda item: order[item])


def _rate_limit_severities(rate_limits: dict[str, Any]) -> list[Severity]:
    severities: list[Severity] = []
    for key in ("primary", "secondary"):
        limit = rate_limits.get(key)
        if not isinstance(limit, dict):
            continue
        used = _float_or_none(limit.get("used_percent"))
        if used is None:
            continue
        if used >= 95:
            severities.append(Severity.CRITICAL)
        elif used >= 85:
            severities.append(Severity.WARN)
    return severities


def _normalize_rate_limits(rate_limits: dict[str, Any], now: datetime) -> tuple[dict[str, Any], list[str], list[str]]:
    if not isinstance(rate_limits, dict):
        return {}, [], []
    normalized = copy.deepcopy(rate_limits)
    stale: list[str] = []
    pending: list[str] = []
    now_ts = now.timestamp()
    for key in ("primary", "secondary"):
        limit = normalized.get(key)
        if not isinstance(limit, dict):
            continue
        reset_ts = _float_or_none(limit.get("resets_at"))
        if reset_ts is None:
            continue
        stale_seconds = now_ts - reset_ts
        if stale_seconds <= 0:
            continue
        limit["last_used_percent"] = _float_or_none(limit.get("used_percent"))
        limit["used_percent"] = None
        if stale_seconds <= RESET_PENDING_GRACE_SECONDS:
            limit["display_used_percent"] = 0.0
            limit["reset_pending_refresh"] = True
            limit["reset_elapsed_seconds"] = stale_seconds
            pending.append(key)
            continue
        limit["stale_after_reset"] = True
        limit["stale_seconds"] = stale_seconds
        stale.append(key)
    return normalized, stale, pending


def _format_plan(rate_limits: dict[str, Any], latest_at: str | None, tz: ZoneInfo) -> str:
    plan = rate_limits.get("plan_type") or "n/a"
    source_age = ""
    if latest_at:
        try:
            stamp = datetime.fromisoformat(latest_at)
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=tz)
            age_seconds = max(0, int((datetime.now(tz) - stamp.astimezone(tz)).total_seconds()))
            if age_seconds < 60:
                source_age = f"  log {age_seconds}s ago"
            elif age_seconds < 3600:
                source_age = f"  log {age_seconds // 60}m ago"
            else:
                source_age = f"  log {age_seconds // 3600}h ago"
        except ValueError:
            source_age = ""
    return f"{plan}{source_age}"


def _rate_limit_views(rate_limits: dict[str, Any], tz: ZoneInfo) -> list[dict[str, Any]]:
    views: list[dict[str, Any]] = []
    for key in ("primary", "secondary"):
        limit = rate_limits.get(key)
        if not isinstance(limit, dict):
            continue
        window = _float_or_none(limit.get("window_minutes"))
        label, short_label = _window_labels(window, key)
        display_percent = _float_or_none(limit.get("display_used_percent"))
        used_percent = display_percent if display_percent is not None else _float_or_none(limit.get("used_percent"))
        views.append(
            {
                "key": key,
                "label": label,
                "short_label": short_label,
                "window_minutes": window,
                "used_percent": used_percent,
                "value": _format_limit(limit, tz),
            }
        )
    return views


def _window_labels(window_minutes: float | None, key: str) -> tuple[str, str]:
    if window_minutes == 300:
        return "5h limit", "5H"
    if window_minutes == 1440:
        return "Daily", "24H"
    if window_minutes == 10080:
        return "Weekly", "7D"
    if window_minutes is not None:
        window = _format_window(window_minutes)
        return f"{window} limit", window.upper()
    ordinal = "1" if key == "primary" else "2"
    return f"Usage limit {ordinal}", f"LIM{ordinal}"


def _format_limit(limit: Any, tz: ZoneInfo) -> str:
    if not isinstance(limit, dict):
        return "n/a"
    window_text = _format_window(limit.get("window_minutes"))
    if limit.get("reset_pending_refresh"):
        last_used = _float_or_none(limit.get("last_used_percent"))
        last_text = f"last {last_used:.0f}%" if last_used is not None else "last n/a"
        elapsed_seconds = _float_or_none(limit.get("reset_elapsed_seconds")) or 0
        return f"reset {_format_duration(elapsed_seconds)} ago  pending fresh  {last_text}  window {window_text}"
    if limit.get("stale_after_reset"):
        last_used = _float_or_none(limit.get("last_used_percent"))
        last_text = f"last {last_used:.0f}%" if last_used is not None else "last n/a"
        stale_seconds = _float_or_none(limit.get("stale_seconds")) or 0
        return f"stale {_format_duration(stale_seconds)}  {last_text}  reset {_reset_clock(limit.get('resets_at'), tz)}  window {window_text}"
    used = _float_or_none(limit.get("used_percent"))
    if used is None:
        return "n/a"
    remaining = max(0.0, 100.0 - used)
    reset = _format_reset(limit.get("resets_at"), tz)
    return f"used {used:.0f}%  left {remaining:.0f}%  reset {reset}  window {window_text}"


def _format_window(window: Any) -> str:
    if not isinstance(window, (int, float)):
        return "window n/a"
    if window % 60 == 0:
        hours = int(window // 60)
        return f"{hours}h" if hours < 24 else f"{hours // 24}d"
    return f"{int(window)}m"


def _reset_clock(value: Any, tz: ZoneInfo) -> str:
    try:
        return datetime.fromtimestamp(float(value), tz).strftime("%m-%d %H:%M")
    except (TypeError, ValueError, OSError):
        return "n/a"


def _format_reset(value: Any, tz: ZoneInfo) -> str:
    try:
        reset = datetime.fromtimestamp(float(value), tz)
    except (TypeError, ValueError, OSError):
        return "n/a"
    now = datetime.now(tz)
    delta = reset - now
    seconds = int(delta.total_seconds())
    clock = reset.strftime("%m-%d %H:%M")
    if seconds <= 0:
        return f"{clock} now"
    if seconds < 3600:
        return f"{clock} ({seconds // 60}m)"
    if seconds < 86400:
        return f"{clock} ({seconds // 3600}h)"
    return f"{clock} ({seconds // 86400}d)"


def _format_duration(seconds: float) -> str:
    seconds_int = max(0, int(seconds))
    if seconds_int < 60:
        return f"{seconds_int}s"
    if seconds_int < 3600:
        return f"{seconds_int // 60}m"
    if seconds_int < 86400:
        return f"{seconds_int // 3600}h"
    return f"{seconds_int // 86400}d"


def _float_or_none(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_tokens(tokens: dict[str, int]) -> str:
    net = tokens.get("net_input_tokens", max(tokens.get("input_tokens", 0) - tokens.get("cached_input_tokens", 0), 0))
    cached = tokens.get("cached_input_tokens", 0)
    total = tokens.get("total_tokens", 0)
    return f"net {_compact(net)}  cached {_compact(cached)}  total {_compact(total)}"


def _compact(value: int | float) -> str:
    value = float(value or 0)
    if abs(value) >= 1_000_000:
        return f"{value/1_000_000:.1f}M"
    if abs(value) >= 1_000:
        return f"{value/1_000:.1f}K"
    return str(int(value))
