from __future__ import annotations

import json
import math
from pathlib import Path
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict

from terminal_monitor.collectors.base import BaseCollector
from terminal_monitor.config import collector_interval
from terminal_monitor.models import Severity, format_percent, worst_severity
from terminal_monitor.thresholds import threshold_severity

_PROM_LINE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eE]+)$")
_LABEL_RE = re.compile(r'(\w+)="([^"]*)"')


class VLLMCollector(BaseCollector):
    name = "vllm"
    title = "vLLM"

    def __init__(self, config: dict) -> None:
        interval = collector_interval(config, "services", "vllm")
        timeout = float(config["services"]["vllm"].get("timeout_seconds", 2))
        super().__init__(config, interval_seconds=interval, timeout_seconds=timeout)
        self._last_counters: tuple[float, dict[str, float]] | None = None

    async def collect(self):
        cfg = self.config["services"]["vllm"]
        base_url = str(cfg["base_url"]).rstrip("/")
        timeout = float(cfg.get("timeout_seconds", self.timeout_seconds))
        models_url = base_url + cfg.get("models_path", "/v1/models")
        metrics_url = base_url + cfg.get("metrics_path", "/metrics")
        errors: list[str] = []
        try:
            models_json = await asyncio_to_thread_json(models_url, timeout)
        except Exception as exc:
            return self.error_snapshot(f"/v1/models failed: {type(exc).__name__}: {exc}", severity=Severity.DOWN)

        metrics_text = ""
        metrics_error = None
        try:
            metrics_text = await asyncio_to_thread_text(metrics_url, timeout)
        except Exception as exc:
            metrics_error = f"/metrics unavailable: {type(exc).__name__}: {exc}"
            errors.append(metrics_error)

        model_items = [item for item in models_json.get("data", []) if isinstance(item, dict)]
        model_ids = [str(item.get("id", "unknown")) for item in model_items]
        primary_model, aliases = model_identity(model_items)
        profile = deployment_profile(cfg.get("deployment_file"), base_url, model_ids)
        if profile.get("checkpoint"):
            primary_model = str(profile.get("display_name") or profile["checkpoint"])
        metrics = parse_prometheus(metrics_text) if metrics_text else {}
        running = sum_metric(metrics, "vllm:num_requests_running")
        waiting = sum_metric(metrics, "vllm:num_requests_waiting")
        kv_cache = sum_metric(metrics, "vllm:gpu_cache_usage_perc")
        if kv_cache is None:
            kv_cache = sum_metric(metrics, "vllm:kv_cache_usage_perc")
        ttft_p50 = histogram_quantile(metrics, "vllm:time_to_first_token_seconds", 0.50)
        ttft_p95 = histogram_quantile(metrics, "vllm:time_to_first_token_seconds", 0.95)
        counters = {
            "prompt_tokens_total": sum_metric(metrics, "vllm:prompt_tokens_total") or 0.0,
            "generation_tokens_total": sum_metric(metrics, "vllm:generation_tokens_total") or 0.0,
        }
        now = time.monotonic()
        prompt_tps = generation_tps = None
        if self._last_counters is not None:
            last_time, last = self._last_counters
            elapsed = max(now - last_time, 0.001)
            prompt_delta = counters["prompt_tokens_total"] - last.get("prompt_tokens_total", 0.0)
            gen_delta = counters["generation_tokens_total"] - last.get("generation_tokens_total", 0.0)
            if prompt_delta >= 0:
                prompt_tps = prompt_delta / elapsed
            if gen_delta >= 0:
                generation_tps = gen_delta / elapsed
        self._last_counters = (now, counters)

        severities = [Severity.OK]
        if metrics_error:
            severities.append(Severity.DEGRADED)
        severities.append(threshold_severity(waiting, self.config["thresholds"].get("vllm_queue_size")))
        # Lifetime latency includes old long-context benchmarks; it is not live health.
        severity = worst_severity(severities)
        rows = [
            ("Endpoint", f"● up  {base_url}"),
            ("Model", primary_model),
            ("Aliases", ", ".join(aliases) if aliases else "none"),
            ("Requests", f"running {_fmt_num(running)}  queued {_fmt_num(waiting)}"),
            ("Throughput", f"total in {_fmt_tps(prompt_tps)}  out {_fmt_tps(generation_tps)} (incl reasoning)"),
            ("TTFT", f"lifetime p50 {_fmt_seconds(ttft_p50)}  p95 {_fmt_seconds(ttft_p95)}"),
            ("KV cache", "n/a" if kv_cache is None else format_percent(kv_cache * 100.0, precision=1)),
        ]
        if profile:
            thinking = {True: "ON", False: "OFF"}.get(profile.get("thinking_default_enabled"), "unknown")
            rows.insert(3, ("Config", f"C{profile.get('max_concurrency', '?')} / MTP{profile.get('mtp_tokens', '?')} / thinking default {thinking}"))
        message = "metrics from /metrics" if not metrics_error else metrics_error
        return self.snapshot(
            severity=severity,
            metrics={
                "base_url": base_url,
                "deployment_profile": profile,
                "throughput_scope": "aggregate output including reasoning; interval counter rate",
                "models": model_ids,
                "model_root": primary_model,
                "model_aliases": aliases,
                "models_raw": models_json,
                "running": running,
                "waiting": waiting,
                "prompt_tps": prompt_tps,
                "generation_tps": generation_tps,
                "ttft_p50": ttft_p50,
                "ttft_p95": ttft_p95,
                "kv_cache_usage_percent": kv_cache * 100.0 if kv_cache is not None else None,
                "metrics_available": bool(metrics_text),
            },
            rows=rows,
            errors=errors,
            message=message,
        )


def parse_prometheus(text: str) -> dict[str, list[tuple[dict[str, str], float]]]:
    parsed: dict[str, list[tuple[dict[str, str], float]]] = defaultdict(list)
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROM_LINE.match(line)
        if not match:
            continue
        name, label_text, value_text = match.groups()
        try:
            value = float(value_text)
        except ValueError:
            continue
        labels = dict(_LABEL_RE.findall(label_text or ""))
        parsed[name].append((labels, value))
    return dict(parsed)


def deployment_profile(path: str | None, base_url: str, model_ids: list[str]) -> dict:
    """Only attach local configured identity to its matching live API/alias."""
    if not path:
        return {}
    try:
        data = json.loads(Path(path).expanduser().read_text())
        if not isinstance(data, dict):
            return {}
        endpoint = str(data.get("endpoint", "")).rstrip("/").removesuffix("/v1")
        if endpoint != base_url.rstrip("/") or data.get("served_model") not in model_ids:
            return {}
        return data
    except (OSError, ValueError, TypeError):
        return {}


def model_identity(model_items: list[dict]) -> tuple[str, list[str]]:
    if not model_items:
        return "n/a", []
    primary = model_items[0]
    root = str(primary.get("root") or primary.get("id") or "n/a")
    aliases = list(
        dict.fromkeys(
            str(item.get("id"))
            for item in model_items
            if item.get("id") and str(item.get("id")) != root
        )
    )
    return root, aliases


async def asyncio_to_thread_json(url: str, timeout: float) -> dict:
    import asyncio
    import json

    body = await asyncio.to_thread(_http_get_text, url, timeout)
    parsed = json.loads(body)
    if not isinstance(parsed, dict):
        raise ValueError("JSON response is not an object")
    return parsed


async def asyncio_to_thread_text(url: str, timeout: float) -> str:
    import asyncio

    return await asyncio.to_thread(_http_get_text, url, timeout)


def _http_get_text(url: str, timeout: float) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "terminal-monitor/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:180]
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc


def sum_metric(metrics: dict[str, list[tuple[dict[str, str], float]]], name: str) -> float | None:
    values = metrics.get(name)
    if not values:
        return None
    return sum(value for _labels, value in values)


def histogram_quantile(metrics: dict, base_name: str, q: float) -> float | None:
    # Aggregate cumulative bucket counts across all label series by le.
    aggregated: dict[float, float] = {}
    for labels, value in metrics.get(base_name + "_bucket", []):
        le_text = labels.get("le")
        if le_text is None:
            continue
        le = math.inf if le_text in {"+Inf", "Inf", "inf"} else _safe_float(le_text)
        if le is not None:
            aggregated[le] = aggregated.get(le, 0.0) + value
    if not aggregated:
        return None
    buckets = sorted(aggregated.items())  # (le, cumulative_count)
    total = buckets[-1][1]
    if total <= 0:
        return None
    target = total * q
    prev_le = 0.0
    prev_count = 0.0
    for le, count in buckets:
        if count >= target:
            if math.isinf(le):
                return prev_le if prev_le else None
            bucket_count = max(count - prev_count, 1.0)
            bucket_fraction = max(0.0, min(1.0, (target - prev_count) / bucket_count))
            return prev_le + (le - prev_le) * bucket_fraction
        prev_le, prev_count = le, count
    return None


def _safe_float(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def _fmt_num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0f}"


def _fmt_tps(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f} tok/s"


def _fmt_seconds(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}s"
