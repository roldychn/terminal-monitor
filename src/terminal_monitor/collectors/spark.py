from __future__ import annotations

import json
import getpass
import shlex
import time
from typing import Any

from terminal_monitor.collectors.base import BaseCollector, run_command
from terminal_monitor.config import collector_interval
from terminal_monitor.models import Severity, format_bytes, format_percent, worst_severity
from terminal_monitor.thresholds import percent, threshold_severity


class SparkCollector(BaseCollector):
    name = "spark"
    title = "Remote GPU"

    def __init__(self, config: dict) -> None:
        interval = collector_interval(config, "hosts", "spark")
        timeout = float(config["hosts"]["spark"].get("ssh_timeout_seconds", 5))
        # The remote probe includes one short CPU delta sample plus enabled service checks.
        # Keep the collector timeout bounded but slightly above SSH connect timeout.
        super().__init__(config, interval_seconds=interval, timeout_seconds=timeout + 4)
        self.title = str(config["hosts"]["spark"].get("label") or self.title)
        self._last_net: tuple[float, float, float] | None = None

    async def collect(self):
        spark_cfg = self.config["hosts"]["spark"]
        host = spark_cfg["host"]
        user = spark_cfg.get("ssh_user") or getpass.getuser()
        timeout = float(spark_cfg.get("ssh_timeout_seconds", self.timeout_seconds))
        script = _remote_probe_script(self.config)
        args = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={int(timeout)}",
            f"{user}@{host}",
            f"bash -lc {shlex.quote(script)}",
        ]
        result = await run_command(args, timeout=timeout + 2)
        if result.timed_out:
            return self.error_snapshot("ssh timeout", severity=Severity.DOWN)
        if result.returncode != 0:
            err = (result.stderr or result.stdout or f"ssh returned {result.returncode}").strip()[:220]
            return self.error_snapshot(err, severity=Severity.DOWN)

        sections = _split_sections(result.stdout)
        gpu = _parse_gpu(_first_line(sections.get("GPU", "")))
        mem = _parse_free(sections.get("FREE", ""))
        disks = _parse_df(sections.get("DF", ""))
        cpu_percent = _parse_cpu_percent(sections.get("CPU1", ""), sections.get("CPU2", ""))
        network = _parse_net_dev(sections.get("NET", ""))
        recv_rate, sent_rate = self._network_rates(network)
        load = _first_line(sections.get("LOAD", ""))
        rag_enabled = _service_enabled(self.config, "rag")
        flux_enabled = _service_enabled(self.config, "flux")
        rag = _parse_status_json(sections.get("RAG", "")) if rag_enabled else {"enabled": False}
        flux = _parse_status_json(sections.get("FLUX", "")) if flux_enabled else {"enabled": False}
        rag_label = _service_label(self.config, "rag", "RAG")
        image_label = _service_label(self.config, "flux", "Image")

        thresholds = self.config["thresholds"]
        severities: list[Severity] = []
        errors: list[str] = []
        if gpu.get("available"):
            severities.extend(
                [
                    threshold_severity(gpu.get("util_percent"), thresholds.get("gpu_util_percent")),
                    threshold_severity(gpu.get("temp_c"), thresholds.get("gpu_temp_c")),
                    threshold_severity(gpu.get("mem_percent"), thresholds.get("gpu_mem_percent")),
                ]
            )
        else:
            severities.append(Severity.DEGRADED)
            errors.append(gpu.get("error") or "gpu metrics unavailable")
        severities.append(threshold_severity(cpu_percent, thresholds.get("cpu_percent")))
        if mem:
            severities.append(threshold_severity(mem.get("percent"), thresholds.get("mem_percent")))
        for disk in disks.values():
            severities.append(threshold_severity(disk.get("percent"), thresholds.get("disk_percent")))

        rag_ok = rag.get("ok", False)
        flux_ok = flux.get("ok", False)
        if rag_enabled and not rag_ok:
            errors.append(f"{rag_label} {rag.get('error') or rag.get('status') or 'down'}")
            severities.append(Severity.DOWN if self.config["services"].get("rag", {}).get("required", True) else Severity.DEGRADED)
        if flux_enabled and not flux_ok:
            errors.append(f"{image_label} {flux.get('error') or flux.get('status') or 'down'}")
            severities.append(Severity.DEGRADED if not self.config["services"].get("flux", {}).get("required", False) else Severity.DOWN)
        if not severities:
            severities = [Severity.UNKNOWN]
        severity = worst_severity(severities)

        rows: list[tuple[str, str]] = [
            ("GPU", _format_gpu(gpu, mem)),
            ("CPU", f"{format_percent(cpu_percent)}  load {load or 'n/a'}"),
            ("Memory", _format_memory(mem)),
            ("Disk", _format_disks(disks)),
            ("Network", _format_network(network, recv_rate, sent_rate)),
        ]
        if rag_enabled:
            rows.append((rag_label, _format_service(rag, extra_key="collection_size")))
        if flux_enabled:
            rows.append((image_label, _format_service(flux, extra_key="model")))
        message = "all checks fresh" if not errors else "; ".join(errors[:2])
        metrics = {
            "host": host,
            "gpu": gpu,
            "memory": mem,
            "cpu_percent": cpu_percent,
            "loadavg": load,
            "disks": disks,
            "network": network,
            "net_recv_bps": recv_rate,
            "net_sent_bps": sent_rate,
            "rag": rag,
            "flux": flux,
        }
        return self.snapshot(severity=severity, metrics=metrics, rows=rows, errors=errors, message=message)

    def _network_rates(self, network: dict[str, Any]) -> tuple[float | None, float | None]:
        recv = network.get("total_recv_bytes")
        sent = network.get("total_sent_bytes")
        if recv is None or sent is None:
            return None, None
        now = time.monotonic()
        recv_rate = sent_rate = None
        if self._last_net is not None:
            last_recv, last_sent, last_time = self._last_net
            elapsed = max(now - last_time, 0.001)
            recv_delta = float(recv) - last_recv
            sent_delta = float(sent) - last_sent
            if recv_delta >= 0 and sent_delta >= 0:
                recv_rate = recv_delta / elapsed
                sent_rate = sent_delta / elapsed
        self._last_net = (float(recv), float(sent), now)
        return recv_rate, sent_rate


def _remote_probe_script(config: dict) -> str:
    rag_cfg = config["services"].get("rag", {})
    flux_cfg = config["services"].get("flux", {})
    rag_url = rag_cfg.get("local_url", "http://127.0.0.1:7861/api/status")
    flux_url = flux_cfg.get("local_url", "http://127.0.0.1:8188/api/status")
    rag_timeout = int(float(rag_cfg.get("timeout_seconds", 5)))
    flux_timeout = int(float(flux_cfg.get("timeout_seconds", 5)))
    script = """
printf '__GPU__\n'
# A disconnected SSH client cannot cancel a GPU ioctl stuck in the kernel.
# Keep its lock in the GPU process so later polls do not accumulate behind it.
timeout --kill-after=1s 2s flock --nonblock --no-fork "${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/terminal-monitor-nvidia.lock" nvidia-smi --query-gpu=index,name,driver_version,utilization.gpu,temperature.gpu,power.draw,memory.total,memory.used --format=csv,noheader,nounits 2>&1 || true
printf '\n__CPU1__\n'
grep '^cpu ' /proc/stat 2>&1 || true
sleep 0.2
printf '\n__CPU2__\n'
grep '^cpu ' /proc/stat 2>&1 || true
printf '\n__FREE__\n'
free -b 2>&1 || true
printf '\n__DF__\n'
df -T -B1 / /home 2>&1 || true
printf '\n__LOAD__\n'
cat /proc/loadavg 2>&1 || true
printf '\n__NET__\n'
cat /proc/net/dev 2>&1 || true
""".strip()
    if _service_enabled(config, "rag"):
        script += f"\nprintf '\\n__RAG__\\n'\ncurl -sS --connect-timeout 3 --max-time {rag_timeout} {shlex.quote(rag_url)} 2>&1 || true"
    if _service_enabled(config, "flux"):
        script += f"\nprintf '\\n__FLUX__\\n'\ncurl -sS --connect-timeout 3 --max-time {flux_timeout} {shlex.quote(flux_url)} 2>&1 || true"
    return script


def _service_enabled(config: dict, name: str) -> bool:
    return config.get("services", {}).get(name, {}).get("enabled", True) is not False


def _service_label(config: dict, name: str, fallback: str) -> str:
    value = str(config.get("services", {}).get(name, {}).get("label") or fallback).strip()
    return value[:24] or fallback


def _split_sections(text: str) -> dict[str, str]:
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.rstrip("\n")
        if line.startswith("__") and line.endswith("__"):
            current = line.strip("_")
            sections.setdefault(current, [])
            continue
        if current is not None:
            sections[current].append(line)
    return {key: "\n".join(value).strip() for key, value in sections.items()}


def _first_line(text: str) -> str:
    return next((ln.strip() for ln in text.splitlines() if ln.strip()), "")


def _to_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = value.strip()
    if not text or text in {"[N/A]", "N/A", "nan"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _parse_gpu(line: str) -> dict[str, Any]:
    if not line:
        return {"available": False, "error": "empty nvidia-smi output"}
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 8:
        return {"available": False, "error": line[:180]}
    total = _to_float(parts[6])
    used = _to_float(parts[7])
    return {
        "available": True,
        "index": parts[0],
        "name": parts[1],
        "driver": parts[2],
        "util_percent": _to_float(parts[3]),
        "temp_c": _to_float(parts[4]),
        "power_w": _to_float(parts[5]),
        "mem_total_mib": total,
        "mem_used_mib": used,
        "mem_percent": percent(used, total),
    }


def _parse_free(text: str) -> dict[str, Any]:
    for line in text.splitlines():
        if line.startswith("Mem:"):
            parts = line.split()
            if len(parts) >= 7:
                total, used, free, shared, buff_cache, available = map(float, parts[1:7])
                return {
                    "total": total,
                    "used": used,
                    "free": free,
                    "shared": shared,
                    "buff_cache": buff_cache,
                    "available": available,
                    "percent": used / total * 100.0 if total else None,
                }
    return {}


def _parse_df(text: str) -> dict[str, Any]:
    disks: dict[str, Any] = {}
    for line in text.splitlines():
        if not line.startswith("/"):
            continue
        parts = line.split()
        if len(parts) < 7:
            continue
        try:
            total = float(parts[2])
            used = float(parts[3])
            avail = float(parts[4])
            use_percent = float(parts[5].rstrip("%"))
        except ValueError:
            continue
        mount = parts[-1]
        disks[mount] = {"filesystem": parts[0], "type": parts[1], "total": total, "used": used, "available": avail, "percent": use_percent}
    return disks


def _parse_cpu_percent(first: str, second: str) -> float | None:
    a = _parse_cpu_line(_first_line(first))
    b = _parse_cpu_line(_first_line(second))
    if not a or not b:
        return None
    idle_a, total_a = a
    idle_b, total_b = b
    total_delta = total_b - total_a
    idle_delta = idle_b - idle_a
    if total_delta <= 0:
        return None
    return max(0.0, min(100.0, (total_delta - idle_delta) / total_delta * 100.0))


def _parse_cpu_line(line: str) -> tuple[float, float] | None:
    parts = line.split()
    if len(parts) < 8 or parts[0] != "cpu":
        return None
    vals = [float(v) for v in parts[1:]]
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0.0)
    total = sum(vals)
    return idle, total


def _parse_net_dev(text: str) -> dict[str, Any]:
    interfaces: dict[str, Any] = {}
    total_recv = 0.0
    total_sent = 0.0
    total_recv_drop = 0.0
    total_sent_drop = 0.0
    for line in text.splitlines():
        if ":" not in line:
            continue
        name, raw_values = line.split(":", 1)
        iface = name.strip()
        if _ignored_net_interface(iface):
            continue
        parts = raw_values.split()
        if len(parts) < 16:
            continue
        try:
            recv_bytes = float(parts[0])
            recv_packets = float(parts[1])
            recv_drop = float(parts[3])
            sent_bytes = float(parts[8])
            sent_packets = float(parts[9])
            sent_drop = float(parts[11])
        except ValueError:
            continue
        interfaces[iface] = {
            "recv_bytes": recv_bytes,
            "recv_packets": recv_packets,
            "recv_drop": recv_drop,
            "sent_bytes": sent_bytes,
            "sent_packets": sent_packets,
            "sent_drop": sent_drop,
        }
        total_recv += recv_bytes
        total_sent += sent_bytes
        total_recv_drop += recv_drop
        total_sent_drop += sent_drop
    if not interfaces:
        return {}
    active_iface = max(interfaces.items(), key=lambda item: item[1]["recv_bytes"] + item[1]["sent_bytes"])[0]
    return {
        "interfaces": interfaces,
        "active_interface": active_iface,
        "total_recv_bytes": total_recv,
        "total_sent_bytes": total_sent,
        "total_recv_drop": total_recv_drop,
        "total_sent_drop": total_sent_drop,
    }


def _ignored_net_interface(name: str) -> bool:
    return name == "lo" or name.startswith(("br-", "docker", "veth", "virbr"))


def _parse_status_json(text: str) -> dict[str, Any]:
    body = text.strip()
    if not body:
        return {"ok": False, "error": "empty response"}
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return {"ok": False, "error": body[:160]}
    status = str(data.get("status", "")).lower()
    ok = status in {"ok", "up", "healthy", "ready"} or data.get("loaded") is True
    data["ok"] = ok
    return data


def _format_gpu(gpu: dict[str, Any], mem: dict[str, Any]) -> str:
    if not gpu.get("available"):
        return "n/a"
    mem_text = "n/a"
    if gpu.get("mem_total_mib") and gpu.get("mem_used_mib") is not None:
        mem_text = f"{gpu['mem_used_mib']/1024:.1f}/{gpu['mem_total_mib']/1024:.1f}GiB {format_percent(gpu.get('mem_percent'))}"
    elif mem:
        mem_text = f"unified {format_bytes(mem.get('used'))}/{format_bytes(mem.get('total'))} {format_percent(mem.get('percent'))}"
    return f"{gpu.get('name', 'GPU')}  util {format_percent(gpu.get('util_percent'))}  temp {gpu.get('temp_c') or 'n/a'}°C  mem {mem_text}"


def _format_memory(mem: dict[str, Any]) -> str:
    if not mem:
        return "n/a"
    return f"{format_bytes(mem.get('used'))}/{format_bytes(mem.get('total'))}  {format_percent(mem.get('percent'))}  avail {format_bytes(mem.get('available'))}"


def _format_disks(disks: dict[str, Any]) -> str:
    if not disks:
        return "n/a"
    return "  ".join(f"{mount} {disk['percent']:.0f}%" for mount, disk in disks.items())


def _format_network(network: dict[str, Any], recv_rate: float | None, sent_rate: float | None) -> str:
    if not network:
        return "n/a"
    drops = ""
    recv_drop = network.get("total_recv_drop") or 0
    sent_drop = network.get("total_sent_drop") or 0
    if recv_drop or sent_drop:
        drops = f"  drop ↓{recv_drop:.0f}/↑{sent_drop:.0f}"
    return f"↓ {format_bytes(recv_rate or 0)}/s  ↑ {format_bytes(sent_rate or 0)}/s{drops}"


def _format_service(data: dict[str, Any], *, extra_key: str) -> str:
    status = "up" if data.get("ok") else "down"
    extra = data.get(extra_key)
    if extra is None and extra_key == "model":
        extra = data.get("cuda_name")
    return f"● {status}" + (f"  {extra}" if extra is not None else "")
