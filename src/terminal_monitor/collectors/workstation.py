from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any

import psutil

from terminal_monitor.collectors.base import BaseCollector, run_command
from terminal_monitor.config import collector_interval
from terminal_monitor.models import Severity, format_bytes, format_percent, worst_severity
from terminal_monitor.thresholds import percent, threshold_severity


class WorkstationCollector(BaseCollector):
    name = "workstation"
    title = "Workstation"

    def __init__(self, config: dict) -> None:
        interval = collector_interval(config, "hosts", "workstation")
        super().__init__(config, interval_seconds=interval, timeout_seconds=2)
        self.title = str(config["hosts"]["workstation"].get("label") or self.title)
        self._last_net: tuple[int, int, float] | None = None

    async def collect(self):
        thresholds = self.config["thresholds"]
        cpu_percent = await asyncio.to_thread(psutil.cpu_percent, interval=0.05)
        mem = psutil.virtual_memory()
        swap = psutil.swap_memory()
        disk_rows: dict[str, Any] = {}
        disk_severities: list[Severity] = []
        for disk_path in self.config["hosts"]["workstation"].get("disk_paths", ["/"]):
            path = Path(disk_path)
            if not path.exists():
                continue
            usage = psutil.disk_usage(str(path))
            disk_rows[str(path)] = usage._asdict()
            disk_severities.append(threshold_severity(usage.percent, thresholds.get("disk_percent")))

        net = psutil.net_io_counters()
        now = time.monotonic()
        recv_rate = sent_rate = None
        if self._last_net is not None:
            last_recv, last_sent, last_time = self._last_net
            elapsed = max(now - last_time, 0.001)
            recv_delta = net.bytes_recv - last_recv
            sent_delta = net.bytes_sent - last_sent
            if recv_delta >= 0 and sent_delta >= 0:
                recv_rate = recv_delta / elapsed
                sent_rate = sent_delta / elapsed
        self._last_net = (net.bytes_recv, net.bytes_sent, now)

        gpu = await self._collect_gpu()
        igpu = await asyncio.to_thread(_collect_amd_igpu)
        severities = [
            threshold_severity(cpu_percent, thresholds.get("cpu_percent")),
            threshold_severity(mem.percent, thresholds.get("mem_percent")),
            *disk_severities,
        ]
        gpu_error = None
        if gpu.get("available"):
            severities.extend(
                [
                    threshold_severity(gpu.get("util_percent"), thresholds.get("gpu_util_percent")),
                    threshold_severity(gpu.get("temp_c"), thresholds.get("gpu_temp_c")),
                    threshold_severity(gpu.get("mem_percent"), thresholds.get("gpu_mem_percent")),
                ]
            )
        else:
            gpu_error = gpu.get("error")
            severities.append(Severity.DEGRADED)

        severity = worst_severity(severities)
        root_disk = disk_rows.get("/")
        models_disk = disk_rows.get("/mnt/models")
        rows = [
            ("GPU", self._format_gpu(gpu)),
            ("AMD iGPU", _format_amd_igpu(igpu)),
            ("CPU", f"{cpu_percent:.0f}%  load {self._format_load()}"),
            ("Memory", f"{mem.percent:.0f}%  {format_bytes(mem.used)}/{format_bytes(mem.total)}  swap {swap.percent:.0f}%"),
            ("Disk", self._format_disks(root_disk, models_disk)),
            ("Network", f"↓ {format_bytes(recv_rate or 0)}/s  ↑ {format_bytes(sent_rate or 0)}/s"),
            ("Processes", str(len(psutil.pids()))),
        ]
        errors = [gpu_error] if gpu_error else []
        message = "local psutil + nvidia-smi" if not errors else errors[0]
        metrics = {
            "cpu_percent": cpu_percent,
            "loadavg": os.getloadavg() if hasattr(os, "getloadavg") else None,
            "memory": mem._asdict(),
            "swap": swap._asdict(),
            "disks": disk_rows,
            "net_recv_bps": recv_rate,
            "net_sent_bps": sent_rate,
            "gpu": gpu,
            "amd_igpu": igpu,
        }
        return self.snapshot(severity=severity, metrics=metrics, rows=rows, errors=errors, message=message)

    async def _collect_gpu(self) -> dict[str, Any]:
        query = "timestamp,index,name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw"
        result = await run_command(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            timeout=2,
        )
        if result.returncode != 0:
            return {"available": False, "error": (result.stderr or result.stdout or "nvidia-smi unavailable").strip()[:160]}
        line = next((ln for ln in result.stdout.splitlines() if ln.strip()), "")
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 9:
            return {"available": False, "error": "unexpected nvidia-smi output"}
        total = _to_float(parts[4])
        used = _to_float(parts[5])
        return {
            "available": True,
            "timestamp": parts[0],
            "index": parts[1],
            "name": parts[2],
            "driver": parts[3],
            "mem_total_mib": total,
            "mem_used_mib": used,
            "mem_percent": percent(used, total),
            "util_percent": _to_float(parts[6]),
            "temp_c": _to_float(parts[7]),
            "power_w": _to_float(parts[8]),
        }

    def _format_gpu(self, gpu: dict[str, Any]) -> str:
        if not gpu.get("available"):
            return "n/a"
        used = gpu.get("mem_used_mib")
        total = gpu.get("mem_total_mib")
        mem = "n/a" if used is None or total is None else f"{used/1024:.1f}/{total/1024:.1f}GiB {format_percent(gpu.get('mem_percent'))}"
        name = _compact_gpu_name(str(gpu.get("name") or "GPU"))
        return f"{name}  util {format_percent(gpu.get('util_percent'))}  temp {gpu.get('temp_c') or 'n/a'}°C  mem {mem}"

    def _format_load(self) -> str:
        if not hasattr(os, "getloadavg"):
            return "n/a"
        return ",".join(f"{v:.1f}" for v in os.getloadavg())

    def _format_disks(self, root: dict[str, Any] | None, models: dict[str, Any] | None) -> str:
        parts = []
        if root:
            parts.append(f"/ {root['percent']:.0f}%")
        if models:
            parts.append(f"/mnt/models {models['percent']:.0f}%")
        return "  ".join(parts) if parts else "n/a"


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


def _compact_gpu_name(name: str) -> str:
    text = name.replace("NVIDIA ", "").replace("Workstation Edition", "").strip()
    text = text.replace("Blackwell", "BW")
    return " ".join(text.split())


def _collect_amd_igpu() -> dict[str, Any]:
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
        device = card / "device"
        vendor_path = device / "vendor"
        busy_path = device / "gpu_busy_percent"
        if not vendor_path.exists() or not busy_path.exists():
            continue
        try:
            vendor = vendor_path.read_text(encoding="utf-8").strip().lower()
        except OSError:
            continue
        if vendor != "0x1002":
            continue
        try:
            busy = float(busy_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            busy = None
        return {
            "available": True,
            "card": card.name,
            "busy_percent": busy,
            "mem_info_vram_total": _read_int(device / "mem_info_vram_total"),
            "mem_info_vram_used": _read_int(device / "mem_info_vram_used"),
            "mem_info_gtt_total": _read_int(device / "mem_info_gtt_total"),
            "mem_info_gtt_used": _read_int(device / "mem_info_gtt_used"),
        }
    return {"available": False}


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _format_amd_igpu(igpu: dict[str, Any]) -> str:
    if not igpu.get("available"):
        return "n/a"
    busy = format_percent(igpu.get("busy_percent"))
    vram_used = igpu.get("mem_info_vram_used")
    vram_total = igpu.get("mem_info_vram_total")
    mem = ""
    if vram_total:
        mem = f"  VRAM {format_bytes(vram_used)}/{format_bytes(vram_total)}"
    return f"{igpu.get('card', 'card?')}  util {busy}{mem}"
