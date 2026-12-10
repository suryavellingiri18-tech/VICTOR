"""VICTOR — Real Host System Telemetry Sampler.

Stage 4A-2: Periodically samples real Windows CPU, RAM, GPU, Battery, and
Core Audio master volume metrics (never synthetic numbers; None if unavailable)
and emits EventType.TELEMETRY_UPDATED onto EventBus.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import logging
import os
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Callable

from core.events.bus import EventBus
from core.events.contracts import EventType, VictorEvent
from core.events.media_session import MediaSessionReader

logger = logging.getLogger("victor.events.telemetry")


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class _SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", wintypes.DWORD),
        ("BatteryFullLifeTime", wintypes.DWORD),
    ]


def _filetime_to_int(ft: wintypes.FILETIME) -> int:
    return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)


def _read_win32_cpu_times(kernel32: Any) -> tuple[int, int, int] | None:
    if kernel32 is None:
        return None
    idle = wintypes.FILETIME()
    kernel = wintypes.FILETIME()
    user = wintypes.FILETIME()
    try:
        ok = kernel32.GetSystemTimes(
            ctypes.byref(idle),
            ctypes.byref(kernel),
            ctypes.byref(user),
        )
    except Exception:
        return None
    if not ok:
        return None
    return _filetime_to_int(idle), _filetime_to_int(kernel), _filetime_to_int(user)


def _read_win32_memory(kernel32: Any) -> dict[str, float] | None:
    if kernel32 is None:
        return None
    mem = _MEMORYSTATUSEX()
    mem.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    try:
        ok = kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
    except Exception:
        return None
    if not ok or mem.ullTotalPhys <= 0:
        return None
    total_gb = mem.ullTotalPhys / (1024.0**3)
    used_bytes = max(0, mem.ullTotalPhys - mem.ullAvailPhys)
    used_gb = used_bytes / (1024.0**3)
    pct = (used_bytes * 100.0) / float(mem.ullTotalPhys)
    return {
        "ram_pct": round(pct, 1),
        "ram_used_gb": round(used_gb, 2),
        "ram_total_gb": round(total_gb, 2),
    }


def _read_win32_power_status(kernel32: Any) -> dict[str, Any] | None:
    if kernel32 is None:
        return None
    pwr = _SYSTEM_POWER_STATUS()
    try:
        ok = kernel32.GetSystemPowerStatus(ctypes.byref(pwr))
    except Exception:
        return None
    if not ok:
        return None

    has_battery = not bool(pwr.BatteryFlag & 128) and int(pwr.BatteryLifePercent) <= 100
    plugged_in: bool | None = None if pwr.ACLineStatus == 255 else (pwr.ACLineStatus == 1)
    battery_pct: int | None = int(pwr.BatteryLifePercent) if has_battery else None
    charging: bool | None = bool(pwr.BatteryFlag & 8) if has_battery else None
    secs: int | None = (
        None
        if (not has_battery or int(pwr.BatteryLifeTime) == 0xFFFFFFFF)
        else int(pwr.BatteryLifeTime)
    )
    return {
        "has_battery": has_battery,
        "battery_pct": battery_pct,
        "battery_charging": charging,
        "battery_plugged_in": plugged_in,
        "battery_seconds_remaining": secs,
    }


def _parse_float_token(raw: str) -> float | None:
    cleaned = raw.strip()
    if not cleaned or cleaned.upper() in {"N/A", "[N/A]", "NONE"}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _read_nvidia_gpu(run_fn: Callable[..., Any]) -> dict[str, float | None] | None:
    try:
        proc = run_fn(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return None

    if getattr(proc, "returncode", 1) != 0:
        return None
    stdout = (getattr(proc, "stdout", "") or "").strip()
    if not stdout:
        return None
    first_line = stdout.splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 3:
        return None
    gpu_pct = _parse_float_token(parts[0])
    vram_used = _parse_float_token(parts[1])
    vram_total = _parse_float_token(parts[2])
    if gpu_pct is None and vram_used is None and vram_total is None:
        return None
    return {
        "gpu_pct": round(gpu_pct, 1) if gpu_pct is not None else None,
        "vram_used_mb": round(vram_used, 1) if vram_used is not None else None,
        "vram_total_mb": round(vram_total, 1) if vram_total is not None else None,
    }


def _default_volume_reader() -> int | None:
    if sys.platform != "win32":
        return None
    try:
        from core.reflex.system_reflex import Win32CoreAudioEndpoint

        scalar = Win32CoreAudioEndpoint().get_master_volume_scalar()
        return max(0, min(100, round(float(scalar) * 100)))
    except Exception:
        return None


def _read_win32_network(iphlpapi: Any) -> tuple[bool, str]:
    """Query Win32 IP routing + MIB_IFROW to classify Wi-Fi / Ethernet / Offline."""
    if iphlpapi is None:
        return False, "Offline"
    try:
        if_index = wintypes.DWORD(0)
        # 0x08080808 (8.8.8.8) checks local Windows routing table without sending packets
        hr = iphlpapi.GetBestInterface(0x08080808, ctypes.byref(if_index))
        if hr != 0 or if_index.value == 0:
            return False, "Offline"

        raw = (ctypes.c_ubyte * 1024)()
        struct.pack_into("<I", raw, 512, int(if_index.value))
        hr_entry = iphlpapi.GetIfEntry(raw)
        if hr_entry != 0:
            return False, "Offline"

        dw_type = struct.unpack_from("<I", raw, 516)[0]
        dw_oper = struct.unpack_from("<I", raw, 544)[0]
        # IF_TYPE_SOFTWARE_LOOPBACK = 24; IF_OPER_STATUS_OPERATIONAL = 5 (CONNECTED=4/5)
        if dw_type == 24 or dw_oper not in (4, 5):
            return False, "Offline"
        if dw_type == 71:  # IF_TYPE_IEEE80211
            return True, "Wi-Fi"
        return True, "Ethernet"
    except Exception:
        return False, "Offline"


class SystemTelemetrySampler:
    """Background host telemetry sampler emitting EventType.TELEMETRY_UPDATED."""

    def __init__(
        self,
        bus: EventBus,
        interval_s: float = 2.0,
        *,
        kernel32: Any | None = None,
        run_fn: Callable[..., Any] | None = None,
        volume_reader: Callable[[], int | None] | None = None,
        iphlpapi: Any | None = None,
        network_reader: Callable[[], tuple[bool, str]] | None = None,
        media_reader: Callable[[], dict[str, Any] | None] | None = None,
    ) -> None:
        self.bus = bus
        self.interval_s = max(0.25, float(interval_s))
        if kernel32 is not None:
            self._kernel32: Any | None = kernel32
        elif sys.platform == "win32":
            self._kernel32 = ctypes.windll.kernel32
        else:
            self._kernel32 = None
        if iphlpapi is not None:
            self._iphlpapi: Any | None = iphlpapi
        elif kernel32 is None and sys.platform == "win32":
            try:
                self._iphlpapi = ctypes.windll.iphlpapi
            except Exception:
                self._iphlpapi = None
        else:
            self._iphlpapi = None
        self._run_fn = run_fn or subprocess.run
        self._volume_reader = volume_reader or _default_volume_reader
        self._network_reader = network_reader or (lambda: _read_win32_network(self._iphlpapi))
        self._media_session_reader = MediaSessionReader() if media_reader is None else None
        self._media_reader = media_reader or self._media_session_reader.read

        self._gpu_missing = False
        self._last_cpu_times: tuple[int, int, int] | None = None
        self._sample_lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        """Return True while background telemetry polling thread is active."""
        with self._lifecycle_lock:
            return self._thread is not None and self._thread.is_alive()

    def _compute_cpu_pct(self) -> float | None:
        current = _read_win32_cpu_times(self._kernel32)
        if current is None:
            return None
        prev = self._last_cpu_times
        self._last_cpu_times = current
        if prev is None:
            return None

        idle_delta = current[0] - prev[0]
        kernel_delta = current[1] - prev[1]
        user_delta = current[2] - prev[2]
        total = kernel_delta + user_delta
        if total <= 0:
            return None
        # On Win32 GetSystemTimes, kernel time includes idle time
        busy = max(0, total - idle_delta)
        pct = min(100.0, max(0.0, (busy * 100.0) / float(total)))
        return round(pct, 1)

    def sample(self) -> dict[str, Any]:
        """Collect one real host telemetry snapshot without fabricated fallback metrics."""
        with self._sample_lock:
            cpu_pct = self._compute_cpu_pct()
            mem = _read_win32_memory(self._kernel32) or {}
            pwr = _read_win32_power_status(self._kernel32) or {}

            gpu: dict[str, Any] = {}
            if not self._gpu_missing:
                gpu_res = _read_nvidia_gpu(self._run_fn)
                if gpu_res is None:
                    self._gpu_missing = True
                else:
                    gpu = gpu_res

            try:
                volume_pct = self._volume_reader()
            except Exception:
                volume_pct = None

            try:
                net_connected, net_type = self._network_reader()
            except Exception:
                net_connected, net_type = False, "Offline"

            try:
                media_meta = self._media_reader()
            except Exception:
                media_meta = None

            return {
                "cpu_pct": cpu_pct,
                "ram_pct": mem.get("ram_pct"),
                "ram_used_gb": mem.get("ram_used_gb"),
                "ram_total_gb": mem.get("ram_total_gb"),
                "gpu_pct": gpu.get("gpu_pct"),
                "vram_used_mb": gpu.get("vram_used_mb"),
                "vram_total_mb": gpu.get("vram_total_mb"),
                "has_battery": pwr.get("has_battery"),
                "battery_pct": pwr.get("battery_pct"),
                "battery_charging": pwr.get("battery_charging"),
                "battery_plugged_in": pwr.get("battery_plugged_in"),
                "battery_seconds_remaining": pwr.get("battery_seconds_remaining"),
                "volume_pct": volume_pct,
                "network_connected": bool(net_connected),
                "network_type": str(net_type),
                "media": media_meta,
            }

    def emit_once(self) -> VictorEvent:
        """Sample metrics once and emit EventType.TELEMETRY_UPDATED immediately."""
        payload = self.sample()
        return self.bus.emit(EventType.TELEMETRY_UPDATED, payload)

    def start(self) -> None:
        """Prime baseline CPU counters and start periodic daemon sampler thread."""
        with self._lifecycle_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            with self._sample_lock:
                self._last_cpu_times = _read_win32_cpu_times(self._kernel32)
            self._thread = threading.Thread(
                target=self._run_loop,
                name="VictorTelemetrySampler",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        """Stop periodic telemetry sampling cleanly."""
        with self._lifecycle_lock:
            self._stop_event.set()
            th = self._thread
            self._thread = None
        if th is not None and th.is_alive() and threading.current_thread() is not th:
            th.join(timeout=1.5)

    def _run_loop(self) -> None:
        # Emit an initial snapshot quickly (memory/battery/volume/GPU ready at start)
        self.emit_once()
        while not self._stop_event.wait(self.interval_s):
            try:
                self.emit_once()
            except Exception as exc:
                logger.warning("[SystemTelemetrySampler] Sample cycle error: %s", exc, exc_info=True)


def _read_local_ip() -> str | None:
    """Resolve local interface IP without sending packets over the network."""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect(("10.255.255.255", 1))
            ip = str(sock.getsockname()[0] or "").strip()
            if ip and not ip.startswith("127."):
                return ip
        finally:
            sock.close()
    except OSError:
        pass
    try:
        host_ip = socket.gethostbyname(socket.gethostname())
        return str(host_ip).strip() or None
    except OSError:
        return None


def sample_host_info_snapshot() -> dict[str, Any]:
    """Read a synchronous one-shot snapshot of CPU, RAM, Battery, Disk, Uptime, Network, IP, and GPU telemetry."""
    kernel32: Any | None = ctypes.windll.kernel32 if sys.platform == "win32" else None
    iphlpapi: Any | None = None
    if sys.platform == "win32":
        try:
            iphlpapi = ctypes.windll.iphlpapi
        except Exception:
            iphlpapi = None

    cpu_pct: float | None = None
    t0 = _read_win32_cpu_times(kernel32)
    if t0 is not None:
        time.sleep(0.08)
        t1 = _read_win32_cpu_times(kernel32)
        if t1 is not None:
            d_idle = max(0, t1[0] - t0[0])
            d_kernel = max(0, t1[1] - t0[1])
            d_user = max(0, t1[2] - t0[2])
            d_total = d_kernel + d_user
            if d_total > 0:
                busy = max(0, d_total - d_idle)
                cpu_pct = round(max(0.0, min(100.0, (busy * 100.0) / float(d_total))), 1)

    mem = _read_win32_memory(kernel32) or {}
    pwr = _read_win32_power_status(kernel32) or {}
    gpu = _read_nvidia_gpu(subprocess.run) or {}

    disk_free_gb: float | None = None
    disk_total_gb: float | None = None
    disk_pct: float | None = None
    try:
        anchor = os.path.splitdrive(sys.executable)[0] + os.sep if sys.platform == "win32" else "/"
        usage = shutil.disk_usage(anchor or os.getcwd())
        if usage.total > 0:
            disk_total_gb = round(usage.total / (1024.0**3), 1)
            disk_free_gb = round(usage.free / (1024.0**3), 1)
            disk_pct = round(((usage.total - usage.free) * 100.0) / float(usage.total), 1)
    except OSError:
        pass

    uptime_seconds: int | None = None
    if kernel32 is not None and hasattr(kernel32, "GetTickCount64"):
        try:
            kernel32.GetTickCount64.restype = ctypes.c_uint64
            uptime_seconds = int(kernel32.GetTickCount64() // 1000)
        except Exception:
            uptime_seconds = None

    net_connected, net_type = _read_win32_network(iphlpapi)
    local_ip = _read_local_ip()

    return {
        "cpu_pct": cpu_pct,
        "ram_pct": mem.get("ram_pct"),
        "ram_used_gb": mem.get("ram_used_gb"),
        "ram_total_gb": mem.get("ram_total_gb"),
        "gpu_pct": gpu.get("gpu_pct"),
        "vram_used_mb": gpu.get("vram_used_mb"),
        "vram_total_mb": gpu.get("vram_total_mb"),
        "has_battery": pwr.get("has_battery"),
        "battery_pct": pwr.get("battery_pct"),
        "battery_charging": pwr.get("battery_charging"),
        "battery_plugged_in": pwr.get("battery_plugged_in"),
        "battery_seconds_remaining": pwr.get("battery_seconds_remaining"),
        "disk_free_gb": disk_free_gb,
        "disk_total_gb": disk_total_gb,
        "disk_pct": disk_pct,
        "uptime_seconds": uptime_seconds,
        "network_connected": bool(net_connected),
        "network_type": str(net_type),
        "local_ip": local_ip,
    }
