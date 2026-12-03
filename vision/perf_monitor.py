"""
vision/perf_monitor.py
Real-time measured performance & hardware resource monitor (CPU, GPU via DXGI+PDH/NVSMI, RAM,
Camera/Render/AI FPS, E2E latency, and adaptive interval load scaler).
"""

from collections import defaultdict, deque
import ctypes
import ctypes.wintypes as wintypes
import os
import subprocess
import sys
import threading
import time
import uuid
from typing import Any, Dict, Optional

import psutil

from vision.models import PerfMetrics


def _detect_dxgi_adapters() -> Dict[str, str]:
    """Maps Windows DXGI LUID hex strings to GPU adapter names."""
    mapping: Dict[str, str] = {}
    if sys.platform != "win32":
        return mapping

    class LUID(ctypes.Structure):
        _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

    class DXGI_ADAPTER_DESC(ctypes.Structure):
        _fields_ = [
            ("Description", ctypes.c_wchar * 128),
            ("VendorId", wintypes.UINT),
            ("DeviceId", wintypes.UINT),
            ("SubSysId", wintypes.UINT),
            ("Revision", wintypes.UINT),
            ("DedicatedVideoMemory", ctypes.c_size_t),
            ("DedicatedSystemMemory", ctypes.c_size_t),
            ("SharedSystemMemory", ctypes.c_size_t),
            ("AdapterLuid", LUID),
        ]

    try:
        dxgi = ctypes.windll.dxgi
        guid = (ctypes.c_ubyte * 16).from_buffer_copy(
            uuid.UUID("{770aae78-f26f-4dba-a829-253c83d1b387}").bytes_le
        )
        fac = ctypes.c_void_p()
        if dxgi.CreateDXGIFactory1(guid, ctypes.byref(fac)) != 0 or not fac.value:
            return mapping
        vt = ctypes.cast(ctypes.cast(fac, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        enum_adapters = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p))(vt[7])
        idx = 0
        while True:
            adp = ctypes.c_void_p()
            if enum_adapters(fac, idx, ctypes.byref(adp)) != 0 or not adp.value:
                break
            avt = ctypes.cast(ctypes.cast(adp, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
            get_desc = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(DXGI_ADAPTER_DESC))(avt[8])
            rel_adp = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(avt[2])
            desc = DXGI_ADAPTER_DESC()
            if get_desc(adp, ctypes.byref(desc)) == 0:
                luid_key = f"0x{desc.AdapterLuid.HighPart & 0xFFFFFFFF:08X}_0x{desc.AdapterLuid.LowPart:08X}".lower()
                mapping[luid_key] = str(desc.Description)
            rel_adp(adp)
            idx += 1
        rel_fac = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vt[2])
        rel_fac(fac)
    except Exception:
        pass
    return mapping


class PerfMonitor:
    """Thread-safe performance monitor & adaptive cadence controller."""

    def __init__(self, sample_interval_sec: float = 1.0):
        self._lock = threading.Lock()
        self._sample_interval = sample_interval_sec
        self._running = False
        self._thread: Optional[threading.Thread] = None

        self._render_ts: deque = deque(maxlen=45)
        self._ai_ts: deque = deque(maxlen=45)
        self._infer_ms_hist: deque = deque(maxlen=30)
        self._e2e_ms_hist: deque = deque(maxlen=30)
        self._stage_ms: Dict[str, float] = {}

        # Adaptive load state (extra frame interval offset: 0, 1, 2)
        self.adaptive_offset: int = 0
        self._high_load_since: Optional[float] = None
        self._low_load_since: Optional[float] = None

        # System & GPU stats
        self._proc = psutil.Process(os.getpid())
        self._ncpu = psutil.cpu_count(logical=True) or 1
        self._cpu_proc_pct = 0.0
        self._cpu_sys_pct = 0.0
        self._ram_mb = 0.0
        self._threads = 0
        self._gpu_util_pct = 0.0
        self._gpu_name = "RTX 5060 / DirectML"

        self._luid_map = _detect_dxgi_adapters()
        if self._luid_map:
            first_name = next(iter(self._luid_map.values()))
            if "RTX" in first_name or "NVIDIA" in first_name:
                self._gpu_name = first_name.replace("NVIDIA GeForce ", "")

        self._pdh = None
        try:
            import win32pdh
            q = win32pdh.OpenQuery()
            c = win32pdh.AddEnglishCounter(q, r"\GPU Engine(*)\Utilization Percentage")
            win32pdh.CollectQueryData(q)
            self._pdh = (win32pdh, q, c)
        except Exception:
            self._pdh = None

    def start(self) -> "PerfMonitor":
        if self._running:
            return self
        self._running = True
        self._thread = threading.Thread(target=self._resource_loop, name="PerfSampler", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def record_render(self, e2e_ms: Optional[float] = None) -> None:
        now = time.perf_counter()
        with self._lock:
            self._render_ts.append(now)
            if e2e_ms is not None and 0.0 <= e2e_ms <= 5000.0:
                self._e2e_ms_hist.append(float(e2e_ms))

    def record_ai_cycle(self, total_ms: float, stage_ms: Dict[str, float], adaptive_enabled: bool = True) -> None:
        now = time.perf_counter()
        with self._lock:
            self._ai_ts.append(now)
            self._infer_ms_hist.append(float(total_ms))
            for k, v in stage_ms.items():
                prev = self._stage_ms.get(k, float(v))
                self._stage_ms[k] = 0.20 * float(v) + 0.80 * prev

            if not adaptive_enabled:
                self.adaptive_offset = 0
                self._high_load_since = None
                self._low_load_since = None
                return

            avg_inf = sum(self._infer_ms_hist) / max(1, len(self._infer_ms_hist))
            if avg_inf > 42.0:
                self._low_load_since = None
                if self._high_load_since is None:
                    self._high_load_since = now
                elif (now - self._high_load_since) >= 3.0 and self.adaptive_offset < 2:
                    self.adaptive_offset += 1
                    self._high_load_since = now
            elif avg_inf < 22.0:
                self._high_load_since = None
                if self._low_load_since is None:
                    self._low_load_since = now
                elif (now - self._low_load_since) >= 5.0 and self.adaptive_offset > 0:
                    self.adaptive_offset -= 1
                    self._low_load_since = now
            else:
                self._high_load_since = None
                self._low_load_since = None

    def _sample_pdh_gpu(self) -> float:
        if self._pdh is None:
            return 0.0
        win32pdh, q, c = self._pdh
        try:
            win32pdh.CollectQueryData(q)
            items = win32pdh.GetFormattedCounterArray(c, win32pdh.PDH_FMT_DOUBLE)
            if not isinstance(items, dict):
                return 0.0
            pid_tag = f"pid_{os.getpid()}_"
            by_adp: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
            for inst, val in items.items():
                if not inst.startswith(pid_tag) or "luid_" not in inst:
                    continue
                parts = inst.split("_")
                try:
                    li = parts.index("luid")
                    luid = f"{parts[li + 1]}_{parts[li + 2]}".lower()
                    eng = inst.split("engtype_")[-1] if "engtype_" in inst else "3D"
                    adp = self._luid_map.get(luid, luid)
                    by_adp[adp][eng] += float(val)
                except Exception:
                    continue
            if not by_adp:
                return 0.0
            # Prefer dedicated NVIDIA RTX engine util if present
            for adp, engs in by_adp.items():
                if "nvidia" in adp.lower() or "rtx" in adp.lower():
                    return max(engs.values())
            return max(max(e.values()) for e in by_adp.values())
        except Exception:
            return 0.0

    def _sample_nvidia_smi(self) -> float:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                text=True,
                timeout=1.5,
            ).strip().splitlines()
            if out:
                return float(out[0].strip())
        except Exception:
            pass
        return 0.0

    def _resource_loop(self) -> None:
        self._proc.cpu_percent(None)
        psutil.cpu_percent(None)
        tick = 0
        while self._running:
            time.sleep(self._sample_interval)
            if not self._running:
                break
            try:
                proc_raw = self._proc.cpu_percent(None)
                sys_cpu = psutil.cpu_percent(None)
                rss = self._proc.memory_info().rss / (1024.0 * 1024.0)
                th = self._proc.num_threads()
                pdh_u = self._sample_pdh_gpu()
                nv_u = self._sample_nvidia_smi() if (tick % 2 == 0) else self._gpu_util_pct
                gpu_u = max(pdh_u, nv_u) if pdh_u > 0.0 else nv_u

                with self._lock:
                    self._cpu_proc_pct = proc_raw / self._ncpu
                    self._cpu_sys_pct = sys_cpu
                    self._ram_mb = rss
                    self._threads = th
                    self._gpu_util_pct = gpu_u
            except Exception:
                pass
            tick += 1

    def _fps_from_deque(self, dq: deque) -> float:
        if len(dq) < 2:
            return 0.0
        if (time.perf_counter() - dq[-1]) > 1.5:
            return 0.0
        dt = dq[-1] - dq[0]
        return (len(dq) - 1) / dt if dt > 1e-4 else 0.0

    def get_metrics(self, camera_fps: float, det_resolution: int, preset_name: str) -> PerfMetrics:
        with self._lock:
            avg_inf = sum(self._infer_ms_hist) / len(self._infer_ms_hist) if self._infer_ms_hist else 0.0
            e2e = sum(self._e2e_ms_hist) / len(self._e2e_ms_hist) if self._e2e_ms_hist else 0.0
            return PerfMetrics(
                camera_fps=round(camera_fps, 1),
                render_fps=round(self._fps_from_deque(self._render_ts), 1),
                ai_fps=round(self._fps_from_deque(self._ai_ts), 1),
                avg_infer_ms=round(avg_inf, 1),
                e2e_latency_ms=round(e2e, 1),
                stage_ms_dict={k: round(v, 2) for k, v in self._stage_ms.items()},
                cpu_proc_pct=round(self._cpu_proc_pct, 1),
                cpu_sys_pct=round(self._cpu_sys_pct, 1),
                gpu_util_pct=round(self._gpu_util_pct, 1),
                gpu_name=self._gpu_name,
                ram_mb=round(self._ram_mb, 0),
                threads=self._threads,
                det_resolution=int(det_resolution),
                preset_name=preset_name.capitalize(),
            )
