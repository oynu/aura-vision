"""
bench_live.py
Real-time end-to-end performance & resource benchmark for AURA Vision (vision.ui.main_window).

Measures:
  - Startup & background AI load duration (ai_initialized readiness)
  - Per-stage AI latencies (face, body, hand, objects, custom CLIP, ROI, gestures)
  - Camera unique capture FPS, Render/Paint FPS, Unique Painted FPS, AI inference FPS
  - UI thread slot time, QPainter paintEvent time, 16ms UI timer jitter & stalls (>50ms, >150ms)
  - End-to-end capture-to-paint latency (mean, p50, p95, max)
  - CPU, RAM (RSS/peak), threads, NVIDIA GPU (nvidia-smi), and per-adapter Windows PDH GPU
    utilization mapped via DXGI Adapter LUIDs (RTX 5060 vs Intel Arc 140T)
  - Actual runtime ONNX Runtime ExecutionProvider used by every GPU model

Usage:
  python bench_live.py --live --seconds 60 --out reports/after_live_60s.json
  python bench_live.py --clip data/recordings/eval_synthetic_60s.mp4 --pace --seconds 30
"""

import argparse
import ctypes
import ctypes.wintypes as wintypes
import functools
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


# =============================================================================
# DXGI LUID -> ADAPTER NAME MAPPING (Distinguishes RTX 5060 vs Intel Arc)
# =============================================================================
def get_dxgi_luid_map() -> Dict[str, Dict[str, Any]]:
    """Enumerates DXGI adapters to map Windows PDH GPU LUIDs to adapter names."""
    mapping: Dict[str, Dict[str, Any]] = {}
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
        vtable = ctypes.cast(ctypes.cast(fac, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        enum_adapters = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p))(vtable[7])

        idx = 0
        while True:
            adp = ctypes.c_void_p()
            if enum_adapters(fac, idx, ctypes.byref(adp)) != 0 or not adp.value:
                break
            avt = ctypes.cast(ctypes.cast(adp, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
            get_desc = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(DXGI_ADAPTER_DESC))(avt[8])
            release_adp = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(avt[2])
            desc = DXGI_ADAPTER_DESC()
            if get_desc(adp, ctypes.byref(desc)) == 0:
                luid_key = f"0x{desc.AdapterLuid.HighPart & 0xFFFFFFFF:08X}_0x{desc.AdapterLuid.LowPart:08X}"
                mapping[luid_key] = {
                    "index": idx,
                    "name": desc.Description,
                    "vram_mb": round(desc.DedicatedVideoMemory / (1024 * 1024), 1),
                    "vendor_id": hex(desc.VendorId),
                }
            release_adp(adp)
            idx += 1

        release_fac = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vtable[2])
        release_fac(fac)
    except Exception as exc:
        print(f"[BENCH WARN] DXGI enumeration failed: {exc}")
    return mapping


# =============================================================================
# SYSTEM & GPU RESOURCE SAMPLER
# =============================================================================
class ResourceMonitor(threading.Thread):
    def __init__(self, luid_map: Dict[str, Dict[str, Any]], interval: float = 0.5):
        super().__init__(daemon=True)
        self.luid_map = {k.lower(): v for k, v in luid_map.items()}
        self.interval = interval
        self.stop_evt = threading.Event()
        self.proc = psutil.Process(os.getpid())
        self.ncpu = psutil.cpu_count(logical=True) or 1
        self.recording = False
        self.samples: List[dict] = []

        self.pdh = None
        try:
            import win32pdh
            q = win32pdh.OpenQuery()
            c = win32pdh.AddEnglishCounter(q, r"\GPU Engine(*)\Utilization Percentage")
            win32pdh.CollectQueryData(q)
            self.pdh = (win32pdh, q, c)
        except Exception as exc:
            print(f"[BENCH WARN] PDH GPU counter init failed: {exc}")

    def _sample_pdh_gpu(self) -> Dict[str, Any]:
        if self.pdh is None:
            return {}
        win32pdh, q, c = self.pdh
        try:
            win32pdh.CollectQueryData(q)
            items = win32pdh.GetFormattedCounterArray(c, win32pdh.PDH_FMT_DOUBLE)
            if not isinstance(items, dict):
                return {}
        except Exception:
            return {}

        pid_prefix = f"pid_{os.getpid()}_"
        pid_by_adapter: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for inst, val in items.items():
            if "luid_" not in inst or not inst.startswith(pid_prefix):
                continue
            parts = inst.split("_")
            try:
                li = parts.index("luid")
                luid_str = f"{parts[li + 1]}_{parts[li + 2]}".lower()
                eng = inst.split("engtype_")[-1] if "engtype_" in inst else "3D"
            except Exception:
                continue
            adp_name = self.luid_map.get(luid_str, {}).get("name", luid_str)
            pid_by_adapter[adp_name][eng] += float(val)

        return {
            "pid_gpu_by_adapter": {
                adp: {eng: round(v, 2) for eng, v in engs.items()}
                for adp, engs in pid_by_adapter.items()
            },
            "pid_gpu_peak_engine": {
                adp: round(max(engs.values()), 2)
                for adp, engs in pid_by_adapter.items()
                if engs
            },
        }

    def _sample_nvidia(self) -> Dict[str, Any]:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total",
                 "--format=csv,noheader,nounits"],
                text=True, timeout=2
            ).strip().splitlines()
            gpu_u, mem_u, mem_used, mem_tot = [float(x.strip()) for x in out[0].split(",")]
            apps = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                text=True, timeout=2
            ).splitlines()
            ours = any(a.strip() == str(os.getpid()) for a in apps if a.strip())
            return {
                "nv_gpu_util_pct": gpu_u,
                "nv_mem_util_pct": mem_u,
                "nv_vram_used_mb": mem_used,
                "nv_vram_total_mb": mem_tot,
                "nv_compute_active_for_pid": ours,
            }
        except Exception:
            return {}

    def run(self):
        self.proc.cpu_percent(None)
        psutil.cpu_percent(None)
        tick = 0
        while not self.stop_evt.wait(self.interval):
            cpu_proc_raw = self.proc.cpu_percent(None)
            sys_cpu = psutil.cpu_percent(None)
            mem_rss = self.proc.memory_info().rss / (1024 * 1024)
            threads = self.proc.num_threads()
            gpu_pdh = self._sample_pdh_gpu()
            if self.recording:
                rec = {
                    "t": time.time(),
                    "proc_cpu_pct_machine": round(cpu_proc_raw / self.ncpu, 2),
                    "proc_cpu_pct_cores": round(cpu_proc_raw, 1),
                    "sys_cpu_pct": round(sys_cpu, 2),
                    "rss_mb": round(mem_rss, 1),
                    "threads": threads,
                }
                rec.update(gpu_pdh)
                if tick % 2 == 0:
                    rec.update(self._sample_nvidia())
                self.samples.append(rec)
            tick += 1

    def stop(self):
        self.stop_evt.set()


# =============================================================================
# PIPELINE & UI TELEMETRY COLLECTOR
# =============================================================================
class TelemetryCollector:
    def __init__(self):
        self.lock = threading.Lock()
        self.recording = False
        self.t_start: Optional[float] = None
        self.t_end: Optional[float] = None

        self.captured_count: int = 0
        self.ai_cycle_ms: List[float] = []
        self.stage_timings: Dict[str, List[float]] = defaultdict(list)

        self.ui_refresh_ms: List[float] = []
        self.paint_times_ms: List[float] = []
        self.e2e_latencies_ms: List[float] = []
        self.painted_timestamps: List[float] = []
        self.unique_painted_seqs: set = set()
        self.ui_timer_jitters_ms: List[float] = []
        self.ui_timer_last_t: Optional[float] = None

    def start_window(self):
        with self.lock:
            self.captured_count = 0
            self.ai_cycle_ms.clear()
            self.stage_timings.clear()
            self.ui_refresh_ms.clear()
            self.paint_times_ms.clear()
            self.e2e_latencies_ms.clear()
            self.painted_timestamps.clear()
            self.unique_painted_seqs.clear()
            self.ui_timer_jitters_ms.clear()
            self.ui_timer_last_t = None
            self.t_start = time.time()
            self.recording = True

    def stop_window(self):
        with self.lock:
            self.recording = False
            self.t_end = time.time()

    def record_stage(self, name: str, ms: float):
        if self.recording:
            with self.lock:
                self.stage_timings[name].append(ms)


COL = TelemetryCollector()


def wrap_stage(cls, method_name: str, label: str):
    orig = getattr(cls, method_name)

    @functools.wraps(orig)
    def wrapped(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig(*args, **kwargs)
        finally:
            dt = (time.perf_counter() - t0) * 1000.0
            COL.record_stage(label, dt)

    setattr(cls, method_name, wrapped)


def install_benchmarks():
    import actions
    actions.execute_action = lambda name: (True, f"[BENCH] '{name}' suppressed")

    from vision.face_tracker import FaceTracker
    from vision.body_tracker import BodyTracker
    from vision.hand_tracker import HandTracker
    from vision.object_detector import ObjectDetector
    from vision.object_learner import CustomObjectLearner
    from vision.roi_tracker import RobustROITracker
    from vision.gesture_engine import GestureEngine
    from vision.perf_monitor import PerfMonitor
    from vision.ui.video_canvas import CameraWorkspaceCanvas

    wrap_stage(FaceTracker, "process", "face")
    wrap_stage(BodyTracker, "process", "body")
    wrap_stage(HandTracker, "process", "hand")
    wrap_stage(ObjectDetector, "detect_and_track", "objects")
    wrap_stage(CustomObjectLearner, "recognize_in_frame", "custom_objects")
    wrap_stage(RobustROITracker, "update", "roi")
    wrap_stage(GestureEngine, "process", "gestures")

    orig_ai = PerfMonitor.record_ai_cycle

    @functools.wraps(orig_ai)
    def tracked_ai(self, total_ms: float, stage_ms: Dict[str, float], *args, **kwargs):
        if COL.recording:
            with COL.lock:
                COL.ai_cycle_ms.append(float(total_ms))
        return orig_ai(self, total_ms, stage_ms, *args, **kwargs)

    PerfMonitor.record_ai_cycle = tracked_ai

    orig_refresh = CameraWorkspaceCanvas.refresh_from_pipeline

    @functools.wraps(orig_refresh)
    def tracked_refresh(self):
        t0 = time.perf_counter()
        seq_id, cap_ts, _, _ = self.pipeline.camera.get_latest()
        res = orig_refresh(self)
        dt = (time.perf_counter() - t0) * 1000.0
        self._bench_last_seq = seq_id
        self._bench_cap_ts = cap_ts
        if COL.recording:
            with COL.lock:
                COL.ui_refresh_ms.append(dt)
        return res

    CameraWorkspaceCanvas.refresh_from_pipeline = tracked_refresh

    orig_paint = CameraWorkspaceCanvas.paintEvent

    @functools.wraps(orig_paint)
    def tracked_paint(self, event):
        t0 = time.perf_counter()
        try:
            return orig_paint(self, event)
        finally:
            dt = (time.perf_counter() - t0) * 1000.0
            if COL.recording:
                now_wall = time.time()
                now_pc = time.perf_counter()
                seq = getattr(self, "_bench_last_seq", -1)
                cap_ts = getattr(self, "_bench_cap_ts", 0.0)
                with COL.lock:
                    COL.paint_times_ms.append(dt)
                    COL.painted_timestamps.append(now_wall)
                    if seq >= 0 and seq not in COL.unique_painted_seqs:
                        COL.unique_painted_seqs.add(seq)
                        if cap_ts > 0:
                            COL.e2e_latencies_ms.append(max(0.0, (now_pc - cap_ts) * 1000.0))

    CameraWorkspaceCanvas.paintEvent = tracked_paint


def summarize_list(vals: List[float], duration_s: float = 0.0) -> Dict[str, Any]:
    if not vals:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    s = sorted(vals)
    n = len(s)
    res = {
        "count": n,
        "mean": round(statistics.fmean(s), 3),
        "p50": round(s[int(0.50 * (n - 1))], 3),
        "p95": round(s[int(0.95 * (n - 1))], 3),
        "max": round(s[-1], 3),
    }
    if duration_s > 0:
        res["calls_per_sec"] = round(n / duration_s, 2)
    return res


def inspect_model_devices(pipeline) -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    try:
        od = pipeline.object_detector
        sess_map = getattr(od, "_sessions", {}) or {}
        provs = {}
        for (mpath, _gpu), bundle in sess_map.items():
            s = bundle.get("sess") if isinstance(bundle, dict) else None
            provs[Path(mpath).name] = s.get_providers() if s and hasattr(s, "get_providers") else "unknown"
        info["yolo_onnx"] = {
            "sessions": provs,
            "resolution": pipeline.settings.get("performance", "detection_resolution", default=384),
        }
    except Exception as exc:
        info["yolo_onnx"] = {"error": str(exc)}

    try:
        ol = pipeline.object_learner
        sess = getattr(ol, "_sess", None)
        info["clip_vitb32_onnx"] = {
            "providers": sess.get_providers() if sess and hasattr(sess, "get_providers") else "unavailable",
            "embed_dim": getattr(ol, "_embed_dim", 0),
            "learned_classes": len(getattr(ol, "class_labels", [])),
        }
    except Exception as exc:
        info["clip_vitb32_onnx"] = {"error": str(exc)}

    info["mediapipe_tasks"] = {
        "face_available": bool(getattr(pipeline.face_tracker, "is_available", False)),
        "body_available": bool(getattr(pipeline.body_tracker, "is_available", False)),
        "hand_available": bool(getattr(pipeline.hand_tracker, "is_available", False)),
    }
    return info


def build_report(args, startup_s: float, ai_init_s: float, model_devices: dict, res_samples: List[dict]) -> dict:
    dur = max(0.001, (COL.t_end or time.time()) - (COL.t_start or time.time()))
    n_paint = len(COL.painted_timestamps)
    n_unique_paint = len(COL.unique_painted_seqs)
    n_cap = COL.captured_count
    n_ai = len(COL.ai_cycle_ms)

    stages = {k: summarize_list(v, dur) for k, v in sorted(COL.stage_timings.items())}

    cpu_proc = [s["proc_cpu_pct_machine"] for s in res_samples]
    cpu_sys = [s["sys_cpu_pct"] for s in res_samples]
    rss_vals = [s["rss_mb"] for s in res_samples]
    thr_vals = [s["threads"] for s in res_samples]
    nv_util = [s["nv_gpu_util_pct"] for s in res_samples if "nv_gpu_util_pct" in s]
    nv_vram = [s["nv_vram_used_mb"] for s in res_samples if "nv_vram_used_mb" in s]

    pdh_by_adp: Dict[str, List[float]] = defaultdict(list)
    for s in res_samples:
        for adp, val in s.get("pid_gpu_peak_engine", {}).items():
            pdh_by_adp[adp].append(val)

    return {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": "live_webcam" if args.live else str(args.clip),
            "duration_s": round(dur, 2),
            "startup_to_first_frame_s": round(startup_s, 3),
            "ai_initialized_s": round(ai_init_s, 3),
            "drawer_open": bool(args.open_drawer),
        },
        "throughput_and_latency": {
            "camera_fps": round(n_cap / dur, 2),
            "ai_fps": round(n_ai / dur, 2),
            "paint_fps": round(n_paint / dur, 2),
            "unique_painted_fps": round(n_unique_paint / dur, 2),
            "ai_cycle_ms": summarize_list(COL.ai_cycle_ms, dur),
            "end_to_end_capture_to_paint_ms": summarize_list(COL.e2e_latencies_ms, dur),
        },
        "stage_timings_ms": stages,
        "ui_thread": {
            "refresh_slot_ms": summarize_list(COL.ui_refresh_ms, dur),
            "canvas_paint_event_ms": summarize_list(COL.paint_times_ms, dur),
            "timer_16ms_jitter_ms": summarize_list(COL.ui_timer_jitters_ms, dur),
            "timer_stalls_over_50ms": sum(1 for j in COL.ui_timer_jitters_ms if j > 50.0),
            "timer_stalls_over_150ms": sum(1 for j in COL.ui_timer_jitters_ms if j > 150.0),
        },
        "resources": {
            "proc_cpu_pct_of_machine": summarize_list(cpu_proc),
            "sys_cpu_pct": summarize_list(cpu_sys),
            "rss_mb": summarize_list(rss_vals),
            "threads": summarize_list(thr_vals),
            "nvidia_smi_gpu_util_pct": summarize_list(nv_util),
            "nvidia_smi_vram_mb": summarize_list(nv_vram),
            "pdh_pid_gpu_by_adapter": {adp: summarize_list(vs) for adp, vs in pdh_by_adp.items()},
        },
        "model_devices": model_devices,
    }


def print_summary(report: dict):
    tl = report["throughput_and_latency"]
    ui = report["ui_thread"]
    res = report["resources"]
    print("\n" + "=" * 78)
    print("  AURA VISION — POST-REWRITE LIVE BENCHMARK REPORT")
    print("=" * 78)
    print(f"  Source: {report['meta']['source']} | Window: {report['meta']['duration_s']}s | AI init: {report['meta']['ai_initialized_s']}s")
    print(f"  Camera FPS:  {tl['camera_fps']} | AI FPS: {tl['ai_fps']} | Render Paint FPS: {tl['paint_fps']} (Unique: {tl['unique_painted_fps']})")
    print(f"  AI Cycle ms: mean={tl['ai_cycle_ms']['mean']}  p95={tl['ai_cycle_ms']['p95']}  max={tl['ai_cycle_ms']['max']}")
    e2e = tl["end_to_end_capture_to_paint_ms"]
    print(f"  Capture->Paint E2E ms: mean={e2e['mean']}  p50={e2e['p50']}  p95={e2e['p95']}  max={e2e['max']}")
    print(f"  UI Refresh ms: mean={ui['refresh_slot_ms']['mean']} | Paint ms: mean={ui['canvas_paint_event_ms']['mean']}")
    print(f"  UI 16ms Jitter: mean={ui['timer_16ms_jitter_ms']['mean']}  p95={ui['timer_16ms_jitter_ms']['p95']}  max={ui['timer_16ms_jitter_ms']['max']}  (stalls>50ms={ui['timer_stalls_over_50ms']}, >150ms={ui['timer_stalls_over_150ms']})")
    print("\n  -- AI Stages --")
    for k, v in report["stage_timings_ms"].items():
        print(f"  {k:<16} mean={v['mean']:6.2f} ms  p95={v['p95']:6.2f} ms  max={v['max']:6.2f} ms ({v.get('calls_per_sec', 0)}/s)")
    print("\n  -- Resources --")
    print(f"  Sys CPU: mean={res['sys_cpu_pct']['mean']}% | Proc CPU: mean={res['proc_cpu_pct_of_machine']['mean']}%")
    print(f"  RAM RSS: mean={res['rss_mb']['mean']} MB  max={res['rss_mb']['max']} MB | Threads: {res['threads']['mean']}")
    for adp, st in res["pdh_pid_gpu_by_adapter"].items():
        print(f"  PDH GPU ({adp}): mean={st['mean']}%  p95={st['p95']}%  max={st['max']}%")
    print("=" * 78)


def main():
    parser = argparse.ArgumentParser(description="Benchmark AURA Vision real Qt pipeline")
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--live", action="store_true", help="Benchmark with live webcam")
    src.add_argument("--clip", type=str, default=None, help="Benchmark with recorded video clip")
    parser.add_argument("--pace", action="store_true", help="Pace clip frames (no-op compatibility flag)")
    parser.add_argument("--seconds", type=float, default=60.0, help="Steady-state duration (s)")
    parser.add_argument("--warmup", type=float, default=2.0, help="Warmup after AI init (s)")
    parser.add_argument("--open-drawer", action="store_true", help="Keep right inspector open during benchmark")
    parser.add_argument("--out", type=str, default="reports/after_live_60s.json", help="Output JSON file")
    args = parser.parse_args()
    if not args.clip:
        args.live = True

    luid_map = get_dxgi_luid_map()
    install_benchmarks()

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    import qt_ui
    from vision.ui.theme import APP_QSS

    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(APP_QSS)
    t_launch = time.time()
    win = qt_ui.PalantirMainWindow(
        camera_index=0,
        replay_clip=None if args.live else args.clip,
    )
    if args.open_drawer and not win._inspector_open:
        win.toggle_inspector()
    win.show()

    res_mon = ResourceMonitor(luid_map=luid_map, interval=0.5)
    res_mon.start()

    state = {
        "first_frame_s": None,
        "ai_ready_time": None,
        "ai_ready_s": None,
        "measuring": False,
        "seq_start": 0,
        "model_devices": {},
    }

    def on_ui_tick():
        now = time.perf_counter()
        if COL.recording and COL.ui_timer_last_t is not None:
            dt_ms = (now - COL.ui_timer_last_t) * 1000.0
            COL.ui_timer_jitters_ms.append(max(0.0, dt_ms - 16.0))
        COL.ui_timer_last_t = now

    ui_timer = QTimer()
    ui_timer.timeout.connect(on_ui_tick)
    ui_timer.start(16)

    def coordinator():
        now = time.time()
        if state["first_frame_s"] is None:
            seq, _, _, _ = win.pipeline.camera.get_latest()
            if seq > 0:
                state["first_frame_s"] = now - t_launch

        if not state["ai_ready_time"]:
            if win.pipeline.ai_initialized:
                state["ai_ready_time"] = now
                state["ai_ready_s"] = now - t_launch
                print(f"[BENCH] AI initialized in {state['ai_ready_s']:.2f}s. Waiting {args.warmup:.1f}s warmup...")
            elif now - t_launch > 60.0:
                print("[BENCH ERROR] AI failed to initialize within 60s!")
                win.close()
                app.quit()
            return

        if not state["measuring"]:
            if now - state["ai_ready_time"] >= args.warmup:
                state["measuring"] = True
                state["seq_start"] = win.pipeline.camera.get_latest()[0]
                print(f"[BENCH] Starting {args.seconds:.0f}s steady-state measurement...")
                COL.start_window()
                res_mon.recording = True
            return

        elapsed = now - (COL.t_start or now)
        cur_cap = max(0, win.pipeline.camera.get_latest()[0] - state["seq_start"])
        if int(elapsed) > 0 and int(elapsed) % 15 == 0 and (elapsed - int(elapsed)) < 0.15:
            print(f"[BENCH] {elapsed:.0f}/{args.seconds:.0f}s | cap={cur_cap} | paint={len(COL.painted_timestamps)} | ai={len(COL.ai_cycle_ms)}")

        if elapsed >= args.seconds:
            res_mon.recording = False
            COL.captured_count = cur_cap
            COL.stop_window()
            state["model_devices"] = inspect_model_devices(win.pipeline)
            coord_timer.stop()
            ui_timer.stop()
            res_mon.stop()
            win.close()
            app.quit()

    coord_timer = QTimer()
    coord_timer.timeout.connect(coordinator)
    coord_timer.start(100)

    app.exec()

    if not state["model_devices"] and win.pipeline.ai_initialized:
        state["model_devices"] = inspect_model_devices(win.pipeline)

    report = build_report(
        args,
        startup_s=state["first_frame_s"] or 0.0,
        ai_init_s=state["ai_ready_s"] or 0.0,
        model_devices=state["model_devices"],
        res_samples=res_mon.samples,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[BENCH] Saved JSON report to {out_path.resolve()}")
    print_summary(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
