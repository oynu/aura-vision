"""
tools/perf_harness.py
External, non-invasive performance + prediction harness for main.py.

It runs the REAL application loop (main.main()) on a recorded clip (or the live
webcam) and instruments it from the outside by wrapping module methods at
runtime. No application file is modified, so the numbers describe exactly the
code that ships.

What it measures
- End-to-end latency: time from "frame available" (camera grab, or the moment a
  paced replay frame would have arrived from a 30 FPS camera) to cv2.imshow().
- Displayed FPS (unique source frames shown per second) vs. loop rate.
- Per-stage main-thread time per frame (top level, non-overlapping) plus nested
  sub-stages (CLIP, memory re-ID, ...), and "other" (unattributed glue code).
- Background worker inference (YOLO objects, weapons, InsightFace, CLIP in
  workers): calls/s and latency.
- Resources: process CPU, RAM (RSS), threads, NVIDIA GPU (nvidia-smi) and
  per-adapter GPU engine utilisation for this process (Windows PDH counters).
- Per-frame module outputs (hands, gestures, faces, objects, expressions,
  actions) for the evaluation harness (tools/eval_harness.py).

Safety: OS actions triggered by gesture commands are stubbed (never executed).

Usage
  python tools/perf_harness.py --clip data/recordings/eval_synthetic_60s.mp4 --scenario default --out reports/baseline
  python tools/perf_harness.py --clip <clip.mp4> --scenario all --out reports/baseline
  python tools/perf_harness.py --live --seconds 60 --scenario default --out reports/baseline_live
Scenarios
  default : modules as the app starts (objects, faces, hands, gestures).
  all     : additionally toggles expressions (e), actions (b), attributes (a),
            posture/alert (s) via injected key presses.
"""

import argparse
import functools
import json
import os
import platform
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import psutil  # noqa: E402

SCENARIO_KEYS = {
    "default": [],
    "all": ["e", "b", "a", "s"],
}

# Top-level stage display order for reports
STAGE_ORDER = [
    "capture", "idle_wait", "hands.detect", "hands.draw", "gestures",
    "faces.main", "objects.main", "expression", "actions", "posture",
    "attributes", "dedup", "overlay", "display", "other",
]


# =============================================================================
# RECORDER
# =============================================================================
class Recorder:
    def __init__(self):
        self.lock = threading.Lock()
        self.tls = threading.local()
        self.main_ident = threading.main_thread().ident
        self.frames = []
        self.cur = None
        self.worker = defaultdict(list)       # stage -> [(wall_end, ms)]
        self.realtime = True
        self.injected = []                     # [(display_index, key_char)]
        self.displayed = 0
        self.max_seconds = None
        self.t_launch = time.time()
        self.t_first_display = None
        self.last_cam_ts = None
        self.dropped_source_frames = 0

    # ---- frame lifecycle (main thread only) ----
    def begin_frame(self):
        if self.cur is not None:
            self._close(displayed=False)
        self.cur = {
            "t_begin": time.time(),
            "stages": defaultdict(float),
            "nested": defaultdict(float),
            "pred": {"hands": [], "commands": [], "faces": [], "objects": [],
                     "expressions": [], "actions": []},
        }

    def on_capture(self, avail_ts, unique=True, skipped=0, src_index=None):
        if self.cur is None:
            return
        self.cur["avail_ts"] = avail_ts
        self.cur["unique"] = bool(unique)
        self.cur["skipped"] = int(skipped)
        self.cur["src_index"] = src_index
        self.dropped_source_frames += int(skipped)

    def on_display(self):
        if self.cur is None:
            return
        now = time.time()
        self.cur["display_ts"] = now
        if self.t_first_display is None:
            self.t_first_display = now

    def end_frame(self):
        if self.cur is not None:
            self._close(displayed="display_ts" in self.cur)

    def _close(self, displayed):
        f = self.cur
        self.cur = None
        f["t_end"] = time.time()
        f["total_ms"] = (f["t_end"] - f["t_begin"]) * 1000.0
        f["displayed"] = displayed
        if displayed and "avail_ts" in f:
            f["latency_ms"] = (f["display_ts"] - f["avail_ts"]) * 1000.0
        top = sum(f["stages"].values())
        f["stages"]["other"] = max(0.0, f["total_ms"] - top)
        f["stages"] = dict(f["stages"])
        f["nested"] = dict(f["nested"])
        self.frames.append(f)
        if displayed:
            self.displayed += 1

    # ---- timing ----
    def record(self, stage, ms, depth):
        if threading.get_ident() == self.main_ident:
            if self.cur is not None:
                bucket = self.cur["stages"] if depth == 0 else self.cur["nested"]
                bucket[stage] += ms
        else:
            with self.lock:
                self.worker[stage].append((time.time(), ms))

    def stack(self):
        st = getattr(self.tls, "stack", None)
        if st is None:
            st = self.tls.stack = []
        return st


REC = Recorder()


def wrap(owner, name, stage, on_result=None):
    """Replace owner.name with a timed wrapper. `stage` may be a str or a callable(self)->str."""
    orig = getattr(owner, name)

    @functools.wraps(orig)
    def wrapper(*args, **kwargs):
        st = REC.stack()
        depth = len(st)
        stg = stage(args[0]) if callable(stage) else stage
        st.append(stg)
        t0 = time.perf_counter()
        try:
            result = orig(*args, **kwargs)
        finally:
            ms = (time.perf_counter() - t0) * 1000.0
            st.pop()
            REC.record(stg, ms, depth)
        if on_result is not None and threading.get_ident() == REC.main_ident and REC.cur is not None:
            try:
                on_result(args, result)
            except Exception as exc:  # predictions must never break the app
                print(f"[HARNESS WARN] prediction capture failed for {stg}: {exc}")
        return result

    setattr(owner, name, wrapper)
    return orig


# =============================================================================
# RESOURCE SAMPLER
# =============================================================================
class ResourceSampler(threading.Thread):
    def __init__(self, interval=1.0):
        super().__init__(daemon=True)
        self.interval = interval
        self.samples = []
        self.stop_evt = threading.Event()
        self.proc = psutil.Process(os.getpid())
        self.ncpu = psutil.cpu_count(logical=True) or 1
        self.pdh = None
        try:
            import win32pdh
            q = win32pdh.OpenQuery()
            c = win32pdh.AddEnglishCounter(q, r"\GPU Engine(*)\Utilization Percentage")
            win32pdh.CollectQueryData(q)
            self.pdh = (win32pdh, q, c)
        except Exception as exc:
            print(f"[HARNESS] GPU engine counters unavailable: {exc}")

    def _gpu_engines(self):
        if self.pdh is None:
            return {}
        win32pdh, q, c = self.pdh
        try:
            win32pdh.CollectQueryData(q)
            _, items = win32pdh.GetFormattedCounterArray(c, win32pdh.PDH_FMT_DOUBLE)
        except Exception:
            return {}
        tag = f"pid_{os.getpid()}_"
        per_luid = defaultdict(lambda: defaultdict(float))
        for inst, val in items.items():
            if not inst.startswith(tag):
                continue
            parts = inst.split("_")
            try:
                luid = "_".join(parts[parts.index("luid") + 1: parts.index("luid") + 3])
                eng = inst.split("engtype_")[-1]
            except ValueError:
                continue
            per_luid[luid][eng] += val
        return {luid: round(max(engs.values()), 1) for luid, engs in per_luid.items()}

    def _nvidia(self):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2).stdout.strip().splitlines()
            util, mem = [float(x) for x in out[0].split(",")]
            apps = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2).stdout
            ours = any(line.split(",")[0].strip() == str(os.getpid()) for line in apps.splitlines() if line.strip())
            return {"nv_util": util, "nv_mem_mb": mem, "nv_used_by_app": ours}
        except Exception:
            return {}

    def run(self):
        self.proc.cpu_percent(None)
        psutil.cpu_percent(None)
        tick = 0
        while not self.stop_evt.wait(self.interval):
            s = {
                "t": time.time(),
                "proc_cpu_pct_of_machine": self.proc.cpu_percent(None) / self.ncpu,
                "sys_cpu_pct": psutil.cpu_percent(None),
                "rss_mb": self.proc.memory_info().rss / 1e6,
                "threads": self.proc.num_threads(),
                "gpu_engines_by_luid": self._gpu_engines(),
            }
            if tick % 2 == 0:
                s.update(self._nvidia())
            self.samples.append(s)
            tick += 1

    def stop(self):
        self.stop_evt.set()


# =============================================================================
# INSTRUMENTATION
# =============================================================================
def install_instrumentation(source_is_file: bool):
    import actions
    executed = []

    def _stub(action_name):
        executed.append(action_name)
        return True, f"[HARNESS] '{action_name}' suppressed"

    actions.execute_action = _stub
    actions.get_foreground_window_info = lambda: (None, "Harness")

    # ---- capture ----
    RealVC = cv2.VideoCapture

    class PacedVideoCapture:
        """Emulates a live camera from a file: frames 'arrive' at the clip FPS,
        reads block until the next frame arrives, stale frames are dropped."""

        def __init__(self, *args, **kwargs):
            self._cap = RealVC(*args, **kwargs)
            self._is_file = bool(args) and isinstance(args[0], str)
            self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
            self._t0 = None
            self._idx = -1

        def read(self):
            if not self._is_file or threading.get_ident() != REC.main_ident:
                return self._cap.read()
            REC.begin_frame()
            if not REC.realtime:
                t0 = time.perf_counter()
                ret, frame = self._cap.read()
                self._idx += 1
                REC.record("capture", (time.perf_counter() - t0) * 1000.0, 0)
                REC.on_capture(time.time(), True, 0, self._idx)
                return ret, frame
            now = time.time()
            if self._t0 is None:
                self._t0 = now
            target = int((now - self._t0) * self._fps)
            if target <= self._idx:
                target = self._idx + 1
                wait = self._t0 + target / self._fps - time.time()
                if wait > 0:
                    tw = time.perf_counter()
                    time.sleep(wait)
                    REC.record("idle_wait", (time.perf_counter() - tw) * 1000.0, 0)
            skipped = target - self._idx - 1
            t0 = time.perf_counter()
            for _ in range(skipped):
                self._cap.grab()
            ret, frame = self._cap.read()
            REC.record("capture", (time.perf_counter() - t0) * 1000.0, 0)
            self._idx = target
            REC.on_capture(self._t0 + target / self._fps, True, skipped, target)
            return ret, frame

        def __getattr__(self, item):
            return getattr(self._cap, item)

    cv2.VideoCapture = PacedVideoCapture

    import camera_stream
    orig_tc_read = camera_stream.ThreadedCapture.read

    def tc_read(self):
        REC.begin_frame()
        t0 = time.perf_counter()
        ret, frame = orig_tc_read(self)
        REC.record("capture", (time.perf_counter() - t0) * 1000.0, 0)
        ts = self.new_frame_time
        unique = ts != REC.last_cam_ts
        REC.last_cam_ts = ts
        REC.on_capture(ts, unique, 0, None)
        return ret, frame

    camera_stream.ThreadedCapture.read = tc_read

    # ---- display / UI ----
    real_imshow, real_waitkey = cv2.imshow, cv2.waitKey

    def imshow(*a, **k):
        t0 = time.perf_counter()
        r = real_imshow(*a, **k)
        REC.record("display", (time.perf_counter() - t0) * 1000.0, 0)
        REC.on_display()
        return r

    def waitkey(*a, **k):
        t0 = time.perf_counter()
        r = real_waitkey(*a, **k)
        REC.record("display", (time.perf_counter() - t0) * 1000.0, 0)
        REC.end_frame()
        for i, (idx, ch) in enumerate(REC.injected):
            if REC.displayed >= idx:
                REC.injected.pop(i)
                print(f"[HARNESS] Injected key '{ch}' at displayed frame {REC.displayed}")
                return ord(ch)
        if REC.max_seconds and REC.t_first_display and time.time() - REC.t_first_display > REC.max_seconds:
            return ord("q")
        return r

    cv2.imshow, cv2.waitKey = imshow, waitkey

    # ---- models & pipeline stages ----
    import hand_skeleton, gestures, face_recognition_mod, detection_mode, teach_manager
    import memory_store, expression_model, actions_engine, posture_attention, attributes
    import weapon_detector

    def pred_hands(args, res):
        REC.cur["pred"]["hands"] = [{"shape": h.get("hand_shape"), "label": h.get("label")} for h in (res or [])]

    def pred_cmd(args, res):
        if res and res[0]:
            REC.cur["pred"]["commands"].append(res[0])

    def pred_faces(args, res):
        out = []
        for it in res or []:
            tr = it.get("track")
            name = tr.confirmed_name if (tr is not None and tr.is_known) else "unknown"
            out.append({"bbox": it.get("bbox"), "name": name, "quality": round(float(it.get("quality", 0)), 3)})
        REC.cur["pred"]["faces"] = out

    def pred_objects(args, res):
        self = args[0]
        REC.cur["pred"]["objects"] = [{
            "name": d.get("display_name"), "cls": d.get("cls_name"),
            "taught": bool(d.get("is_taught")), "weapon": bool(d.get("is_weapon")),
            "conf": round(float(d.get("conf", 0.0)), 3), "box": list(d.get("box", ())),
        } for d in self.active_tracks.values()]

    def pred_expr(args, res):
        if res:
            REC.cur["pred"]["expressions"].append({"label": res[0], "conf": round(float(res[1]), 3)})

    def pred_actions(args, res):
        REC.cur["pred"]["actions"] = [a[0] for a in (res or [])]

    wrap(hand_skeleton.HandSkeletonDetector, "detect", "hands.detect")
    wrap(hand_skeleton.HandSkeletonDetector, "draw", "hands.draw", pred_hands)
    wrap(gestures.HandGestureController, "process_hand_landmarks", "gestures", pred_cmd)
    wrap(face_recognition_mod.FaceRecognitionEngine, "process_frame", "faces.main", pred_faces)
    wrap(detection_mode.YOLODetectionMode, "process_frame", "objects.main", pred_objects)
    wrap(teach_manager.TeachManager, "update_live_tracking_and_proposals", "objects.taught_search")
    wrap(teach_manager.TeachManager, "classify_crop", "objects.taught_classify")
    wrap(memory_store.MemoryStore, "find_match", "objects.memory_reid")
    wrap(memory_store.MemoryStore, "register_new_object", "objects.memory_register")
    wrap(weapon_detector.WeaponDetector, "detect_weapons", "weapons.main")
    wrap(weapon_detector.WeaponDetector, "verify_crop_with_clip", "weapons.clip_verify")
    wrap(expression_model.FacialExpressionRecognizer, "predict", "expression", pred_expr)
    wrap(actions_engine.ActionRecognitionEngine, "process_frame", "actions", pred_actions)
    wrap(posture_attention.PostureAttentionEngine, "evaluate_person", "posture")
    wrap(attributes.FaceAttributesEstimator, "estimate_attributes", "attributes")

    import clip.model
    wrap(clip.model.CLIP, "encode_image", "clip.encode_image")
    from insightface.app import FaceAnalysis
    wrap(FaceAnalysis, "get", "insightface.get")
    from ultralytics.engine.model import Model

    def yolo_stage(self):
        name = str(getattr(self, "ckpt_path", None) or getattr(self, "model_name", "") or "")
        return "weapons.yolo_infer" if "weapon" in name.lower() else "objects.yolo_infer"

    wrap(Model, "predict", yolo_stage)
    return executed


def instrument_main_namespace(app_main):
    """Time overlay drawing helpers and dedup called directly from main.py."""
    for name in dir(app_main):
        if name.startswith("draw_") and callable(getattr(app_main, name)):
            wrap(app_main, name, "overlay")
    wrap(app_main, "deduplicate_cross_detectors", "dedup")


# =============================================================================
# SUMMARY
# =============================================================================
def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else 0.0


def summarize(frames, worker, samples, warmup_s, t_first_display, executed, meta):
    t_cut = (t_first_display or 0) + warmup_s
    disp = [f for f in frames if f.get("displayed") and f["t_begin"] >= t_cut]
    uniq = [f for f in disp if f.get("unique", True)]
    span = (disp[-1]["t_end"] - disp[0]["t_begin"]) if len(disp) > 1 else 1e-9
    lat = [f["latency_ms"] for f in uniq if "latency_ms" in f]
    tot = [f["total_ms"] for f in disp]

    stages = {}
    names = set()
    for f in disp:
        names.update(f["stages"].keys())
    for s in sorted(names, key=lambda x: (STAGE_ORDER.index(x) if x in STAGE_ORDER else 99, x)):
        v = [f["stages"].get(s, 0.0) for f in disp]
        stages[s] = {"mean_ms": float(np.mean(v)), "p95_ms": pct(v, 95), "max_ms": float(np.max(v)),
                     "share_pct": 100.0 * float(np.sum(v)) / max(1e-9, float(np.sum(tot)))}
    nested = {}
    nnames = set()
    for f in disp:
        nnames.update(f["nested"].keys())
    for s in sorted(nnames):
        v = [f["nested"].get(s, 0.0) for f in disp]
        nz = [x for x in v if x > 0]
        nested[s] = {"mean_ms_per_frame": float(np.mean(v)), "frames_pct": 100.0 * len(nz) / len(v),
                     "mean_ms_when_run": float(np.mean(nz)) if nz else 0.0, "p95_ms_when_run": pct(nz, 95)}
    workers = {}
    for s, calls in worker.items():
        c = [ms for (t, ms) in calls if t >= t_cut]
        if not c:
            continue
        workers[s] = {"calls_per_s": len(c) / span, "mean_ms": float(np.mean(c)), "p50_ms": pct(c, 50),
                      "p95_ms": pct(c, 95), "busy_pct": 100.0 * float(np.sum(c)) / (span * 1000.0)}
    res = {}
    ss = [s for s in samples if s["t"] >= t_cut]
    if ss:
        for k in ["proc_cpu_pct_of_machine", "sys_cpu_pct", "rss_mb", "threads"]:
            v = [s[k] for s in ss]
            res[k] = {"mean": float(np.mean(v)), "max": float(np.max(v))}
        nv = [s for s in ss if "nv_util" in s]
        if nv:
            res["nvidia_util_pct"] = {"mean": float(np.mean([s["nv_util"] for s in nv])),
                                      "max": float(np.max([s["nv_util"] for s in nv]))}
            res["nvidia_used_by_app"] = any(s.get("nv_used_by_app") for s in nv)
        luids = defaultdict(list)
        for s in ss:
            for l, v in s.get("gpu_engines_by_luid", {}).items():
                luids[l].append(v)
        res["app_gpu_engine_util_by_adapter_luid"] = {
            l: {"mean": float(np.mean(v)), "max": float(np.max(v))} for l, v in luids.items()}

    return {
        "meta": meta,
        "startup_s_to_first_frame": (t_first_display - REC.t_launch) if t_first_display else None,
        "warmup_excluded_s": warmup_s,
        "measured_wall_s": span,
        "frames_displayed": len(disp),
        "unique_frames_displayed": len(uniq),
        "loop_rate_hz": len(disp) / span,
        "displayed_fps_unique": len(uniq) / span,
        "source_frames_dropped": int(sum(f.get("skipped", 0) for f in disp)),
        "frame_time_ms": {"mean": float(np.mean(tot)) if tot else 0, "p50": pct(tot, 50), "p95": pct(tot, 95),
                          "p99": pct(tot, 99)},
        "latency_capture_to_display_ms": {"mean": float(np.mean(lat)) if lat else 0, "p50": pct(lat, 50),
                                          "p95": pct(lat, 95), "p99": pct(lat, 99)},
        "stages_main_thread": stages,
        "nested_substages": nested,
        "background_workers": workers,
        "resources": res,
        "suppressed_os_actions": executed,
    }


def environment(args):
    import config
    env = {"python": sys.version.split()[0], "os": f"{platform.system()} {platform.release()} {platform.version()}",
           "cpu": platform.processor(), "logical_cpus": psutil.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 1e9, 1)}
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Processor).Name; (Get-CimInstance Win32_VideoController).Name"],
                             capture_output=True, text=True, timeout=15).stdout.strip().splitlines()
        env["cpu"] = out[0].strip()
        env["gpus"] = [x.strip() for x in out[1:] if x.strip()]
    except Exception:
        pass
    for mod in ["onnxruntime", "torch", "mediapipe", "ultralytics", "insightface", "cv2"]:
        try:
            m = __import__(mod)
            env[mod] = getattr(m, "__version__", "?")
        except Exception:
            env[mod] = None
    try:
        import onnxruntime as ort
        env["ort_providers"] = ort.get_available_providers()
        import torch
        env["torch_cuda"] = torch.cuda.is_available()
    except Exception:
        pass
    env["app_config"] = {
        "frame": [config.FRAME_WIDTH, config.FRAME_HEIGHT], "target_fps": config.TARGET_FPS,
        "yolo_mode": config.YOLO_MODE, "yolo_world_model": config.YOLO_WORLD_MODEL, "yolo_imgsz": config.YOLO_IMGSZ,
        "cadences": {"hands": config.CADENCE_HANDS, "yolo": config.CADENCE_YOLO, "face_det": config.CADENCE_FACE_DET,
                     "pose": config.CADENCE_POSE, "emotion": config.CADENCE_EMOTION, "weapons": config.CADENCE_WEAPONS},
        "face_det_size": config.FACE_DET_SIZE,
    }
    env["run_args"] = vars(args)
    return env


def main():
    ap = argparse.ArgumentParser(description="Performance + prediction harness for main.py")
    ap.add_argument("--clip", type=str, help="Recorded clip to replay")
    ap.add_argument("--live", action="store_true", help="Use the live webcam instead of a clip")
    ap.add_argument("--seconds", type=float, default=None, help="Stop after N seconds of display")
    ap.add_argument("--scenario", choices=list(SCENARIO_KEYS), default="default")
    ap.add_argument("--no-realtime", action="store_true", help="Replay as fast as possible (throughput mode)")
    ap.add_argument("--warmup", type=float, default=3.0, help="Seconds excluded from statistics")
    ap.add_argument("--out", type=str, default="reports/latest")
    ap.add_argument("--tag", type=str, default=None, help="Output file tag (default: scenario name)")
    args = ap.parse_args()

    if not args.live and not args.clip:
        ap.error("Provide --clip or --live")

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or args.scenario

    REC.realtime = not args.no_realtime
    REC.max_seconds = args.seconds
    REC.injected = [(3 + i, ch) for i, ch in enumerate(SCENARIO_KEYS[args.scenario])]

    executed = install_instrumentation(source_is_file=not args.live)
    env = environment(args)
    import main as app_main
    instrument_main_namespace(app_main)

    sampler = ResourceSampler(interval=1.0)
    sampler.start()
    sys.argv = ["main.py"] + ([] if args.live else ["--replay", str(Path(args.clip).resolve())])
    t0 = time.time()
    try:
        app_main.main()
    finally:
        sampler.stop()
        REC.end_frame()
    print(f"[HARNESS] Run finished in {time.time() - t0:.1f}s, {len(REC.frames)} loop iterations.")

    summary = summarize(REC.frames, REC.worker, sampler.samples, args.warmup, REC.t_first_display, executed, env)
    (out_dir / f"perf_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(out_dir / f"frames_{tag}.jsonl", "w", encoding="utf-8") as fh:
        for f in REC.frames:
            rec = {k: f.get(k) for k in ["t_begin", "total_ms", "latency_ms", "displayed", "unique", "skipped",
                                         "src_index", "stages", "nested", "pred"]}
            fh.write(json.dumps(rec) + "\n")
    with open(out_dir / f"resources_{tag}.json", "w", encoding="utf-8") as fh:
        json.dump(sampler.samples, fh)
    print(f"[HARNESS] Displayed FPS (unique): {summary['displayed_fps_unique']:.1f} | "
          f"latency p50/p95: {summary['latency_capture_to_display_ms']['p50']:.0f}/"
          f"{summary['latency_capture_to_display_ms']['p95']:.0f} ms | saved to {out_dir}")


if __name__ == "__main__":
    main()
