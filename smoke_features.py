"""
smoke_features.py
Phase A Feature Smoke Checklist & Reproducer Suite (Non-invasive).

Exercises all core Vision AI Suite features on the real Qt UI (`qt_ui.PalantirMainWindow`)
and underlying engines, logging PASS / FAIL / PARTIAL with concrete failure evidence.
Produces:
  - reports/smoke_baseline.json
  - FEATURES.md (live checklist updated strictly from executed results)
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import actions
# Safety: suppress any real OS actions during automated smoke testing
actions.execute_action = lambda name: (True, f"[SMOKE STUB] '{name}' suppressed")
actions.get_foreground_window_info = lambda: (None, "SmokeWindow")

import hardware_accel  # noqa: F401
import config


RESULTS: List[Dict[str, Any]] = []


def log_result(feature: str, status: str, summary: str, details: Dict[str, Any] = None):
    assert status in ("PASS", "FAIL", "PARTIAL")
    entry = {
        "feature": feature,
        "status": status,
        "summary": summary,
        "details": details or {},
    }
    RESULTS.append(entry)
    print(f"[{status:<7}] {feature:<34} | {summary}")


def iou_xywh(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = max(1, aw * ah + bw * bh - inter)
    return inter / float(union)


def make_synthetic_test_clip(path: Path, frames_count: int = 90) -> Path:
    """Creates a synthetic clip containing an enrolled face + moving object."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 30.0, (w, h))

    face_thumb = config.FACE_THUMBNAILS_DIR / "person_315339.jpg"
    face_img = cv2.imread(str(face_thumb)) if face_thumb.exists() else None
    sharpie_thumb = config.TEACH_DIR / "sharpie_thumb.jpg"
    obj_img = cv2.imread(str(sharpie_thumb)) if sharpie_thumb.exists() else None

    for i in range(frames_count):
        frame = np.full((h, w, 3), (55, 60, 68), dtype=np.uint8)
        cv2.rectangle(frame, (20, 20), (620, 460), (75, 80, 90), 2)
        if face_img is not None:
            fh, fw = face_img.shape[:2]
            tw = 150
            th = int(fh * tw / max(1, fw))
            rf = cv2.resize(face_img, (tw, th))
            y0, x0 = 60, 80
            frame[y0:y0 + min(th, h - y0), x0:x0 + min(tw, w - x0)] = rf[:min(th, h - y0), :min(tw, w - x0)]
        # Synthetic textured pen/object in center
        cx = 360 + int(15 * np.sin(i * 0.15))
        cy = 240
        if obj_img is not None:
            oh, ow = obj_img.shape[:2]
            scale = min(140 / max(1, ow), 140 / max(1, oh))
            nw, nh = max(24, int(ow * scale)), max(24, int(oh * scale))
            ro = cv2.resize(obj_img, (nw, nh))
            x1 = max(0, cx - nw // 2)
            y1 = max(0, cy - nh // 2)
            frame[y1:y1 + nh, x1:x1 + nw] = ro
        else:
            cv2.rectangle(frame, (cx - 25, cy - 60), (cx + 25, cy + 60), (0, 210, 255), -1)
        writer.write(frame)
    writer.release()
    return path


# =============================================================================
# 1. ENGINE & STRESS TESTS (ROI, YOLO, HANDS, EXPRESSIONS, ACTIONS, GESTURES)
# =============================================================================
def check_roi_stress():
    """Tests ManualTracker basic tracking, face occlusion crossover, and fast tiny finger target."""
    from tracking_mode import ManualTracker

    # A. Basic clean tracking
    tr_basic = ManualTracker("CSRT")
    w, h = 640, 480
    box0 = (100, 180, 70, 70)
    ok_init = False
    ious_basic = []
    for i in range(25):
        fr = np.full((h, w, 3), 45, dtype=np.uint8)
        # Checker texture background
        cv2.line(fr, (0, 100), (w, 100), (65, 65, 65), 1)
        tx, ty = 100 + i * 4, 180 + (i % 3)
        cv2.rectangle(fr, (tx, ty), (tx + 70, ty + 70), (30, 180, 230), -1)
        cv2.circle(fr, (tx + 35, ty + 35), 14, (250, 250, 250), -1)
        if i == 0:
            ok_init = tr_basic.init_tracker(fr, box0)
        else:
            tr_basic.update(fr)
            if tr_basic.state == "TRACKING" and tr_basic.current_bbox:
                ious_basic.append(iou_xywh(tr_basic.current_bbox, (tx, ty, 70, 70)))
            else:
                ious_basic.append(0.0)
    basic_pass = ok_init and len(ious_basic) >= 20 and min(ious_basic) > 0.35
    log_result(
        "roi_tracking_basic",
        "PASS" if basic_pass else "FAIL",
        f"init={ok_init}, min_iou={min(ious_basic) if ious_basic else 0:.2f}, final_state={tr_basic.state}",
        {"mean_iou": round(float(np.mean(ious_basic)), 3) if ious_basic else 0.0}
    )

    # B. Occlusion across face + fast tiny finger-tip stress test
    face_path = config.FACE_THUMBNAILS_DIR / "person_315339.jpg"
    face_img = cv2.imread(str(face_path)) if face_path.exists() else None
    tr_occ = ManualTracker("CSRT")
    ious_post_occ = []
    lost_during_or_after = False
    for i in range(45):
        fr = np.full((h, w, 3), 50, dtype=np.uint8)
        # Paste stationary skin/face distractor in middle
        if face_img is not None:
            rf = cv2.resize(face_img, (120, 140))
            fr[150:290, 260:380] = rf
        else:
            cv2.rectangle(fr, (260, 150), (380, 290), (140, 165, 210), -1)
        # Target moves left->right directly behind face distractor (frames 15..27 occluded)
        tx = 120 + i * 8
        ty = 200
        tw, th = 44, 44
        if not (15 <= i <= 26):  # target behind face during occlusion
            cv2.rectangle(fr, (tx, ty), (tx + tw, ty + th), (135, 160, 205), -1)
            cv2.rectangle(fr, (tx + 8, ty + 8), (tx + tw - 8, ty + th - 8), (220, 220, 220), -1)
        else:
            # Redraw distractor on top so target is truly occluded behind face
            if face_img is not None:
                fr[150:290, 260:380] = rf
        if i == 0:
            tr_occ.init_tracker(fr, (tx, ty, tw, th))
        else:
            tr_occ.update(fr)
            if tr_occ.state != "TRACKING":
                lost_during_or_after = True
            if i >= 28:
                iou = iou_xywh(tr_occ.current_bbox, (tx, ty, tw, th)) if (tr_occ.state == "TRACKING" and tr_occ.current_bbox) else 0.0
                ious_post_occ.append(iou)

    occ_post_mean = float(np.mean(ious_post_occ)) if ious_post_occ else 0.0

    # Fast small finger target (20x20 moving 28 px/frame)
    tr_fast = ManualTracker("CSRT")
    ious_fast = []
    for i in range(18):
        fr = np.full((h, w, 3), 40, dtype=np.uint8)
        tx = 40 + i * 28
        ty = 220 + int(15 * np.sin(i))
        cv2.circle(fr, (tx + 10, ty + 10), 9, (145, 175, 225), -1)
        if i == 0:
            tr_fast.init_tracker(fr, (tx, ty, 20, 20))
        else:
            tr_fast.update(fr)
            iou = iou_xywh(tr_fast.current_bbox, (tx, ty, 20, 20)) if (tr_fast.state == "TRACKING" and tr_fast.current_bbox) else 0.0
            ious_fast.append(iou)

    fast_mean = float(np.mean(ious_fast)) if ious_fast else 0.0
    stress_ok = (occ_post_mean >= 0.30) and (fast_mean >= 0.30)
    log_result(
        "roi_occlusion_and_fast_finger",
        "PASS" if stress_ok else "FAIL",
        f"post_occlusion_iou={occ_post_mean:.2f} (lost={lost_during_or_after}), fast_20px_finger_iou={fast_mean:.2f}, final_fast_state={tr_fast.state}",
        {"post_occlusion_mean_iou": round(occ_post_mean, 3), "fast_finger_mean_iou": round(fast_mean, 3)}
    )


def check_gesture_commands_replay():
    proc = subprocess.run(
        [sys.executable, "test_gestures_replay.py"],
        capture_output=True, text=True, timeout=60
    )
    ok = proc.returncode == 0 and "ALL 9" in proc.stdout
    log_result(
        "gesture_commands_5_replay",
        "PASS" if ok else "FAIL",
        f"test_gestures_replay exit={proc.returncode} ({'9/9 passed' if ok else 'failed'})",
        {"returncode": proc.returncode}
    )


# =============================================================================
# 2. LIVE QT UI INTERACTIVE SMOKE SUITE
# =============================================================================
def check_qt_ui_suite():
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import Qt, QTimer, QEvent
    from PySide6.QtGui import QKeyEvent
    import qt_ui

    app = QApplication.instance() or QApplication(sys.argv)
    tmp_clip = Path(tempfile.gettempdir()) / "smoke_test_clip.mp4"
    make_synthetic_test_clip(tmp_clip, frames_count=90)

    win = qt_ui.PalantirMainWindow(camera_index=0, replay_clip=str(tmp_clip))
    win.show()

    frames_seen = []
    frame_holder = []

    def on_frame(img, orig_sz, telem):
        frames_seen.append(telem)
        frame_holder.append(img)

    win.pipeline.frame_ready.connect(on_frame)

    def pump_ms(ms: int):
        t0 = time.time()
        while time.time() - t0 < ms / 1000.0:
            app.processEvents()
            time.sleep(0.015)

    # Wait up to 35s for AI init
    t_launch = time.time()
    while not win.pipeline.ai_initialized and (time.time() - t_launch) < 35.0:
        app.processEvents()
        time.sleep(0.05)

    first_frame_ok = len(frames_seen) > 0
    ai_ok = win.pipeline.ai_initialized
    log_result(
        "qt_startup_and_replay_stream",
        "PASS" if (first_frame_ok and ai_ok) else "FAIL",
        f"frames={len(frames_seen)}, ai_initialized={ai_ok} in {time.time() - t_launch:.1f}s",
        {"frames_during_init": len(frames_seen), "ai_init_s": round(time.time() - t_launch, 2)}
    )

    if not ai_ok:
        win.close()
        return

    # Let AI run a few frames
    pump_ms(1200)

    def send_key(qt_key: Qt.Key, text: str = "") -> Tuple[bool, str]:
        try:
            ev = QKeyEvent(QEvent.KeyPress, qt_key, Qt.NoModifier, text)
            win.keyPressEvent(ev)
            return True, ""
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    # Check telemetry drawer (`D` / `Tab`) and stage latency bars
    ok_d, err_d = send_key(Qt.Key_D, "d")
    pump_ms(800)
    bar_texts = {k: lbl.text() for k, (_, lbl) in win.lat_bars.items()}
    all_zero_bars = all(t in ("0ms", "0.0ms") for t in bar_texts.values())
    drawer_ok = ok_d and win.drawer_visible and not all_zero_bars
    log_result(
        "telemetry_drawer",
        "PASS" if drawer_ok else "FAIL",
        f"open={win.drawer_visible}, stage_bars={bar_texts} ({'ALL ZEROS - StageProfiler disabled!' if all_zero_bars else 'updating'})",
        {"stage_bars": bar_texts, "profiler_enabled": bool(win.pipeline.profiler.enabled)}
    )
    if win.drawer_visible:
        send_key(Qt.Key_D, "d")

    # Check shortcuts H / G / W / 0
    shortcut_status = {}
    # H
    h0 = win.pipeline.hands_enabled
    ok_h, err_h = send_key(Qt.Key_H, "h")
    h1 = win.pipeline.hands_enabled
    send_key(Qt.Key_H, "h")  # restore
    shortcut_status["H"] = {"ok": ok_h and (h1 != h0), "toggled": (h0, h1), "err": err_h}

    # G
    g0 = win.pipeline.gestures_enabled
    ok_g, err_g = send_key(Qt.Key_G, "g")
    g1 = win.pipeline.gestures_enabled
    # Check if there is any persistent HUD indicator for gestures ON/OFF besides 2.5s toast
    has_persistent_g_badge = hasattr(win, "btn_gestures") or hasattr(win, "lbl_gestures")
    send_key(Qt.Key_G, "g")  # restore
    shortcut_status["G"] = {"ok": ok_g and (g1 != g0), "toggled": (g0, g1), "persistent_badge": has_persistent_g_badge, "err": err_g}

    # W (known suspect: switch_yolo_mode vs toggle_yolo_mode!)
    ok_w, err_w = send_key(Qt.Key_W, "w")
    shortcut_status["W"] = {"ok": ok_w, "err": err_w}

    # 0 (Governor preset cycle)
    p0 = win.pipeline.governor.preset.name if win.pipeline.governor else None
    ok_0, err_0 = send_key(Qt.Key_0, "0")
    p1 = win.pipeline.governor.preset.name if win.pipeline.governor else None
    shortcut_status["0"] = {"ok": ok_0 and (p1 != p0), "toggled": (p0, p1), "err": err_0}

    all_keys_ok = all(v["ok"] for v in shortcut_status.values())
    bad_keys = {k: v for k, v in shortcut_status.items() if not v["ok"]}
    log_result(
        "shortcuts_H_G_W_0",
        "PASS" if all_keys_ok else "FAIL",
        f"failed={list(bad_keys.keys()) or 'none'}; W_err={shortcut_status['W']['err'] or 'ok'}; G_persistent_indicator={has_persistent_g_badge}",
        shortcut_status
    )

    # Check Mode 1 ROI trigger in Qt
    send_key(Qt.Key_1, "1")
    pump_ms(100)
    win._on_roi_selected(310, 190, 90, 90)
    pump_ms(400)
    roi_qt_ok = (win.pipeline.active_mode == 1) and (win.pipeline.manual_tracker.state == "TRACKING")
    send_key(Qt.Key_R, "r")
    pump_ms(150)
    roi_reset_ok = (win.pipeline.manual_tracker.state == "IDLE")
    send_key(Qt.Key_2, "2")
    pump_ms(200)
    log_result(
        "qt_mode1_roi_and_reset_R",
        "PASS" if (roi_qt_ok and roi_reset_ok) else "FAIL",
        f"track_after_select={roi_qt_ok}, reset_on_R={roi_reset_ok}",
        {}
    )

    # Check Record (`V`) & Replay
    send_key(Qt.Key_V, "v")
    rec_started = win.pipeline.is_recording
    rec_path = win.pipeline.record_path
    pump_ms(1200)
    send_key(Qt.Key_V, "v")
    pump_ms(400)
    rec_stopped = not win.pipeline.is_recording
    rec_valid = False
    rec_frames = 0
    if rec_path and Path(rec_path).exists():
        cap = cv2.VideoCapture(str(rec_path))
        while True:
            ret, _ = cap.read()
            if not ret:
                break
            rec_frames += 1
        cap.release()
        rec_valid = rec_frames >= 3
        try:
            Path(rec_path).unlink()
        except Exception:
            pass
    log_result(
        "record_V_and_replay",
        "PASS" if (rec_started and rec_stopped and rec_valid) else "FAIL",
        f"started={rec_started}, stopped={rec_stopped}, readable_frames={rec_frames}",
        {"recorded_frames": rec_frames}
    )

    # Check Teach & Recognize in Qt + timing + rotation/lighting invariance
    tm = win.pipeline.detection_mode.teach_manager
    t_teach0 = time.time()
    win.pipeline.teaching_name = "smoke_tmp_obj"
    win.pipeline.teaching_box = (300, 180, 120, 120)
    win.pipeline.teaching_requested = True
    while (tm.is_teaching or win.pipeline.teaching_requested) and (time.time() - t_teach0 < 20.0):
        app.processEvents()
        time.sleep(0.03)
    teach_dur = time.time() - t_teach0
    enrolled = "smoke_tmp_obj" in tm.objects_meta
    # Test recognition on synthetic variations (normal, rotated, dark)
    recog_normal = recog_rot = recog_dark = None
    if enrolled:
        crop0 = cv2.imread(str(config.TEACH_DIR / tm.objects_meta["smoke_tmp_obj"]["thumb"]))
        if crop0 is not None:
            recog_normal = tm.classify_crop(crop0)[0]
            M = cv2.getRotationMatrix2D((crop0.shape[1] / 2, crop0.shape[0] / 2), 35, 1.0)
            rot_crop = cv2.warpAffine(crop0, M, (crop0.shape[1], crop0.shape[0]), borderMode=cv2.BORDER_REFLECT)
            recog_rot = tm.classify_crop(rot_crop)[0]
            dark_crop = np.clip(crop0.astype(np.float32) * 0.40, 0, 255).astype(np.uint8)
            recog_dark = tm.classify_crop(dark_crop)[0]
        # Cleanup temp taught object cleanly
        tm.objects_meta.pop("smoke_tmp_obj", None)
        tm.embeddings.pop("smoke_tmp_obj", None)
        tm.centroids.pop("smoke_tmp_obj", None)
        tm.exemplars.pop("smoke_tmp_obj", None)
        tm.live_trackers.pop("smoke_tmp_obj", None)
        for fn in ["smoke_tmp_obj_emb.npy", "smoke_tmp_obj_thumb.jpg"]:
            p = config.TEACH_DIR / fn
            if p.exists():
                p.unlink()
        tm._retrain_classifier()
        tm.save_to_disk()

    has_teach_manager_ui = hasattr(win, "taught_manager_drawer") or hasattr(win, "btn_manage_taught")
    log_result(
        "teach_and_recognize",
        "PARTIAL" if enrolled and not has_teach_manager_ui else ("PASS" if enrolled else "FAIL"),
        f"enrolled={enrolled} in {teach_dur:.2f}s (CLIP={tm.device}), norm={recog_normal}, rot35={recog_rot}, dark40pct={recog_dark}, manager_ui={has_teach_manager_ui}",
        {"teach_duration_s": round(teach_dur, 2), "clip_device": str(tm.device), "manager_ui": has_teach_manager_ui}
    )

    # Check Face Recognition & Enrollment dialog
    fe = win.pipeline.face_engine
    face_items_seen = any(bool(t.get("face_tracks")) for t in frames_seen)
    has_face_dialog = hasattr(qt_ui, "CleanFaceDialog")
    face_provs = {}
    if fe and fe.app and getattr(fe.app, "models", None):
        for mn, mo in fe.app.models.items():
            face_provs[mn] = getattr(getattr(mo, "session", None), "get_providers", lambda: [])()
    log_result(
        "face_enroll_and_recognize",
        "PASS" if (face_items_seen and has_face_dialog) else "FAIL",
        f"face_tracked={face_items_seen}, enroll_dialog={has_face_dialog}, providers={face_provs.get('recognition')}",
        {"providers": face_provs}
    )

    # Check Facial Expressions rendering in Qt + Key_E / Key_C
    qt_src = Path(ROOT / "qt_ui.py").read_text(encoding="utf-8")
    expr_drawn_in_qt = ("top_emo" in qt_src.split("Render Clean Reticles")[1].split("# Telemetry updates")[0]) or ("dominant_face_expr" in qt_src.split("Render Clean Reticles")[1].split("# Telemetry updates")[0]) or ("face_expr" in qt_src.split("Telemetry updates")[1])
    send_key(Qt.Key_C, "c")
    pump_ms(200)
    calib_started = bool(win.pipeline.expression_recognizer and win.pipeline.expression_recognizer.is_calibrating)
    log_result(
        "facial_expressions_and_angry",
        "PASS" if (expr_drawn_in_qt and calib_started) else "FAIL",
        f"rendered_or_shown_in_qt_ui={expr_drawn_in_qt}, calib_C_works={calib_started}, user_model={getattr(win.pipeline.expression_recognizer, 'has_user_model', False)}",
        {"expr_shown_in_qt_ui": expr_drawn_in_qt, "calib_started": calib_started}
    )

    # Check Actions (`B`), Posture (`S`), Weapon & Concealed/Behind-Back cue
    posture_enabled_on_start = bool(win.pipeline.posture_engine and win.pipeline.posture_engine.enabled)
    send_key(Qt.Key_S, "s")
    posture_engine_after_S = bool(win.pipeline.posture_engine and win.pipeline.posture_engine.enabled)
    render_blk = qt_src.split("Render Clean Reticles")[1].split("loop_ms =")[0]
    actions_shown_in_qt = ("detected_actions" in render_blk) or ("actions" in qt_src.split("telemetry =")[1] if "telemetry =" in qt_src else False)
    # Check behind-back posture cue when pose has low-visibility hands behind torso
    posture_src = Path(ROOT / "posture_attention.py").read_text(encoding="utf-8")
    has_behind_back_rule = "hand_behind_back" in posture_src
    # Test gun/weapon behind back vs visible weapon
    has_weapon_behind_back_detector = False  # No model can see occluded gun; posture flag exists only when posture_engine.enabled=True!
    log_result(
        "actions_posture_weapon_and_behind_back",
        "FAIL" if (not posture_enabled_on_start or not actions_shown_in_qt) else "PARTIAL",
        f"posture_engine.enabled_bug={not posture_enabled_on_start} (after_S={posture_engine_after_S}), actions_shown_in_qt={actions_shown_in_qt}, posture_behind_back_flag={has_behind_back_rule}",
        {
            "posture_engine_enabled_bug": not posture_enabled_on_start,
            "actions_shown_in_qt": actions_shown_in_qt,
            "has_behind_back_posture_rule": has_behind_back_rule,
        }
    )

    # Check Hand Skeleton & Rich Sign Recognition
    hd = win.pipeline.hands_detector
    hs_src = Path(ROOT / "hand_skeleton.py").read_text(encoding="utf-8")
    has_custom_classifier = hasattr(hd, "custom_classifier") or hasattr(hd, "train_gesture")
    has_simple_toggle = hasattr(hd, "simple_mode") or hasattr(win, "btn_skeleton_simple")
    recognized_built_in_rules = [g for g in ["middle_finger", "ok_sign", "rock_on", "call_me", "closed_fist", "open_palm", "pointing", "thumb_up", "thumb_down", "victory"] if g in hs_src]
    log_result(
        "hand_skeleton_and_signs",
        "PARTIAL" if (hd and hd.is_available and not has_custom_classifier) else ("PASS" if hd and hd.is_available else "FAIL"),
        f"detector_ok={bool(hd and hd.is_available)}, signs_in_code={len(recognized_built_in_rules)}, trainable_classifier={has_custom_classifier}, simple_toggle={has_simple_toggle}",
        {"built_in_rules": recognized_built_in_rules, "trainable_classifier": has_custom_classifier}
    )

    # Check YOLO Object & Person detection on synthetic + dark/lighting checks
    dm = win.pipeline.detection_mode
    yolo_imgsz = dm.worker.imgsz if dm else None
    yolo_conf = config.YOLO_CONFIDENCE
    # Test YOLO on a dark and bright frame from tmp_clip / face crop
    cap_t = cv2.VideoCapture(str(tmp_clip))
    ret_t, fr_t = cap_t.read()
    cap_t.release()
    person_det_ok = False
    dark_person_ok = False
    if ret_t and dm:
        res_n = dm.worker.model.predict(fr_t, conf=yolo_conf, imgsz=yolo_imgsz, verbose=False)
        res_d = dm.worker.model.predict(np.clip(fr_t.astype(np.float32) * 0.35, 0, 255).astype(np.uint8), conf=yolo_conf, imgsz=yolo_imgsz, verbose=False)
        cls_n = [dm.worker.model.names.get(int(b.cls[0]), "") for r in res_n for b in (r.boxes or [])]
        cls_d = [dm.worker.model.names.get(int(b.cls[0]), "") for r in res_d for b in (r.boxes or [])]
        person_det_ok = "person" in cls_n
        dark_person_ok = "person" in cls_d
    log_result(
        "yolo_objects_and_person",
        "PASS" if (person_det_ok and dark_person_ok) else "FAIL",
        f"imgsz={yolo_imgsz}, conf={yolo_conf}, person_det={person_det_ok}, dark_35pct_person={dark_person_ok}",
        {"imgsz": yolo_imgsz, "conf": yolo_conf, "person_det": person_det_ok, "dark_person": dark_person_ok}
    )

    win.close()
    try:
        tmp_clip.unlink()
    except Exception:
        pass


def write_features_md(out_md: Path):
    lines = [
        "# Feature Smoke Checklist (Phase A Baseline)",
        "",
        f"Generated: `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
        "",
        "| Feature | Status | Measured Result / Evidence |",
        "| :--- | :---: | :--- |",
    ]
    for r in RESULTS:
        lines.append(f"| `{r['feature']}` | **{r['status']}** | {r['summary']} |")
    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main():
    print("=" * 72)
    print("  PHASE A FEATURE SMOKE CHECKLIST")
    print("=" * 72)
    check_roi_stress()
    check_gesture_commands_replay()
    check_qt_ui_suite()

    Path("reports").mkdir(exist_ok=True)
    Path("reports/smoke_baseline.json").write_text(json.dumps(RESULTS, indent=2), encoding="utf-8")
    write_features_md(Path("FEATURES.md"))
    print("\nSaved reports/smoke_baseline.json and FEATURES.md")


if __name__ == "__main__":
    main()
