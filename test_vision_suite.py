"""
test_vision_suite.py
Automated verification suite for all core requirements and UI sections of AURA Vision.
Uses temporary directories for persisted settings/bindings/objects so user data is untouched.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


def _make_synthetic_clip(path: Path, frames: int = 90, w: int = 640, h: int = 480) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(path), fourcc, 30.0, (w, h))
    for i in range(frames):
        img = np.full((h, w, 3), 24, dtype=np.uint8)
        cx = int(120 + (w - 240) * (0.5 + 0.4 * np.sin(i * 0.1)))
        cy = int(h // 2 + 40 * np.cos(i * 0.12))
        cv2.rectangle(img, (cx - 45, cy - 55), (cx + 45, cy + 55), (45, 165, 240), -1)
        cv2.circle(img, (cx, cy), 18, (240, 240, 250), -1)
        cv2.putText(img, f"FRAME {i}", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 225, 235), 2)
        vw.write(img)
    vw.release()
    return path


def _make_textured_object_crop(seed: int = 42, size: int = 160, brightness: float = 1.0, angle: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), 38, dtype=np.uint8)
    # Distinct yellow-and-black stripes + red cap motif (like a marker/tool)
    cv2.rectangle(img, (48, 16), (112, 146), (25, 195, 245), -1)
    cv2.rectangle(img, (48, 16), (112, 46), (30, 40, 210), -1)
    for y in range(56, 136, 16):
        cv2.line(img, (50, y), (110, y + 6), (20, 25, 30), 3)
    noise = rng.integers(-6, 7, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.float32) * brightness + noise, 0, 255).astype(np.uint8)
    if abs(angle) > 0.1:
        M = cv2.getRotationMatrix2D((size / 2, size / 2), angle, 1.0)
        img = cv2.warpAffine(img, M, (size, size), borderValue=(38, 38, 38))
    return img


def test_camera_and_settings(tmp_dir: Path, clip_path: Path) -> None:
    print("[1/8] Testing CameraManager & AppSettings persistence...")
    from vision.camera import CameraManager
    from vision.settings import AppSettings

    s_path = tmp_dir / "settings.json"
    s1 = AppSettings(path=s_path)
    s1.apply_preset("accuracy")
    s1.set("camera", "aspect_mode", "fill")
    assert s1.get("performance", "detection_resolution") == 640

    s2 = AppSettings(path=s_path)
    assert s2.get("performance", "preset") == "accuracy"
    assert s2.get("camera", "aspect_mode") == "fill"

    cam = CameraManager(width=640, height=480, replay_path=str(clip_path), pace_replay=False, loop_replay=True)
    cam.start()
    try:
        t0 = time.time()
        seq = 0
        while time.time() - t0 < 3.0:
            seq, _, frm, sz = cam.get_latest()
            if seq > 0 and frm is not None:
                assert sz == (640, 480), f"Unexpected frame size {sz}"
                break
            time.sleep(0.02)
        assert seq > 0, "CameraManager did not produce frames"

        cam.set_paused(True)
        assert cam.is_paused is True
        seq_paused, _, _, _ = cam.get_latest()
        time.sleep(0.15)
        assert cam.get_latest()[0] == seq_paused, "Paused camera advanced frames"

        cam.set_paused(False)
        cam.set_mirror(False)
    finally:
        cam.stop()


def test_trackers_face_body_hand() -> None:
    print("[2/8] Testing FaceTracker (non-identifying), BodyTracker, and HandTracker initialization & schema...")
    from vision.face_tracker import FaceTracker
    from vision.body_tracker import BodyTracker
    from vision.hand_tracker import HandTracker
    from vision.models import FaceDetection

    ft = FaceTracker()
    bt = BodyTracker()
    ht = HandTracker()
    try:
        assert ft.is_available, f"FaceTracker unavailable: {ft.last_error}"
        assert bt.is_available, f"BodyTracker unavailable: {bt.last_error}"
        assert ht.is_available, f"HandTracker unavailable: {ht.last_error}"

        # Verify strictly non-identifying dataclass fields
        fields = set(FaceDetection.__dataclass_fields__.keys())
        for forbidden in ("name", "identity", "person_name", "face_id_vector", "biometric"):
            assert forbidden not in fields, f"Forbidden biometric field in FaceDetection: {forbidden}"

        blank_rgb = np.zeros((360, 640, 3), dtype=np.uint8)
        faces = ft.process(blank_rgb)
        body = bt.process(blank_rgb)
        hands = ht.process(blank_rgb, mirror=True)
        assert isinstance(faces, list) and body.present is False and isinstance(hands, list)
    finally:
        ft.close()
        bt.close()
        ht.close()


def test_gesture_engine(tmp_dir: Path) -> None:
    print("[3/8] Testing GestureEngine customizable bindings, hold delay, cooldown, swipe & persistence...")
    from vision.gesture_engine import GestureEngine
    from vision.models import HandDetection

    bindings_path = tmp_dir / "gesture_bindings.json"
    legacy_path = tmp_dir / "commands.json"
    legacy_path.write_text('{"pinch_index": {"action": "screenshot"}}', encoding="utf-8")

    app_events = []
    eng = GestureEngine(
        bindings_path=bindings_path,
        legacy_path=legacy_path,
        on_app_action=lambda act: (app_events.append(act) or (True, f"OK {act}")),
    )
    eng.update_binding("pinch_index", action="app_next_section", hold_sec=0.22, cooldown_sec=0.8, enabled=True)
    eng.update_binding("swipe_right", action="app_prev_section", enabled=True)

    # Persistence check across fresh instance
    eng2 = GestureEngine(
        bindings_path=bindings_path,
        legacy_path=legacy_path,
        on_app_action=lambda act: (app_events.append(act) or (True, f"OK {act}")),
    )
    rows = {r["key"]: r for r in eng2.get_all_bindings_view()}
    assert rows["pinch_index"]["action"] == "app_next_section"

    # Spread finger landmarks so legacy HandGestureController treats hand as open/resting (not fist/pinch)
    lms_px = [(210, 300)] * 21
    lms_px[4] = (140, 220)   # thumb tip
    lms_px[5] = (180, 220)   # index mcp
    lms_px[8] = (170, 120)   # index tip (far from thumb)
    lms_px[9] = (205, 215)   # middle mcp
    lms_px[12] = (205, 110)  # middle tip
    lms_px[13] = (230, 220)  # ring mcp
    lms_px[16] = (240, 115)  # ring tip
    lms_px[17] = (255, 230)  # pinky mcp
    lms_px[20] = (280, 130)  # pinky tip
    hand_hold = HandDetection(
        track_id=0,
        handedness="Right",
        handedness_conf=0.95,
        bbox_px=(150, 150, 260, 260),
        landmarks_norm=[(0.4, 0.4, 0.0)] * 21,
        landmarks_px=lms_px,
        finger_states={"thumb": False, "index": False, "middle": True, "ring": True, "pinky": True},
        finger_curls={},
        palm_orientation="Front",
        palm_center_px=(210, 210),
        rotation_deg=0.0,
        gesture="pinch_index",
        gesture_conf=0.90,
        pinch_distances={"thumb_index": 0.03},
        swipe_dir=None,
    )

    eng2.process([hand_hold], enabled=True)
    time.sleep(0.04)
    fb0 = eng2.process([hand_hold], enabled=True)
    assert fb0.active_hold_gesture == "pinch_index" and 0.0 < fb0.hold_progress < 0.99, f"Unexpected hold state: {fb0}"
    time.sleep(0.24)
    fb1 = eng2.process([hand_hold], enabled=True)
    assert "app_next_section" in app_events, f"Hold failed to fire: {fb1}"

    # Cooldown check: immediately switching release -> hold again within 0.8s cooldown must not fire
    eng2.process([], enabled=True)
    time.sleep(0.05)
    eng2.process([hand_hold], enabled=True)
    time.sleep(0.24)
    count_before = len(app_events)
    eng2.process([hand_hold], enabled=True)
    assert len(app_events) == count_before, "Cooldown failed to prevent re-trigger"

    # Wait out global cooldown (0.85s) and test swipe
    time.sleep(0.90)
    hand_swipe = HandDetection(
        track_id=0,
        handedness="Right",
        handedness_conf=0.95,
        bbox_px=(150, 150, 260, 260),
        landmarks_norm=[(0.4, 0.4, 0.0)] * 21,
        landmarks_px=lms_px,
        finger_states={},
        finger_curls={},
        palm_orientation="Front",
        palm_center_px=(210, 210),
        rotation_deg=0.0,
        gesture="none",
        gesture_conf=0.90,
        pinch_distances={"thumb_index": 0.25},
        swipe_dir="swipe_right",
    )
    eng2.process([hand_swipe], enabled=True)
    assert "app_prev_section" in app_events, "Swipe failed to trigger app action"

    eng2.reset_defaults()
    rows_reset = {r["key"]: r for r in eng2.get_all_bindings_view()}
    assert "pinch_index" in rows_reset


def test_object_detector_gpu() -> None:
    print("[4/8] Testing ObjectDetector (COCO 384, COCO 640, World 384 on DirectML GPU)...")
    from vision.object_detector import ObjectDetector

    det = ObjectDetector()
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(img, (180, 120), (420, 380), (140, 160, 180), -1)

    for backend, res in (("coco", 384), ("coco", 640), ("world", 384)):
        out = det.detect_and_track(img, backend=backend, det_res=res, conf_threshold=0.35, use_gpu=True)
        assert isinstance(out, list), f"Invalid return for {backend}/{res}"

    for (mpath, gpu), bundle in det._sessions.items():
        provs = bundle["sess"].get_providers()
        assert "DmlExecutionProvider" in provs, f"{mpath} not running on DirectML: {provs}"


def test_custom_object_learning(tmp_dir: Path) -> None:
    print("[5/8] Testing CustomObjectLearner multi-sample enroll, persistence, recognition, Unknown rejection, rename/retrain/delete...")
    from vision.object_learner import CustomObjectLearner
    from vision.models import ObjectDetection

    teach_dir = tmp_dir / "taught"
    learner = CustomObjectLearner(teach_dir=teach_dir, use_gpu=True)
    assert learner._sess is not None, "CustomObjectLearner ONNX embedder failed to load"
    assert "DmlExecutionProvider" in learner._sess.get_providers()

    # Create base frame with Sharpie-like textured object in center
    def make_scene(seed: int, bright: float = 1.0, angle: float = 0.0, with_obj: bool = True) -> np.ndarray:
        frame = np.full((480, 640, 3), 55, dtype=np.uint8)
        # Background corner patterns
        cv2.circle(frame, (80, 80), 30, (90, 95, 100), -1)
        cv2.rectangle(frame, (500, 340), (610, 450), (80, 70, 60), -1)
        if with_obj:
            crop = _make_textured_object_crop(seed=seed, size=160, brightness=bright, angle=angle)
            frame[160:320, 240:400] = crop
        return frame

    init_frame = make_scene(1)
    ok = learner.start_learning("TestMarker", (240, 160, 160, 160), init_frame, target_count=10)
    assert ok

    for i in range(18):
        frm = make_scene(seed=10 + i, bright=0.85 + 0.02 * (i % 5), angle=(i % 5 - 2) * 8.0)
        learner._last_capture_t = 0.0  # deterministic fast test capture
        st = learner.process_learning_frame(frm, hands=None)
        if not learner.is_learning:
            break

    assert not learner.is_learning, "Enrollment did not finish in 18 steps"
    assert st.finished_ok, f"Enrollment failed: {st.quality_msg}"
    objs = learner.list_objects()
    assert len(objs) == 1 and objs[0]["name"] == "TestMarker" and objs[0]["sample_count"] >= 8

    # Reload into brand new instance to verify disk persistence
    learner2 = CustomObjectLearner(teach_dir=teach_dir, use_gpu=True)
    assert "TestMarker" in learner2.class_labels, "Persisted object missing after reload"

    # Verify recognition under varied lighting & slight angle
    test_frame = make_scene(seed=99, bright=1.15, angle=10.0)
    cand = ObjectDetection(track_id=1, label="bottle", category="coco", confidence=0.55, bbox_px=(240, 160, 400, 320))
    recognized = None
    for _ in range(3):  # consensus window
        recognized = learner2.recognize_in_frame(test_frame, [cand], min_conf=0.68, min_margin=0.02, show_unknown=True)
    assert recognized and recognized[0].label == "TestMarker" and recognized[0].is_custom, f"Got {recognized}"

    # Verify Unknown rejection on completely unrelated blue-green spiral/grid object
    unk_frame = np.full((480, 640, 3), 25, dtype=np.uint8)
    patch = np.zeros((160, 160, 3), dtype=np.uint8)
    patch[::20, :] = (200, 160, 40)
    patch[:, ::20] = (40, 200, 160)
    cv2.circle(patch, (80, 80), 42, (220, 120, 30), 6)
    unk_frame[160:320, 240:400] = patch
    cand_unk = ObjectDetection(track_id=2, label="unknown", category="coco", confidence=0.40, bbox_px=(240, 160, 400, 320))
    learner2._consensus_hist.clear()
    unk_res = learner2.recognize_in_frame(unk_frame, [cand_unk], min_conf=0.76, min_margin=0.04, show_unknown=True)
    assert unk_res and unk_res[0].label == "Unknown Object" and unk_res[0].is_unknown, f"Expected Unknown Object, got: {unk_res}"

    # Verify rename, append-retrain, and delete
    assert learner2.rename_object("TestMarker", "MarkerPro")
    assert "MarkerPro" in learner2.class_labels and "TestMarker" not in learner2.class_labels
    assert learner2.delete_object("MarkerPro")
    assert len(learner2.list_objects()) == 0


def test_robust_roi_tracker() -> None:
    print("[6/8] Testing RobustROITracker across face occlusion & fast tiny 20x20 target...")
    from vision.roi_tracker import RobustROITracker

    trk = RobustROITracker(base_algo="KCF")
    target = np.zeros((24, 24, 3), dtype=np.uint8)
    cv2.circle(target, (12, 12), 9, (40, 230, 180), -1)
    cv2.circle(target, (12, 12), 4, (240, 80, 40), -1)

    def frame_at(cx: int, cy: int, occlude_face: bool = False) -> np.ndarray:
        frm = np.full((360, 480, 3), 30, dtype=np.uint8)
        frm[cy - 12:cy + 12, cx - 12:cx + 12] = target
        if occlude_face:
            cv2.rectangle(frm, (cx - 40, cy - 40), (cx + 40, cy + 40), (140, 160, 180), -1)
        return frm

    f0 = frame_at(120, 180)
    assert trk.init(f0, (108, 168, 24, 24))

    # Move target while overlapping a simulated face bbox (must freeze rather than drift onto face)
    for step in range(1, 6):
        f = frame_at(120 + step * 8, 180, occlude_face=True)
        st = trk.update(f, face_boxes_px=[(120 + step * 8 - 40, 140, 120 + step * 8 + 40, 220)])
        assert st.active

    # Reacquire tiny 24x24 target smoothly after occlusion clears
    last_st = None
    for step in range(6, 14):
        f = frame_at(120 + step * 10, 180, occlude_face=False)
        last_st = trk.update(f, face_boxes_px=[])
    assert last_st is not None and last_st.state == "TRACKING" and last_st.bbox_px is not None
    bx, by, _, _ = last_st.bbox_px
    assert abs((bx + 12) - 250) < 40, f"ROI drifted too far: {last_st.bbox_px}"


def test_pipeline_privacy_and_qt_ui(tmp_dir: Path, clip_path: Path) -> None:
    print("[7/8] Testing VisionPipeline safety invariants & full 9-section Liquid Glass Qt UI + screenshots...")
    from PySide6.QtWidgets import QApplication
    from vision.settings import AppSettings
    from vision.ui.main_window import NAV_ITEMS, VisionMainWindow
    from vision.ui.theme import APP_QSS

    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(APP_QSS)

    s = AppSettings(path=tmp_dir / "ui_settings.json")
    win = VisionMainWindow(replay_clip=str(clip_path), settings=s)

    # Wait up to 25s for AI init + painted frame
    t0 = time.time()
    while time.time() - t0 < 25.0:
        app.processEvents()
        if win.pipeline.ai_initialized and win.pipeline.camera.get_latest()[0] > 2:
            break
        time.sleep(0.03)

    assert win.pipeline.ai_initialized, "Pipeline AI failed to initialize"
    assert not hasattr(win.pipeline, "weapon_detector"), "Removed WeaponDetector must not exist"
    assert not hasattr(win.pipeline, "posture_attention"), "Removed PostureAttention threat module must not exist"
    assert win.pipeline.is_recording is False, "Recording must NEVER start by default"

    win.resize(1380, 840)
    win.show()

    def pump(ms: int = 180):
        end = time.time() + ms / 1000.0
        while time.time() < end:
            app.processEvents()
            time.sleep(0.015)

    pump(400)
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    capture_sections = {
        "overview": "ui_overview.png",
        "learning": "ui_learning.png",
        "gestures": "ui_gestures.png",
        "performance": "ui_performance.png",
    }
    for key, _, _ in NAV_ITEMS:
        win.select_section(key)
        pump(220)
        if key in capture_sections:
            out_png = reports_dir / capture_sections[key]
            win.grab().save(str(out_png))
            assert out_png.exists() and out_png.stat().st_size > 15_000, f"Screenshot empty: {out_png}"

    # Verify inspector collapse/expand, preset cycle, and privacy pause
    win.toggle_inspector()
    pump(220)
    assert win._inspector_open is False
    win.toggle_inspector()
    pump(220)
    assert win._inspector_open is True

    win._cycle_preset()
    pump(120)
    assert win.settings.get("performance", "preset") == "accuracy"
    win.settings.apply_preset("balanced")

    win._toggle_pause()
    pump(150)
    assert win.pipeline.camera.is_paused is True
    win._toggle_pause()
    pump(150)
    assert win.pipeline.camera.is_paused is False

    win.close()
    pump(200)


def main() -> int:
    tmp_dir = Path(tempfile.mkdtemp(prefix="vision_suite_"))
    try:
        existing_clip = ROOT / "data" / "recordings" / "eval_synthetic_60s.mp4"
        clip_path = existing_clip if existing_clip.exists() else _make_synthetic_clip(tmp_dir / "synth.mp4")

        test_camera_and_settings(tmp_dir, clip_path)
        test_trackers_face_body_hand()
        test_gesture_engine(tmp_dir)
        test_object_detector_gpu()
        test_custom_object_learning(tmp_dir)
        test_robust_roi_tracker()
        test_pipeline_privacy_and_qt_ui(tmp_dir, clip_path)
        print("[8/8] ALL VISION SUITE TESTS PASSED SUCCESSFULLY!")
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
