"""
main.py
High-Performance Vision AI Suite & Object Tracker Orchestrator.
Features:
  - Decoupled multithreaded capture pipeline (ThreadedCapture / Video file / Image test mode).
  - Anti-flickering hysteresis state machines (candidate -> confirmed -> releasing -> idle).
  - Open-Vocabulary YOLO-World (switchable to COCO YOLO with key 'w').
  - Reliable Teach Mode (key 't'): hand-masked sampling, data augmentation, CLIP ViT-B/32 embeddings,
    negative bank, instant LogisticRegression classifier, and dedicated hand-proposal search.
  - Dual-signal Facial Expression (key 'e'): HSEmotion EfficientNet ONNX + MediaPipe FaceLandmarker
    blendshapes with per-user neutral calibration (key 'c').
  - MediaPipe GestureRecognizer + 3D finger curl angles + palm orientation normal (key 'g').
  - Preserved gesture commands (pinch x2 & safe 'fist x2' foreground window closure).
  - Spatial-temporal Held Object association ('Right hand: <obj> • Left hand: <obj>').
  - Dedicated Weapon Detection module (YOLO ONNX + CLIP zero-shot second-stage verification).
  - Explainable Posture Flags & Attention Level (key 's', None/Low/High) + 'Why' panel & disclaimer.
  - Comprehensive live Debug View (key 'd') for action hysteresis, face calibration, and taught scores.
  - Multi-stage latency profiler (key 'f') maintaining >= 25-30 FPS on laptop CPU.
All code, comments, UI text, and README in English.
"""

import argparse
import math
import os
import sys
import time
import warnings
from typing import Optional
import cv2
import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)

import config
import hardware_accel
from quality_governor import QualityGovernor
from camera_stream import ThreadedCapture
from utils import (
    StageProfiler,
    FPSCounter,
    draw_hud_header,
    draw_hud_footer,
    draw_side_panel,
    draw_minimal_brackets,
    draw_clean_entity_card,
    draw_face_debug_card,
    draw_actions_debug_overlay,
    draw_why_panel,
    draw_badge,
    draw_person_enroll_modal,
    draw_gesture_help_modal,
    draw_gesture_debug_overlay,
    draw_input_modal,
    draw_teaching_hud,
    deduplicate_cross_detectors,
    DiagnosticsTracker,
    draw_diagnostics_panel
)
from tracking_mode import ManualTracker
from detection_mode import YOLODetectionMode
from hand_skeleton import HandSkeletonDetector
from memory_store import MemoryStore
from face_recognition_mod import FaceRecognitionEngine
from attributes import FaceAttributesEstimator
from expression_model import FacialExpressionRecognizer
from actions_engine import ActionRecognitionEngine
from gestures import HandGestureController
from posture_attention import PostureAttentionEngine


def parse_args():
    parser = argparse.ArgumentParser(description="Object Tracker & Vision AI Suite")
    parser.add_argument("--replay", type=str, default=None, help="Path to raw session video to replay deterministically")
    parser.add_argument("--video", type=str, default=None, help="Path to video file for testing instead of webcam")
    parser.add_argument("--image", type=str, default=None, help="Path to image file for testing instead of webcam")
    parser.add_argument("--cam", type=int, default=config.CAMERA_INDEX, help="Camera index to open")
    parser.add_argument("--frames", type=int, default=None, help="Max frames to process before exiting (useful for benchmarks/tests)")
    parser.add_argument(
        "--ui",
        choices=["auto", "qt", "cv"],
        default="auto",
        help="UI Frontend: 'qt' for Palantir Foundry PySide6 Desktop GUI, 'cv' for OpenCV HighGUI, 'auto' selects qt for interactive webcam and cv for replay/benchmarks"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Determine UI Frontend
    is_headless = bool(os.environ.get("HEADLESS"))
    is_replay_or_test = bool(args.replay or args.video or args.image or args.frames)
    is_patched = hasattr(cv2.imshow, "__wrapped__") or cv2.imshow.__name__ != "imshow"

    use_qt = False
    if args.ui == "qt":
        use_qt = True
    elif args.ui == "cv" or is_headless or is_replay_or_test or is_patched:
        use_qt = False
    elif args.ui == "auto":
        use_qt = True

    if use_qt:
        try:
            from qt_ui import run_qt_app
            print("[INFO] Launching Palantir Foundry Desktop GUI (PySide6)...")
            return run_qt_app(args)
        except Exception as e:
            print(f"[WARN] Failed to launch Qt UI ({e}). Falling back to OpenCV HighGUI mode.")

    print("=" * 76)
    print("      OBJECT TRACKER & VISION AI SUITE - HIGH PERFORMANCE ENGINE")
    print("=" * 76)

    # 1. Video source selection (Camera vs Replay file vs Video file vs Image test mode)
    is_static_image = False
    is_replay = False
    test_image_canvas = None
    video_cap = None
    replay_path = args.replay or args.video

    if args.image and os.path.exists(args.image):
        print(f"[TEST MODE] Loading static test image: {args.image}")
        test_image_canvas = cv2.imread(args.image)
        if test_image_canvas is None:
            print(f"[ERROR] Failed to load image from {args.image}")
            sys.exit(1)
        test_image_canvas = cv2.resize(test_image_canvas, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
        is_static_image = True
        capture = None
    elif replay_path and os.path.exists(replay_path):
        print(f"[REPLAY MODE] Playing deterministic recorded session: {replay_path}")
        video_cap = cv2.VideoCapture(replay_path)
        is_replay = True
        capture = None
    else:
        # Standard webcam capture thread
        capture = ThreadedCapture(
            camera_index=args.cam,
            width=config.FRAME_WIDTH,
            height=config.FRAME_HEIGHT,
            fps=config.TARGET_FPS
        ).start()

    # 2. Subsystem initialization
    profiler = StageProfiler()
    fps_counter = FPSCounter()
    diagnostics = DiagnosticsTracker()
    governor = QualityGovernor(initial_preset="balanced", auto_mode=True)

    # Session raw recorder state ('v')
    is_recording = False
    record_writer = None
    recorded_frames_count = 0
    current_record_path = None

    print("[INFO] Initializing MediaPipe GestureRecognizer & 3D Hand Analyzer...")
    try:
        hand_detector = HandSkeletonDetector()
    except Exception as e:
        print(f"[WARN] Error initializing Hand Detector: {e}")
        hand_detector = None

    print("[INFO] Initializing Hand Gesture Controller (pinch x2 & fist x2)...")
    gesture_controller = HandGestureController(config.COMMANDS_JSON_PATH)

    print("[INFO] Initializing Visual Object Memory Store...")
    memory_store = MemoryStore()

    print("[INFO] Initializing YOLO Object Tracker & Weapon Detector...")
    detection_mode = YOLODetectionMode(memory_store)

    print("[INFO] Initializing Face Recognition Engine (InsightFace buffalo_l)...")
    face_engine = FaceRecognitionEngine()

    print("[INFO] Initializing Facial Attributes Estimator...")
    attributes_estimator = FaceAttributesEstimator()

    print("[INFO] Initializing Dual Expression Recognizer (HSEmotion + Blendshapes)...")
    expression_recognizer = FacialExpressionRecognizer()

    print("[INFO] Initializing Action Recognition Engine (MediaPipe Pose)...")
    action_engine = ActionRecognitionEngine()

    print("[INFO] Initializing Posture Flags & Attention Level Engine...")
    posture_engine = PostureAttentionEngine(
        still_duration_sec=config.POSTURE_STILL_DURATION,
        still_motion_threshold=config.POSTURE_STILL_MOTION,
        weights=config.POSTURE_WEIGHTS
    )

    manual_tracker = ManualTracker(config.DEFAULT_TRACKER)

    # State variables and layer toggles
    active_mode = 2
    show_objects = True        # 'o'
    show_faces = True          # 'k'
    hands_enabled = True       # 'h' (ON by default)
    show_expressions = False   # 'e'
    show_actions = False       # 'b'
    show_debug = False         # 'd'
    panel_visible = False      # sidebar toggle

    help_modal_visible = False
    status_msg = ""
    status_msg_time = 0.0

    # Face enrollment dialog state
    person_enroll_modal = False
    enroll_fields = [
        ["Name", ""],
        ["Country", ""],
        ["Notes", ""]
    ]
    enroll_active_field_idx = 0
    enroll_target_tid = None
    enroll_existing_pid = None

    window_name = "Object Tracker & Vision AI Suite"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    def mouse_callback(event, x, y, flags, param):
        nonlocal enroll_target_tid, enroll_existing_pid, person_enroll_modal
        nonlocal enroll_fields, enroll_active_field_idx

        if active_mode == 1:
            manual_tracker.on_mouse(event, x, y, flags, param)
        elif active_mode == 2:
            # Handle interactive Teach Mode mouse ROI drag selection
            if detection_mode.teaching_roi_selecting:
                if event == cv2.EVENT_LBUTTONDOWN:
                    detection_mode.start_teaching_roi_drag(x, y)
                elif event == cv2.EVENT_MOUSEMOVE and detection_mode.teaching_is_dragging:
                    detection_mode.update_teaching_roi_drag(x, y)
                elif event == cv2.EVENT_LBUTTONUP:
                    valid = detection_mode.finish_teaching_roi_drag(x, y)
                    if not valid:
                        # Check if user clicked an existing detected track to enroll
                        for tid, data in detection_mode.active_tracks.items():
                            bx, by, bw, bh = data["box"]
                            if bx <= x <= bx + bw and by <= y <= by + bh:
                                detection_mode.teaching_selected_box = (bx, by, bw, bh)
                                detection_mode.naming_track_id = tid
                                detection_mode.teaching_roi_selecting = False
                                detection_mode.teaching_modal_active = True
                                detection_mode.teaching_input_name = ""
                                break
                return

            if event == cv2.EVENT_LBUTTONDOWN:
                for f_item in face_engine.tracks.values():
                    bx1, by1, bx2, by2 = [int(v) for v in f_item.smooth_bbox]
                    if bx1 <= x <= bx2 and by1 <= y <= by2:
                        enroll_target_tid = f_item.track_id
                        enroll_existing_pid = f_item.confirmed_person_id if f_item.is_known else None

                        enroll_fields[0][1] = f_item.confirmed_name if f_item.is_known else ""
                        enroll_fields[1][1] = f_item.country if f_item.is_known else ""
                        enroll_fields[2][1] = f_item.notes if f_item.is_known else ""
                        enroll_active_field_idx = 0
                        person_enroll_modal = True
                        return

                for tid, data in detection_mode.active_tracks.items():
                    bx, by, bw, bh = data["box"]
                    if bx <= x <= bx + bw and by <= y <= by + bh:
                        detection_mode.naming_active = True
                        detection_mode.naming_track_id = tid
                        curr_name = data["display_name"]
                        detection_mode.naming_input_text = ""
                        detection_mode.naming_prompt = f"Name [{curr_name}]:"
                        return

    cv2.setMouseCallback(window_name, mouse_callback)

    print("\n" + "=" * 76)
    print(" [READY] Application running. Controls & Shortcuts:")
    print("   [1] Mode 1: Manual ROI Tracking (CSRT / KCF / MOSSE)")
    print("   [2] Mode 2: Vision AI Suite (YOLO + Faces + Actions + Gestures)")
    print("   [0] Cycle Quality Governor (FAST / BALANCED / ACCURATE / AUTO)")
    print("   [w] Switch YOLO Model: Open-Vocabulary YOLO-World <-> Fast COCO YOLO")
    print("   [t] Teach Object Mode: Enroll custom item with hand-masked crops")
    print("   [c] Calibrate Neutral Face: 2-second per-user neutral baseline")
    print("   [s] Toggle Posture Flags & Attention Level Breakdown ('Why' panel)")
    print("   [d] Toggle Complete Live Debug Overlay (actions, hysteresis, taught)")
    print("   [n] Name Object interactively")
    print("   [p] Enroll Face: Multi-pose guided ArcFace profile (or click face)")
    print("   [f] Toggle Performance Profiler (ms breakdown & FPS)")
    print("   [o] Toggle Objects Layer")
    print("   [k] Toggle Faces / People Layer")
    print("   [a] Toggle Estimated Attributes (Age range, Gender, Hair color)")
    print("   [e] Toggle Apparent Facial Expression (HSEmotion + Blendshapes)")
    print("   [b] Toggle Action Recognition (Surrender, Fighting, Waving, etc.)")
    print("   [h] Toggle Hand Skeleton overlay (3D curl angles & palm normal)")
    print("   [g] Toggle Hand Gesture Commands (Pinch & Fist x2 Window Close)")
    print("   [?] Open Gesture Cheat Sheet")
    print("   [q] or [ESC] Quit Application")
    print("=" * 76 + "\n")

    frame_counter = 0

    try:
        while True:
            loop_t0 = time.perf_counter()
            frame_counter += 1

            # -------------------------------------------------------------
            # STAGE 1: CAPTURE
            # -------------------------------------------------------------
            profiler.start("capture")
            if is_static_image:
                frame = test_image_canvas.copy()
                ret = True
                time.sleep(0.03)
            elif video_cap is not None:
                ret, frame = video_cap.read()
                if not ret or frame is None:
                    if is_replay:
                        print(f"[INFO] Replay reached end of file after {frame_counter-1} frames. Exiting.")
                        break
                    # Loop video
                    video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = video_cap.read()
                if frame is not None:
                    frame = cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
            else:
                ret, frame = capture.read()
            profiler.stop("capture")

            if not ret or frame is None:
                time.sleep(0.002)
                continue

            h_frame, w_frame = frame.shape[:2]
            fps = profiler.tick()
            fps_counter.update()

            # Raw session recording
            if is_recording:
                if record_writer is None and current_record_path:
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    record_writer = cv2.VideoWriter(str(current_record_path), fourcc, 30.0, (w_frame, h_frame))
                if record_writer is not None:
                    record_writer.write(frame)
                    recorded_frames_count += 1
                    diagnostics.update("recorder", running=True, outputs=recorded_frames_count, details=f"Frames: {recorded_frames_count}")

            diagnostics.update(
                "capture",
                running=True,
                latency_ms=profiler.stage_times.get("capture", 0.0),
                outputs=frame_counter,
                details=f"{w_frame}x{h_frame} ({'Replay' if is_replay else ('Static' if is_static_image else 'Webcam')})"
            )

            extra_header_status = None

            # -------------------------------------------------------------
            # MODE 1: MANUAL ROI TRACKING
            # -------------------------------------------------------------
            if active_mode == 1:
                profiler.start("yolo")
                manual_tracker.update(frame)
                profiler.stop("yolo")

                profiler.start("drawing")
                manual_tracker.draw(frame)
                profiler.stop("drawing")

                mode_label = "MODE 1: MANUAL TRACKING (ROI)"
                extra_header_status = f"Tracker: {manual_tracker.tracker_name}"

            # -------------------------------------------------------------
            # MODE 2: VISION AI SUITE
            # -------------------------------------------------------------
            else:
                mode_label = "MODE 2: VISION AI SUITE"

                # 1. Hands & Gestures (Cadence = 1)
                profiler.start("hands")
                hands_info = []
                if (hands_enabled or gesture_controller.enabled or show_actions or posture_engine.enabled) and hand_detector is not None:
                    try:
                        hand_res = hand_detector.detect(frame)
                        if hands_enabled:
                            hands_info = hand_detector.draw(frame, hand_res)
                        elif hand_res and hand_res.hand_landmarks:
                            # Lightweight parse without full skeleton drawing
                            for idx, (lms, hd_cat) in enumerate(zip(hand_res.hand_landmarks, hand_res.handedness)):
                                lms_px = [(int(lm.x * w_frame), int(lm.y * h_frame)) for lm in lms]
                                cur_3d = hand_detector.compute_3d_finger_curl(lms)
                                num_f = sum(1 for ang in cur_3d.values() if ang < 55.0)
                                xs = [p[0] for p in lms_px]
                                ys = [p[1] for p in lms_px]
                                bbox = (min(xs), min(ys), max(xs), max(ys))
                                raw_label = hd_cat[0].category_name
                                hand_label = ("Left Hand" if raw_label == "Right" else "Right Hand") if config.MIRROR_VIEW else ("Left Hand" if raw_label == "Left" else "Right Hand")
                                is_fist = (num_f == 0 and all(cur_3d[f] > 70.0 for f in ["index", "middle", "ring", "pinky"]))
                                is_open_palm = (num_f >= 4)
                                is_pointing = ("index" in cur_3d and cur_3d["index"] < 50.0 and num_f == 1)
                                is_thumb_up = ("thumb" in cur_3d and cur_3d["thumb"] < 55.0 and num_f == 1)

                                hands_info.append({
                                    "label": hand_label,
                                    "handedness": raw_label,
                                    "landmarks_px": lms_px,
                                    "bbox": bbox,
                                    "fingers_up": num_f,
                                    "is_fist": is_fist,
                                    "is_open_palm": is_open_palm,
                                    "is_pointing": is_pointing,
                                    "is_thumb_up": is_thumb_up,
                                    "hand_shape": "closed_fist" if is_fist else ("open_palm" if is_open_palm else ("pointing" if is_pointing else f"{num_f}_fingers"))
                                })

                        # Execute gesture recognition on primary hand
                        if gesture_controller.enabled and hands_info:
                            for h_info in hands_info[:1]:
                                lms_px = h_info.get("landmarks_px", [])
                                gest_key, gest_msg = gesture_controller.process_hand_landmarks(lms_px)
                                if gest_msg:
                                    status_msg = f"Gesture: {gest_msg}"
                                    status_msg_time = time.time()
                        elif not hands_info and gesture_controller.enabled:
                            # Pass empty or tick controller
                            pass
                    except Exception as e:
                        err_str = f"{type(e).__name__}: {e}"
                        diagnostics.record_error("hands", err_str)
                profiler.stop("hands")

                diagnostics.update(
                    "hands",
                    running=hands_enabled,
                    latency_ms=profiler.stage_times.get("hands", 0.0),
                    outputs=len(hands_info),
                    details=f"{len(hands_info)} hands ({'Visible' if hands_enabled else 'Tracked-only'})"
                )
                diagnostics.update(
                    "gestures",
                    running=gesture_controller.enabled,
                    details="Enabled" if gesture_controller.enabled else "Disabled"
                )

                # 2. Face Detection (Cadence = 3)
                profiler.start("face_det")
                try:
                    face_items = face_engine.process_frame(frame)
                    diagnostics.update(
                        "faces",
                        running=show_faces,
                        latency_ms=profiler.stage_times.get("face_det", 0.0),
                        outputs=len(face_items),
                        details=f"{len(face_items)} visible ({len(face_engine.people)} registered)"
                    )
                except Exception as e:
                    err_str = f"{type(e).__name__}: {e}"
                    diagnostics.record_error("faces", err_str)
                    face_items = []
                profiler.stop("face_det")

                faces_info = [{"bbox": f["bbox"]} for f in face_items]

                # 3. YOLO Tracking & Dedicated Taught Search (Cadence = 2)
                profiler.start("yolo")
                try:
                    detection_mode.process_frame(frame, hands_info=hands_info, faces_info=faces_info)
                    weap_cnt = sum(1 for d in detection_mode.active_tracks.values() if d.get("is_weapon", False))
                    diagnostics.update(
                        "objects",
                        running=show_objects,
                        latency_ms=profiler.stage_times.get("yolo", 0.0),
                        outputs=len(detection_mode.active_tracks),
                        details=f"{detection_mode.current_yolo_mode} mode, {len(detection_mode.teach_manager.embeddings)} taught"
                    )
                    diagnostics.update(
                        "weapons",
                        running=detection_mode.weapon_detector.is_available,
                        outputs=weap_cnt,
                        details=f"{weap_cnt} confirmed candidates"
                    )
                except Exception as e:
                    err_str = f"{type(e).__name__}: {e}"
                    diagnostics.record_error("objects", err_str)
                profiler.stop("yolo")

                # 4. Expressions & Neutral Calibration (Cadence = 3)
                profiler.start("attributes")
                face_expressions = {}
                dominant_face_expression = None

                if show_expressions and expression_recognizer.is_available:
                    for f in face_items:
                        bx1, by1, bx2, by2 = f["bbox"]
                        crop = frame[max(0, by1):min(h_frame, by2), max(0, bx1):min(w_frame, bx2)]
                        if crop.size > 0:
                            top_emo, top_conf, sec_emo, sec_conf, disp_str = expression_recognizer.predict(
                                crop, track_id=f["track_id"]
                            )
                            face_expressions[f["track_id"]] = disp_str
                            dominant_face_expression = top_emo

                if expression_recognizer.is_calibrating:
                    calib_prog = expression_recognizer.update_calibration_progress()
                    if calib_prog is not None:
                        extra_header_status = f"Neutral Calibrating: {int(calib_prog * 100)}%"

                diagnostics.update(
                    "expressions",
                    running=show_expressions,
                    latency_ms=profiler.stage_times.get("attributes", 0.0),
                    outputs=len(face_expressions),
                    details=f"Top: {dominant_face_expression or 'None'}"
                )
                profiler.stop("attributes")

                # 5. Action Recognition with State Machine (Cadence = 2)
                profiler.start("pose_action")
                detected_actions = []
                last_pose_landmarks = None
                if (show_actions or posture_engine.enabled) and action_engine.is_available:
                    detected_actions = action_engine.process_frame(
                        frame,
                        hands_info=hands_info,
                        face_expression=dominant_face_expression
                    )
                    # Get pose landmarks for posture engine
                    if hasattr(action_engine, "prev_landmarks") and action_engine.prev_landmarks:
                        last_pose_landmarks = action_engine.prev_landmarks

                diagnostics.update(
                    "pose_actions",
                    running=show_actions,
                    latency_ms=profiler.stage_times.get("pose_action", 0.0),
                    outputs=len(detected_actions),
                    details=f"Action: {detected_actions[0][0] if detected_actions else 'None'}"
                )
                profiler.stop("pose_action")

                # 6. Posture Flags & Attention Level (Key 's')
                last_attention_info = None
                if posture_engine.enabled:
                    # Check if any confirmed weapon detected in frame
                    has_confirmed_weapon = any(d.get("is_weapon", False) for d in detection_mode.active_tracks.values())
                    last_attention_info = posture_engine.evaluate_person(
                        person_id="person_main",
                        pose_landmarks=last_pose_landmarks,
                        hands_info=hands_info,
                        has_confirmed_weapon=has_confirmed_weapon,
                        confirmed_actions=detected_actions,
                        face_expression=dominant_face_expression
                    )
                    lvl = last_attention_info.get("attention_level", "None")
                    flags_cnt = len(last_attention_info.get("active_flags", []))
                    diagnostics.update("posture_alert", running=True, outputs=flags_cnt, details=f"Alert: {lvl} ({flags_cnt} flags)")
                else:
                    diagnostics.update("posture_alert", running=False, details="Disabled")

                # 7. Cross-Detector Deduplication
                profiler.start("dedup")
                entities = deduplicate_cross_detectors(
                    detection_mode.active_tracks,
                    face_items,
                    class_filter=config.CLASS_FILTER
                )
                profiler.stop("dedup")

                # 8. Rendering
                profiler.start("drawing")
                active_face_tids = set()

                # Determine held objects per person
                all_raw_objects = list(detection_mode.active_tracks.values())
                held_summary = detection_mode.held_associator.associate_hands_with_objects(
                    hands_info=hands_info,
                    detected_objects=all_raw_objects,
                    person_id="person_main",
                    frame_shape=frame.shape
                )
                held_subtitle_str = detection_mode.held_associator.get_held_summary_str(held_summary)

                for ent in entities:
                    ent_type = ent["type"]
                    bx1, by1, bx2, by2 = ent["bbox"]

                    # --- FACE / PERSON ENTITY ---
                    if ent_type == "face":
                        if not show_faces:
                            continue

                        track = ent["track"]
                        quality = ent["quality"]
                        face_obj = ent["face_obj"]
                        is_enrolling = ent["is_enrolling"]
                        active_face_tids.add(track.track_id)

                        sub_info_parts = []
                        if is_enrolling:
                            box_col = config.COLOR_NEON_YELLOW
                            count = len(face_engine.enroll_collected_embeddings)
                            target = face_engine.enroll_samples_target
                            title_text = f"ENROLLING ({count}/{target})..."
                            sub_info_parts.append(face_engine.current_guidance_text)
                        elif track.is_known:
                            box_col = config.COLOR_NEON_GREEN
                            title_text = track.confirmed_name
                            extras = [v for v in [track.country, track.notes] if v]
                            if extras:
                                sub_info_parts.append(" | ".join(extras))
                        elif quality < config.FACE_QUALITY_MIN:
                            box_col = (130, 130, 140)
                            title_text = "Low Quality"
                        else:
                            box_col = (190, 190, 200)
                            title_text = "Unknown"

                        # Held objects on person card
                        if held_subtitle_str:
                            sub_info_parts.append(held_subtitle_str)

                        # Apparent expression
                        if show_expressions and track.track_id in face_expressions:
                            sub_info_parts.append(face_expressions[track.track_id])

                        # Posture attention tag on card
                        if posture_engine.enabled and last_attention_info:
                            lvl = last_attention_info["attention_level"]
                            if lvl != "None":
                                sub_info_parts.append(f"Attention: {lvl}")

                        # Attributes estimation
                        if attributes_estimator.enabled:
                            attr_res = attributes_estimator.estimate_attributes(
                                frame, face_obj, track_id=track.track_id, quality=quality
                            )
                            if attr_res:
                                sub_info_parts.append(attr_res["display_label"])

                        sub_info = " • ".join(sub_info_parts) if sub_info_parts else None

                        draw_minimal_brackets(frame, bx1, by1, bx2, by2, box_col, thickness=2, bracket_len=14)
                        draw_clean_entity_card(frame, bx1, by1, title_text, subtitle=sub_info,
                                               color=box_col, is_starred=track.is_known)

                        if show_debug:
                            draw_face_debug_card(frame, bx1, by2, track.debug_info)

                    # --- OBJECT ENTITY ---
                    elif ent_type == "object":
                        if not show_objects:
                            continue

                        tid = ent["track_id"]
                        conf = ent["conf"]
                        display_name = ent["display_name"]
                        is_known = ent["is_known"]
                        is_taught = ent["is_taught"]
                        is_weapon = ent.get("is_weapon", False)
                        is_naming = (detection_mode.naming_active and tid == detection_mode.naming_track_id)

                        if is_naming:
                            box_col = config.COLOR_NEON_YELLOW
                        elif is_weapon:
                            box_col = config.COLOR_NEON_RED
                        elif is_taught:
                            box_col = config.COLOR_NEON_MAGENTA
                        elif is_known:
                            box_col = config.COLOR_NEON_GREEN
                        else:
                            box_col = config.COLOR_NEON_CYAN

                        draw_minimal_brackets(frame, bx1, by1, bx2, by2, box_col, thickness=2, bracket_len=14)

                        if is_weapon:
                            card_title = display_name
                        else:
                            card_title = f"{display_name} ({conf * 100:.0f}%)"

                        draw_clean_entity_card(frame, bx1, by1, card_title, color=box_col, is_starred=(is_known or is_taught or is_weapon))

                attributes_estimator.cleanup_old_tracks(active_face_tids)
                if expression_recognizer.is_available:
                    expression_recognizer.cleanup_tracks(active_face_tids)

                # Action display badge
                if show_actions and detected_actions:
                    act_name, act_conf, act_desc = detected_actions[0]
                    act_badge_text = f"Action: {act_desc} ({int(act_conf * 100)}%)"
                    draw_badge(frame, act_badge_text, (20, 80), config.COLOR_BG_DARK,
                               config.COLOR_NEON_CYAN, font_scale=0.52, padding=6)

                # Diagnostics & Telemetry Panel ('d')
                if show_debug or diagnostics.enabled:
                    actions_dbg = action_engine.get_debug_info() if action_engine.is_available else None
                    draw_diagnostics_panel(frame, diagnostics, actions_debug_list=actions_dbg)
                    draw_gesture_debug_overlay(frame, gesture_controller.get_debug_info())

                # Posture / Attention 'Why' Panel ('s')
                if posture_engine.enabled and last_attention_info:
                    draw_why_panel(frame, last_attention_info)

                # Interactive modals & Teach Mode UI
                if detection_mode.teaching_roi_selecting:
                    if detection_mode.teaching_is_dragging:
                        x1 = min(detection_mode.teaching_drag_start[0], detection_mode.teaching_drag_end[0])
                        y1 = min(detection_mode.teaching_drag_start[1], detection_mode.teaching_drag_end[1])
                        x2 = max(detection_mode.teaching_drag_start[0], detection_mode.teaching_drag_end[0])
                        y2 = max(detection_mode.teaching_drag_start[1], detection_mode.teaching_drag_end[1])
                        w, h = max(1, x2 - x1), max(1, y2 - y1)

                        draw_minimal_brackets(frame, x1, y1, x2, y2, config.COLOR_NEON_MAGENTA, thickness=2, bracket_len=18)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 60, 200), 1, cv2.LINE_AA)
                        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                        cv2.line(frame, (cx - 8, cy), (cx + 8, cy), (255, 60, 200), 1)
                        cv2.line(frame, (cx, cy - 8), (cx, cy + 8), (255, 60, 200), 1)
                        dim_str = f"TARGET ACQUISITION // {w}x{h} px"
                        draw_badge(frame, dim_str, (x1, max(42, y1 - 22)), bg_color=(25, 10, 35), text_color=(255, 140, 240))
                    else:
                        banner_txt = "DRAG MOUSE OVER OBJECT TO ENROLL  //  [ESC] CANCEL"
                        draw_badge(frame, banner_txt, (w_frame // 2 - 220, 52), (35, 12, 45), (255, 140, 240), font_scale=0.48)
                elif detection_mode.naming_active:
                    draw_input_modal(frame, "NAME OBJECT", detection_mode.naming_prompt,
                                     detection_mode.naming_input_text)
                elif detection_mode.teaching_modal_active:
                    draw_input_modal(frame, "TEACH OBJECT", "Enter custom object name (e.g. Sharpie, Pencil):",
                                     detection_mode.teaching_input_name)
                elif detection_mode.teach_manager.is_teaching:
                    draw_teaching_hud(
                        frame,
                        target_name=detection_mode.teach_manager.target_name,
                        progress=detection_mode.teaching_progress,
                        target_box=detection_mode.teach_manager.target_box
                    )

                if panel_visible:
                    visible_obj_ids = detection_mode.get_visible_memory_ids()
                    remembered_objs = memory_store.get_all_objects()
                    registered_people = list(face_engine.people.values())
                    visible_people_ids = {
                        tr.confirmed_person_id for tr in face_engine.tracks.values()
                        if tr.is_known and tr.confirmed_person_id
                    }
                    draw_side_panel(frame, remembered_objs, visible_obj_ids,
                                    registered_people, visible_people_ids)

                profiler.stop("drawing")

            # -------------------------------------------------------------
            # HUD, FOOTER & NOTIFICATIONS
            # -------------------------------------------------------------
            # Update adaptive quality governor metrics
            frame_time_ms = (time.perf_counter() - loop_t0) * 1000.0
            governor.update_metrics(fps, frame_time_ms)

            draw_hud_header(
                frame,
                mode_label,
                fps,
                hands_enabled,
                gestures_enabled=gesture_controller.enabled,
                attributes_enabled=attributes_estimator.enabled,
                expressions_enabled=show_expressions,
                actions_enabled=show_actions,
                posture_enabled=posture_engine.enabled,
                profiler_enabled=profiler.enabled,
                debug_enabled=show_debug,
                yolo_mode=detection_mode.current_yolo_mode,
                is_recording=is_recording,
                extra_status=extra_header_status,
                governor_mode=governor.get_hud_text()
            )
            draw_hud_footer(frame, active_mode)

            # Floating notification messages
            gesture_notif = gesture_controller.get_notification()
            active_notif = gesture_notif or (status_msg if (time.time() - status_msg_time) < 2.5 else "")
            if active_notif:
                draw_badge(frame, active_notif, (w_frame // 2 - 130, 55),
                           config.COLOR_BG_DARK, config.COLOR_NEON_YELLOW, font_scale=0.50)

            if profiler.enabled:
                profiler.draw_overlay(frame)

            # Guided Face Enrollment Dialog ('p' or face click)
            if person_enroll_modal:
                samples_now = len(face_engine.enroll_collected_embeddings)
                target_samples = face_engine.enroll_samples_target
                guidance_txt = face_engine.current_guidance_text

                draw_person_enroll_modal(
                    frame,
                    enroll_fields,
                    enroll_active_field_idx,
                    samples_now,
                    target_samples,
                    guidance_text=guidance_txt
                )

                if face_engine.enrolling and samples_now >= target_samples:
                    person_enroll_modal = False
                    status_msg = f"Profile '{enroll_fields[0][1]}' saved successfully."
                    status_msg_time = time.time()

            if help_modal_visible:
                draw_gesture_help_modal(frame, gesture_controller.commands)

            cv2.imshow(window_name, frame)

            # Check max frames for benchmark/testing
            if args.frames and frame_counter >= args.frames:
                print(f"[INFO] Processed {frame_counter} frames. Exiting benchmark.")
                break

            # -------------------------------------------------------------
            # KEYBOARD EVENT HANDLING
            # -------------------------------------------------------------
            key = cv2.waitKey(1) & 0xFF
            if key in (255, -1):
                continue

            # Text input handling for naming / teach mode
            if active_mode == 2 and (detection_mode.naming_active or detection_mode.teaching_modal_active):
                detection_mode.handle_text_input_key(key)
                continue

            # ESC to cancel teach ROI drag selection
            if active_mode == 2 and detection_mode.teaching_roi_selecting:
                if key == 27:  # ESC
                    detection_mode.cancel_teaching_selection()
                    status_msg = "Teach Mode cancelled"
                    status_msg_time = time.time()
                    continue

            # Person enrollment modal input handling
            if person_enroll_modal:
                if key == 27:  # ESC
                    person_enroll_modal = False
                    face_engine.enrolling = False
                elif key == 9:  # TAB
                    enroll_active_field_idx = (enroll_active_field_idx + 1) % len(enroll_fields)
                elif key == 13:  # ENTER
                    name_val = enroll_fields[0][1].strip() or "Person"
                    country_val = enroll_fields[1][1].strip()
                    notes_val = enroll_fields[2][1].strip()
                    if enroll_target_tid is not None:
                        face_engine.start_enrollment(
                            enroll_target_tid,
                            name_val,
                            country_val,
                            notes_val,
                            existing_pid=enroll_existing_pid
                        )
                    else:
                        person_enroll_modal = False
                elif key in (8, 127):
                    curr_val = enroll_fields[enroll_active_field_idx][1]
                    if len(curr_val) > 0:
                        enroll_fields[enroll_active_field_idx][1] = curr_val[:-1]
                elif 32 <= key <= 126:
                    curr_val = enroll_fields[enroll_active_field_idx][1]
                    if len(curr_val) < 28:
                        enroll_fields[enroll_active_field_idx][1] += chr(key)
                continue

            if help_modal_visible:
                if key in (ord('?'), 27, ord('q'), ord('Q')):
                    help_modal_visible = False
                continue

            # Global Application Shortcuts
            if key in (ord('q'), ord('Q'), 27):
                break

            elif key == ord('1'):
                active_mode = 1
                manual_tracker.reset()
                status_msg = "Mode 1: Manual ROI Tracking"
                status_msg_time = time.time()

            elif key == ord('2'):
                active_mode = 2
                status_msg = "Mode 2: Vision AI Suite"
                status_msg_time = time.time()

            elif key in (ord('0'), ord(')')):
                gov_str = governor.cycle_mode()
                status_msg = f"Governor: {gov_str}"
                status_msg_time = time.time()

            # --- Layer Toggles ---
            elif key in (ord('f'), ord('F')):
                is_p = profiler.toggle()
                status_msg = f"Profiler: {'ON' if is_p else 'OFF'}"
                status_msg_time = time.time()

            elif key in (ord('o'), ord('O')):
                show_objects = not show_objects
                status_msg = f"Objects Layer: {'ON' if show_objects else 'OFF'}"
                status_msg_time = time.time()

            elif key in (ord('k'), ord('K')):
                show_faces = not show_faces
                status_msg = f"Faces Layer: {'ON' if show_faces else 'OFF'}"
                status_msg_time = time.time()

            elif key in (ord('a'), ord('A')):
                is_a = attributes_estimator.toggle()
                status_msg = f"Estimated Attributes: {'ON' if is_a else 'OFF'}"
                status_msg_time = time.time()

            elif key in (ord('e'), ord('E')):
                show_expressions = not show_expressions
                status_msg = f"Facial Expressions: {'ON' if show_expressions else 'OFF'}"
                status_msg_time = time.time()

            elif key in (ord('c'), ord('C')) and active_mode == 2:
                # Per-user neutral calibration ('c')
                if expression_recognizer.is_available:
                    expression_recognizer.start_calibration(duration_sec=config.EXPR_CALIBRATION_SEC)
                    status_msg = "Neutral calibration started (2s)..."
                    status_msg_time = time.time()

            elif key in (ord('s'), ord('S')) and active_mode == 2:
                # Toggle Posture Flags & Attention Level
                is_s = posture_engine.toggle()
                status_msg = f"Posture & Attention Breakdown: {'ON' if is_s else 'OFF'}"
                status_msg_time = time.time()

            elif key in (ord('b'), ord('B')):
                show_actions = not show_actions
                status_msg = f"Action Recognition: {'ON' if show_actions else 'OFF'}"
                status_msg_time = time.time()

            elif key in (ord('h'), ord('H')):
                hands_enabled = not hands_enabled
                status_msg = f"Hand Skeleton: {'ON' if hands_enabled else 'OFF'}"
                status_msg_time = time.time()

            elif key in (ord('g'), ord('G')):
                is_g = gesture_controller.toggle()
                status_msg = f"Gesture Commands: {'ON' if is_g else 'OFF'}"
                status_msg_time = time.time()

            elif key in (ord('d'), ord('D')):
                show_debug = not show_debug
                diagnostics.enabled = show_debug
                status_msg = f"Diagnostics Panel: {'ON' if show_debug else 'OFF'}"
                status_msg_time = time.time()

            elif key in (ord('v'), ord('V')):
                if is_recording:
                    is_recording = False
                    if record_writer is not None:
                        record_writer.release()
                        record_writer = None
                    status_msg = f"Recording saved: {os.path.basename(str(current_record_path))}"
                    status_msg_time = time.time()
                    print(f"[RECORDER] Session saved to {current_record_path} ({recorded_frames_count} frames)")
                    diagnostics.update("recorder", running=False, outputs=recorded_frames_count, details=f"Saved {recorded_frames_count} frames")
                else:
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    current_record_path = config.RECORDINGS_DIR / f"session_{ts}.mp4"
                    is_recording = True
                    recorded_frames_count = 0
                    status_msg = f"Recording started (press 'v' to save)"
                    status_msg_time = time.time()
                    print(f"[RECORDER] Recording session to {current_record_path}...")
                    diagnostics.update("recorder", running=True, outputs=0, details=f"Recording session_{ts}.mp4")

            elif key in (ord('w'), ord('W')):
                new_m = detection_mode.toggle_yolo_mode()
                status_msg = f"YOLO Model: {new_m.upper()}"
                status_msg_time = time.time()

            elif key in (ord('?'), ord('/')):
                help_modal_visible = not help_modal_visible

            elif active_mode == 1:
                if key in (ord('r'), ord('R')):
                    manual_tracker.reset()
                    status_msg = "Tracker reset. Drag rectangle over object"
                    status_msg_time = time.time()
                elif key in (ord('k'), ord('K')):
                    new_algo = manual_tracker.cycle_tracker_algorithm(frame)
                    status_msg = f"Tracker algorithm: {new_algo}"
                    status_msg_time = time.time()

            elif active_mode == 2:
                if key in (ord('t'), ord('T')):
                    # Teach Mode
                    center_pt = (w_frame // 2, h_frame // 2)
                    detection_mode.trigger_teach_mode(frame_center=center_pt)
                    if detection_mode.teaching_modal_active:
                        status_msg = "Teach Mode: Enter object name and press ENTER"
                    else:
                        status_msg = "Teach Mode: Drag mouse over object to enroll (ESC to cancel)"
                    status_msg_time = time.time()

                elif key in (ord('p'), ord('P')):
                    # Face enrollment
                    target_tid = None
                    existing_pid = None
                    if face_engine.tracks:
                        center_x, center_y = w_frame // 2, h_frame // 2
                        best_d = float("inf")
                        for tid, trk in face_engine.tracks.items():
                            cx = (trk.bbox[0] + trk.bbox[2]) / 2.0
                            cy = (trk.bbox[1] + trk.bbox[3]) / 2.0
                            d = math.hypot(cx - center_x, cy - center_y)
                            if d < best_d:
                                best_d = d
                                target_tid = tid
                                existing_pid = trk.confirmed_person_id if trk.is_known else None

                    if target_tid is not None:
                        enroll_target_tid = target_tid
                        enroll_existing_pid = existing_pid
                        trk = face_engine.tracks[target_tid]
                        enroll_fields[0][1] = trk.confirmed_name if trk.is_known else ""
                        enroll_fields[1][1] = trk.country if trk.is_known else ""
                        enroll_fields[2][1] = trk.notes if trk.is_known else ""
                        enroll_active_field_idx = 0
                        person_enroll_modal = True
                    else:
                        status_msg = "No visible faces found to enroll"
                        status_msg_time = time.time()

                elif key in (ord('n'), ord('N')):
                    center_pt = (w_frame // 2, h_frame // 2)
                    success = detection_mode.trigger_naming(frame_center=center_pt)
                    if not success:
                        status_msg = "No detected objects to name"
                        status_msg_time = time.time()

                elif key in (ord('x'), ord('X')):
                    face_engine.clear_all_faces()
                    status_msg = "Face database wiped"
                    status_msg_time = time.time()

    except KeyboardInterrupt:
        pass

    finally:
        print("[INFO] Shutting down services and releasing resources...")
        if record_writer is not None:
            record_writer.release()
        if capture is not None:
            capture.stop()
        if video_cap is not None:
            video_cap.release()
        detection_mode.worker.stop()
        face_engine.stop()
        cv2.destroyAllWindows()
        print("[INFO] Application exited cleanly.")


if __name__ == "__main__":
    main()
