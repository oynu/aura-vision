"""
Real-Time Object Tracking from Webcam
--------------------------------------
Project: Object detection / tracking in real life

Right-click and drag on the video feed to mark an object; the program
tracks it in real time, re-detects it automatically if it leaves the
frame and comes back, and shows an approximate distance, velocity and
acceleration. The view is mirrored (like a selfie camera), so your
left hand shows up on the left of the screen.

Controls (while the video window is focused):
    right-click + drag   - select (or re-select) the object to track
    t                     - cycle tracker algorithm (CSRT -> KCF -> MOSSE)
    q                     - quit

Requirements:
    pip install opencv-contrib-python
    (Must be opencv-contrib-python, not plain opencv-python - the
    tracker classes live in the contrib modules and are missing
    from the base package.)
"""

import math
import sys
import time

try:
    import cv2
except ModuleNotFoundError:
    print("\nOpenCV is not installed in this Python environment.")
    print("Install it with:\n    pip install opencv-contrib-python\n")
    input("Press Enter to close...")
    sys.exit(1)

# ---------------------------------------------------------------------
# Tuning constants
# ---------------------------------------------------------------------
VERIFY_THRESHOLD = 0.35     # min match score to trust the tracker's own box
REDETECT_THRESHOLD = 0.45   # min match score to accept a re-detection
SEARCH_SCALES = [0.7, 0.85, 1.0, 1.15, 1.3]  # scales tried when re-detecting

# Distance/velocity are estimates, not a real calibration. They assume:
#  - the object you're tracking is roughly this wide, in real life, in cm
#    (EDIT THIS to match whatever you're actually tracking, e.g. ~1.5-2cm
#    for a finger, ~8cm for a hand/palm, or the real width of an object)
ASSUMED_OBJECT_WIDTH_CM = 8.0
#  - your camera's horizontal field of view is roughly this many degrees
#    (typical laptop/webcam range is ~60-75 degrees; check your camera's
#    spec sheet for a more accurate number if you have it)
ASSUMED_HFOV_DEG = 65.0

FACE_SCALE = 0.35  # downscale factor used for face detection (speed)


def create_tracker(name: str):
    """Create an OpenCV tracker by name, handling API differences
    across OpenCV versions (trackers moved to cv2.legacy in 4.5.1+)."""
    name = name.upper()
    candidates = {
        "CSRT": ["TrackerCSRT_create", "legacy.TrackerCSRT_create"],
        "KCF": ["TrackerKCF_create", "legacy.TrackerKCF_create"],
        "MOSSE": ["legacy.TrackerMOSSE_create", "TrackerMOSSE_create"],
    }[name]

    for path in candidates:
        obj = cv2
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj()
        except AttributeError:
            continue

    raise RuntimeError(
        f"Could not create a {name} tracker. Make sure you installed "
        "opencv-contrib-python (not opencv-python) and restart Python."
    )


try:
    FACE_CASCADE = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    FACE_DETECTION_AVAILABLE = not FACE_CASCADE.empty()
except Exception:
    FACE_DETECTION_AVAILABLE = False

if not FACE_DETECTION_AVAILABLE:
    print("Note: face-detection cascade unavailable; face-avoidance disabled.")


def detect_faces(gray_frame):
    """Detect faces (downscaled for speed) so tracking/re-detection can
    avoid locking onto a face when a hand/finger passes in front of it."""
    if not FACE_DETECTION_AVAILABLE:
        return []
    small = cv2.resize(gray_frame, None, fx=FACE_SCALE, fy=FACE_SCALE)
    faces = FACE_CASCADE.detectMultiScale(small, scaleFactor=1.2, minNeighbors=5,
                                           minSize=(30, 30))
    return [(int(x / FACE_SCALE), int(y / FACE_SCALE),
              int(w / FACE_SCALE), int(h / FACE_SCALE)) for (x, y, w, h) in faces]


def point_in_boxes(x, y, boxes):
    return any(bx <= x <= bx + bw and by <= y <= by + bh for (bx, by, bw, bh) in boxes)


def match_score(gray_a, gray_b):
    """Normalized correlation between two grayscale patches (resizes
    gray_b to match gray_a if needed)."""
    if gray_a.shape != gray_b.shape:
        gray_b = cv2.resize(gray_b, (gray_a.shape[1], gray_a.shape[0]))
    result = cv2.matchTemplate(gray_a, gray_b, cv2.TM_CCOEFF_NORMED)
    return float(result[0][0])


def find_template(gray_frame, template_gray, exclude_boxes=None):
    """Multi-scale search for `template_gray` anywhere in `gray_frame`,
    skipping any candidate centered inside `exclude_boxes` (e.g. a
    detected face) so re-detection doesn't lock onto the wrong thing."""
    th, tw = template_gray.shape[:2]
    candidates = []

    for scale in SEARCH_SCALES:
        w, h = int(tw * scale), int(th * scale)
        if w < 10 or h < 10 or h >= gray_frame.shape[0] or w >= gray_frame.shape[1]:
            continue
        resized = cv2.resize(template_gray, (w, h))
        result = cv2.matchTemplate(gray_frame, resized, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        candidates.append((max_val, (max_loc[0], max_loc[1], w, h)))

    candidates.sort(key=lambda c: c[0], reverse=True)
    exclude_boxes = exclude_boxes or []
    for score, bbox in candidates:
        cx, cy = bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2
        if point_in_boxes(cx, cy, exclude_boxes):
            continue
        return bbox, score

    return None, -1.0


def draw_guide(frame, tracker_name):
    lines = [
        "Right-click + drag: select target    t: switch tracker",
        f"Tracker: {tracker_name}    q: quit    (mirrored view)",
    ]
    pad, line_h, w = 8, 22, 470
    h = pad * 2 + line_h * len(lines)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    for i, line in enumerate(lines):
        y = pad + line_h * (i + 1) - 6
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)


def main():
    tracker_names = ["CSRT", "KCF", "MOSSE"]
    tracker_idx = 0

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Could not open the camera. Close any other app that might be "
              "using it (Camera app, Teams, Zoom, etc.), check Windows "
              "Settings > Privacy & security > Camera > 'Let desktop apps "
              "access your camera' is ON, and try again.")
        input("Press Enter to close...")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    focal_length_px = (frame_w / 2) / math.tan(math.radians(ASSUMED_HFOV_DEG / 2))

    tracker = None
    state = "IDLE"          # IDLE -> TRACKING -> SEARCHING -> TRACKING ...
    current_bbox = None
    template_gray = None

    prev_center = None
    prev_time_v = None
    prev_velocity_cm_s = None

    sel = {"active": False, "start": (0, 0), "end": (0, 0), "finished": False}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_RBUTTONDOWN:
            sel["active"] = True
            sel["start"] = (x, y)
            sel["end"] = (x, y)
            sel["finished"] = False
        elif event == cv2.EVENT_MOUSEMOVE and sel["active"]:
            sel["end"] = (x, y)
        elif event == cv2.EVENT_RBUTTONUP and sel["active"]:
            sel["active"] = False
            sel["end"] = (x, y)
            sel["finished"] = True

    prev_time = time.time()
    window_name = "Object Tracker"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)
    print("Right-click and drag on the video window to mark an object to track.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read from camera.")
            break

        frame = cv2.flip(frame, 1)  # mirror view: left hand shows on the left
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray)
        for (fx, fy, fw, fh) in faces:
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (255, 140, 0), 1)
            cv2.putText(frame, "face (excluded)", (fx, max(15, fy - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 140, 0), 1)

        if state == "TRACKING":
            success, bbox = tracker.update(frame)
            if success:
                x, y, w, h = (int(v) for v in bbox)
                x, y = max(0, x), max(0, y)
                w, h = max(1, w), max(1, h)
                patch = gray[y:y + h, x:x + w]
                cx, cy = x + w / 2.0, y + h / 2.0

                score = match_score(patch, template_gray) if patch.shape[0] > 5 and patch.shape[1] > 5 else -1
                on_face = point_in_boxes(cx, cy, faces)

                if score >= VERIFY_THRESHOLD and not on_face:
                    current_bbox = (x, y, w, h)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(frame, f"TRACKING ({score:.2f})", (x, max(0, y - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

                    distance_cm = (ASSUMED_OBJECT_WIDTH_CM * focal_length_px) / w

                    now2 = time.time()
                    velocity_cm_s, accel_cm_s2 = 0.0, 0.0
                    if prev_center is not None and prev_time_v is not None:
                        dt = now2 - prev_time_v
                        if dt > 0:
                            cm_per_px = ASSUMED_OBJECT_WIDTH_CM / w
                            dist_px = math.hypot(cx - prev_center[0], cy - prev_center[1])
                            velocity_cm_s = (dist_px * cm_per_px) / dt
                            if prev_velocity_cm_s is not None:
                                accel_cm_s2 = (velocity_cm_s - prev_velocity_cm_s) / dt
                    prev_center = (cx, cy)
                    prev_time_v = now2
                    prev_velocity_cm_s = velocity_cm_s

                    cv2.putText(frame, f"~{distance_cm:.0f} cm", (x, y + h + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                    cv2.putText(frame, f"v:{velocity_cm_s:.1f}cm/s  a:{accel_cm_s2:.1f}cm/s^2",
                                (x, y + h + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                else:
                    state = "SEARCHING"
            else:
                state = "SEARCHING"

        elif state == "SEARCHING":
            cv2.putText(frame, "TARGET LOST - searching...", (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            bbox_found, score = find_template(gray, template_gray, exclude_boxes=faces)
            if bbox_found and score >= REDETECT_THRESHOLD:
                tracker = create_tracker(tracker_names[tracker_idx])
                tracker.init(frame, bbox_found)
                state = "TRACKING"
                prev_center, prev_time_v, prev_velocity_cm_s = None, None, None

        if sel["active"]:
            cv2.rectangle(frame, sel["start"], sel["end"], (255, 0, 255), 2)

        if sel["finished"]:
            sel["finished"] = False
            x0, y0 = sel["start"]
            x1, y1 = sel["end"]
            sx, sy = max(0, min(x0, x1)), max(0, min(y0, y1))
            sw, sh = abs(x1 - x0), abs(y1 - y0)
            if sw > 10 and sh > 10:
                roi = (sx, sy, sw, sh)
                tracker = create_tracker(tracker_names[tracker_idx])
                tracker.init(frame, roi)
                template_gray = gray[sy:sy + sh, sx:sx + sw].copy()
                current_bbox = roi
                state = "TRACKING"
                prev_center, prev_time_v, prev_velocity_cm_s = None, None, None

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

        draw_guide(frame, tracker_names[tracker_idx])
        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('t'):
            tracker_idx = (tracker_idx + 1) % len(tracker_names)
            if current_bbox is not None:
                tracker = create_tracker(tracker_names[tracker_idx])
                tracker.init(frame, current_bbox)
                state = "TRACKING"
            print(f"Switched to {tracker_names[tracker_idx]} tracker.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        print("\nThe program crashed with this error:\n")
        traceback.print_exc()
        input("\nPress Enter to close...")
