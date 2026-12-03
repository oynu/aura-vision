"""
test_gestures_replay.py
Automated Replay & Telemetry Test Suite for Hand Gesture Engine (Phase 1).
Verifies:
1. Fist x2 (close_active_window) triggers exactly once, with open-hand cancel verified.
2. Thumb + Middle pinch x2 (screenshot) triggers exactly once.
3. Thumb + Index pinch x2 (switch_window / Alt+Tab) triggers exactly once.
4. Thumb + Ring pinch x2 (open_brave) triggers exactly once.
5. Thumb + Pinky pinch x2 (open_settings) triggers exactly once.
6. Static OK sign (held thumb-index circle) is rejected and NEVER triggers pinch commands.
7. Raised middle finger is rejected and NEVER triggers any command.
8. Finger disambiguation margin prevents thumb-middle from triggering thumb-index.
9. End-to-end --replay execution with main.py.
All code and assertions in English.
"""

import math
import os
import sys
import time
import subprocess
from pathlib import Path
import cv2
import numpy as np

import config
import actions
from gestures import HandGestureController

# SAFETY: never execute real OS actions (Alt+Tab, close window, open apps) from tests.
# Every dispatched action is recorded instead so assertions still verify the mapping.
EXECUTED_ACTIONS = []


def _stub_execute_action(action_name: str):
    EXECUTED_ACTIONS.append(action_name)
    return True, f"[TEST STUB] {action_name} suppressed"


actions.execute_action = _stub_execute_action
actions.get_foreground_window_info = lambda: (None, "Test Window")


def make_landmarks(
    hand_type: str = "open",
    pinch_target: str = None,
    noise: float = 0.0
) -> list:
    """
    Constructs a 21-landmark hand skeleton structure with realistic geometry.
    ref_dist (wrist to middle MCP) = 100 px.
    """
    # 0: wrist
    wrist = (300.0, 380.0)
    # MCPs
    cmc_thumb = (270.0, 350.0)
    mcp_thumb = (250.0, 320.0)
    ip_thumb = (240.0, 290.0)
    tip_thumb = (235.0, 260.0)

    mcp_idx = (270.0, 290.0)
    pip_idx = (265.0, 240.0)
    dip_idx = (262.0, 210.0)
    tip_idx = (260.0, 180.0)

    mcp_mid = (300.0, 280.0)  # Middle MCP
    pip_mid = (300.0, 230.0)
    dip_mid = (300.0, 200.0)
    tip_mid = (300.0, 170.0)

    mcp_rng = (330.0, 290.0)
    pip_rng = (335.0, 240.0)
    dip_rng = (338.0, 210.0)
    tip_rng = (340.0, 180.0)

    mcp_pnk = (355.0, 305.0)
    pip_pnk = (365.0, 265.0)
    dip_pnk = (370.0, 235.0)
    tip_pnk = (375.0, 205.0)

    if hand_type == "fist":
        # All fingers tightly curled towards MCP / palm
        tip_idx = (268.0, 295.0)
        pip_idx = (267.0, 310.0)

        tip_mid = (298.0, 290.0)
        pip_mid = (298.0, 310.0)

        tip_rng = (328.0, 295.0)
        pip_rng = (328.0, 310.0)

        tip_pnk = (352.0, 308.0)
        pip_pnk = (355.0, 320.0)

        # Thumb curled across index/middle MCP
        tip_thumb = (280.0, 295.0)
        ip_thumb = (265.0, 310.0)

    elif hand_type == "ok_sign":
        # Thumb tip and Index tip touch forming circle
        touch_point = (250.0, 240.0)
        tip_thumb = touch_point
        ip_thumb = (245.0, 270.0)
        tip_idx = (touch_point[0] + 5.0, touch_point[1] + 2.0)
        pip_idx = (255.0, 265.0)

        # Middle, Ring, Pinky remain extended straight up
        tip_mid = (300.0, 165.0)
        pip_mid = (300.0, 230.0)
        tip_rng = (340.0, 175.0)
        pip_rng = (335.0, 240.0)
        tip_pnk = (375.0, 200.0)
        pip_pnk = (365.0, 265.0)

    elif hand_type == "middle_finger":
        # Middle extended straight up
        tip_mid = (300.0, 165.0)
        pip_mid = (300.0, 230.0)

        # Index, ring, pinky curled
        tip_idx = (268.0, 300.0)
        pip_idx = (267.0, 310.0)
        tip_rng = (328.0, 300.0)
        pip_rng = (328.0, 310.0)
        tip_pnk = (352.0, 310.0)
        pip_pnk = (355.0, 320.0)
        tip_thumb = (270.0, 310.0)

    elif hand_type == "pinch" and pinch_target:
        # Move target finger and thumb together
        touch_pt = (250.0, 250.0)
        tip_thumb = touch_pt

        if pinch_target == "yellow":  # Index
            tip_idx = (touch_pt[0] + 6.0, touch_pt[1] + 4.0)
            # Other fingers distinct and open
            tip_mid = (300.0, 210.0)
            tip_rng = (340.0, 220.0)
            tip_pnk = (375.0, 230.0)
        elif pinch_target == "green":   # Middle
            tip_mid = (touch_pt[0] + 6.0, touch_pt[1] + 4.0)
            # Index kept separated with clear margin
            tip_idx = (275.0, 200.0)
            tip_rng = (340.0, 220.0)
            tip_pnk = (375.0, 230.0)
        elif pinch_target == "blue":    # Ring
            tip_rng = (touch_pt[0] + 6.0, touch_pt[1] + 4.0)
            tip_idx = (260.0, 190.0)
            tip_mid = (295.0, 185.0)
            tip_pnk = (375.0, 230.0)
        elif pinch_target == "purple":  # Pinky
            tip_pnk = (touch_pt[0] + 6.0, touch_pt[1] + 4.0)
            tip_idx = (260.0, 190.0)
            tip_mid = (295.0, 185.0)
            tip_rng = (335.0, 195.0)

    lms = [
        wrist,
        cmc_thumb, mcp_thumb, ip_thumb, tip_thumb,
        mcp_idx, pip_idx, dip_idx, tip_idx,
        mcp_mid, pip_mid, dip_mid, tip_mid,
        mcp_rng, pip_rng, dip_rng, tip_rng,
        mcp_pnk, pip_pnk, dip_pnk, tip_pnk
    ]

    if noise > 0.0:
        lms = [(p[0] + np.random.uniform(-noise, noise), p[1] + np.random.uniform(-noise, noise)) for p in lms]

    return [(int(p[0]), int(p[1])) for p in lms]


def test_command_fist_x2():
    """Test 1: Fist x2 fires close_active_window exactly once."""
    print("\n--- TEST 1: Fist x2 (close_active_window) ---")
    ctrl = HandGestureController()
    ctrl.enabled = True
    ctrl.close_confirm_duration = 0.05  # Fast confirm for test speed
    config.CLOSE_WINDOW_REQUIRE_CONFIRM = False

    triggered = []

    # Sequence: Open hand (3f) -> Fist (6f) -> Open (6f) -> Fist (6f)
    frames = (
        [("open", None)] * 4 +
        [("fist", None)] * 8 +
        [("open", None)] * 8 +
        [("fist", None)] * 8 +
        [("open", None)] * 4
    )

    for h_type, p_tgt in frames:
        lms = make_landmarks(h_type, p_tgt)
        key, msg = ctrl.process_hand_landmarks(lms)
        if key:
            triggered.append(key)
        time.sleep(0.03)

    print(f"[RESULT] Fist x2 triggers: {triggered}")
    assert len(triggered) == 1, f"Expected exactly 1 trigger, got {len(triggered)}"
    assert triggered[0] == "fist x2", f"Expected 'fist x2', got {triggered[0]}"
    print("[PASS] Fist x2 command fired exactly once!")


def test_command_thumb_middle_screenshot():
    """Test 2: Thumb + Middle pinch x2 (red+green x2) fires screenshot exactly once."""
    print("\n--- TEST 2: Thumb + Middle Pinch x2 -> Screenshot ---")
    ctrl = HandGestureController()
    ctrl.enabled = True

    triggered = []

    # Sequence: Open -> Pinch Green -> Open -> Pinch Green -> Open
    frames = (
        [("open", None)] * 3 +
        [("pinch", "green")] * 4 +
        [("open", None)] * 4 +
        [("pinch", "green")] * 4 +
        [("open", None)] * 4
    )

    for h_type, p_tgt in frames:
        lms = make_landmarks(h_type, p_tgt)
        key, msg = ctrl.process_hand_landmarks(lms)
        if key:
            triggered.append((key, msg))
        time.sleep(0.03)

    print(f"[RESULT] Thumb+Middle triggers: {triggered}")
    assert len(triggered) == 1, f"Expected exactly 1 trigger, got {len(triggered)}"
    assert triggered[0][0] == "red+green x2", f"Expected 'red+green x2', got {triggered[0][0]}"
    assert ctrl.commands[triggered[0][0]]["action"] == "screenshot"
    print("[PASS] Thumb + Middle pinch x2 triggered screenshot exactly once!")


def test_command_thumb_index_alt_tab():
    """Test 3: Thumb + Index pinch x2 (red+yellow x2) fires switch_window (Alt+Tab)."""
    print("\n--- TEST 3: Thumb + Index Pinch x2 -> switch_window (Alt+Tab) ---")
    ctrl = HandGestureController()
    ctrl.enabled = True

    triggered = []

    # Sequence: Open -> Pinch Yellow -> Open -> Pinch Yellow -> Open
    frames = (
        [("open", None)] * 3 +
        [("pinch", "yellow")] * 4 +
        [("open", None)] * 4 +
        [("pinch", "yellow")] * 4 +
        [("open", None)] * 4
    )

    for h_type, p_tgt in frames:
        lms = make_landmarks(h_type, p_tgt)
        key, msg = ctrl.process_hand_landmarks(lms)
        if key:
            triggered.append((key, msg))
        time.sleep(0.03)

    print(f"[RESULT] Thumb+Index triggers: {triggered}")
    assert len(triggered) == 1, f"Expected exactly 1 trigger, got {len(triggered)}"
    assert triggered[0][0] == "red+yellow x2", f"Expected 'red+yellow x2', got {triggered[0][0]}"
    assert ctrl.commands[triggered[0][0]]["action"] == "switch_window"
    print("[PASS] Thumb + Index pinch x2 triggered switch_window exactly once!")


def test_command_thumb_ring_brave():
    """Test 4: Thumb + Ring pinch x2 (red+blue x2) fires open_brave."""
    print("\n--- TEST 4: Thumb + Ring Pinch x2 -> open_brave ---")
    ctrl = HandGestureController()
    ctrl.enabled = True

    triggered = []

    # Sequence: Open -> Pinch Blue -> Open -> Pinch Blue -> Open
    frames = (
        [("open", None)] * 3 +
        [("pinch", "blue")] * 4 +
        [("open", None)] * 4 +
        [("pinch", "blue")] * 4 +
        [("open", None)] * 4
    )

    for h_type, p_tgt in frames:
        lms = make_landmarks(h_type, p_tgt)
        key, msg = ctrl.process_hand_landmarks(lms)
        if key:
            triggered.append((key, msg))
        time.sleep(0.03)

    print(f"[RESULT] Thumb+Ring triggers: {triggered}")
    assert len(triggered) == 1, f"Expected exactly 1 trigger, got {len(triggered)}"
    assert triggered[0][0] == "red+blue x2", f"Expected 'red+blue x2', got {triggered[0][0]}"
    assert ctrl.commands[triggered[0][0]]["action"] == "open_brave"
    print("[PASS] Thumb + Ring pinch x2 triggered open_brave exactly once!")


def test_command_thumb_pinky_settings():
    """Test 5: Thumb + Pinky pinch x2 (red+purple x2) fires open_settings."""
    print("\n--- TEST 5: Thumb + Pinky Pinch x2 -> open_settings ---")
    ctrl = HandGestureController()
    ctrl.enabled = True

    triggered = []

    # Sequence: Open -> Pinch Purple -> Open -> Pinch Purple -> Open
    frames = (
        [("open", None)] * 3 +
        [("pinch", "purple")] * 4 +
        [("open", None)] * 4 +
        [("pinch", "purple")] * 4 +
        [("open", None)] * 4
    )

    for h_type, p_tgt in frames:
        lms = make_landmarks(h_type, p_tgt)
        key, msg = ctrl.process_hand_landmarks(lms)
        if key:
            triggered.append((key, msg))
        time.sleep(0.03)

    print(f"[RESULT] Thumb+Pinky triggers: {triggered}")
    assert len(triggered) == 1, f"Expected exactly 1 trigger, got {len(triggered)}"
    assert triggered[0][0] == "red+purple x2", f"Expected 'red+purple x2', got {triggered[0][0]}"
    assert ctrl.commands[triggered[0][0]]["action"] == "open_settings"
    print("[PASS] Thumb + Pinky pinch x2 triggered open_settings exactly once!")


def test_static_ok_sign_rejection():
    """Test 6: Static OK sign held for 25 frames never triggers any pinch command."""
    print("\n--- TEST 6: Static OK Sign Rejection ---")
    ctrl = HandGestureController()
    ctrl.enabled = True

    triggered = []
    # Continuous OK sign held for 30 frames
    for _ in range(30):
        lms = make_landmarks("ok_sign")
        key, _ = ctrl.process_hand_landmarks(lms)
        if key:
            triggered.append(key)
        time.sleep(0.02)

    dbg = ctrl.get_debug_info()
    print(f"[DEBUG] OK Sign Detected: {dbg['is_ok_sign']}, Finger States: {dbg['finger_states']}")
    assert dbg['is_ok_sign'] is True, "Expected is_ok_sign to be True"
    assert len(triggered) == 0, f"Expected 0 triggers for static OK sign, got {triggered}"
    print("[PASS] Static OK sign held continuously triggered 0 commands!")


def test_raised_middle_finger_rejection():
    """Test 7: Raised Middle Finger held for 25 frames never triggers any command."""
    print("\n--- TEST 7: Raised Middle Finger Rejection ---")
    ctrl = HandGestureController()
    ctrl.enabled = True

    triggered = []
    for _ in range(30):
        lms = make_landmarks("middle_finger")
        key, _ = ctrl.process_hand_landmarks(lms)
        if key:
            triggered.append(key)
        time.sleep(0.02)

    dbg = ctrl.get_debug_info()
    print(f"[DEBUG] Middle Finger Gesture: {dbg['is_middle_finger_gesture']}")
    assert dbg['is_middle_finger_gesture'] is True, "Expected is_middle_finger_gesture to be True"
    assert len(triggered) == 0, f"Expected 0 triggers for raised middle finger, got {triggered}"
    print("[PASS] Raised middle finger gesture triggered 0 commands!")


def test_fist_cancel_on_open_hand():
    """Test 8: Fist x2 countdown cancelled immediately if hand opens."""
    print("\n--- TEST 8: Fist x2 Cancel On Open Hand ---")
    ctrl = HandGestureController()
    ctrl.enabled = True
    config.CLOSE_WINDOW_REQUIRE_CONFIRM = True
    ctrl.close_confirm_duration = 1.0

    # Trigger fist x2 countdown
    frames = (
        [("fist", None)] * 8 +
        [("open", None)] * 8 +
        [("fist", None)] * 8
    )
    for h_type, p_tgt in frames:
        lms = make_landmarks(h_type, p_tgt)
        ctrl.process_hand_landmarks(lms)
        time.sleep(0.03)

    assert ctrl.pending_close_active is True, "Expected pending_close_active to be True before cancel"

    # User opens hand to cancel
    lms_open = make_landmarks("open")
    key, msg = ctrl.process_hand_landmarks(lms_open)

    assert ctrl.pending_close_active is False, "Expected pending_close_active to become False after hand opened"
    assert "cancelled" in msg.lower(), f"Expected cancel message, got {msg}"
    print(f"[PASS] Fist close confirmation successfully cancelled: '{msg}'")


def generate_replay_clip_and_run_pipeline():
    """Test 9: End-to-end deterministic replay test with main.py."""
    print("\n--- TEST 9: End-to-End Pipeline Execution with --replay ---")
    clip_path = str(config.RECORDINGS_DIR / "test_gesture_session.mp4")
    os.makedirs(os.path.dirname(clip_path), exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(clip_path, fourcc, 30.0, (config.FRAME_WIDTH, config.FRAME_HEIGHT))

    # Generate 30 frames of synthetic visual frame
    for i in range(30):
        frame = np.full((config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), (25, 25, 30), dtype=np.uint8)
        # Draw simulated hand skeleton
        cv2.circle(frame, (320, 240), 40, (180, 190, 220), -1)
        for offset in [-24, -12, 0, 12, 24]:
            cv2.line(frame, (320 + offset, 230), (320 + offset, 160), (180, 190, 220), 5)
        out.write(frame)
    out.release()

    cmd = [
        sys.executable,
        "main.py",
        "--replay", clip_path,
        "--frames", "25"
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    print(f"[TEST PIPELINE] Return code: {res.returncode}")
    if res.returncode != 0:
        print("[TEST ERROR STDERR]:", res.stderr)
        sys.exit(res.returncode)

    assert "Application exited cleanly" in res.stdout
    print("[PASS] Full application pipeline ran cleanly in replay mode with exit code 0!")


def run_all_tests():
    print("=" * 76)
    print("      GESTURE ENGINE AUTOMATED REPLAY & REGRESSION TEST SUITE (PHASE 1)")
    print("=" * 76)

    test_command_fist_x2()
    test_command_thumb_middle_screenshot()
    test_command_thumb_index_alt_tab()
    test_command_thumb_ring_brave()
    test_command_thumb_pinky_settings()
    test_static_ok_sign_rejection()
    test_raised_middle_finger_rejection()
    test_fist_cancel_on_open_hand()
    generate_replay_clip_and_run_pipeline()

    print("\n" + "=" * 76)
    print("  >>> ALL 9 PHASE 1 GESTURE & REPLAY TESTS PASSED DETERMINISTICALLY! <<<")
    print("=" * 76 + "\n")


if __name__ == "__main__":
    run_all_tests()
