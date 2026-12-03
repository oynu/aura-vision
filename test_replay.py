"""
test_replay.py
Automated test suite verifying the Record / Replay system (Step 0).
Generates a deterministic test video clip and verifies pipeline execution via --replay.
"""

import os
import sys
import subprocess
import cv2
import numpy as np

import config


def generate_test_video(output_path: str, duration_sec: int = 2, fps: int = 30):
    """Generates a synthetic 640x480 video with simulated hand, object, and face shapes."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, float(fps), (config.FRAME_WIDTH, config.FRAME_HEIGHT))

    total_frames = duration_sec * fps
    for i in range(total_frames):
        frame = np.full((config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), (30, 30, 35), dtype=np.uint8)

        # Draw a simulated face (skin oval)
        fcx, fcy = 320, 180
        cv2.ellipse(frame, (fcx, fcy), (55, 75), 0, 0, 360, (180, 195, 235), -1)
        # Eyes
        cv2.circle(frame, (fcx - 20, fcy - 15), 6, (60, 40, 40), -1)
        cv2.circle(frame, (fcx + 20, fcy - 15), 6, (60, 40, 40), -1)
        # Mouth (smile)
        cv2.ellipse(frame, (fcx, fcy + 30), (22, 12), 0, 0, 180, (50, 50, 160), 2)

        # Draw a moving hand shape (wrist + palm + fingers)
        hx = int(180 + 120 * np.sin(2 * np.pi * i / total_frames))
        hy = 340
        # Palm
        cv2.circle(frame, (hx, hy), 35, (170, 190, 230), -1)
        # 5 fingers
        for f_idx, offset in enumerate([-28, -14, 0, 14, 28]):
            cv2.line(frame, (hx + offset, hy - 15), (hx + offset, hy - 65), (170, 190, 230), 8)

        # Draw an object (e.g. sharpie / marker)
        ox = 450
        oy = 300
        cv2.rectangle(frame, (ox, oy), (ox + 20, oy + 90), (0, 180, 240), -1)
        cv2.rectangle(frame, (ox, oy - 20), (ox + 20, oy), (20, 20, 20), -1)

        out.write(frame)

    out.release()
    print(f"[TEST] Generated synthetic test session: {output_path} ({total_frames} frames)")


def run_replay_test():
    """Runs main.py on the recorded test clip with --replay flag."""
    clip_path = str(config.RECORDINGS_DIR / "test_session_clip.mp4")
    generate_test_video(clip_path, duration_sec=1, fps=30)

    print("\n[TEST] Launching pipeline with deterministic --replay flag...")
    cmd = [
        sys.executable,
        "main.py",
        "--replay", clip_path,
        "--frames", "25"
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    print(f"[TEST] Exit code: {result.returncode}")
    print("[TEST] Pipeline Output:")
    print(result.stdout[-800:] if len(result.stdout) > 800 else result.stdout)

    if result.returncode != 0:
        print("[TEST ERROR] Pipeline exited with error:")
        print(result.stderr)
        sys.exit(result.returncode)

    assert "REPLAY MODE" in result.stdout or "Playing deterministic" in result.stdout
    assert "Application exited cleanly" in result.stdout
    print("\n[PASS] Replay test completed deterministically with code 0!")


if __name__ == "__main__":
    run_replay_test()
