"""
qt_ui.py
Compatibility & launcher facade delegating to the rebuilt Liquid Glass desktop UI (vision.ui.main_window).
"""

import argparse
import sys

from vision.ui.main_window import VisionMainWindow, run_app

# Preserve backwards-compatible symbol name
PalantirMainWindow = VisionMainWindow


def run_qt_app(args=None) -> int:
    """Launch the PySide6 desktop GUI application."""
    if args is not None and not getattr(args, "replay", None) and getattr(args, "video", None):
        args.replay = args.video
    return run_app(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AURA Vision — Real-Time Computer Vision Platform")
    parser.add_argument("--cam", type=int, default=None, help="Camera index")
    parser.add_argument("--replay", type=str, default=None, help="Path to video clip for replay")
    parser.add_argument("--video", type=str, default=None, help="Path to video file")
    parser.add_argument("--frames", type=int, default=0, help="Auto-close after N frames (0 = run continuously)")
    cli_args = parser.parse_args()
    sys.exit(run_qt_app(cli_args))
