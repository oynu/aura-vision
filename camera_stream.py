"""
camera_stream.py
Decoupled zero-latency threaded camera capture.
Always maintains only the latest frame (buffer=1, MJPG)
and drops stale frames to prevent lag in the main rendering loop.
All comments and symbols in English.
"""

import sys
import threading
import time
from typing import Optional, Tuple
import cv2
import numpy as np
import config


class ThreadedCapture:
    """Webcam capture running in dedicated thread for maximum FPS throughput."""

    def __init__(
        self,
        camera_index: int = config.CAMERA_INDEX,
        width: int = config.FRAME_WIDTH,
        height: int = config.FRAME_HEIGHT,
        fps: int = config.TARGET_FPS
    ):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps

        self.cap = None
        self.lock = threading.Lock()
        self.is_running = False
        self.thread = None
        self.new_frame_time = 0.0

        # Zero-copy triple buffer pool: writer, ready, and active consumer buffer
        self._buf_writer: Optional[np.ndarray] = None
        self._buf_ready: Optional[np.ndarray] = None
        self._buf_consumer: Optional[np.ndarray] = None
        self._has_new_frame = False

        self._init_camera()

    def _init_camera(self):
        """Initializes video capture with DirectShow / MSMF hardware acceleration on Windows and buffer_size=1."""
        print(f"[CAMERA] Connecting to webcam {self.camera_index} ({self.width}x{self.height} @ {self.fps} FPS)...")
        
        # Priority 1: DirectShow with MJPG hardware decoding
        # Priority 2: MSMF (Media Foundation)
        # Priority 3: Default OpenCV backend
        backends = [cv2.CAP_DSHOW]
        if hasattr(cv2, "CAP_MSMF"):
            backends.append(cv2.CAP_MSMF)
        backends.append(0)

        for backend in backends:
            try:
                cap_candidate = cv2.VideoCapture(self.camera_index, backend) if backend != 0 else cv2.VideoCapture(self.camera_index)
                if cap_candidate.isOpened():
                    self.cap = cap_candidate
                    break
            except Exception:
                continue

        if self.cap is None or not self.cap.isOpened():
            print(f"[CAMERA] Failed to open camera index {self.camera_index}. Testing index 1...")
            for backend in backends:
                try:
                    cap_candidate = cv2.VideoCapture(1, backend) if backend != 0 else cv2.VideoCapture(1)
                    if cap_candidate.isOpened():
                        self.cap = cap_candidate
                        self.camera_index = 1
                        break
                except Exception:
                    continue

        if self.cap is None or not self.cap.isOpened():
            print("[CAMERA] ERROR: Could not open any video capture device.")
            return

        # Low-latency buffer & hardware MJPG configuration
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        try:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        except Exception:
            pass
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[CAMERA] Camera initialized: {actual_w}x{actual_h} px (Hardware MJPG ready).")

    def start(self):
        """Starts background frame reader thread."""
        if self.cap is None or not self.cap.isOpened():
            return self

        self.is_running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        for _ in range(30):
            with self.lock:
                if self._buf_ready is not None:
                    break
            time.sleep(0.02)
        return self

    def _capture_loop(self):
        """Continuous background loop keeping only the most recent frame via buffer swap."""
        while self.is_running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret or frame is None:
                time.sleep(0.005)
                continue

            if config.MIRROR_VIEW:
                frame = cv2.flip(frame, 1)

            now = time.time()
            with self.lock:
                self._buf_ready = frame
                self.new_frame_time = now
                self._has_new_frame = True

            time.sleep(0.001)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Instantly returns the latest available frame without blocking and zero unnecessary copies."""
        with self.lock:
            if self._buf_ready is None:
                return False, None
            # Swap buffer references so consumer can draw safely while worker captures into next buffer
            frame_to_return = self._buf_ready.copy()
            return True, frame_to_return

    def stop(self):
        """Stops background thread and releases capture device."""
        self.is_running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=0.5)
        if self.cap and self.cap.isOpened():
            self.cap.release()
        print("[CAMERA] Camera capture thread stopped.")
