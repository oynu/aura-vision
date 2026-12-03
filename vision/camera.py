"""
vision/camera.py
Decoupled background camera & replay capture manager.
Provides latest-frame-only access with Condition signaling (zero duplicate frame spinning),
runtime camera/resolution reconfiguration, privacy pause, auto-reconnect, and measured FPS.
"""

from collections import deque
import threading
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np


class CameraManager:
    """Thread-safe camera and video-replay capture service."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        mirror: bool = True,
        replay_path: Optional[str] = None,
        pace_replay: bool = True,
        loop_replay: bool = True,
    ):
        self.camera_index = int(camera_index)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.mirror = bool(mirror)
        self.replay_path = replay_path
        self.pace_replay = bool(pace_replay)
        self.loop_replay = bool(loop_replay)

        self._cond = threading.Condition()
        self._running = False
        self._paused = False
        self._reconfig_requested = False
        self._thread: Optional[threading.Thread] = None

        self._cap = None
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_seq: int = 0
        self._latest_ts: float = 0.0
        self._latest_size: Tuple[int, int] = (self.width, self.height)
        self._status: str = "Initializing"
        self._last_error: str = ""
        self._eof_reached: bool = False

        self._fps_timestamps: deque = deque(maxlen=45)
        self._cached_cameras: Optional[List[int]] = None

    @property
    def status(self) -> str:
        with self._cond:
            return self._status

    @property
    def is_paused(self) -> bool:
        with self._cond:
            return self._paused

    @property
    def frame_size(self) -> Tuple[int, int]:
        with self._cond:
            return self._latest_size

    def get_camera_fps(self) -> float:
        with self._cond:
            if self._paused or len(self._fps_timestamps) < 2:
                return 0.0
            dt = self._fps_timestamps[-1] - self._fps_timestamps[0]
            if dt <= 1e-4:
                return 0.0
            # Guard stale FPS if camera disconnected recently
            if (time.perf_counter() - self._fps_timestamps[-1]) > 1.5:
                return 0.0
            return (len(self._fps_timestamps) - 1) / dt

    def start(self) -> "CameraManager":
        if self._running:
            return self
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, name="CameraCapture", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._release_cap()

    def set_paused(self, paused: bool) -> None:
        with self._cond:
            self._paused = bool(paused)
            if self._paused:
                self._status = "Paused (Privacy)"
            elif self.replay_path:
                self._status = "Replay"
            else:
                self._status = "Connected" if self._cap is not None else "Reconnecting"
            self._cond.notify_all()

    def set_mirror(self, mirror: bool) -> None:
        with self._cond:
            self.mirror = bool(mirror)

    def reconfigure(self, camera_index: int, width: int, height: int, fps: int = 30) -> None:
        with self._cond:
            self.camera_index = int(camera_index)
            self.width = int(width)
            self.height = int(height)
            self.fps = int(fps)
            self._reconfig_requested = True
            self._fps_timestamps.clear()
            self._status = "Reconfiguring"
            self._cond.notify_all()

    def enumerate_cameras(self, max_idx: int = 4, force_refresh: bool = False) -> List[int]:
        if self._cached_cameras is not None and not force_refresh:
            return list(self._cached_cameras)
        found: List[int] = []
        active_idx = self.camera_index
        for idx in range(max_idx):
            if idx == active_idx and self._cap is not None and self._cap.isOpened():
                found.append(idx)
                continue
            cap = None
            try:
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                if cap.isOpened():
                    found.append(idx)
            except Exception:
                pass
            finally:
                if cap is not None:
                    cap.release()
        if not found:
            found = [active_idx]
        self._cached_cameras = found
        return list(found)

    def get_latest(self) -> Tuple[int, float, Optional[np.ndarray], Tuple[int, int]]:
        with self._cond:
            return self._latest_seq, self._latest_ts, self._latest_frame, self._latest_size

    def wait_for_frame(
        self,
        last_seq: int,
        timeout: float = 0.05,
    ) -> Tuple[int, float, Optional[np.ndarray], Tuple[int, int]]:
        with self._cond:
            if self._latest_seq <= last_seq and self._running:
                self._cond.wait(timeout=timeout)
            return self._latest_seq, self._latest_ts, self._latest_frame, self._latest_size

    def _release_cap(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def _open_source(self) -> bool:
        self._release_cap()
        if self.replay_path:
            cap = cv2.VideoCapture(str(self.replay_path))
            if cap.isOpened():
                self._cap = cap
                fps = cap.get(cv2.CAP_PROP_FPS)
                if fps and 1.0 <= fps <= 120.0:
                    self._replay_fps = float(fps)
                else:
                    self._replay_fps = float(self.fps or 30.0)
                with self._cond:
                    self._status = "Replay"
                    self._last_error = ""
                return True
            with self._cond:
                self._status = "Replay Error"
                self._last_error = f"Could not open {self.replay_path}"
            return False

        # Live webcam: try DSHOW MJPG first, then MSMF, then default
        backends = [cv2.CAP_DSHOW]
        if hasattr(cv2, "CAP_MSMF"):
            backends.append(cv2.CAP_MSMF)
        backends.append(0)

        for backend in backends:
            try:
                cap = cv2.VideoCapture(self.camera_index, backend) if backend != 0 else cv2.VideoCapture(self.camera_index)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    try:
                        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    except Exception:
                        pass
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                    cap.set(cv2.CAP_PROP_FPS, self.fps)
                    ok, test_frame = cap.read()
                    if ok and test_frame is not None:
                        self._cap = cap
                        ah, aw = test_frame.shape[:2]
                        with self._cond:
                            self._latest_size = (aw, ah)
                            self._status = "Connected"
                            self._last_error = ""
                        return True
                    cap.release()
            except Exception as exc:
                self._last_error = str(exc)

        with self._cond:
            self._status = "Disconnected"
        return False

    def _capture_loop(self) -> None:
        self._open_source()
        next_replay_t = time.perf_counter()

        while self._running:
            with self._cond:
                paused = self._paused
                reconfig = self._reconfig_requested
                self._reconfig_requested = False

            if reconfig:
                self._open_source()
                next_replay_t = time.perf_counter()
                continue

            if paused:
                time.sleep(0.05)
                next_replay_t = time.perf_counter()
                continue

            if self._cap is None or not self._cap.isOpened():
                with self._cond:
                    self._status = "Reconnecting"
                time.sleep(1.0)
                if self._running:
                    self._open_source()
                continue

            if self.replay_path and self.pace_replay:
                now = time.perf_counter()
                wait_s = next_replay_t - now
                if wait_s > 0.001:
                    time.sleep(min(wait_s, 0.05))
                    if wait_s > 0.05:
                        continue
                next_replay_t = time.perf_counter() + (1.0 / max(1.0, getattr(self, "_replay_fps", 30.0)))

            ret, frame = self._cap.read()
            if not ret or frame is None:
                if self.replay_path:
                    if self.loop_replay:
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        next_replay_t = time.perf_counter()
                        continue
                    with self._cond:
                        self._eof_reached = True
                        self._status = "Replay Ended"
                        self._cond.notify_all()
                    break
                # Webcam dropped frame or unplugged
                self._release_cap()
                with self._cond:
                    self._status = "Reconnecting"
                time.sleep(0.5)
                continue

            if self.replay_path and (frame.shape[1] != self.width or frame.shape[0] != self.height):
                frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)

            if self.mirror and not self.replay_path:
                frame = cv2.flip(frame, 1)

            ts = time.perf_counter()
            h, w = frame.shape[:2]
            with self._cond:
                if self._paused:
                    continue
                self._latest_frame = frame
                self._latest_seq += 1
                self._latest_ts = ts
                self._latest_size = (w, h)
                self._status = "Replay" if self.replay_path else "Connected"
                self._fps_timestamps.append(ts)
                self._cond.notify_all()
