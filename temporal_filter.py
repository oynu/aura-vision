"""
temporal_filter.py
Anti-flickering and temporal stability framework for computer vision pipelines.
Includes:
- One Euro Filter for adaptive low-latency landmark and box smoothing.
- Sliding-window velocity estimator (replaces volatile frame-to-frame differencing).
- Hysteresis TemporalStateMachine (CANDIDATE -> CONFIRMED -> RELEASING -> IDLE).
- N-of-M majority voting filter for discrete labels.
All comments and symbols in English.
"""

from collections import deque
import math
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np


class OneEuroFilter:
    """
    One Euro Filter: An adaptive low-pass filter for noisy signals.
    Minimizes jitter at low speeds while eliminating lag at high speeds.
    Can filter scalar values, 1D arrays, and landmark lists.
    """

    def __init__(
        self,
        freq: float = 30.0,
        mincutoff: float = 1.0,
        beta: float = 0.007,
        dcutoff: float = 1.0
    ):
        self.freq = max(1.0, freq)
        self.mincutoff = mincutoff
        self.beta = beta
        self.dcutoff = dcutoff
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    def _alpha(self, cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-5))

    def filter(self, x: Union[float, np.ndarray], timestamp: Optional[float] = None) -> Union[float, np.ndarray]:
        t = timestamp if timestamp is not None else time.time()
        x_arr = np.asarray(x, dtype=np.float32)

        if self.x_prev is None:
            self.x_prev = x_arr
            self.dx_prev = np.zeros_like(x_arr)
            self.t_prev = t
            return x

        dt = max(t - self.t_prev, 1e-4)
        self.t_prev = t

        # Compute filtered derivative
        dx = (x_arr - self.x_prev) / dt
        edx = self.dx_prev + self._alpha(self.dcutoff, dt) * (dx - self.dx_prev)
        self.dx_prev = edx

        # Compute adaptive cutoff frequency
        cutoff = self.mincutoff + self.beta * np.abs(edx)
        if isinstance(cutoff, np.ndarray):
            cutoff = np.mean(cutoff)

        # Filter the signal
        a = self._alpha(cutoff, dt)
        x_filtered = self.x_prev + a * (x_arr - self.x_prev)
        self.x_prev = x_filtered

        if isinstance(x, (int, float)):
            return float(x_filtered)
        return x_filtered

    def reset(self):
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None


class SlidingWindowVelocity:
    """
    Computes robust velocity over a sliding temporal window of positions
    using least-squares or linear displacement, avoiding single-frame jitter.
    """

    def __init__(self, window_size: int = 6):
        self.window = deque(maxlen=window_size)

    def update(self, pos: Union[float, Tuple[float, float], np.ndarray], timestamp: Optional[float] = None) -> float:
        t = timestamp if timestamp is not None else time.time()
        pos_arr = np.asarray(pos, dtype=np.float32)
        self.window.append((t, pos_arr))

        if len(self.window) < 2:
            return 0.0

        t_start, p_start = self.window[0]
        t_end, p_end = self.window[-1]
        dt = t_end - t_start

        if dt < 1e-4:
            return 0.0

        dist = float(np.linalg.norm(p_end - p_start))
        return dist / dt

    def reset(self):
        self.window.clear()


class TemporalStateMachine:
    """
    Hysteresis-driven state machine for actions, labels, expressions, and gestures.
    States:
      - 'IDLE': Signal is below entry threshold.
      - 'CANDIDATE': Signal exceeds enter_threshold, waiting for confirmation duration.
      - 'CONFIRMED': Sustained signal confirmed, guaranteed to remain active for min_display_time.
      - 'RELEASING': Signal dropped below exit_threshold, in grace period before reverting to IDLE.
    """

    STATE_IDLE = "IDLE"
    STATE_CANDIDATE = "CANDIDATE"
    STATE_CONFIRMED = "CONFIRMED"
    STATE_RELEASING = "RELEASING"

    def __init__(
        self,
        name: str,
        enter_threshold: float = 0.65,
        exit_threshold: float = 0.40,
        confirm_duration: float = 0.45,
        min_display_time: float = 1.0,
        grace_period: float = 0.35,
        ema_alpha: float = 0.25
    ):
        self.name = name
        self.enter_threshold = enter_threshold
        self.exit_threshold = exit_threshold
        self.confirm_duration = confirm_duration
        self.min_display_time = min_display_time
        self.grace_period = grace_period
        self.ema_alpha = ema_alpha

        self.state = self.STATE_IDLE
        self.raw_score = 0.0
        self.smoothed_score = 0.0
        self.first_update = True

        self.candidate_start_time = 0.0
        self.confirmed_start_time = 0.0
        self.release_start_time = 0.0

    def update(self, raw_score: float, timestamp: Optional[float] = None) -> bool:
        """
        Updates filter with raw score.
        Returns True if state is CONFIRMED (or RELEASING within display guarantee).
        """
        now = timestamp if timestamp is not None else time.time()
        self.raw_score = float(raw_score)

        if self.first_update:
            self.smoothed_score = self.raw_score
            self.first_update = False
        else:
            self.smoothed_score = (self.ema_alpha * self.raw_score) + ((1.0 - self.ema_alpha) * self.smoothed_score)

        if self.state == self.STATE_IDLE:
            if self.smoothed_score >= self.enter_threshold:
                self.state = self.STATE_CANDIDATE
                self.candidate_start_time = now

        elif self.state == self.STATE_CANDIDATE:
            if self.smoothed_score < self.exit_threshold:
                self.state = self.STATE_IDLE
            elif (now - self.candidate_start_time) >= self.confirm_duration:
                self.state = self.STATE_CONFIRMED
                self.confirmed_start_time = now

        elif self.state == self.STATE_CONFIRMED:
            # Check if signal drops below exit threshold
            if self.smoothed_score < self.exit_threshold:
                self.state = self.STATE_RELEASING
                self.release_start_time = now

        elif self.state == self.STATE_RELEASING:
            if self.smoothed_score >= self.enter_threshold:
                # Recovered before expiration
                self.state = self.STATE_CONFIRMED
            else:
                elapsed_display = now - self.confirmed_start_time
                elapsed_release = now - self.release_start_time
                # Expire only after min_display_time AND grace_period
                if elapsed_display >= self.min_display_time and elapsed_release >= self.grace_period:
                    self.state = self.STATE_IDLE

        return self.is_active(now)

    def is_active(self, timestamp: Optional[float] = None) -> bool:
        now = timestamp if timestamp is not None else time.time()
        if self.state == self.STATE_CONFIRMED:
            return True
        if self.state == self.STATE_RELEASING:
            return (now - self.confirmed_start_time) < self.min_display_time
        return False

    def get_debug_dict(self) -> dict:
        return {
            "name": self.name,
            "state": self.state,
            "raw": round(self.raw_score, 3),
            "smoothed": round(self.smoothed_score, 3),
            "enter_th": self.enter_threshold,
            "exit_th": self.exit_threshold
        }


class MajorityVotingFilter:
    """N-of-M temporal voting filter for discrete labels."""

    def __init__(self, window_size: int = 7, min_votes: int = 4, default: Any = None):
        self.window = deque(maxlen=window_size)
        self.min_votes = min_votes
        self.default = default
        self.current_label = default

    def update(self, label: Any) -> Any:
        self.window.append(label)
        counts: Dict[Any, int] = {}
        for item in self.window:
            counts[item] = counts.get(item, 0) + 1

        top_label, top_count = max(counts.items(), key=lambda x: x[1])
        if top_count >= self.min_votes:
            self.current_label = top_label
        elif self.current_label is None:
            self.current_label = self.default

        return self.current_label

    def reset(self):
        self.window.clear()
        self.current_label = self.default
