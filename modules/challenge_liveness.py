"""Challenge-based liveness: the user must sweep their head to a random side, then the other.

Uses only the 5 YuNet landmarks (right eye, left eye, nose, right mouth, left mouth).
A flat photo / printed picture / phone screen showing a still image cannot turn, and
single-frame landmark noise is rejected because each turn must be HELD for several
consecutive frames and cannot complete faster than a human head can move.
Two steps: first a random side, then the opposite side.

Direction is in IMAGE space (the preview is not mirrored): "right" = the nose moves
toward the right edge of the camera image, "left" = toward the left edge.
Limits: a live deepfake or a video of the person turning on cue could still pass.
"""
import random
from typing import Optional, Tuple

import numpy as np


def yaw_ratio(landmarks: np.ndarray) -> float:
    """Horizontal nose offset from the eye midpoint, relative to eye distance.

    ~0 when facing the camera; positive when the nose is toward image-right.
    """
    right_eye, left_eye, nose = landmarks[0], landmarks[1], landmarks[2]
    eye_dist = float(np.linalg.norm(left_eye - right_eye))
    if eye_dist < 1e-6:
        return 0.0
    return float((nose[0] - (right_eye[0] + left_eye[0]) / 2.0) / eye_dist)


class HeadTurnChallenge:
    """State machine: idle -> waiting_neutral -> challenge (2 steps) -> passed | failed."""

    def __init__(self, turn_threshold: float = 0.30, neutral_threshold: float = 0.12,
                 neutral_frames: int = 3, timeout: float = 5.0, hold_frames: int = 4,
                 min_step_time: float = 0.3, max_jump: float = 0.75,
                 rng: Optional[random.Random] = None):
        self.turn_threshold = turn_threshold
        self.neutral_threshold = neutral_threshold
        self.neutral_frames = neutral_frames
        self.timeout = timeout              # seconds allowed per step
        self.hold_frames = hold_frames      # consecutive frames the turn must be held
        self.min_step_time = min_step_time  # a step cannot complete faster than this
        self.max_jump = max_jump            # max face-centre move per frame, in face widths
        self._rng = rng or random.Random()
        self.state = "idle"
        self.direction = 0                  # current step: +1 = image right, -1 = image left
        self.step = 0                       # 0 or 1
        self.reason = ""
        self._first = 0
        self._neutral_count = 0
        self._hold = 0
        self._t0 = 0.0
        self._last_center: Optional[Tuple[float, float]] = None

    def start(self) -> None:
        self.state = "waiting_neutral"
        self.direction = 0
        self.step = 0
        self.reason = ""
        self._neutral_count = 0
        self._hold = 0
        self._last_center = None

    def reset(self) -> None:
        self.state = "idle"
        self.direction = 0
        self.step = 0
        self.reason = ""
        self._last_center = None

    @property
    def prompt(self) -> str:
        if self.state == "waiting_neutral":
            return "Look straight at the camera"
        if self.state == "challenge":
            side = "RIGHT" if self.direction > 0 else "LEFT"
            return f"Step {self.step + 1}/2: turn your head {side} and hold"
        return ""

    def _fail(self, reason: str) -> str:
        self.state, self.reason = "failed", reason
        return self.state

    def update(self, landmarks: np.ndarray, box: Tuple[int, int, int, int], now: float) -> str:
        """Feed one frame of the SAME tracked face. Returns the new state."""
        if self.state not in ("waiting_neutral", "challenge"):
            return self.state

        x, y, w, h = box
        center = (x + w / 2.0, y + h / 2.0)
        if self._last_center is not None:
            jump = float(np.hypot(center[0] - self._last_center[0], center[1] - self._last_center[1]))
            if jump > self.max_jump * max(w, 1):
                return self._fail("face changed or moved too fast")
        self._last_center = center

        yaw = yaw_ratio(landmarks)
        if self.state == "waiting_neutral":
            self._neutral_count = self._neutral_count + 1 if abs(yaw) < self.neutral_threshold else 0
            if self._neutral_count >= self.neutral_frames:
                self._first = self._rng.choice((-1, 1))
                self.direction, self.step = self._first, 0
                self._t0, self._hold = now, 0
                self.state = "challenge"
            return self.state

        if now - self._t0 > self.timeout:
            return self._fail("timed out")
        if self.direction * yaw >= self.turn_threshold:
            self._hold += 1
        else:
            self._hold = 0
        if self._hold >= self.hold_frames and now - self._t0 >= self.min_step_time:
            if self.step == 0:
                self.step, self.direction = 1, -self._first   # now sweep to the opposite side
                self._t0, self._hold = now, 0
            else:
                self.state = "passed"
        return self.state
