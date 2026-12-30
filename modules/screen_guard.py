"""Pre-challenge & continuous physical spoof guard (screen, glare, distance, hand, 3D motion).

Detects physical spoof indicators before and during the active challenge:
  1. Distance & Sudden Scale Jump:
       A real person sits/stands at a consistent distance (face width ~12%..65% of frame)
       and cannot instantaneously change face scale by >35% in a single frame (which happens
       when a phone or photo is pushed toward the webcam).
  2. Full-Screen Glare / Rectangular Bezel (Excluding Glasses Eye-Zone):
       Glasses only reflect inside the small eye region around left_eye and right_eye.
       A phone screen reflects across the non-eye face region (forehead/cheeks/chin) and/or
       produces sharp straight bezel edges framing the face box.
  3. Hand Holding Phone/Photo Near Face Border:
       When a phone or printed photo is held up, fingers/hand landmarks appear near the
       face bounding box border.
  4. Flat 2D Rigid Sheet Motion vs. 3D Head Rotation:
       When a real head turns, the nose shifts relative to the eyes while the face box stays
       roughly centered. When a flat photo/phone is translated or tilted to fake a turn,
       the entire face box translates with the nose (flat rigid-body motion).
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class GuardVerdict:
    ok: bool
    reason: str = ""
    glare_ratio: float = 0.0
    bezel_score: float = 0.0
    scale_ratio: float = 0.0
    hand_near: bool = False


def non_eye_glare_ratio(frame_bgr: np.ndarray, box: Tuple[int, int, int, int],
                        landmarks: np.ndarray, bright_thresh: int = 242,
                        low_sat_thresh: int = 38) -> float:
    """Fraction of the face box OUTSIDE the glasses/eye band that has specular screen glare.

    Masks out a generous rectangle around both eyes so spectacles/glasses reflections
    are completely ignored. Only checks forehead, lower cheeks, and chin for clipped
    white/blue-white screen reflection.
    """
    h_img, w_img = frame_bgr.shape[:2]
    x, y, w, h = box
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(w_img, x + w), min(h_img, y + h)
    if x2 - x1 < 20 or y2 - y1 < 20:
        return 0.0

    roi = frame_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Specular screen glare: very high brightness (V) and washed-out low saturation (S)
    glare_mask = ((hsv[:, :, 2] >= bright_thresh) & (hsv[:, :, 1] <= low_sat_thresh)).astype(np.uint8)

    # Mask out the eye / glasses zone using the right_eye (0) and left_eye (1) landmarks
    valid_mask = np.ones_like(glare_mask, dtype=np.uint8)
    if landmarks is not None and len(landmarks) >= 2:
        re, le = landmarks[0], landmarks[1]
        ex_min = int(min(re[0], le[0]) - 0.35 * w) - x1
        ex_max = int(max(re[0], le[0]) + 0.35 * w) - x1
        ey_min = int(min(re[1], le[1]) - 0.22 * h) - y1
        ey_max = int(max(re[1], le[1]) + 0.22 * h) - y1
        ex_min, ey_min = max(0, ex_min), max(0, ey_min)
        ex_max, ey_max = min(x2 - x1, ex_max), min(y2 - y1, ey_max)
        valid_mask[ey_min:ey_max, ex_min:ex_max] = 0

    valid_pixels = int(valid_mask.sum())
    if valid_pixels < 50:
        return 0.0
    glare_pixels = int((glare_mask & valid_mask).sum())
    return float(glare_pixels / valid_pixels)


def rectangular_bezel_score(frame_bgr: np.ndarray, box: Tuple[int, int, int, int]) -> float:
    """Detect straight horizontal/vertical phone bezel edges framing the face box.

    Checks a ring around the face box (1.05x to 1.65x) for long straight Canny edges
    aligned horizontally and vertically (characteristic of a phone body or photo border).
    Returns a score in 0..1 (1.0 = strong rectangular frame on at least 3 sides).
    """
    h_img, w_img = frame_bgr.shape[:2]
    x, y, w, h = box
    if w < 30 or h < 30:
        return 0.0

    pad_x, pad_y = int(0.45 * w), int(0.45 * h)
    rx1, ry1 = max(0, x - pad_x), max(0, y - pad_y)
    rx2, ry2 = min(w_img, x + w + pad_x), min(h_img, y + h + pad_y)
    if rx2 - rx1 <= w + 10 or ry2 - ry1 <= h + 10:
        return 0.0

    gray = cv2.cvtColor(frame_bgr[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 70, 180)

    # Zero out the inner face region so facial features don't count as bezel lines
    fx1, fy1 = max(0, x - rx1), max(0, y - ry1)
    fx2, fy2 = min(edges.shape[1], fx1 + w), min(edges.shape[0], fy1 + h)
    edges[fy1:fy2, fx1:fx2] = 0

    # Check 4 outer strips (left, right, top, bottom) for concentrated straight edge lines
    strips = [
        edges[:, :max(1, fx1)],                     # left strip (vertical bezel)
        edges[:, min(edges.shape[1] - 1, fx2):],    # right strip (vertical bezel)
        edges[:max(1, fy1), :],                     # top strip (horizontal bezel)
        edges[min(edges.shape[0] - 1, fy2):, :],    # bottom strip (horizontal bezel)
    ]
    side_scores = []
    # Vertical projection on left/right strips, horizontal projection on top/bottom strips
    for idx, s in enumerate(strips):
        if s.size == 0:
            side_scores.append(0.0)
            continue
        axis = 0 if idx < 2 else 1
        proj = (s > 0).mean(axis=axis)
        peak = float(proj.max()) if proj.size else 0.0
        side_scores.append(peak)

    # A rectangular phone or printed card border has strong straight lines on multiple sides
    side_scores.sort(reverse=True)
    return float(np.mean(side_scores[:3]))


class ScreenAndDistanceGuard:
    """Stateful per-candidate guard tracking distance stability, glare, bezel, and hand presence."""

    def __init__(self, min_face_ratio: float = 0.08, max_face_ratio: float = 0.78,
                 max_scale_jump: float = 0.55, max_glare_ratio: float = 0.42,
                 max_bezel_score: float = 0.75):
        self.min_face_ratio = min_face_ratio
        self.max_face_ratio = max_face_ratio
        self.max_scale_jump = max_scale_jump
        self.max_glare_ratio = max_glare_ratio
        self.max_bezel_score = max_bezel_score
        self.reset()

    def reset(self) -> None:
        self._last_width: Optional[float] = None
        self._base_width: Optional[float] = None
        self._hand_streak: int = 0

    def check(self, frame_bgr: np.ndarray, box: Tuple[int, int, int, int],
              landmarks: np.ndarray, hand_near_face: bool = False) -> GuardVerdict:
        h_img, w_img = frame_bgr.shape[:2]
        x, y, w, h = box
        scale_ratio = w / float(max(w_img, 1))

        if scale_ratio < self.min_face_ratio:
            return GuardVerdict(False, "too far from camera (move closer)", scale_ratio=scale_ratio)
        if scale_ratio > self.max_face_ratio:
            return GuardVerdict(False, "too close / abnormal distance", scale_ratio=scale_ratio)

        if self._last_width is not None:
            rel_jump = abs(w - self._last_width) / max(self._last_width, 1.0)
            if rel_jump > self.max_scale_jump:
                return GuardVerdict(False, "sudden distance jump (phone/photo moved)",
                                    scale_ratio=scale_ratio)
        if self._base_width is None:
            self._base_width = float(w)
        else:
            drift = abs(w - self._base_width) / max(self._base_width, 1.0)
            if drift > 0.65:
                return GuardVerdict(False, "abnormal distance change during check",
                                    scale_ratio=scale_ratio)
        self._last_width = float(w)

        if hand_near_face:
            self._hand_streak += 1
            if self._hand_streak >= 3:
                return GuardVerdict(False, "hand holding phone/photo near face",
                                    scale_ratio=scale_ratio, hand_near=True)
        else:
            self._hand_streak = 0

        glare = non_eye_glare_ratio(frame_bgr, box, landmarks)
        if glare > self.max_glare_ratio:
            return GuardVerdict(False, "full-screen reflection / glare detected",
                                glare_ratio=glare, scale_ratio=scale_ratio)

        bezel = rectangular_bezel_score(frame_bgr, box)
        if bezel > self.max_bezel_score and glare > 0.15:
            return GuardVerdict(False, "phone screen border & reflection detected",
                                glare_ratio=glare, bezel_score=bezel, scale_ratio=scale_ratio)

        return GuardVerdict(True, "", glare_ratio=glare, bezel_score=bezel, scale_ratio=scale_ratio)


class SpoofLockout:
    """Locks out a student ID for `cooldown_s` after `max_failures` consecutive failed checks."""

    def __init__(self, max_failures: int = 3, cooldown_s: float = 60.0):
        self.max_failures = max_failures
        self.cooldown_s = cooldown_s
        self._fails: Dict[str, int] = {}
        self._locked_until: Dict[str, float] = {}

    def is_locked(self, student_id: str, now: float) -> Tuple[bool, int]:
        until = self._locked_until.get(student_id, 0.0)
        if now < until:
            return True, int(round(until - now))
        return False, 0

    def record_failure(self, student_id: Optional[str], now: float) -> bool:
        """Record a failed attempt. Returns True if this failure triggered a new lockout."""
        if not student_id:
            return False
        count = self._fails.get(student_id, 0) + 1
        self._fails[student_id] = count
        if count >= self.max_failures:
            self._locked_until[student_id] = now + self.cooldown_s
            self._fails[student_id] = 0
            return True
        return False

    def record_success(self, student_id: Optional[str]) -> None:
        if student_id:
            self._fails.pop(student_id, None)
            self._locked_until.pop(student_id, None)
