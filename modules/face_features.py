"""Face / hand measurements used by the liveness challenge and screen guard.

Pure geometry functions (no MediaPipe needed, fully unit-testable) plus an optional
MediaPipe-based extractor:
  * eye aspect ratio (EAR)       -> blink & live eye micro-movement while looking straight
  * hand_near_face (bool)        -> detects a hand holding a phone/photo near the face box
  * head yaw & pitch ratios      -> 4-direction head pose (left / right / up / down)
"""
from dataclasses import dataclass
from typing import Optional, Sequence, Set, Tuple

import numpy as np

# MediaPipe FaceMesh (468-point) indices
RIGHT_EYE = (33, 160, 158, 133, 153, 144)     # outer, upper1, upper2, inner, lower2, lower1
LEFT_EYE = (362, 385, 387, 263, 373, 380)
MOUTH_UPPER, MOUTH_LOWER, MOUTH_LEFT, MOUTH_RIGHT = 13, 14, 78, 308
NOSE_TIP = 1
SIDE_LEFT, SIDE_RIGHT, FOREHEAD, CHIN = 234, 454, 10, 152   # image left/right, near the ears


@dataclass
class Features:
    """Per-frame optional measurements; None means 'not measured / not available'."""
    ear: Optional[float] = None            # mean eye aspect ratio (~0.25-0.35 open, <0.15 closed)
    mouth: Optional[float] = None          # kept for backward compatibility
    fingers: Optional[int] = None          # kept for backward compatibility
    hand_near_face: bool = False           # True if a hand is detected holding a phone/photo near the face
    pose: Optional[Tuple[float, float]] = None   # (yaw, pitch) in degrees from the 3D mesh
    mesh: Optional[np.ndarray] = None            # (468, 2) mesh points in pixels, for drawing


# ------------------------------------------------------------------ head pose (5 landmarks)
def yaw_ratio(landmarks: np.ndarray) -> float:
    """Horizontal nose offset from the eye midpoint / eye distance (+ = nose toward image right)."""
    right_eye, left_eye, nose = landmarks[0], landmarks[1], landmarks[2]
    eye_dist = float(np.linalg.norm(left_eye - right_eye))
    if eye_dist < 1e-6:
        return 0.0
    return float((nose[0] - (right_eye[0] + left_eye[0]) / 2.0) / eye_dist)


def pitch_ratio(landmarks: np.ndarray) -> float:
    """(nose_y - eye_mid_y) / (mouth_mid_y - eye_mid_y).

    About 0.5 facing the camera (varies per person, so always compare to a baseline).
    Looking UP makes it smaller (nose rises toward the eyes); looking DOWN makes it larger.
    """
    eye_y = (landmarks[0][1] + landmarks[1][1]) / 2.0
    mouth_y = (landmarks[3][1] + landmarks[4][1]) / 2.0
    span = mouth_y - eye_y
    if abs(span) < 1e-6:
        return 0.5
    return float((landmarks[2][1] - eye_y) / span)


def head_pose(points: np.ndarray) -> Tuple[float, float]:
    """(yaw, pitch) in degrees from 3D FaceMesh points (x, y, z in pixels; -z is toward the camera).

    + yaw = nose toward image right, + pitch = looking down (same signs as the two ratios above).
    """
    right = points[SIDE_RIGHT] - points[SIDE_LEFT]
    down = points[CHIN] - points[FOREHEAD]
    forward = -np.cross(right, down)
    return (float(np.degrees(np.arctan2(forward[0], -forward[2]))),
            float(np.degrees(np.arctan2(forward[1], -forward[2]))))


# ------------------------------------------------------------------ eyes / mouth (FaceMesh)
def eye_aspect_ratio(p: Sequence[Sequence[float]]) -> float:
    """EAR from 6 eye points ordered outer, upper1, upper2, inner, lower2, lower1."""
    p = np.asarray(p, dtype=np.float64)
    horiz = np.linalg.norm(p[0] - p[3])
    if horiz < 1e-9:
        return 0.0
    vert = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    return float(vert / (2.0 * horiz))


def mouth_open_ratio(upper: Sequence[float], lower: Sequence[float],
                     left: Sequence[float], right: Sequence[float]) -> float:
    """Inner-lip gap divided by mouth width."""
    width = float(np.linalg.norm(np.asarray(left, float) - np.asarray(right, float)))
    if width < 1e-9:
        return 0.0
    return float(np.linalg.norm(np.asarray(upper, float) - np.asarray(lower, float)) / width)


def mesh_features(points: np.ndarray) -> Tuple[float, float]:
    """(mean EAR, mouth ratio) from an (N, 2+) array of FaceMesh points in pixels."""
    ear = (eye_aspect_ratio(points[list(RIGHT_EYE), :2]) +
           eye_aspect_ratio(points[list(LEFT_EYE), :2])) / 2.0
    mouth = mouth_open_ratio(points[MOUTH_UPPER, :2], points[MOUTH_LOWER, :2],
                             points[MOUTH_LEFT, :2], points[MOUTH_RIGHT, :2])
    return float(ear), float(mouth)


# ------------------------------------------------------------------ hand near face border
FINGERS = ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))


def count_extended_fingers(points: np.ndarray) -> int:
    """Count extended index/middle/ring/pinky fingers (kept for unit test compatibility)."""
    pts = np.asarray(points, dtype=np.float64)[:, :2]
    wrist = pts[0]
    count = 0
    for _mcp, pip, tip in FINGERS:
        if np.linalg.norm(pts[tip] - wrist) > 1.15 * np.linalg.norm(pts[pip] - wrist):
            count += 1
    return count


def is_hand_holding_near_face(hand_points: np.ndarray, box: Tuple[int, int, int, int],
                              margin: float = 0.25) -> bool:
    """True if at least 5 hand landmarks fall within a tight margin around the face box."""
    pts = np.asarray(hand_points, dtype=np.float64)[:, :2]
    x, y, w, h = box
    x1, y1 = x - margin * w, y - margin * h
    x2, y2 = x + (1.0 + margin) * w, y + (1.0 + margin) * h
    inside = (pts[:, 0] >= x1) & (pts[:, 0] <= x2) & (pts[:, 1] >= y1) & (pts[:, 1] <= y2)
    return int(np.sum(inside)) >= 5


# ------------------------------------------------------------------ MediaPipe wrapper
class MediaPipeUnavailable(RuntimeError):
    """MediaPipe is not installed or its legacy 'solutions' API is missing."""


class FeatureExtractor:
    """Runs MediaPipe FaceMesh (for blink/eye dynamics) and Hands (to catch a hand holding a phone)."""

    def __init__(self):
        try:
            import mediapipe as mp
            solutions = mp.solutions
            self._face = solutions.face_mesh.FaceMesh(
                static_image_mode=False, max_num_faces=1, refine_landmarks=False,
                min_detection_confidence=0.5, min_tracking_confidence=0.5)
            self._hands = solutions.hands.Hands(
                static_image_mode=False, max_num_hands=2, model_complexity=0,
                min_detection_confidence=0.55, min_tracking_confidence=0.5)
        except Exception as exc:
            raise MediaPipeUnavailable(str(exc)) from exc

    def extract(self, frame_bgr: np.ndarray, box: Tuple[int, int, int, int],
                needs: Set[str]) -> Features:
        feats = Features()
        if not needs:
            return feats
        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if "mesh" in needs:
            res = self._face.process(rgb)
            if res.multi_face_landmarks:
                lm = res.multi_face_landmarks[0].landmark
                pts3d = np.array([[p.x * w, p.y * h, p.z * w] for p in lm], dtype=np.float64)
                pts = pts3d[:, :2]
                x, y, bw, bh = box
                nx, ny = pts[NOSE_TIP]
                if x - 0.25 * bw <= nx <= x + 1.25 * bw and y - 0.25 * bh <= ny <= y + 1.25 * bh:
                    feats.ear, feats.mouth = mesh_features(pts)
                    feats.pose, feats.mesh = head_pose(pts3d), pts
        if "hands" in needs or "hand_guard" in needs:
            res = self._hands.process(rgb)
            if res.multi_hand_landmarks:
                for hand_lm in res.multi_hand_landmarks:
                    pts = np.array([[p.x * w, p.y * h] for p in hand_lm.landmark], dtype=np.float64)
                    if is_hand_holding_near_face(pts, box):
                        feats.hand_near_face = True
                    if "hands" in needs and feats.fingers is None:
                        feats.fingers = count_extended_fingers(pts)
            elif "hands" in needs:
                feats.fingers = 0
        return feats

    def close(self) -> None:
        self._face.close()
        self._hands.close()
