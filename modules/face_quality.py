"""Face quality gates for recognition accuracy (pure functions, unit-tested).

Two gates, both using only the YuNet box / 5 landmarks (+ the aligned crop for sharpness):

* enrollment_check  - strict. A bad template (blurry, tiny, turned) lowers every later
                      genuine score of that student, so it is refused at capture time.
* recognition_check - lenient. Only rejects frames that are likely to produce a WRONG
                      match: strongly turned heads and very small faces. Measured on the
                      repo's own screenshots, a head turned to yaw 0.46 scored 0.390 against
                      a different enrolled student (above the 0.363 threshold), whereas
                      frontal frames of the same person scored 0.26 or less against them.

Threshold notes (measured on sample webcam frames, see the evaluation notes):
  * sharpness  = variance of the Laplacian of the 112x112 aligned crop. Sharp webcam
                 frames gave 431-1000+; genuine scores only started to drop at Gaussian blur
                 sigma 3 (sharpness ~30). Enrollment requires >= 40.
  * face size  = genuine scores were stable down to ~40 px face width and fell at 30 px.
                 Enrollment asks for 80 px (the student is sitting at the camera);
                 recognition only refuses < 40 px.
  * yaw ratio  = modules.face_features.yaw_ratio. The liveness challenge counts |yaw| >=
                 0.25 as a deliberate head turn, so enrollment allows 0.20 and recognition
                 0.30 (a little looser than "turned", so normal head motion is not refused).
"""
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from modules.face_detection import DetectedFace
from modules.face_features import pitch_ratio, yaw_ratio

# Enrollment (strict)
ENROLL_MIN_FACE_PX = 80
ENROLL_MIN_CONFIDENCE = 0.85
ENROLL_MAX_YAW = 0.20
ENROLL_PITCH_RANGE = (0.35, 0.85)    # frontal faces measured 0.52-0.64
ENROLL_MAX_ROLL_DEG = 20.0
ENROLL_MIN_SHARPNESS = 40.0
# A new enrollment sample must resemble the samples already captured in the session
# (same person, not a bad crop). Genuine template pairs in data/embeddings.json were
# 0.62-0.98; different people 0.20-0.29.
ENROLL_MIN_SELF_SIMILARITY = 0.50

# Recognition (lenient)
RECOG_MIN_FACE_PX = 40
RECOG_MAX_YAW = 0.30


@dataclass
class QualityResult:
    ok: bool
    reason: str = ""


def roll_degrees(landmarks: np.ndarray) -> float:
    """In-plane tilt of the eye line in degrees (0 = level)."""
    dx, dy = landmarks[1] - landmarks[0]
    return float(np.degrees(np.arctan2(dy, dx)))


def sharpness(aligned_bgr: Optional[np.ndarray]) -> float:
    """Variance of the Laplacian of the aligned face crop (higher = sharper)."""
    if aligned_bgr is None or aligned_bgr.size == 0:
        return 0.0
    gray = aligned_bgr if aligned_bgr.ndim == 2 else cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def landmark_problem(face: DetectedFace) -> Optional[str]:
    """Return a reason string if the 5 landmarks are geometrically implausible, else None.

    Order (YuNet): 0 right eye, 1 left eye, 2 nose, 3 right mouth, 4 left mouth, where the
    subject's right eye appears on the image left.
    """
    lm = np.asarray(face.landmarks, dtype=np.float64)
    if lm.shape != (5, 2) or not np.all(np.isfinite(lm)):
        return "bad landmarks"
    x, y, w, h = face.box
    if w <= 0 or h <= 0:
        return "bad box"
    mx, my = 0.15 * w, 0.15 * h          # landmarks may sit slightly outside a tight box
    if np.any(lm[:, 0] < x - mx) or np.any(lm[:, 0] > x + w + mx) or \
       np.any(lm[:, 1] < y - my) or np.any(lm[:, 1] > y + h + my):
        return "landmarks outside face"
    if lm[0, 0] >= lm[1, 0] or lm[3, 0] >= lm[4, 0]:
        return "landmarks out of order"
    eye_y = (lm[0, 1] + lm[1, 1]) / 2.0
    mouth_y = (lm[3, 1] + lm[4, 1]) / 2.0
    if not eye_y < lm[2, 1] < mouth_y:
        return "landmarks out of order"
    if np.linalg.norm(lm[1] - lm[0]) < 0.25 * w:     # frontal faces measured ~0.45
        return "eyes too close (turned face?)"
    return None


def enrollment_check(face: DetectedFace, aligned_bgr: Optional[np.ndarray] = None) -> QualityResult:
    """Strict gate for enrollment samples. aligned_bgr enables the blur check."""
    x, y, w, h = face.box
    if min(w, h) < ENROLL_MIN_FACE_PX:
        return QualityResult(False, f"face too small ({min(w, h)} px), move closer")
    if face.confidence < ENROLL_MIN_CONFIDENCE:
        return QualityResult(False, f"face unclear (confidence {face.confidence:.2f})")
    bad = landmark_problem(face)
    if bad:
        return QualityResult(False, bad)
    yaw = yaw_ratio(face.landmarks)
    if abs(yaw) > ENROLL_MAX_YAW:
        return QualityResult(False, f"face the camera (yaw {yaw:+.2f})")
    pitch = pitch_ratio(face.landmarks)
    if not ENROLL_PITCH_RANGE[0] <= pitch <= ENROLL_PITCH_RANGE[1]:
        return QualityResult(False, f"keep your head level (pitch {pitch:.2f})")
    roll = roll_degrees(face.landmarks)
    if abs(roll) > ENROLL_MAX_ROLL_DEG:
        return QualityResult(False, f"head tilted ({roll:+.0f} deg)")
    if aligned_bgr is not None:
        s = sharpness(aligned_bgr)
        if s < ENROLL_MIN_SHARPNESS:
            return QualityResult(False, f"too blurry (sharpness {s:.0f}), hold still")
    return QualityResult(True)


def recognition_check(face: DetectedFace) -> QualityResult:
    """Lenient gate: refuse frames likely to give a wrong-identity match."""
    x, y, w, h = face.box
    if min(w, h) < RECOG_MIN_FACE_PX:
        return QualityResult(False, "move closer")
    if landmark_problem(face):
        return QualityResult(False, "face the camera")
    if abs(yaw_ratio(face.landmarks)) > RECOG_MAX_YAW:
        return QualityResult(False, "face the camera")
    return QualityResult(True)


def consistent_with_session(embedding: np.ndarray, session: list,
                            min_similarity: float = ENROLL_MIN_SELF_SIMILARITY) -> bool:
    """True if a new enrollment embedding resembles the samples captured so far."""
    if not session:
        return True
    mean = np.mean(np.asarray(session, dtype=np.float32), axis=0)
    norm = np.linalg.norm(mean)
    if norm == 0:
        return True
    return float(np.dot(embedding, mean / norm)) >= min_similarity
