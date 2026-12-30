"""Face detection module (Milestone 1).

Defines a common interface (BaseFaceDetector) so detectors can be swapped,
and one implementation: YuNet (deep-learning detector shipped with OpenCV,
loaded from an ONNX file). YuNet also gives 5 facial landmarks, which the
alignment step in later milestones will use.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class DetectedFace:
    """One detected face."""
    box: Tuple[int, int, int, int]      # x, y, width, height
    confidence: float                   # 0..1
    landmarks: np.ndarray               # (5, 2): right eye, left eye, nose, right mouth, left mouth


class FaceDetectorError(Exception):
    """Raised when the detector cannot be set up or run."""


class BaseFaceDetector:
    """Common interface: any detector must implement detect()."""

    def detect(self, frame: np.ndarray) -> List[DetectedFace]:
        raise NotImplementedError


class YuNetDetector(BaseFaceDetector):
    """YuNet face detector (OpenCV Zoo, MIT license)."""

    def __init__(self, model_path: str, score_threshold: float = 0.7,
                 nms_threshold: float = 0.3, top_k: int = 20):
        path = Path(model_path)
        if not path.is_file():
            raise FaceDetectorError(
                f"Detector model not found: {path}\n"
                "See models/README.md for how to download it."
            )
        if not hasattr(cv2, "FaceDetectorYN"):
            raise FaceDetectorError("This OpenCV version lacks FaceDetectorYN. "
                                    "Install opencv-python 4.8 or newer.")
        try:
            self._det = cv2.FaceDetectorYN.create(
                str(path), "", (320, 320), score_threshold, nms_threshold, top_k)
        except cv2.error as exc:
            raise FaceDetectorError(f"Could not load detector model: {exc}") from exc

    def detect(self, frame: np.ndarray) -> List[DetectedFace]:
        if frame is None or frame.size == 0:
            return []
        h, w = frame.shape[:2]
        self._det.setInputSize((w, h))
        _, rows = self._det.detect(frame)
        faces: List[DetectedFace] = []
        if rows is None:
            return faces
        for r in rows:
            x, y, bw, bh = (int(v) for v in r[:4])
            faces.append(DetectedFace(
                box=(x, y, bw, bh),
                confidence=float(r[14]),
                landmarks=r[4:14].reshape(5, 2).astype(np.float32),
            ))
        return faces
