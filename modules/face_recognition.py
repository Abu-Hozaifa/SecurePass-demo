"""Face recognition module (Milestone 2).

Uses SFace (OpenCV Zoo, Apache-2.0) through cv2.FaceRecognizerSF. It aligns a
face using the 5 YuNet landmarks and returns a 128-D embedding. Two faces are
compared with cosine similarity (higher = more alike).
"""
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from modules.face_detection import DetectedFace, FaceDetectorError


def face_to_row(face: DetectedFace) -> np.ndarray:
    """Rebuild the YuNet row (x, y, w, h, 5 landmarks, score) that SFace expects."""
    row = np.zeros(15, dtype=np.float32)
    row[:4] = face.box
    row[4:14] = face.landmarks.reshape(-1)
    row[14] = face.confidence
    return row


class SFaceRecognizer:
    """Turns a detected face into a normalized 128-D embedding."""

    def __init__(self, model_path: str):
        path = Path(model_path)
        if not path.is_file():
            raise FaceDetectorError(
                f"Recognition model not found: {path}\nSee models/README.md for how to download it.")
        if not hasattr(cv2, "FaceRecognizerSF"):
            raise FaceDetectorError("This OpenCV version lacks FaceRecognizerSF. "
                                    "Install opencv-python 4.8 or newer.")
        try:
            self._rec = cv2.FaceRecognizerSF.create(str(path), "")
        except cv2.error as exc:
            raise FaceDetectorError(f"Could not load recognition model: {exc}") from exc

    def align(self, frame: np.ndarray, face: DetectedFace) -> Optional[np.ndarray]:
        """112x112 crop aligned on the 5 landmarks (what SFace actually sees), or None."""
        try:
            return self._rec.alignCrop(frame, face_to_row(face))
        except cv2.error:
            return None

    def embed_aligned(self, aligned: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Embedding of an already aligned crop (lets enrollment check sharpness first)."""
        if aligned is None:
            return None
        try:
            feat = self._rec.feature(aligned).reshape(-1).astype(np.float32)
        except cv2.error:
            return None
        norm = np.linalg.norm(feat)
        return feat / norm if norm > 0 else None

    def embed(self, frame: np.ndarray, face: DetectedFace) -> Optional[np.ndarray]:
        """Return an L2-normalized embedding of shape (128,), or None on failure."""
        return self.embed_aligned(self.align(frame, face))

