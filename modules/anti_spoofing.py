"""Passive anti-spoofing / liveness module (Milestone 3).

Uses MiniFASNetV2 (Minivision "Silent-Face-Anti-Spoofing", Apache-2.0), exported
to ONNX. Input: the face region cropped at 2.7x the detected box, resized to
80x80 (BGR, raw 0-255 floats). Output: 3 logits; softmax index 1 = real face,
the others = spoof (print / screen replay).

This is a single-frame texture-based check. It reduces, but does not eliminate,
spoofing (e.g. high-quality screens or masks may still pass).
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from modules.face_detection import DetectedFace, FaceDetectorError

try:
    import onnxruntime as ort
except ImportError:  # handled in __init__ with a clear message
    ort = None


@dataclass
class LivenessResult:
    is_real: bool
    real_score: float   # softmax probability of "real", 0..1


def crop_face(frame: np.ndarray, box: Tuple[int, int, int, int],
              scale: float = 2.7, size: int = 80) -> np.ndarray:
    """Crop a square-ish region around the face (same logic as Silent-Face)."""
    src_h, src_w = frame.shape[:2]
    x, y, w, h = box
    w, h = max(w, 1), max(h, 1)
    scale = min((src_h - 1) / h, (src_w - 1) / w, scale)
    new_w, new_h = w * scale, h * scale
    cx, cy = x + w / 2, y + h / 2
    x1 = max(0, int(cx - new_w / 2))
    y1 = max(0, int(cy - new_h / 2))
    x2 = min(src_w - 1, int(cx + new_w / 2))
    y2 = min(src_h - 1, int(cy + new_h / 2))
    region = frame[y1:y2 + 1, x1:x2 + 1]
    return cv2.resize(region, (size, size))


SPOOF_THRESHOLD = 0.5     # mean "real" score an attempt needs by the end
SPOOF_EARLY = 0.3         # mean score this low is rejected without waiting for the end
SPOOF_REASON = "spoof detected: photo / video / screen"


class SpoofScore:
    """Averages the model's score over one attempt, so a single bad frame decides nothing.

    The limits come from our own webcam trials (one laptop, two people). Most live attempts
    averaged 0.87 or more, but one real face averaged 0.66 over its first frames, so 0.7 was
    too strict. Nearly all attack attempts averaged below 0.3. These are not general figures;
    re-check them on another camera or in other lighting.
    """

    def __init__(self, threshold: float = SPOOF_THRESHOLD, min_frames: int = 15):
        self.threshold = threshold
        self.min_frames = min_frames
        self.reset()

    def reset(self) -> None:
        self._scores = []

    def add(self, score: float) -> None:
        self._scores.append(score)

    @property
    def mean(self) -> Optional[float]:
        return float(np.mean(self._scores)) if self._scores else None

    @property
    def is_spoof(self) -> bool:
        """Enough frames seen and they look fake: reject without waiting for the challenge."""
        return (len(self._scores) >= self.min_frames
                and self.mean < min(SPOOF_EARLY, self.threshold))

    @property
    def is_real(self) -> bool:
        """Required at the end of an attempt, however short it was."""
        return bool(self._scores) and self.mean >= self.threshold


class LivenessDetector:
    """Decides whether a detected face is a live person or a spoof."""

    def __init__(self, model_path: str, threshold: float = 0.5, use_gpu: bool = True):
        if ort is None:
            raise FaceDetectorError("onnxruntime is not installed. "
                                    "Run: pip install -r requirements.txt")
        path = Path(model_path)
        if not path.is_file():
            raise FaceDetectorError(
                f"Anti-spoofing model not found: {path}\nSee models/README.md for how to download it.")
        providers = ["CPUExecutionProvider"]
        if use_gpu and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        try:
            self._sess = ort.InferenceSession(str(path), providers=providers)
        except Exception as exc:
            raise FaceDetectorError(f"Could not load anti-spoofing model: {exc}") from exc
        self._input = self._sess.get_inputs()[0].name
        self.threshold = threshold

    def check(self, frame: np.ndarray, face: DetectedFace) -> Optional[LivenessResult]:
        """Return a LivenessResult, or None if the face region is unusable."""
        crop = crop_face(frame, face.box)
        if crop.size == 0:
            return None
        blob = crop.astype(np.float32).transpose(2, 0, 1)[None]   # (1, 3, 80, 80), BGR, 0-255
        logits = self._sess.run(None, {self._input: blob})[0][0]
        e = np.exp(logits - logits.max())
        real = float((e / e.sum())[1])
        return LivenessResult(is_real=real >= self.threshold, real_score=real)

