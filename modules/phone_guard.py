"""Phone guard: reject immediately when a cell phone is visible anywhere in the frame.

Uses the MediaPipe Tasks ObjectDetector with EfficientDet-Lite0 (COCO "cell phone" class).
The decision logic lives in PhoneGuard and takes any detect function, so it can be tested
without a camera or the model. Nothing is saved: frames are only passed to the detector.

    add_phone_args(parser)            # --no-phone-guard, --phone-threshold
    guard = build_phone_guard(args)   # None when disabled
    verdict = guard.check(frame_bgr)  # verdict.ok False -> reject with verdict.reason
"""
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np

PHONE_REASON = "phone detected"
PHONE_WARNING = "A phone in view is rejected even if you are present - please keep your phone aside."
DEFAULT_PHONE_MODEL = "models/efficientdet_lite0.tflite"

Box = Tuple[int, int, int, int]
DetectFn = Callable[[np.ndarray], List[Tuple[float, Box]]]


class PhoneModelMissing(RuntimeError):
    """The phone detection model file is not present."""


@dataclass
class PhoneVerdict:
    ok: bool
    reason: str = ""
    score: float = 0.0
    box: Optional[Box] = None
    new_event: bool = False       # True only on the first rejected frame of a phone episode


class PhoneGuard:
    """Rejects once a phone is seen in `min_frames` consecutive detector runs.

    The detector runs on every `every`-th frame (it costs ~50 ms on a laptop CPU, which would
    otherwise lower the frame rate the liveness challenge depends on); frames in between
    reuse the last verdict, with new_event cleared so an episode is logged only once.
    An episode ends after `clear_frames` detector runs in a row without a phone, so a
    flickering detection is not logged again and again.
    """

    def __init__(self, detect_fn: DetectFn, min_frames: int = 2, every: int = 2,
                 clear_frames: int = 5):
        self.detect_fn = detect_fn
        self.min_frames = min_frames
        self.every = max(1, every)
        self.clear_frames = clear_frames
        self.reset()

    def reset(self) -> None:
        self._streak = 0
        self._clear = 0
        self._reported = False
        self._frame = 0
        self._last = PhoneVerdict(True)

    def check(self, frame_bgr: np.ndarray) -> PhoneVerdict:
        self._frame += 1
        if (self._frame - 1) % self.every:
            last = self._last
            return PhoneVerdict(last.ok, last.reason, last.score, last.box, new_event=False)
        self._last = self._run(frame_bgr)
        return self._last

    def _run(self, frame_bgr: np.ndarray) -> PhoneVerdict:
        phones = self.detect_fn(frame_bgr)
        if not phones:
            self._streak = 0
            self._clear += 1
            if self._clear >= self.clear_frames:
                self._reported = False
            return PhoneVerdict(True)
        self._streak += 1
        self._clear = 0
        score, box = max(phones, key=lambda p: p[0])
        if self._streak < self.min_frames:
            return PhoneVerdict(True, score=score, box=box)
        new_event, self._reported = not self._reported, True
        return PhoneVerdict(False, PHONE_REASON, score, box, new_event=new_event)


def mediapipe_phone_detector(model_path: str = DEFAULT_PHONE_MODEL,
                             score_threshold: float = 0.5) -> DetectFn:
    """Build a detect function returning [(score, (x, y, w, h)), ...] for phones in a BGR frame."""
    if not Path(model_path).is_file():
        raise PhoneModelMissing(f"phone model not found: {model_path} - see models/README.md, "
                                "or run with --no-phone-guard")
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision

    # Pass the model bytes, not the path: once the legacy MediaPipe solutions (FaceMesh/Hands)
    # are created, the Tasks API resolves file paths against the site-packages folder.
    options = vision.ObjectDetectorOptions(
        base_options=mp_tasks.BaseOptions(model_asset_buffer=Path(model_path).read_bytes()),
        running_mode=vision.RunningMode.IMAGE, score_threshold=score_threshold,
        category_allowlist=["cell phone"], max_results=5)
    detector = vision.ObjectDetector.create_from_options(options)

    def detect(frame_bgr: np.ndarray) -> List[Tuple[float, Box]]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        out = []
        for d in result.detections:
            b = d.bounding_box
            out.append((float(d.categories[0].score), (b.origin_x, b.origin_y, b.width, b.height)))
        return out

    return detect


def _score_threshold(text: str) -> float:
    value = float(text)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError("must be above 0 and at most 1")
    return value


def add_phone_args(p) -> None:
    g = p.add_argument_group("phone guard")
    g.add_argument("--no-phone-guard", action="store_true",
                   help="disable the phone guard (any phone in view is rejected by default)")
    g.add_argument("--phone-threshold", type=_score_threshold, default=0.5,
                   help="phone detector score threshold (lower = catches more, more false alarms)")


def build_phone_guard(args) -> Optional[PhoneGuard]:
    if args.no_phone_guard:
        return None
    return PhoneGuard(mediapipe_phone_detector(DEFAULT_PHONE_MODEL, args.phone_threshold))
