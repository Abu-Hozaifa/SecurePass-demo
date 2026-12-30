"""Tests for recognition-accuracy logic: quality gates, margin rule, threshold selection.

Run:  python -m unittest discover -s tests -p "test_*.py"
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from modules import face_quality as fq, metrics  # noqa: E402
from modules.face_detection import DetectedFace  # noqa: E402
from modules.face_store import FaceStore, decide  # noqa: E402


def frontal_face(x=100, y=100, w=160, h=200, conf=0.95, yaw_px=0.0, roll_px=0.0):
    """Synthetic frontal face resembling the measured YuNet output (eye distance ~0.45 w)."""
    cx = x + w / 2
    lm = np.array([
        [cx - 0.23 * w, y + 0.40 * h - roll_px],     # right eye (image left)
        [cx + 0.23 * w, y + 0.40 * h + roll_px],     # left eye
        [cx + yaw_px, y + 0.60 * h],                 # nose
        [cx - 0.20 * w, y + 0.75 * h],               # right mouth
        [cx + 0.20 * w, y + 0.75 * h],               # left mouth
    ], dtype=np.float32)
    return DetectedFace(box=(x, y, w, h), confidence=conf, landmarks=lm)


def unit(i, n=8):
    v = np.zeros(n, dtype=np.float32)
    v[i] = 1.0
    return v


class QualityGateTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.sharp = rng.integers(0, 255, (112, 112, 3), dtype=np.uint8)
        self.blurry = cv2.GaussianBlur(self.sharp, (0, 0), 6)

    def test_frontal_sharp_face_passes_both_gates(self):
        f = frontal_face()
        self.assertTrue(fq.enrollment_check(f, self.sharp).ok)
        self.assertTrue(fq.recognition_check(f).ok)

    def test_small_face_rejected(self):
        f = frontal_face(w=60, h=70)
        self.assertIn("small", fq.enrollment_check(f).reason)
        self.assertTrue(fq.recognition_check(f).ok)            # 60 px is fine for matching
        self.assertFalse(fq.recognition_check(frontal_face(w=30, h=36)).ok)

    def test_turned_face(self):
        mild = frontal_face(yaw_px=0.25 * 0.46 * 160)          # yaw ratio 0.25
        strong = frontal_face(yaw_px=0.40 * 0.46 * 160)        # yaw ratio 0.40
        self.assertFalse(fq.enrollment_check(mild).ok)
        self.assertTrue(fq.recognition_check(mild).ok)
        self.assertFalse(fq.recognition_check(strong).ok)

    def test_blur_rejected_only_at_enrollment(self):
        self.assertGreater(fq.sharpness(self.sharp), fq.ENROLL_MIN_SHARPNESS)
        self.assertLess(fq.sharpness(self.blurry), fq.ENROLL_MIN_SHARPNESS)
        self.assertIn("blurry", fq.enrollment_check(frontal_face(), self.blurry).reason)
        self.assertEqual(fq.sharpness(None), 0.0)

    def test_low_confidence_and_tilt(self):
        self.assertFalse(fq.enrollment_check(frontal_face(conf=0.6)).ok)
        self.assertIn("tilted", fq.enrollment_check(frontal_face(roll_px=30)).reason)

    def test_landmark_sanity(self):
        f = frontal_face()
        self.assertIsNone(fq.landmark_problem(f))
        swapped = frontal_face()
        swapped.landmarks[[0, 1]] = swapped.landmarks[[1, 0]]
        self.assertEqual(fq.landmark_problem(swapped), "landmarks out of order")
        outside = frontal_face()
        outside.landmarks[2] = (900, 900)
        self.assertEqual(fq.landmark_problem(outside), "landmarks outside face")
        nan = frontal_face()
        nan.landmarks[0, 0] = np.nan
        self.assertEqual(fq.landmark_problem(nan), "bad landmarks")
        self.assertFalse(fq.recognition_check(swapped).ok)

    def test_session_consistency(self):
        self.assertTrue(fq.consistent_with_session(unit(0), []))
        same = [unit(0), (0.9 * unit(0) + 0.436 * unit(1))]
        self.assertTrue(fq.consistent_with_session(unit(0), same))
        self.assertFalse(fq.consistent_with_session(unit(2), same))


class MarginDecisionTests(unittest.TestCase):
    def test_decide(self):
        data = {"A": {"name": "Alice"}, "B": {"name": "Bob"}}
        self.assertEqual(decide({"A": 0.80, "B": 0.30}, 0.363, 0.05, data), ("A", "Alice", 0.80))
        sid, name, best = decide({"A": 0.62, "B": 0.60}, 0.363, 0.05, data)   # near tie
        self.assertIsNone(sid)
        self.assertAlmostEqual(best, 0.62)
        self.assertIsNone(decide({"A": 0.30, "B": 0.10}, 0.363, 0.05, data)[0])
        self.assertEqual(decide({"A": 0.62, "B": 0.60}, 0.363, 0.0, data)[0], "A")
        self.assertEqual(decide({"A": 0.5}, 0.363, 0.05, data)[0], "A")      # single student
        self.assertEqual(decide({}, 0.363, 0.05), (None, None, -1.0))

    def test_store_match_uses_margin_and_max_template(self):
        tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        tmp.close()
        os.unlink(tmp.name)
        try:
            store = FaceStore(tmp.name)
            store.add("A", "Alice", [unit(0), unit(3)])
            store.add("B", "Bob", [unit(1)])
            probe = (0.72 * unit(0) + 0.69 * unit(1)).astype(np.float32)
            probe /= np.linalg.norm(probe)
            self.assertIsNone(store.match(probe, 0.363)[0])                   # ambiguous
            self.assertEqual(store.match(probe, 0.363, margin=0.0)[0], "A")
            self.assertEqual(store.match(unit(3), 0.363)[0], "A")             # second template
            s = store.scores(probe)
            self.assertAlmostEqual(s["A"], float(probe[0]), places=5)
        finally:
            if os.path.exists(tmp.name):
                os.unlink(tmp.name)


class ThresholdMetricTests(unittest.TestCase):
    def test_threshold_at_far(self):
        imp = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
        t0 = metrics.threshold_at_far(imp, 0.0)
        self.assertGreater(t0, 0.95)
        self.assertEqual(metrics.far_frr([], imp, t0)[0], 0.0)
        t1 = metrics.threshold_at_far(imp, 0.1)                 # may accept 1 of 10
        self.assertAlmostEqual(metrics.far_frr([], imp, t1)[0], 0.1)
        self.assertGreater(t1, 0.9)
        self.assertEqual(metrics.threshold_at_far([], 0.01), 0.0)
        self.assertEqual(metrics.threshold_at_far(imp, 1.0), 0.1)

    def test_identification_margin(self):
        gallery = {"A": [unit(0).tolist()], "B": [unit(1).tolist()]}
        tie = (unit(0) * 0.71 + unit(1) * 0.70).astype(np.float32)
        probes = [("A", unit(0)), ("A", tie), ("U", tie)]
        c0 = metrics.identification(probes, gallery, 0.5)
        self.assertEqual((c0["correct"], c0["unknown_accepted"]), (2, 1))
        c = metrics.identification(probes, gallery, 0.5, margin=0.05)
        self.assertEqual(c["correct"], 1)
        self.assertEqual(c["ambiguous"], 1)
        self.assertEqual(c["rejected"], 1)
        self.assertEqual(c["unknown_accepted"], 0)


ASSETS = ROOT / "reports" / "assets"
DET = ROOT / "models" / "face_detection_yunet_2023mar.onnx"


@unittest.skipUnless(DET.is_file() and (ASSETS / "fig_look_straight.jpeg").is_file(),
                     "model or recorded screenshots not available")
class RecordedFrameTests(unittest.TestCase):
    """Regression on the repo's recorded webcam screenshots (same person in all)."""

    def test_turned_frame_is_gated_frontal_frames_pass(self):
        from modules.face_detection import YuNetDetector
        det = YuNetDetector(str(DET))
        turned = det.detect(cv2.imread(str(ASSETS / "fig_look_straight.jpeg")))
        self.assertEqual(len(turned), 1)
        self.assertFalse(fq.recognition_check(turned[0]).ok)
        for name in ("fig_detection.jpeg", "fig_recognition.jpeg", "fig_minifas_real.jpeg"):
            faces = det.detect(cv2.imread(str(ASSETS / name)))
            self.assertEqual(len(faces), 1, name)
            self.assertTrue(fq.recognition_check(faces[0]).ok, name)
            self.assertTrue(fq.enrollment_check(faces[0]).ok, name)


if __name__ == "__main__":
    unittest.main()
