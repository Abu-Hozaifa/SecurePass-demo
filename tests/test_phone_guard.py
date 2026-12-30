"""Tests for modules/phone_guard.py (consecutive-frame rule, one event per episode, model loading)."""
import argparse
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.phone_guard import (DEFAULT_PHONE_MODEL, PHONE_REASON, PhoneGuard,  # noqa: E402
                                 PhoneModelMissing, add_phone_args, build_phone_guard,
                                 mediapipe_phone_detector)

FRAME = np.zeros((480, 640, 3), np.uint8)
PHONE = [(0.9, (100, 100, 80, 160))]


def scripted(*per_call):
    it = iter(per_call)
    return lambda frame: next(it)


class PhoneGuardLogicTests(unittest.TestCase):
    def test_single_frame_does_not_reject(self):
        g = PhoneGuard(scripted(PHONE, [], PHONE), min_frames=2, every=1)
        self.assertTrue(all(g.check(FRAME).ok for _ in range(3)))

    def test_two_consecutive_frames_reject_with_reason(self):
        g = PhoneGuard(scripted(PHONE, PHONE), min_frames=2, every=1)
        self.assertTrue(g.check(FRAME).ok)
        v = g.check(FRAME)
        self.assertFalse(v.ok)
        self.assertEqual(v.reason, "phone detected")
        self.assertEqual(PHONE_REASON, "phone detected")
        self.assertEqual(v.score, 0.9)
        self.assertEqual(v.box, (100, 100, 80, 160))

    def test_new_event_only_on_first_rejected_frame(self):
        g = PhoneGuard(scripted(PHONE, PHONE, PHONE, [], PHONE, PHONE), min_frames=2, every=1,
                       clear_frames=1)
        flags = [g.check(FRAME).new_event for _ in range(6)]
        self.assertEqual(flags, [False, True, False, False, False, True])

    def test_highest_score_phone_is_reported(self):
        g = PhoneGuard(scripted([(0.6, (0, 0, 10, 10)), (0.95, (5, 5, 20, 20))]), min_frames=1, every=1)
        v = g.check(FRAME)
        self.assertFalse(v.ok)
        self.assertEqual(v.score, 0.95)
        self.assertEqual(v.box, (5, 5, 20, 20))

    def test_reset_clears_streak(self):
        g = PhoneGuard(scripted(PHONE, PHONE), min_frames=2, every=1)
        g.check(FRAME)
        g.reset()
        self.assertTrue(g.check(FRAME).ok)


class PhoneGuardFrameSkipTests(unittest.TestCase):
    def test_detector_runs_every_nth_frame_and_verdict_is_reused(self):
        calls = []

        def detect(frame):
            calls.append(1)
            return PHONE

        g = PhoneGuard(detect, min_frames=2, every=2)
        verdicts = [g.check(FRAME) for _ in range(4)]
        self.assertEqual(len(calls), 2)                       # frames 1 and 3 only
        self.assertEqual([v.ok for v in verdicts], [True, True, False, False])
        self.assertEqual([v.new_event for v in verdicts], [False, False, True, False])

    def test_reset_restarts_frame_skip(self):
        calls = []
        g = PhoneGuard(lambda f: calls.append(1) or [], min_frames=2, every=3)
        g.check(FRAME)
        g.reset()
        g.check(FRAME)
        self.assertEqual(len(calls), 2)


class PhoneModelTests(unittest.TestCase):
    def test_missing_model_raises(self):
        with self.assertRaises(PhoneModelMissing):
            mediapipe_phone_detector("models/does_not_exist.tflite")

    def test_real_model_on_blank_frame_finds_nothing(self):
        if not Path(DEFAULT_PHONE_MODEL).is_file():
            self.skipTest("phone model not downloaded")
        self.assertEqual(mediapipe_phone_detector()(FRAME), [])

    def test_model_loads_after_facemesh_extractor(self):
        # attendance.py builds the FaceMesh/Hands extractor before the phone guard; the legacy
        # MediaPipe solutions change how the Tasks API resolves model paths.
        if not Path(DEFAULT_PHONE_MODEL).is_file():
            self.skipTest("phone model not downloaded")
        from modules.face_features import FeatureExtractor, MediaPipeUnavailable
        try:
            extractor = FeatureExtractor()
        except MediaPipeUnavailable:
            self.skipTest("MediaPipe solutions not available")
        try:
            self.assertEqual(mediapipe_phone_detector()(FRAME), [])
        finally:
            extractor.close()

    def test_build_phone_guard_respects_flag(self):
        p = argparse.ArgumentParser()
        add_phone_args(p)
        self.assertIsNone(build_phone_guard(p.parse_args(["--no-phone-guard"])))
        self.assertEqual(p.parse_args([]).phone_threshold, 0.5)


if __name__ == "__main__":
    unittest.main()
