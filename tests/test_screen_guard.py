"""Tests for modules/screen_guard.py (eye-excluded glare, distance jump, hand near face, lockout)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.face_features import is_hand_holding_near_face  # noqa: E402
from modules.screen_guard import (ScreenAndDistanceGuard, SpoofLockout,  # noqa: E402
                                  non_eye_glare_ratio)

BOX = (200, 120, 160, 200)
LANDMARKS = np.array([[245, 185], [315, 185], [280, 230], [250, 275], [310, 275]], np.float32)


class GlareExclusionTests(unittest.TestCase):
    def test_glasses_reflection_in_eye_zone_is_ignored(self):
        frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        # Put intense bright white glare ONLY inside the glasses / eye band
        frame[155:215, 210:350] = 255
        ratio = non_eye_glare_ratio(frame, BOX, LANDMARKS)
        self.assertLess(ratio, 0.05)

    def test_full_screen_phone_glare_is_detected(self):
        frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        # Bright washed-out reflection across the entire face rectangle (forehead, cheeks, chin)
        x, y, w, h = BOX
        frame[y:y + h, x:x + w] = 250
        ratio = non_eye_glare_ratio(frame, BOX, LANDMARKS)
        self.assertGreater(ratio, 0.80)


class DistanceAndGuardTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        self.guard = ScreenAndDistanceGuard()

    def test_normal_distance_passes(self):
        v = self.guard.check(self.frame, BOX, LANDMARKS)
        self.assertTrue(v.ok)

    def test_too_small_or_too_large_face_rejected(self):
        small = self.guard.check(self.frame, (200, 120, 30, 40), LANDMARKS)
        self.assertFalse(small.ok)
        self.assertIn("too far", small.reason)

        self.guard.reset()
        huge = self.guard.check(self.frame, (20, 20, 550, 440), LANDMARKS)
        self.assertFalse(huge.ok)
        self.assertIn("too close", huge.reason)

    def test_sudden_distance_jump_rejected(self):
        self.assertTrue(self.guard.check(self.frame, BOX, LANDMARKS).ok)
        # Phone pushed toward camera: width jumps from 160 to 270 in one frame (>55%)
        jumped = self.guard.check(self.frame, (150, 90, 270, 310), LANDMARKS)
        self.assertFalse(jumped.ok)
        self.assertIn("distance jump", jumped.reason)

    def test_hand_holding_near_face_rejected(self):
        self.assertTrue(self.guard.check(self.frame, BOX, LANDMARKS, hand_near_face=True).ok)
        self.assertTrue(self.guard.check(self.frame, BOX, LANDMARKS, hand_near_face=True).ok)
        v = self.guard.check(self.frame, BOX, LANDMARKS, hand_near_face=True)
        self.assertFalse(v.ok)
        self.assertIn("hand holding", v.reason)

    def test_hand_geometry_helper(self):
        near_hand = np.full((21, 2), [210.0, 130.0])
        far_hand = np.full((21, 2), [10.0, 10.0])
        self.assertTrue(is_hand_holding_near_face(near_hand, BOX))
        self.assertFalse(is_hand_holding_near_face(far_hand, BOX))


class LockoutTests(unittest.TestCase):
    def test_three_failures_trigger_cooldown(self):
        lock = SpoofLockout(max_failures=3, cooldown_s=60.0)
        self.assertFalse(lock.record_failure("S1", 10.0))
        self.assertFalse(lock.record_failure("S1", 12.0))
        self.assertTrue(lock.record_failure("S1", 14.0))
        is_locked, rem = lock.is_locked("S1", 24.0)
        self.assertTrue(is_locked)
        self.assertEqual(rem, 50)
        # After 60s cooldown expires
        self.assertFalse(lock.is_locked("S1", 75.0)[0])


if __name__ == "__main__":
    unittest.main()
