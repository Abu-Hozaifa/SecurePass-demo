"""Regression tests for the hardening fixes (review round). Run: python -m unittest discover -s tests -v"""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.random_challenge import RandomChallenge, Task, pick_sequence  # noqa: E402
from test_random_challenge import BOX, DT, EAR_CLOSED, EAR_OPEN, Rig, lm  # noqa: E402
from modules.face_features import Features  # noqa: E402


class StepsValidationTests(unittest.TestCase):
    def test_zero_steps_raises_instead_of_hanging(self):
        with self.assertRaises(ValueError):
            pick_sequence(random.Random(0), steps=0)

    def test_constructor_rejects_zero_steps(self):
        with self.assertRaises(ValueError):
            RandomChallenge(steps=0)


class BlinkNoiseTests(unittest.TestCase):
    def test_single_noisy_low_ear_frame_is_not_a_blink(self):
        r = Rig([Task("blink")])
        r.baseline()
        r.feed(1, ear=EAR_CLOSED)      # one noisy frame
        r.feed(3, ear=EAR_OPEN)        # eyes open again
        self.assertEqual(r.c.state, "task")

    def test_two_closed_frames_still_count(self):
        r = Rig([Task("blink")])
        r.baseline()
        r.feed(2, ear=EAR_CLOSED)
        r.feed(8, ear=EAR_OPEN)        # enough time for min_step_time to elapse
        # The blink task itself is complete: the flow has moved past it (final neutral, then passed).
        self.assertIn(r.c.state, ("final_neutral", "passed"))


class StuckStageTimeoutTests(unittest.TestCase):
    def test_constant_off_centre_pose_times_out(self):
        # A held head turn never becomes a neutral baseline; it must fail, not block forever.
        r = Rig([Task("head_left")])
        r.feed(200, yaw=0.5)
        self.assertEqual(r.c.state, "failed")
        self.assertIn("timed out", r.c.reason)

    def test_normal_flow_unaffected_by_watchdog(self):
        r = Rig([Task("head_left")])
        r.baseline()
        r.feed(10, yaw=-0.5)
        r.neutral()
        self.assertEqual(r.c.state, "passed")


if __name__ == "__main__":
    unittest.main()
