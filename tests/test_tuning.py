"""Real faces must not be rejected by a borderline model score; head tilts show their progress."""
import argparse
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.anti_spoofing import SpoofScore  # noqa: E402
from modules.challenge_setup import add_challenge_args  # noqa: E402
from modules.overlay import draw_challenge_prompt  # noqa: E402
from modules.random_challenge import Observation, RandomChallenge, Task  # noqa: E402


def scored(value, n=15):
    s = SpoofScore()
    for _ in range(n):
        s.add(value)
    return s


class SpoofLimitTests(unittest.TestCase):
    def test_borderline_real_face_is_not_rejected(self):
        s = scored(0.66)                      # a live attempt that was wrongly rejected
        self.assertFalse(s.is_spoof)
        self.assertTrue(s.is_real)

    def test_clear_fake_is_rejected_early(self):
        self.assertTrue(scored(0.05).is_spoof)

    def test_doubtful_score_waits_for_the_end_and_then_fails(self):
        s = scored(0.4)
        self.assertFalse(s.is_spoof)
        self.assertFalse(s.is_real)


class TiltTests(unittest.TestCase):
    def test_default_tilt_limits(self):
        p = argparse.ArgumentParser()
        add_challenge_args(p)
        a = p.parse_args([])
        self.assertEqual((a.pitch_threshold, a.down_threshold), (0.07, 0.05))

    def challenge(self, kind):
        c = RandomChallenge(pitch_threshold=0.08, down_threshold=0.06)
        c.sequence, c.state = [Task(kind)], "task"
        return c

    def test_progress_grows_with_the_tilt_and_stops_at_full(self):
        c = self.challenge("head_up")
        for pitch, want in ((0.0, 0.0), (-0.04, 0.5), (-0.20, 1.0), (0.05, 0.0)):
            c._task_done(Observation(0.0, pitch, None, None, None), c.task, 1.0)
            self.assertAlmostEqual(c.progress, want)

    def test_progress_bar_is_drawn_for_a_head_task_only(self):
        for kind, expected in (("head_down", True), ("blink", False)):
            c = self.challenge(kind)
            c.progress = 1.0
            frame = np.zeros((480, 640, 3), np.uint8)
            draw_challenge_prompt(frame, c)
            green = (frame[430:450] == (0, 200, 0)).all(axis=2).any()
            self.assertEqual(bool(green), expected, kind)


if __name__ == "__main__":
    unittest.main()
