"""Tests for the head-turn challenge. Run:  python -m unittest discover -s tests -v"""
import random
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.challenge_liveness import HeadTurnChallenge, yaw_ratio  # noqa: E402

BOX = (100, 100, 100, 120)
DT = 0.05


def lm(nose_dx: float) -> np.ndarray:
    """Landmarks of a 40px-wide eye pair; nose shifted by nose_dx px from the eye midpoint."""
    return np.array([[130, 130], [170, 130], [150 + nose_dx, 155], [135, 175], [165, 175]], np.float32)


class YawTests(unittest.TestCase):
    def test_frontal_is_zero(self):
        self.assertAlmostEqual(yaw_ratio(lm(0)), 0.0, places=5)

    def test_sign_and_scale(self):
        self.assertAlmostEqual(yaw_ratio(lm(20)), 0.5, places=5)     # toward image right
        self.assertAlmostEqual(yaw_ratio(lm(-20)), -0.5, places=5)   # toward image left


class ChallengeTests(unittest.TestCase):
    def make(self, direction):
        class Rng:
            def choice(self, _):
                return direction
        c = HeadTurnChallenge(rng=Rng())
        c.start()
        self.t = 0.0
        return c

    def feed(self, c, nose_dx, frames, box=BOX):
        for _ in range(frames):
            c.update(lm(nose_dx), box, self.t)
            self.t += DT

    def to_challenge(self, c):
        self.feed(c, 0, 3)
        self.assertEqual(c.state, "challenge")

    def full_pass(self, c, d):
        self.to_challenge(c)
        self.feed(c, d * 20, 10)          # step 1: held turn
        self.assertEqual((c.state, c.step), ("challenge", 1))
        self.feed(c, -d * 20, 10)         # step 2: opposite side
        return c.state

    def test_photo_that_never_turns_fails_on_timeout(self):
        c = self.make(1)
        self.to_challenge(c)
        self.feed(c, 1, 200)              # tiny jitter, like a still photo
        self.assertEqual((c.state, c.reason), ("failed", "timed out"))

    def test_sweep_in_requested_order_passes(self):
        for d in (1, -1):
            self.assertEqual(self.full_pass(self.make(d), d), "passed")

    def test_wrong_direction_does_not_pass(self):
        c = self.make(1)
        self.to_challenge(c)
        self.feed(c, -20, 10)
        self.assertEqual((c.state, c.step), ("challenge", 0))

    def test_single_frame_spike_is_ignored(self):
        c = self.make(1)
        self.to_challenge(c)
        for i in range(60):               # one noisy frame every few frames, never held
            self.feed(c, 20 if i % 4 == 0 else 0, 1)
        self.assertEqual((c.state, c.step), ("challenge", 0))

    def test_cannot_complete_faster_than_min_time(self):
        c = self.make(1)
        self.to_challenge(c)
        c.update(lm(20), BOX, self.t)     # hold frames reached before min_step_time elapses
        for k in range(1, 4):
            c.update(lm(20), BOX, self.t + k * 0.01)
        self.assertEqual((c.state, c.step), ("challenge", 0))

    def test_first_turn_only_is_not_enough(self):
        c = self.make(1)
        self.to_challenge(c)
        self.feed(c, 20, 200)             # keeps holding the same side
        self.assertEqual(c.state, "failed")

    def test_must_be_neutral_first(self):
        c = self.make(1)
        self.feed(c, 20, 20)              # already turned: never reaches challenge
        self.assertEqual(c.state, "waiting_neutral")

    def test_face_swap_fails(self):
        c = self.make(1)
        self.to_challenge(c)
        c.update(lm(0), (500, 300, 100, 120), self.t)
        self.assertEqual(c.state, "failed")

    def test_random_direction_is_both_ways(self):
        seen = set()
        for seed in range(30):
            c = HeadTurnChallenge(rng=random.Random(seed))
            c.start()
            self.t = 0.0
            self.to_challenge(c)
            seen.add(c.direction)
        self.assertEqual(seen, {-1, 1})


if __name__ == "__main__":
    unittest.main()
