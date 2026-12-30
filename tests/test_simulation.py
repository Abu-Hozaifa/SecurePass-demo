"""Logic-level simulation of users and attackers (no camera). See tests/simulate_attacks.py.

These are idealised behaviours, so the numbers are only a sanity check of the challenge logic -
real-camera results come from challenge_test.py / evaluate.py.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simulate_attacks as sim  # noqa: E402


class SimulationTests(unittest.TestCase):
    N = 300

    def test_perfect_user_always_passes(self):
        self.assertGreaterEqual(sim.estimate(self.N, sim.perfect_user), 0.99)

    def test_static_photo_never_passes(self):
        self.assertEqual(sim.estimate(self.N, sim.static_photo), 0.0)

    def test_looping_video_of_all_actions_rarely_passes(self):
        self.assertLess(sim.estimate(self.N, sim.replay_loop), 0.08)

    def test_fixed_script_video_rarely_passes(self):
        self.assertLess(sim.estimate(self.N, sim.replay_fixed), 0.05)

    def test_three_steps_harder_to_fake_than_two(self):
        two = sim.estimate(600, sim.replay_loop, steps=2)
        three = sim.estimate(600, sim.replay_loop, steps=3)
        self.assertLess(three, two)


if __name__ == "__main__":
    unittest.main()
