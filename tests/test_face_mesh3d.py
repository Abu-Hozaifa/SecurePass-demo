"""3D head pose from FaceMesh points, its use in the challenge, and the mesh overlay."""
import argparse
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.challenge_setup import add_challenge_args, build_challenge  # noqa: E402
from modules.face_features import Features, head_pose  # noqa: E402
from modules.overlay import draw_mesh  # noqa: E402
from modules.random_challenge import DEFAULT_TASKS, RandomChallenge, Task  # noqa: E402

LM = np.array([[130, 130], [170, 130], [150, 152], [135, 175], [165, 175]], np.float32)
BOX = (100, 100, 100, 120)


def face_points(yaw=0.0, pitch=0.0):
    """A flat face turned by `yaw` (+ = image right) and tilted by `pitch` (+ = down) degrees."""
    pts = np.zeros((468, 3))
    pts[234], pts[454], pts[10], pts[152] = (-60, 0, 0), (60, 0, 0), (0, -80, 0), (0, 80, 0)
    a, b = np.radians(yaw), np.radians(pitch)
    # the face looks toward -z, as in FaceMesh
    turn = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    tilt = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return pts @ (turn @ tilt).T + (320, 240, 0)


class HeadPoseTests(unittest.TestCase):
    def test_angles_and_their_signs(self):
        for yaw, pitch in ((0, 0), (25, 0), (-25, 0), (0, 15), (0, -15)):
            with self.subTest(yaw=yaw, pitch=pitch):
                got = head_pose(face_points(yaw, pitch))
                self.assertAlmostEqual(got[0], yaw, delta=0.5)
                self.assertAlmostEqual(got[1], pitch, delta=0.5)


def run(task, yaw=0.0, pitch=0.0, pose_missing=False, neutral_yaw=0.0):
    """Neutral baseline, then 6 frames at the given pose. Returns the challenge."""
    c = RandomChallenge(pitch_threshold=0.07, down_threshold=0.05, turn_threshold=0.30,
                        use_mesh_pose=True)
    c.start()
    c.sequence = [Task(task)]
    t = 0.0
    for _ in range(3):
        t += 0.1
        c.update(LM, BOX, t, Features(pose=(neutral_yaw, 0.0)))
    for _ in range(6):
        t += 0.1
        c.update(LM, BOX, t, Features(pose=None if pose_missing else (yaw, pitch)))
    return c


class MeshPoseChallengeTests(unittest.TestCase):
    def test_each_direction_passes_from_mesh_angles(self):
        for task, yaw, pitch in (("head_left", -25, 0), ("head_right", 25, 0),
                                 ("head_up", 0, -13), ("head_down", 0, 10)):
            with self.subTest(task):
                self.assertEqual(run(task, yaw, pitch).state, "final_neutral")

    def test_small_movement_does_not_pass_and_shows_progress(self):
        c = run("head_right", yaw=9)
        self.assertEqual(c.state, "task")
        self.assertAlmostEqual(c.progress, 0.5, places=2)

    def test_left_and_right_count_from_the_neutral_pose(self):
        # a camera slightly to one side: looking "straight" reads +10 degrees
        self.assertEqual(run("head_left", yaw=-10, neutral_yaw=10).state, "final_neutral")
        self.assertEqual(run("head_right", yaw=22, neutral_yaw=10).state, "task")
        self.assertEqual(run("head_right", yaw=30, neutral_yaw=10).state, "final_neutral")

    def test_no_mesh_means_no_progress(self):
        self.assertEqual(run("head_right", pose_missing=True).state, "task")

    def test_mesh_is_requested_in_every_stage(self):
        c = RandomChallenge(use_mesh_pose=True)
        c.start()
        c.sequence = [Task("head_up")]
        self.assertIn("mesh", c.needs)
        c.state = "task"
        self.assertIn("mesh", c.needs)


class SetupTests(unittest.TestCase):
    def build(self, *argv):
        p = argparse.ArgumentParser()
        add_challenge_args(p)
        challenge, extractor = build_challenge(p.parse_args(list(argv)))
        if extractor is not None:
            self.addCleanup(extractor.close)
        return challenge, extractor

    def test_mesh_pose_is_default_and_can_be_switched_off(self):
        self.assertTrue(self.build()[0].use_mesh_pose)
        self.assertTrue(self.build("--tasks", "head")[0].use_mesh_pose)
        self.assertFalse(self.build("--pose", "landmarks")[0].use_mesh_pose)

    def test_mouth_is_not_a_default_task(self):
        self.assertNotIn("mouth", DEFAULT_TASKS)
        self.assertNotIn("mouth", self.build()[0].available)


class DrawMeshTests(unittest.TestCase):
    def test_mesh_is_drawn_in_the_given_colour(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        points = np.random.default_rng(1).uniform((200, 100), (440, 380), (468, 2))
        draw_mesh(frame, points, (0, 200, 0))
        self.assertGreater(int((frame == (0, 200, 0)).all(axis=2).sum()), 500)


if __name__ == "__main__":
    unittest.main()
