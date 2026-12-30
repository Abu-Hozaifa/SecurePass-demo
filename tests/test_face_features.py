"""Tests for the pure geometry in modules/face_features.py (no MediaPipe, no camera needed)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.face_features import (count_extended_fingers, eye_aspect_ratio,  # noqa: E402
                                   mesh_features, mouth_open_ratio, pitch_ratio, yaw_ratio)


def landmarks(nose_dx=0.0, nose_y=155.0) -> np.ndarray:
    return np.array([[130, 130], [170, 130], [150 + nose_dx, nose_y], [135, 175], [165, 175]], np.float32)


class HeadPoseTests(unittest.TestCase):
    def test_yaw_sign_and_scale(self):
        self.assertAlmostEqual(yaw_ratio(landmarks(0)), 0.0, places=5)
        self.assertAlmostEqual(yaw_ratio(landmarks(20)), 0.5, places=5)
        self.assertAlmostEqual(yaw_ratio(landmarks(-20)), -0.5, places=5)

    def test_pitch_up_is_smaller_down_is_larger(self):
        flat = pitch_ratio(landmarks(nose_y=152.5))          # 0.5
        up = pitch_ratio(landmarks(nose_y=145.0))
        down = pitch_ratio(landmarks(nose_y=160.0))
        self.assertAlmostEqual(flat, 0.5, places=5)
        self.assertLess(up, flat)
        self.assertGreater(down, flat)

    def test_degenerate_landmarks_do_not_crash(self):
        z = np.zeros((5, 2), np.float32)
        self.assertEqual(yaw_ratio(z), 0.0)
        self.assertEqual(pitch_ratio(z), 0.5)


class EyeMouthTests(unittest.TestCase):
    OPEN = [(0, 0), (3, -3), (7, -3), (10, 0), (7, 3), (3, 3)]      # tall eye
    CLOSED = [(0, 0), (3, -0.3), (7, -0.3), (10, 0), (7, 0.3), (3, 0.3)]

    def test_open_eye_has_larger_ear_than_closed(self):
        self.assertAlmostEqual(eye_aspect_ratio(self.OPEN), 0.6, places=5)
        self.assertLess(eye_aspect_ratio(self.CLOSED), 0.1)

    def test_zero_width_eye_is_safe(self):
        self.assertEqual(eye_aspect_ratio([(0, 0)] * 6), 0.0)

    def test_mouth_ratio(self):
        self.assertAlmostEqual(mouth_open_ratio((5, 0), (5, 0), (0, 0), (10, 0)), 0.0)
        self.assertAlmostEqual(mouth_open_ratio((5, -3), (5, 3), (0, 0), (10, 0)), 0.6)
        self.assertEqual(mouth_open_ratio((0, 0), (0, 1), (2, 2), (2, 2)), 0.0)

    def test_mesh_features_uses_the_right_points(self):
        pts = np.zeros((468, 2))
        right = (33, 160, 158, 133, 153, 144)
        left = (362, 385, 387, 263, 373, 380)
        for group in (right, left):
            for idx, p in zip(group, self.OPEN):
                pts[idx] = p
        pts[13], pts[14], pts[78], pts[308] = (5, -3), (5, 3), (0, 0), (10, 0)
        ear, mouth = mesh_features(pts)
        self.assertAlmostEqual(ear, 0.6, places=5)
        self.assertAlmostEqual(mouth, 0.6, places=5)


def hand(extended):
    """21 synthetic hand points, roughly hand-proportioned; wrist at origin, fingers up (-y)."""
    pts = np.zeros((21, 2))
    for (mcp, pip, tip), ext in zip(((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)), extended):
        x = (mcp - 5) * 1.0
        pts[mcp] = (x, -9)
        pts[pip] = (x, -13)
        pts[tip] = (x, -19) if ext else (x, -8)         # folded finger: tip curls back toward the palm
    return pts


class FingerTests(unittest.TestCase):
    def test_counts(self):
        for pattern in ([0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1], [0, 1, 0, 1]):
            self.assertEqual(count_extended_fingers(hand(pattern)), sum(pattern), pattern)

    def test_rotation_invariant(self):
        pts = hand([1, 1, 0, 0])
        for angle in (0, 90, 180, 270, 37):
            a = np.deg2rad(angle)
            rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            self.assertEqual(count_extended_fingers(pts @ rot.T), 2, angle)


if __name__ == "__main__":
    unittest.main()
