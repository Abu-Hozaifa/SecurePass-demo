"""Tests for modules/challenge_setup.py (argument parsing, fallbacks, frame dispatch)."""
import argparse
import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules import challenge_setup as cs  # noqa: E402
from modules.challenge_liveness import HeadTurnChallenge  # noqa: E402
from modules.face_detection import DetectedFace  # noqa: E402
from modules.face_features import Features, MediaPipeUnavailable  # noqa: E402
from modules.random_challenge import HEAD_TASKS, RandomChallenge  # noqa: E402


def parse(*argv):
    p = argparse.ArgumentParser()
    cs.add_challenge_args(p)
    return p.parse_args(list(argv))


class ParseTests(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(cs._parse_tasks("head"), HEAD_TASKS)
        self.assertEqual(set(cs._parse_tasks("head, blink")), set(HEAD_TASKS) | {"blink"})
        self.assertEqual(len(cs._parse_tasks("all")), 7)

    def test_duplicates_removed(self):
        self.assertEqual(len(cs._parse_tasks("head,head,blink,blink")), 5)

    def test_bad_group_and_empty(self):
        with self.assertRaises(ValueError):
            cs._parse_tasks("telepathy")
        with self.assertRaises(ValueError):
            cs._parse_tasks(" , ")

    def test_defaults(self):
        a = parse()
        self.assertEqual((a.challenge, a.tasks, a.steps), ("random", "default", 3))


class BuildTests(unittest.TestCase):
    def test_headturn_mode(self):
        ch, ex = cs.build_challenge(parse("--challenge", "headturn"))
        self.assertIsInstance(ch, HeadTurnChallenge)
        self.assertIsNone(ex)

    def test_head_only_needs_no_mediapipe(self):
        with mock.patch.object(cs, "FeatureExtractor", side_effect=AssertionError("must not be created")):
            ch, ex = cs.build_challenge(parse("--pose", "landmarks", "--tasks", "head"))
        self.assertIsInstance(ch, RandomChallenge)
        self.assertIsNone(ex)
        self.assertEqual(set(ch.available), set(HEAD_TASKS))

    def test_falls_back_to_head_tasks_when_mediapipe_missing(self):
        out = io.StringIO()
        with mock.patch.object(cs, "FeatureExtractor", side_effect=MediaPipeUnavailable("no module")), \
                contextlib.redirect_stdout(out):
            ch, ex = cs.build_challenge(parse())
        self.assertIsNone(ex)
        self.assertEqual(set(ch.available), set(HEAD_TASKS))
        self.assertIn("WARNING", out.getvalue())

    def test_only_mediapipe_tasks_and_missing_is_an_error(self):
        with mock.patch.object(cs, "FeatureExtractor", side_effect=MediaPipeUnavailable("x")), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(RuntimeError):
                cs.build_challenge(parse("--tasks", "blink,fingers"))

    def test_down_threshold_default_and_override(self):
        ch, _ = cs.build_challenge(parse("--tasks", "head"))
        self.assertEqual((ch.pitch_threshold, ch.down_threshold), (0.07, 0.05))
        ch, _ = cs.build_challenge(parse("--tasks", "head", "--down-threshold", "0.09"))
        self.assertEqual(ch.down_threshold, 0.09)

    def test_thresholds_are_passed_through(self):
        ch, _ = cs.build_challenge(parse("--tasks", "head", "--steps", "2", "--turn-threshold", "0.2",
                                         "--pitch-threshold", "0.07", "--timeout", "9"))
        self.assertEqual((ch.steps, ch.turn_threshold, ch.pitch_threshold, ch.timeout), (2, 0.2, 0.07, 9.0))


class StepTests(unittest.TestCase):
    FACE = DetectedFace(box=(100, 100, 100, 120), confidence=0.9,
                        landmarks=np.array([[130, 130], [170, 130], [150, 152], [135, 175], [165, 175]], np.float32))
    FRAME = np.zeros((480, 640, 3), np.uint8)

    def test_random_challenge_receives_extractor_features(self):
        extractor = mock.Mock()
        extractor.extract.return_value = Features(ear=0.3, mouth=0.02, fingers=0)
        ch = RandomChallenge(available=("blink",), steps=1)
        ch.start()
        dbg = {}
        cs.step_challenge(ch, extractor, self.FRAME, self.FACE, 0.0, dbg)
        extractor.extract.assert_called_once()
        self.assertEqual(extractor.extract.call_args[0][2], {"mesh", "hand_guard"})
        self.assertEqual(dbg["features"].ear, 0.3)

    def test_head_only_does_not_call_extractor(self):
        extractor = mock.Mock()
        extractor.extract.return_value = Features()
        ch = RandomChallenge(available=HEAD_TASKS, steps=2)
        ch.start()
        cs.step_challenge(ch, extractor, self.FRAME, self.FACE, 0.0)
        self.assertEqual(extractor.extract.call_args[0][2], {"hand_guard"})

    def test_old_challenge_still_supported(self):
        ch = HeadTurnChallenge()
        ch.start()
        self.assertEqual(cs.step_challenge(ch, None, self.FRAME, self.FACE, 0.0), "waiting_neutral")

    def test_draw_prompt_does_not_crash(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        ch = RandomChallenge(available=("head_up", "fingers", "blink"), steps=3)
        ch.start()
        cs.draw_prompt(frame, ch)
        old = HeadTurnChallenge()
        old.start()
        cs.draw_prompt(frame, old)


if __name__ == "__main__":
    unittest.main()
