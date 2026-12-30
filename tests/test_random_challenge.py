"""Tests for the random multi-task liveness challenge.  Run: python -m unittest discover -s tests -v"""
import random
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.face_features import Features  # noqa: E402
from modules.random_challenge import (ALL_TASKS, EXPRESSION_TASKS, HEAD_TASKS,  # noqa: E402
                                      RandomChallenge, Task, pick_sequence)

BOX = (100, 100, 100, 120)
DT = 0.05
EAR_OPEN, EAR_CLOSED = 0.30, 0.10
MOUTH_CLOSED, MOUTH_OPEN = 0.02, 0.50


def lm(yaw=0.0, pitch=0.5) -> np.ndarray:
    """Synthetic YuNet landmarks: eyes 40px apart, eye->mouth span 45px."""
    return np.array([[130, 130], [170, 130], [150 + yaw * 40, 130 + pitch * 45],
                     [135, 175], [165, 175]], np.float32)


class Rig:
    """Drives a RandomChallenge with synthetic frames and a fake clock."""

    def __init__(self, tasks, **kw):
        self.c = RandomChallenge(rng=random.Random(0), **kw)
        self.c.start()
        self.c.sequence = tasks
        self.t = 0.0

    def feed(self, frames, yaw=0.0, pitch=0.5, ear=EAR_OPEN, mouth=MOUTH_CLOSED, fingers=0,
             box=BOX, features=True):
        feats = Features(ear=ear, mouth=mouth, fingers=fingers) if features else None
        for _ in range(frames):
            self.c.update(lm(yaw, pitch), box, self.t, feats)
            self.t += DT

    def baseline(self):
        self.feed(4)
        assert self.c.state == "task", self.c.state

    def neutral(self, frames=4):
        self.feed(frames)


class SequenceTests(unittest.TestCase):
    def test_no_repeat_and_expression_present(self):
        for seed in range(200):
            seq = pick_sequence(random.Random(seed), ALL_TASKS, 3)
            kinds = [t.kind for t in seq]
            self.assertEqual(len(kinds), 3)
            self.assertTrue(all(a != b for a, b in zip(kinds, kinds[1:])), kinds)
            self.assertTrue(any(k in EXPRESSION_TASKS for k in kinds), kinds)

    def test_all_kinds_and_finger_targets_appear(self):
        kinds, targets = set(), set()
        for seed in range(300):
            for t in pick_sequence(random.Random(seed), ALL_TASKS, 3):
                kinds.add(t.kind)
                if t.kind == "fingers":
                    targets.add(t.target)
        self.assertEqual(kinds, set(ALL_TASKS))
        self.assertEqual(targets, {1, 2, 3})

    def test_head_only_pool_works(self):
        seq = pick_sequence(random.Random(1), HEAD_TASKS, 3)
        self.assertTrue(all(t.kind in HEAD_TASKS for t in seq))

    def test_many_different_sequences(self):
        seen = {tuple((t.kind, t.target) for t in pick_sequence(random.Random(s), ALL_TASKS, 3))
                for s in range(100)}
        self.assertGreater(len(seen), 50)

    def test_empty_pool_raises(self):
        with self.assertRaises(ValueError):
            pick_sequence(random.Random(0), (), 3)

    def test_each_start_gives_new_sequence(self):
        c = RandomChallenge(rng=random.Random(5))
        seen = set()
        for _ in range(20):
            c.start()
            seen.add(tuple(t.kind for t in c.sequence))
        self.assertGreater(len(seen), 5)


class HeadTaskTests(unittest.TestCase):
    POSES = {"head_left": dict(yaw=-0.5), "head_right": dict(yaw=0.5),
             "head_up": dict(pitch=0.5 - 0.2), "head_down": dict(pitch=0.5 + 0.2)}

    def test_each_direction_passes_then_needs_neutral(self):
        for kind, pose in self.POSES.items():
            r = Rig([Task(kind)])
            r.baseline()
            r.feed(10, **pose)
            self.assertEqual(r.c.state, "final_neutral", kind)
            r.feed(10, **pose)                          # still turned: must NOT pass yet
            self.assertEqual(r.c.state, "final_neutral", kind)
            r.neutral()
            self.assertEqual(r.c.state, "passed", kind)

    def test_wrong_direction_does_not_complete(self):
        wrong = {"head_left": dict(yaw=0.5), "head_right": dict(yaw=-0.5),
                 "head_up": dict(pitch=0.7), "head_down": dict(pitch=0.3)}
        for kind, pose in wrong.items():
            r = Rig([Task(kind)])
            r.baseline()
            r.feed(10, **pose)
            self.assertEqual(r.c.state, "task", kind)

    def test_down_has_its_own_threshold(self):
        # A natural look down measured +0.07..+0.09 on the real webcam (2026-12-08).
        r = Rig([Task("head_down")], pitch_threshold=0.10, down_threshold=0.07)
        r.baseline()
        r.feed(10, pitch=0.58)
        self.assertEqual(r.c.state, "final_neutral")
        up = Rig([Task("head_up")], pitch_threshold=0.10, down_threshold=0.07)
        up.baseline()
        up.feed(10, pitch=0.42)                         # up still needs 0.10
        self.assertEqual(up.c.state, "task")

    def test_single_frame_spike_ignored(self):
        r = Rig([Task("head_left")])
        r.baseline()
        for i in range(40):
            r.feed(1, yaw=-0.6 if i % 4 == 0 else 0.0)
        self.assertEqual(r.c.state, "task")

    def test_cannot_finish_faster_than_min_time(self):
        r = Rig([Task("head_up")])
        r.baseline()
        t0 = r.t
        for k in range(4):
            r.c.update(lm(pitch=0.3), BOX, t0 + k * 0.01, Features())
        self.assertEqual(r.c.state, "task")

    def test_timeout_fails(self):
        r = Rig([Task("head_right")])
        r.baseline()
        r.feed(200, yaw=0.01)
        self.assertEqual(r.c.state, "failed")
        self.assertIn("timed out", r.c.reason)


class BlinkTests(unittest.TestCase):
    def test_close_then_reopen_passes(self):
        r = Rig([Task("blink")])
        r.baseline()
        r.feed(3, ear=EAR_CLOSED)
        r.feed(3, ear=EAR_OPEN)
        self.assertEqual(r.c.state, "final_neutral")

    def test_photo_with_constant_eyes_times_out(self):
        r = Rig([Task("blink")])
        r.baseline()
        r.feed(200, ear=EAR_OPEN + 0.005)
        self.assertEqual(r.c.state, "failed")

    def test_eyes_closed_forever_is_not_a_blink(self):
        r = Rig([Task("blink")])
        r.baseline()
        r.feed(40, ear=EAR_CLOSED)
        self.assertEqual(r.c.state, "task")

    def test_no_face_details_cannot_pass(self):
        r = Rig([Task("blink")])
        r.baseline()
        r.feed(200, features=False)
        self.assertEqual(r.c.state, "failed")

    def test_unclear_eyes_rejected_at_baseline(self):
        r = Rig([Task("blink")])
        r.feed(4, ear=0.05)
        self.assertEqual(r.c.state, "failed")
        self.assertIn("eyes", r.c.reason)


class MouthAndFingerTests(unittest.TestCase):
    def test_mouth_open_held_passes(self):
        r = Rig([Task("mouth")])
        r.baseline()
        r.feed(8, mouth=MOUTH_OPEN)
        self.assertEqual(r.c.state, "final_neutral")

    def test_small_mouth_movement_ignored(self):
        r = Rig([Task("mouth")])
        r.baseline()
        r.feed(20, mouth=MOUTH_CLOSED + 0.1)
        self.assertEqual(r.c.state, "task")

    def test_mouth_flicker_ignored(self):
        r = Rig([Task("mouth")])
        r.baseline()
        for i in range(40):
            r.feed(1, mouth=MOUTH_OPEN if i % 3 == 0 else MOUTH_CLOSED)
        self.assertEqual(r.c.state, "task")

    def test_correct_finger_count_passes(self):
        r = Rig([Task("fingers", 2)])
        r.baseline()
        r.feed(8, fingers=2)
        self.assertEqual(r.c.state, "final_neutral")

    def test_wrong_finger_count_does_not_pass(self):
        for wrong in (0, 1, 3, 4):
            r = Rig([Task("fingers", 2)])
            r.baseline()
            r.feed(20, fingers=wrong)
            self.assertEqual(r.c.state, "task", wrong)


class FlowTests(unittest.TestCase):
    def test_full_three_step_sequence_passes(self):
        r = Rig([Task("blink"), Task("head_up"), Task("fingers", 3)])
        r.baseline()
        r.feed(3, ear=EAR_CLOSED)
        r.feed(3, ear=EAR_OPEN)
        self.assertEqual(r.c.state, "neutral")
        r.neutral()
        self.assertEqual((r.c.state, r.c.index), ("task", 1))
        r.feed(8, pitch=0.3)
        r.neutral()
        self.assertEqual((r.c.state, r.c.index), ("task", 2))
        r.feed(6, fingers=3)                # task completes during these; at most 1 straight frame so far
        self.assertEqual(r.c.state, "final_neutral")
        r.neutral()
        self.assertEqual(r.c.state, "passed")

    def test_next_task_waits_for_neutral(self):
        r = Rig([Task("head_left"), Task("head_right")])
        r.baseline()
        r.feed(8, yaw=-0.6)
        self.assertEqual(r.c.state, "neutral")
        r.feed(30, yaw=0.6)                 # jumps straight to the next pose without looking straight
        self.assertEqual((r.c.state, r.c.index), ("neutral", 1))

    def test_must_start_neutral(self):
        r = Rig([Task("head_up")])
        r.feed(20, yaw=0.6)
        self.assertEqual(r.c.state, "waiting_neutral")

    def test_face_swap_fails_any_time(self):
        r = Rig([Task("head_up")])
        r.baseline()
        r.c.update(lm(), (500, 300, 100, 120), r.t, Features())
        self.assertEqual((r.c.state, r.c.reason), ("failed", "face changed or moved too fast"))

    def test_mesh_never_locks_on_fails(self):
        r = Rig([Task("mouth")])
        r.feed(200, features=False)
        self.assertEqual(r.c.state, "failed")
        self.assertIn("not visible", r.c.reason)

    def test_needs_reflect_current_step(self):
        r = Rig([Task("head_up"), Task("blink"), Task("fingers", 1)])
        self.assertEqual(r.c.needs, {"mesh"})           # sequence has a mesh task -> baseline needs it
        r.baseline()
        self.assertEqual(r.c.needs, set())              # head task
        r.feed(8, pitch=0.3)
        r.neutral()
        self.assertEqual(r.c.needs, {"mesh"})           # blink
        r.feed(3, ear=EAR_CLOSED)
        r.feed(3, ear=EAR_OPEN)
        r.neutral()
        self.assertEqual(r.c.needs, {"hands"})          # fingers

    def test_head_only_sequence_needs_nothing(self):
        r = Rig([Task("head_left"), Task("head_down")])
        self.assertEqual(r.c.needs, set())

    def test_prompt_and_arrow(self):
        r = Rig([Task("head_up"), Task("blink")])
        self.assertEqual(r.c.prompt, "Look straight at the camera")
        r.baseline()
        self.assertIn("Step 1/2", r.c.prompt)
        self.assertEqual(r.c.arrow, (0, -1))
        self.assertEqual(Task("blink").arrow, (0, 0))

    def test_idle_and_terminal_states_ignore_updates(self):
        c = RandomChallenge()
        self.assertEqual(c.update(lm(), BOX, 0.0), "idle")
        r = Rig([Task("head_up")])
        r.feed(200, pitch=0.5)
        self.assertEqual(r.c.state, "failed")
        self.assertEqual(r.c.update(lm(), BOX, 99.0), "failed")


if __name__ == "__main__":
    unittest.main()
