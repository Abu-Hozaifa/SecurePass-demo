"""The passive model and the screen guard must decide attempts, not only be logged."""
import contextlib
import io
import itertools
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import attendance  # noqa: E402
import evaluate  # noqa: E402
from modules import anti_spoofing, challenge_setup  # noqa: E402
from modules.attendance_db import AttendanceDB  # noqa: E402
from test_followups import FACE, FakeCamera, temp_cwd  # noqa: E402

STORE = SimpleNamespace(data={"S1": {}}, match=lambda *a: ("S1", "Student One", 0.8))
REC = SimpleNamespace(embed=lambda *a: np.ones(128))
DET = SimpleNamespace(detect=lambda f: [FACE])


def pad_model(score):
    return SimpleNamespace(threshold=0.5,
                           check=lambda *a: SimpleNamespace(real_score=score))


class PassingChallenge:
    """Passes on the first challenge frame, like a video that happens to match the tasks."""
    ends_neutral = False
    prompt = ""
    reason = ""

    def __init__(self):
        self.state = "idle"

    def reset(self):
        self.state = "idle"

    def start(self):
        self.state = "task"


def passing_step(challenge, *a, **k):
    challenge.state = "passed"
    return "passed"


class SpoofScoreTests(unittest.TestCase):
    def test_low_average_is_spoof_only_after_enough_frames(self):
        s = anti_spoofing.SpoofScore(threshold=0.7, min_frames=3)
        s.add(0.1)
        s.add(0.1)
        self.assertFalse(s.is_spoof)
        s.add(0.1)
        self.assertTrue(s.is_spoof)

    def test_one_bad_frame_does_not_reject_a_real_face(self):
        s = anti_spoofing.SpoofScore(threshold=0.7, min_frames=3)
        for v in (0.99, 0.1, 0.99, 0.99):
            s.add(v)
        self.assertFalse(s.is_spoof)
        self.assertTrue(s.is_real)

    def test_no_frames_is_not_real_and_reset_clears(self):
        s = anti_spoofing.SpoofScore()
        self.assertFalse(s.is_real)
        s.add(0.99)
        s.reset()
        self.assertFalse(s.is_real)


class TrialDecisionTests(unittest.TestCase):
    def run_trial(self, pad, screen_guard=None):
        args = SimpleNamespace(scenario="video_replay", threshold=0.363, margin=0.05, frames=2,
                               unknown_frames=30, trial_timeout=45.0, subject="S1",
                               spoof_threshold=0.7)
        keys = iter([32] + [0] * 200)
        with mock.patch.object(evaluate, "step_challenge", passing_step), \
                mock.patch.object(evaluate, "recognition_check",
                                  lambda f: SimpleNamespace(ok=True)), \
                mock.patch.object(evaluate, "draw_prompt", lambda *a: None), \
                mock.patch.object(evaluate.cv2, "imshow"), \
                mock.patch.object(evaluate.cv2, "waitKey", lambda d: next(keys)):
            return evaluate.run_one_trial(FakeCamera(), DET, REC, pad, STORE, args, "t",
                                          PassingChallenge(), None, screen_guard=screen_guard)

    def test_video_that_passes_the_challenge_is_still_rejected(self):
        r = self.run_trial(pad_model(0.05))
        self.assertEqual((r["outcome"], r["accepted"], r["liveness_passed"], r["reached_liveness"]),
                         ("rejected_spoof", 0, 0, 1))

    def test_real_face_is_accepted(self):
        self.assertEqual(self.run_trial(pad_model(0.99))["outcome"], "accepted")

    def test_screen_guard_rejects_in_the_test_tool_too(self):
        guard = SimpleNamespace(
            reset=lambda: None,
            check=lambda *a, **k: SimpleNamespace(ok=False, reason="phone bezel"))
        r = self.run_trial(pad_model(0.99), guard)
        self.assertEqual((r["outcome"], r["reason"], r["accepted"], r["reached_liveness"]),
                         ("rejected_screen", "phone bezel", 0, 1))


class AttendanceDecisionTests(unittest.TestCase):
    def run_attendance(self, score, extra=(), keys=None, extractor=None, already_marked=False):
        keys = iter(keys or [0] * 20 + [ord("q")])
        with temp_cwd():
            db = AttendanceDB()
            sid = db.open_session("T-1")
            if already_marked:
                db.mark("S1", "Student One", 0.8, None, session_id=sid)
            db.close()
            with mock.patch.multiple(
                    attendance,
                    FaceStore=lambda: STORE,
                    YuNetDetector=lambda m: DET,
                    SFaceRecognizer=lambda m: REC,
                    build_challenge=lambda args: (PassingChallenge(), extractor),
                    build_phone_guard=lambda args: None,
                    open_camera=lambda i: FakeCamera(),
                    recognition_check=lambda f: SimpleNamespace(ok=True),
                    step_challenge=passing_step,
                    draw_prompt=lambda *a: None), \
                    mock.patch.object(anti_spoofing, "LivenessDetector",
                                      lambda m: pad_model(score)), \
                    mock.patch.object(attendance.cv2, "imshow"), \
                    mock.patch.object(attendance.cv2, "destroyAllWindows"), \
                    mock.patch.object(attendance.cv2, "waitKey", lambda d: next(keys)), \
                    mock.patch.object(sys, "argv",
                                      ["attendance.py", "--no-screen-guard", *extra]), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(attendance.main(), 0)
            self.output = out.getvalue()
            self.keys_left = len(list(keys))
            db = AttendanceDB()
            marked = len(db.all_records())
            events = {r[0] for r in db.conn.execute("SELECT event_type FROM security_events")}
            db.close()
        return marked, events

    def test_spoof_is_not_marked_by_default(self):
        marked, events = self.run_attendance(0.05)
        self.assertEqual(marked, 0)
        self.assertIn("model_liveness_failed", events)

    def test_real_face_is_marked(self):
        self.assertEqual(self.run_attendance(0.99)[0], 1)

    def test_once_closes_the_camera_by_itself_after_marking(self):
        clock = itertools.count(1000.0, 1.0)  # every frame is one second later
        with mock.patch.object(attendance.time, "time", lambda: next(clock)):
            marked, _ = self.run_attendance(0.99, ["--once"], keys=[0] * 20)  # nobody presses q
        self.assertEqual(marked, 1)

    def test_once_keeps_the_camera_open_after_a_rejection(self):
        clock = itertools.count(1000.0, 1.0)
        keys = [0] * 20 + [ord("q")]
        with mock.patch.object(attendance.time, "time", lambda: next(clock)):
            marked, _ = self.run_attendance(0.05, ["--once"], keys=keys)
        self.assertEqual(marked, 0)
        self.assertEqual(self.keys_left, 0)  # it ran until q was pressed

    def test_students_never_see_the_face_mesh(self):
        mesh = SimpleNamespace(mesh=np.zeros((468, 2)), hand_near_face=False)
        extractor = SimpleNamespace(extract=lambda *a: mesh, close=lambda: None)
        with mock.patch.object(challenge_setup, "draw_mesh") as draw_mesh:
            self.run_attendance(0.99, extractor=extractor)
        draw_mesh.assert_not_called()

    def test_an_already_marked_student_is_told_without_a_challenge(self):
        clock = itertools.count(1000.0, 1.0)
        with mock.patch.object(attendance.time, "time", lambda: next(clock)), \
                mock.patch.object(PassingChallenge, "start") as start:
            marked, events = self.run_attendance(0.99, ["--once"], keys=[0] * 20,
                                                 already_marked=True)
        start.assert_not_called()
        self.assertEqual(marked, 1)  # still only the first record
        self.assertIn("duplicate_attempt", events)
        self.assertIn("Student One: attendance already marked", self.output)

    def test_model_can_be_switched_off(self):
        self.assertEqual(self.run_attendance(0.05, ["--no-model-liveness"])[0], 1)


if __name__ == "__main__":
    unittest.main()
