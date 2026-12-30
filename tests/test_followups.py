"""Follow-ups from the phone guard review, and the dashboard's deprecated table option."""
import argparse
import contextlib
import csv
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import attendance  # noqa: E402
import challenge_test  # noqa: E402
import evaluate  # noqa: E402
from modules.attendance_db import AttendanceDB  # noqa: E402
from modules.phone_guard import PhoneGuard, PhoneVerdict, add_phone_args  # noqa: E402

FRAME = np.zeros((480, 640, 3), np.uint8)
PHONE = [(0.9, (100, 100, 80, 160))]
FACE = SimpleNamespace(box=(200, 150, 150, 180), landmarks=None)


@contextlib.contextmanager
def temp_cwd():
    old = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            yield Path(tmp)
        finally:
            os.chdir(old)


class FakeCamera:
    def read(self):
        return True, FRAME.copy()

    def release(self):
        pass


class FlickerTests(unittest.TestCase):
    def test_one_missed_detection_does_not_start_a_new_event(self):
        calls = iter([PHONE, PHONE, [], PHONE, PHONE])
        g = PhoneGuard(lambda f: next(calls), min_frames=2, every=1)
        self.assertEqual(sum(g.check(FRAME).new_event for _ in range(5)), 1)

    def test_a_phone_that_was_put_away_counts_as_a_new_event(self):
        calls = iter([PHONE, PHONE] + [[]] * 5 + [PHONE, PHONE])
        g = PhoneGuard(lambda f: next(calls), min_frames=2, every=1)
        self.assertEqual(sum(g.check(FRAME).new_event for _ in range(9)), 2)


class ThresholdRangeTests(unittest.TestCase):
    def parse(self, value):
        p = argparse.ArgumentParser()
        add_phone_args(p)
        with contextlib.redirect_stderr(io.StringIO()):
            return p.parse_args(["--phone-threshold", value])

    def test_threshold_outside_zero_to_one_is_refused(self):
        for bad in ("1.5", "-0.1", "0"):
            with self.subTest(bad), self.assertRaises(SystemExit):
                self.parse(bad)

    def test_valid_threshold_is_kept(self):
        self.assertEqual(self.parse("0.35").phone_threshold, 0.35)


class PhoneDuringChallengeTests(unittest.TestCase):
    def test_event_names_the_student_who_was_being_checked(self):
        verdicts = iter([PhoneVerdict(True),
                         PhoneVerdict(False, "phone detected", 0.9, None, True)])
        guard = SimpleNamespace(check=lambda f: next(verdicts), reset=lambda: None)
        challenge = SimpleNamespace(state="idle", reset=lambda: None, start=lambda: None,
                                    prompt="")
        store = SimpleNamespace(data={"S1": {}}, match=lambda *a: ("S1", "Student One", 0.8))
        keys = iter([0, ord("q")])
        with temp_cwd():
            db = AttendanceDB()
            db.open_session("T-1")
            db.close()
            with mock.patch.multiple(
                    attendance,
                    FaceStore=lambda: store,
                    YuNetDetector=lambda m: SimpleNamespace(detect=lambda f: [FACE]),
                    SFaceRecognizer=lambda m: SimpleNamespace(embed=lambda *a: np.ones(128)),
                    build_challenge=lambda args: (challenge, None),
                    build_phone_guard=lambda args: guard,
                    open_camera=lambda i: FakeCamera(),
                    recognition_check=lambda f: SimpleNamespace(ok=True),
                    draw_prompt=lambda *a: None), \
                    mock.patch.object(attendance.cv2, "imshow"), \
                    mock.patch.object(attendance.cv2, "destroyAllWindows"), \
                    mock.patch.object(attendance.cv2, "waitKey", lambda d: next(keys)), \
                    mock.patch.object(sys, "argv", ["attendance.py", "--no-screen-guard", "--no-model-liveness"]), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(attendance.main(), 0)
            db = AttendanceDB()
            rows = db.conn.execute("SELECT event_type, student_id FROM security_events").fetchall()
            db.close()
        self.assertEqual(rows, [("phone_detected", "S1")])


class ReportWordingTests(unittest.TestCase):
    def test_summary_does_not_call_phone_rejections_liveness(self):
        row = dict.fromkeys(evaluate.TRIAL_FIELDS, "")
        row.update(subject="S1", scenario="phone_photo", trial=1, outcome="rejected_phone",
                   correct_identity=0, reached_liveness=1, liveness_passed=0, accepted=0)
        with temp_cwd() as tmp:
            results = tmp / "results"
            results.mkdir()
            with open(results / "trials.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=evaluate.TRIAL_FIELDS)
                w.writeheader()
                w.writerow(row)
            with contextlib.redirect_stdout(io.StringIO()):
                evaluate.cmd_report(SimpleNamespace(threshold=0.363, margin=0.05))
            text = (results / "summary.md").read_text(encoding="utf-8")
        self.assertIn("(of 1 reaching the anti-spoofing checks)", text)


class ChallengeSummaryTests(unittest.TestCase):
    def test_phone_guard_rejections_have_their_own_column(self):
        records = [("phone_photo", 1, "", "failed", "phone detected", 1.0),
                   ("phone_photo", 2, "", "failed", "timed out", 6.0),
                   ("phone_photo", 3, "", "passed", "", 4.0)]
        lines = challenge_test.summary_rows(records, ["phone_photo"])
        self.assertIn("Rejected by phone guard", lines[0])
        self.assertEqual(lines[2], "| phone_photo | 3 | 1 | 1 | 1 | 33% attacks succeeded (want 0%) |")


class BenchTimingTests(unittest.TestCase):
    def test_bench_times_the_phone_detector(self):
        pad = SimpleNamespace(check=lambda *a: None)
        det = SimpleNamespace(detect=lambda f: [FACE])
        rec = SimpleNamespace(embed=lambda *a: np.ones(128))
        store = SimpleNamespace(data={}, match=None)
        with temp_cwd() as tmp:
            with mock.patch.multiple(
                    evaluate,
                    FaceStore=lambda: store,
                    load_models=lambda need_pad: (det, rec, pad),
                    open_camera=lambda i: FakeCamera(),
                    mediapipe_phone_detector=lambda *a: (lambda frame: []),
                    create=True), \
                    mock.patch.object(evaluate.cv2, "imshow"), \
                    mock.patch.object(evaluate.cv2, "destroyAllWindows"), \
                    mock.patch.object(evaluate.cv2, "waitKey", lambda d: 0), \
                    contextlib.redirect_stdout(io.StringIO()):
                evaluate.cmd_bench(SimpleNamespace(camera=0, frames=3))
            saved = json.loads((tmp / "results" / "latency.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["phone_detector"]["n"], 3)


class DashboardTests(unittest.TestCase):
    def test_tables_use_no_deprecated_options(self):
        from streamlit.elements import arrow
        from streamlit.testing.v1 import AppTest
        with temp_cwd():
            db = AttendanceDB()
            sid = db.open_session("T-1")
            db.mark("S1", "Student One", 0.8, None, session_id=sid)
            db.log_event("liveness_failed", "S1", "timed out")
            db.close()
            with mock.patch.object(arrow, "show_deprecation_warning") as warn, \
                    mock.patch.dict("os.environ", {"SECUREPASS_PASSCODE": "admin123"}):
                at = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=60).run()
                at.text_input[0].input("admin123").run()
        self.assertFalse(at.exception)
        self.assertTrue(at.tabs)
        self.assertEqual([c.args[0][:60] for c in warn.call_args_list], [])


if __name__ == "__main__":
    unittest.main()
