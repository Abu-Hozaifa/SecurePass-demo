"""Dashboard buttons: teacher opens/closes the session, student marks attendance."""
import contextlib
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

from modules import camera_process  # noqa: E402
from modules.attendance_db import AttendanceDB  # noqa: E402

# The tests log in with this, whatever passcode the machine has configured.
os.environ["SECUREPASS_PASSCODE"] = "admin123"


@contextlib.contextmanager
def temp_cwd():
    old = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            yield Path(tmp)
        finally:
            os.chdir(old)


def wait_until_stopped():
    deadline = time.time() + 20
    while camera_process.is_running() and time.time() < deadline:
        time.sleep(0.05)


def python(code):
    return [sys.executable, "-c", code]


class CameraProcessTests(unittest.TestCase):
    def tearDown(self):
        camera_process.stop()

    def test_only_one_camera_runs_at_a_time(self):
        with temp_cwd():
            sleeper = python("import time; time.sleep(30)")
            self.assertTrue(camera_process.start(sleeper, "camera.log"))
            self.assertFalse(camera_process.start(sleeper, "camera.log"))
            self.assertTrue(camera_process.is_running())
            camera_process.stop()
            self.assertFalse(camera_process.is_running())

    def test_reports_why_the_camera_failed(self):
        with temp_cwd():
            camera_process.start(
                python("print('ERROR: Cannot open camera 0.'); raise SystemExit(1)"), "camera.log")
            wait_until_stopped()
            self.assertEqual(camera_process.last_error(), "Cannot open camera 0.")

    def test_no_error_after_a_normal_exit_or_a_stop(self):
        with temp_cwd():
            camera_process.start(python("pass"), "camera.log")
            wait_until_stopped()
            self.assertEqual(camera_process.last_error(), "")
            camera_process.start(python("import time; time.sleep(30)"), "camera.log")
            camera_process.stop()
            self.assertEqual(camera_process.last_error(), "")


class CameraCommandTests(unittest.TestCase):
    def test_camera_from_the_dashboard_closes_after_one_mark(self):
        self.assertIn("--once", camera_process.CAMERA_CMD)


def run_dashboard():
    return AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=60).run()


def teacher():
    at = run_dashboard()
    at.text_input(key="passcode").input("admin123").run()
    return at


def student():
    at = run_dashboard()
    at.radio(key="screen").set_value("Student").run()
    return at


def labels(at):
    return [b.label for b in at.button]


def active_session():
    db = AttendanceDB()
    try:
        return db.active_session()
    finally:
        db.close()


class TeacherScreenTests(unittest.TestCase):
    def test_start_button_opens_a_session(self):
        with temp_cwd():
            at = teacher()
            at.text_input(key="course").input("CS101")
            at.button(key="start_session").click().run()
            self.assertFalse(at.exception)
            self.assertEqual(active_session()[1], "CS101")
            self.assertIn("Close Session", labels(at))

    def test_start_without_course_code_shows_an_error(self):
        with temp_cwd():
            at = teacher()
            at.button(key="start_session").click().run()
            self.assertIsNone(active_session())
            self.assertIn("Course code", at.error[0].value)

    def test_close_button_stops_the_camera_and_closes_the_session(self):
        with temp_cwd():
            db = AttendanceDB()
            db.open_session("CS101")
            db.close()
            with mock.patch.object(camera_process, "stop") as stop:
                at = teacher()
                at.button(key="close_session").click().run()
            stop.assert_called_once()
            self.assertIsNone(active_session())

    def test_shows_who_is_present_in_the_open_session(self):
        with temp_cwd():
            db = AttendanceDB()
            sid = db.open_session("CS101")
            db.mark("S1", "Student One", 0.8, None, session_id=sid)
            db.close()
            at = teacher()
            self.assertIn("1 present", " ".join(s.value for s in at.subheader))
            self.assertEqual(list(at.dataframe[0].value["name"]), ["Student One"])

    def test_no_controls_without_the_passcode(self):
        with temp_cwd():
            at = run_dashboard()
            self.assertEqual(labels(at), [])


class StudentScreenTests(unittest.TestCase):
    def test_waits_until_the_teacher_opens_a_session(self):
        with temp_cwd():
            at = student()
            self.assertNotIn("Mark Attendance", labels(at))
            self.assertIn("teacher", at.info[0].value.lower())

    def test_mark_button_starts_the_camera_and_shows_no_records(self):
        with temp_cwd():
            db = AttendanceDB()
            sid = db.open_session("CS101")
            db.mark("S1", "Student One", 0.8, None, session_id=sid)
            db.close()
            with mock.patch.object(camera_process, "start") as start:
                at = student()
                self.assertIn("Mark Attendance", labels(at))
                at.button(key="mark").click().run()
            start.assert_called_once()
            self.assertEqual(len(at.dataframe), 0)
            self.assertEqual([t.label for t in at.tabs], ["Mark Attendance", "New Enrollment"])

    def test_teacher_stays_logged_in_after_the_student_screen(self):
        with temp_cwd():
            at = teacher()
            at.radio(key="screen").set_value("Student").run()
            at.radio(key="screen").set_value("Teacher").run()
            self.assertIn("Start Session", labels(at))

    def test_logout_asks_for_the_passcode_again(self):
        with temp_cwd():
            at = teacher()
            at.button(key="logout").click().run()
            self.assertEqual(at.text_input(key="passcode").value, "")
            self.assertNotIn("Start Session", labels(at))


if __name__ == "__main__":
    unittest.main()
