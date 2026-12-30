"""Students send an enrollment request; only the teacher's approval enrolls them."""
import contextlib
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import enroll  # noqa: E402
from modules import camera_process, enrollment  # noqa: E402
from modules.face_store import FaceStore  # noqa: E402
from test_dashboard_controls import labels, student, teacher  # noqa: E402
from test_followups import FACE, FakeCamera, temp_cwd  # noqa: E402


def face(i):
    v = np.zeros(128)
    v[i] = 1.0
    return [v, v]


def request(roll="101", i=0, name="Asha Khan"):
    enrollment.submit(roll, name, "B.Tech 4th Year", "CSE AIML", face(i))


class RequestTests(unittest.TestCase):
    def test_a_request_does_not_enroll_the_student(self):
        with temp_cwd():
            request()
            self.assertEqual(FaceStore().data, {})
            r = enrollment.pending()["101"]
            self.assertEqual((r["name"], r["class"], r["branch"]),
                             ("Asha Khan", "B.Tech 4th Year", "CSE AIML"))

    def test_approve_enrolls_with_class_and_branch(self):
        with temp_cwd():
            request()
            enrollment.approve("101")
            entry = FaceStore().data["101"]
            self.assertEqual((entry["name"], entry["class"], entry["branch"], len(entry["embeddings"])),
                             ("Asha Khan", "B.Tech 4th Year", "CSE AIML", 2))
            self.assertEqual(enrollment.pending(), {})

    def test_reject_removes_the_request_only(self):
        with temp_cwd():
            request()
            enrollment.reject("101")
            self.assertEqual((enrollment.pending(), FaceStore().data), ({}, {}))

    def test_every_field_is_required(self):
        with temp_cwd():
            with self.assertRaisesRegex(ValueError, "Branch"):
                enrollment.submit("101", "Asha", "4th", "  ", face(0))

    def test_an_enrolled_roll_number_cannot_be_requested_again(self):
        with temp_cwd():
            FaceStore().add("101", "Asha Khan", face(0))
            with self.assertRaisesRegex(ValueError, "already enrolled"):
                request("101", i=1)

    def test_a_second_request_cannot_overwrite_a_pending_one(self):
        with temp_cwd():
            request("101")
            with self.assertRaisesRegex(ValueError, "waiting"):
                request("101", i=1, name="Someone Else")
            self.assertEqual(enrollment.pending()["101"]["name"], "Asha Khan")

    def test_one_face_cannot_get_two_roll_numbers(self):
        with temp_cwd():
            request("101")
            with self.assertRaisesRegex(ValueError, "face"):
                request("102")
            enrollment.approve("101")
            with self.assertRaisesRegex(ValueError, "face"):
                request("102")


class CameraRequestTests(unittest.TestCase):
    def test_capture_sends_a_request_instead_of_enrolling(self):
        rec = SimpleNamespace(align=lambda *a: None, embed_aligned=lambda a: face(0)[0])
        with temp_cwd():
            with mock.patch.multiple(
                    enroll,
                    YuNetDetector=lambda m: SimpleNamespace(detect=lambda f: [FACE]),
                    SFaceRecognizer=lambda m: rec,
                    open_camera=lambda i: FakeCamera(),
                    enrollment_check=lambda *a: SimpleNamespace(ok=True),
                    consistent_with_session=lambda *a: True), \
                    mock.patch.object(enroll.cv2, "imshow"), \
                    mock.patch.object(enroll.cv2, "destroyAllWindows"), \
                    mock.patch.object(enroll.cv2, "waitKey", lambda d: 32), \
                    mock.patch.object(sys, "argv", enrollment.camera_command(
                        "101", "Asha Khan", "4th", "CSE")[2:]), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(enroll.main(), 0)
            self.assertEqual(FaceStore().data, {})
            self.assertEqual(enrollment.pending()["101"]["branch"], "CSE")


def fill(at, **values):
    for key, value in values.items():
        at.text_input(key=key).input(value)
    at.button(key="FormSubmitter:enroll-Send enrollment request").click().run()


class DashboardEnrollmentTests(unittest.TestCase):
    def test_student_form_opens_the_camera(self):
        with temp_cwd(), mock.patch.object(camera_process, "start") as start:
            at = student()
            fill(at, roll="101", name="Asha Khan", klass="4th", branch="CSE")
            start.assert_called_once_with(
                enrollment.camera_command("101", "Asha Khan", "4th", "CSE"))

    def test_student_form_refuses_a_missing_field_before_the_camera_opens(self):
        with temp_cwd(), mock.patch.object(camera_process, "start") as start:
            at = student()
            fill(at, roll="101", name="", klass="4th", branch="CSE")
            start.assert_not_called()
            self.assertIn("Name", at.error[0].value)

    def test_teacher_sees_the_details_and_approves(self):
        with temp_cwd():
            request()
            at = teacher()
            shown = " ".join(m.value for m in at.markdown)
            for text in ("Asha Khan", "101", "B.Tech 4th Year", "CSE AIML"):
                self.assertIn(text, shown)
            at.button(key="approve_101").click().run()
            self.assertIn("101", FaceStore().data)

    def test_teacher_can_reject(self):
        with temp_cwd():
            request()
            at = teacher()
            at.button(key="reject_101").click().run()
            self.assertEqual((enrollment.pending(), FaceStore().data), ({}, {}))

    def test_student_cannot_approve(self):
        with temp_cwd():
            request()
            self.assertNotIn("Approve", labels(student()))




class RemoveStudentTests(unittest.TestCase):
    def test_teacher_removes_a_student_after_confirming(self):
        with temp_cwd():
            FaceStore().add("101", "Asha Khan", face(0))
            at = teacher()
            self.assertTrue(at.button(key="remove").disabled)
            at.checkbox(key="confirm_remove").check().run()
            at.button(key="remove").click().run()
            self.assertFalse(at.exception)
            self.assertEqual(FaceStore().data, {})

    def test_confirmation_does_not_carry_over_to_another_student(self):
        with temp_cwd():
            FaceStore().add("101", "Asha Khan", face(0))
            FaceStore().add("102", "Ravi Das", face(1))
            at = teacher()
            at.checkbox(key="confirm_remove").check().run()
            at.selectbox(key="remove_pick").set_value("102").run()
            self.assertFalse(at.checkbox(key="confirm_remove").value)
            self.assertTrue(at.button(key="remove").disabled)

    def test_student_screen_has_no_remove_button(self):
        with temp_cwd():
            FaceStore().add("101", "Asha Khan", face(0))
            self.assertNotIn("Remove student", labels(student()))


if __name__ == "__main__":
    unittest.main()
