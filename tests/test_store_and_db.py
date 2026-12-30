"""Tests for FaceStore, AttendanceDB, and face cropping.

Run:  python -m unittest discover -s tests -v
"""
import os
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.anti_spoofing import crop_face  # noqa: E402
from modules.attendance_db import DUPLICATE, MARKED, AttendanceDB  # noqa: E402
from modules.face_store import FaceStore  # noqa: E402


class FaceStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        self.tmp.close()
        os.unlink(self.tmp.name)
        self.store = FaceStore(self.tmp.name)

    def tearDown(self):
        if os.path.exists(self.tmp.name):
            os.unlink(self.tmp.name)

    def test_add_match_and_remove(self):
        e1 = np.zeros(128, dtype=np.float32)
        e1[0] = 1.0
        self.store.add("101", "Alice", [e1])

        # Reload from disk
        reloaded = FaceStore(self.tmp.name)
        sid, name, score = reloaded.match(e1, threshold=0.5)
        self.assertEqual(sid, "101")
        self.assertEqual(name, "Alice")
        self.assertAlmostEqual(score, 1.0, places=5)

        # Orthogonal vector does not match
        e2 = np.zeros(128, dtype=np.float32)
        e2[1] = 1.0
        sid2, name2, score2 = reloaded.match(e2, threshold=0.5)
        self.assertIsNone(sid2)
        self.assertIsNone(name2)
        self.assertAlmostEqual(score2, 0.0, places=5)

        # Remove
        self.assertTrue(reloaded.remove("101"))
        self.assertFalse(reloaded.remove("101"))
        self.assertEqual(reloaded.data, {})


class AttendanceDBTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        self.db = AttendanceDB(self.tmp.name)

    def tearDown(self):
        self.db.close()
        if os.path.exists(self.tmp.name):
            os.unlink(self.tmp.name)

    def test_mark_once_per_session_and_export(self):
        t = datetime(2026, 10, 31, 9, 15, 0)
        sid = self.db.open_session("BCS-701", when=t)
        self.assertEqual(self.db.mark("101", "Alice", 0.82, 0.99, when=t), MARKED)
        # Second attempt in the same session is refused by the UNIQUE constraint
        self.assertEqual(self.db.mark("101", "Alice", 0.85, 0.99, when=t), DUPLICATE)

        rows = self.db.for_session(sid)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][0], "101")
        self.assertEqual(rows[0][1], "Alice")
        self.assertEqual(rows[0][3], "BCS-701")

        csv_tmp = self.tmp.name + ".csv"
        try:
            count = self.db.export_csv(self.db.for_date("2026-10-31"), csv_tmp)
            self.assertEqual(count, 1)
            self.assertTrue(os.path.isfile(csv_tmp))
        finally:
            if os.path.exists(csv_tmp):
                os.unlink(csv_tmp)


class CropFaceTests(unittest.TestCase):
    def test_crop_returns_target_size_near_border(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        crop = crop_face(frame, (0, 0, 100, 120), scale=2.7, size=80)
        self.assertEqual(crop.shape, (80, 80, 3))


if __name__ == "__main__":
    unittest.main()

