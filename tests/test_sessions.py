"""Tests for class sessions, duplicate prevention and security events.

Run:  python -m unittest discover -s tests -v
"""
import os
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.attendance_db import (DUPLICATE, MARKED, NO_SESSION,  # noqa: E402
                                   AttendanceDB)

T = datetime(2026, 11, 16, 10, 0, 0)


class SessionTests(unittest.TestCase):
    def setUp(self):
        fd, self.path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        os.unlink(self.path)
        self.db = AttendanceDB(self.path)

    def tearDown(self):
        self.db.close()
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_no_session_means_no_attendance(self):
        self.assertEqual(self.db.mark("101", "Alice", 0.8, when=T), NO_SESSION)
        self.assertEqual(self.db.all_records(), [])

    def test_only_one_open_session(self):
        self.db.open_session("BCS-701", when=T)
        with self.assertRaises(ValueError):
            self.db.open_session("BCS-702", when=T)

    def test_empty_course_rejected(self):
        with self.assertRaises(ValueError):
            self.db.open_session("   ", when=T)

    def test_same_student_two_sessions_same_day(self):
        s1 = self.db.open_session("BCS-701", when=T)
        self.assertEqual(self.db.mark("101", "Alice", 0.8, when=T), MARKED)
        self.assertEqual(self.db.mark("101", "Alice", 0.9, when=T), DUPLICATE)
        self.assertTrue(self.db.close_session(s1, when=T))
        self.assertEqual(self.db.mark("101", "Alice", 0.8, when=T), NO_SESSION)
        s2 = self.db.open_session("BCS-702", when=T)
        self.assertEqual(self.db.mark("101", "Alice", 0.8, when=T), MARKED)
        self.assertEqual(len(self.db.for_date("2026-11-16")), 2)
        self.assertEqual([r[5] for r in self.db.sessions()], [1, 1])
        self.assertNotEqual(s1, s2)

    def test_close_without_open_session(self):
        self.assertFalse(self.db.close_session(when=T))

    def test_unique_constraint_is_in_the_database(self):
        sid = self.db.open_session("BCS-701", when=T)
        self.db.mark("101", "Alice", 0.8, when=T)
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.conn.execute(
                "INSERT INTO attendance (student_id, name, session_id, date, time)"
                " VALUES ('101', 'Alice', ?, '2026-11-16', '10:00:01')", (sid,))

    def test_security_events_record_session(self):
        sid = self.db.open_session("BCS-701", when=T)
        self.db.log_event("liveness_failed", "101", "timed out", when=T)
        self.db.close_session(sid, when=T)
        self.db.log_event("no_session", "101", when=T)
        events = self.db.events()
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0][2:4], (None, "no_session"))
        self.assertEqual(events[1][2:4], (sid, "liveness_failed"))


class LegacyMigrationTests(unittest.TestCase):
    def test_old_daily_table_becomes_sessions(self):
        fd, path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        try:
            conn = sqlite3.connect(path)
            conn.execute("""CREATE TABLE attendance (id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL, name TEXT NOT NULL, date TEXT NOT NULL,
                time TEXT NOT NULL, match_score REAL, liveness_score REAL,
                UNIQUE(student_id, date))""")
            conn.executemany("INSERT INTO attendance (student_id, name, date, time, match_score)"
                             " VALUES (?, ?, ?, ?, ?)",
                             [("101", "Alice", "2026-10-30", "09:00:00", 0.8),
                              ("102", "Bob", "2026-10-30", "09:01:00", 0.7),
                              ("101", "Alice", "2026-10-31", "09:00:00", 0.9)])
            conn.commit()
            conn.close()
            db = AttendanceDB(path)
            sessions = db.sessions()
            self.assertEqual(len(sessions), 2)
            self.assertTrue(all(s[1] == "LEGACY" and s[4] is not None for s in sessions))
            self.assertEqual(len(db.all_records()), 3)
            self.assertIsNone(db.active_session())
            db.close()
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
