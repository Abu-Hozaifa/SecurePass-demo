"""Attendance database (Milestone 4) - SQLite.

Tables
  sessions         one row per class session opened by the faculty member
  attendance       one row per accepted attendance event, UNIQUE(student_id, session_id)
  security_events  rejected or suspicious attempts (failed liveness, repeat attempts, ...)

Attendance is accepted only while a session is open, and the database itself refuses
a second row for the same student in the same session.
"""
import csv
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

DEFAULT_DB = "data/database/attendance.db"

MARKED, DUPLICATE, NO_SESSION = "marked", "duplicate", "no_session"

ATTENDANCE_COLUMNS = ["student_id", "name", "session_id", "course", "date", "time",
                      "match_score", "liveness_score"]
EVENT_COLUMNS = ["date", "time", "session_id", "event_type", "student_id", "detail"]
SESSION_COLUMNS = ["session_id", "course", "title", "opened_at", "closed_at", "present"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    course TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    opened_at TEXT NOT NULL,
    closed_at TEXT);
CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id TEXT NOT NULL,
    name TEXT NOT NULL,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    date TEXT NOT NULL,
    time TEXT NOT NULL,
    match_score REAL,
    liveness_score REAL,
    UNIQUE(student_id, session_id));
CREATE TABLE IF NOT EXISTS security_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    time TEXT NOT NULL,
    session_id INTEGER,
    event_type TEXT NOT NULL,
    student_id TEXT,
    detail TEXT NOT NULL DEFAULT '');
"""


def _stamp(when: Optional[datetime]) -> Tuple[str, str]:
    when = when or datetime.now()
    return when.strftime("%Y-%m-%d"), when.strftime("%H:%M:%S")


class AttendanceDB:
    def __init__(self, path: str = DEFAULT_DB):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self._migrate_legacy()
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    def _migrate_legacy(self) -> None:
        """Older databases had one row per student per DAY and no sessions.

        Each old day becomes one closed session called 'LEGACY' so no record is lost.
        """
        cols = [r[1] for r in self.conn.execute("PRAGMA table_info(attendance)")]
        if not cols or "session_id" in cols:
            return
        self.conn.execute("ALTER TABLE attendance RENAME TO attendance_legacy")
        self.conn.executescript(_SCHEMA)
        for (day,) in self.conn.execute(
                "SELECT DISTINCT date FROM attendance_legacy ORDER BY date").fetchall():
            cur = self.conn.execute(
                "INSERT INTO sessions (course, title, opened_at, closed_at) VALUES (?, ?, ?, ?)",
                ("LEGACY", "Imported daily record", f"{day} 00:00:00", f"{day} 23:59:59"))
            self.conn.execute(
                "INSERT INTO attendance (student_id, name, session_id, date, time, match_score,"
                " liveness_score) SELECT student_id, name, ?, date, time, match_score,"
                " liveness_score FROM attendance_legacy WHERE date = ?", (cur.lastrowid, day))
        self.conn.execute("DROP TABLE attendance_legacy")
        self.conn.commit()

    # ---- sessions -------------------------------------------------------------------
    def open_session(self, course: str, title: str = "", when: Optional[datetime] = None) -> int:
        """Open a class session. Only one session may be open at a time."""
        if not course.strip():
            raise ValueError("Course code must not be empty.")
        active = self.active_session()
        if active is not None:
            raise ValueError(f"Session {active[0]} ({active[1]}) is still open; close it first.")
        day, clock = _stamp(when)
        cur = self.conn.execute(
            "INSERT INTO sessions (course, title, opened_at) VALUES (?, ?, ?)",
            (course.strip(), title.strip(), f"{day} {clock}"))
        self.conn.commit()
        return int(cur.lastrowid)

    def close_session(self, session_id: Optional[int] = None,
                      when: Optional[datetime] = None) -> bool:
        """Close the given session (default: the open one). False if nothing was open."""
        if session_id is None:
            active = self.active_session()
            if active is None:
                return False
            session_id = active[0]
        day, clock = _stamp(when)
        cur = self.conn.execute(
            "UPDATE sessions SET closed_at = ? WHERE id = ? AND closed_at IS NULL",
            (f"{day} {clock}", session_id))
        self.conn.commit()
        return cur.rowcount == 1

    def active_session(self) -> Optional[Tuple]:
        """(id, course, title, opened_at) of the open session, or None."""
        return self.conn.execute(
            "SELECT id, course, title, opened_at FROM sessions "
            "WHERE closed_at IS NULL ORDER BY id DESC LIMIT 1").fetchone()

    def sessions(self) -> List[Tuple]:
        return self.conn.execute(
            "SELECT s.id, s.course, s.title, s.opened_at, s.closed_at, COUNT(a.id) "
            "FROM sessions s LEFT JOIN attendance a ON a.session_id = s.id "
            "GROUP BY s.id ORDER BY s.id DESC").fetchall()

    # ---- attendance -----------------------------------------------------------------
    def mark(self, student_id: str, name: str, match_score: float,
             liveness_score: Optional[float] = None, when: Optional[datetime] = None,
             session_id: Optional[int] = None) -> str:
        """Record attendance in the open session.

        If `session_id` is given (the session the attendance process started with), the
        mark is accepted only while that session is still the open one, so a session
        switch mid-run cannot silently send students into a different class.

        Returns MARKED, DUPLICATE (already present in this session) or NO_SESSION.
        """
        active = self.active_session()
        if active is None or (session_id is not None and active[0] != session_id):
            return NO_SESSION
        day, clock = _stamp(when)
        try:
            self.conn.execute(
                "INSERT INTO attendance (student_id, name, session_id, date, time,"
                " match_score, liveness_score) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (student_id, name, active[0], day, clock, match_score, liveness_score))
        except sqlite3.IntegrityError as exc:
            # Only the duplicate (student, session) pair is expected here; anything else
            # (e.g. NOT NULL from a corrupt record) must surface instead of being swallowed.
            if "UNIQUE" not in str(exc):
                raise
            self.conn.rollback()
            return DUPLICATE
        self.conn.commit()
        return MARKED

    def is_marked(self, student_id: str, session_id: int) -> bool:
        return self.conn.execute(
            "SELECT 1 FROM attendance WHERE student_id = ? AND session_id = ?",
            (student_id, session_id)).fetchone() is not None

    _SELECT = ("SELECT a.student_id, a.name, a.session_id, s.course, a.date, a.time, "
               "a.match_score, a.liveness_score FROM attendance a "
               "JOIN sessions s ON s.id = a.session_id ")

    def for_session(self, session_id: int) -> List[Tuple]:
        return self.conn.execute(
            self._SELECT + "WHERE a.session_id = ? ORDER BY a.time", (session_id,)).fetchall()

    def for_date(self, date: str) -> List[Tuple]:
        return self.conn.execute(
            self._SELECT + "WHERE a.date = ? ORDER BY a.time", (date,)).fetchall()

    def all_records(self) -> List[Tuple]:
        return self.conn.execute(
            self._SELECT + "ORDER BY a.date DESC, a.time DESC").fetchall()

    # ---- security events ------------------------------------------------------------
    def log_event(self, event_type: str, student_id: Optional[str] = None, detail: str = "",
                  when: Optional[datetime] = None) -> None:
        """Store a rejected or suspicious attempt. No image is stored, only this text row."""
        active = self.active_session()
        day, clock = _stamp(when)
        self.conn.execute(
            "INSERT INTO security_events (date, time, session_id, event_type, student_id, detail)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (day, clock, active[0] if active else None, event_type, student_id, detail))
        self.conn.commit()

    def events(self) -> List[Tuple]:
        return self.conn.execute(
            "SELECT date, time, session_id, event_type, student_id, detail "
            "FROM security_events ORDER BY id DESC").fetchall()

    # ---- export ---------------------------------------------------------------------
    def export_csv(self, rows: List[Tuple], out_path: str) -> int:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(ATTENDANCE_COLUMNS)
            w.writerows(rows)
        return len(rows)

    def close(self) -> None:
        self.conn.close()
