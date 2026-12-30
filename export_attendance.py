"""Print and export attendance for a day or for one session.

Run:  python export_attendance.py [--date YYYY-MM-DD | --session ID] [--out FILE.csv]
"""
import argparse
from datetime import date

from modules.attendance_db import AttendanceDB


def main() -> int:
    p = argparse.ArgumentParser(description="SecurePass attendance export")
    p.add_argument("--date", default=date.today().isoformat())
    p.add_argument("--session", type=int, default=None, help="export one session instead of a day")
    p.add_argument("--out", default=None, help="CSV path (default data/exports/attendance_<...>.csv)")
    args = p.parse_args()

    db = AttendanceDB()
    if args.session is not None:
        rows, tag = db.for_session(args.session), f"session_{args.session}"
    else:
        rows, tag = db.for_date(args.date), args.date
    print(f"Attendance for {tag}: {len(rows)} present")
    for sid, name, sess, course, _, t, *_ in rows:
        print(f"  {t}  {sid}  {name}  ({course}, session {sess})")
    out = args.out or f"data/exports/attendance_{tag}.csv"
    db.export_csv(rows, out)
    print(f"Saved {out}")
    db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
