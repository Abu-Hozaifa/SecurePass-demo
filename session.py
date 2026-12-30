"""Open, close and list class sessions. Attendance is only accepted while a session is open.

Usage:
  python session.py open --course BCS-701 [--title "Lecture 12"]
  python session.py close
  python session.py list
"""
import argparse

from modules.attendance_db import AttendanceDB


def main() -> int:
    p = argparse.ArgumentParser(description="SecurePass class sessions")
    sub = p.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("open", help="open a new session")
    o.add_argument("--course", required=True, help="course code, e.g. BCS-701")
    o.add_argument("--title", default="", help="optional note, e.g. 'Lecture 12'")
    sub.add_parser("close", help="close the open session")
    sub.add_parser("list", help="list all sessions")
    args = p.parse_args()

    db = AttendanceDB()
    try:
        if args.cmd == "open":
            try:
                sid = db.open_session(args.course, args.title)
            except ValueError as exc:
                print(f"ERROR: {exc}")
                return 1
            print(f"Opened session {sid} for {args.course}.")
        elif args.cmd == "close":
            active = db.active_session()
            if active is None:
                print("No session is open.")
                return 1
            db.close_session(active[0])
            print(f"Closed session {active[0]} ({active[1]}), "
                  f"{len(db.for_session(active[0]))} present.")
        else:
            rows = db.sessions()
            if not rows:
                print("No sessions yet.")
            for sid, course, title, opened, closed, present in rows:
                state = "OPEN" if closed is None else f"closed {closed}"
                print(f"  {sid:>3}  {course:<10} {title:<20} opened {opened}  {state}  "
                      f"present: {present}")
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
