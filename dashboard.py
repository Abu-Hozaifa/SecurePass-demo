"""SecurePass dashboard (Milestone 5) - run attendance from the browser.

Teacher screen: open/close the class session and watch attendance arrive.
Student screen: mark attendance, or send an enrollment request.

Run:  streamlit run dashboard.py
Login: set SECUREPASS_PASSCODE in the environment (defaults to 'admin123').
Set SECUREPASS_PASSCODE="" to disable the passcode gate.
"""
import json
import os
import re
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from modules import camera_process, enrollment
from modules.attendance_db import (ATTENDANCE_COLUMNS, EVENT_COLUMNS, SESSION_COLUMNS,
                                   AttendanceDB)
from modules.face_store import DEFAULT_PATH, FaceStore

st.set_page_config(page_title="SecurePass Dashboard", layout="wide")
st.title("SecurePass - Attendance Dashboard")



def load_active():
    db = AttendanceDB()
    try:
        return db.active_session()
    finally:
        db.close()


@st.fragment(run_every=2)
def mark_attendance():
    active = load_active()
    if active is None:
        st.info("Please wait: your teacher has not opened a session yet.")
        return
    st.success(f"Attendance is open for {active[1]}.")
    running = camera_process.is_running()
    if st.button("Mark Attendance", key="mark", type="primary", disabled=running):
        st.session_state["camera_for"] = "mark"
        camera_process.start()
        st.rerun(scope="fragment")
    if st.session_state.get("camera_for") != "enroll":
        if running:
            st.info("The camera window is open. Look at it and follow the instructions. "
                    "It closes by itself once your attendance is marked (q closes it too).")
        error = camera_process.last_error()
        if error:
            st.error(error)


def enrollment_form():
    with st.form("enroll"):
        name = st.text_input("Name", key="name")
        roll = st.text_input("Roll number", key="roll")
        klass = st.text_input("Class", key="klass", placeholder="B.Tech 4th Year")
        branch = st.text_input("Branch", key="branch", placeholder="CSE AIML")
        sent = st.form_submit_button("Send enrollment request")
    if not sent:
        return
    try:
        enrollment.check_details(roll, name, klass, branch)
    except ValueError as exc:
        st.error(str(exc))
        return
    if camera_process.start(enrollment.camera_command(roll, name, klass, branch)):
        st.session_state["camera_for"] = "enroll"
        st.session_state["requested"] = roll.strip()
    else:
        st.warning("The camera is already open. Close it first, then send again.")


@st.fragment(run_every=2)
def enrollment_status():
    roll = st.session_state.get("requested")
    if not roll or st.session_state.get("camera_for") != "enroll":
        return
    if camera_process.is_running():
        st.info("In the camera window press SPACE 5 times, turning your head a little "
                "each time (q cancels).")
    elif camera_process.last_error():
        st.error(camera_process.last_error())
    elif roll in enrollment.pending():
        st.success(f"Request for roll number {roll} sent. Waiting for your teacher to approve it.")
    elif roll in FaceStore().data:
        st.success(f"Roll number {roll} is approved. You can mark attendance now.")


def student_screen():
    """No records are shown here: a student can only mark attendance or ask to enroll."""
    tab_mark, tab_enroll = st.tabs(["Mark Attendance", "New Enrollment"])
    with tab_mark:
        mark_attendance()
    with tab_enroll:
        enrollment_form()
        enrollment_status()


def plain(text: str) -> str:
    """Student-typed text must show as typed, not as Markdown or links."""
    return re.sub(r"([\\`*_\[\]()#<>!|~$:])", r"\\\1", text)


@st.fragment(run_every=3)
def enrollment_requests():
    requests = enrollment.pending()
    st.subheader(f"Enrollment requests: {len(requests)}")
    if requests:
        st.caption("Approve only if the student is in front of you and the details are correct.")
    for roll, r in requests.items():
        info, yes, no = st.columns([6, 1, 1])
        info.markdown(f"**{plain(r['name'])}** | Roll {plain(roll)} | Class {plain(r['class'])} "
                      f"| Branch {plain(r['branch'])} | sent {r['requested_at']}")
        if yes.button("Approve", key=f"approve_{roll}", type="primary"):
            try:
                enrollment.approve(roll)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.rerun()
        if no.button("Reject", key=f"reject_{roll}"):
            enrollment.reject(roll)
            st.rerun()


def session_controls():
    active = load_active()
    if active is None:
        st.warning("No session is open.")
        course = st.text_input("Course code", key="course", placeholder="CS101")
        if st.button("Start Session", key="start_session", type="primary"):
            db = AttendanceDB()
            try:
                db.open_session(course)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.rerun()
            finally:
                db.close()
    else:
        st.success(f"Session {active[0]} ({active[1]}) is open since {active[3]}.")
        if st.button("Close Session", key="close_session"):
            camera_process.stop()
            db = AttendanceDB()
            db.close_session(active[0])
            db.close()
            st.rerun()


screen = st.sidebar.radio("Screen", ["Teacher", "Student"], key="screen")
if screen == "Student":
    student_screen()
    st.stop()

passcode = os.environ.get("SECUREPASS_PASSCODE", "admin123")


def check_passcode():
    st.session_state["logged_in"] = st.session_state["passcode"] == passcode


def logout():
    st.session_state["logged_in"] = False


if passcode:
    # Remembered for this browser tab, so switching to the Student screen and back
    # does not ask again. Anyone at the laptop can do the same until Logout.
    if not st.session_state.get("logged_in"):
        with st.sidebar:
            st.subheader("Faculty Login")
            st.text_input("Passcode", type="password", key="passcode", on_change=check_passcode)
        st.info("Enter the faculty passcode in the sidebar to view attendance.")
        st.stop()
    st.sidebar.button("Logout", key="logout", on_click=logout)

session_controls()
enrollment_requests()

def forget_confirmation():
    st.session_state["confirm_remove"] = False


def remove_picked_student():
    FaceStore().remove(st.session_state["remove_pick"])
    forget_confirmation()


def remove_student_controls(students):
    st.markdown("**Remove a student**")
    pick = st.selectbox("Student to remove", list(students), key="remove_pick",
                        format_func=lambda sid: f"{students[sid]['name']} ({sid})",
                        on_change=forget_confirmation)
    sure = st.checkbox("Yes, delete this student's face data. Past attendance records are kept.",
                       key="confirm_remove")
    st.button("Remove student", key="remove", disabled=not (sure and pick),
              on_click=remove_picked_student)


@st.fragment(run_every=3)
def records():
    db = AttendanceDB()
    df = pd.DataFrame(db.all_records(), columns=ATTENDANCE_COLUMNS)
    sessions = pd.DataFrame(db.sessions(), columns=SESSION_COLUMNS)
    events = pd.DataFrame(db.events(), columns=EVENT_COLUMNS)
    active = db.active_session()
    db.close()

    enrolled, students = {}, {}
    if Path(DEFAULT_PATH).is_file():
        with open(DEFAULT_PATH, "r", encoding="utf-8") as fh:
            students = json.load(fh)
            enrolled = {sid: e["name"] for sid, e in students.items()}


    def absent_table(present_ids) -> pd.DataFrame:
        missing = {sid: n for sid, n in enrolled.items() if sid not in set(present_ids)}
        return pd.DataFrame({"student_id": list(missing), "name": list(missing.values())})


    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Enrolled students", len(enrolled))
    c2.metric("Sessions held", len(sessions))
    c3.metric("Attendance records", len(df))
    c4.metric("Security events", len(events))
    if active:
        live = df[df["session_id"] == active[0]].sort_values("time", ascending=False)
        st.subheader(f"Live: {len(live)} present")
        st.dataframe(live[["student_id", "name", "time"]], width="stretch", hide_index=True)

    tab_sess, tab_day, tab_student, tab_summary, tab_events, tab_enrolled = st.tabs(
        ["By session", "By date", "By student", "Summary", "Security events", "Enrolled students"])

    with tab_sess:
        if sessions.empty:
            st.info("No sessions yet.")
        else:
            st.dataframe(sessions, width="stretch", hide_index=True)
            label = {f"Session {r.session_id} - {r.course} ({r.opened_at})": r.session_id
                     for r in sessions.itertuples()}
            pick = label[st.selectbox("Session", list(label))]
            sess_df = df[df["session_id"] == pick]
            st.write(f"**{len(sess_df)} present in session {pick}**")
            st.dataframe(sess_df, width="stretch", hide_index=True)
            if enrolled:
                absent = absent_table(sess_df["student_id"])
                with st.expander(f"Absent ({len(absent)})"):
                    st.table(absent)
            st.download_button("Download session CSV", sess_df.to_csv(index=False),
                               file_name=f"attendance_session_{pick}.csv", mime="text/csv")

    with tab_day:
        chosen = st.date_input("Date", value=date.today()).isoformat()
        day_df = df[df["date"] == chosen]
        st.write(f"**{len(day_df)} attendance records on {chosen}**")
        st.dataframe(day_df, width="stretch", hide_index=True)
        st.download_button("Download CSV", day_df.to_csv(index=False),
                           file_name=f"attendance_{chosen}.csv", mime="text/csv")

    with tab_student:
        if df.empty:
            st.info("No attendance recorded yet.")
        else:
            label = {f"{r.name} ({r.student_id})": r.student_id
                     for r in df.drop_duplicates("student_id").itertuples()}
            pick = st.selectbox("Student", sorted(label))
            hist = df[df["student_id"] == label[pick]]
            st.write(f"**Present in {len(hist)} of {len(sessions)} sessions**")
            st.dataframe(hist, width="stretch", hide_index=True)

    with tab_summary:
        if df.empty or sessions.empty:
            st.info("No attendance recorded yet.")
        else:
            total = len(sessions)
            summary = df.groupby(["student_id", "name"]).size().reset_index(name="sessions_present")
            summary["attendance_%"] = (summary["sessions_present"] / total * 100).round(1)
            st.caption(f"Based on {total} session(s).")
            st.dataframe(summary.sort_values("sessions_present", ascending=False),
                         width="stretch", hide_index=True)
            st.bar_chart(df.groupby("session_id").size())

    with tab_events:
        if events.empty:
            st.info("No rejected or suspicious attempts recorded.")
        else:
            st.caption("Rejected attempts. No images are stored, only these rows.")
            st.bar_chart(events["event_type"].value_counts())
            st.dataframe(events, width="stretch", hide_index=True)

    with tab_enrolled:
        if not enrolled:
            st.info("No students enrolled yet. Use the Student screen, New Enrollment tab.")
        else:
            rows = [{"student_id": sid, "name": e["name"], "class": e.get("class", ""),
                     "branch": e.get("branch", "")} for sid, e in students.items()]
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            remove_student_controls(students)


records()
