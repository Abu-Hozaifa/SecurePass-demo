# SecurePass – AI-Powered Biometric Attendance & Anti-Spoofing System


**Status:** all five milestones implemented: face detection, recognition, 6-layer anti-spoofing (phone guard + physical screen/distance/hand guard + 3-step random 4-direction head & frontal blink challenge + post-challenge ID re-verification + 20s lockout), session-based attendance log with security events, dashboard, evaluation tool (`evaluate.py`).

## Quick start (no commands)

Double-click `Start SecurePass.bat`. The dashboard opens in the browser with two screens (left sidebar):

- **Teacher** (passcode): Start Session, watch attendance arrive live, Close Session. The login stays until Logout or a page refresh. The Enrolled students tab can remove a student.
- **Student** (New Enrollment tab): fill name, roll number, class and branch, then capture the face. The teacher sees the request and approves or rejects it.
- **Student**: Mark Attendance opens the camera window on the same laptop; it closes by itself after the student is marked. A student already marked in the session is told so without a new liveness test.

## Pipeline

webcam → phone guard (any phone in view = rejected, `modules/phone_guard.py`) → face detection (YuNet) → pre-challenge screen/distance/hand guard (`modules/screen_guard.py`) → recognition (SFace) → 3-step random liveness challenge (4 head directions L/R/U/D + frontal eye blink, `modules/random_challenge.py`) → post-challenge frontal identity re-check → session check + SQLite attendance log (one record per student per session; rejected attempts & 3-fail 20s lockouts go to `security_events`) → Streamlit dashboard

Privacy: no images are saved. Only face embeddings (`data/embeddings.json`) and attendance records (`data/database/attendance.db`) are stored; both are git-ignored.

## Setup (PowerShell, from the `SecurePass` folder)

```powershell
# Python 3.11 is required (3.14 may lack wheels for dependencies)
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Download the four models (sources/licenses in `models/README.md`). Always run commands from inside `SecurePass` and use the venv's python (`.\.venv\Scripts\python.exe`).

If activation is blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Run

```powershell
python check_environment.py                                   # versions + camera check
python webcam_demo.py                                         # Milestone 1: face detection
python enroll.py --id STUDENT001 --name "Student One"      # Milestone 2: enroll (SPACE x5)
python enroll.py --list                                       # list enrolled students
python enroll.py --remove STUDENT001                       # remove a student
python recognize_demo.py                                      # recognition demo
python session.py open --course CS101                       # open a class session (required)
python attendance.py                                          # mark attendance (6-layer anti-spoofing, once per session)
python session.py close                                       # close the session
python session.py list                                        # list sessions and head counts
python export_attendance.py [--date YYYY-MM-DD | --session N] # print + CSV in data/exports/
python evaluate.py probe|trial|bench|report                   # evaluation (docs/EVALUATION_RUN_SHEET.md)
streamlit run dashboard.py                                    # Milestone 5: web dashboard (passcode: admin123)
python -m unittest discover -s tests -v                       # run all 191 unit tests
```

(Prefix each with `.\.venv\Scripts\python.exe`; for the dashboard use `.\.venv\Scripts\python.exe -m streamlit run dashboard.py`.)

Quit camera windows with q or ESC.

## Tuning

| Option | Default | Meaning |
|---|---|---|
| `--camera` | 0 | Webcam index (try `1` if the default camera fails to open) |
| `--threshold` | 0.363 | Recognition cosine similarity; raise to be stricter |
| `--frames` (attendance.py) | 5 | Consecutive recognized frames before the challenge starts |
| `--challenge` | `random` | `random` = random mix of 4 head directions + blink; `headturn` = old 2-step left/right challenge (historical) |
| `--tasks` | `default` | Task pool: `default` (4 head dirs + blink), `head`, `blink`, `mouth`, `fingers`, or `all`. Mouth and fingers are opt-in only |
| `--steps` | 3 | Number of random tasks per attendance attempt |
| `--pose` | `mesh` | Head angles from the 3D face mesh (not drawn during attendance), or `landmarks` for the old 5 points |
| `--turn-threshold` | 0.30 | Head left/right yaw threshold; lower = easier |
| `--pitch-threshold` | 0.07 | Head up pitch delta threshold; lower = easier |
| `--down-threshold` | 0.05 | Head down pitch delta threshold; lower = easier |
| `--mouth-delta` | 0.20 | Mouth-open threshold (only used by the `mouth` task); lower = easier |
| `--timeout` | 6.0 | Seconds allowed per task (and per wait for a straight face) |
| `--no-screen-guard` | off | Disable pre-challenge screen glare / bezel / distance / hand guard |
| `--no-lockout` | off | Disable the 3-fail 20 s lockout (for repeated attack demos only) |
| `--no-model-liveness` | off | Disable the MiniFASNet photo / video / screen check (on by default) |
| `--spoof-threshold` | 0.5 | Mean MiniFASNet 'real' score needed; higher = stricter |
| `--no-phone-guard` | off | Disable the phone guard (attendance.py, evaluate.py trial, challenge_test.py) |
| `--phone-threshold` | 0.5 | Phone detector score threshold; lower = catches more phones, more false alarms |

## Evaluation and research paper

Pilot run on 6 December 2026 (one probe subject, two enrolled identities, one laptop webcam; details in `docs/EVALUATION_RUN_SHEET.md`):

- Full system with the phone guard on: 16 of 20 live attempts accepted (BPCER 20%), 0 of 20 printed photos and 0 of 6 phone photos accepted.
- Phone guard off: 12 of 20 live accepted, 0 of 20 printed, 0 of 20 phone photos and 0 of 21 video replays accepted. The challenge alone let 2 of 20 video replays through.
- Recognition at threshold 0.363: FRR 0% (0 of 20), FAR 5% (1 of 20). About 29 frames per second on the CPU.
- The pilot used the same pitch threshold (0.10) for head up and head down. `--down-threshold 0.07` was added afterwards, so re-run the trials before quoting results for the current defaults.
- Results are early evidence only; the planned 20-person volunteer study has not been run.

Raw trial files are written to `results/` (git-ignored).


## Limitations

- Anti-spoofing combines a phone guard, a physical screen/distance/hand guard and a 3-step random 4-direction + blink challenge; a real-time 3D deepfake could still pass.
- The phone guard rejects a real student who has a phone in view, and it may miss a phone whose body is not visible (screen filling the frame).
- Recognition accuracy depends on lighting and enrollment quality (vary head angle).
- Dashboard is read-only and protected only by a shared passcode; run it on a trusted machine.
- Databases created by older versions (one record per day) are migrated automatically: each old day becomes a closed `LEGACY` session.

## Common errors

| Message | Fix |
|---|---|
| `No module named 'cv2'` | Wrong Python. Use `.\.venv\Scripts\python.exe` (the editor Run button may use system Python) |
| File/venv not found | You are in the wrong folder; `cd` into `SecurePass` |
| Cannot open camera | Close Zoom/Teams/Camera app; Settings → Privacy → Camera → allow desktop apps; try `--camera 1` |
| Model not found / fails to load | Re-download the model (a partial download causes parse errors) |
| `python` opens the Microsoft Store | Use the venv's python |

## Models & Anti-Spoofing Architecture

- **Detection:** YuNet (OpenCV Zoo, MIT) behind a replaceable `BaseFaceDetector` in `modules/face_detection.py`.
- **Recognition:** SFace (OpenCV Zoo, Apache-2.0), `modules/face_recognition.py`.
- **6-Layer Anti-Spoofing:**
  0. **Phone Guard (`modules/phone_guard.py`):** MediaPipe ObjectDetector with EfficientDet-Lite0 (COCO "cell phone"). The detector runs on every 2nd frame (about 50 ms per run on a laptop CPU); a phone seen in 2 consecutive runs is rejected at once with reason `phone detected`, before recognition or the challenge, and logged as `phone_detected`. It does not count toward the lockout. An on-screen warning asks users to keep their phone aside.
  1. **Physical Screen & Distance Guard (`modules/screen_guard.py`):** Masks out the eye/glasses band so spectacles reflections are ignored, while denying full-screen phone glare, rectangular Canny phone bezels, abnormal face distances or sudden >55% scale jumps, and hands holding a phone/photo near the face border.
  2. **3-Step Random Challenge (`modules/random_challenge.py`):** Draws 3 random tasks from 4 head directions (Left, Right, Up, Down via YuNet yaw & pitch) and frontal eye blink (via MediaPipe FaceMesh 6-point Eye Aspect Ratio). By default no task appears twice in a row and at least one task is a blink. Each task has a 6 s timeout.
  3. **3D Rotation vs. Flat-2D Motion Guard:** Requires holding head turns for 4+ frames and $\ge 0.3\text{ s}$ while the face centre stays within 1.40 face widths of its neutral position, plus a 0.85 face-width inter-frame jump guard.
  4. **Post-Challenge Frontal Identity Re-Verification:** Re-matches the frontal face with SFace after the final task.
  5. **Cooldown Lockout:** 3 consecutive failed attempts lock that student ID for 20 seconds and log `repeated_spoof_lockout`.
- **Passive check (`modules/anti_spoofing.py`):** MiniFASNetV2 photo/video/screen check, on by default: the mean 'real' score over the attempt must be at least 0.5 (`--spoof-threshold`; below 0.3 it is rejected at once), otherwise it is rejected as `spoof detected`. It cannot tell which of photo, video or screen it saw. An early test (`spoof_test.py`, 31 October 2026) scored every attack as real; later trials separated live from attack. These limits come from those trials (one laptop, two people), so they must be re-checked on other cameras and lighting.
