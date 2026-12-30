# SecurePass — College Demo & Viva Cheat Sheet


---

## 0. Pre-Demo Setup (2 Minutes Before Evaluators Arrive)

1. Close Zoom, Teams, or the Windows Camera app so the webcam is free.
2. Have a **photo of your face open on your phone** to demonstrate a spoof attack.
3. Open PowerShell and navigate to `SecurePass`:
   ```powershell
   cd "C:\path\to\SecurePass"
   ```

---

## 1. Live Demo Script (5 Minutes)

### Step 1 — Privacy & Student Enrollment (~1 min)
- **Say:** *"SecurePass never saves face photos to disk. It extracts and stores only 128-dimensional mathematical embeddings in JSON."*
- **Run:**
  ```powershell
  .\.venv\Scripts\python.exe enroll.py --list
  ```
- **Enroll second teammate (or an evaluator) live:**
  ```powershell
  .\.venv\Scripts\python.exe enroll.py --id STUDENT002 --name "Student Two"
  ```
  *(Press `SPACE` 5 times while varying head angle slightly; press `q` to quit if needed.)*

---

### Step 2 — Class Session, 6-Layer Anti-Spoofing & Live Attendance (~2 min)
- **Open a class session first:**
  ```powershell
  .\.venv\Scripts\python.exe session.py open --course CS101
  .\.venv\Scripts\python.exe attendance.py
  ```
  - Useful options: `--no-lockout` (repeat attack demos without the 20 s lockout), `--no-screen-guard` (skip the pre-challenge screen/distance/hand guard), `--challenge random|headturn` (default `random`; `headturn` is the old left/right-only challenge), `--tasks` (default `default` = 4 head directions + blink; add `mouth` / `fingers` / `all` to include those), `--steps 3` (tasks per attempt), `--frames 5` (recognized frames before the challenge), `--threshold 0.363` (recognition similarity), `--timeout 6.0` (seconds per task), `--camera 0` (webcam index), `--no-model-liveness` (turn off the MiniFASNet photo/video check, on by default).
1. **Demo Spoof Rejection (Phone Photo / Video Attack):**
   - Hold your phone showing your photo or video in front of the webcam.
   - The **phone guard** rejects it at once with **`REJECTED: phone detected`**. Keep other phones out of view during the real demo. To show the layers below, restart with `--no-phone-guard`.
   - A photo or video that gets past the phone guard is rejected by the model check with **`REJECTED: spoof detected: photo / video / screen`**.
   - If the phone screen glares, has a visible border, jumps in distance, or your hand is seen holding it near the face, it immediately blocks with **`DENIED: ...`**.
   - Even if held steady, it cannot complete the **3-step random 4-direction (Left/Right/Up/Down) + frontal Blink challenge**, and after 3 failed tries it locks that student ID for **20 seconds**.
2. **Demo Real Attendance:**
   - Look straight at the camera → complete the **3 random tasks** shown on screen (4-direction arrows + frontal eye blink) → look straight for the final identity re-check.
   - Green banner appears: **`Attendance marked: Student One`**.
3. **Demo Duplicate Prevention:**
   - Complete the challenge a second time in the same session.
   - Banner shows: **`Student One: already marked in this session`** (enforced by SQLite `UNIQUE(student_id, session_id)`).
- Press `q` to close the webcam window, then close/list sessions if desired:
  ```powershell
  .\.venv\Scripts\python.exe session.py close
  .\.venv\Scripts\python.exe session.py list
  ```

---

### Step 3 — Faculty Web Dashboard & CSV Export (~1.5 min)
- **Run:**
  ```powershell
  .\.venv\Scripts\python.exe -m streamlit run dashboard.py
  ```
1. In the left sidebar under **Faculty Login**, type passcode: **`admin123`**.
2. Show the **By session** and **By date** tabs:
   - Point out **Present** count, timestamps, and cosine similarity scores.
   - Expand **Absent** to show enrolled students who have not marked attendance yet.
   - Click **Download CSV**.
3. Show **Security events** (failed liveness, screen/distance denials, lockouts, duplicate attempts), **By student**, **Summary**, and **Enrolled students** tabs.
- *(Press `Ctrl+C` in PowerShell when done with the dashboard.)*

---

### Step 4 — Unit Tests & Engineering Rigor (~30 sec)
- **Run:**
  ```powershell
  .\.venv\Scripts\python.exe -m unittest discover -s tests -v
  ```
- Point out that all **158 automated unit tests** pass.

---

## 2. Quick Viva Q&A

| Evaluator Question | Concise Answer |
|---|---|
| **What face detector do you use?** | **YuNet** (`face_detection_yunet_2023mar.onnx` via OpenCV `FaceDetectorYN`). It outputs the bounding box, confidence, and 5 landmarks (both eyes, nose tip, both mouth corners) at 30+ FPS on CPU. |
| **What face recognition model do you use?** | **SFace** (`face_recognition_sface_2021dec.onnx` via `FaceRecognizerSF`). It aligns the face crop using the 5 YuNet landmarks and extracts an L2-normalized **128-D embedding**. We match using **cosine similarity** (threshold `0.363`). |
| **How does your 6-layer anti-spoofing work?** | 0) **Phone Guard:** any phone in view is rejected (EfficientDet-Lite0). 1) **Physical Screen/Distance/Hand Guard:** Masks out the eye zone so glasses glare is ignored, while blocking full-screen phone glare, rectangular bezels, sudden distance jumps (`>55%` scale change), and hands holding a phone near the face. 2) **3-Step Random Challenge:** Picks 3 random tasks from 4 head directions (`Left/Right/Up/Down`) + frontal `Blink` (no task twice in a row; at least one blink; via MediaPipe FaceMesh EAR). 3) **3D vs Flat-2D Guard:** Blocks moving a flat photo across the screen. 4) **Final Frontal Identity Re-Check.** 5) **3-Fail 20s Lockout.** |
| **How do you distinguish glasses reflection from a phone screen?** | `non_eye_glare_ratio()` in `modules/screen_guard.py` masks out the rectangular band around `left_eye` and `right_eye`. Glasses only reflect inside that eye band, whereas a phone screen reflects across the forehead, cheeks, and chin and creates straight Canny bezel edges around the face. |
| **How do you calculate head yaw, pitch, and eye blink?** | MediaPipe FaceMesh gives 468 3D points. Two side points near the ears, the forehead and the chin give the direction the face is pointing, so we get yaw and pitch as angles, counted from the user's neutral pose (about 18 degrees left/right, 10 up, 8 down). Blink uses the 6-point Eye Aspect Ratio (EAR) dropping below 0.78 of baseline and reopening above 0.85, while looking straight. |
| **How is biometric privacy handled?** | No face images or video frames are ever saved to disk. Only 128-D numeric vectors are stored in `data/embeddings.json`. |
| **How do you prevent proxy or duplicate attendance?** | 6-layer anti-spoofing is designed to block proxy attendance via photos and videos, and a SQLite `UNIQUE(student_id, session_id)` constraint prevents duplicate entries in the same class session. |
