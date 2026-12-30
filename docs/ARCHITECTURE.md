# SecurePass — Architecture & Report Notes

**Project:** AI-Powered Biometric Attendance & Anti-Spoofing System  

---

## 1. System Architecture

```mermaid
flowchart LR
    Cam["Webcam (DirectShow)"] --> Phone["Phone Guard\n(EfficientDet-Lite0)"]
    Phone -->|No phone in view| Det["Face Detection (YuNet ONNX)"]
    Det -->|Box + 5 Landmarks| Guard["Physical Screen & Distance Guard\n(Eye-Excluded Glare, Bezel, Scale Jump, Hand)"]
    Guard --> Rec["Face Recognition (SFace ONNX)"]
    Rec -->|128-D Cosine Match| Store[("Embeddings Store\ndata/embeddings.json")]
    Rec -->|5 Frames + Not Locked| Chal["3-Step Random Liveness Challenge\n(4-Dir Head L/R/U/D + Frontal Blink)"]
    Chal -->|Final Frontal ID Re-Check| DB[("SQLite Attendance DB\nsessions, attendance, security_events")]
    DB --> Dash["Streamlit Web Dashboard\n& CSV Export"]
```

---

## 2. Module Breakdown

| Module / Script | Role | Key Details |
|---|---|---|
| `modules/phone_guard.py` | Phone detection | MediaPipe ObjectDetector with EfficientDet-Lite0 (COCO "cell phone") on every 2nd frame; rejects after 2 consecutive detections and logs `phone_detected` once per episode. |
| `modules/face_detection.py` | Face & landmark detection | Uses OpenCV `FaceDetectorYN` with YuNet (`face_detection_yunet_2023mar.onnx`). Outputs bounding box, confidence, and 5 facial landmarks (right/left eye, nose, right/left mouth). |
| `modules/face_recognition.py` | Feature extraction | Uses OpenCV `FaceRecognizerSF` with SFace (`face_recognition_sface_2021dec.onnx`). Aligns face via the 5 landmarks and extracts an L2-normalized 128-D embedding. |
| `modules/face_store.py` | Privacy-preserving storage | Stores only 128-D numeric vectors in `data/embeddings.json`—never raw photos. Matches faces using cosine similarity (default threshold `0.363`). |
| `modules/screen_guard.py` | Pre-challenge & continuous physical spoof guard | Masks out the eye/glasses band so spectacles glare is ignored; denies full-screen phone glare (`>42%` of non-eye face area), rectangular phone bezels, abnormal distance or sudden `>55%` scale jumps, and hands holding devices near the face; enforces a 3-fail 20s `SpoofLockout`. |
| `modules/face_features.py` | Pose, eye blink & hand geometry | Computes horizontal `yaw_ratio`, vertical `pitch_ratio`, 6-point Eye Aspect Ratio (`eye_aspect_ratio`) from MediaPipe FaceMesh, and `is_hand_holding_near_face` from MediaPipe Hands. |
| `modules/random_challenge.py` | Active multi-task liveness state machine | Records personal neutral baseline (pitch, EAR, face center), then requires 3 random tasks (no task twice in a row; at least one blink by default) from 4 head directions (`Left / Right / Up / Down`) + frontal `Blink`, with a 3D-rotation vs flat-2D-translation guard. |
| `modules/challenge_setup.py` | Shared challenge CLI & dispatch | Wires `RandomChallenge`, `FeatureExtractor`, and 4-way arrow overlay across `attendance.py`, `evaluate.py`, and `challenge_test.py`. |
| `modules/anti_spoofing.py` | Photo / video / screen check | MiniFASNetV2 photo/video/screen check, on by default: the mean 'real' score over the attempt must be at least 0.5 (`--spoof-threshold`; below 0.3 it is rejected at once), otherwise it is rejected as `spoof detected`. It cannot tell which of photo, video or screen it saw. An early test (`spoof_test.py`, 31 October 2026) scored every attack as real; later trials separated live from attack. These limits come from those trials (one laptop, two people), so they must be re-checked on other cameras and lighting. |
| `modules/attendance_db.py` | Session-based SQLite persistence | Tables `sessions`, `attendance` (`UNIQUE(student_id, session_id)`), and `security_events`. Automatically migrates legacy per-day tables. |
| `session.py` / `attendance.py` | Session CLI & live attendance station | Opens/closes class sessions and runs the full 6-layer anti-spoofing attendance flow with post-challenge frontal identity re-verification. |
| `evaluate.py` / `modules/metrics.py` | Biometric evaluation suite | Measures FAR, FRR, EER, ISO/IEC 30107-3 APCER, BPCER, ACER, 95% Wilson intervals, and per-stage CPU latency. |
| `dashboard.py` | Faculty web UI | Passcode-protected Streamlit app (`admin123` default) with session view, daily view, absent list, per-student history, security events chart, and CSV download. |

---

## 3. Experimental Findings & 6-Layer Anti-Spoofing Evolution

1. **Passive Single-Frame CNN (MiniFASNetV2 / V1SE):**
   - Evaluated 5 independent ONNX exports across 20 preprocessing configurations over 4 scenarios (`live`, `phone_photo`, `print_photo`, `video_replay`).
   - On our standard laptop webcam, passive texture models saturated near `1.00` ("real") for both real faces and high-resolution phone/printed attacks due to webcam compression and lighting domain shift.
2. **1-Step & 2-Step Left/Right Head-Turn Prototypes:**
   - The 1-step challenge accepted 80% of live trials and rejected 80% of spoof trials (`docs/challenge_test_summary.md`), with 20% false accepts from single-frame landmark jitter.
   - Upgrading to a 2-step held left/right sweep stopped single-frame jitter, but left only 2 possible direction sequences (`L→R` or `R→L`).
3. **Final 6-Layer Defense (`phone_guard.py` + `screen_guard.py` + `random_challenge.py`):**
   - **Layer 0 (Phone Guard):** Any phone in view is rejected before recognition or the challenge, with reason `phone detected`. It does not count toward the lockout.
   - **Layer 1 (Physical Screen, Distance & Hand Guard):** Excludes the eye/glasses band so spectacles reflections are ignored, while denying full-screen phone glare (`>42%`), rectangular bezels, sudden `>55%` scale jumps (phone pushed toward camera), and hands holding devices near the face border.
   - **Layer 2 (3-Step Random 4-Direction + Frontal Blink Challenge):** Draws 3 random tasks from `head_left`, `head_right`, `head_up`, `head_down`, and frontal `blink` (no task twice in a row; at least one blink by default). Each task times out after 6.0 s.
   - **Layer 3 (3D Head Rotation vs. Flat-2D Translation Guard):** Head turns must be held for $\ge 4$ consecutive frames and $\ge 0.3\text{ s}$ while the face centre stays within `1.40` face widths of the neutral centre, plus a `0.85` face-width inter-frame jump guard.
   - **Layer 4 (Post-Challenge Frontal Identity Re-Verification):** Re-verifies identity with SFace on the final frontal frame.
   - **Layer 5 (20-Second Cooldown Lockout):** Locks a student ID for 20 seconds after 3 consecutive failed attempts (`attendance.py`, `SpoofLockout(max_failures=3, cooldown_s=20.0)`) and logs `repeated_spoof_lockout`.
   - Verified by **158 automated unit tests** (`python -m unittest discover -s tests -v`).

---

## 4. Privacy & Security Considerations

- **Biometric Privacy:** No face images or video frames are ever written to disk. Only 128-D float embeddings are stored, and `data/` is excluded via `.gitignore`.
- **Duplicate Prevention:** Enforced per lecture session at the database level via SQLite `UNIQUE(student_id, session_id)`.
- **Access Control:** Dashboard requires a faculty passcode (`SECUREPASS_PASSCODE`, default `admin123`).
- **Known Limitations:** A real-time 3D/deepfake puppeteering attack could still pass. Depth/IR cameras and encrypted templates are recommended for high-security deployments.
