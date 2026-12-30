"""Milestone 2: enroll and manage students.

Usage:
  python enroll.py --id STUDENT001 --name "Student One" [--samples 5]
  python enroll.py --list
  python enroll.py --remove STUDENT001

Keys during capture: SPACE = capture a sample (1 face visible), q/ESC = quit.
Only face embeddings are stored (data/embeddings.json); no images are saved.
Tip: vary your head angle slightly between samples (stay roughly frontal).
Each sample must pass a quality gate (size, sharpness, frontal pose, sane landmarks,
consistent with the earlier samples); see modules/face_quality.py.
"""
import argparse
import sys

import cv2
import numpy as np

from modules import enrollment
from modules.face_detection import FaceDetectorError, YuNetDetector
from modules.face_recognition import SFaceRecognizer
from modules.face_quality import consistent_with_session, enrollment_check
from modules.face_store import DEFAULT_THRESHOLD, FaceStore
from modules.overlay import put_text
from webcam_demo import open_camera


def main() -> int:
    p = argparse.ArgumentParser(description="SecurePass enrollment & student management")
    p.add_argument("--list", action="store_true", help="list all enrolled students and exit")
    p.add_argument("--remove", metavar="ID", help="remove an enrolled student by ID and exit")
    p.add_argument("--id", help="student/roll number (required when enrolling)")
    p.add_argument("--name", help="student full name (required when enrolling)")
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--request", action="store_true",
                   help="do not enroll: send a request for the teacher to approve")
    p.add_argument("--class-name", default="", help="class, used with --request")
    p.add_argument("--branch", default="", help="branch, used with --request")
    args = p.parse_args()

    store = FaceStore()

    if args.list:
        if not store.data:
            print("No students enrolled.")
        else:
            print(f"Enrolled students ({len(store.data)}):")
            for sid, entry in store.data.items():
                print(f"  {sid}  {entry['name']}  ({len(entry['embeddings'])} samples)")
        return 0

    if args.remove:
        if store.remove(args.remove):
            print(f"Removed student {args.remove}.")
            return 0
        print(f"Student {args.remove} not found.")
        return 1

    if not args.id or not args.name:
        p.error("Provide --id and --name to enroll, or use --list / --remove ID.")
    if args.samples < 1:
        p.error("--samples must be at least 1.")

    try:
        detector = YuNetDetector("models/face_detection_yunet_2023mar.onnx")
        recognizer = SFaceRecognizer("models/face_recognition_sface_2021dec.onnx")
        cap = open_camera(args.camera)
    except (FaceDetectorError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        return 1

    embeddings, msg = [], "Press SPACE to capture"
    try:
        while len(embeddings) < args.samples:
            ok, frame = cap.read()
            if not ok:
                print("ERROR: camera stopped returning frames.")
                return 1
            faces = detector.detect(frame)
            shown = frame.copy()
            for f in faces:
                x, y, w, h = f.box
                cv2.rectangle(shown, (x, y), (x + w, y + h), (0, 200, 0), 2)
            put_text(shown, f"{args.name}: {len(embeddings)}/{args.samples}  {msg}", (10, 24),
                     (255, 120, 0), 0.6)
            cv2.imshow("SecurePass - Enrollment", shown)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                print("ERROR: Cancelled; nothing saved.")
                return 1
            if key == 32:
                if len(faces) != 1:
                    msg = f"Need exactly 1 face (saw {len(faces)})"
                    continue
                aligned = recognizer.align(frame, faces[0])
                quality = enrollment_check(faces[0], aligned)
                if not quality.ok:
                    msg = f"Rejected: {quality.reason}"
                    continue
                emb = recognizer.embed_aligned(aligned)
                if emb is None:
                    msg = "Could not process face, try again"
                    continue
                if not consistent_with_session(emb, embeddings):
                    msg = "Rejected: does not match earlier samples"
                    continue
                embeddings.append(emb)
                msg = "Captured. Change angle slightly"
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if args.request:
        try:
            enrollment.submit(args.id, args.name, args.class_name, args.branch, embeddings)
        except ValueError as exc:
            print(f"ERROR: {exc}")
            return 1
        print(f"Request sent for {args.name} ({args.id}).")
        return 0

    # Refuse to enroll a face that already matches a DIFFERENT student: that would create
    # two identities for one person and make later matches ambiguous or wrong.
    mean = np.mean(embeddings, axis=0)
    mean /= np.linalg.norm(mean)
    clashes = {sid: s for sid, s in store.scores(mean).items()
               if sid != args.id and s >= DEFAULT_THRESHOLD}
    if clashes:
        sid = max(clashes, key=clashes.get)
        print(f"ERROR: this face already matches enrolled student {sid} "
              f"({store.data[sid]['name']}, score {clashes[sid]:.3f}). Nothing saved.")
        return 1
    store.add(args.id, args.name, embeddings)
    print(f"Enrolled {args.name} ({args.id}) with {len(embeddings)} samples.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
