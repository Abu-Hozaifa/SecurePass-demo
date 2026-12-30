"""Milestone 1 demo: webcam + live face detection.

Run:  python webcam_demo.py [--camera 0] [--model models/face_detection_yunet_2023mar.onnx]
Keys: q or ESC = quit.
Nothing is saved to disk; frames are only shown on screen.
"""
import argparse
import sys
import time

import cv2

from modules.overlay import put_text
from modules.face_detection import FaceDetectorError, YuNetDetector


def open_camera(index: int) -> cv2.VideoCapture:
    """Open the webcam (DirectShow on Windows is the most reliable backend)."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Cannot open camera {index}. Check that it is connected, not used by "
            "another app (Zoom/Teams), and that Windows camera privacy allows desktop apps.")
    return cap


def main() -> int:
    parser = argparse.ArgumentParser(description="SecurePass webcam face detection demo")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", default="models/face_detection_yunet_2023mar.onnx")
    args = parser.parse_args()

    try:
        detector = YuNetDetector(args.model)
        cap = open_camera(args.camera)
    except (FaceDetectorError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        return 1

    status, fps, last = "Running", 0.0, time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("ERROR: camera stopped returning frames.")
                return 1
            faces = detector.detect(frame)
            for f in faces:
                x, y, w, h = f.box
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
                put_text(frame, f"{f.confidence:.2f}", (x, y - 6), (0, 200, 0), 0.5, 1)
                for px, py in f.landmarks:
                    cv2.circle(frame, (int(px), int(py)), 2, (0, 0, 255), -1)
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
            last = now
            put_text(frame, f"Faces: {len(faces)}  FPS: {fps:.1f}  Status: {status}",
                     (10, 24), (255, 120, 0), 0.6)
            cv2.imshow("SecurePass - Milestone 1 (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
