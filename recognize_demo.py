"""Live face recognition + anti-spoofing against enrolled students.

Run:  python recognize_demo.py [--camera 0] [--threshold 0.363] [--model-liveness]
Keys: q or ESC = quit.
Recognition only. Real anti-spoofing (head-turn challenge) is in attendance.py.
"""
import argparse
import sys

import cv2

from modules.anti_spoofing import LivenessDetector
from modules.face_detection import FaceDetectorError, YuNetDetector
from modules.face_recognition import SFaceRecognizer
from modules.face_store import FaceStore
from modules.overlay import put_text
from webcam_demo import open_camera


def main() -> int:
    p = argparse.ArgumentParser(description="SecurePass recognition + anti-spoofing demo")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--threshold", type=float, default=0.363, help="recognition cosine threshold")
    p.add_argument("--live-threshold", type=float, default=0.5, help="min 'real' probability")
    p.add_argument("--model-liveness", action="store_true",
                   help="experimental: also show the MiniFASNet score (it did NOT separate live/fake in our tests)")
    args = p.parse_args()
    args.no_liveness = not args.model_liveness

    store = FaceStore()
    if not store.data:
        print("ERROR: no one is enrolled. Run enroll.py first.")
        return 1
    try:
        detector = YuNetDetector("models/face_detection_yunet_2023mar.onnx")
        recognizer = SFaceRecognizer("models/face_recognition_sface_2021dec.onnx")
        liveness = None if args.no_liveness else LivenessDetector(
            "models/minifasnet_v2.onnx", args.live_threshold)
        cap = open_camera(args.camera)
    except (FaceDetectorError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        return 1

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("ERROR: camera stopped returning frames.")
                return 1
            for f in detector.detect(frame):
                x, y, w, h = f.box
                live = liveness.check(frame, f) if liveness else None
                if liveness and (live is None or not live.is_real):
                    color = (0, 0, 255)
                    score = 0.0 if live is None else live.real_score
                    label = f"SPOOF (real {score:.2f})"
                else:
                    emb = recognizer.embed(frame, f)
                    sid, name, score = (None, None, 0.0) if emb is None else store.match(emb, args.threshold)
                    color = (0, 200, 0) if sid else (0, 165, 255)
                    label = f"{name} ({score:.2f})" if sid else f"Unknown ({score:.2f})"
                    if live:
                        label += f" real {live.real_score:.2f}"
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                put_text(frame, label, (x, y - 6), color, 0.6)
            cv2.imshow("SecurePass - Recognition + Anti-spoofing (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
