"""Read-only helper: shows how far YOUR head moves, in degrees from the 3D face mesh.

Run from the SecurePass folder:  python tools_pitch_check.py [--camera 0]
Look straight for 2 s (baseline), then look UP, DOWN, LEFT and RIGHT as you would in the
challenge. With the default limits a task needs about: up 10, down 8, left / right 18 degrees.
Nothing is saved. Press q to quit.
"""
import argparse
import time

import cv2
import numpy as np

from modules.face_detection import YuNetDetector
from modules.face_features import FeatureExtractor
from modules.overlay import draw_mesh, put_text
from webcam_demo import open_camera


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()
    det = YuNetDetector("models/face_detection_yunet_2023mar.onnx")
    extractor = FeatureExtractor()
    cap = open_camera(args.camera)
    win = "head check (q = quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 960)
    base, t0 = [], time.time()
    up = down = left = right = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        faces = det.detect(frame)
        lines = ["no face - sit in front of the camera"]
        if faces:
            f = max(faces, key=lambda d: d.box[2] * d.box[3])
            feats = extractor.extract(frame, f.box, {"mesh"})
            if feats.pose is not None:
                draw_mesh(frame, feats.mesh, (0, 255, 255))
                yaw, pitch = feats.pose
                if time.time() - t0 < 2.0 or not base:
                    base.append(pitch)
                    lines = ["LOOK STRAIGHT (baseline)..."]
                else:
                    d = pitch - float(np.mean(base))
                    up, down = max(up, -d), max(down, d)
                    left, right = max(left, -yaw), max(right, yaw)
                    lines = [f"now: yaw {yaw:+.0f}  tilt {d:+.0f}",
                             f"max up {up:.0f} (need 10)   down {down:.0f} (need 8)",
                             f"max left {left:.0f}  right {right:.0f} (need 18)"]
        for i, line in enumerate(lines):
            put_text(frame, line, (10, 30 + 30 * i), (0, 255, 255), 0.7)
        cv2.imshow(win, frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()
    extractor.close()
    print(f"degrees: up {up:.0f}  down {down:.0f}  left {left:.0f}  right {right:.0f}")


if __name__ == "__main__":
    main()
