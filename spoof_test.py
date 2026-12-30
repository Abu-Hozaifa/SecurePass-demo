"""Anti-spoofing evaluation tool.

Run:  python spoof_test.py [--camera 0] [--frames 60] [--live-threshold 0.5]
                           [--scenarios live phone_photo print_photo video_replay]

For each scenario it asks you to present that kind of face to the camera, records
the liveness 'real' probability for --frames frames, then prints a table and saves
  docs/spoof_test_results.csv   (per-frame scores)
  docs/spoof_test_summary.md    (summary table you can paste into the report)

Expected: 'live' should mostly PASS; every attack scenario should mostly be REJECTED.
Keys during capture: q or ESC = abort.
"""
import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from modules.anti_spoofing import LivenessDetector
from modules.face_detection import FaceDetectorError, YuNetDetector
from modules.overlay import put_text
from webcam_demo import open_camera

DESCRIPTIONS = {
    "live": "Your real face, looking at the camera (should PASS)",
    "phone_photo": "A photo of your face shown on a phone screen (should be REJECTED)",
    "print_photo": "A printed photo of your face (should be REJECTED)",
    "video_replay": "A video of your face playing on a phone/laptop (should be REJECTED)",
}


def run_scenario(name, cap, detector, liveness, frames, win):
    """Wait for SPACE, then record `frames` scores. Returns list of scores, or None if aborted."""
    print(f"\n=== {name}: {DESCRIPTIONS.get(name, '')}")
    print("Position the face, then press SPACE to start recording (q = abort).")
    scores, recording = [], False
    while len(scores) < frames:
        ok, frame = cap.read()
        if not ok:
            print("ERROR: camera stopped returning frames.")
            return None
        faces = detector.detect(frame)
        shown = frame.copy()
        status = f"{name}: press SPACE to record"
        if faces:
            f = max(faces, key=lambda r: r.box[2] * r.box[3])      # largest face
            x, y, w, h = f.box
            res = liveness.check(frame, f)
            if res is not None:
                color = (0, 200, 0) if res.is_real else (0, 0, 255)
                cv2.rectangle(shown, (x, y), (x + w, y + h), color, 2)
                put_text(shown, f"real {res.real_score:.2f}", (x, y - 6), color, 0.6)
                if recording:
                    scores.append(res.real_score)
        elif recording:
            status = f"{name}: no face - keep it in view"
        if recording:
            status = f"{name}: recording {len(scores)}/{frames}"
        put_text(shown, status, (10, 24), (255, 120, 0), 0.6)
        cv2.imshow(win, shown)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            return None
        if key == 32:
            recording = True
    return scores


def main() -> int:
    p = argparse.ArgumentParser(description="SecurePass anti-spoofing evaluation")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--frames", type=int, default=60)
    p.add_argument("--live-threshold", type=float, default=0.5)
    p.add_argument("--scenarios", nargs="+", default=list(DESCRIPTIONS), choices=list(DESCRIPTIONS))
    args = p.parse_args()

    try:
        detector = YuNetDetector("models/face_detection_yunet_2023mar.onnx")
        liveness = LivenessDetector("models/minifasnet_v2.onnx", args.live_threshold)
        cap = open_camera(args.camera)
    except (FaceDetectorError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        return 1

    results = {}
    try:
        for name in args.scenarios:
            scores = run_scenario(name, cap, detector, liveness, args.frames,
                                  "SecurePass - Spoof test (q to abort)")
            if scores is None:
                print("Aborted; saving what was recorded so far.")
                break
            results[name] = scores
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if not results:
        print("No data recorded.")
        return 1

    thr = args.live_threshold
    lines = [f"Anti-spoofing test - {datetime.now():%Y-%m-%d %H:%M}, "
             f"{args.frames} frames/scenario, threshold {thr}", "",
             "| Scenario | Expected | Mean real | Min | Max | Frames passed | Correct |",
             "|---|---|---|---|---|---|---|"]
    for name, s in results.items():
        a = np.array(s)
        passed = float((a >= thr).mean() * 100)
        expected = "PASS" if name == "live" else "REJECT"
        correct = passed if name == "live" else 100 - passed
        lines.append(f"| {name} | {expected} | {a.mean():.2f} | {a.min():.2f} | {a.max():.2f} "
                     f"| {passed:.0f}% | {correct:.0f}% |")
    lines += ["", "'Correct' = % of frames classified as expected (live accepted / attacks rejected)."]
    table = "\n".join(lines)
    print("\n" + table)

    Path("docs").mkdir(exist_ok=True)
    with open("docs/spoof_test_results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["scenario", "frame", "real_score"])
        for name, s in results.items():
            w.writerows((name, i, f"{v:.4f}") for i, v in enumerate(s))
    Path("docs/spoof_test_summary.md").write_text(table + "\n", encoding="utf-8")
    print("\nSaved docs/spoof_test_results.csv and docs/spoof_test_summary.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())

