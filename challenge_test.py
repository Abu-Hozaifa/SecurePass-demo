"""Evaluate / tune the random liveness challenge against live use and spoof attacks.

Run:  python challenge_test.py [--camera 0] [--trials 5]
                               [--scenarios live phone_photo print_photo video_replay]
                               [--tasks all|head|blink|mouth|fingers|head,blink ...] [--steps 3]
                               [--turn-threshold 0.30] [--pitch-threshold 0.10] [--mouth-delta 0.20]

For each scenario you do `--trials` attempts. Per attempt: put the face in view, press SPACE,
and a NEW random challenge runs. For 'live' do what the screen asks; for attacks just hold the
photo / video in front of the camera.
The small grey line shows the live measurements (yaw, pitch, eye, mouth, fingers) - use it to
see how far your head / eyes / mouth really move and tune the thresholds.
Keys: SPACE = start a trial, n = skip scenario, q/ESC = abort (partial results are saved).

Outputs docs/challenge_test_results.csv and docs/challenge_test_summary.md.
Success rate for 'live' should be high; for attacks the 'passed' rate (attack succeeded) should be ~0%.
"""
import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

from modules.challenge_setup import add_challenge_args, build_challenge, draw_face, draw_prompt, step_challenge
from modules.face_detection import FaceDetectorError, YuNetDetector
from modules.face_features import pitch_ratio, yaw_ratio
from modules.overlay import put_text
from modules.phone_guard import (PHONE_REASON, PHONE_WARNING, PhoneModelMissing, add_phone_args,
                                 build_phone_guard)
from webcam_demo import open_camera

DESCRIPTIONS = {
    "live": "Real you - do what the screen asks (should PASS)",
    "phone_photo": "Photo of you on a phone screen (should FAIL)",
    "print_photo": "Printed photo of you (should FAIL)",
    "video_replay": "Video of you on a phone/laptop (should FAIL)",
}


def label_text(frame, msg, y, color=(255, 200, 0), scale=0.7):
    put_text(frame, msg, (10, y), color, scale)


def run_trial(cap, detector, extractor, challenge, args, label, scen, phone_guard=None):
    """Returns (outcome, reason, seconds, sequence). outcome: 'passed'|'failed'|'abort'|'skip'."""
    challenge.reset()
    if phone_guard is not None:
        phone_guard.reset()
    started, t_start, seq = False, 0.0, ""
    h_frame = None
    while True:
        ok, frame = cap.read()
        if not ok:
            print("ERROR: camera stopped returning frames.")
            return "abort", "camera", 0.0, seq
        h_frame = frame.shape[0]
        now = time.time()
        faces = detector.detect(frame)
        if started and phone_guard is not None and not phone_guard.check(frame).ok:
            return "failed", PHONE_REASON, now - t_start, seq
        dbg = {}
        measures = ""
        if faces:
            f = max(faces, key=lambda r: r.box[2] * r.box[3])
            clean = frame.copy()
            pr = pitch_ratio(f.landmarks)
            base = getattr(challenge, "baseline", None)
            measures = f"yaw {yaw_ratio(f.landmarks):+.2f}  pitch {pr:.2f}"
            if base is not None and started:
                measures += f" (d {pr - base.pitch:+.2f})"
            if started:
                step_challenge(challenge, extractor, frame, f, now, dbg)
                ft = dbg.get("features")
                if ft is not None:
                    if ft.ear is not None:
                        measures += f"  eye {ft.ear:.2f}"
                    if ft.mouth is not None:
                        measures += f"  mouth {ft.mouth:.2f}"
                    if ft.fingers is not None:
                        measures += f"  fingers {ft.fingers}"
        if faces:
            draw_face(frame, extractor, clean, f, (0, 200, 0), dbg.get("features"))
        if not started:
            label_text(frame, f"{label}: SPACE to start trial", 28)
            label_text(frame, f"NOW SHOW: {DESCRIPTIONS[scen]}", 58, (0, 200, 255), 0.55)
            if phone_guard is not None:
                label_text(frame, PHONE_WARNING, 110, (0, 220, 255), 0.45)
            label_text(frame, "(n = skip this scenario, q = quit)", 84, (200, 200, 200), 0.5)
        else:
            draw_prompt(frame, challenge)
        if measures:
            label_text(frame, measures, h_frame - 14, (200, 200, 200), 0.55)
        cv2.imshow("SecurePass - challenge test", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            return "abort", "user", 0.0, seq
        if key == ord("n") and not started:
            return "skip", "", 0.0, seq
        if key == 32 and not started:
            challenge.start()
            seq = challenge.describe() if hasattr(challenge, "describe") else "headturn"
            started, t_start = True, now
        if started:
            if challenge.state in ("passed", "failed"):
                return challenge.state, challenge.reason, now - t_start, seq
            if now - t_start > args.trial_timeout:
                return "failed", "no face or never neutral", now - t_start, seq


def summary_rows(records, scenarios):
    """Markdown table lines: one row per scenario that has trials."""
    lines = ["| Scenario | Trials | Challenge passed | Challenge failed | Rejected by phone guard | Result |",
             "|---|---|---|---|---|---|"]
    for scen in scenarios:
        rs = [r for r in records if r[0] == scen]
        if not rs:
            continue
        passed = sum(r[3] == "passed" for r in rs)
        phone = sum(r[4] == PHONE_REASON for r in rs)
        failed = len(rs) - passed - phone
        if scen == "live":
            verdict = f"{passed / len(rs) * 100:.0f}% accepted (want high)"
        else:
            verdict = f"{passed / len(rs) * 100:.0f}% attacks succeeded (want 0%)"
        lines.append(f"| {scen} | {len(rs)} | {passed} | {failed} | {phone} | {verdict} |")
    return lines


def main() -> int:
    p = argparse.ArgumentParser(description="SecurePass challenge evaluation / tuning")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--trial-timeout", type=float, default=45.0, help="give up on a trial after this many seconds")
    p.add_argument("--scenarios", nargs="+", default=list(DESCRIPTIONS), choices=list(DESCRIPTIONS))
    add_challenge_args(p)
    add_phone_args(p)
    args = p.parse_args()

    try:
        detector = YuNetDetector("models/face_detection_yunet_2023mar.onnx")
        challenge, extractor = build_challenge(args)
        phone_guard = build_phone_guard(args)
        cap = open_camera(args.camera)
    except (FaceDetectorError, PhoneModelMissing, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    records, aborted = [], False
    try:
        for scen in args.scenarios:
            print(f"\n=== {scen}: {DESCRIPTIONS[scen]}")
            for i in range(1, args.trials + 1):
                outcome, reason, secs, seq = run_trial(
                    cap, detector, extractor, challenge, args, f"{scen} {i}/{args.trials}", scen, phone_guard)
                if outcome == "skip":
                    break
                if outcome == "abort":
                    aborted = True
                    break
                records.append((scen, i, seq, outcome, reason, round(secs, 2)))
                print(f"  trial {i}: {outcome}" + (f" ({reason})" if reason else "") +
                      f" in {secs:.1f}s   [{seq}]")
            if aborted:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if extractor is not None:
            extractor.close()

    if not records:
        print("No data recorded.")
        return 1

    lines = [f"Random liveness challenge test - {datetime.now():%Y-%m-%d %H:%M}, "
             f"challenge={args.challenge}, tasks={args.tasks}, steps={args.steps}, "
             f"timeout {args.timeout}s/task, "
             f"phone_guard={'off' if args.no_phone_guard else 'on'}", ""]
    lines += summary_rows(records, args.scenarios)
    table = "\n".join(lines)
    print("\n" + table)

    Path("docs").mkdir(exist_ok=True)
    with open("docs/challenge_test_results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["scenario", "trial", "sequence", "outcome", "reason", "seconds"])
        w.writerows(records)
    Path("docs/challenge_test_summary.md").write_text(table + "\n", encoding="utf-8")
    print("\nSaved docs/challenge_test_results.csv and docs/challenge_test_summary.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
