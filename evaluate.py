"""SecurePass evaluation tool (run with volunteers; see docs/EVALUATION_RUN_SHEET.md).

Sub-commands
  probe       capture fresh test embeddings of one person (enrolled or NOT enrolled)
  trial       run full-pipeline attempts (recognition -> random liveness challenge) and log each one
  bench       time every stage on live camera frames
  report      turn everything above into results/metrics.json and results/summary.md

Examples
  python evaluate.py probe --subject STUDENT001 --count 10
  python evaluate.py probe --subject U01 --count 10            # a person who is NOT enrolled
  python evaluate.py trial --subject STUDENT001 --scenario live --trials 3
  python evaluate.py trial --subject STUDENT001 --scenario print_photo --trials 2
  python evaluate.py bench --frames 300
  python evaluate.py report

Nothing here writes to the attendance database, and no image is ever saved: probes are
stored as 128-number embeddings, trials as one CSV row each. results/ is git-ignored.
Keys in camera windows: SPACE = start, n = stop this run early, q/ESC = quit.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from modules import metrics
from modules.anti_spoofing import SPOOF_REASON, SPOOF_THRESHOLD, SpoofScore
from modules.challenge_setup import add_challenge_args, build_challenge, draw_face, draw_prompt, step_challenge
from modules.face_detection import FaceDetectorError, YuNetDetector
from modules.face_recognition import SFaceRecognizer
from modules.face_quality import recognition_check
from modules.face_store import DEFAULT_MARGIN, DEFAULT_THRESHOLD, FaceStore
from modules.screen_guard import ScreenAndDistanceGuard
from modules.overlay import put_text
from modules.phone_guard import (PHONE_REASON, PHONE_WARNING, PhoneModelMissing, add_phone_args,
                                 build_phone_guard, mediapipe_phone_detector)
from webcam_demo import open_camera

RESULTS = Path("results")
PROBES = RESULTS / "probes.jsonl"
TRIALS = RESULTS / "trials.csv"
LATENCY = RESULTS / "latency.json"
DET_MODEL = "models/face_detection_yunet_2023mar.onnx"
REC_MODEL = "models/face_recognition_sface_2021dec.onnx"
PAD_MODEL = "models/minifasnet_v2.onnx"
SCENARIOS = {
    "live": "the person themself, doing whatever the screen asks",
    "print_photo": "a PRINTED photo of the person, held still",
    "phone_photo": "a PHOTO of the person shown on a phone screen",
    "video_replay": "a VIDEO of the person played on a phone/laptop",
}
TRIAL_FIELDS = ["subject", "scenario", "trial", "outcome", "reason", "matched_id",
                "correct_identity", "match_score", "minifas_mean", "reached_liveness",
                "liveness_passed", "accepted", "decision_s", "det_ms", "emb_ms",
                "match_ms", "pad_ms", "frames"]


def text(frame, msg, y, color=(0, 220, 255), scale=0.65):
    put_text(frame, msg, (10, y), color, scale)


def load_models(need_pad: bool):
    det = YuNetDetector(DET_MODEL)
    rec = SFaceRecognizer(REC_MODEL)
    pad = None
    if need_pad and Path(PAD_MODEL).is_file():
        from modules.anti_spoofing import LivenessDetector
        pad = LivenessDetector(PAD_MODEL)
    return det, rec, pad


# ---------------------------------------------------------------- probe
def cmd_probe(args) -> int:
    store = FaceStore()
    enrolled = args.subject in store.data
    print(f"Subject {args.subject}: {'ENROLLED' if enrolled else 'NOT enrolled (impostor probe)'}")
    det, rec, _ = load_models(False)
    cap = open_camera(args.camera)
    got, last, started = [], 0.0, False
    try:
        while len(got) < args.count:
            ok, frame = cap.read()
            if not ok:
                print("ERROR: camera stopped returning frames.")
                return 1
            faces = det.detect(frame)
            now = time.time()
            if started and len(faces) == 1 and now - last >= args.interval:
                emb = rec.embed(frame, faces[0])
                if emb is not None:
                    got.append(emb)
                    last = now
            for f in faces:
                x, y, w, h = f.box
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
            text(frame, f"{args.subject}: {len(got)}/{args.count}", 28)
            text(frame, "SPACE to start; then move your head slightly" if not started
                 else "Capturing... look around a little", 58)
            cv2.imshow("SecurePass - probe capture", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                print("Cancelled; nothing saved.")
                return 1
            if key == 32:
                started = True
    finally:
        cap.release()
        cv2.destroyAllWindows()
    RESULTS.mkdir(exist_ok=True)
    with open(PROBES, "a", encoding="utf-8") as fh:
        for e in got:
            fh.write(json.dumps({"subject": args.subject, "embedding": e.round(6).tolist()}) + "\n")
    print(f"Saved {len(got)} probe embeddings to {PROBES}")
    return 0


# ---------------------------------------------------------------- trial
def run_one_trial(cap, det, rec, pad, store, args, label, challenge, extractor, phone_guard=None,
                  screen_guard=None):
    """One attempt. Returns a dict for TRIAL_FIELDS, or 'skip' / 'quit'."""
    challenge.reset()
    if phone_guard is not None:
        phone_guard.reset()
    if screen_guard is not None:
        screen_guard.reset()
    spoof = SpoofScore(getattr(args, "spoof_threshold", SPOOF_THRESHOLD))
    recheck_identity = getattr(challenge, "ends_neutral", False)
    started, t0 = False, 0.0
    cand, streak, unknown_frames, score = None, 0, 0, 0.0
    det_t, emb_t, match_t, pad_t, pad_scores, frames = [], [], [], [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            return "quit"
        a = time.perf_counter()
        faces = det.detect(frame)
        det_t.append((time.perf_counter() - a) * 1000)
        now = time.time()
        shown = frame.copy()
        result = None
        feats = None
        if started:
            frames += 1
            pv = phone_guard.check(frame) if phone_guard is not None else None
            if pv is not None and not pv.ok:
                # Phone in view: reject at once, even with no face (same rule as attendance.py).
                result = ("rejected_phone", PHONE_REASON, cand, score)
            elif faces:
                f = max(faces, key=lambda r: r.box[2] * r.box[3])
                x, y, w, h = f.box
                if pad is not None:
                    a = time.perf_counter()
                    res = pad.check(frame, f)
                    pad_t.append((time.perf_counter() - a) * 1000)
                    if res is not None:
                        pad_scores.append(res.real_score)
                        spoof.add(res.real_score)
                denied = None
                if screen_guard is not None and challenge.state == "idle":
                    verdict = screen_guard.check(frame, f.box, f.landmarks)
                    denied = None if verdict.ok else verdict.reason
                if spoof.is_spoof:
                    result = ("rejected_spoof", SPOOF_REASON, cand, score)
                elif denied:
                    result = ("rejected_screen", denied, cand, score)
                elif challenge.state == "idle" and not recognition_check(f).ok:
                    # Same gate as attendance.py: turned/tiny faces restart the streak but
                    # are not counted as "unrecognised" frames.
                    streak = 0
                elif challenge.state == "idle":
                    a = time.perf_counter()
                    emb = rec.embed(frame, f)
                    emb_t.append((time.perf_counter() - a) * 1000)
                    a = time.perf_counter()
                    sid, _, s = ((None, None, 0.0) if emb is None
                                 else store.match(emb, args.threshold, args.margin))
                    match_t.append((time.perf_counter() - a) * 1000)
                    if sid is None:
                        unknown_frames += 1
                        streak = 0
                        if unknown_frames >= args.unknown_frames:
                            result = ("rejected_identity", "not recognised", None, s)
                    else:
                        unknown_frames = 0
                        streak = streak + 1 if sid == cand else 1
                        cand, score = sid, s
                        if streak >= args.frames:
                            challenge.start()
                else:
                    dbg = {}
                    state = step_challenge(challenge, extractor, frame, f, now, dbg)
                    feats = dbg.get("features")
                    if screen_guard is not None:
                        ft = dbg.get("features")
                        verdict = screen_guard.check(frame, f.box, f.landmarks,
                                                     hand_near_face=bool(ft and ft.hand_near_face))
                        if not verdict.ok:
                            denied, state = verdict.reason, "denied"
                    if denied:
                        result = ("rejected_screen", denied, cand, score)
                    elif state == "passed" and pad is not None and not spoof.is_real:
                        result = ("rejected_spoof", SPOOF_REASON, cand, score)
                    elif state == "passed":
                        same = True
                        if recheck_identity:
                            emb2 = rec.embed(frame, f)
                            sid2, _, _ = ((None, None, 0.0) if emb2 is None
                                          else store.match(emb2, args.threshold, args.margin))
                            same = sid2 == cand
                        if same:
                            result = ("accepted", "", cand, score)
                        else:
                            result = ("rejected_liveness", "face changed during the check", cand, score)
                    elif state == "failed":
                        result = ("rejected_liveness", challenge.reason, cand, score)
            if faces:
                biggest = max(faces, key=lambda r: r.box[2] * r.box[3])
                draw_face(shown, extractor, frame, biggest, (255, 200, 0), feats)
            if result is None and now - t0 > args.trial_timeout:
                stage = "liveness" if challenge.state != "idle" else "identity"
                result = (f"rejected_{stage}", "trial timed out", cand, score)
            if challenge.prompt:
                draw_prompt(shown, challenge)
            else:
                text(shown, f"{label}: recognising...", 28)
        else:
            if faces:
                biggest = max(faces, key=lambda r: r.box[2] * r.box[3])
                draw_face(shown, extractor, frame, biggest, (255, 200, 0))
            text(shown, f"{label}: SPACE to start", 28)
            text(shown, f"Present: {SCENARIOS[args.scenario]}", 58, (0, 200, 255), 0.55)
            if phone_guard is not None:
                text(shown, PHONE_WARNING, 110, (0, 220, 255), 0.45)
            text(shown, "n = stop this run, q = quit", 84, (200, 200, 200), 0.5)
        cv2.imshow("SecurePass - evaluation trial", shown)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            return "quit"
        if key == ord("n") and not started:
            return "skip"
        if key == 32 and not started:
            started, t0 = True, now
        if result is not None:
            outcome, reason, matched, sc = result
            # The phone guard is a PAD layer too, so its rejections count as PAD decisions
            # (they enter APCER/BPCER as "not passed").
            reached = challenge.state in ("passed", "failed") or (
                outcome in ("rejected_liveness", "rejected_phone", "rejected_spoof",
                            "rejected_screen"))
            mean = lambda v: round(float(np.mean(v)), 2) if v else ""
            return dict(
                subject=args.subject, scenario=args.scenario, outcome=outcome, reason=reason,
                matched_id=matched or "", correct_identity=int(matched == args.subject),
                match_score=round(float(sc), 4),
                minifas_mean=round(float(np.mean(pad_scores)), 4) if pad_scores else "",
                reached_liveness=int(reached),
                # PAD verdict only: the challenge itself passed, independent of the later
                # identity recheck (which is recorded in `accepted`/outcome).
                liveness_passed=int(challenge.state == "passed"
                                    and outcome not in ("rejected_spoof", "rejected_screen")),
                accepted=int(outcome == "accepted"), decision_s=round(now - t0, 2),
                det_ms=mean(det_t), emb_ms=mean(emb_t), match_ms=mean(match_t),
                pad_ms=mean(pad_t), frames=frames)


def cmd_trial(args) -> int:
    store = FaceStore()
    if not store.data:
        print("ERROR: nobody is enrolled. Run enroll.py first.")
        return 1
    det, rec, pad = load_models(not args.no_minifas)
    try:
        challenge, extractor = build_challenge(args)
        phone_guard = build_phone_guard(args)
    except (ValueError, PhoneModelMissing) as exc:
        print(f"ERROR: {exc}")
        return 1
    screen_guard = None if args.no_screen_guard else ScreenAndDistanceGuard()
    cap = open_camera(args.camera)
    rows = []
    try:
        for i in range(1, args.trials + 1):
            r = run_one_trial(cap, det, rec, pad, store, args,
                              f"{args.scenario} {i}/{args.trials} [{args.subject}]",
                              challenge, extractor, phone_guard, screen_guard)
            if r in ("skip", "quit"):
                break
            r["trial"] = i
            rows.append(r)
            print(f"  trial {i}: {r['outcome']} {r['reason']} (matched {r['matched_id'] or '-'},"
                  f" {r['decision_s']} s)")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if extractor is not None:
            extractor.close()
    if rows:
        RESULTS.mkdir(exist_ok=True)
        new = not TRIALS.is_file()
        with open(TRIALS, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=TRIAL_FIELDS)
            if new:
                w.writeheader()
            w.writerows(rows)
        print(f"Appended {len(rows)} trial(s) to {TRIALS}")
    return 0


# ---------------------------------------------------------------- bench
def cmd_bench(args) -> int:
    store = FaceStore()
    det, rec, pad = load_models(True)
    cap = open_camera(args.camera)
    times = {"capture": [], "detection": [], "embedding": [], "matching": [],
             "minifasnet": [], "total": []}
    # The phone guard runs on every 2nd frame; it is timed here on every frame, on its own,
    # and is not part of "total".
    try:
        phone_detect = mediapipe_phone_detector()
    except PhoneModelMissing:
        phone_detect = None
    times["phone_detector"] = []
    try:
        while len(times["total"]) < args.frames:
            a = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                return 1
            b = time.perf_counter()
            faces = det.detect(frame)
            c = time.perf_counter()
            if faces:
                f = max(faces, key=lambda r: r.box[2] * r.box[3])
                emb = rec.embed(frame, f)
                d = time.perf_counter()
                if emb is not None and store.data:
                    store.match(emb)
                e = time.perf_counter()
                if pad is not None:
                    pad.check(frame, f)
                g = time.perf_counter()
                times["embedding"].append((d - c) * 1000)
                times["matching"].append((e - d) * 1000)
                if pad is not None:
                    times["minifasnet"].append((g - e) * 1000)
                times["total"].append((e - b) * 1000)
            if faces and phone_detect is not None:
                a2 = time.perf_counter()
                phone_detect(frame)
                times["phone_detector"].append((time.perf_counter() - a2) * 1000)
            times["capture"].append((b - a) * 1000)
            times["detection"].append((c - b) * 1000)
            shown = frame.copy()
            text(shown, f"Timing stages: {len(times['total'])}/{args.frames} frames with a face", 28)
            cv2.imshow("SecurePass - latency benchmark", shown)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
        h, w = frame.shape[:2]
    finally:
        cap.release()
        cv2.destroyAllWindows()
    summary = {k: metrics.latency_summary(v) for k, v in times.items()}
    summary["frame_size"] = f"{w}x{h}"
    summary["enrolled_identities"] = len(store.data)
    summary["templates"] = sum(len(e["embeddings"]) for e in store.data.values())
    RESULTS.mkdir(exist_ok=True)
    LATENCY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for k in ("detection", "embedding", "matching", "minifasnet", "total", "phone_detector"):
        s = summary[k]
        print(f"  {k:<14} median {s['median']:.1f} ms   p95 {s['p95']:.1f} ms   (n={s['n']})")
    print(f"Saved {LATENCY}")
    return 0


# ---------------------------------------------------------------- report
def read_trials():
    if not TRIALS.is_file():
        return []
    with open(TRIALS, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("reached_liveness", "liveness_passed", "accepted", "correct_identity"):
            r[k] = bool(int(r[k]))
    return rows


def cmd_report(args) -> int:
    out = {"threshold": args.threshold, "margin": args.margin}
    store = FaceStore()
    gallery = {sid: e["embeddings"] for sid, e in store.data.items()}
    out["enrolled_identities"] = len(gallery)
    out["templates_per_identity"] = sorted({len(v) for v in gallery.values()})

    if PROBES.is_file() and gallery:
        probes = []
        with open(PROBES, encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                probes.append((d["subject"], np.asarray(d["embedding"], dtype=np.float32)))
        gen, imp = metrics.comparison_scores(probes, gallery)
        far, frr = metrics.far_frr(gen, imp, args.threshold)
        eer, eer_thr = metrics.equal_error_rate(gen, imp)
        ident = metrics.identification(probes, gallery, args.threshold, args.margin)
        # Data-driven thresholds: read off the measured impostor distribution, with the
        # FRR they would cost. Only meaningful with >= ~1/FAR impostor comparisons.
        suggested = {}
        for target in (0.01, 0.001):
            t = metrics.threshold_at_far(imp, target)
            suggested[str(target)] = dict(threshold=t, frr=metrics.far_frr(gen, imp, t)[1],
                                          reliable=len(imp) >= 1 / target)
        out["recognition"] = dict(
            probes=len(probes), probe_subjects=len({p[0] for p in probes}),
            unknown_subjects=len({p[0] for p in probes if p[0] not in gallery}),
            genuine_comparisons=len(gen), impostor_comparisons=len(imp),
            far=far, frr=frr, far_ci=metrics.wilson_interval(round(far * len(imp)), len(imp)),
            frr_ci=metrics.wilson_interval(round(frr * len(gen)), len(gen)),
            eer=eer, eer_threshold=eer_thr, identification=ident, suggested_thresholds=suggested,
            genuine_mean=float(np.mean(gen)) if gen else 0.0,
            impostor_mean=float(np.mean(imp)) if imp else 0.0,
            impostor_max=float(np.max(imp)) if imp else 0.0)
        RESULTS.mkdir(exist_ok=True)
        np.savez_compressed(RESULTS / "scores.npz", genuine=np.asarray(gen), impostor=np.asarray(imp))
        with open(RESULTS / "roc.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["threshold", "far", "frr"])
            w.writerows(metrics.roc_points(gen, imp))

    trials = read_trials()
    if trials:
        out["pad"] = metrics.pad_metrics(trials)
        live = [t for t in trials if t["scenario"] == "live"]
        out["live_identity"] = dict(
            attempts=len(live),
            accepted_correct=sum(t["accepted"] and t["correct_identity"] for t in live),
            accepted_wrong=sum(t["accepted"] and not t["correct_identity"] for t in live))
        times = [float(t["decision_s"]) for t in trials if t["scenario"] == "live" and t["accepted"]]
        out["decision_time_s"] = metrics.latency_summary(times)
        passive = {}
        for scen in SCENARIOS:
            v = [float(t["minifas_mean"]) for t in trials
                 if t["scenario"] == scen and t["minifas_mean"] not in ("", None)]
            if v:
                passive[scen] = dict(n=len(v), mean_real=float(np.mean(v)),
                                     judged_real=sum(x >= 0.5 for x in v))
        out["passive_minifasnet"] = passive
        out["reasons"] = {}
        for t in trials:
            if not t["accepted"]:
                key = f"{t['scenario']}: {t['outcome']} ({t['reason'] or '-'})"
                out["reasons"][key] = out["reasons"].get(key, 0) + 1
    if LATENCY.is_file():
        out["latency_ms"] = json.loads(LATENCY.read_text(encoding="utf-8"))

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    lines = [f"# SecurePass evaluation summary (threshold {args.threshold})", ""]
    if "recognition" in out:
        r = out["recognition"]
        lines += [f"Recognition: {r['probes']} probes from {r['probe_subjects']} people "
                  f"({r['unknown_subjects']} not enrolled); {r['genuine_comparisons']} genuine and "
                  f"{r['impostor_comparisons']} impostor comparisons.",
                  f"- FAR {r['far']:.2%}, FRR {r['frr']:.2%}, EER {r['eer']:.2%} "
                  f"at threshold {r['eer_threshold']:.3f}"]
        for target, s in r["suggested_thresholds"].items():
            lines.append(f"- FAR <= {float(target):.1%}: threshold {s['threshold']:.3f} (FRR {s['frr']:.2%})"
                         + ("" if s["reliable"] else "  [too few impostor scores to trust]"))
        lines.append("")
    if "pad" in out:
        p = out["pad"]
        if p["bona_fide"]:
            b = p["bona_fide"]
            lines.append(f"- Live: {b['attempts']} attempts, BPCER {b['bpcer']:.1%}, "
                         f"accepted {b['acceptance_rate']:.1%}")
        for k, a in p["attacks"].items():
            lines.append(f"- {k}: {a['attempts']} attempts, APCER {a['apcer']:.1%} "
                         f"(of {a['reached_liveness']} reaching the anti-spoofing checks), "
                         f"attack success {a['system_attack_success']:.1%}")
        if "acer" in p:
            lines.append(f"- ACER {p['acer']:.1%}")
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved {RESULTS / 'metrics.json'} and {RESULTS / 'summary.md'}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="SecurePass evaluation")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="recognition cosine threshold")
    p.add_argument("--margin", type=float, default=DEFAULT_MARGIN,
                   help="min lead of the best student over the runner-up (0 disables)")
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("probe")
    pr.add_argument("--subject", required=True)
    pr.add_argument("--count", type=int, default=10)
    pr.add_argument("--interval", type=float, default=0.6, help="seconds between captures")
    tr = sub.add_parser("trial")
    tr.add_argument("--subject", required=True, help="whose face is presented (live or on the attack)")
    tr.add_argument("--scenario", required=True, choices=list(SCENARIOS))
    tr.add_argument("--trials", type=int, default=3)
    tr.add_argument("--frames", type=int, default=5, help="recognised frames before the challenge")
    add_challenge_args(tr)
    tr.add_argument("--trial-timeout", type=float, default=45.0)
    tr.add_argument("--unknown-frames", type=int, default=30,
                    help="unrecognised frames before the attempt counts as rejected")
    tr.add_argument("--no-minifas", action="store_true",
                    help="run without the MiniFASNet photo / video / screen check")
    tr.add_argument("--spoof-threshold", type=float, default=SPOOF_THRESHOLD)
    tr.add_argument("--no-screen-guard", action="store_true",
                    help="run without the screen / distance / hand guard")
    add_phone_args(tr)
    be = sub.add_parser("bench")
    be.add_argument("--frames", type=int, default=300)
    sub.add_parser("report")
    args = p.parse_args()
    try:
        return {"probe": cmd_probe, "trial": cmd_trial, "bench": cmd_bench,
                "report": cmd_report}[args.cmd](args)
    except (FaceDetectorError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
