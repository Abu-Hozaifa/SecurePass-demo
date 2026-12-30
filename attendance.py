"""Milestone 4: live attendance marking with 6-layer anti-spoofing.

Run:  python attendance.py [--camera 0] [--frames 5] [--steps 3] [--tasks default] [--no-phone-guard]
Keys: q or ESC = quit.

6-Layer Anti-Spoofing Flow (one person at a time - largest face in view):
  0. Phone Guard (modules/phone_guard.py): any phone in view -> rejected immediately with
     reason 'phone detected' (EfficientDet-Lite0); not counted toward the lockout.
  1. Pre-Challenge & Continuous Physical Guard (modules/screen_guard.py):
       * Distance & sudden scale-jump check (blocks a phone being pushed toward the camera).
       * Full-screen glare & rectangular phone-bezel check (masks out the eye/glasses zone
         so spectacles reflection is ignored, while full phone screen glare is denied immediately).
       * Hand-holding-phone check (denies if fingers/hand hold a device near the face box).
  2. Identity Recognition: same enrolled person recognized for `--frames` consecutive frames.
  3. Cooldown Lockout: 3 consecutive spoof/liveness failures lock that student ID for 20s
     and log a `repeated_spoof_lockout` event.
  4. Active Random Liveness Challenge: `--steps` random tasks drawn from 4 head directions
     (Left / Right / Up / Down) + Blink while looking straight at the camera, with 3D-rotation
     vs flat-2D-translation guard.
  5. Post-Challenge Identity Re-Verification: verifies on the final frontal frame that the
     face completing the challenge is the same person who started it.
"""
import argparse
import sys
import time

import cv2

from modules.anti_spoofing import SPOOF_REASON, SPOOF_THRESHOLD, SpoofScore
from modules.attendance_db import DUPLICATE, MARKED, AttendanceDB
from modules.challenge_setup import add_challenge_args, build_challenge, draw_face, draw_prompt, step_challenge
from modules.face_detection import FaceDetectorError, YuNetDetector
from modules.face_recognition import SFaceRecognizer
from modules.face_quality import recognition_check
from modules.face_store import DEFAULT_MARGIN, DEFAULT_THRESHOLD, FaceStore
from modules.overlay import put_text
from modules.phone_guard import PHONE_WARNING, PhoneModelMissing, add_phone_args, build_phone_guard
from modules.screen_guard import ScreenAndDistanceGuard, SpoofLockout
from webcam_demo import open_camera


def put(frame, text, org, color, scale=0.7):
    put_text(frame, text, org, color, scale)


def main() -> int:
    p = argparse.ArgumentParser(description="SecurePass attendance")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="recognition cosine threshold")
    p.add_argument("--margin", type=float, default=DEFAULT_MARGIN,
                   help="min lead of the best student over the runner-up (0 disables)")
    p.add_argument("--frames", type=int, default=5, help="consecutive recognized frames before the challenge")
    add_challenge_args(p)
    p.add_argument("--no-lockout", action="store_true",
                   help="disable cooldown lockout so you can demo photo/video/mobile attacks repeatedly")
    p.add_argument("--no-screen-guard", action="store_true",
                   help="disable pre-challenge screen glare / distance / hand guard")
    p.add_argument("--no-model-liveness", action="store_true",
                   help="disable the MiniFASNet photo / video / screen check")
    p.add_argument("--spoof-threshold", type=float, default=SPOOF_THRESHOLD,
                   help="mean 'real' score needed (higher = stricter)")
    p.add_argument("--model-liveness", action="store_true", help=argparse.SUPPRESS)  # now default
    add_phone_args(p)
    p.add_argument("--once", action="store_true",
                   help="close the camera by itself after one student is marked")
    args = p.parse_args()

    store = FaceStore()
    if not store.data:
        print("ERROR: no one is enrolled. Run enroll.py first.")
        return 1
    try:
        detector = YuNetDetector("models/face_detection_yunet_2023mar.onnx")
        recognizer = SFaceRecognizer("models/face_recognition_sface_2021dec.onnx")
        model_live = None
        if not args.no_model_liveness:
            from modules.anti_spoofing import LivenessDetector
            model_live = LivenessDetector("models/minifasnet_v2.onnx")
        challenge, extractor = build_challenge(args)
        phone_guard = build_phone_guard(args)
        cap = open_camera(args.camera)
    except (FaceDetectorError, PhoneModelMissing, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    db = AttendanceDB()
    active = db.active_session()
    if active is None:
        print("ERROR: no class session is open. Run:  python session.py open --course <CODE>")
        cap.release()
        db.close()
        return 1
    # Pin the session this process started with: marks are only accepted while it stays open.
    session_id = active[0]
    print(f"Session {active[0]} ({active[1]}) is open. Marking attendance; q or ESC to quit.")
    recheck_identity = getattr(challenge, "ends_neutral", False)
    guard = None if args.no_screen_guard else ScreenAndDistanceGuard()
    lockout = SpoofLockout(max_failures=3, cooldown_s=20.0)
    cand_sid, cand_name, cand_score, streak = None, None, 0.0, 0
    banner, banner_color, banner_until = "", (0, 200, 0), 0.0
    cooldown_until = 0.0
    transient_fails = 0
    spoof = SpoofScore(args.spoof_threshold)
    exit_at = None  # set by --once: when to close, after the success message has been seen
    try:
        while exit_at is None or time.time() < exit_at:
            ok, frame = cap.read()
            if not ok:
                print("ERROR: camera stopped returning frames.")
                return 1
            faces = detector.detect(frame)
            now = time.time()
            phone_v = phone_guard.check(frame) if phone_guard is not None else None

            if phone_v is not None and not phone_v.ok:
                # Layer 0: any phone in view is rejected at once - no recognition, no challenge,
                # and it does not count toward the spoof lockout.
                if phone_v.box is not None:
                    px, py, pw, ph = phone_v.box
                    cv2.rectangle(frame, (px, py), (px + pw, py + ph), (0, 0, 255), 2)
                banner, banner_color = "REJECTED: phone detected", (0, 0, 255)
                banner_until = now + 2.0
                cooldown_until = now + 1.5
                spoof.reset()
                if phone_v.new_event:
                    # Logged before the reset below, which forgets who was being checked.
                    db.log_event("phone_detected", cand_sid, f"score={phone_v.score:.2f}")
                    print(banner)
                challenge.reset()
                if guard is not None:
                    guard.reset()
                cand_sid, streak = None, 0
            elif not faces:
                spoof.reset()
                if challenge.state != "idle":
                    challenge.reset()
                if guard is not None:
                    guard.reset()
                cand_sid, streak = None, 0
            else:
                f = max(faces, key=lambda r: r.box[2] * r.box[3])
                x, y, w, h = f.box
                color, label = (0, 165, 255), "Unknown"
                ft = None

                # Pre-check & continuous physical screen/distance guard
                pre_verdict = None
                if now < cooldown_until:
                    color, label = (0, 165, 255), "Get ready..."
                    cand_sid, streak = None, 0
                elif guard is not None and challenge.state == "idle":
                    pre_verdict = guard.check(frame, f.box, f.landmarks)
                    if not pre_verdict.ok:
                        color, label = (0, 0, 255), f"DENIED: {pre_verdict.reason}"
                        banner, banner_color = f"DENIED: {pre_verdict.reason}", (0, 0, 255)
                        banner_until = now + 2.0
                        cooldown_until = now + 1.5
                        db.log_event("screen_or_distance_denied", cand_sid, pre_verdict.reason)
                        guard.reset()
                        cand_sid, streak = None, 0

                if now < cooldown_until or (pre_verdict is not None and not pre_verdict.ok):
                    pass
                elif challenge.state == "idle":
                    # Strongly turned or tiny faces give inflated impostor scores, so they
                    # never count toward the identity streak (the streak simply restarts).
                    quality = recognition_check(f)
                    emb = recognizer.embed(frame, f) if quality.ok else None
                    sid, name, score = ((None, None, 0.0) if emb is None
                                        else store.match(emb, args.threshold, args.margin))
                    if not quality.ok:
                        label = quality.reason.capitalize()
                    if sid is not None:
                        locked, secs_left = lockout.is_locked(sid, now)
                        if locked:
                            color, label = (0, 0, 255), f"{name}: LOCKED ({secs_left}s)"
                            banner = f"{name} locked for {secs_left}s after repeated spoof failures"
                            banner_color, banner_until = (0, 0, 255), now + 2.0
                            cand_sid, streak = None, 0
                            sid = None
                    if sid != cand_sid:
                        spoof.reset()
                    if sid is not None and sid == cand_sid:
                        streak += 1
                    else:
                        cand_sid, cand_name, cand_score = sid, name, score
                        streak = 1 if sid else 0
                    if sid:
                        color, label = (0, 200, 0), f"{name} ({streak}/{args.frames})"
                    if streak >= args.frames and db.is_marked(cand_sid, session_id):
                        # Nothing new gets recorded, so there is no need for a liveness test.
                        banner = f"{cand_name}: attendance already marked"
                        banner_color, banner_until = (0, 200, 0), now + 3
                        cooldown_until = now + 2.5
                        db.log_event("duplicate_attempt", cand_sid, f"match={cand_score:.3f}")
                        print(banner)
                        if args.once:
                            exit_at = banner_until
                        cand_sid, streak = None, 0
                    elif streak >= args.frames:
                        challenge.start()
                else:
                    dbg = {}
                    state = step_challenge(challenge, extractor, frame, f, now, dbg)
                    ft = dbg.get("features")
                    if guard is not None:
                        verdict = guard.check(frame, f.box, f.landmarks,
                                              hand_near_face=bool(ft and ft.hand_near_face))
                        if not verdict.ok:
                            state = "failed"
                            challenge.state = "failed"
                            challenge.reason = verdict.reason

                    color, label = (255, 200, 0), f"{cand_name}: liveness check"
                    if state == "passed":
                        accepted = True
                        if recheck_identity:
                            emb = recognizer.embed(frame, f)
                            sid2, _, _ = ((None, None, 0.0) if emb is None
                                          else store.match(emb, args.threshold, args.margin))
                            if sid2 != cand_sid:
                                accepted = False
                                banner, banner_color = "Rejected: face changed during the check", (0, 0, 255)
                                db.log_event("identity_changed", cand_sid, f"after challenge saw={sid2}")
                                if not args.no_lockout:
                                    lockout.record_failure(cand_sid, now)
                                print(banner)
                        live_score = None
                        if accepted and model_live is not None:
                            res = model_live.check(frame, f)
                            if res is not None:
                                spoof.add(res.real_score)
                            live_score = spoof.mean
                            if not spoof.is_real:
                                accepted = False
                                banner, banner_color = f"REJECTED: {SPOOF_REASON}", (0, 0, 255)
                                db.log_event("model_liveness_failed", cand_sid, f"real={live_score}")
                                if not args.no_lockout:
                                    lockout.record_failure(cand_sid, now)
                        if accepted:
                            lockout.record_success(cand_sid)
                            status = db.mark(cand_sid, cand_name, cand_score, live_score,
                                             session_id=session_id)
                            if status == MARKED:
                                banner, banner_color = f"Attendance marked: {cand_name}", (0, 200, 0)
                            elif status == DUPLICATE:
                                banner, banner_color = f"{cand_name}: already marked in this session", (0, 200, 0)
                                db.log_event("duplicate_attempt", cand_sid, f"match={cand_score:.3f}")
                            else:
                                banner, banner_color = "No open session - attendance not saved", (0, 0, 255)
                                db.log_event("no_session", cand_sid)
                            print(banner)
                        banner_until = now + 3
                        if accepted and args.once and status in (MARKED, DUPLICATE):
                            exit_at = banner_until
                        cooldown_until = now + 2.5
                        challenge.reset()
                        if guard is not None:
                            guard.reset()
                        cand_sid, streak = None, 0
                    elif state == "failed":
                        # Only count deliberate spoof/timeout failures toward lockout, not transient tracking loss
                        # Tracking loss is forgiven only a few times in a row; a phone/photo
                        # that keeps jerking into view must not get unlimited free retries.
                        is_transient = "moved too fast" in challenge.reason or "distance jump" in challenge.reason
                        if is_transient:
                            transient_fails += 1
                        else:
                            transient_fails = 0
                        counts = not is_transient or transient_fails > 3
                        just_locked = (False if (args.no_lockout or not counts)
                                       else lockout.record_failure(cand_sid, now))
                        if just_locked:
                            banner = f"LOCKED 20s: 3 failed liveness checks for {cand_name}"
                            db.log_event("repeated_spoof_lockout", cand_sid, challenge.reason)
                        else:
                            banner = f"Liveness failed ({challenge.reason}) - try again"
                        banner_color = (0, 0, 255)
                        db.log_event("liveness_failed", cand_sid,
                                     f"{challenge.reason}; match={cand_score:.3f}")
                        banner_until = now + 3
                        cooldown_until = now + 2.5
                        print(banner)
                        challenge.reset()
                        if guard is not None:
                            guard.reset()
                        cand_sid, streak = None, 0

                if model_live is not None and now >= cooldown_until:
                    res = model_live.check(frame, f)
                    if res is not None:
                        spoof.add(res.real_score)
                    if spoof.is_spoof:
                        banner, banner_color = f"REJECTED: {SPOOF_REASON}", (0, 0, 255)
                        banner_until = now + 3
                        cooldown_until = now + 2.5
                        color, label = (0, 0, 255), "SPOOF"
                        db.log_event("model_liveness_failed", cand_sid, f"real={spoof.mean:.3f}")
                        if cand_sid and not args.no_lockout:
                            lockout.record_failure(cand_sid, now)
                        print(banner)
                        challenge.reset()
                        if guard is not None:
                            guard.reset()
                        spoof.reset()
                        cand_sid, streak = None, 0

                draw_face(frame, None, frame, f, color)  # plain box: students see no face mesh
                put(frame, label, (x, max(y - 8, 14)), color, 0.6)

            draw_prompt(frame, challenge)
            if now < banner_until:
                put(frame, banner, (10, 28), banner_color, 0.8)
            if phone_guard is not None:
                put(frame, PHONE_WARNING, (10, frame.shape[0] - 12), (0, 220, 255), 0.5)
            cv2.imshow("SecurePass - Attendance (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if extractor is not None:
            extractor.close()
        db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
