"""Monte-Carlo simulation of users and attackers against RandomChallenge (no camera needed).

Not a substitute for real camera tests - it only measures how the challenge LOGIC behaves
against idealised behaviours:
  perfect_user    does exactly what is asked
  static_photo    never moves (small sensor noise only)
  replay_loop     a looping video of the person doing every action in a fixed order
  replay_fixed    a video of the person doing one random 3-task script
"""
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.face_features import Features  # noqa: E402
from modules.random_challenge import ALL_TASKS, RandomChallenge  # noqa: E402

BOX = (100, 100, 100, 120)
DT = 1 / 15.0                   # a webcam + MediaPipe pipeline often runs ~15 fps
EAR_OPEN, EAR_CLOSED, MOUTH_CLOSED, MOUTH_OPEN = 0.30, 0.10, 0.02, 0.50


def lm(yaw, pitch):
    return np.array([[130, 130], [170, 130], [150 + yaw * 40, 130 + pitch * 45],
                     [135, 175], [165, 175]], np.float32)


def neutral(rng):
    return dict(yaw=rng.uniform(-0.03, 0.03), pitch=0.5 + rng.uniform(-0.01, 0.01),
                ear=EAR_OPEN + rng.uniform(-0.01, 0.01), mouth=MOUTH_CLOSED + rng.uniform(0, 0.01), fingers=0)


def pose_for(kind, target, rng, blink_phase=1.0):
    p = neutral(rng)
    if kind == "head_left":
        p["yaw"] = -0.5
    elif kind == "head_right":
        p["yaw"] = 0.5
    elif kind == "head_up":
        p["pitch"] = 0.3
    elif kind == "head_down":
        p["pitch"] = 0.7
    elif kind == "blink":
        p["ear"] = EAR_CLOSED if blink_phase < 0.4 else EAR_OPEN
    elif kind == "mouth":
        p["mouth"] = MOUTH_OPEN
    elif kind == "fingers":
        p["fingers"] = target
    return p


def run(challenge, behaviour, rng, max_frames=900):
    """behaviour(t, challenge) -> pose dict. Returns final state."""
    challenge.start()
    t = 0.0
    for _ in range(max_frames):
        pose = behaviour(t, challenge)
        feats = Features(ear=pose["ear"], mouth=pose["mouth"], fingers=pose["fingers"])
        state = challenge.update(lm(pose["yaw"], pose["pitch"]), BOX, t, feats)
        if state in ("passed", "failed"):
            return state
        t += DT
    return "failed"


def perfect_user(rng):
    seen = {"blink_start": None}

    def behave(t, ch):
        task = ch.task
        if task is None:
            seen["blink_start"] = None
            return neutral(rng)
        if task.kind == "blink":
            if seen["blink_start"] is None:
                seen["blink_start"] = t + 0.4       # a human reacts, then blinks
            phase = (t - seen["blink_start"]) / 0.3
            return pose_for("blink", 0, rng, blink_phase=0.0 if 0 <= phase < 1 else 1.0)
        seen["blink_start"] = None
        return pose_for(task.kind, task.target, rng)
    return behave


def static_photo(rng):
    return lambda t, ch: neutral(rng)


ACTIONS = [("head_left", 0), ("head_right", 0), ("head_up", 0), ("head_down", 0), ("blink", 0),
           ("mouth", 0), ("fingers", 1), ("fingers", 2), ("fingers", 3)]


def scripted(actions, rng, offset=0.0, rest=1.0, hold=1.5, loop=True):
    period = len(actions) * (rest + hold)

    def behave(t, ch):
        tt = t + offset
        if loop:
            tt %= period
        elif tt >= period:
            return neutral(rng)
        i, within = divmod(tt, rest + hold)
        if within < rest:
            return neutral(rng)
        kind, target = actions[int(i)]
        return pose_for(kind, target, rng, blink_phase=(within - rest) / 0.3 * 0.4)
    return behave


def estimate(trials, make_behaviour, seed=0, **challenge_kwargs):
    rng = random.Random(seed)
    passed = 0
    for i in range(trials):
        ch = RandomChallenge(rng=random.Random(rng.random()), **challenge_kwargs)
        passed += run(ch, make_behaviour(rng), rng) == "passed"
    return passed / trials


def replay_loop(rng):
    return scripted(ACTIONS, rng, offset=rng.uniform(0, 100), loop=True)


def replay_fixed(rng):
    script = [rng.choice(ACTIONS) for _ in range(3)]
    return scripted(script, rng, offset=0.0, loop=False)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    for name, make in (("perfect_user", perfect_user), ("static_photo", static_photo),
                       ("replay_loop", replay_loop), ("replay_fixed", replay_fixed)):
        print(f"{name:13s} pass rate over {n} attempts: {estimate(n, make):.2%}")
