"""Shared setup for the liveness challenge (used by attendance.py, evaluate.py, challenge_test.py).

    add_challenge_args(parser)                      # --challenge/--tasks/--steps/thresholds
    challenge, extractor = build_challenge(args)    # extractor is None if MediaPipe is unavailable
    state = step_challenge(challenge, extractor, frame, face, now)
    draw_prompt(frame, challenge)
"""
import argparse
from typing import Optional, Tuple

import cv2
import numpy as np

from modules.challenge_liveness import HeadTurnChallenge
from modules.face_features import FeatureExtractor, MediaPipeUnavailable
from modules.overlay import draw_challenge_prompt, draw_mesh, draw_turn_prompt
from modules.random_challenge import ALL_TASKS, DEFAULT_TASKS, HEAD_TASKS, RandomChallenge

GROUPS = {
    "default": DEFAULT_TASKS,     # 4 head directions + blink while looking at camera (no mouth/fingers)
    "head": HEAD_TASKS,
    "blink": ("blink",),
    "mouth": ("mouth",),
    "fingers": ("fingers",),
    "all": ALL_TASKS,
}


def add_challenge_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("liveness challenge")
    g.add_argument("--challenge", choices=("random", "headturn"), default="random",
                   help="random = random mix of 4 head directions + blink (default); "
                        "headturn = old 2-step left/right only")
    g.add_argument("--tasks", default="default",
                   help="comma list from: default (head+blink), head, blink, mouth, all (default: default)")
    g.add_argument("--pose", choices=("mesh", "landmarks"), default="mesh",
                   help="head angles from the 3D face mesh (default) or the old 5 landmarks")
    g.add_argument("--steps", type=int, default=3, help="number of random tasks per attempt")
    g.add_argument("--turn-threshold", type=float, default=0.30,
                   help="head left/right: how far to turn (lower = easier)")
    g.add_argument("--pitch-threshold", type=float, default=0.07,
                   help="head up: how far to tilt (lower = easier)")
    g.add_argument("--down-threshold", type=float, default=0.05,
                   help="head down: how far to tilt (lower = easier)")
    g.add_argument("--mouth-delta", type=float, default=0.20,
                   help="mouth open: how much wider than neutral (lower = easier)")
    g.add_argument("--timeout", type=float, default=6.0, help="seconds allowed per task")


def _parse_tasks(spec: str) -> Tuple[str, ...]:
    chosen = []
    for part in spec.split(","):
        part = part.strip().lower()
        if not part:
            continue
        if part not in GROUPS:
            raise ValueError(f"unknown task group '{part}' (use: {', '.join(GROUPS)})")
        chosen.extend(GROUPS[part])
    if not chosen:
        raise ValueError("--tasks is empty")
    return tuple(dict.fromkeys(chosen))


def build_challenge(args) -> Tuple[object, Optional[FeatureExtractor]]:
    """Create the challenge (and the MediaPipe extractor it needs, if any)."""
    if args.challenge == "headturn":
        return HeadTurnChallenge(turn_threshold=args.turn_threshold, timeout=args.timeout), None

    tasks = _parse_tasks(args.tasks)
    extractor = None
    mesh_pose = args.pose == "mesh"
    if mesh_pose or any(t not in HEAD_TASKS for t in tasks):
        try:
            extractor = FeatureExtractor()
        except MediaPipeUnavailable as exc:
            print("WARNING: MediaPipe is not available, so the face mesh and the blink and mouth "
                  f"tasks are disabled ({exc}).\n         Install it with: pip install -r requirements.txt")
            mesh_pose = False
            tasks = tuple(t for t in tasks if t in HEAD_TASKS)
            if not tasks:
                raise RuntimeError("the selected --tasks all need MediaPipe, which is not installed")
    challenge = RandomChallenge(
        available=tasks, steps=args.steps, turn_threshold=args.turn_threshold,
        pitch_threshold=args.pitch_threshold, down_threshold=args.down_threshold,
        mouth_delta=args.mouth_delta, timeout=args.timeout, use_mesh_pose=mesh_pose)
    return challenge, extractor


def step_challenge(challenge, extractor, frame: np.ndarray, face, now: float,
                   debug: Optional[dict] = None) -> str:
    """Feed one frame to whichever challenge is active; returns the new state.

    If `debug` is a dict, the MediaPipe measurements used this frame are stored in
    debug["features"] (used by challenge_test.py and attendance.py screen guard).
    """
    if isinstance(challenge, RandomChallenge):
        needs = set(challenge.needs)
        if extractor is not None:
            needs.add("hand_guard")       # always check if a hand is holding a phone/photo near the face
        feats = extractor.extract(frame, face.box, needs) if extractor else None
        if debug is not None:
            debug["features"] = feats
        return challenge.update(face.landmarks, face.box, now, feats)
    return challenge.update(face.landmarks, face.box, now)


def draw_face(shown: np.ndarray, extractor, frame: np.ndarray, face, color,
              features=None) -> None:
    """Draw the face mesh on `shown` (measured on `frame`); a box if there is no mesh."""
    if extractor is not None and (features is None or features.mesh is None):
        features = extractor.extract(frame, face.box, {"mesh"})
    if features is not None and features.mesh is not None:
        draw_mesh(shown, features.mesh, color)
    else:
        x, y, w, h = face.box
        cv2.rectangle(shown, (x, y), (x + w, y + h), color, 2)


def draw_prompt(frame: np.ndarray, challenge) -> None:
    if isinstance(challenge, RandomChallenge):
        draw_challenge_prompt(frame, challenge)
    elif challenge.prompt:
        draw_turn_prompt(frame, challenge.direction, challenge.prompt)
