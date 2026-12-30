"""Random multi-task liveness challenge (Blink while looking straight + 4-direction 3D head movement).

Default active task pool (`DEFAULT_TASKS`):
  * BLINK while looking straight at the camera (checks live eye close->reopen & non-static eye dynamics)
Head pose comes from the 3D FaceMesh (use_mesh_pose) or from the 5 detector landmarks.
  * Head LEFT / RIGHT / UP / DOWN (4 directions, with 3D-rotation vs flat-2D-translation guard)

`mouth` and `fingers` are not in the default pool (still accepted if passed in `available`).
"""
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Set, Tuple

import numpy as np

from modules.face_features import Features, pitch_ratio, yaw_ratio

HEAD_TASKS = ("head_left", "head_right", "head_up", "head_down")
DEFAULT_TASKS = HEAD_TASKS + ("blink",)
EXPRESSION_TASKS = ("blink", "mouth", "fingers")
MESH_TASKS = {"blink", "mouth"}
# Mesh angles (degrees) are divided by these, so the head limits keep their old meaning:
# turn 0.30 = 18 degrees, up 0.07 = about 10, down 0.05 = about 8.
YAW_SCALE, PITCH_SCALE = 60.0, 150.0
MESH_NEUTRAL_YAW = 0.25   # 15 degrees: how far off centre the starting pose may be (camera placement)
ALL_TASKS = HEAD_TASKS + EXPRESSION_TASKS


@dataclass
class Observation:
    """Everything known about the current frame, relative to the neutral baseline."""
    yaw: float
    pitch_delta: float                 # pitch_ratio - baseline (negative = up, positive = down)
    ear: Optional[float]
    mouth: Optional[float]
    fingers: Optional[int]


@dataclass
class Baseline:
    pitch: float = 0.5
    yaw: float = 0.0
    ear: Optional[float] = None
    mouth: Optional[float] = None
    center: Tuple[float, float] = (0.0, 0.0)
    width: float = 1.0


@dataclass
class Task:
    kind: str                           # one of ALL_TASKS
    target: int = 0                     # fingers: how many to show (legacy)

    @property
    def needs(self) -> Set[str]:
        if self.kind in MESH_TASKS:
            return {"mesh"}
        if self.kind == "fingers":
            return {"hands"}
        return set()

    @property
    def text(self) -> str:
        return {
            "head_left": "Turn your head LEFT and hold",
            "head_right": "Turn your head RIGHT and hold",
            "head_up": "Look UP and hold",
            "head_down": "Look DOWN and hold",
            "blink": "Look at camera & BLINK your eyes",
            "mouth": "OPEN your mouth and hold",
            "fingers": f"Show {self.target} finger{'s' if self.target != 1 else ''} to the camera",
        }[self.kind]

    @property
    def arrow(self) -> Tuple[int, int]:
        """(dx, dy) unit direction for the on-screen arrow; (0, 0) = no arrow."""
        return {"head_left": (-1, 0), "head_right": (1, 0),
                "head_up": (0, -1), "head_down": (0, 1)}.get(self.kind, (0, 0))


def pick_sequence(rng: random.Random, available: Sequence[str] = DEFAULT_TASKS,
                  steps: int = 3) -> List[Task]:
    """Random task list: never the same kind twice in a row, and at least one
    blink/expression task whenever available."""
    pool = [t for t in ALL_TASKS if t in available]
    if not pool:
        raise ValueError("no challenge tasks available")
    if steps < 1:
        # With steps=0 the rejection loop below never terminates (kinds is always empty).
        raise ValueError("steps must be at least 1")
    expr = [t for t in EXPRESSION_TASKS if t in pool]
    while True:
        kinds = [rng.choice(pool) for _ in range(steps)]
        if len(pool) > 1 and any(a == b for a, b in zip(kinds, kinds[1:])):
            continue
        if expr and len(pool) > 1 and not any(k in expr for k in kinds):
            continue
        break
    return [Task(k, rng.choice((1, 2, 3)) if k == "fingers" else 0) for k in kinds]


class RandomChallenge:
    """State machine: idle -> waiting_neutral -> task -> (neutral -> task)* -> final_neutral -> passed | failed."""

    ends_neutral = True      # the frame on which it reports 'passed' shows a straight, neutral face

    def __init__(self, available: Sequence[str] = DEFAULT_TASKS, steps: int = 3,
                 turn_threshold: float = 0.25, pitch_threshold: float = 0.08,
                 mouth_delta: float = 0.20, blink_closed: float = 0.78, blink_open: float = 0.85,
                 neutral_threshold: float = 0.14, neutral_pitch: float = 0.08,
                 neutral_frames: int = 3, timeout: float = 6.0, hold_frames: int = 4,
                 min_step_time: float = 0.30, max_jump: float = 0.85,
                 max_box_shift_during_turn: float = 1.40,
                 rng: Optional[random.Random] = None,
                 down_threshold: Optional[float] = None,
                 use_mesh_pose: bool = False):
        if steps < 1:
            raise ValueError("steps must be at least 1")
        self.available = tuple(available)
        self.use_mesh_pose = use_mesh_pose
        self.steps = steps
        self.turn_threshold = turn_threshold
        self.pitch_threshold = pitch_threshold
        # looking down moves the nose ratio less than looking up, so it can be set separately
        self.down_threshold = pitch_threshold if down_threshold is None else down_threshold
        self.mouth_delta = mouth_delta
        self.blink_closed = blink_closed      # EAR below this fraction of baseline = eye closed
        self.blink_open = blink_open          # EAR above this fraction of baseline = eye open again
        self.neutral_threshold = neutral_threshold
        self.neutral_pitch = neutral_pitch
        self.neutral_frames = neutral_frames
        self.timeout = timeout                # seconds allowed per task
        self.hold_frames = hold_frames
        self.min_step_time = min_step_time
        self.max_jump = max_jump
        self.max_box_shift_during_turn = max_box_shift_during_turn
        self._rng = rng or random.Random()
        self.reset()

    # ------------------------------------------------------------ lifecycle
    def reset(self) -> None:
        self.state = "idle"
        self.reason = ""
        self.sequence: List[Task] = []
        self.index = 0
        self.baseline = Baseline()
        self._neutral_count = 0
        self._base_pitch: List[float] = []
        self._base_yaw: List[float] = []
        self._base_ear: List[float] = []
        self._base_mouth: List[float] = []
        self._base_centers: List[Tuple[float, float]] = []
        self._base_widths: List[float] = []
        self._hold = 0
        self.progress = 0.0       # head tasks: 0..1 of the needed movement
        self._t0 = 0.0
        self._wait_t0: Optional[float] = None
        self._closed_seen = False
        self._closed_run = 0
        self._last_center: Optional[Tuple[float, float]] = None
        self._stage_key: Optional[str] = None
        self._stage_t0 = 0.0

    def start(self) -> None:
        self.reset()
        self.sequence = pick_sequence(self._rng, self.available, self.steps)
        self.state = "waiting_neutral"

    # ------------------------------------------------------------ what the UI needs
    @property
    def task(self) -> Optional[Task]:
        if self.state == "task" and self.index < len(self.sequence):
            return self.sequence[self.index]
        return None

    @property
    def needs(self) -> Set[str]:
        """Which MediaPipe models to run this frame."""
        if self.use_mesh_pose and self.state not in ("idle", "passed", "failed"):
            t = self.task
            return {"mesh"} | (t.needs if t else set())
        if self.state == "waiting_neutral":
            return {"mesh"} if any(t.kind in MESH_TASKS for t in self.sequence) else set()
        t = self.task
        return t.needs if t else set()

    @property
    def prompt(self) -> str:
        if self.state in ("waiting_neutral", "neutral", "final_neutral"):
            return "Look straight at the camera"
        t = self.task
        return f"Step {self.index + 1}/{len(self.sequence)}: {t.text}" if t else ""

    @property
    def arrow(self) -> Tuple[int, int]:
        t = self.task
        return t.arrow if t else (0, 0)

    def describe(self) -> str:
        """Short text of the chosen sequence, e.g. 'blink>head_up>head_left'."""
        return ">".join(f"fingers({t.target})" if t.kind == "fingers" else t.kind for t in self.sequence)

    # ------------------------------------------------------------ helpers
    def _fail(self, reason: str) -> str:
        self.state, self.reason = "failed", reason
        return self.state

    def _begin_task(self, now: float) -> None:
        self.state = "task"
        self._t0, self._hold, self._closed_seen, self._closed_run = now, 0, False, 0
        self.progress = 0.0

    def _task_done(self, obs: Observation, task: Task, now: float) -> bool:
        k = task.kind
        moved = {"head_left": (-obs.yaw, self.turn_threshold),
                 "head_right": (obs.yaw, self.turn_threshold),
                 "head_up": (-obs.pitch_delta, self.pitch_threshold),
                 "head_down": (obs.pitch_delta, self.down_threshold)}.get(k)
        if moved:
            self.progress = float(np.clip(moved[0] / moved[1], 0.0, 1.0))
        if k == "head_left":
            held = obs.yaw <= -self.turn_threshold
        elif k == "head_right":
            held = obs.yaw >= self.turn_threshold
        elif k == "head_up":
            held = obs.pitch_delta <= -self.pitch_threshold
        elif k == "head_down":
            held = obs.pitch_delta >= self.down_threshold
        elif k == "mouth":
            base = self.baseline.mouth if self.baseline.mouth is not None else 0.0
            held = obs.mouth is not None and obs.mouth >= base + self.mouth_delta
        elif k == "fingers":
            held = obs.fingers == task.target
        elif k == "blink":
            # Blink MUST happen while looking straight at the camera (not while turning/tilting a photo)
            looking_straight = (abs(obs.yaw) < self.neutral_threshold * 1.5 and
                                abs(obs.pitch_delta) < self.neutral_pitch * 1.5)
            base = self.baseline.ear
            if base is None or obs.ear is None or not looking_straight:
                return False
            if obs.ear < self.blink_closed * base:
                # Require 2 consecutive closed frames: one noisy low-EAR frame is not a blink.
                self._closed_run += 1
                if self._closed_run >= 2:
                    self._closed_seen = True
            else:
                self._closed_run = 0
            if not self._closed_seen:
                return False
            if obs.ear >= self.blink_open * base:
                return now - self._t0 >= self.min_step_time
            return False
        else:
            return False
        self._hold = self._hold + 1 if held else 0
        return self._hold >= self.hold_frames and now - self._t0 >= self.min_step_time

    # ------------------------------------------------------------ per-frame update
    def update(self, landmarks: np.ndarray, box: Tuple[int, int, int, int], now: float,
               features: Optional[Features] = None) -> str:
        """Feed one frame of the SAME tracked face. Returns the new state."""
        if self.state in ("idle", "passed", "failed"):
            return self.state

        # Stage watchdog: every waiting stage must finish within `timeout`, otherwise a
        # static photo or a held off-centre pose would block the kiosk indefinitely.
        if self.state != self._stage_key:
            self._stage_key, self._stage_t0 = self.state, now
        # The mesh-wait branch below has its own, more specific timeout message: leave it alone.
        if self.state in ("waiting_neutral", "neutral", "final_neutral") \
                and self._wait_t0 is None and now - self._stage_t0 > self.timeout:
            return self._fail("could not hold a straight face (timed out)")

        x, y, w, h = box
        center = (x + w / 2.0, y + h / 2.0)
        if self._last_center is not None:
            jump = float(np.hypot(center[0] - self._last_center[0], center[1] - self._last_center[1]))
            if jump > self.max_jump * max(w, 1):
                return self._fail("face changed or moved too fast")
        self._last_center = center

        f = features or Features()
        if not self.use_mesh_pose:
            yaw, pitch = yaw_ratio(landmarks), pitch_ratio(landmarks)
        elif f.pose is not None:
            yaw, pitch = f.pose[0] / YAW_SCALE, f.pose[1] / PITCH_SCALE
        else:
            # No mesh on this frame: no progress. Falling back to the 5-point ratios would
            # mix two different zero points.
            self._hold = 0
            if self.state == "task" and now - self._t0 > self.timeout:
                return self._fail(f"timed out ({self.sequence[self.index].kind} - static/photo?)")
            return self.state

        if self.state == "waiting_neutral":
            if abs(yaw) < (MESH_NEUTRAL_YAW if self.use_mesh_pose else self.neutral_threshold):
                if self.use_mesh_pose:
                    self._base_yaw.append(yaw)
                self._neutral_count += 1
                self._base_pitch.append(pitch)
                self._base_centers.append(center)
                self._base_widths.append(float(max(w, 1)))
                if f.ear is not None:
                    self._base_ear.append(f.ear)
                if f.mouth is not None:
                    self._base_mouth.append(f.mouth)
            else:
                self._neutral_count = 0
                self._base_pitch, self._base_ear, self._base_mouth = [], [], []
                self._base_yaw = []
                self._base_centers, self._base_widths = [], []
            if self._neutral_count >= self.neutral_frames:
                needs_mesh = any(t.kind in MESH_TASKS for t in self.sequence)
                if needs_mesh and (not self._base_ear or not self._base_mouth):
                    self._neutral_count = self.neutral_frames - 1
                    if self._wait_t0 is None:
                        self._wait_t0 = now
                    elif now - self._wait_t0 > self.timeout:
                        return self._fail("face details not visible (lighting / glasses?)")
                    return self.state
                avg_cx = float(np.mean([c[0] for c in self._base_centers]))
                avg_cy = float(np.mean([c[1] for c in self._base_centers]))
                self.baseline = Baseline(
                    pitch=float(np.mean(self._base_pitch)),
                    yaw=float(np.mean(self._base_yaw)) if self._base_yaw else 0.0,
                    ear=float(np.mean(self._base_ear)) if self._base_ear else None,
                    mouth=float(np.mean(self._base_mouth)) if self._base_mouth else None,
                    center=(avg_cx, avg_cy),
                    width=float(np.mean(self._base_widths)))
                if self.baseline.ear is not None and self.baseline.ear < 0.12 and \
                        any(t.kind == "blink" for t in self.sequence):
                    return self._fail("eyes not clearly visible")
                self._begin_task(now)
            return self.state

        # 3D Head Rotation vs Flat 2D Translation Guard:
        # A real person rotates their head in place (box stays within ~1.15 face-widths of neutral center).
        # Moving a phone/photo across the camera to fake a turn translates the whole box far away.
        drift = float(np.hypot(center[0] - self.baseline.center[0],
                               center[1] - self.baseline.center[1]))
        if drift > self.max_box_shift_during_turn * max(self.baseline.width, 1.0):
            return self._fail("flat 2D movement / face moved out of position")

        yaw -= self.baseline.yaw      # always 0 with the 5-point method
        obs = Observation(yaw=yaw, pitch_delta=pitch - self.baseline.pitch,
                          ear=f.ear, mouth=f.mouth, fingers=f.fingers)

        if self.state in ("neutral", "final_neutral"):
            self._neutral_count = self._neutral_count + 1 \
                if abs(yaw) < self.neutral_threshold and abs(obs.pitch_delta) < self.neutral_pitch else 0
            if self._neutral_count >= self.neutral_frames:
                if self.state == "final_neutral":
                    self.state = "passed"
                else:
                    self._begin_task(now)
            return self.state

        # state == "task"
        task = self.sequence[self.index]
        if now - self._t0 > self.timeout:
            return self._fail(f"timed out ({task.kind} - static/photo?)")
        if self._task_done(obs, task, now):
            self.index += 1
            self._neutral_count = 0
            self.state = "final_neutral" if self.index >= len(self.sequence) else "neutral"
        return self.state
