"""Drawing helpers for the liveness challenge prompts."""
import cv2
import numpy as np

COLOR = (0, 215, 255)


MARGIN = 10


def _wrap(text: str, max_width: int, scale: float, thickness: int) -> list:
    """Split text into lines no wider than max_width; a single over-long word is cut."""
    def fits(s: str) -> bool:
        return cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0] <= max_width

    lines, line = [], ""
    for word in text.split():
        joined = f"{line} {word}" if line else word
        if fits(joined):
            line = joined
            continue
        if line:
            lines.append(line)
        while len(word) > 1 and not fits(word):
            cut = len(word) - 1
            while cut > 1 and not fits(word[:cut]):
                cut -= 1
            lines.append(word[:cut])
            word = word[cut:]
        line = word
    if line:
        lines.append(line)
    return lines


def put_text(frame: np.ndarray, text: str, org, color, scale: float = 0.7, thickness: int = 2,
             outline_color=(0, 0, 0)) -> int:
    """Outlined text that stays inside the frame. Returns the baseline y of the last line.

    Long text is wrapped onto more lines, text near the right edge is moved left, and a
    block that would run off the top or bottom is moved back in.
    """
    h, w = frame.shape[:2]
    outline = thickness + 2
    lines = _wrap(text, w - 2 * MARGIN, scale, outline)
    if not lines:
        return org[1]
    sizes = [cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, outline) for s in lines]
    ascent = max(size[1] for size, _ in sizes) + outline
    descent = max(base for _, base in sizes) + outline
    step = ascent + descent
    block = step * (len(lines) - 1)
    x = max(MARGIN, min(org[0], w - MARGIN - max(size[0] for size, _ in sizes)))
    y = max(ascent, min(org[1], h - descent - block))
    for i, line in enumerate(lines):
        at = (x, y + i * step)
        cv2.putText(frame, line, at, cv2.FONT_HERSHEY_SIMPLEX, scale, outline_color, outline)
        cv2.putText(frame, line, at, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)
    return y + block


def _text(frame: np.ndarray, text: str, org=(10, 60), scale=0.9) -> None:
    put_text(frame, text, org, COLOR, scale)


def draw_turn_prompt(frame: np.ndarray, direction: int, text: str) -> None:
    """Left/right arrow + text. direction: +1 = toward the RIGHT edge of the screen, -1 = LEFT.

    The preview is not mirrored: the arrow points the way your nose should move on screen.
    (Used by the older 2-step head-turn challenge.)
    """
    h, w = frame.shape[:2]
    cy = h // 2
    if direction in (-1, 1):
        start_x = w // 2 - direction * 60
        end_x = w // 2 + direction * 140
        cv2.arrowedLine(frame, (start_x, cy), (end_x, cy), (0, 0, 0), 22, tipLength=0.45)
        cv2.arrowedLine(frame, (start_x, cy), (end_x, cy), COLOR, 14, tipLength=0.45)
    _text(frame, text)


def draw_mesh(frame: np.ndarray, points: np.ndarray, color) -> None:
    """Wireframe of the 468-point FaceMesh in the status colour."""
    from mediapipe.python.solutions.face_mesh_connections import FACEMESH_TESSELATION
    pts = np.round(points).astype(np.int32)
    cv2.polylines(frame, [pts[[a, b]] for a, b in FACEMESH_TESSELATION], False, color, 1)
    for i in (10, 152, 234, 454, 1):      # forehead, chin, both sides, nose: what the pose is read from
        cv2.circle(frame, (int(pts[i][0]), int(pts[i][1])), 3, color, -1)


def draw_challenge_prompt(frame: np.ndarray, challenge) -> None:
    """Draw the current RandomChallenge step: a 4-way arrow for head tasks, big text otherwise."""
    text = challenge.prompt
    if not text:
        return
    h, w = frame.shape[:2]
    dx, dy = challenge.arrow
    if (dx, dy) != (0, 0):
        cx, cy = w // 2, h // 2
        start = (cx - dx * 60, cy - dy * 60)
        end = (cx + dx * 140, cy + dy * 140)
        cv2.arrowedLine(frame, start, end, (0, 0, 0), 22, tipLength=0.45)
        cv2.arrowedLine(frame, start, end, COLOR, 14, tipLength=0.45)
    task = getattr(challenge, "task", None)
    if task is not None and task.kind == "fingers":
        for i in range(task.target):            # one big dot per finger to show
            cv2.circle(frame, (w // 2 - 60 + i * 60, h // 2), 22, (0, 0, 0), -1)
            cv2.circle(frame, (w // 2 - 60 + i * 60, h // 2), 18, COLOR, -1)
    _text(frame, text, scale=0.8)
    if (dx, dy) != (0, 0):
        _progress_bar(frame, challenge.progress)


def _progress_bar(frame: np.ndarray, progress: float) -> None:
    """How far the head has moved towards what the task needs; green once it is enough."""
    h, w = frame.shape[:2]
    top, bottom = h - 50, h - 30
    cv2.rectangle(frame, (20, top), (w - 20, bottom), (0, 0, 0), -1)
    if progress > 0:
        fill = (0, 200, 0) if progress >= 1.0 else COLOR
        cv2.rectangle(frame, (20, top), (20 + int((w - 40) * progress), bottom), fill, -1)
    cv2.rectangle(frame, (20, top), (w - 20, bottom), (255, 255, 255), 1)
