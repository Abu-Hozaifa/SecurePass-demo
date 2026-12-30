"""Enrollment requests: a student asks to join, the teacher approves or rejects.

A request holds face embeddings (numbers, never photos) until the teacher decides.
It lives in a git-ignored file and is deleted on approval or rejection.
"""
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np

from modules.face_store import DEFAULT_THRESHOLD, FaceStore
from modules.metrics import best_scores

PENDING_PATH = "data/enrollment_requests.json"
ROOT = Path(__file__).resolve().parents[1]


def pending() -> Dict[str, dict]:
    """{roll_no: request} for every request still waiting for the teacher."""
    path = Path(PENDING_PATH)
    if not path.is_file():
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _save(data: Dict[str, dict]) -> None:
    path = Path(PENDING_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    os.replace(tmp, path)


def check_details(roll: str, name: str, klass: str, branch: str) -> None:
    """Raise ValueError for anything that can be refused before the camera opens."""
    for label, value in (("Name", name), ("Roll number", roll), ("Class", klass),
                         ("Branch", branch)):
        if not value.strip():
            raise ValueError(f"{label} is required.")
    if roll.strip() in FaceStore().data:
        raise ValueError(f"Roll number {roll.strip()} is already enrolled.")
    if roll.strip() in pending():
        raise ValueError(f"Roll number {roll.strip()} is already waiting for approval.")


def submit(roll: str, name: str, klass: str, branch: str, embeddings: List[np.ndarray]) -> None:
    check_details(roll, name, klass, branch)
    mean = np.mean(embeddings, axis=0)
    mean /= np.linalg.norm(mean)
    known = {sid: e["embeddings"] for sid, e in {**pending(), **FaceStore().data}.items()}
    clashes = [sid for sid, s in best_scores(mean, known).items() if s >= DEFAULT_THRESHOLD]
    if clashes:
        raise ValueError(f"This face is already registered under roll number {clashes[0]}.")
    data = pending()
    data[roll.strip()] = {
        "name": name.strip(), "class": klass.strip(), "branch": branch.strip(),
        "requested_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "embeddings": [np.asarray(e).tolist() for e in embeddings]}
    _save(data)


def approve(roll: str) -> bool:
    """Enroll the student. False if the request is gone (already decided)."""
    data = pending()
    request = data.pop(roll, None)
    if request is None:
        return False
    store = FaceStore()
    if roll in store.data:
        raise ValueError(f"Roll number {roll} is already enrolled; reject this request.")
    store.data[roll] = {key: request[key] for key in ("name", "class", "branch", "embeddings")}
    store.save()
    _save(data)
    return True


def reject(roll: str) -> None:
    data = pending()
    if data.pop(roll, None) is not None:
        _save(data)


def camera_command(roll: str, name: str, klass: str, branch: str) -> List[str]:
    """Command that captures the face and files the request (run by the dashboard)."""
    return [sys.executable, "-u", str(ROOT / "enroll.py"), "--request", f"--id={roll.strip()}",
            f"--name={name.strip()}", f"--class-name={klass.strip()}", f"--branch={branch.strip()}"]
