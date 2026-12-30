"""Enrolled-face store (Milestone 2).

Only embeddings (numbers) are saved in a JSON file - never photos.
Layout: {student_id: {"name": str, "embeddings": [[128 floats], ...]}}
"""
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from modules.metrics import best_scores

DEFAULT_PATH = "data/embeddings.json"
DEFAULT_THRESHOLD = 0.363
# Minimum lead of the best student over the second-best. Observed genuine leads on the
# repo data were >= 0.236 (worst case: a turned head), so 0.05 should not reject real
# students; it rejects near-ties between two enrolled look-alikes.
DEFAULT_MARGIN = 0.05


def decide(scores: Dict[str, float], threshold: float, margin: float,
           data: Optional[Dict[str, dict]] = None) -> Tuple[Optional[str], Optional[str], float]:
    """Open-set decision from per-student scores -> (student_id, name, best_score)."""
    if not scores:
        return None, None, -1.0
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_id, best = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else -1.0
    if best < threshold or best - second < margin:
        return None, None, best
    name = data[best_id]["name"] if data and best_id in data else None
    return best_id, name, best


class FaceStore:
    def __init__(self, path: str = DEFAULT_PATH):
        self.path = Path(path)
        self.data: Dict[str, dict] = {}
        if self.path.is_file():
            with open(self.path, "r", encoding="utf-8") as fh:
                self.data = json.load(fh)

    def add(self, student_id: str, name: str, embeddings: List[np.ndarray]) -> None:
        entry = self.data.setdefault(student_id, {"name": name, "embeddings": []})
        entry["name"] = name
        entry["embeddings"].extend(e.tolist() for e in embeddings)
        self.save()

    def remove(self, student_id: str) -> bool:
        removed = self.data.pop(student_id, None) is not None
        if removed:
            self.save()
        return removed

    def save(self) -> None:
        """Write atomically: a crash mid-write must not truncate every enrolled student."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.data, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.path)

    def scores(self, embedding: np.ndarray) -> Dict[str, float]:
        """Per-student score = best cosine over that student's templates.

        Uses the same function as the evaluation (metrics.best_scores), so the numbers
        evaluate.py reports are exactly the ones attendance decides on. Max (not mean) of
        the templates is kept on purpose: in leave-one-out on data/embeddings.json it gave
        the widest genuine/impostor gap (0.48, vs 0.40 for mean and 0.42 for centroid).
        """
        return best_scores(embedding, {sid: e["embeddings"] for sid, e in self.data.items()})

    def match(self, embedding: np.ndarray, threshold: float = DEFAULT_THRESHOLD,
              margin: float = DEFAULT_MARGIN) -> Tuple[Optional[str], Optional[str], float]:
        """Best match as (student_id, name, score); id/name are None when rejected.

        Rejected when the best score is below `threshold` (0.363 = SFace authors' cosine
        threshold) or when the runner-up student is within `margin` of it: an ambiguous
        match is safer to retry than to mark the wrong student present.
        """
        return decide(self.scores(embedding), threshold, margin, self.data)

