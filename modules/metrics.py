"""Evaluation metrics used by evaluate.py (pure functions, unit-tested).

Recognition (verification):
  FAR  = impostor comparisons with score >= threshold / all impostor comparisons
  FRR  = genuine comparisons with score <  threshold / all genuine comparisons
  EER  = point where FAR and FRR are (closest to) equal
Presentation attack detection (ISO/IEC 30107-3 terms):
  APCER = attack presentations accepted as bona fide / attack presentations (per attack type)
  BPCER = bona fide presentations rejected as attacks / bona fide presentations
  ACER  = (max APCER over attack types + BPCER) / 2
"""
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def wilson_interval(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    """95% Wilson score interval for a proportion; sensible even for 0/n or n/n."""
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def best_scores(embedding: np.ndarray, gallery: Dict[str, Sequence[Sequence[float]]]
                ) -> Dict[str, float]:
    """Best cosine score of one (L2-normalised) probe against every enrolled identity."""
    out = {}
    for sid, templates in gallery.items():
        if not len(templates):  # identity enrolled with zero samples: nothing to compare
            continue
        t = np.asarray(templates, dtype=np.float32)
        out[sid] = float(np.max(t @ embedding))
    return out


def comparison_scores(probes: Iterable[Tuple[str, np.ndarray]],
                      gallery: Dict[str, Sequence[Sequence[float]]]
                      ) -> Tuple[List[float], List[float]]:
    """Genuine and impostor score lists.

    Each probe is compared with every enrolled identity (best template). It is genuine when
    the identity equals the probe's subject, otherwise impostor. Probes of people who are
    not enrolled therefore only add impostor scores.
    """
    genuine, impostor = [], []
    for subject, emb in probes:
        for sid, score in best_scores(emb, gallery).items():
            (genuine if sid == subject else impostor).append(score)
    return genuine, impostor


def far_frr(genuine: Sequence[float], impostor: Sequence[float], threshold: float
            ) -> Tuple[float, float]:
    g = np.asarray(genuine, dtype=np.float64)
    i = np.asarray(impostor, dtype=np.float64)
    far = float((i >= threshold).mean()) if i.size else 0.0
    frr = float((g < threshold).mean()) if g.size else 0.0
    return far, frr


def roc_points(genuine: Sequence[float], impostor: Sequence[float],
               thresholds: Optional[Sequence[float]] = None) -> List[Tuple[float, float, float]]:
    """(threshold, FAR, FRR) for each threshold (default -0.2 .. 1.0 in steps of 0.005)."""
    if thresholds is None:
        thresholds = np.round(np.arange(-0.2, 1.0001, 0.005), 3)
    return [(float(t), *far_frr(genuine, impostor, float(t))) for t in thresholds]


def equal_error_rate(genuine: Sequence[float], impostor: Sequence[float]) -> Tuple[float, float]:
    """(EER, threshold). Uses every observed score as a candidate threshold."""
    if not len(genuine) or not len(impostor):
        return 0.0, 0.0
    cands = np.unique(np.concatenate([np.asarray(genuine), np.asarray(impostor)]))
    best_gap, best = 2.0, (0.0, 0.0)
    for t in cands:
        far, frr = far_frr(genuine, impostor, float(t))
        gap = abs(far - frr)
        if gap < best_gap:
            best_gap, best = gap, ((far + frr) / 2, float(t))
    return best


def threshold_at_far(impostor: Sequence[float], target_far: float) -> float:
    """Smallest threshold whose FAR (score >= threshold) is <= target_far.

    Lets the operating threshold be read off the measured impostor distribution instead
    of being a fixed constant. With few impostor scores the answer is only as good as the
    data: below ~1/target_far impostor comparisons it degenerates to "just above the
    highest impostor score seen".
    """
    i = np.sort(np.asarray(impostor, dtype=np.float64))
    if not i.size:
        return 0.0
    allowed = int(np.floor(target_far * i.size))      # impostors we may accept
    if allowed >= i.size:
        return float(i[0])
    # threshold just above the (allowed+1)-th highest impostor score
    return float(np.nextafter(i[i.size - allowed - 1], np.inf))


def identification(probes: Iterable[Tuple[str, np.ndarray]],
                   gallery: Dict[str, Sequence[Sequence[float]]], threshold: float,
                   margin: float = 0.0) -> Dict:
    """Open-set identification as the attendance station does it.

    Best match + threshold, plus (if margin > 0) the best-vs-second-best margin rule of
    FaceStore.match; `ambiguous` counts enrolled probes rejected only by that rule.
    """
    c = dict(enrolled_probes=0, correct=0, wrong_identity=0, rejected=0, rank1_correct=0,
             unknown_probes=0, unknown_accepted=0, ambiguous=0)
    for subject, emb in probes:
        scores = best_scores(emb, gallery)
        ranked = sorted(scores.values(), reverse=True)
        best_id = max(scores, key=scores.get)
        best = scores[best_id]
        lead = best - ranked[1] if len(ranked) > 1 else float("inf")
        if subject in gallery:
            c["enrolled_probes"] += 1
            c["rank1_correct"] += best_id == subject
            if best >= threshold and lead < margin:
                c["rejected"] += 1
                c["ambiguous"] += 1
            elif best < threshold:
                c["rejected"] += 1
            elif best_id == subject:
                c["correct"] += 1
            else:
                c["wrong_identity"] += 1
        else:
            c["unknown_probes"] += 1
            c["unknown_accepted"] += best >= threshold and lead >= margin
    return c


def pad_metrics(trials: Sequence[Dict]) -> Dict:
    """Metrics from full-pipeline trials.

    Each trial dict needs: scenario ('live' or an attack name), reached_liveness (bool),
    liveness_passed (bool), accepted (bool).
      * PAD view (ISO/IEC 30107-3): only presentations that reached the liveness stage.
      * System view: every attempt, including ones already stopped by recognition.
    """
    by: Dict[str, List[Dict]] = {}
    for t in trials:
        by.setdefault(t["scenario"], []).append(t)
    out: Dict = {"attacks": {}, "bona_fide": None}
    for scen, rows in by.items():
        reached = [r for r in rows if r["reached_liveness"]]
        if scen == "live":
            rejected = sum(not r["liveness_passed"] for r in reached)
            accepted = sum(r["accepted"] for r in rows)
            out["bona_fide"] = dict(
                attempts=len(rows), reached_liveness=len(reached),
                liveness_rejected=rejected,
                bpcer=rejected / len(reached) if reached else 0.0,
                bpcer_ci=wilson_interval(rejected, len(reached)),
                accepted=accepted, acceptance_rate=accepted / len(rows))
        else:
            passed = sum(r["liveness_passed"] for r in reached)
            accepted = sum(r["accepted"] for r in rows)
            out["attacks"][scen] = dict(
                attempts=len(rows), reached_liveness=len(reached), liveness_passed=passed,
                apcer=passed / len(reached) if reached else 0.0,
                apcer_ci=wilson_interval(passed, len(reached)),
                system_accepted=accepted, system_attack_success=accepted / len(rows))
    apcers = [a["apcer"] for a in out["attacks"].values() if a["reached_liveness"]]
    if apcers and out["bona_fide"]:
        out["apcer_max"] = max(apcers)
        out["acer"] = (max(apcers) + out["bona_fide"]["bpcer"]) / 2
    return out


def latency_summary(values_ms: Sequence[float]) -> Dict:
    a = np.asarray(values_ms, dtype=np.float64)
    if not a.size:
        return dict(n=0, mean=0.0, median=0.0, p95=0.0)
    return dict(n=int(a.size), mean=float(a.mean()), median=float(np.median(a)),
                p95=float(np.percentile(a, 95)))
