"""Tests for the evaluation metrics. Run:  python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules import metrics  # noqa: E402


def unit(i, n=4):
    v = np.zeros(n, dtype=np.float32)
    v[i] = 1.0
    return v


class RecognitionMetricTests(unittest.TestCase):
    def setUp(self):
        self.gallery = {"A": [unit(0).tolist()], "B": [unit(1).tolist()]}

    def test_far_frr(self):
        far, frr = metrics.far_frr([0.9, 0.8, 0.2], [0.1, 0.5, 0.0, 0.0], 0.4)
        self.assertAlmostEqual(far, 0.25)
        self.assertAlmostEqual(frr, 1 / 3)

    def test_comparison_scores_and_unknown(self):
        probes = [("A", unit(0)), ("B", unit(1)), ("U1", unit(2))]
        gen, imp = metrics.comparison_scores(probes, self.gallery)
        self.assertEqual(sorted(gen), [1.0, 1.0])
        self.assertEqual(len(imp), 4)          # A-vs-B, B-vs-A, U1-vs-A, U1-vs-B

    def test_identification_open_set(self):
        mixed = (unit(0) * 0.6 + unit(1) * 0.8).astype(np.float32)   # closer to B
        probes = [("A", unit(0)), ("A", mixed), ("U1", unit(2)), ("U2", unit(1))]
        c = metrics.identification(probes, self.gallery, threshold=0.5)
        self.assertEqual(c["enrolled_probes"], 2)
        self.assertEqual(c["correct"], 1)
        self.assertEqual(c["wrong_identity"], 1)
        self.assertEqual(c["unknown_probes"], 2)
        self.assertEqual(c["unknown_accepted"], 1)

    def test_eer_perfect_separation(self):
        eer, thr = metrics.equal_error_rate([0.8, 0.9], [0.1, 0.2])
        self.assertEqual(eer, 0.0)
        self.assertTrue(0.2 < thr <= 0.8)


class PadMetricTests(unittest.TestCase):
    def trial(self, scen, reached, passed):
        return dict(scenario=scen, reached_liveness=reached, liveness_passed=passed,
                    accepted=passed)

    def test_apcer_bpcer_acer(self):
        trials = ([self.trial("live", True, True)] * 9 + [self.trial("live", True, False)]
                  + [self.trial("print_photo", True, False)] * 4
                  + [self.trial("print_photo", True, True)]
                  + [self.trial("phone_photo", True, False)] * 5
                  + [self.trial("phone_photo", False, False)] * 3)
        m = metrics.pad_metrics(trials)
        self.assertAlmostEqual(m["bona_fide"]["bpcer"], 0.1)
        self.assertAlmostEqual(m["attacks"]["print_photo"]["apcer"], 0.2)
        self.assertAlmostEqual(m["attacks"]["phone_photo"]["apcer"], 0.0)
        self.assertEqual(m["attacks"]["phone_photo"]["attempts"], 8)
        self.assertEqual(m["attacks"]["phone_photo"]["reached_liveness"], 5)
        self.assertAlmostEqual(m["acer"], (0.2 + 0.1) / 2)


class HelperTests(unittest.TestCase):
    def test_wilson_bounds(self):
        lo, hi = metrics.wilson_interval(0, 20)
        self.assertEqual(lo, 0.0)
        self.assertTrue(0.1 < hi < 0.2)
        self.assertEqual(metrics.wilson_interval(0, 0), (0.0, 0.0))

    def test_latency_summary(self):
        s = metrics.latency_summary(list(range(1, 101)))
        self.assertEqual(s["n"], 100)
        self.assertAlmostEqual(s["median"], 50.5)
        self.assertAlmostEqual(s["p95"], 95.05)


if __name__ == "__main__":
    unittest.main()
