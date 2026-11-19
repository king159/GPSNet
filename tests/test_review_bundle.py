"""Independent checks for the exported-evidence verifier."""
import unittest

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from scripts.verify_rebuttal_review_bundle import auc, metrics, require, verify_thresholds


class ReviewVerificationTests(unittest.TestCase):
    def test_auc_matches_external_oracle_with_ties(self):
        y = np.array([1, 0, 1, 0, 1, 0, 0])
        p = np.array([0.9, 0.9, 0.6, 0.6, 0.2, 0.2, 0.1])
        self.assertAlmostEqual(auc(y, p), roc_auc_score(y, p), places=14)
        self.assertIsNone(auc(np.zeros(4), np.arange(4)))

    def test_metrics_use_probability_greater_equal_threshold(self):
        y = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
        p = np.array([[0.5, 0.1], [0.2, 0.5], [0.9, 0.7], [0.3, 0.8]])
        result = metrics(y, p, [0.5, 0.5])
        self.assertAlmostEqual(result["macro_f1"], f1_score(y, p >= 0.5, average="macro"))
        self.assertAlmostEqual(result["macro_auroc"], roc_auc_score(y, p, average="macro"))

    def test_suboptimal_threshold_is_rejected(self):
        y = np.array([[1], [0], [1], [0]])
        p = np.array([[0.8], [0.8], [0.2], [0.2]])
        verify_thresholds(y, p, [0.2])
        with self.assertRaisesRegex(ValueError, "validation F1 optimum"):
            verify_thresholds(y, p, [0.8])

    def test_absent_positive_class_rejects_predicting_threshold(self):
        y = np.zeros((3, 1))
        p = np.array([[0.1], [0.2], [0.3]])
        verify_thresholds(y, p, [1.000001])
        with self.assertRaisesRegex(ValueError, "All-negative"):
            verify_thresholds(y, p, [0.5])

    def test_probability_corruption_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            metrics([[1]], [[1.1]], [0.5])
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            metrics([[1]], [[float("nan")]], [0.5])
        with self.assertRaisesRegex(ValueError, "FOV overlap"):
            require(not ({"1", "2"} & {"2", "3"}), "FOV overlap")


if __name__ == "__main__":
    unittest.main()
