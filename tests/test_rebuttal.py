import unittest

import numpy as np
import torch

from src.models.set_transformer import SAB
from src.rebuttal.metrics import fit_thresholds, score


class RebuttalTests(unittest.TestCase):
    def test_validation_threshold_ties_and_fixed_test(self):
        y = np.array([[0, 0], [1, 0], [1, 0], [0, 0]])
        p = np.array([[0.1, 0.2], [0.5, 0.3], [0.5, 0.4], [0.8, 0.5]])
        thresholds = fit_thresholds(y, p)
        self.assertEqual(thresholds[0], 0.5)
        self.assertGreater(thresholds[1], 1)
        result = score(y, p, thresholds)
        self.assertAlmostEqual(result["class_f1"][0], 0.8)
        self.assertEqual(result["class_f1"][1], 0)
        self.assertEqual(result["class_accuracy"][0], 0.75)
        # No re-fitting on test labels; this deliberately reversed test set scores poorly.
        self.assertLess(score(1 - y, p, thresholds)["macro_f1"], 0.5)

    def test_set_transformer_ignores_padding_and_attends_valid(self):
        torch.manual_seed(7)
        layer = SAB(16, 4, dropout=0).eval()
        x = torch.randn(1, 5, 16)
        clean = layer(x)
        unpadded = layer(x, key_padding_mask=torch.zeros(1, 5, dtype=torch.bool))
        torch.testing.assert_close(clean, unpadded)
        padded = torch.cat([x, torch.randn(1, 3, 16) * 100], 1)
        mask = torch.tensor([[False] * 5 + [True] * 3])
        output = layer(padded, key_padding_mask=mask)
        torch.testing.assert_close(output[:, :5], clean, rtol=1e-5, atol=1e-6)
        changed = x.clone()
        changed[:, 4] += 10
        self.assertGreater(float((layer(changed)[:, :4] - clean[:, :4]).abs().max()), 1e-3)


if __name__ == "__main__":
    unittest.main()
