import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from src.models.gpsnet import GPSNet
from src.rebuttal.heldout import FrozenGeneRows, HeldoutDataset, gene_partition, subset_predictions


class HeldoutGeneTests(unittest.TestCase):
    def model(self):
        torch.manual_seed(42)
        return GPSNet(OmegaConf.create({
            "hidden_size": 16, "num_heads": 2, "depth": 1, "decoder_depth": 2,
            "gene_vocab_size": 4, "num_labels": 3, "attention_dropout": 0.0,
        }))

    def inputs(self):
        return {
            "rna_coords": torch.tensor([[[0., 0.], [1., 0.], [0., 1.]]]),
            "rna_genes": torch.tensor([[0, 1, 0]]),
            "attention_mask": torch.ones(1, 3, dtype=torch.bool),
            "knn_indices": torch.tensor([[[1, 2], [0, 2], [0, 1]]]),
            "return_shown_gene_mask": True,
        }

    def test_absent_queries_cannot_change_supervised_outputs(self):
        model = self.model().eval()
        with torch.no_grad():
            before, present = model(**self.inputs())
            model.gene_queries.weight[2:] += 1000
            model.rna_gene_encoder.weight[2:4] -= 1000
            after, present_after = model(**self.inputs())
        self.assertTrue(torch.equal(present, torch.tensor([[True, True, False, False]])))
        self.assertTrue(torch.equal(present, present_after))
        torch.testing.assert_close(before[present], after[present], rtol=0, atol=0)

    def test_adamw_freeze_preserves_unseen_rows_and_trains_seen_rows(self):
        model = self.model()
        frozen = FrozenGeneRows(model, [2, 3])
        seen_before = model.rna_gene_encoder.weight[:2].detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.1)
        logits, present = model(**self.inputs())
        torch.nn.functional.binary_cross_entropy_with_logits(logits[present], torch.ones_like(logits[present])).backward()
        frozen.check_gradients()
        optimizer.step()
        # Zero gradients alone do not protect rows against AdamW decay.
        with self.assertRaises(RuntimeError):
            frozen.verify()
        frozen.restore()
        self.assertTrue(frozen.verify())
        self.assertFalse(torch.equal(seen_before, model.rna_gene_encoder.weight[:2]))

    def test_gradient_audit_rejects_accidentally_included_gene(self):
        model = self.model()
        frozen = FrozenGeneRows(model, [1])
        logits, present = model(**self.inputs())
        logits[present].sum().backward()
        with self.assertRaises(RuntimeError):
            frozen.check_gradients()

    def test_partition_uses_training_counts_and_names_only(self):
        counts = np.ones((3, 10), dtype=np.int32)
        counts[:, 9] = 0
        names = {i: f"gene{i}" for i in range(10)}
        seen, held = gene_partition(counts, names)
        self.assertEqual(len(held), 1)
        self.assertNotIn(9, seen + held)
        self.assertEqual((seen, held), gene_partition(counts[::-1] * 7, names))
        self.assertFalse(set(seen) & set(held))

    def test_dataset_rejects_heldout_presence_and_keeps_shuffle_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "data/train"
            cache.mkdir(parents=True)
            (root / "partition.json").write_text(json.dumps({"heldout_ids": [2]}))
            (cache / "complete.json").write_text("{}")
            (cache / "metadata.json").write_text(json.dumps({"cell_ids": ["c"], "fovs": ["1"]}))
            counts = np.zeros((1, 960), dtype=np.int32)
            counts[0, :2] = [2, 1]
            for name, value in {
                "counts": counts, "labels": np.zeros((1, 960, 3), dtype=np.int8),
                "offsets": np.array([0, 3]), "coords": np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32),
                "genes": np.array([0, 1, 0]), "knn": np.array([[1, 2], [0, 2], [0, 1]]),
            }.items():
                np.save(cache / (name + ".npy"), value)
            item = HeldoutDataset("train", "shuffle", root, shuffle_seed=9)[0]
            np.testing.assert_array_equal(np.bincount(item["genes"], minlength=960), counts[0])
            counts[0, 2] = 1
            np.save(cache / "counts.npy", counts)
            with self.assertRaises(RuntimeError):
                HeldoutDataset("train", "gpsnet", root)

    def test_heldout_scoring_removes_seen_pairs(self):
        predictions = {
            "y": np.array([[1, 0], [0, 1], [1, 1]]),
            "probability": np.array([[.8, .2], [.1, .9], [.8, .8]]),
            "cell_index": np.array([0, 0, 1]), "gene_index": np.array([0, 2, 2]), "bce": .1,
        }
        held = subset_predictions(predictions, [2])
        np.testing.assert_array_equal(held["gene_index"], [2, 2])
        np.testing.assert_array_equal(held["y"], predictions["y"][1:])


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
