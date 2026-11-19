"""Behavior and independent numerical checks for the PointFISH adaptation."""

import copy
import unittest

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from src.models.model_factory import get_model_by_name
from src.models.pointfish import PointFISH, PointFISHAttention, PointFISHGeometricAffine, feature_knn


def config(**updates):
    values = {
        "name": "pointfish", "gene_vocab_size": 6, "num_labels": 3,
        "filters_pre": [24, 32], "filters_post": [16], "dropout": 0.0,
        "pointfish_k": 3, "pointfish_heads": 2, "gene_cloud_batch_size": 8,
        "max_padded_points": 128, "knn_query_chunk_size": 3,
        "inputs_alignment": True, "features_alignment": False,
    }
    values.update(updates)
    return OmegaConf.create(values)


def linear(x, layer):
    result = x @ layer.weight.detach().numpy().T
    return result if layer.bias is None else result + layer.bias.detach().numpy()


def layer_norm(x, layer):
    value = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + layer.eps)
    return value * layer.weight.detach().numpy() + layer.bias.detach().numpy()


class PointFISHChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)
        torch.set_num_threads(1)

    def test_knn_matches_distances_padding_and_short_clouds(self):
        x = torch.randn(2, 7, 3, dtype=torch.double)
        mask = torch.tensor([[True] * 7, [True, True] + [False] * 5])
        indices, valid = feature_knn(x, mask, 4, 2)
        for batch, count in enumerate([7, 2]):
            distances = ((x[batch, :count, None] - x[batch, None, :count]) ** 2).sum(-1)
            expected = distances.argsort(-1)[:, :min(count, 4)]
            torch.testing.assert_close(indices[batch, :count, :min(count, 4)], expected)
            self.assertTrue((valid[batch, :count].sum(-1) == min(count, 4)).all())
            self.assertFalse(valid[batch, count:].any())

    def test_geometric_affine_matches_upstream_numpy_arithmetic(self):
        layer = PointFISHGeometricAffine(3, k=3).double()
        x = torch.randn(1, 5, 3, dtype=torch.double)
        mask = torch.ones(1, 5, dtype=torch.bool)
        actual = layer(x, mask).detach().numpy()[0]
        values = x.numpy()[0]
        distances = ((values[:, None] - values[None, :]) ** 2).sum(-1)
        neighbors = values[np.argsort(distances, axis=-1)[:, :3]]
        upstream_edges = neighbors - values[:, None]
        deviation = upstream_edges - values[:, None]
        sigma = np.std((deviation ** 2).max(axis=(0, 1)) / (3 * 5 * 3)) + 1e-7
        expected = ((deviation / sigma) @ layer.scale.detach().numpy().T + layer.bias.detach().numpy()).max(axis=1)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)

    def test_vector_attention_matches_independent_numpy_reference(self):
        layer = PointFISHAttention(3, units=4, heads=2, k=3).double()
        inputs = torch.randn(1, 6, 3, dtype=torch.double)
        actual = layer(inputs, torch.ones(1, 6, dtype=torch.bool)).detach().numpy()[0]
        z = inputs.numpy()[0]
        distance = ((z[:, None] - z[None, :]) ** 2).sum(-1)
        index = np.argsort(distance, axis=-1)[:, :3]
        edge = z[index] - z[:, None]
        position = linear(np.maximum(linear(edge, layer.position[0]), 0), layer.position[2])
        position = np.tile(position, (1, 1, 2))
        x = linear(z, layer.linear_in)
        relation = linear(x, layer.query)[:, None] - linear(x, layer.key)[index] + position
        heads = []
        for h, mlp in enumerate(layer.attention_mlps):
            head = linear(np.maximum(linear(relation[..., h * 4:(h + 1) * 4], mlp[0]), 0), mlp[2])
            heads.append(head)
        scores = np.concatenate(heads, axis=-1)
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        pooled = ((linear(x, layer.value)[index] + position) * weights).sum(axis=1)
        expected = layer_norm(linear(pooled, layer.linear_out) + x, layer.norm)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)

    def inputs(self):
        coords = torch.randn(2, 12, 2, dtype=torch.double)
        genes = torch.tensor([[0, 0, 0, 0, 1, 2, 2, 2, 2, 2, 2, 6],
                              [1, 1, 1, 1, 1, 3, 3, 4, 6, 6, 6, 6]])
        mask = genes != 6
        return coords, genes, mask

    def test_factory_output_mask_and_molecule_permutation(self):
        model = get_model_by_name(OmegaConf.create({"model": config()})).double().eval()
        coords, genes, mask = self.inputs()
        output, present = model(coords, genes, mask, return_shown_gene_mask=True)
        self.assertEqual(output.shape, (2, 6, 3))
        self.assertEqual(present.tolist(), [[True, True, True, False, False, False],
                                          [False, True, False, True, True, False]])
        order = torch.randperm(12)
        permuted = model(coords[:, order], genes[:, order], mask[:, order])
        torch.testing.assert_close(output, permuted, atol=1e-8, rtol=1e-8)

    def test_padding_batching_gene_routing_and_no_cross_gene_context(self):
        model = PointFISH(config()).double().eval()
        coords, genes, mask = self.inputs()
        output = model(coords, genes, mask)
        altered = coords.clone()
        altered[~mask] = 1e30
        torch.testing.assert_close(model(altered, genes, mask), output)
        # Independent point clouds must not interact through batching.
        single = copy.deepcopy(model)
        single.group_batch_size = 1
        torch.testing.assert_close(single(coords, genes, mask), output, atol=1e-8, rtol=1e-8)
        remap = torch.tensor([3, 5, 0, 2, 1, 4, 6])
        remapped = model(coords, remap[genes], mask)
        torch.testing.assert_close(remapped[:, remap[:6]], output, atol=1e-8, rtol=1e-8)
        altered = coords.clone()
        altered[genes == 2] += 100
        torch.testing.assert_close(model(altered, genes, mask)[0, 0], output[0, 0])

    def test_singletons_duplicates_and_backward_are_finite(self):
        model = PointFISH(config(pointfish_k=20, features_alignment=True,
                                 normalize_gene_cloud=True, gradient_checkpointing=True))
        model.train()
        coords = torch.zeros(1, 6, 2)
        genes = torch.tensor([[0, 1, 1, 1, 2, 2]])
        mask = torch.ones_like(genes, dtype=torch.bool)
        logits, present = model(coords, genes, mask, return_shown_gene_mask=True)
        target = torch.zeros_like(logits)
        target[..., 0] = 1
        loss = F.binary_cross_entropy_with_logits(logits[present], target[present])
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)

    def test_optional_auxiliary_branch_is_explicit_and_differentiable(self):
        model = PointFISH(config(auxiliary_dimensions=2)).double()
        coords, genes, mask = self.inputs()
        with self.assertRaises(ValueError):
            model(coords, genes, mask)
        extra = torch.randn(2, 12, 2, dtype=torch.double, requires_grad=True)
        logits, present = model(coords, genes, mask, rna_auxiliary_features=extra, return_shown_gene_mask=True)
        logits[present].square().mean().backward()
        self.assertTrue(torch.isfinite(extra.grad).all())
        self.assertGreater(extra.grad[mask].abs().sum().item(), 0)
        self.assertEqual(extra.grad[~mask].abs().sum().item(), 0)

    def test_cloud_padding_preserves_geometric_scaling(self):
        model = PointFISH(config()).double().eval().classifier
        xyz = torch.randn(1, 6, 2, dtype=torch.double)
        plain = model(xyz, torch.ones(1, 6, dtype=torch.bool))
        padded = torch.cat([xyz, torch.full((1, 8, 2), 1e20, dtype=torch.double)], dim=1)
        mask = torch.arange(14)[None] < 6
        torch.testing.assert_close(model(padded, mask), plain, atol=1e-8, rtol=1e-8)


if __name__ == "__main__":
    unittest.main()
