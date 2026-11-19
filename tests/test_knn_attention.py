import copy
import unittest

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.models.gpsnet import GPSNet, GPSNetAttention
from src.models.knn_attention import knn_attention, prepare_neighbors


def graph(batch, length, width, device):
    # Different neighborhoods for each query; variable padding and empty rows.
    neighbors = torch.stack([
        torch.stack([torch.randperm(length)[:width] for _ in range(length)])
        for _ in range(batch)
    ]).to(device)
    neighbors[:, 0] = -1
    valid = torch.ones(batch, length, dtype=torch.bool, device=device)
    valid[-1, -3:] = False
    return prepare_neighbors(neighbors, valid), valid


def dense_mask(neighbors, length):
    batch, rows, width = neighbors.shape
    allowed = torch.zeros(batch, rows, length, dtype=torch.bool, device=neighbors.device)
    b = torch.arange(batch, device=neighbors.device)[:, None, None].expand(batch, rows, width)
    r = torch.arange(rows, device=neighbors.device)[None, :, None].expand(batch, rows, width)
    ok = neighbors >= 0
    allowed[b[ok], r[ok], neighbors[ok].long()] = True
    return allowed[:, None]


class KNNTests(unittest.TestCase):
    def test_neighbor_preparation_masks_invalid_without_mutating_input(self):
        original = torch.tensor([[[1, 2, -2], [0, 4, -1], [0, 1, 3], [0, 2, 1]]])
        valid = torch.tensor([[True, True, False, True]])
        expected = torch.tensor([[[1, -1, -1], [0, -1, -1], [-1, -1, -1], [0, -1, 1]]], dtype=torch.int32)
        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            for dtype in (torch.int32, torch.int64):
                neighbors = original.to(device=device, dtype=dtype)
                before = neighbors.clone()
                actual = prepare_neighbors(neighbors, valid.to(device))
                torch.testing.assert_close(actual.cpu(), expected)
                torch.testing.assert_close(neighbors, before)
                clean = torch.tensor([[[1, -1], [0, -1]]], dtype=dtype, device=device)
                actual = prepare_neighbors(clean, torch.ones(1, 2, dtype=torch.bool, device=device))
                torch.testing.assert_close(actual, clean.to(torch.int32))

    def compare_operator(self, dtype, device, length=33, width=17, dim=16):
        torch.manual_seed(111)
        n, _ = graph(2, length, width, device)
        # The transposed layout matches the actual Q/K/V projections.
        inputs = [torch.randn(2, length, 3, dim, dtype=dtype, device=device)
                  .transpose(1, 2).requires_grad_() for _ in range(3)]
        actual = knn_attention(*inputs, n)
        with sdpa_kernel(SDPBackend.MATH):
            reference = F.scaled_dot_product_attention(*inputs, attn_mask=dense_mask(n, length))
        tol = {torch.float64: 1e-10, torch.float32: 2e-5,
               torch.float16: 4e-3, torch.bfloat16: 3e-2}[dtype]
        torch.testing.assert_close(actual, reference, atol=tol, rtol=tol)
        self.assertTrue(torch.equal(actual[:, :, 0], torch.zeros_like(actual[:, :, 0])))
        self.assertTrue(torch.equal(actual[-1, :, -3:], torch.zeros_like(actual[-1, :, -3:])))
        upstream = torch.randn_like(actual)
        grads = torch.autograd.grad(actual, inputs, upstream, retain_graph=True)
        expected = torch.autograd.grad(reference, inputs, upstream)
        for a, b in zip(grads, expected):
            torch.testing.assert_close(a, b, atol=tol, rtol=tol)
            self.assertTrue(torch.isfinite(a).all())

    def test_cpu_float64_output_and_gradients(self):
        self.compare_operator(torch.float64, 'cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_cuda_outputs_and_gradients(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                self.compare_operator(dtype, 'cuda')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_real_head_and_neighborhood_sizes(self):
        self.compare_operator(torch.bfloat16, 'cuda', length=513, width=256, dim=64)

    def test_singleton_and_no_neighbors(self):
        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            qkv = [torch.randn(1, 2, 1, 8, device=device, requires_grad=True) for _ in range(3)]
            n = torch.full((1, 1, 4), -1, device=device, dtype=torch.int32)
            out = knn_attention(*qkv, n)
            self.assertEqual(out.abs().sum().item(), 0.)
            for grad in torch.autograd.grad(out.sum(), qkv):
                self.assertEqual(grad.abs().sum().item(), 0.)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_full_attention_padding_matches_dense_reference(self):
        layer = GPSNetAttention(OmegaConf.create(dict(hidden_size=48, num_heads=3))).cuda()
        x = torch.randn(2, 17, 48, device='cuda')
        for padded in (False, True):
            valid = torch.ones(2, 17, dtype=torch.bool, device='cuda')
            if padded:
                valid[1, -3:] = False
            actual = layer(x, valid)
            dense = layer(x, valid[:, :, None] & valid[:, None, :])
            torch.testing.assert_close(actual, dense, atol=2e-5, rtol=2e-5)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_model_checkpoint_compatibility_and_training(self):
        torch.manual_seed(123)
        config = OmegaConf.create(dict(hidden_size=48, num_heads=3, depth=2,
                                       decoder_depth=2, gene_vocab_size=9, num_labels=4,
                                       cross_attention_backend='grouped'))
        sparse = GPSNet(config).cuda()
        dense = copy.deepcopy(sparse)
        dense.knn_backend = 'dense'
        dense.cross_attention_backend = 'dense'
        sparse.load_state_dict(dense.state_dict(), strict=True)
        neighbors, mask = graph(2, 23, 7, 'cuda')
        coords = torch.randn(2, 23, 2, device='cuda')
        genes = torch.randint(0, 9, (2, 23), device='cuda').masked_fill(~mask, 9)
        sparse.enable_gradient_checkpointing()
        dense.enable_gradient_checkpointing()
        for training in (False, True):
            sparse.train(training)
            dense.train(training)
            sparse.zero_grad(set_to_none=True)
            dense.zero_grad(set_to_none=True)
            a, present = sparse(coords, genes, mask, neighbors, True)
            b, reference_present = dense(coords, genes, mask, neighbors, True)
            self.assertTrue(torch.equal(present, reference_present))
            torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
            if training:
                a.square().mean().backward()
                b.square().mean().backward()
                for (name, p), (_, ref) in zip(sparse.named_parameters(), dense.named_parameters()):
                    torch.testing.assert_close(p.grad, ref.grad, atol=3e-5, rtol=3e-4,
                                               msg=lambda m: name + ': ' + m)


if __name__ == '__main__':
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    unittest.main()
