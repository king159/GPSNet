import copy
import unittest

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.models.gene_cross_attention import gene_cross_attention, group_rnas_by_gene
from src.models.gpsnet import GPSNet


class GeneCrossTests(unittest.TestCase):
    def test_grouping_padding_and_absent_genes(self):
        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            genes = torch.tensor([[2, 0, 2, 4, 1, -1], [1, 1, 4, 0, -1, 2]], device=device)
            (indices, offsets, original, active), present = group_rnas_by_gene(genes, 4)
            self.assertEqual(offsets.tolist(), [0, 1, 2, 4, 4, 5, 7, 8, 8])
            self.assertEqual(indices[:8].tolist(), [1, 4, 0, 2, 3, 0, 1, 5])
            self.assertEqual(present.tolist(), [[True, True, True, False]] * 2)
            torch.testing.assert_close(original, genes)
            self.assertEqual(active[active >= 0].tolist(), [0, 1, 2, 4, 5, 6])

    def compare(self, dtype, device, length=77, dim=16, skewed=False):
        torch.manual_seed(211)
        batch, heads, gene_count = 2, 3, 7
        genes = torch.randint(0, gene_count - 1, (batch, length), device=device)
        if skewed:
            genes[0] = 2
        genes[1] = gene_count  # An entirely empty cell beside a nonempty cell.
        if length > 12:
            genes[0, -11:] = gene_count
        groups, present = group_rnas_by_gene(genes, gene_count)
        q = torch.randn(batch, gene_count, heads, dim, dtype=dtype, device=device).transpose(1, 2).requires_grad_()
        k, v = [torch.randn(batch, length, heads, dim, dtype=dtype, device=device)
                .transpose(1, 2).requires_grad_() for _ in range(2)]
        actual = gene_cross_attention(q, k, v, groups)
        mask = torch.arange(gene_count, device=device)[None, :, None] == genes[:, None]
        with sdpa_kernel(SDPBackend.MATH):
            expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None])
        tolerance = {torch.float64: 1e-10, torch.float32: 3e-5,
                     torch.float16: 5e-3, torch.bfloat16: 3e-2}[dtype]
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
        self.assertTrue(torch.equal(actual.masked_select(~present[:, None, :, None]),
                                    torch.zeros_like(actual.masked_select(~present[:, None, :, None]))))
        upstream = torch.randn_like(actual)
        gradients = torch.autograd.grad(actual, (q, k, v), upstream, retain_graph=True)
        reference = torch.autograd.grad(expected, (q, k, v), upstream)
        for a, b in zip(gradients, reference):
            torch.testing.assert_close(a, b, atol=tolerance, rtol=tolerance)
            self.assertTrue(torch.isfinite(a).all())

    def test_cpu_float64_reference(self):
        self.compare(torch.float64, 'cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_cuda_outputs_and_gradients(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                self.compare(dtype, 'cuda')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_long_single_gene_streaming_softmax(self):
        for dtype in (torch.float32, torch.bfloat16):
            self.compare(dtype, 'cuda', length=1025, dim=64, skewed=True)

    def test_zero_length_rnas(self):
        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            genes = torch.empty(2, 0, dtype=torch.long, device=device)
            groups, present = group_rnas_by_gene(genes, 5)
            q = torch.randn(2, 3, 5, 8, device=device, requires_grad=True)
            k = torch.empty(2, 3, 0, 8, device=device, requires_grad=True)
            v = torch.empty_like(k, requires_grad=True)
            out = gene_cross_attention(q, k, v, groups)
            self.assertFalse(present.any())
            self.assertEqual(out.abs().sum().item(), 0.)
            for grad in torch.autograd.grad(out.sum(), (q, k, v)):
                self.assertEqual(grad.abs().sum().item(), 0.)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_model_checkpoint_and_checkpointed_backward(self):
        torch.manual_seed(251)
        config = OmegaConf.create(dict(hidden_size=48, num_heads=3, depth=2, decoder_depth=2,
                                       gene_vocab_size=9, num_labels=4, knn_backend='sparse',
                                       cross_attention_backend='grouped'))
        grouped = GPSNet(config).cuda()
        dense = copy.deepcopy(grouped)
        dense.cross_attention_backend = 'dense'
        grouped.load_state_dict(dense.state_dict(), strict=True)
        coords = torch.randn(2, 31, 2, device='cuda')
        genes = torch.randint(0, 8, (2, 31), device='cuda')
        genes[1, -7:] = 9
        valid = genes != 9
        grouped.enable_gradient_checkpointing()
        dense.enable_gradient_checkpointing()
        for training in (False, True):
            grouped.train(training)
            dense.train(training)
            grouped.zero_grad(set_to_none=True)
            dense.zero_grad(set_to_none=True)
            actual, present = grouped(coords, genes, valid, return_shown_gene_mask=True)
            expected, reference_present = dense(coords, genes, valid, return_shown_gene_mask=True)
            self.assertTrue(torch.equal(present, reference_present))
            torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
            if training:
                actual.square().mean().backward()
                expected.square().mean().backward()
                for (name, parameter), (_, ref) in zip(grouped.named_parameters(), dense.named_parameters()):
                    torch.testing.assert_close(parameter.grad, ref.grad, atol=4e-5, rtol=4e-4,
                                               msg=lambda message: name + ': ' + message)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_auto_dispatch_preserves_predictions(self):
        torch.manual_seed(317)
        config = OmegaConf.create(dict(hidden_size=48, num_heads=3, depth=1, decoder_depth=1,
            gene_vocab_size=9, num_labels=4, cross_attention_backend='auto',
            grouped_cross_attention_min_pairs=200))
        model = GPSNet(config).cuda().eval()
        reference = copy.deepcopy(model)
        reference.cross_attention_backend = 'dense'
        for length in (17, 31):
            coords = torch.randn(1, length, 2, device='cuda')
            genes = torch.randint(0, 8, (1, length), device='cuda')
            valid = torch.ones_like(genes, dtype=torch.bool)
            with torch.inference_mode():
                actual = model(coords, genes, valid)
                expected = reference(coords, genes, valid)
            torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)


if __name__ == '__main__':
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    unittest.main()
