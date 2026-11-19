"""Exact gene-masked cross-attention without a dense gene-by-RNA mask.

Each RNA belongs to at most one query gene. A shared CSR grouping indexes those
RNAs once per model forward. CUDA kernels stream each gene's actual RNAs using
FP32 online softmax; backward requires no atomic accumulation into RNA keys or
values because each belongs to only one query. Projections and weights are
unchanged. CPU, float64 and nonzero attention dropout use the SDPA reference.
"""

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

TRITON_AVAILABLE = triton is not None


def group_rnas_by_gene(genes, gene_count):
    """Group original RNA row indices; out-of-vocabulary IDs are padding.

    This follows the original decoder's gene-ID equality mask exactly. The
    encoder's separate padding mask is not an additional decoder filter.
    """
    if genes.ndim != 2:
        raise ValueError("RNA gene IDs must have shape [batch, length]")
    batch, length = genes.shape
    genes = genes.contiguous()
    valid = (genes >= 0) & (genes < gene_count)
    batch_offset = torch.arange(batch, device=genes.device)[:, None] * gene_count
    buckets = torch.where(valid, genes.long() + batch_offset, batch * gene_count).flatten()
    order = buckets.argsort(stable=True)
    indices = (order % max(length, 1)).to(torch.int32)
    counts = torch.bincount(buckets, minlength=batch * gene_count + 1)[:-1]
    offsets = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
    present = counts > 0
    if genes.is_cuda and triton is not None:
        # Static capacity avoids a GPU-to-CPU synchronization for nonzero().
        # A cell cannot contain more unique genes than its number of RNAs.
        capacity = batch * min(length, gene_count)
        active = torch.full((capacity,), -1, dtype=torch.int32, device=genes.device)
        ranks = present.cumsum(0)
        if capacity:
            _compact_genes[(triton.cdiv(batch * gene_count, 256),)](
                present, ranks, active, N=batch * gene_count, BLOCK=256)
    else:
        active = present.nonzero().flatten().to(torch.int32)
    return (indices, offsets, genes, active), present.reshape(batch, gene_count)


if triton is not None:

    @triton.jit
    def _compact_genes(PRESENT, RANKS, ACTIVE, N: tl.constexpr, BLOCK: tl.constexpr):
        gene = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = gene < N
        present = tl.load(PRESENT + gene, valid, other=0)
        rank = tl.load(RANKS + gene, valid, other=0)
        tl.store(ACTIVE + rank - 1, gene, valid & present)

    @triton.jit
    def _forward(Q, K, V, INDICES, OFFSETS, ACTIVE, O, LSE,
                 QS0: tl.constexpr, QS1: tl.constexpr, QS2: tl.constexpr,
                 KS0: tl.constexpr, KS1: tl.constexpr, KS2: tl.constexpr,
                 VS0: tl.constexpr, VS1: tl.constexpr, VS2: tl.constexpr,
                 H: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                 BLOCK: tl.constexpr, BD: tl.constexpr, SCALE: tl.constexpr):
        group = tl.load(ACTIVE + tl.program_id(0))
        valid_group = group >= 0
        gene, head, batch = group % G, tl.program_id(1), group // G
        d = tl.arange(0, BD)
        q = tl.load(Q + batch * QS0 + head * QS1 + gene * QS2 + d, valid_group & (d < D), other=0).to(tl.float32)
        begin = tl.load(OFFSETS + group, valid_group, other=0)
        end = tl.load(OFFSETS + group + 1, valid_group, other=0)
        maximum = tl.full((), -float('inf'), tl.float32)
        denominator = tl.full((), 0., tl.float32)
        accumulator = tl.full((BD,), 0., tl.float32)
        for start in range(begin, end, BLOCK):
            edge = start + tl.arange(0, BLOCK)
            active = edge < end
            row = tl.load(INDICES + edge, active, other=0)
            keys = tl.load(K + batch * KS0 + head * KS1 + row[:, None] * KS2 + d[None, :],
                           active[:, None] & (d[None, :] < D), other=0).to(tl.float32)
            scores = tl.sum(keys * q[None, :], 1) * SCALE
            scores = tl.where(active, scores, -float('inf'))
            next_maximum = tl.maximum(maximum, tl.max(scores, 0))
            correction = tl.exp(maximum - next_maximum)
            weights = tl.exp(scores - next_maximum)
            values = tl.load(V + batch * VS0 + head * VS1 + row[:, None] * VS2 + d[None, :],
                             active[:, None] & (d[None, :] < D), other=0).to(tl.float32)
            accumulator = accumulator * correction + tl.sum(weights[:, None] * values, 0)
            denominator = denominator * correction + tl.sum(weights, 0)
            maximum = next_maximum
        base = (batch * H + head) * G + gene
        safe_denominator = tl.where(denominator > 0, denominator, 1.)
        tl.store(O + base * D + d, accumulator / safe_denominator, valid_group & (d < D))
        tl.store(LSE + base, tl.where(denominator > 0, maximum + tl.log(safe_denominator), 0.), valid_group)

    @triton.jit
    def _backward_queries(Q, K, V, INDICES, OFFSETS, ACTIVE, LSE, DO, DQ, DELTA,
                          QS0: tl.constexpr, QS1: tl.constexpr, QS2: tl.constexpr,
                          KS0: tl.constexpr, KS1: tl.constexpr, KS2: tl.constexpr,
                          VS0: tl.constexpr, VS1: tl.constexpr, VS2: tl.constexpr,
                          H: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                          BLOCK: tl.constexpr, BD: tl.constexpr, SCALE: tl.constexpr):
        group = tl.load(ACTIVE + tl.program_id(0))
        valid_group = group >= 0
        gene, head, batch = group % G, tl.program_id(1), group // G
        d = tl.arange(0, BD)
        base = (batch * H + head) * G + gene
        q = tl.load(Q + batch * QS0 + head * QS1 + gene * QS2 + d, valid_group & (d < D), other=0).to(tl.float32)
        dout = tl.load(DO + base * D + d, valid_group & (d < D), other=0).to(tl.float32)
        lse = tl.load(LSE + base, valid_group, other=0)
        begin = tl.load(OFFSETS + group, valid_group, other=0)
        end = tl.load(OFFSETS + group + 1, valid_group, other=0)
        correction = tl.full((), 0., tl.float32)
        weighted_key = tl.full((BD,), 0., tl.float32)
        weighted_dp_key = tl.full((BD,), 0., tl.float32)
        for start in range(begin, end, BLOCK):
            edge = start + tl.arange(0, BLOCK)
            active = edge < end
            row = tl.load(INDICES + edge, active, other=0)
            keys = tl.load(K + batch * KS0 + head * KS1 + row[:, None] * KS2 + d[None, :],
                           active[:, None] & (d[None, :] < D), other=0).to(tl.float32)
            values = tl.load(V + batch * VS0 + head * VS1 + row[:, None] * VS2 + d[None, :],
                             active[:, None] & (d[None, :] < D), other=0).to(tl.float32)
            scores = tl.sum(keys * q[None, :], 1) * SCALE
            probability = tl.where(active, tl.exp(scores - lse), 0.)
            dp = tl.sum(values * dout[None, :], 1)
            correction += tl.sum(probability * dp, 0)
            weighted_key += tl.sum(probability[:, None] * keys, 0)
            weighted_dp_key += tl.sum((probability * dp)[:, None] * keys, 0)
        tl.store(DQ + base * D + d, (weighted_dp_key - correction * weighted_key) * SCALE, valid_group & (d < D))
        tl.store(DELTA + base, correction, valid_group)

    @triton.jit
    def _backward_rnas(Q, K, V, GENES, LSE, DELTA, DO, DK, DV,
                      QS0: tl.constexpr, QS1: tl.constexpr, QS2: tl.constexpr,
                      KS0: tl.constexpr, KS1: tl.constexpr, KS2: tl.constexpr,
                      VS0: tl.constexpr, VS1: tl.constexpr, VS2: tl.constexpr,
                      H: tl.constexpr, G: tl.constexpr, L: tl.constexpr, D: tl.constexpr,
                      BLOCK: tl.constexpr, BD: tl.constexpr, SCALE: tl.constexpr):
        block, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        row = block * BLOCK + tl.arange(0, BLOCK)
        d = tl.arange(0, BD)
        gene = tl.load(GENES + batch * L + row, row < L, other=-1)
        active = (row < L) & (gene >= 0) & (gene < G)
        query_base = (batch * H + head) * G + gene
        q = tl.load(Q + batch * QS0 + head * QS1 + gene[:, None] * QS2 + d[None, :],
                    active[:, None] & (d[None, :] < D), other=0).to(tl.float32)
        dout = tl.load(DO + query_base[:, None] * D + d[None, :],
                       active[:, None] & (d[None, :] < D), other=0).to(tl.float32)
        keys = tl.load(K + batch * KS0 + head * KS1 + row[:, None] * KS2 + d[None, :],
                       active[:, None] & (d[None, :] < D), other=0).to(tl.float32)
        values = tl.load(V + batch * VS0 + head * VS1 + row[:, None] * VS2 + d[None, :],
                         active[:, None] & (d[None, :] < D), other=0).to(tl.float32)
        lse = tl.load(LSE + query_base, active, other=0)
        correction = tl.load(DELTA + query_base, active, other=0)
        probability = tl.where(active, tl.exp(tl.sum(keys * q, 1) * SCALE - lse), 0.)
        dp = tl.sum(values * dout, 1)
        ds = probability * (dp - correction) * SCALE
        rna_base = ((batch * H + head) * L + row[:, None]) * D + d[None, :]
        store = (row[:, None] < L) & (d[None, :] < D)
        tl.store(DK + rna_base, ds[:, None] * q, store)
        tl.store(DV + rna_base, probability[:, None] * dout, store)


class _GeneCrossAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, indices, offsets, genes, active):
        batch, heads, gene_count, dim = q.shape
        out = torch.zeros(q.shape, dtype=q.dtype, device=q.device)
        lse = torch.zeros((batch, heads, gene_count), dtype=torch.float32, device=q.device)
        options = dict(H=heads, G=gene_count, D=dim, BLOCK=64,
                       BD=triton.next_power_of_2(dim), SCALE=dim ** -0.5, num_warps=4)
        strides = (*q.stride()[:3], *k.stride()[:3], *v.stride()[:3])
        _forward[(active.numel(), heads)](q, k, v, indices, offsets, active, out, lse, *strides, **options)
        ctx.save_for_backward(q, k, v, indices, offsets, genes, active, lse)
        ctx.options = options
        return out

    @staticmethod
    def backward(ctx, grad_output):
        q, k, v, indices, offsets, genes, active, lse = ctx.saved_tensors
        batch, heads, gene_count, _ = q.shape
        length = k.shape[2]
        dq = torch.zeros(q.shape, dtype=q.dtype, device=q.device)
        dk = torch.empty(k.shape, dtype=k.dtype, device=k.device)
        dv = torch.empty(v.shape, dtype=v.dtype, device=v.device)
        delta = torch.zeros_like(lse)
        grad_output = grad_output.contiguous()
        strides = (*q.stride()[:3], *k.stride()[:3], *v.stride()[:3])
        _backward_queries[(active.numel(), heads)](
            q, k, v, indices, offsets, active, lse, grad_output, dq, delta, *strides, **ctx.options)
        options = dict(ctx.options, L=length, BLOCK=32)
        _backward_rnas[(triton.cdiv(length, 32), heads, batch)](
            q, k, v, genes, lse, delta, grad_output, dk, dv, *strides, **options)
        return dq, dk, dv, None, None, None, None


def gene_cross_attention(q, k, v, groups, dropout_p=0.):
    """Attend to all and only the RNAs matching each query's gene index."""
    if q.ndim != 4 or k.shape != v.shape or q.shape[:2] != k.shape[:2] or q.shape[-1] != k.shape[-1]:
        raise ValueError("Expected Q [B,H,G,D] and matching K,V [B,H,L,D]")
    indices, offsets, genes, active = groups
    if genes.shape != (q.shape[0], k.shape[2]):
        raise ValueError("Gene IDs must match the RNA key/value dimensions")
    if q.shape[2] == 0 or k.shape[2] == 0:
        return q * 0 + (k.sum() + v.sum()) * 0
    use_triton = (q.is_cuda and triton is not None and dropout_p == 0
                  and q.dtype == k.dtype == v.dtype
                  and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
                  and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1)
    if use_triton:
        return _GeneCrossAttention.apply(q, k, v, indices, offsets, genes, active)
    mask = torch.arange(q.shape[2], device=q.device)[None, :, None] == genes[:, None, :]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None], dropout_p=dropout_p)
