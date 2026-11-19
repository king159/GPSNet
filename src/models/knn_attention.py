"""Exact attention over explicit, unique neighbor indices, without an L x L mask.

CUDA uses fused Triton gather/reduce kernels. Forward stores only its output
and one log-normalizer per query/head; backward recomputes edge probabilities.
The inputs are [B,H,L,D] and neighbors are [B,L,K], with -1 for absent edges.
Neighbor indices must be unique within each row (as in the cached KNN graph).
"""

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _prepare_neighbors_kernel(N, VALID, OUT,
                                  L: tl.constexpr, NK: tl.constexpr,
                                  TOTAL: tl.constexpr, BLOCK: tl.constexpr):
        edge = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        exists = edge < TOTAL
        idx = tl.load(N + edge, exists, other=-1).to(tl.int32)
        query = edge // NK
        batch = query // L
        query_valid = tl.load(VALID + query, exists, other=0)
        in_range = exists & (idx >= 0) & (idx < L)
        key_valid = tl.load(VALID + batch * L + idx, in_range, other=0)
        active = in_range & query_valid & key_valid
        tl.store(OUT + edge, tl.where(active, idx, -1), exists)

    @triton.jit
    def _forward(Q, K, V, N, O, LSE,
                 QS0: tl.constexpr, QS1: tl.constexpr, QS2: tl.constexpr,
                 KS0: tl.constexpr, KS1: tl.constexpr, KS2: tl.constexpr,
                 VS0: tl.constexpr, VS1: tl.constexpr, VS2: tl.constexpr,
                 H: tl.constexpr, L: tl.constexpr, D: tl.constexpr, NK: tl.constexpr,
                 BK: tl.constexpr, BD: tl.constexpr, SCALE: tl.constexpr):
        row = tl.program_id(0)
        head = tl.program_id(1)
        batch = tl.program_id(2)
        n = tl.arange(0, BK)
        d = tl.arange(0, BD)
        idx = tl.load(N + (batch * L + row) * NK + n, n < NK, other=-1)
        valid = (n < NK) & (idx >= 0) & (idx < L)
        q = tl.load(Q + batch * QS0 + head * QS1 + row * QS2 + d, d < D, other=0).to(tl.float32)
        keys = tl.load(K + batch * KS0 + head * KS1 + idx[:, None] * KS2 + d[None, :],
                       valid[:, None] & (d[None, :] < D), other=0).to(tl.float32)
        scores = tl.sum(keys * q[None, :], 1) * SCALE
        scores = tl.where(valid, scores, -float('inf'))
        maximum = tl.max(scores, 0)
        maximum = tl.where(maximum == -float('inf'), 0., maximum)
        weights = tl.exp(scores - maximum)
        denominator = tl.sum(weights, 0)
        denominator = tl.where(denominator > 0, denominator, 1.)
        weights = weights / denominator
        values = tl.load(V + batch * VS0 + head * VS1 + idx[:, None] * VS2 + d[None, :],
                         valid[:, None] & (d[None, :] < D), other=0).to(tl.float32)
        out = tl.sum(weights[:, None] * values, 0)
        base = ((batch * H + head) * L + row)
        tl.store(O + base * D + d, out, d < D)
        tl.store(LSE + base, maximum + tl.log(denominator))

    @triton.jit
    def _backward_q(Q, K, V, N, LSE, DO, DQ, DELTA,
                  QS0: tl.constexpr, QS1: tl.constexpr, QS2: tl.constexpr,
                  KS0: tl.constexpr, KS1: tl.constexpr, KS2: tl.constexpr,
                  VS0: tl.constexpr, VS1: tl.constexpr, VS2: tl.constexpr,
                  H: tl.constexpr, L: tl.constexpr, D: tl.constexpr, NK: tl.constexpr,
                  BK: tl.constexpr, BD: tl.constexpr, SCALE: tl.constexpr):
        row = tl.program_id(0)
        head = tl.program_id(1)
        batch = tl.program_id(2)
        n = tl.arange(0, BK)
        d = tl.arange(0, BD)
        idx = tl.load(N + (batch * L + row) * NK + n, n < NK, other=-1)
        valid = (n < NK) & (idx >= 0) & (idx < L)
        q = tl.load(Q + batch * QS0 + head * QS1 + row * QS2 + d, d < D, other=0).to(tl.float32)
        keys = tl.load(K + batch * KS0 + head * KS1 + idx[:, None] * KS2 + d[None, :],
                       valid[:, None] & (d[None, :] < D), other=0).to(tl.float32)
        values = tl.load(V + batch * VS0 + head * VS1 + idx[:, None] * VS2 + d[None, :],
                         valid[:, None] & (d[None, :] < D), other=0).to(tl.float32)
        base = (batch * H + head) * L + row
        dout = tl.load(DO + base * D + d, d < D, other=0).to(tl.float32)
        lse = tl.load(LSE + base)
        scores = tl.sum(keys * q[None, :], 1) * SCALE
        p = tl.where(valid, tl.exp(scores - lse), 0.)
        dp = tl.sum(values * dout[None, :], 1)
        # Compute the softmax correction from probabilities, avoiding the
        # additional error of a BF16-rounded saved attention output.
        correction = tl.sum(p * dp, 0)
        ds = p * (dp - correction) * SCALE
        dq = tl.sum(ds[:, None] * keys, 0)
        tl.store(DQ + base * D + d, dq, d < D)
        tl.store(DELTA + base, correction)

    @triton.jit
    def _backward_kv(Q, K, V, SOURCES, OFFSETS, LSE, DELTA, DO, DK, DV,
                     QS0: tl.constexpr, QS1: tl.constexpr, QS2: tl.constexpr,
                     KS0: tl.constexpr, KS1: tl.constexpr, KS2: tl.constexpr,
                     VS0: tl.constexpr, VS1: tl.constexpr, VS2: tl.constexpr,
                     H: tl.constexpr, L: tl.constexpr, D: tl.constexpr,
                     BK: tl.constexpr, BD: tl.constexpr, SCALE: tl.constexpr):
        row = tl.program_id(0)
        head = tl.program_id(1)
        batch = tl.program_id(2)
        d = tl.arange(0, BD)
        key = tl.load(K + batch * KS0 + head * KS1 + row * KS2 + d, d < D, other=0).to(tl.float32)
        value = tl.load(V + batch * VS0 + head * VS1 + row * VS2 + d, d < D, other=0).to(tl.float32)
        start = tl.load(OFFSETS + batch * L + row)
        end = tl.load(OFFSETS + batch * L + row + 1)
        grad_k = tl.full((BD,), 0, tl.float32)
        grad_v = tl.full((BD,), 0, tl.float32)
        for block in range(start, end, BK):
            edge = block + tl.arange(0, BK)
            active = edge < end
            query = tl.load(SOURCES + edge, active, other=0)
            q = tl.load(Q + batch * QS0 + head * QS1 + query[:, None] * QS2 + d[None, :],
                        active[:, None] & (d[None, :] < D), other=0).to(tl.float32)
            base = (batch * H + head) * L + query
            dout = tl.load(DO + base[:, None] * D + d[None, :],
                           active[:, None] & (d[None, :] < D), other=0).to(tl.float32)
            lse = tl.load(LSE + base, active, other=0)
            delta = tl.load(DELTA + base, active, other=0)
            score = tl.sum(q * key[None, :], 1) * SCALE
            p = tl.where(active, tl.exp(score - lse), 0.)
            dp = tl.sum(dout * value[None, :], 1)
            ds = p * (dp - delta) * SCALE
            grad_k += tl.sum(ds[:, None] * q, 0)
            grad_v += tl.sum(p[:, None] * dout, 0)
        base = ((batch * H + head) * L + row) * D + d
        tl.store(DK + base, grad_k, d < D)
        tl.store(DV + base, grad_v, d < D)


class _KNNFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, neighbors, reverse_sources, reverse_offsets):
        batch, heads, length, dim = q.shape
        nk = neighbors.shape[-1]
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        lse = torch.empty((batch, heads, length), dtype=torch.float32, device=q.device)
        options = dict(H=heads, L=length, D=dim, NK=nk,
                       BK=triton.next_power_of_2(max(nk, 1)), BD=triton.next_power_of_2(dim),
                       SCALE=dim ** -0.5, num_warps=4)
        strides = (*q.stride()[:3], *k.stride()[:3], *v.stride()[:3])
        _forward[(length, heads, batch)](q, k, v, neighbors, out, lse, *strides, **options)
        ctx.save_for_backward(q, k, v, neighbors, lse, reverse_sources, reverse_offsets)
        ctx.options = options
        return out

    @staticmethod
    def backward(ctx, grad_output):
        q, k, v, neighbors, lse, reverse_sources, reverse_offsets = ctx.saved_tensors
        dq = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        dk = torch.empty(k.shape, dtype=k.dtype, device=k.device)
        dv = torch.empty(v.shape, dtype=v.dtype, device=v.device)
        batch, heads, length, _ = q.shape
        strides = (*q.stride()[:3], *k.stride()[:3], *v.stride()[:3])
        delta = torch.empty_like(lse)
        grad_output = grad_output.contiguous()
        _backward_q[(length, heads, batch)](
            q, k, v, neighbors, lse, grad_output, dq, delta, *strides, **ctx.options)
        options = dict(ctx.options)
        options.pop('NK')
        options['BK'] = 128
        _backward_kv[(length, heads, batch)](
            q, k, v, reverse_sources, reverse_offsets, lse, delta, grad_output,
            dk, dv, *strides, **options)
        return dq, dk, dv, None, None, None


def prepare_neighbors(neighbors, valid):
    """Apply both query and key padding using only B*L*K storage."""
    batch, length, width = neighbors.shape
    if valid.shape != (batch, length):
        raise ValueError('Padding mask must match the KNN batch and sequence dimensions')
    if neighbors.is_cuda and triton is not None:
        # A complete cached graph needs no second resident copy. Validate before
        # aliasing, and never modify the caller's graph (including padded batches).
        if (neighbors.dtype == torch.int32 and neighbors.is_contiguous()
                and neighbors.numel() and bool(valid.all())):
            low, high = torch.aminmax(neighbors)
            if int(low) >= -1 and int(high) < length:
                return neighbors
        source = neighbors.contiguous()
        out = torch.empty(neighbors.shape, dtype=torch.int32, device=neighbors.device)
        if neighbors.numel():
            _prepare_neighbors_kernel[(triton.cdiv(neighbors.numel(), 256),)](
                source, valid.contiguous(), out, L=length, NK=width,
                TOTAL=neighbors.numel(), BLOCK=256)
        return out
    indices = neighbors.to(torch.int32)
    in_range = (indices >= 0) & (indices < length)
    key_valid = valid.gather(1, indices.clamp(0, max(length - 1, 0)).long().reshape(batch, -1))
    active = in_range & key_valid.reshape(batch, length, width) & valid[:, :, None]
    return indices.masked_fill(~active, -1).contiguous()


def reverse_neighbors(neighbors):
    """CSR incoming edges, built once per graph and shared by encoder layers.

    Invalid edges sort into an unused final bucket. All buffers are O(B*L*K).
    This avoids contended scatter atomics when accumulating key/value gradients.
    """
    batch, length, width = neighbors.shape
    if width == 0:
        return (neighbors.new_empty(0),
                torch.zeros(batch * length + 1, dtype=torch.int64, device=neighbors.device))
    offset = torch.arange(batch, device=neighbors.device)[:, None, None] * length
    destinations = torch.where(neighbors >= 0, neighbors.long() + offset, batch * length).flatten()
    order = destinations.argsort(stable=True)
    sources = ((order // width) % length).to(torch.int32)
    counts = torch.bincount(destinations, minlength=batch * length + 1)
    offsets = torch.cat([counts.new_zeros(1), counts[:-1].cumsum(0)])
    return sources, offsets


def _gather_attention(q, k, v, neighbors, dropout_p=0., chunk_size=64):
    """Differentiable CPU/float64/dropout fallback; never forms an L x L mask."""
    batch, heads, length, dim = q.shape
    outputs = []
    for start in range(0, length, chunk_size):
        indices = neighbors[:, start:start + chunk_size]
        width = indices.shape[1]
        active = (indices >= 0) & (indices < length)
        safe = indices.clamp(0, length - 1).long()
        b = torch.arange(batch, device=q.device)[:, None, None, None]
        h = torch.arange(heads, device=q.device)[None, :, None, None]
        keys = k[b, h, safe[:, None]]
        values = v[b, h, safe[:, None]]
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        scores = (q[:, :, start:start + width, None].to(dtype) * keys.to(dtype)).sum(-1) * dim ** -0.5
        scores = scores.masked_fill(~active[:, None], -torch.inf)
        has_keys = active.any(-1)[:, None, :, None]
        scores = torch.where(has_keys, scores, 0.)
        weights = scores.softmax(-1).masked_fill(~active[:, None], 0.)
        weights = F.dropout(weights, p=dropout_p, training=dropout_p > 0)
        outputs.append((weights[..., None] * values.to(dtype)).sum(-2).to(q.dtype))
    return torch.cat(outputs, dim=2)


def knn_attention(q, k, v, neighbors, dropout_p=0., reverse_graph=None):
    """Scaled dot-product attention restricted to the supplied KNN edges.

    CUDA BF16/FP16/FP32 with zero attention dropout uses fused Triton kernels;
    no dense mask or B*H*L*K*D gathered activation is materialized. Gradients
    reduce incoming edges in FP32 using a shared reverse adjacency. Other cases
    use a chunked differentiable gather implementation.
    """
    if q.shape != k.shape or q.shape != v.shape or q.ndim != 4:
        raise ValueError('Q, K and V must have matching [B,H,L,D] shapes')
    if neighbors.shape[:2] != (q.shape[0], q.shape[2]):
        raise ValueError('Neighbors must have shape [B,L,K]')
    if neighbors.shape[-1] == 0:
        return (q + k + v) * 0
    use_triton = (q.is_cuda and triton is not None and dropout_p == 0
                  and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
                  and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1)
    if use_triton:
        if reverse_graph is None:
            needs_grad = torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v))
            reverse_graph = reverse_neighbors(neighbors) if needs_grad else (None, None)
        return _KNNFunction.apply(q, k, v, neighbors.contiguous(), *reverse_graph)
    return _gather_attention(q, k, v, neighbors, dropout_p)
