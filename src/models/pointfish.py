"""PyTorch adaptation of the single-scale PointFISH classifier.

Upstream: Henley13/PointFISH @ 4db1d2d7149877cdc2493bae3487c94347a60cf3.
Derived from src/models.py and src/utils_model.py (Arthur Imbert, 2022).
BSD-3-Clause terms and attribution: licenses/PointFISH-BSD-3-Clause.txt.

Each present cell-gene pair is classified independently. Gene IDs route inputs
and outputs; they are not learned features. See docs/pointfish_adapter.md for
the benchmark-specific changes and the upstream GeometricAffine semantics.
"""

from collections import defaultdict

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint


UPSTREAM_REVISION = "4db1d2d7149877cdc2493bae3487c94347a60cf3"


def gather_neighbors(x, indices):
    batch = torch.arange(x.shape[0], device=x.device)[:, None, None]
    return x[batch, indices]


def feature_knn(x, valid, k, query_chunk_size=256):
    """Exact dynamic KNN, including self, with bounded distance-matrix memory.

    Unlike GPSNet's cached cell-wide graph, PointFISH recomputes KNN in each
    layer's input feature space, independently for each cell-gene point cloud.
    """
    if k < 1 or query_chunk_size < 1:
        raise ValueError("k and query_chunk_size must be positive")
    n = x.shape[1]
    if n == 0 or not valid.any(dim=1).all():
        raise ValueError("Each point cloud must contain at least one valid point")
    width = min(k, n)
    neighbors = []
    # Neighborhood selection is discrete. Gradients still flow through gathered
    # features and edge differences, as in the upstream top-k implementation.
    with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
        values = x.detach().float() if x.dtype != torch.float64 else x.detach()
        norm = values.square().sum(-1)
        for start in range(0, n, query_chunk_size):
            query = values[:, start:start + query_chunk_size]
            distance = norm[:, start:start + query_chunk_size, None] + norm[:, None, :]
            distance = (distance - 2 * query @ values.transpose(1, 2)).clamp_min_(0)
            distance.masked_fill_(~valid[:, None, :], float("inf"))
            neighbors.append(distance.topk(width, dim=-1, largest=False, sorted=True).indices)
        indices = torch.cat(neighbors, dim=1)
        neighbor_valid = gather_neighbors(valid.unsqueeze(-1), indices).squeeze(-1)
        neighbor_valid &= valid.unsqueeze(-1)
    return indices, neighbor_valid


class PointFISHGeometricAffine(nn.Module):
    """Preserve upstream arithmetic, including its scalar projection/broadcast.

    Upstream passes neighbor-minus-center edges into GeometricAffine, which
    subtracts centers again. Its scale uses max squared deviations followed by
    population standard deviation across channels, and its learned projection
    is a dot product with a (1,C) vector, broadcast after adding a (1,C) bias.
    These are intentionally NOT replaced by the usual PointMLP affine formula.
    """

    def __init__(self, channels, k, query_chunk_size=256):
        super().__init__()
        self.k, self.query_chunk_size = k, query_chunk_size
        self.scale = nn.Parameter(torch.ones(1, channels))
        self.bias = nn.Parameter(torch.zeros(1, channels))

    def forward(self, x, valid):
        indices, neighbors_valid = feature_knn(x, valid, self.k, self.query_chunk_size)
        with torch.autocast(device_type=x.device.type, enabled=False):
            values = x.double() if x.dtype == torch.float64 else x.float()
            edges = gather_neighbors(values, indices) - values.unsqueeze(2)
            deviations = edges - values.unsqueeze(2)
            squared = deviations.square().masked_fill(~neighbors_valid.unsqueeze(-1), -torch.inf)
            maximum = squared.amax(dim=(1, 2), keepdim=True)
            lengths = valid.sum(dim=1).to(values.dtype)
            effective_k = lengths.clamp(max=self.k)
            maximum = maximum / (lengths * effective_k * x.shape[-1])[:, None, None, None]
            sigma = maximum.std(dim=-1, correction=0, keepdim=True) + 1e-7
            projected = (deviations / sigma) @ self.scale.to(values.dtype).t()
            transformed = projected + self.bias.to(values.dtype)
            transformed = transformed.masked_fill(~neighbors_valid.unsqueeze(-1), -torch.inf)
            transformed = transformed.amax(dim=2)
            transformed = transformed.masked_fill(~valid.unsqueeze(-1), 0)
        return transformed.to(x.dtype)


class PointFISHAttention(nn.Module):
    """Upstream vector attention: per-head, per-channel neighbor weights."""

    def __init__(self, in_features, units=16, heads=3, k=20, query_chunk_size=256):
        super().__init__()
        self.units, self.heads = units, heads
        self.k, self.query_chunk_size = k, query_chunk_size
        latent = units // 2
        self.position = nn.Sequential(
            nn.Linear(in_features, latent, bias=False), nn.ReLU(),
            nn.Linear(latent, units, bias=False),
        )
        self.linear_in = nn.Linear(in_features, units, bias=False)
        self.query = nn.Linear(units, heads * units, bias=False)
        self.key = nn.Linear(units, heads * units, bias=False)
        self.value = nn.Linear(units, heads * units, bias=False)
        self.attention_mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(units, latent, bias=False), nn.ReLU(),
                          nn.Linear(latent, units, bias=False))
            for _ in range(heads)
        ])
        self.linear_out = nn.Linear(heads * units, units, bias=False)
        # Keras LayerNormalization's default epsilon is 1e-3.
        self.norm = nn.LayerNorm(units, eps=1e-3)

    def forward(self, inputs, valid):
        indices, neighbor_valid = feature_knn(inputs, valid, self.k, self.query_chunk_size)
        edges = gather_neighbors(inputs, indices) - inputs.unsqueeze(2)
        position = self.position(edges).repeat(1, 1, 1, self.heads)
        x = self.linear_in(inputs)
        relation = self.query(x).unsqueeze(2) - gather_neighbors(self.key(x), indices)
        head_inputs = (relation + position).split(self.units, dim=-1)
        logits = torch.cat([layer(values) for layer, values in zip(self.attention_mlps, head_inputs)], dim=-1)
        logits = logits.masked_fill(~neighbor_valid.unsqueeze(-1), -torch.inf)
        # Padded query rows have no valid neighbors. Avoid softmax(all -inf).
        logits = logits.masked_fill(~valid[:, :, None, None], 0)
        attention = logits.float().softmax(dim=2).to(logits.dtype) if logits.dtype != torch.float64 else logits.softmax(dim=2)
        attention = attention.masked_fill(~neighbor_valid.unsqueeze(-1), 0)
        values = gather_neighbors(self.value(x), indices) + position
        aggregate = (values * attention).sum(dim=2)
        result = self.norm(self.linear_out(aggregate) + x)
        return result.masked_fill(~valid.unsqueeze(-1), 0)


def normalized_mlp(widths, dropout=0.0):
    layers = []
    for before, after in zip(widths, widths[1:]):
        layers += [nn.Linear(before, after, bias=False), nn.LayerNorm(after, eps=1e-3), nn.ReLU()]
        if dropout:
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class PointFISHClassifier(nn.Module):
    """Single-cloud PointFISH backbone with a multilabel logit head."""

    def __init__(self, config):
        super().__init__()
        dimensions = int(getattr(config, "input_dimensions", 2))
        k = int(getattr(config, "pointfish_k", 20))
        heads = int(getattr(config, "pointfish_heads", 3))
        chunk = int(getattr(config, "knn_query_chunk_size", 256))
        self.normalize_cloud = bool(getattr(config, "normalize_gene_cloud", False))
        self.input_affine = (
            PointFISHGeometricAffine(dimensions, k, chunk)
            if getattr(config, "inputs_alignment", True) else None
        )
        self.blocks = nn.ModuleList([
            PointFISHAttention(dimensions if i == 0 else 16, 16, heads, k, chunk)
            for i in range(4)
        ])
        self.feature_affine = (
            PointFISHGeometricAffine(16, k, chunk)
            if getattr(config, "features_alignment", False) else None
        )
        pre = list(getattr(config, "filters_pre", [128, 256, 512, 1024]))
        post = list(getattr(config, "filters_post", [512, 256]))
        self.auxiliary_dimensions = int(getattr(config, "auxiliary_dimensions", 0))
        if self.auxiliary_dimensions < 0:
            raise ValueError("auxiliary_dimensions must be nonnegative")
        self.auxiliary_encoder = (
            normalized_mlp([self.auxiliary_dimensions, 16, 16])
            if self.auxiliary_dimensions else None
        )
        self.pre_pool = normalized_mlp([32 if self.auxiliary_dimensions else 16] + pre)
        self.post_pool = normalized_mlp([pre[-1]] + post, float(getattr(config, "dropout", 0.1)))
        self.head = nn.Linear(post[-1], config.num_labels)
        self.input_dimensions = dimensions
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        # Match Keras Dense/Conv Glorot initialization, not PyTorch defaults.
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, coords, valid, auxiliary_features=None):
        if self.auxiliary_dimensions:
            if auxiliary_features is None or auxiliary_features.shape != (*coords.shape[:2], self.auxiliary_dimensions):
                raise ValueError("PointFISH auxiliary features are missing or have an incorrect shape")
        elif auxiliary_features is not None:
            raise ValueError("Set auxiliary_dimensions before providing auxiliary features")
        if coords.shape[-1] != self.input_dimensions:
            raise ValueError("Coordinate dimension does not match PointFISH configuration")
        x = coords.masked_fill(~valid.unsqueeze(-1), 0)
        if self.normalize_cloud:
            mean = x.sum(dim=1, keepdim=True) / valid.sum(dim=1)[:, None, None]
            x = (x - mean).masked_fill(~valid.unsqueeze(-1), 0)
            radius = x.norm(dim=-1).amax(dim=1, keepdim=True).unsqueeze(-1)
            x = x / radius.clamp_min(1e-7)
        if self.input_affine is not None:
            x = self.input_affine(x, valid)
        for block in self.blocks:
            x = block(x, valid)
        if self.feature_affine is not None:
            x = self.feature_affine(x, valid)
        if self.auxiliary_encoder is not None:
            extra = auxiliary_features.masked_fill(~valid.unsqueeze(-1), 0)
            x = torch.cat([x, self.auxiliary_encoder(extra)], dim=-1)
        x = self.pre_pool(x).masked_fill(~valid.unsqueeze(-1), -torch.inf)
        pooled = x.amax(dim=1)
        return self.head(self.post_pool(pooled))


class PointFISH(nn.Module):
    """GPSNet-compatible routing of independent cell-gene PointFISH predictions."""

    def __init__(self, config):
        super().__init__()
        self.gene_vocab_size = int(config.gene_vocab_size)
        self.num_labels = int(config.num_labels)
        self.classifier = PointFISHClassifier(config)
        self.group_batch_size = int(getattr(config, "gene_cloud_batch_size", 64))
        self.max_padded_points = int(getattr(config, "max_padded_points", 16384))
        if self.group_batch_size < 1 or self.max_padded_points < 1:
            raise ValueError("Cloud batching limits must be positive")
        self.gradient_checkpointing = bool(getattr(config, "gradient_checkpointing", False))

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True

    def forward(
        self, rna_coords, rna_genes, attention_mask, knn_indices=None,
        return_shown_gene_mask=False, rna_auxiliary_features=None,
    ):
        # The cached GPSNet graph is cell-wide and excludes self. PointFISH
        # requires a separate dynamic, self-inclusive graph within each gene.
        del knn_indices
        valid = attention_mask.bool()
        batch_size = rna_genes.shape[0]
        genes = rna_genes[valid]
        if genes.numel() == 0:
            raise ValueError("The batch contains no RNA molecules")
        if ((genes < 0) | (genes >= self.gene_vocab_size)).any():
            raise ValueError("A valid RNA molecule has an out-of-vocabulary gene ID")
        batch = torch.arange(batch_size, device=genes.device)[:, None].expand_as(rna_genes)[valid]
        keys = batch * self.gene_vocab_size + genes
        order = keys.argsort(stable=True)
        coords = rna_coords[valid][order]
        extra = None if rna_auxiliary_features is None else rna_auxiliary_features[valid][order]
        unique, counts = torch.unique_consecutive(keys[order], return_counts=True)
        lengths = counts.cpu().tolist()
        starts = counts.cumsum(0).sub(counts).cpu().tolist()
        buckets = defaultdict(list)
        for index, length in enumerate(lengths):
            buckets[(length - 1).bit_length()].append(index)
        all_logits, all_keys = [], []
        for power, members in sorted(buckets.items()):
            per_batch = min(self.group_batch_size, max(1, self.max_padded_points // (1 << power)))
            for offset in range(0, len(members), per_batch):
                selected = members[offset:offset + per_batch]
                clouds = [coords[starts[i]:starts[i] + lengths[i]] for i in selected]
                padded = pad_sequence(clouds, batch_first=True)
                cloud_lengths = torch.tensor([lengths[i] for i in selected], device=coords.device)
                cloud_valid = torch.arange(padded.shape[1], device=coords.device)[None] < cloud_lengths[:, None]
                padded_extra = (
                    pad_sequence([extra[starts[i]:starts[i] + lengths[i]] for i in selected], batch_first=True)
                    if extra is not None else None
                )
                if self.gradient_checkpointing and self.training:
                    predictions = checkpoint(self.classifier, padded, cloud_valid, padded_extra, use_reentrant=False)
                else:
                    predictions = self.classifier(padded, cloud_valid, padded_extra)
                all_logits.append(predictions)
                all_keys.append(unique[torch.tensor(selected, device=coords.device)])
        pair_keys = torch.cat(all_keys)
        pair_logits = torch.cat(all_logits)
        output = pair_logits.new_zeros((batch_size * self.gene_vocab_size, self.num_labels))
        output = output.index_copy(0, pair_keys, pair_logits)
        present = torch.zeros(batch_size * self.gene_vocab_size, dtype=torch.bool, device=coords.device)
        present[pair_keys] = True
        output = output.reshape(batch_size, self.gene_vocab_size, self.num_labels)
        present = present.reshape(batch_size, self.gene_vocab_size)
        return (output, present) if return_shown_gene_mask else output
