from typing import Optional

import torch
import torch.nn as nn

from .gpsnet import GPSNetDecoderLayer, GPSNetEncoderBlock


class GPSNetSparseAblation(nn.Module):
    """
    GPSNet variant with configurable encoder attention sparsity.

    attention_mode options:
      - "gene_aware": same-gene or gene-group neighborhood
      - "topk_similarity": top-k by learned content similarity
      - "radius": fixed radius in 2D coordinate space
      - "window": windowed attention on 2D grid
      - "knn": use provided knn_indices (fallback)
      - "full": full attention (fallback)
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_heads = config.num_heads
        self.hidden_size = config.hidden_size
        self.depth = config.depth
        self.decoder_depth = getattr(config, "decoder_depth", 2)
        self.mlp_ratio = getattr(config, "mlp_ratio", 4.0)
        self.gene_vocab_size = config.gene_vocab_size
        self.num_labels = config.num_labels

        self.attention_mode = getattr(config, "attention_mode", "gene_aware")

        self.sim_topk = int(getattr(config, "sim_topk", 32))
        self.radius = float(getattr(config, "radius", 1.0))
        self.window_size = float(getattr(config, "window_size", 1.0))
        self.window_shift = float(getattr(config, "window_shift", 0.0))

        gene_group_ids = getattr(config, "gene_group_ids", None)
        if gene_group_ids is not None:
            if len(gene_group_ids) != self.gene_vocab_size:
                raise ValueError("gene_group_ids must have length gene_vocab_size")
            self.gene_group_ids = torch.tensor(gene_group_ids, dtype=torch.long)
        else:
            self.gene_group_ids = None

        self.encoder_blocks = nn.ModuleList([GPSNetEncoderBlock(config, layer_idx=i) for i in range(self.depth)])
        self.decoder_blocks = nn.ModuleList(
            [GPSNetDecoderLayer(config, layer_idx=i) for i in range(self.decoder_depth)]
        )

        self.rna_coordinate_encoder = nn.Sequential(
            nn.Linear(2, self.hidden_size // 2), nn.ReLU(), nn.Linear(self.hidden_size // 2, self.hidden_size)
        )
        # +1 for padding
        self.rna_gene_encoder = nn.Embedding(self.gene_vocab_size + 1, self.hidden_size)
        self.gene_queries = nn.Embedding(self.gene_vocab_size, self.hidden_size)
        self.sim_proj = None
        if self.attention_mode == "topk_similarity":
            self.sim_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

        self.classification_head = nn.Sequential(
            nn.Linear(self.hidden_size, 2 * self.hidden_size),
            nn.GELU(approximate="tanh"),
            nn.Linear(2 * self.hidden_size, self.num_labels),
        )
        self.gradient_checkpointing = False

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

    def _base_attention_mask(self, attention_mask: torch.Tensor) -> torch.Tensor:
        return attention_mask.unsqueeze(1) & attention_mask.unsqueeze(2)

    def _gene_aware_mask(self, rna_genes: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        pad_id = self.gene_vocab_size
        gene_ids = rna_genes.clone()
        gene_ids = torch.where(gene_ids == pad_id, torch.full_like(gene_ids, -1), gene_ids)

        if self.gene_group_ids is not None:
            gene_ids_clamped = torch.clamp(gene_ids, min=0, max=self.gene_vocab_size - 1)
            group_ids = self.gene_group_ids.to(gene_ids.device)[gene_ids_clamped]
            group_ids = torch.where(gene_ids < 0, torch.full_like(group_ids, -1), group_ids)
            ids = group_ids
        else:
            ids = gene_ids

        same_group = ids.unsqueeze(2) == ids.unsqueeze(1)
        return same_group & self._base_attention_mask(attention_mask)

    def _topk_similarity_mask(self, rna_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        base_mask = self._base_attention_mask(attention_mask)
        batch_size, seq_len, _ = rna_embeddings.shape
        k = min(self.sim_topk, seq_len)

        proj = self.sim_proj(rna_embeddings)
        scale = float(self.hidden_size) ** -0.5
        sim = torch.matmul(proj, proj.transpose(1, 2)) * scale
        sim = sim.masked_fill(~base_mask, torch.finfo(sim.dtype).min)

        topk_idx = torch.topk(sim, k=k, dim=-1).indices
        sparse_mask = torch.zeros((batch_size, seq_len, seq_len), device=sim.device, dtype=torch.bool)
        sparse_mask.scatter_(2, topk_idx, True)
        return sparse_mask & base_mask

    def _radius_mask(self, rna_coords: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        base_mask = self._base_attention_mask(attention_mask)
        dist = torch.cdist(rna_coords, rna_coords, p=2)
        radius_mask = dist <= self.radius
        return radius_mask & base_mask

    def _window_mask(self, rna_coords: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.window_size <= 0:
            raise ValueError("window_size must be > 0")

        mask = attention_mask.bool()
        coords = rna_coords

        inf = torch.tensor(float("inf"), device=coords.device)
        coords_for_min = torch.where(mask.unsqueeze(-1), coords, inf)

        min_xy = coords_for_min.amin(dim=1)
        min_xy = torch.where(torch.isinf(min_xy), torch.zeros_like(min_xy), min_xy)

        shifted = coords - min_xy.unsqueeze(1) + self.window_shift
        grid = torch.floor(shifted / self.window_size).long()
        grid = torch.where(mask.unsqueeze(-1), grid, torch.full_like(grid, -1))

        window_id = grid[..., 0] * 100000 + grid[..., 1]
        same_window = window_id.unsqueeze(2) == window_id.unsqueeze(1)
        return same_window & self._base_attention_mask(attention_mask)

    def _knn_mask(self, knn_indices: Optional[torch.Tensor], attention_mask: torch.Tensor) -> torch.Tensor:
        base_mask = self._base_attention_mask(attention_mask)
        if knn_indices is None:
            return base_mask
        batch_size, seq_len, k = knn_indices.shape
        sparse_attention_mask = torch.zeros(
            (batch_size, seq_len, seq_len), device=knn_indices.device, dtype=torch.bool
        )
        batch_indices = torch.arange(batch_size, device=knn_indices.device).view(-1, 1, 1).expand(-1, seq_len, k)
        src_indices = torch.arange(seq_len, device=knn_indices.device).view(1, -1, 1).expand(batch_size, -1, k)
        valid_mask = knn_indices != -1
        valid_batch_indices = batch_indices[valid_mask]
        valid_src_indices = src_indices[valid_mask]
        valid_knn_indices = knn_indices[valid_mask]
        sparse_attention_mask[valid_batch_indices, valid_src_indices, valid_knn_indices] = True
        return sparse_attention_mask & base_mask

    def _build_encoder_attention_mask(
        self,
        rna_coords: torch.Tensor,
        rna_genes: torch.Tensor,
        attention_mask: torch.Tensor,
        knn_indices: Optional[torch.Tensor],
        rna_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        mode = self.attention_mode
        if mode == "gene_aware":
            return self._gene_aware_mask(rna_genes, attention_mask)
        if mode == "topk_similarity":
            return self._topk_similarity_mask(rna_embeddings, attention_mask)
        if mode == "radius":
            return self._radius_mask(rna_coords, attention_mask)
        if mode == "window":
            return self._window_mask(rna_coords, attention_mask)
        if mode == "knn":
            return self._knn_mask(knn_indices, attention_mask)
        if mode == "full":
            return self._base_attention_mask(attention_mask)
        raise ValueError(f"Unknown attention_mode: {mode}")

    def forward(self, rna_coords, rna_genes, attention_mask, knn_indices=None, return_shown_gene_mask: bool = False):
        rna_embeddings = self.rna_coordinate_encoder(rna_coords) + self.rna_gene_encoder(rna_genes)
        sim_embeddings = None
        if self.attention_mode == "topk_similarity":
            sim_embeddings = self.sim_proj(rna_embeddings)
            rna_embeddings = rna_embeddings + sim_embeddings

        mask_embeddings = sim_embeddings if sim_embeddings is not None else rna_embeddings
        encoder_attention_mask = self._build_encoder_attention_mask(
            rna_coords=rna_coords,
            rna_genes=rna_genes,
            attention_mask=attention_mask,
            knn_indices=knn_indices,
            rna_embeddings=mask_embeddings,
        )

        encoder_output = rna_embeddings
        for block in self.encoder_blocks:
            if self.gradient_checkpointing and self.training:
                encoder_output = torch.utils.checkpoint.checkpoint(
                    block, encoder_output, attention_mask=encoder_attention_mask, use_reentrant=False
                )
            else:
                encoder_output = block(encoder_output, attention_mask=encoder_attention_mask)

        batch_size = rna_embeddings.shape[0]
        gene_query_embeddings = self.gene_queries.weight.unsqueeze(0).expand(batch_size, -1, -1)

        gene_query_indices = torch.arange(self.gene_vocab_size, device=rna_embeddings.device).unsqueeze(0).unsqueeze(2)
        cross_attention_mask = gene_query_indices == rna_genes.unsqueeze(1)
        cross_attention_mask = cross_attention_mask.unsqueeze(1)
        gene_attention_mask = cross_attention_mask.sum(dim=-1) > 0

        decoder_output = gene_query_embeddings
        for block in self.decoder_blocks:
            if self.gradient_checkpointing and self.training:
                decoder_output = torch.utils.checkpoint.checkpoint(
                    block,
                    decoder_output,
                    encoder_hidden_states=encoder_output,
                    attention_mask=gene_attention_mask,
                    cross_attention_mask=cross_attention_mask,
                    use_reentrant=False,
                )
            else:
                decoder_output = block(
                    decoder_output,
                    encoder_hidden_states=encoder_output,
                    attention_mask=gene_attention_mask,
                    cross_attention_mask=cross_attention_mask,
                )

        logits = self.classification_head(decoder_output)
        if return_shown_gene_mask:
            return logits, gene_attention_mask.squeeze(1)
        return logits
