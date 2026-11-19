from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from src.models.knn_attention import knn_attention, prepare_neighbors, reverse_neighbors
from src.models.gene_cross_attention import TRITON_AVAILABLE, gene_cross_attention, group_rnas_by_gene


class GPSNetRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class GPSNetMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = getattr(
            config,
            "intermediate_size",
            int(config.hidden_size * getattr(config, "mlp_ratio", 4.0)),
        )
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = nn.GELU(approximate="tanh")

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


class GPSNetAttention(nn.Module):
    """
    multi-head self-attention module using F.scaled_dot_product_attention.
    """

    def __init__(self, config, layer_idx: int = 0):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.hidden_size // self.num_heads

        if self.hidden_size % self.num_heads != 0:
            raise ValueError(f"hidden_size {self.hidden_size} must be divisible by num_heads {self.num_heads}")

        self.attention_dropout = getattr(config, "attention_dropout", 0.0)

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                knn_indices: Optional[torch.Tensor] = None, knn_reverse=None) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        query_valid = None
        # Prepare attention mask for F.scaled_dot_product_attention
        # F.sdpa expects mask to be True for positions that should attend
        if attention_mask is not None:
            if attention_mask.dim() == 2:  # (B, N)
                query_valid = attention_mask.bool()
                # Full attention needs only key padding, not a quadratic mask.
                # Avoid passing an all-True mask so SDPA may use FlashAttention.
                attention_mask = None if bool(query_valid.all()) else query_valid[:, None, None, :]
            elif attention_mask.dim() == 3:  # (B, 1, N)
                attention_mask = attention_mask.bool()
                attention_mask = attention_mask.unsqueeze(1)
            elif attention_mask.dim() == 4:  # (B, 1, 1, N) or (B, H, N, N)
                attention_mask = attention_mask.bool()

        if knn_indices is not None:
            attn_output = knn_attention(
                query_states, key_states, value_states, knn_indices,
                dropout_p=self.attention_dropout if self.training else 0.0,
                reverse_graph=knn_reverse,
            )
        else:
            attn_output = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                attn_mask=attention_mask,
                dropout_p=self.attention_dropout if self.training else 0.0,
                is_causal=False,
            )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(batch_size, seq_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)
        if query_valid is not None:
            attn_output = attn_output * query_valid[:, :, None]

        return attn_output


class GPSNetCrossAttention(nn.Module):
    """
    Multi-head cross-attention module.
    """

    def __init__(self, config, layer_idx: int = 0):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.hidden_size // self.num_heads

        if self.hidden_size % self.num_heads != 0:
            raise ValueError(f"hidden_size {self.hidden_size} must be divisible by num_heads {self.num_heads}")

        self.attention_dropout = getattr(config, "attention_dropout", 0.0)

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,  # Query
        encoder_hidden_states: torch.Tensor,  # Key, Value
        attention_mask: Optional[torch.Tensor] = None,
        gene_groups=None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.size()
        encoder_seq_len = encoder_hidden_states.size(1)

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(encoder_hidden_states)
        value_states = self.v_proj(encoder_hidden_states)

        query_states = query_states.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(batch_size, encoder_seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(batch_size, encoder_seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        if attention_mask is not None:
            attention_mask = attention_mask.bool()

        if gene_groups is not None:
            attn_output = gene_cross_attention(
                query_states, key_states, value_states, gene_groups,
                dropout_p=self.attention_dropout if self.training else 0.0)
        else:
            attn_output = F.scaled_dot_product_attention(
                query_states, key_states, value_states, attn_mask=attention_mask,
                dropout_p=self.attention_dropout if self.training else 0.0,
                is_causal=False)

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(batch_size, seq_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)

        return attn_output


class GPSNetDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int = 0):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = GPSNetAttention(config=config, layer_idx=layer_idx)
        self.cross_attn = GPSNetCrossAttention(config=config, layer_idx=layer_idx)
        self.mlp = GPSNetMLP(config)

        self.input_layernorm = GPSNetRMSNorm(config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6))
        self.post_attention_layernorm = GPSNetRMSNorm(config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6))
        self.post_cross_attention_layernorm = GPSNetRMSNorm(
            config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6)
        )
        self.pre_feedforward_layernorm = GPSNetRMSNorm(config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6))
        self.post_feedforward_layernorm = GPSNetRMSNorm(config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6))

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        attention_mask=None,
        cross_attention_mask=None,
        gene_groups=None,
    ):
        # Self Attention Part
        residual = hidden_states
        hidden_states_norm = self.input_layernorm(hidden_states)
        attn_output = self.self_attn(hidden_states_norm, attention_mask=attention_mask)
        hidden_states = residual + self.post_attention_layernorm(attn_output)

        # Cross Attention Part
        residual = hidden_states
        hidden_states_norm = self.post_cross_attention_layernorm(hidden_states)
        attn_output = self.cross_attn(
            hidden_states_norm,
            encoder_hidden_states,
            attention_mask=cross_attention_mask,
            gene_groups=gene_groups,
        )
        hidden_states = residual + attn_output

        # MLP Part
        residual = hidden_states
        hidden_states_norm = self.pre_feedforward_layernorm(hidden_states)
        mlp_output = self.mlp(hidden_states_norm)
        hidden_states = residual + self.post_feedforward_layernorm(mlp_output)

        return hidden_states


class GPSNetEncoderBlock(nn.Module):
    """
    A GPSNet block following Gemma2DecoderLayer pattern with pre/post layer norms.
    """

    def __init__(self, config, layer_idx: int = 0):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.config = config

        self.self_attn = GPSNetAttention(config=config, layer_idx=layer_idx)

        self.mlp = GPSNetMLP(config)

        # Gemma2-style layer norms
        self.input_layernorm = GPSNetRMSNorm(config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6))
        self.post_attention_layernorm = GPSNetRMSNorm(config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6))
        self.pre_feedforward_layernorm = GPSNetRMSNorm(config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6))
        self.post_feedforward_layernorm = GPSNetRMSNorm(config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6))

    def forward(self, x, attention_mask=None, knn_indices=None, knn_reverse=None):
        # Get modulation parameters

        # Self attention with residual connection
        residual = x

        # Pre-attention layer norm with modulation
        hidden_states = self.input_layernorm(x)

        # Self attention
        hidden_states = self.self_attn(hidden_states, attention_mask, knn_indices=knn_indices,
                                      knn_reverse=knn_reverse)

        # Post-attention layer norm with modulation
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        # MLP with residual connection
        residual = hidden_states

        # Pre-feedforward layer norm with modulation
        hidden_states = self.pre_feedforward_layernorm(hidden_states)

        # MLP
        hidden_states = self.mlp(hidden_states)

        # Post-feedforward layer norm with modulation
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class GPSNet(nn.Module):
    """
    Main architecture class for GPSNet.
    """

    def __init__(
        self,
        config,
    ):
        super().__init__()
        self.num_heads = config.num_heads
        self.hidden_size = config.hidden_size
        self.depth = config.depth
        self.decoder_depth = getattr(config, "decoder_depth", 2)
        self.mlp_ratio = getattr(config, "mlp_ratio", 4.0)
        self.gene_vocab_size = config.gene_vocab_size
        self.num_labels = config.num_labels
        self.knn_backend = getattr(config, "knn_backend", "sparse")
        if self.knn_backend not in ("sparse", "dense"):
            raise ValueError("knn_backend must be 'sparse' or 'dense'")
        self.cross_attention_backend = getattr(config, "cross_attention_backend", "auto")
        if self.cross_attention_backend not in ("auto", "grouped", "dense"):
            raise ValueError("cross_attention_backend must be 'auto', 'grouped' or 'dense'")
        # Conservative size dispatch: measured small-cell cases favor SDPA.
        # This threshold depends only on input shape, never on labels/scores.
        self.grouped_cross_attention_min_pairs = int(getattr(config, "grouped_cross_attention_min_pairs", 8_000_000))

        self.encoder_blocks = nn.ModuleList([GPSNetEncoderBlock(config, layer_idx=i) for i in range(self.depth)])
        self.decoder_blocks = nn.ModuleList(
            [GPSNetDecoderLayer(config, layer_idx=i) for i in range(self.decoder_depth)]
        )

        self.rna_coordinate_encoder = nn.Sequential(
            nn.Linear(getattr(config, "coordinate_dim", 2), self.hidden_size // 2), nn.ReLU(), nn.Linear(self.hidden_size // 2, self.hidden_size)
        )
        # +1 for padding
        self.rna_gene_encoder = nn.Embedding(self.gene_vocab_size + 1, self.hidden_size)
        self.gene_queries = nn.Embedding(self.gene_vocab_size, self.hidden_size)

        self.classification_head = nn.Sequential(
            nn.Linear(self.hidden_size, 2 * self.hidden_size),
            nn.GELU(approximate="tanh"),
            nn.Linear(2 * self.hidden_size, self.num_labels),
        )
        self.gradient_checkpointing = False

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True

    def _use_grouped_cross_attention(self, embeddings):
        if self.cross_attention_backend != "auto":
            return self.cross_attention_backend == "grouped"
        return (TRITON_AVAILABLE and embeddings.is_cuda
                and embeddings.dtype in (torch.float16, torch.bfloat16, torch.float32)
                and embeddings.shape[1] * self.gene_vocab_size >= self.grouped_cross_attention_min_pairs
                and (not self.training or self.decoder_blocks[0].cross_attn.attention_dropout == 0))

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

    def forward(self, rna_coords, rna_genes, attention_mask, knn_indices=None, return_shown_gene_mask: bool = False):
        """
        Forward pass of GPSNet.
        rna_coords: (B, L, 2) tensor of RNA spots
        rna_gene: (B, L, 1) tensor of gene type IDs
        attention_mask: (B, L) tensor of attention masks
        knn_indices: (B, L, k) tensor of k-NN indices
        """
        # 1. RNA Spot Encoder
        # (B, L, D)
        rna_embeddings = self.rna_coordinate_encoder(rna_coords) + self.rna_gene_encoder(rna_genes)

        # Sparse KNN passes only B*L*K indices to the fused attention kernels.
        # Keep the previous dense path as an explicit numerical/timing reference.
        encoder_knn = None
        encoder_knn_reverse = None
        if knn_indices is not None and self.knn_backend == "sparse":
            encoder_knn = prepare_neighbors(knn_indices, attention_mask.bool())
            if encoder_knn.is_cuda and torch.is_grad_enabled():
                encoder_knn_reverse = reverse_neighbors(encoder_knn)
            encoder_attention_mask = None
        elif knn_indices is not None:
            batch_size, seq_len, k = knn_indices.shape
            sparse_attention_mask = torch.zeros(
                (batch_size, seq_len, seq_len), device=rna_embeddings.device, dtype=torch.bool
            )
            # Create indices for the sparse mask
            batch_indices = (
                torch.arange(batch_size, device=rna_embeddings.device).view(-1, 1, 1).expand(-1, seq_len, k)
            )
            src_indices = torch.arange(seq_len, device=rna_embeddings.device).view(1, -1, 1).expand(batch_size, -1, k)
            # Mask out invalid indices (-1)
            valid_mask = knn_indices != -1
            valid_batch_indices = batch_indices[valid_mask]
            valid_src_indices = src_indices[valid_mask]
            valid_knn_indices = knn_indices[valid_mask]
            # Use the valid knn_indices to set the allowed attention connections
            sparse_attention_mask[valid_batch_indices, valid_src_indices, valid_knn_indices] = True
            # Combine with the original padding mask
            encoder_attention_mask = sparse_attention_mask & (
                attention_mask.unsqueeze(1) & attention_mask.unsqueeze(2)
            )
        else:
            encoder_attention_mask = attention_mask

        encoder_output = rna_embeddings
        for block in self.encoder_blocks:
            if self.gradient_checkpointing and self.training:
                encoder_output = torch.utils.checkpoint.checkpoint(
                    block, encoder_output, attention_mask=encoder_attention_mask,
                    knn_indices=encoder_knn, knn_reverse=encoder_knn_reverse, use_reentrant=False
                )
            else:
                encoder_output = block(encoder_output, attention_mask=encoder_attention_mask,
                                       knn_indices=encoder_knn, knn_reverse=encoder_knn_reverse)  # (B, L, D)

        # 2. Gene-specific token
        batch_size = rna_embeddings.shape[0]
        # (B, N, D)
        gene_query_embeddings = self.gene_queries.weight.unsqueeze(0).expand(batch_size, -1, -1)

        # Each gene query reads exactly its own RNA rows. Share the grouping
        # across decoder layers instead of materializing a B*G*L mask.
        gene_groups = None
        cross_attention_mask = None
        if self._use_grouped_cross_attention(rna_embeddings):
            gene_groups, present = group_rnas_by_gene(rna_genes, self.gene_vocab_size)
            gene_attention_mask = present[:, None]
        else:
            gene_query_indices = torch.arange(self.gene_vocab_size, device=rna_genes.device)[None, :, None]
            cross_attention_mask = (gene_query_indices == rna_genes[:, None, :])[:, None]
            gene_attention_mask = cross_attention_mask.sum(dim=-1) > 0

        # 3. Decoder with cross-attention
        # (B, N, D)
        decoder_output = gene_query_embeddings
        for block in self.decoder_blocks:
            if self.gradient_checkpointing and self.training:
                decoder_output = torch.utils.checkpoint.checkpoint(
                    block,
                    decoder_output,
                    encoder_hidden_states=encoder_output,
                    attention_mask=gene_attention_mask,
                    cross_attention_mask=cross_attention_mask,
                    gene_groups=gene_groups,
                    use_reentrant=False,
                )
            else:
                decoder_output = block(
                    decoder_output,
                    encoder_hidden_states=encoder_output,
                    attention_mask=gene_attention_mask,
                    cross_attention_mask=cross_attention_mask,
                    gene_groups=gene_groups,
                )

        # 3. Classification
        logits = self.classification_head(decoder_output)  # (B, N, M)
        if return_shown_gene_mask:
            return logits, gene_attention_mask.squeeze(1)
        else:
            return logits
