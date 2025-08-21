from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Apply rotary positional embedding to query and key tensors."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class GSPNetRMSNorm(nn.Module):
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


class GSPNetMLP(nn.Module):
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


class GSPNetAttention(nn.Module):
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

    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Prepare attention mask for F.scaled_dot_product_attention
        # F.sdpa expects mask to be True for positions that should attend
        if attention_mask is not None:
            if attention_mask.dim() == 2:  # (B, N)
                # Convert to (B, 1, 1, N) and invert (0 -> False, 1 -> True)
                attention_mask = attention_mask.bool()
                attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)
            elif attention_mask.dim() == 3:  # (B, 1, N)
                attention_mask = attention_mask.bool()
                attention_mask = attention_mask.unsqueeze(1)
            elif attention_mask.dim() == 4:  # (B, 1, 1, N) or (B, H, N, N)
                attention_mask = attention_mask.bool()

        # Use F.scaled_dot_product_attention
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

        return attn_output


class GSPNetCrossAttention(nn.Module):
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

        return attn_output


class GSPNetDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int = 0):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = GSPNetAttention(config=config, layer_idx=layer_idx)
        self.cross_attn = GSPNetCrossAttention(config=config, layer_idx=layer_idx)
        self.mlp = GSPNetMLP(config)

        self.input_layernorm = GSPNetRMSNorm(config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6))
        self.post_attention_layernorm = GSPNetRMSNorm(config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6))
        self.post_cross_attention_layernorm = GSPNetRMSNorm(
            config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6)
        )
        self.pre_feedforward_layernorm = GSPNetRMSNorm(config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6))
        self.post_feedforward_layernorm = GSPNetRMSNorm(config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6))

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        attention_mask=None,
        cross_attention_mask=None,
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
        )
        hidden_states = residual + attn_output

        # MLP Part
        residual = hidden_states
        hidden_states_norm = self.pre_feedforward_layernorm(hidden_states)
        mlp_output = self.mlp(hidden_states_norm)
        hidden_states = residual + self.post_feedforward_layernorm(mlp_output)

        return hidden_states


class GSPNetEncoderBlock(nn.Module):
    """
    A GSPNet block following Gemma2DecoderLayer pattern with pre/post layer norms.
    """

    def __init__(self, config, layer_idx: int = 0):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.config = config

        self.self_attn = GSPNetAttention(config=config, layer_idx=layer_idx)

        self.mlp = GSPNetMLP(config)

        # Gemma2-style layer norms
        self.input_layernorm = GSPNetRMSNorm(config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6))
        self.post_attention_layernorm = GSPNetRMSNorm(config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6))
        self.pre_feedforward_layernorm = GSPNetRMSNorm(config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6))
        self.post_feedforward_layernorm = GSPNetRMSNorm(config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6))

    def forward(self, x, attention_mask=None):
        return torch.utils.checkpoint.checkpoint(self._forward, x, attention_mask, use_reentrant=False)

    def _forward(self, x, attention_mask=None):
        # Get modulation parameters

        # Self attention with residual connection
        residual = x

        # Pre-attention layer norm with modulation
        hidden_states = self.input_layernorm(x)

        # Self attention
        hidden_states = self.self_attn(hidden_states, attention_mask)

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


class GSPNet(nn.Module):
    """
    A transformer model for spatial transcriptome data as baseline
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

        self.encoder_blocks = nn.ModuleList([GSPNetEncoderBlock(config, layer_idx=i) for i in range(self.depth)])
        self.decoder_blocks = nn.ModuleList(
            [GSPNetDecoderLayer(config, layer_idx=i) for i in range(self.decoder_depth)]
        )

        self.rna_coordinate_encoder = nn.Sequential(
            nn.Linear(2, self.hidden_size // 2), nn.ReLU(), nn.Linear(self.hidden_size // 2, self.hidden_size)
        )
        # +1 for padding
        self.rna_gene_encoder = nn.Embedding(self.gene_vocab_size + 1, self.hidden_size)
        self.gene_queries = nn.Embedding(self.gene_vocab_size, self.hidden_size)

        self.classification_head = nn.Sequential(
            nn.Linear(self.hidden_size, 2 * self.hidden_size),
            nn.GELU(approximate="tanh"),
            nn.Linear(2 * self.hidden_size, self.num_labels),
        )

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

    def forward(
        self,
        rna_coords,
        rna_genes,
        attention_mask,
        knn_indices=None,
    ):
        """
        Forward pass of GSPNet.
        rna_coords: (B, L, 2) tensor of RNA spots
        rna_gene: (B, L, 1) tensor of gene type IDs
        attention_mask: (B, L) tensor of attention masks
        knn_indices: (B, L, k) tensor of k-NN indices
        """
        # 1. RNA Spot Encoder
        # (B, L, D)
        rna_embeddings = self.rna_coordinate_encoder(rna_coords) + self.rna_gene_encoder(rna_genes)

        # Create sparse attention mask from k-NN indices
        if knn_indices is not None:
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
            encoder_output = block(encoder_output, attention_mask=encoder_attention_mask)  # (B, L, D)

        # 2. Gene-specific token
        batch_size = rna_embeddings.shape[0]
        # (B, N, D)
        gene_query_embeddings = self.gene_queries.weight.unsqueeze(0).expand(batch_size, -1, -1)

        # Create cross-attention mask
        # query i (gene type i) can only attend to rna spots of type i
        gene_query_indices = (
            torch.arange(self.gene_vocab_size, device=rna_embeddings.device).unsqueeze(0).unsqueeze(2)
        )  # (1, N, 1)
        cross_attention_mask = gene_query_indices == rna_genes.unsqueeze(1)
        cross_attention_mask = cross_attention_mask.unsqueeze(1)  # (B, 1, N, L) for multi-head attention
        # we block those genes in gene_query that are not in this batch
        gene_attention_mask = cross_attention_mask.sum(dim=-1) > 0

        # 3. Decoder with cross-attention
        # (B, N, D)
        decoder_output = gene_query_embeddings
        for block in self.decoder_blocks:
            decoder_output = block(
                decoder_output,
                encoder_hidden_states=encoder_output,
                attention_mask=gene_attention_mask,
                cross_attention_mask=cross_attention_mask,
            )

        # 3. Classification
        logits = self.classification_head(decoder_output)  # (B, N, M)

        return logits
