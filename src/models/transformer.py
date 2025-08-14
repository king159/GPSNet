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
            raise ValueError(
                f"hidden_size {self.hidden_size} must be divisible by num_heads {self.num_heads}"
            )

        self.attention_dropout = getattr(config, "attention_dropout", 0.0)

        self.q_proj = nn.Linear(
            self.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            self.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            self.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, self.hidden_size, bias=False
        )

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key_states = key_states.view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        value_states = value_states.view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)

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


#################################################################################
#                                 Core GSPNet Model                                #
#################################################################################


class GSPNetTransformerBlock(nn.Module):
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
        self.input_layernorm = GSPNetRMSNorm(
            config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6)
        )
        self.post_attention_layernorm = GSPNetRMSNorm(
            config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6)
        )
        self.pre_feedforward_layernorm = GSPNetRMSNorm(
            config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6)
        )
        self.post_feedforward_layernorm = GSPNetRMSNorm(
            config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6)
        )

        # ConGSPNetioning modulation
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(config.hidden_size, 8 * config.hidden_size, bias=True)
        )

    def forward(self, x, attention_mask=None):
        return torch.utils.checkpoint.checkpoint(
            self._forward, x, attention_mask, use_reentrant=False
        )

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


class GSPNetFinalLayer(nn.Module):
    """
    The final layer of GSPNet.
    """

    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(
            hidden_size, patch_size * patch_size * out_channels, bias=True
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        return x


class GSPNet(nn.Module):
    """
    A transformer model for spatial transcriptome data as baseline
    """

    def __init__(
        self,
        config,
    ):
        super().__init__()
        self.learn_sigma = config.learn_sigma
        self.in_channels = config.channels
        self.out_channels = (
            self.in_channels * 2 if self.learn_sigma else self.in_channels
        )
        self.num_heads = config.num_heads
        self.hidden_size = config.hidden_size
        self.depth = config.depth
        self.mlp_ratio = getattr(config, "mlp_ratio", 4.0)

        self.blocks = nn.ModuleList(
            [GSPNetTransformerBlock(config, layer_idx=i) for i in range(self.depth)]
        )
        self.final_layer = GSPNetFinalLayer(self.hidden_size, 1, self.out_channels)

        # FIXME:add it back
        # self.initialize_weights()

        ######### Spatial-Transcriptome related
        self.gene_embedder = nn.Embedding(config.gene_vocab_size + 1, self.hidden_size)
        self.gene_multilabel_decoder = nn.Sequential(
            nn.Linear(self.hidden_size, 2* self.hidden_size),
            nn.GELU(approximate="tanh"),
            nn.Linear(2 * self.hidden_size, config._size + 1),
        )

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in GSPNet blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def forward(
        self,
        x,
        cell_component=None,
        attention_mask=None,
    ):
        """
        Forward pass of GSPNet.
        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
        t: (N,) tensor of diffusion timesteps
        """
        mask_embedding = self.cell_component_encoder(cell_component)  # (N, L, D)
        x = torch.cat([mask_embedding, x], dim=1)  # (N, C + L, H, W)

        full_attention_mask = None
        if attention_mask is not None:
            # The first mask_embedding.shape[1] tokens are not part of the sequence that can be padded
            # so we create a mask for them that is all True
            mask_padding = torch.ones(
                attention_mask.shape[0],
                mask_embedding.shape[1],
                device=attention_mask.device,
                dtype=attention_mask.dtype,
            )
            # concatenate with the gene padding mask
            full_attention_mask = torch.cat([mask_padding, attention_mask], dim=1)

        for block in self.blocks:
            x = block(x, full_attention_mask)  # (N, C + L, D)
        x = self.final_layer(x)  # (N, C + L, D)
        # remove the mask embedding
        x = x[:, mask_embedding.shape[1] :, :]  # (N, C, D)
        return x
