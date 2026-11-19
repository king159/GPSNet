import torch
import torch.nn as nn
import torch.nn.functional as F


def _present_gene_mask(rna_genes: torch.Tensor, attention_mask: torch.Tensor, gene_vocab_size: int):
    batch_size = rna_genes.shape[0]
    present_genes_mask = torch.zeros((batch_size, gene_vocab_size), device=rna_genes.device, dtype=torch.bool)
    for b in range(batch_size):
        genes_b = rna_genes[b][attention_mask[b].bool()]
        present_genes_mask[b, genes_b] = True
    return present_genes_mask


class SAB(nn.Module):
    def __init__(self, dim, num_heads, dropout=0.1, mlp_ratio=4.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim {dim} must be divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.attention_dropout = dropout
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout),
        )

    def forward(self, q, k=None, v=None, key_padding_mask=None):
        if k is None:
            k = q
        if v is None:
            v = k
        batch_size, q_len, _ = q.shape
        k_len = k.size(1)

        q_states = self.q_proj(q).view(batch_size, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k_states = self.k_proj(k).view(batch_size, k_len, self.num_heads, self.head_dim).transpose(1, 2)
        v_states = self.v_proj(v).view(batch_size, k_len, self.num_heads, self.head_dim).transpose(1, 2)

        # SDPA uses True for allowed keys, the inverse of key_padding_mask.
        # key_padding_mask uses True for padding.
        attn_mask = None
        if key_padding_mask is not None:
            attn_mask = (~key_padding_mask.bool()).unsqueeze(1).unsqueeze(1)

        attn_out = F.scaled_dot_product_attention(
            q_states,
            k_states,
            v_states,
            attn_mask=attn_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch_size, q_len, -1)
        attn_out = self.o_proj(attn_out)
        x = self.ln1(q + attn_out)
        x = self.ln2(x + self.ffn(x))
        return x


class PMA(nn.Module):
    def __init__(self, dim, num_heads, num_seeds, dropout=0.1, mlp_ratio=4.0):
        super().__init__()
        self.num_seeds = num_seeds
        self.seed = nn.Parameter(torch.randn(1, num_seeds, dim))
        self.sab = SAB(dim, num_heads, dropout=dropout, mlp_ratio=mlp_ratio)

    def forward(self, x, key_padding_mask=None):
        batch_size = x.size(0)
        seed = self.seed.expand(batch_size, -1, -1)
        return self.sab(seed, x, x, key_padding_mask=key_padding_mask)


class SetTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_labels = config.num_labels
        self.gene_vocab_size = config.gene_vocab_size

        # Embeddings
        self.gene_embedding = nn.Embedding(self.gene_vocab_size + 1, self.hidden_size)
        self.coord_encoder = nn.Sequential(
            nn.Linear(2, self.hidden_size // 2), nn.ReLU(), nn.Linear(self.hidden_size // 2, self.hidden_size)
        )

        # Set Transformer Encoder (SAB stack)
        self.encoder = nn.ModuleList(
            [
                SAB(
                    self.hidden_size,
                    config.num_heads,
                    dropout=getattr(config, "dropout", 0.1),
                    mlp_ratio=getattr(config, "mlp_ratio", 4.0),
                )
                for _ in range(config.depth)
            ]
        )

        # Set Transformer Decoder (PMA + optional SAB stack)
        self.num_seeds = getattr(config, "num_seeds", self.gene_vocab_size)
        self.pma = PMA(
            self.hidden_size,
            config.num_heads,
            self.num_seeds,
            dropout=getattr(config, "dropout", 0.1),
            mlp_ratio=getattr(config, "mlp_ratio", 4.0),
        )
        self.decoder_depth = getattr(config, "decoder_depth", 0)
        self.decoder = nn.ModuleList(
            [
                SAB(
                    self.hidden_size,
                    config.num_heads,
                    dropout=getattr(config, "dropout", 0.1),
                    mlp_ratio=getattr(config, "mlp_ratio", 4.0),
                )
                for _ in range(self.decoder_depth)
            ]
        )

        # Head
        self.classification_head = nn.Sequential(
            nn.Linear(self.hidden_size, 2 * self.hidden_size),
            nn.GELU(),
            nn.Linear(2 * self.hidden_size, self.num_labels),
        )
        self.gradient_checkpointing = False

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True

    def forward(self, rna_coords, rna_genes, attention_mask, return_shown_gene_mask: bool = False, *args, **kwargs):
        # rna_coords: (B, L, 2)
        # rna_genes: (B, L)
        # attention_mask: (B, L) - 1 for valid, 0 for padding

        # Embeddings
        x = self.coord_encoder(rna_coords) + self.gene_embedding(rna_genes)

        # Encoder (SAB stack)
        # key_padding_mask: (B, L), True for padding
        key_padding_mask = ~attention_mask.bool()
        for block in self.encoder:
            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(block, x, key_padding_mask=key_padding_mask, use_reentrant=False)
            else:
                x = block(x, key_padding_mask=key_padding_mask)

        # Decoder (PMA + optional SAB stack)
        # Use learned seeds; if num_seeds equals gene vocab size, we align outputs to genes
        output = self.pma(x, key_padding_mask=key_padding_mask)
        for block in self.decoder:
            if self.gradient_checkpointing and self.training:
                output = torch.utils.checkpoint.checkpoint(block, output, use_reentrant=False)
            else:
                output = block(output)

        logits = self.classification_head(output)

        if return_shown_gene_mask:
            present_genes_mask = _present_gene_mask(rna_genes, attention_mask, self.gene_vocab_size)
            return logits, present_genes_mask

        return logits
