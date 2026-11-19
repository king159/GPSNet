import torch
import torch.nn as nn

from .gpsnet import GPSNetDecoderLayer, GPSNetEncoderBlock


def _pool_by_gene(output: torch.Tensor, rna_genes: torch.Tensor, attention_mask: torch.Tensor, gene_vocab_size: int):
    batch_size, seq_len, hidden_size = output.shape
    valid_mask = attention_mask.bool()
    masked_output = output * valid_mask.unsqueeze(-1)

    safe_genes = rna_genes.masked_fill(~valid_mask, gene_vocab_size)

    pooled_output = torch.zeros(
        (batch_size, gene_vocab_size + 1, hidden_size), device=output.device, dtype=output.dtype
    )
    counts = torch.zeros((batch_size, gene_vocab_size + 1), device=output.device, dtype=output.dtype)

    pooled_output.scatter_add_(1, safe_genes.unsqueeze(-1).expand_as(output), masked_output)
    counts.scatter_add_(1, safe_genes, valid_mask.to(output.dtype))

    return pooled_output[:, :gene_vocab_size] / (counts[:, :gene_vocab_size].unsqueeze(-1) + 1e-6)


def _present_gene_mask(rna_genes: torch.Tensor, attention_mask: torch.Tensor, gene_vocab_size: int):
    batch_size = rna_genes.shape[0]
    present_genes_mask = torch.zeros((batch_size, gene_vocab_size), device=rna_genes.device, dtype=torch.bool)
    for b in range(batch_size):
        genes_b = rna_genes[b][attention_mask[b].bool()]
        present_genes_mask[b, genes_b] = True
    return present_genes_mask


class EncoderDecoderTransformer(nn.Module):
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

        self.classification_head = nn.Sequential(
            nn.Linear(self.hidden_size, 2 * self.hidden_size),
            nn.GELU(approximate="tanh"),
            nn.Linear(2 * self.hidden_size, self.num_labels),
        )
        self.gradient_checkpointing = False

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

    def forward(self, rna_coords, rna_genes, attention_mask, return_shown_gene_mask: bool = False, *args, **kwargs):
        """
        Forward pass of GPSNet-style Encoder-Decoder but with Global Attention in Encoder.
        """
        # 1. RNA Spot Encoder
        # (B, L, D)
        rna_embeddings = self.rna_coordinate_encoder(rna_coords) + self.rna_gene_encoder(rna_genes)

        # Global Attention Mask for Encoder
        # (B, 1, 1, L) & (B, 1, L, 1) -> (B, 1, L, L) broadcastable to (B, H, L, L)
        encoder_attention_mask = attention_mask.unsqueeze(1) & attention_mask.unsqueeze(2)

        encoder_output = rna_embeddings
        for block in self.encoder_blocks:
            if self.gradient_checkpointing and self.training:
                encoder_output = torch.utils.checkpoint.checkpoint(
                    block, encoder_output, attention_mask=encoder_attention_mask, use_reentrant=False
                )
            else:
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

        # 3. Classification
        logits = self.classification_head(decoder_output)  # (B, N, M)
        if return_shown_gene_mask:
            return logits, gene_attention_mask.squeeze(1)
        else:
            return logits


class VanillaEncoderAvgPool(nn.Module):
    """
    Encoder-only ablation: full self-attention encoder + per-gene average pooling.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_labels = config.num_labels
        self.gene_vocab_size = config.gene_vocab_size
        self.depth = config.depth

        self.coord_encoder = nn.Sequential(
            nn.Linear(2, self.hidden_size // 2), nn.ReLU(), nn.Linear(self.hidden_size // 2, self.hidden_size)
        )

        self.encoder_blocks = nn.ModuleList([GPSNetEncoderBlock(config, layer_idx=i) for i in range(self.depth)])

        self.classification_head = nn.Sequential(
            nn.Linear(self.hidden_size, 2 * self.hidden_size),
            nn.GELU(approximate="tanh"),
            nn.Linear(2 * self.hidden_size, self.num_labels),
        )
        self.gradient_checkpointing = False

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

    def forward(self, rna_coords, rna_genes, attention_mask, return_shown_gene_mask: bool = False, *args, **kwargs):
        x = self.coord_encoder(rna_coords)

        encoder_attention_mask = attention_mask.unsqueeze(1) & attention_mask.unsqueeze(2)

        memory = x
        for block in self.encoder_blocks:
            if self.gradient_checkpointing and self.training:
                memory = torch.utils.checkpoint.checkpoint(
                    block, memory, attention_mask=encoder_attention_mask, use_reentrant=False
                )
            else:
                memory = block(memory, attention_mask=encoder_attention_mask)

        pooled = _pool_by_gene(memory, rna_genes, attention_mask, self.gene_vocab_size)
        logits = self.classification_head(pooled)

        if return_shown_gene_mask:
            present_genes_mask = _present_gene_mask(rna_genes, attention_mask, self.gene_vocab_size)
            return logits, present_genes_mask
        return logits


class VanillaGeneQueryCrossAttn(nn.Module):
    """
    Encoder + decoder (no extra transformer on gene coord/id features).
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_labels = config.num_labels
        self.gene_vocab_size = config.gene_vocab_size
        self.decoder_depth = getattr(config, "decoder_depth", 2)
        self.rna_coordinate_encoder = nn.Sequential(
            nn.Linear(2, self.hidden_size // 2), nn.ReLU(), nn.Linear(self.hidden_size // 2, self.hidden_size)
        )
        # +1 for padding
        self.rna_gene_encoder = nn.Embedding(self.gene_vocab_size + 1, self.hidden_size)
        self.gene_queries = nn.Embedding(self.gene_vocab_size, self.hidden_size)

        # Encoder removed for this ablation.
        # (Ablation 2: Learnable gene query + Decoder, but no Encoder for RNA features)

        self.decoder_blocks = nn.ModuleList(
            [GPSNetDecoderLayer(config, layer_idx=i) for i in range(self.decoder_depth)]
        )

        self.gene_queries = nn.Embedding(self.gene_vocab_size, self.hidden_size)

        self.classification_head = nn.Sequential(
            nn.Linear(self.hidden_size, 2 * self.hidden_size),
            nn.GELU(approximate="tanh"),
            nn.Linear(2 * self.hidden_size, self.num_labels),
        )
        self.gradient_checkpointing = False

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

    def forward(self, rna_coords, rna_genes, attention_mask, return_shown_gene_mask: bool = False, *args, **kwargs):
        rna_embeddings = self.rna_coordinate_encoder(rna_coords) + self.rna_gene_encoder(rna_genes)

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
            if self.gradient_checkpointing and self.training:
                decoder_output = torch.utils.checkpoint.checkpoint(
                    block,
                    decoder_output,
                    encoder_hidden_states=rna_embeddings,
                    attention_mask=gene_attention_mask,
                    cross_attention_mask=cross_attention_mask,
                    use_reentrant=False,
                )
            else:
                decoder_output = block(
                    decoder_output,
                    encoder_hidden_states=rna_embeddings,
                    attention_mask=gene_attention_mask,
                    cross_attention_mask=cross_attention_mask,
                )

        # 3. Classification
        logits = self.classification_head(decoder_output)  # (B, N, M)
        if return_shown_gene_mask:
            return logits, gene_attention_mask.squeeze(1)
        else:
            return logits
