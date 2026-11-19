import torch
import torch.nn as nn

from .ptv3.model import PointTransformerV3


class PointTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_labels = config.num_labels
        self.gene_vocab_size = config.gene_vocab_size

        ptv3_variant = getattr(self.config, "ptv3_variant", "base")

        # Defaults match PTv3's reference config.
        base_ptv3 = {
            "enc_channels": (32, 64, 128, 256, 512),
            "dec_channels": (64, 64, 128, 256),
            "enc_depths": (2, 2, 2, 6, 2),
            "dec_depths": (2, 2, 2, 2),
            "enc_patch_size": (1024, 1024, 1024, 1024, 1024),
            "dec_patch_size": (1024, 1024, 1024, 1024),
            "enc_num_head": (2, 4, 8, 16, 32),
            "dec_num_head": (4, 4, 8, 16),
            "mlp_ratio": 4,
            "drop_path": 0.3,
        }

        # ~2x params preset: width multiplier ~1.375 plus a small depth bump.
        # Keeps the default num_heads (only requires channels % num_heads == 0).
        large_ptv3 = {
            "enc_channels": (44, 88, 176, 352, 704),
            "dec_channels": (88, 88, 176, 352),
            "enc_depths": (2, 2, 2, 7, 2),
            "dec_depths": (2, 2, 2, 2),
            "enc_patch_size": base_ptv3["enc_patch_size"],
            "dec_patch_size": base_ptv3["dec_patch_size"],
            "enc_num_head": base_ptv3["enc_num_head"],
            "dec_num_head": base_ptv3["dec_num_head"],
            "mlp_ratio": base_ptv3["mlp_ratio"],
            "drop_path": base_ptv3["drop_path"],
        }

        variant_defaults = base_ptv3
        if str(ptv3_variant).lower() in {"large", "2x", "2x_params"}:
            variant_defaults = large_ptv3

        # Optional nested config overrides (OmegaConf supports attribute access).
        ptv3_cfg = getattr(self.config, "ptv3", None)

        def _get_ptv3_value(key):
            if ptv3_cfg is not None and hasattr(ptv3_cfg, key):
                value = getattr(ptv3_cfg, key)
                if value is not None:
                    return value
            return variant_defaults[key]

        enc_channels = tuple(_get_ptv3_value("enc_channels"))
        dec_channels = tuple(_get_ptv3_value("dec_channels"))
        enc_depths = tuple(_get_ptv3_value("enc_depths"))
        dec_depths = tuple(_get_ptv3_value("dec_depths"))
        enc_patch_size = tuple(_get_ptv3_value("enc_patch_size"))
        dec_patch_size = tuple(_get_ptv3_value("dec_patch_size"))
        enc_num_head = tuple(_get_ptv3_value("enc_num_head"))
        dec_num_head = tuple(_get_ptv3_value("dec_num_head"))
        mlp_ratio = float(_get_ptv3_value("mlp_ratio"))
        drop_path = float(_get_ptv3_value("drop_path"))

        # PTv3 Encoder
        # We map config parameters to PTv3 parameters
        # Using defaults if not present in config
        self.ptv3 = PointTransformerV3(
            in_channels=self.hidden_size,
            enc_channels=enc_channels,
            dec_channels=dec_channels,
            enc_depths=enc_depths,
            dec_depths=dec_depths,
            enc_patch_size=enc_patch_size,
            dec_patch_size=dec_patch_size,
            enc_num_head=enc_num_head,
            dec_num_head=dec_num_head,
            mlp_ratio=mlp_ratio,
            qkv_bias=True,
            qk_scale=None,
            attn_drop=0.0,
            proj_drop=0.0,
            drop_path=drop_path,
            pre_norm=True,
            shuffle_orders=True,
            enable_rpe=False,
            enable_flash=False,
            upcast_attention=False,
            upcast_softmax=False,
            cls_mode=False,  # We want point features output
        )

        # Gene Embedding
        self.gene_embedding = nn.Embedding(self.gene_vocab_size + 1, self.hidden_size)

        self.classification_head = nn.Sequential(
            nn.Linear(self.hidden_size, 2 * self.hidden_size),
            nn.GELU(approximate="tanh"),
            nn.Linear(2 * self.hidden_size, self.num_labels),
        )

        self.grid_size = getattr(self.config, "grid_size", 0.01)

        # Projection if PTv3 output dim != hidden_size
        # PTv3 output dim is dec_channels[0]
        ptv3_out_dim = int(dec_channels[0])
        if ptv3_out_dim != self.hidden_size:
            self.output_proj = nn.Linear(ptv3_out_dim, self.hidden_size)
        else:
            self.output_proj = nn.Identity()

    def enable_gradient_checkpointing(self):
        # PTv3 might support it internally or we can wrap
        pass

    def forward(self, rna_coords, rna_genes, attention_mask, knn_indices=None, return_shown_gene_mask=False):
        # spconv 2.3.8 lacks an inference BF16 kernel for some configured widths.
        # Keep genuine eval mode (frozen BN/dropout) and evaluate in FP32.
        if not self.training and rna_coords.is_cuda and torch.is_autocast_enabled("cuda"):
            with torch.autocast("cuda", enabled=False):
                return self.forward(rna_coords.float(), rna_genes, attention_mask, knn_indices, return_shown_gene_mask)
        # rna_coords: (B, L, 2)
        # rna_genes: (B, L)
        # attention_mask: (B, L)

        batch_size, seq_len, _ = rna_coords.shape

        # Flatten and mask
        mask = attention_mask.bool()
        flat_coords = rna_coords[mask]  # (N, 2)
        flat_genes = rna_genes[mask]  # (N)

        # Create batch index
        batch_indices = torch.arange(batch_size, device=rna_coords.device).unsqueeze(1).expand(-1, seq_len)
        flat_batch = batch_indices[mask]  # (N)

        # Embed genes
        feat = self.gene_embedding(flat_genes)  # (N, D)

        # Prepare data_dict for PTv3
        # PTv3 expects 3D coords. We pad z=0.
        flat_coords_3d = torch.cat([flat_coords, torch.zeros_like(flat_coords[:, :1])], dim=1)  # (N, 3)

        # Sparse convolution requires unique (batch, voxel) indices. Multiple RNAs
        # in the same voxel otherwise produce undefined/race-dependent features.
        # Aggregate all RNAs, then map voxel outputs back to every original RNA.
        origins = torch.full((batch_size, 3), float("inf"), device=flat_coords_3d.device, dtype=flat_coords_3d.dtype)
        origins.scatter_reduce_(0, flat_batch[:, None].expand(-1, 3), flat_coords_3d, reduce="amin", include_self=True)
        grid = torch.floor((flat_coords_3d - origins[flat_batch]) / self.grid_size).to(torch.long)
        keys, voxel_inverse = torch.unique(
            torch.cat([flat_batch[:, None], grid], dim=1), dim=0, sorted=True, return_inverse=True
        )
        voxel_count = torch.bincount(voxel_inverse, minlength=len(keys)).to(feat.dtype)
        voxel_feat = feat.new_zeros((len(keys), feat.shape[1])).index_add(0, voxel_inverse, feat)
        voxel_feat = voxel_feat / voxel_count[:, None]
        voxel_coord = flat_coords_3d.new_zeros((len(keys), 3)).index_add(0, voxel_inverse, flat_coords_3d)
        voxel_coord = voxel_coord / voxel_count[:, None]
        data_dict = {
            "coord": voxel_coord,
            "feat": voxel_feat,
            "batch": keys[:, 0],
            "grid_coord": keys[:, 1:].to(torch.int32),
            "grid_size": self.grid_size,
        }

        # Run PTv3
        point = self.ptv3(data_dict)
        output_feat = point.feat[voxel_inverse]  # Restore (N, D_out), including every original RNA.

        # Project to hidden_size
        output_feat = self.output_proj(output_feat)
        output_feat = output_feat.to(torch.float32)
        # Restore to (B, L, D)
        output = torch.zeros(
            (batch_size, seq_len, self.hidden_size), device=rna_coords.device, dtype=output_feat.dtype
        )
        output[mask] = output_feat

        # avg pooling over spots from the same gene according to rna_genes
        valid_mask = attention_mask.bool()
        masked_output = output * valid_mask.unsqueeze(-1)

        # Use a dummy index for invalid spots to avoid corrupting gene 0
        # We use self.gene_vocab_size as the dummy index
        safe_genes = rna_genes.masked_fill(~valid_mask, self.gene_vocab_size)

        # Allocate extra space for the dummy index
        pooled_output = torch.zeros((batch_size, self.gene_vocab_size + 1, self.hidden_size), device=rna_coords.device)
        counts = torch.zeros((batch_size, self.gene_vocab_size + 1), device=rna_coords.device)

        # Scatter add
        pooled_output.scatter_add_(1, safe_genes.unsqueeze(-1).expand_as(output), masked_output)
        counts.scatter_add_(1, safe_genes, valid_mask.float())

        # Discard the dummy bucket and normalize
        output = pooled_output[:, : self.gene_vocab_size] / (counts[:, : self.gene_vocab_size].unsqueeze(-1) + 1e-6)

        logits = self.classification_head(output)

        if return_shown_gene_mask:
            # Determine which genes are present in the input to mask the loss/metrics later
            present_genes_mask = torch.zeros(
                (batch_size, self.gene_vocab_size), device=rna_coords.device, dtype=torch.bool
            )
            for b in range(batch_size):
                genes_b = rna_genes[b][attention_mask[b].bool()]
                present_genes_mask[b, genes_b] = True
            return logits, present_genes_mask
        else:
            return logits
