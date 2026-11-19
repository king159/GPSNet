"""Nonspatial gene identity plus abundance predictor."""

import torch
from torch import nn


class GeneAbundance(nn.Module):
    def __init__(self, vocab, classes):
        super().__init__()
        self.gene = nn.Embedding(vocab, 64)
        self.network = nn.Sequential(
            nn.Linear(69, 128), nn.GELU(), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, classes)
        )

    def forward(self, counts):
        total = counts.sum(-1, keepdim=True).clamp_min(1)
        detected = (counts > 0).sum(-1, keepdim=True).float()
        own = counts
        features = torch.stack(
            [
                torch.log1p(own),
                own / total,
                torch.log1p(total).expand_as(own),
                torch.log1p(detected).expand_as(own),
                torch.log1p(total / detected.clamp_min(1)).expand_as(own),
            ],
            dim=-1,
        )
        gene = self.gene.weight.unsqueeze(0).expand(len(counts), -1, -1)
        return self.network(torch.cat([gene, features], dim=-1)), counts > 0
