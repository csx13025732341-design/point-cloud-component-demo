from __future__ import annotations

import torch
import torch.nn as nn


class PointNetSeg(nn.Module):
    """Lightweight point-wise MLP segmentation model."""

    def __init__(self, num_classes: int = 4, d_feat: int = 64):
        super().__init__()
        self.mlp1 = nn.Sequential(
            nn.Conv1d(3, d_feat, 1),
            nn.BatchNorm1d(d_feat),
            nn.ReLU(),
            nn.Conv1d(d_feat, d_feat * 2, 1),
            nn.BatchNorm1d(d_feat * 2),
            nn.ReLU(),
        )
        self.mlp2 = nn.Sequential(
            nn.Conv1d(d_feat * 4, d_feat * 2, 1),
            nn.BatchNorm1d(d_feat * 2),
            nn.ReLU(),
            nn.Conv1d(d_feat * 2, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        t = x.transpose(1, 2)
        f = self.mlp1(t)
        glob = torch.max(f, dim=2, keepdim=True).values.expand(-1, -1, n)
        logits = self.mlp2(torch.cat([f, glob], dim=1))
        return logits.transpose(1, 2).contiguous()
