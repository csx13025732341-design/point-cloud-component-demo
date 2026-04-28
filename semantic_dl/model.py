from __future__ import annotations

import torch
import torch.nn as nn


class PointNetSeg(nn.Module):
    """Lightweight point-wise MLP segmentation (no custom CUDA)."""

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
            nn.Conv1d(d_feat * 2 + d_feat * 2, d_feat * 2, 1),
            nn.BatchNorm1d(d_feat * 2),
            nn.ReLU(),
            nn.Conv1d(d_feat * 2, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, 3)
        b, n, _ = x.shape
        t = x.transpose(1, 2)  # (B, 3, N)
        f = self.mlp1(t)  # (B, F, N)
        glob = torch.max(f, dim=2, keepdim=True).values
        glob = glob.expand(-1, -1, n)
        cat = torch.cat([f, glob], dim=1)
        logits = self.mlp2(cat)  # (B, C, N)
        return logits.transpose(1, 2).contiguous()
