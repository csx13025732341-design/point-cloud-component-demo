import numpy as np
import torch

from semantic_dl.infer import infer_xyz_tiled
from semantic_dl.model import PointNetSeg


def test_infer_accumulates_same_length():
    m = PointNetSeg(d_feat=16)
    m.eval()
    xyz = np.random.randn(200, 3).astype(np.float32) * 0.1
    pred, prob = infer_xyz_tiled(
        m,
        xyz,
        window_size=0.5,
        stride=0.35,
        points_per_window=64,
        device=torch.device("cpu"),
    )
    assert pred.shape[0] == xyz.shape[0]
    assert prob.shape[0] == xyz.shape[0]
