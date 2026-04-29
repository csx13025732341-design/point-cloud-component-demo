import numpy as np
import pytest
import torch

from pipeline_points.semantic.infer import infer_xyz_tiled
from pipeline_points.semantic.model import PointNetSeg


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


def test_infer_empty_input_returns_empty_probabilities():
    m = PointNetSeg(d_feat=16)
    m.eval()
    pred, prob = infer_xyz_tiled(
        m,
        np.zeros((0, 3), dtype=np.float32),
        window_size=0.5,
        stride=0.35,
        points_per_window=8,
        device=torch.device("cpu"),
    )
    assert pred.shape == (0,)
    assert prob.shape == (0, 4)


@pytest.mark.parametrize(
    ("window_size", "stride", "points_per_window", "match"),
    [
        (0.0, 0.35, 8, "window_size"),
        (0.5, 0.0, 8, "stride"),
        (0.5, 0.35, 0, "points_per_window"),
    ],
)
def test_infer_rejects_invalid_tiling_params(
    window_size: float,
    stride: float,
    points_per_window: int,
    match: str,
):
    m = PointNetSeg(d_feat=16)
    with pytest.raises(ValueError, match=match):
        infer_xyz_tiled(
            m,
            np.zeros((1, 3), dtype=np.float32),
            window_size=window_size,
            stride=stride,
            points_per_window=points_per_window,
            device=torch.device("cpu"),
        )
