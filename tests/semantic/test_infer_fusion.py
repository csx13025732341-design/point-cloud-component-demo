import numpy as np
import pytest
import torch

from pipeline_points.semantic.infer import (
    _axis_window_starts,
    _load_model_from_checkpoint,
    infer_xyz_tiled,
    validate_inference_setup,
)
from pipeline_points.semantic.model import PointNetSeg


class ClassTwoModel(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros((*x.shape[:2], 4), dtype=x.dtype, device=x.device)
        logits[..., 2] = 10.0
        return logits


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


def test_infer_processes_every_point_when_window_exceeds_batch_size():
    xyz = np.random.default_rng(0).normal(size=(25, 3)).astype(np.float32) * 0.05
    pred, prob = infer_xyz_tiled(
        ClassTwoModel(),
        xyz,
        window_size=1.0,
        stride=0.5,
        points_per_window=8,
        device=torch.device("cpu"),
    )
    assert np.allclose(prob.sum(axis=1), 1.0, atol=1e-5)
    assert pred.tolist() == [2] * xyz.shape[0]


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
    ("xyz", "window_size", "stride", "points_per_window", "match"),
    [
        (np.zeros((1, 3), dtype=np.float32), 0.0, 0.35, 8, "window_size"),
        (np.zeros((0, 3), dtype=np.float32), 0.0, 0.35, 8, "window_size"),
        (np.zeros((1, 3), dtype=np.float32), 0.5, 0.0, 8, "stride"),
        (np.zeros((0, 3), dtype=np.float32), 0.5, 0.0, 8, "stride"),
        (np.zeros((1, 3), dtype=np.float32), 0.5, 0.35, 0, "points_per_window"),
        (np.zeros((0, 3), dtype=np.float32), 0.5, 0.35, 0, "points_per_window"),
        (np.zeros((3,), dtype=np.float32), 0.5, 0.35, 8, "xyz"),
    ],
)
def test_infer_rejects_invalid_tiling_params(
    xyz: np.ndarray,
    window_size: float,
    stride: float,
    points_per_window: int,
    match: str,
):
    m = PointNetSeg(d_feat=16)
    with pytest.raises(ValueError, match=match):
        infer_xyz_tiled(
            m,
            xyz,
            window_size=window_size,
            stride=stride,
            points_per_window=points_per_window,
            device=torch.device("cpu"),
        )


def test_axis_window_starts_single_window_for_small_span():
    starts = _axis_window_starts(2.0, 2.2, window_size=1.0, stride=0.5)
    assert starts.tolist() == [2.0]


def test_axis_window_starts_exact_boundary():
    starts = _axis_window_starts(0.0, 1.0, window_size=0.5, stride=0.5)
    assert starts.tolist() == [0.0, 0.5]


def test_axis_window_starts_adds_last_window_for_coverage():
    starts = _axis_window_starts(0.0, 1.0, window_size=0.4, stride=0.35)
    assert np.allclose(starts, [0.0, 0.35, 0.6])
    assert starts[-1] + 0.4 >= 1.0


@pytest.mark.parametrize(
    ("device", "window_size", "stride", "points_per_window", "voxel_size", "match"),
    [
        (torch.device("cpu"), 0.0, 0.5, 8, 0.0, "window_size"),
        (torch.device("cpu"), 1.0, 0.0, 8, 0.0, "stride"),
        (torch.device("cpu"), 1.0, 0.5, 0, 0.0, "points_per_window"),
        (torch.device("cpu"), 1.0, 0.5, 8, -0.1, "voxel_size"),
    ],
)
def test_validate_inference_setup_rejects_invalid_params(
    device: torch.device,
    window_size: float,
    stride: float,
    points_per_window: int,
    voxel_size: float,
    match: str,
):
    with pytest.raises(ValueError, match=match):
        validate_inference_setup(
            device=device,
            window_size=window_size,
            stride=stride,
            points_per_window=points_per_window,
            voxel_size=voxel_size,
        )


def test_validate_inference_setup_rejects_unavailable_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA requested"):
        validate_inference_setup(
            device=torch.device("cuda"),
            window_size=1.0,
            stride=0.5,
            points_per_window=8,
            voxel_size=0.0,
        )


def test_load_model_from_checkpoint_uses_checkpoint_metadata(tmp_path):
    class_names = ["pipe", "flange", "elbow", "unknown"]
    saved = PointNetSeg(num_classes=len(class_names), d_feat=8)
    ckpt_path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "model": saved.state_dict(),
            "class_names": class_names,
            "class_rgb": [(0, 0, 0)] * len(class_names),
            "dataset_config": "configs/datasets/pipeline_semantic.yaml",
            "args": {"d_feat": 8},
        },
        ckpt_path,
    )

    loaded = _load_model_from_checkpoint(ckpt_path, torch.device("cpu"))
    with torch.no_grad():
        out = loaded(torch.zeros(1, 5, 3))
    assert out.shape == (1, 5, len(class_names))
