import numpy as np
import pytest
import torch
from pathlib import Path

from pipeline_points.semantic.config import (
    CLASS_UNKNOWN,
    DatasetConfig,
    LabeledCloud,
    load_experiment_config,
)
from pipeline_points.semantic.train import (
    _checkpoint_payload,
    _train_step_batch,
    build_train_pairs,
    build_val_pairs,
    validate_training_setup,
)


def _dataset(
    *,
    train: list[LabeledCloud],
    val: list[LabeledCloud],
    data_root: Path = Path("data"),
) -> DatasetConfig:
    return DatasetConfig(
        classes=["pipe", "flange", "elbow", "unknown"],
        colors={
            "pipe": (0, 120, 255),
            "flange": (255, 60, 60),
            "elbow": (60, 200, 80),
            "unknown": (160, 160, 160),
        },
        data_root=data_root,
        train=train,
        val=val,
        test=[],
    )


def test_build_train_pairs_excludes_val_files():
    cfg = load_experiment_config("configs/experiments/semantic_pointnet_baseline.yaml")
    train_pairs = build_train_pairs(cfg.dataset)
    train_names = {path.name for path, _ in train_pairs}
    assert "法兰3 - Cloud.ply" not in train_names
    assert "弯头3- Cloud.ply" not in train_names
    assert "直管3 - Cloud.ply" not in train_names
    assert len(train_pairs) == 6


def test_build_train_pairs_uses_class_indices():
    cfg = load_experiment_config("configs/experiments/semantic_pointnet_baseline.yaml")
    labels = [label for _, label in build_train_pairs(cfg.dataset)]
    assert set(labels) == {0, 1, 2}


def test_build_train_pairs_keeps_same_basename_in_different_directories():
    dataset = _dataset(
        train=[LabeledCloud(path="train/shared.ply", label="pipe")],
        val=[LabeledCloud(path="val/shared.ply", label="pipe")],
    )
    assert build_train_pairs(dataset) == [(Path("data/train/shared.ply"), 0)]


def test_build_train_pairs_excludes_exact_train_val_overlap():
    dataset = _dataset(
        train=[
            LabeledCloud(path="train/shared.ply", label="pipe"),
            LabeledCloud(path="other/shared.ply", label="pipe"),
        ],
        val=[LabeledCloud(path="train/shared.ply", label="pipe")],
    )
    assert build_train_pairs(dataset) == [(Path("data/other/shared.ply"), 0)]


def test_build_val_pairs_uses_holdout_files():
    cfg = load_experiment_config("configs/experiments/semantic_pointnet_baseline.yaml")
    val_pairs = build_val_pairs(cfg.dataset)
    val_names = {path.name for path, _ in val_pairs}
    assert val_names == {"法兰3 - Cloud.ply", "弯头3- Cloud.ply", "直管3 - Cloud.ply"}
    assert {label for _, label in val_pairs} == {0, 1, 2}


def test_train_step_batch_samples_single_class_cloud():
    path = Path("pipe.ply")
    xyz = np.arange(12, dtype=np.float32).reshape(4, 3)
    pts, labels = _train_step_batch(
        train_pairs=[(path, 0)],
        cache={path: xyz},
        batch_points=6,
        mixed_fraction=0.0,
        delta=0.02,
        rng=np.random.default_rng(0),
    )
    assert pts.shape == (6, 3)
    assert pts.dtype == np.float32
    assert labels.tolist() == [0, 0, 0, 0, 0, 0]


def test_train_step_batch_does_not_use_unknown_as_mixed_source():
    valid_path = Path("pipe.ply")
    unknown_path = Path("unknown.ply")
    cache = {
        valid_path: np.zeros((4, 3), dtype=np.float32),
        unknown_path: np.ones((4, 3), dtype=np.float32),
    }
    pts, labels = _train_step_batch(
        train_pairs=[(valid_path, 0), (unknown_path, CLASS_UNKNOWN)],
        cache=cache,
        batch_points=4,
        mixed_fraction=1.0,
        delta=0.02,
        rng=np.random.default_rng(0),
    )
    assert pts.shape == (4, 3)
    assert set(labels.tolist()) == {0}


def test_validate_training_setup_rejects_unknown_train_label():
    with pytest.raises(ValueError, match="known source class"):
        validate_training_setup(
            train_pairs=[(Path("unknown.ply"), CLASS_UNKNOWN)],
            val_pairs=[(Path("pipe-val.ply"), 0)],
            epochs=1,
            batch_points=2,
            mixed_fraction=0.0,
            delta=0.02,
            lr=0.001,
            device_name="cpu",
        )


@pytest.mark.parametrize(
    ("train_pairs", "val_pairs", "match"),
    [
        ([], [(Path("val.ply"), 0)], "train split is empty"),
        ([(Path("train.ply"), 0)], [], "val split is empty"),
    ],
)
def test_validate_training_setup_rejects_empty_splits(train_pairs, val_pairs, match):
    with pytest.raises(ValueError, match=match):
        validate_training_setup(
            train_pairs=train_pairs,
            val_pairs=val_pairs,
            epochs=1,
            batch_points=2,
            mixed_fraction=0.0,
            delta=0.02,
            lr=0.001,
            device_name="cpu",
        )


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"epochs": 0}, "epochs"),
        ({"batch_points": 1}, "batch_points"),
        ({"mixed_fraction": -0.1}, "mixed_fraction"),
        ({"mixed_fraction": 1.1}, "mixed_fraction"),
        ({"delta": 0.0}, "delta"),
        ({"lr": 0.0}, "lr"),
    ],
)
def test_validate_training_setup_rejects_invalid_hyperparameters(overrides, match):
    params = {
        "train_pairs": [(Path("train.ply"), 0)],
        "val_pairs": [(Path("val.ply"), 0)],
        "epochs": 1,
        "batch_points": 2,
        "mixed_fraction": 0.0,
        "delta": 0.02,
        "lr": 0.001,
        "device_name": "cpu",
    }
    params.update(overrides)
    with pytest.raises(ValueError, match=match):
        validate_training_setup(**params)


def test_validate_training_setup_rejects_unavailable_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA requested"):
        validate_training_setup(
            train_pairs=[(Path("train.ply"), 0)],
            val_pairs=[(Path("val.ply"), 0)],
            epochs=1,
            batch_points=2,
            mixed_fraction=0.0,
            delta=0.02,
            lr=0.001,
            device_name="cuda",
        )


def test_checkpoint_payload_includes_training_metadata():
    payload = _checkpoint_payload(
        model_state={"weight": torch.tensor([1.0])},
        model_name="pointnet_seg",
        class_names=["pipe", "flange", "elbow", "unknown"],
        class_rgb=[(0, 120, 255), (255, 60, 60), (60, 200, 80), (160, 160, 160)],
        dataset_config=Path("configs/datasets/pipeline_semantic.yaml"),
        experiment_config=Path("configs/experiments/semantic_pointnet_baseline.yaml"),
        train_pairs=[(Path("train.ply"), 0)],
        val_pairs=[(Path("val.ply"), 0)],
        args={"d_feat": 64},
        best_val=0.25,
        best_epoch=3,
    )
    assert payload["checkpoint_version"] == 1
    assert payload["model_name"] == "pointnet_seg"
    assert payload["experiment_config"] == "configs/experiments/semantic_pointnet_baseline.yaml"
    assert payload["best_val"] == 0.25
    assert payload["best_epoch"] == 3
    assert payload["dataset_config"] == "configs/datasets/pipeline_semantic.yaml"
    assert payload["train_files"] == ["train.ply"]
    assert payload["val_files"] == ["val.ply"]
