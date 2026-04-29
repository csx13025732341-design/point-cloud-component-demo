import numpy as np
from pathlib import Path

from pipeline_points.semantic.config import load_experiment_config
from pipeline_points.semantic.train import (
    _train_step_batch,
    build_train_pairs,
    build_val_pairs,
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
