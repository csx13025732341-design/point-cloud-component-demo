import numpy as np
import pytest

from pipeline_points.semantic.config import load_experiment_config
from pipeline_points.semantic.dataset import label_index, sample_points


def test_sample_points_returns_requested_count():
    rng = np.random.default_rng(0)
    xyz = np.arange(15, dtype=np.float32).reshape(5, 3)
    out = sample_points(xyz, 8, rng)
    assert out.shape == (8, 3)
    assert out.dtype == np.float32


def test_sample_points_rejects_empty_cloud():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="empty cloud"):
        sample_points(np.zeros((0, 3), dtype=np.float32), 8, rng)


def test_sample_points_rejects_non_positive_count():
    rng = np.random.default_rng(0)
    xyz = np.arange(15, dtype=np.float32).reshape(5, 3)
    with pytest.raises(ValueError, match="positive"):
        sample_points(xyz, 0, rng)


def test_sample_points_rejects_invalid_shape():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match=r"\(N, 3\)"):
        sample_points(np.zeros((5, 2), dtype=np.float32), 4, rng)


def test_label_index_uses_config_mapping():
    cfg = load_experiment_config("configs/experiments/semantic_pointnet_baseline.yaml")
    assert label_index(cfg.dataset, "pipe") == 0
    assert label_index(cfg.dataset, "flange") == 1
    assert label_index(cfg.dataset, "elbow") == 2


def test_label_index_rejects_unknown_label():
    cfg = load_experiment_config("configs/experiments/semantic_pointnet_baseline.yaml")
    with pytest.raises(ValueError, match="unknown label"):
        label_index(cfg.dataset, "valve")
