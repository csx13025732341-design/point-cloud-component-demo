from pipeline_points.semantic.config import (
    CLASS_ELBOW,
    CLASS_FLANGE,
    CLASS_NAMES,
    CLASS_PIPE,
    CLASS_UNKNOWN,
    load_experiment_config,
)


def test_class_indices_match_design():
    assert CLASS_NAMES == ["pipe", "flange", "elbow", "unknown"]
    assert CLASS_PIPE == 0
    assert CLASS_FLANGE == 1
    assert CLASS_ELBOW == 2
    assert CLASS_UNKNOWN == 3


def test_load_baseline_experiment_config():
    cfg = load_experiment_config("configs/experiments/semantic_pointnet_baseline.yaml")
    assert cfg.dataset.classes == CLASS_NAMES
    assert cfg.dataset.class_to_index["pipe"] == 0
    assert len(cfg.dataset.train) == 9
    assert len(cfg.dataset.val) == 3
    assert len(cfg.dataset.test) == 3
    assert cfg.model.d_feat == 64
    assert cfg.train.batch_points == 16384
    assert cfg.infer.points_per_window == 8192
