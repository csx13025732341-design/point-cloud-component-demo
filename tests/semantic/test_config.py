from pathlib import Path
from typing import Any

import pytest
import yaml

from pipeline_points.semantic.config import (
    CLASS_ELBOW,
    CLASS_FLANGE,
    CLASS_NAMES,
    CLASS_PIPE,
    CLASS_UNKNOWN,
    load_dataset_config,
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


def _dataset_raw(**overrides: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "classes": ["pipe", "flange", "elbow", "unknown"],
        "colors": {
            "pipe": [0, 120, 255],
            "flange": [255, 60, 60],
            "elbow": [60, 200, 80],
            "unknown": [160, 160, 160],
        },
        "data_root": "data/raw/PointCloudModel",
        "train": [{"path": "pipe.ply", "label": "pipe"}],
        "val": [{"path": "flange.ply", "label": "flange"}],
        "test": [{"path": "case.ply"}],
    }
    raw.update(overrides)
    return raw


def _experiment_raw(dataset_path: Path, **overrides: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "dataset": str(dataset_path),
        "model": {"name": "pointnet_seg", "d_feat": 64},
        "train": {
            "epochs": 80,
            "batch_points": 16384,
            "mixed_fraction": 0.2,
            "delta": 0.02,
            "lr": 0.001,
            "seed": 0,
            "device": "cpu",
            "out_dir": "runs/semantic_pointnet_baseline",
        },
        "infer": {
            "window_size": 2.0,
            "stride": 1.5,
            "points_per_window": 8192,
            "voxel_size": 0.0,
            "output_dir": "outputs/semantic",
        },
    }
    raw.update(overrides)
    return raw


def _write_yaml(path: Path, raw: Any) -> Path:
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return path


def test_yaml_root_must_be_mapping(tmp_path: Path):
    dataset_path = tmp_path / "dataset.yaml"
    _write_yaml(dataset_path, ["not", "a", "mapping"])

    with pytest.raises(ValueError, match="YAML root must be a mapping"):
        load_dataset_config(dataset_path)


def test_dataset_classes_must_match_design(tmp_path: Path):
    dataset_path = _write_yaml(
        tmp_path / "dataset.yaml",
        _dataset_raw(classes=["pipe", "elbow", "flange", "unknown"]),
    )

    with pytest.raises(ValueError, match="classes must be"):
        load_dataset_config(dataset_path)


@pytest.mark.parametrize("split", ["train", "val"])
def test_dataset_rejects_unknown_labels(tmp_path: Path, split: str):
    raw = _dataset_raw()
    raw[split] = [{"path": "mystery.ply", "label": "mystery"}]
    dataset_path = _write_yaml(tmp_path / "dataset.yaml", raw)

    with pytest.raises(ValueError, match="unknown label 'mystery'"):
        load_dataset_config(dataset_path)


def test_experiment_rejects_unsupported_model(tmp_path: Path):
    dataset_path = _write_yaml(tmp_path / "dataset.yaml", _dataset_raw())
    experiment_path = _write_yaml(
        tmp_path / "experiment.yaml",
        _experiment_raw(dataset_path, model={"name": "other_model", "d_feat": 64}),
    )

    with pytest.raises(ValueError, match="only pointnet_seg is supported"):
        load_experiment_config(experiment_path)


def test_dataset_rejects_missing_color_key(tmp_path: Path):
    colors = _dataset_raw()["colors"]
    del colors["unknown"]
    dataset_path = _write_yaml(tmp_path / "dataset.yaml", _dataset_raw(colors=colors))

    with pytest.raises(ValueError, match="missing"):
        load_dataset_config(dataset_path)


def test_dataset_rejects_extra_color_key(tmp_path: Path):
    colors = _dataset_raw()["colors"]
    colors["extra"] = [1, 2, 3]
    dataset_path = _write_yaml(tmp_path / "dataset.yaml", _dataset_raw(colors=colors))

    with pytest.raises(ValueError, match="extra"):
        load_dataset_config(dataset_path)


def test_dataset_rejects_wrong_color_length(tmp_path: Path):
    colors = _dataset_raw()["colors"]
    colors["pipe"] = [0, 120]
    dataset_path = _write_yaml(tmp_path / "dataset.yaml", _dataset_raw(colors=colors))

    with pytest.raises(ValueError, match="exactly 3"):
        load_dataset_config(dataset_path)


def test_dataset_rejects_color_channel_out_of_range(tmp_path: Path):
    colors = _dataset_raw()["colors"]
    colors["pipe"] = [0, 120, 256]
    dataset_path = _write_yaml(tmp_path / "dataset.yaml", _dataset_raw(colors=colors))

    with pytest.raises(ValueError, match="0..255"):
        load_dataset_config(dataset_path)


@pytest.mark.parametrize("channel", [1.5, "1", True])
def test_dataset_rejects_non_integer_color_channels(tmp_path: Path, channel: Any):
    colors = _dataset_raw()["colors"]
    colors["pipe"] = [0, 120, channel]
    dataset_path = _write_yaml(tmp_path / "dataset.yaml", _dataset_raw(colors=colors))

    with pytest.raises(ValueError, match="integer"):
        load_dataset_config(dataset_path)
