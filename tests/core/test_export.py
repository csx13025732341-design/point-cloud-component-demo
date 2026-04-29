import json
from pathlib import Path

import numpy as np
import pytest

from pipeline_points.core.export import export_semantic_run


CLASS_NAMES = ["pipe", "flange", "elbow", "unknown"]
CLASS_RGB = [(0, 120, 255), (255, 60, 60), (60, 200, 80), (160, 160, 160)]


def test_export_semantic_run_writes_expected_files(tmp_path: Path):
    xyz = np.random.randn(8, 3).astype(np.float32)
    labels = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64)
    export_semantic_run(
        tmp_path / "case",
        xyz=xyz,
        labels=labels,
        class_names=CLASS_NAMES,
        class_rgb=CLASS_RGB,
        meta_extra={"checkpoint": "runs/x/checkpoint.pt"},
    )

    assert (tmp_path / "case/colored_semantic.ply").is_file()
    assert (tmp_path / "case/labels.npy").is_file()
    meta = json.loads((tmp_path / "case/meta.json").read_text(encoding="utf-8"))
    assert meta["class_names"] == CLASS_NAMES
    assert meta["checkpoint"] == "runs/x/checkpoint.pt"
    assert np.load(tmp_path / "case/labels.npy").dtype == np.int32


def test_export_semantic_run_allows_empty_labels(tmp_path: Path):
    export_semantic_run(
        tmp_path / "empty",
        xyz=np.zeros((0, 3), dtype=np.float32),
        labels=np.zeros((0,), dtype=np.int64),
        class_names=CLASS_NAMES,
        class_rgb=CLASS_RGB,
    )

    assert (tmp_path / "empty/colored_semantic.ply").is_file()
    assert np.load(tmp_path / "empty/labels.npy").shape == (0,)


@pytest.mark.parametrize(
    "labels",
    [
        np.array([4], dtype=np.int64),
        np.array([-1], dtype=np.int64),
    ],
)
def test_export_semantic_run_rejects_labels_out_of_range(
    tmp_path: Path, labels: np.ndarray
):
    xyz = np.zeros((1, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="labels out of range"):
        export_semantic_run(
            tmp_path / "bad",
            xyz=xyz,
            labels=labels,
            class_names=CLASS_NAMES,
            class_rgb=CLASS_RGB,
        )


def test_export_semantic_run_rejects_labels_length_mismatch(tmp_path: Path):
    xyz = np.zeros((2, 3), dtype=np.float32)
    labels = np.zeros((1,), dtype=np.int64)
    with pytest.raises(ValueError, match="labels length"):
        export_semantic_run(
            tmp_path / "bad",
            xyz=xyz,
            labels=labels,
            class_names=CLASS_NAMES,
            class_rgb=CLASS_RGB,
        )


def test_export_semantic_run_rejects_class_metadata_length_mismatch(tmp_path: Path):
    xyz = np.zeros((1, 3), dtype=np.float32)
    labels = np.zeros((1,), dtype=np.int64)
    with pytest.raises(ValueError, match="class_names length"):
        export_semantic_run(
            tmp_path / "bad",
            xyz=xyz,
            labels=labels,
            class_names=CLASS_NAMES[:-1],
            class_rgb=CLASS_RGB,
        )


def test_export_semantic_run_meta_extra_can_override_reserved_fields(tmp_path: Path):
    export_semantic_run(
        tmp_path / "override",
        xyz=np.zeros((1, 3), dtype=np.float32),
        labels=np.zeros((1,), dtype=np.int64),
        class_names=CLASS_NAMES,
        class_rgb=CLASS_RGB,
        meta_extra={"class_names": ["custom"]},
    )

    meta = json.loads((tmp_path / "override/meta.json").read_text(encoding="utf-8"))
    assert meta["class_names"] == ["custom"]
