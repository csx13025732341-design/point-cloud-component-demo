import json
from pathlib import Path

import numpy as np

from pipeline_points.core.export import export_semantic_run


def test_export_semantic_run_writes_expected_files(tmp_path: Path):
    xyz = np.random.randn(8, 3).astype(np.float32)
    labels = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64)
    export_semantic_run(
        tmp_path / "case",
        xyz=xyz,
        labels=labels,
        class_names=["pipe", "flange", "elbow", "unknown"],
        class_rgb=[(0, 120, 255), (255, 60, 60), (60, 200, 80), (160, 160, 160)],
        meta_extra={"checkpoint": "runs/x/checkpoint.pt"},
    )

    assert (tmp_path / "case/colored_semantic.ply").is_file()
    assert (tmp_path / "case/labels.npy").is_file()
    meta = json.loads((tmp_path / "case/meta.json").read_text(encoding="utf-8"))
    assert meta["class_names"] == ["pipe", "flange", "elbow", "unknown"]
    assert meta["checkpoint"] == "runs/x/checkpoint.pt"
    assert np.load(tmp_path / "case/labels.npy").dtype == np.int32
