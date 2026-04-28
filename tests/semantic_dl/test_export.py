import json
from pathlib import Path

import numpy as np

from semantic_dl.constants import CLASS_NAMES, CLASS_RGB
from semantic_dl.export_run import export_semantic_run


def test_export_writes_files(tmp_path: Path) -> None:
    xyz = np.random.randn(50, 3).astype(np.float32)
    labels = np.zeros((50,), dtype=np.int64)
    export_semantic_run(
        tmp_path / "case",
        xyz=xyz,
        labels=labels,
        class_names=CLASS_NAMES,
        class_rgb=CLASS_RGB,
        meta_extra={"checkpoint": "x.pt"},
    )
    assert (tmp_path / "case" / "colored_semantic.ply").exists()
    assert (tmp_path / "case" / "labels.npy").exists()
    meta = json.loads((tmp_path / "case" / "meta.json").read_text(encoding="utf-8"))
    assert meta["class_names"] == CLASS_NAMES
    assert meta["checkpoint"] == "x.pt"
    lbl = np.load(tmp_path / "case" / "labels.npy")
    assert lbl.dtype == np.int32
    assert lbl.shape == (50,)
