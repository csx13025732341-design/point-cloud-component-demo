# tests/semantic_dl/test_constants.py
from pathlib import Path

import semantic_dl.constants as C


def test_class_names_order_matches_spec():
    assert C.CLASS_NAMES == ["pipe", "flange", "elbow", "unknown"]
    assert C.CLASS_PIPE == 0 and C.CLASS_FLANGE == 1
    assert C.CLASS_ELBOW == 2 and C.CLASS_UNKNOWN == 3


def test_training_files_exist_when_pointcloud_present():
    root = Path(__file__).resolve().parents[2]
    for rel in C.TRAINING_PLY_REL_PATHS:
        p = root / rel
        if not p.exists():
            continue
        assert p.suffix.lower() == ".ply"
        assert p.stat().st_size > 0


def test_training_label_per_file():
    for cls in C.TRAINING_LABELS:
        assert 0 <= cls <= 2
    assert len(C.TRAINING_LABELS) == len(C.TRAINING_PLY_REL_PATHS)
