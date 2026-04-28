# tests/semantic_dl/test_io_ply.py
from pathlib import Path

import numpy as np
import pytest

from semantic_dl.constants import TRAINING_PLY_REL_PATHS
from semantic_dl.io_ply import load_xyz


def test_load_xyz_shape_and_dtype():
    root = Path(__file__).resolve().parents[2]
    rel = TRAINING_PLY_REL_PATHS[0]
    path = root / rel
    if not path.exists():
        pytest.skip("PointCloudModel not in workspace")
    xyz = load_xyz(path)
    assert xyz.ndim == 2 and xyz.shape[1] == 3
    assert xyz.dtype == np.float32
    assert np.isfinite(xyz).all()
