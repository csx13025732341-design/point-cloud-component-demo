from pathlib import Path

import numpy as np
import pytest

from pipeline_points.core.io_ply import load_xyz, save_colored_ply


def test_load_xyz_shape_and_dtype():
    path = Path("data/raw/PointCloudModel/弯头1 - Cloud.ply")
    if not path.exists():
        pytest.skip("local point cloud data is not present")
    xyz = load_xyz(path)
    assert xyz.ndim == 2
    assert xyz.shape[1] == 3
    assert xyz.dtype == np.float32
    assert np.isfinite(xyz).all()


def test_save_colored_ply_writes_file(tmp_path: Path):
    xyz = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
    rgb = np.array([[255, 0, 0], [0, 255, 0]], dtype=np.uint8)
    out = tmp_path / "colored.ply"
    save_colored_ply(out, xyz, rgb)
    assert out.is_file()
    assert out.stat().st_size > 0
