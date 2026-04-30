from pathlib import Path

import numpy as np
import pytest

from pipeline_points.core.io_ply import load_xyz, save_colored_ply


def _write_ascii_ply(path: Path, vertices: list[tuple[float, float, float]]) -> None:
    body = "\n".join(f"{x} {y} {z}" for x, y, z in vertices)
    if body:
        body += "\n"
    path.write_text(
        "\n".join(
            [
                "ply",
                "format ascii 1.0",
                f"element vertex {len(vertices)}",
                "property float x",
                "property float y",
                "property float z",
                "end_header",
                body,
            ]
        ),
        encoding="utf-8",
    )


def test_load_xyz_shape_and_dtype():
    path = Path("data/raw/PointCloudModel/elbow1 - Cloud.ply")
    if not path.exists():
        pytest.skip("local point cloud data is not present")
    xyz = load_xyz(path)
    assert xyz.ndim == 2
    assert xyz.shape[1] == 3
    assert xyz.dtype == np.float32
    assert np.isfinite(xyz).all()


def test_load_xyz_reads_temporary_ply_as_float32(tmp_path: Path):
    path = tmp_path / "tiny.ply"
    _write_ascii_ply(path, [(0.0, 1.5, 2.25), (3.0, 4.5, 5.25)])
    xyz = load_xyz(path)
    assert xyz.shape == (2, 3)
    assert xyz.dtype == np.float32
    np.testing.assert_allclose(
        xyz,
        np.array([[0.0, 1.5, 2.25], [3.0, 4.5, 5.25]], dtype=np.float32),
    )


def test_load_xyz_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_xyz(tmp_path / "missing.ply")


def test_load_xyz_empty_point_cloud_returns_empty_xyz(tmp_path: Path):
    path = tmp_path / "empty.ply"
    _write_ascii_ply(path, [])
    xyz = load_xyz(path)
    assert xyz.shape == (0, 3)
    assert xyz.dtype == np.float32


def test_save_colored_ply_writes_file(tmp_path: Path):
    xyz = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
    rgb = np.array([[255, 0, 0], [0, 255, 0]], dtype=np.uint8)
    out = tmp_path / "colored.ply"
    save_colored_ply(out, xyz, rgb)
    assert out.is_file()
    assert out.stat().st_size > 0


@pytest.mark.parametrize(
    "rgb",
    [
        np.array([[-1, 0, 0]], dtype=np.int64),
        np.array([[300, 0, 0]], dtype=np.int64),
    ],
)
def test_save_colored_ply_rejects_out_of_range_colors(tmp_path: Path, rgb: np.ndarray):
    xyz = np.array([[0, 0, 0]], dtype=np.float32)
    with pytest.raises(ValueError, match="0..255"):
        save_colored_ply(tmp_path / "bad.ply", xyz, rgb)


def test_save_colored_ply_rejects_non_integer_colors(tmp_path: Path):
    xyz = np.array([[0, 0, 0]], dtype=np.float32)
    rgb = np.array([[127.5, 0, 0]], dtype=np.float32)
    with pytest.raises(ValueError, match="integer"):
        save_colored_ply(tmp_path / "bad.ply", xyz, rgb)
