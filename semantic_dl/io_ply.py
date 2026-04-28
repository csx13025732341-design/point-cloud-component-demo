from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d


def load_xyz(path: str | Path) -> np.ndarray:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    pc = o3d.io.read_point_cloud(str(p))
    if len(pc.points) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    xyz = np.asarray(pc.points, dtype=np.float64).astype(np.float32, copy=False)
    return xyz


def save_colored_ply(
    path: str | Path,
    xyz: np.ndarray,
    rgb_uint8: np.ndarray,
) -> None:
    """xyz (N,3) float32; rgb_uint8 (N,3) uint8."""
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    pc.colors = o3d.utility.Vector3dVector((rgb_uint8.astype(np.float64) / 255.0))
    o3d.io.write_point_cloud(str(path), pc)
