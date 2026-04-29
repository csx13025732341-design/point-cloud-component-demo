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
    return np.asarray(pc.points, dtype=np.float64).astype(np.float32, copy=False)


def save_colored_ply(path: str | Path, xyz: np.ndarray, rgb_uint8: np.ndarray) -> None:
    pts = np.asarray(xyz, dtype=np.float32)
    rgb = np.asarray(rgb_uint8, dtype=np.uint8)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("xyz must be shaped (N, 3)")
    if rgb.shape != pts.shape:
        raise ValueError("rgb_uint8 must be shaped (N, 3)")

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    pc.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64) / 255.0)
    o3d.io.write_point_cloud(str(p), pc)
