from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d

from demo.models import PointCloudData


def load_point_cloud(path: str | Path) -> PointCloudData:
    source_path = Path(path)
    if not source_path.exists():
        raise FileNotFoundError(f"Input point cloud does not exist: {source_path}")

    cloud = o3d.io.read_point_cloud(str(source_path))
    points = np.asarray(cloud.points, dtype=np.float64)
    if points.size == 0:
        raise ValueError(f"PLY has no readable vertices: {source_path}")

    return PointCloudData(
        points=points,
        original_indices=np.arange(len(points), dtype=np.int64),
        source_path=source_path,
    )


def to_open3d_cloud(points: np.ndarray, colors: np.ndarray | None = None) -> o3d.geometry.PointCloud:
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    if colors is not None:
        cloud.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
    return cloud


def write_point_cloud(path: str | Path, points: np.ndarray, colors: np.ndarray | None = None) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    cloud = to_open3d_cloud(points, colors)
    ok = o3d.io.write_point_cloud(str(target), cloud, write_ascii=True)
    if not ok:
        raise RuntimeError(f"Failed to write point cloud: {target}")
