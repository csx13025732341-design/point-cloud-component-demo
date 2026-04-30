from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d


def _write_ascii_colored_ply(path: Path, pts: np.ndarray, rgb: np.ndarray) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {pts.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        if pts.shape[0] == 0:
            return
        data = np.concatenate([pts.astype(np.float32), rgb.astype(np.uint8)], axis=1)
        np.savetxt(f, data, fmt=["%.6f", "%.6f", "%.6f", "%d", "%d", "%d"])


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
    rgb_raw = np.asarray(rgb_uint8)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("xyz must be shaped (N, 3)")
    if rgb_raw.shape != pts.shape:
        raise ValueError("rgb_uint8 must be shaped (N, 3)")
    if not (
        np.issubdtype(rgb_raw.dtype, np.integer)
        or np.issubdtype(rgb_raw.dtype, np.floating)
    ):
        raise ValueError("rgb_uint8 must contain numeric integer values")
    if not np.isfinite(rgb_raw).all():
        raise ValueError("rgb_uint8 must contain finite integer values")
    if not np.equal(rgb_raw, np.floor(rgb_raw)).all():
        raise ValueError("rgb_uint8 must contain integer values")
    if ((rgb_raw < 0) | (rgb_raw > 255)).any():
        raise ValueError("rgb_uint8 values must be in range 0..255")

    rgb = rgb_raw.astype(np.uint8)

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if pts.shape[0] == 0:
        p.write_text(
            "\n".join(
                [
                    "ply",
                    "format ascii 1.0",
                    "element vertex 0",
                    "property float x",
                    "property float y",
                    "property float z",
                    "property uchar red",
                    "property uchar green",
                    "property uchar blue",
                    "end_header",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        return

    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    pc.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64) / 255.0)
    ok = o3d.io.write_point_cloud(str(p), pc)
    if not ok:
        # Open3D may fail silently on some Windows/non-ASCII paths; fallback to ASCII PLY.
        _write_ascii_colored_ply(p, pts, rgb)
