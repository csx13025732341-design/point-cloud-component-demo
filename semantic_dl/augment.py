from __future__ import annotations

import numpy as np


def augment_training_xyz(xyz: np.ndarray, seed: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts = np.array(xyz, dtype=np.float32, copy=True)
    # random rotation (Z major + small tilt)
    t = rng.uniform(-0.15, 0.15)
    c, s = np.cos(t), np.sin(t)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    ty = rng.uniform(-0.2, 0.2)
    cy, sy = np.cos(ty), np.sin(ty)
    Rx = np.array([[1, 0, 0], [0, cy, -sy], [0, sy, cy]], dtype=np.float32)
    R = Rx @ Rz
    pts = pts @ R.T
    # scale
    sc = rng.uniform(0.85, 1.15)
    pts *= sc
    # jitter + noise
    pts += rng.normal(0, 0.002, pts.shape).astype(np.float32)
    # dropout — preserve point count by resampling from kept subset
    keep = rng.random(pts.shape[0]) > 0.05
    if keep.sum() < 32:
        return pts
    kept = pts[keep]
    idx = rng.choice(kept.shape[0], size=pts.shape[0], replace=True)
    return kept[idx]
