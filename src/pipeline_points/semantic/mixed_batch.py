from __future__ import annotations

import numpy as np

from pipeline_points.semantic.config import CLASS_UNKNOWN


def merge_two_clouds_with_boundary_unknown(
    xyz_a: np.ndarray,
    class_a: int,
    xyz_b: np.ndarray,
    class_b: int,
    *,
    delta: float,
    max_points: int,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if class_a == class_b:
        raise ValueError("need two distinct classes")
    ca = np.array(xyz_a, dtype=np.float32, copy=False)
    cb = np.array(xyz_b, dtype=np.float32, copy=False)
    if ca.ndim != 2 or ca.shape[1] != 3 or cb.ndim != 2 or cb.shape[1] != 3:
        raise ValueError("both clouds must be shaped (N, 3)")

    def subsample(x: np.ndarray, n: int) -> np.ndarray:
        if x.shape[0] <= n:
            return x
        idx = rng.choice(x.shape[0], size=n, replace=False)
        return x[idx]

    half = max_points // 2
    ca = subsample(ca, half)
    cb = subsample(cb, half)
    amax = ca.max(0)
    bmin_x = float(cb[:, 0].min())
    target_b_min = amax[0] + 2.0 * float(delta)
    cb = cb.copy()
    cb[:, 0] += target_b_min - bmin_x

    plane_x = 0.5 * float(amax[0] + cb[:, 0].min())
    pts = np.concatenate([ca, cb], axis=0)
    lbl = np.empty((pts.shape[0],), dtype=np.int64)
    lbl[: ca.shape[0]] = class_a
    lbl[ca.shape[0] :] = class_b
    lbl[np.abs(pts[:, 0] - plane_x) <= float(delta)] = CLASS_UNKNOWN
    return pts, lbl
