from __future__ import annotations

import numpy as np

from pipeline_points.semantic.config import CLASS_UNKNOWN


def _validate_source_class(name: str, value: int) -> None:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer class id")
    if not 0 <= int(value) < CLASS_UNKNOWN:
        raise ValueError(f"{name} must be in range 0..{CLASS_UNKNOWN - 1}")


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
    _validate_source_class("class_a", class_a)
    _validate_source_class("class_b", class_b)
    if class_a == class_b:
        raise ValueError("need two distinct classes")
    if delta <= 0:
        raise ValueError("delta must be positive")
    if max_points < 2:
        raise ValueError("max_points must be at least 2")

    ca = np.asarray(xyz_a, dtype=np.float32)
    cb = np.asarray(xyz_b, dtype=np.float32)
    if ca.ndim != 2 or ca.shape[1] != 3 or cb.ndim != 2 or cb.shape[1] != 3:
        raise ValueError("both clouds must be shaped (N, 3)")
    if ca.shape[0] == 0 or cb.shape[0] == 0:
        raise ValueError("both clouds must be non-empty")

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
