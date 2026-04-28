from __future__ import annotations

import numpy as np


def sample_points(xyz: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    x = np.asarray(xyz, dtype=np.float32, copy=False)
    if x.shape[0] >= n:
        idx = rng.choice(x.shape[0], size=n, replace=False)
        return x[idx]
    # pad with replacement if too small
    idx = rng.choice(x.shape[0], size=n, replace=True)
    return x[idx]
