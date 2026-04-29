from __future__ import annotations

import numpy as np

from pipeline_points.semantic.config import DatasetConfig


def sample_points(xyz: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    x = np.asarray(xyz, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("xyz must be shaped (N, 3)")
    if n <= 0:
        raise ValueError("n must be positive")
    if x.shape[0] == 0:
        raise ValueError("cannot sample from an empty cloud")
    replace = x.shape[0] < n
    idx = rng.choice(x.shape[0], size=n, replace=replace)
    return x[idx]


def label_index(dataset: DatasetConfig, label: str) -> int:
    try:
        return dataset.class_to_index[label]
    except KeyError as e:
        raise ValueError(f"unknown label {label!r}") from e
