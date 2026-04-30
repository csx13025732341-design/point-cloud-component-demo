from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from pipeline_points.segmentation.domain import MethodPrediction
from pipeline_points.segmentation.ports import DatasetAdapter, MethodAdapter


class GeometryHeuristicAdapter(MethodAdapter):
    method_name = "geometry"

    def __init__(self, config: dict[str, Any]) -> None:
        self._config = config

    def fit(self, dataset: DatasetAdapter) -> dict[str, Any]:
        # Geometry baseline is rule-based; no trainable weights.
        return {"trained": False, "rule": "radial_profile_threshold"}

    def predict(self, xyz: np.ndarray) -> MethodPrediction:
        pts = np.asarray(xyz, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError("xyz must be shaped (N, 3)")
        if pts.shape[0] == 0:
            return MethodPrediction(
                labels=np.zeros((0,), dtype=np.int64),
                confidence=np.zeros((0, 3), dtype=np.float32),
                meta={"method": self.method_name},
            )

        center = pts.mean(axis=0, keepdims=True)
        centered = pts - center
        radial = np.linalg.norm(centered[:, :2], axis=1)
        z = centered[:, 2]
        r_q1, r_q2 = np.quantile(radial, [0.33, 0.66])
        z_span = float(z.max() - z.min()) + 1e-8

        labels = np.zeros((pts.shape[0],), dtype=np.int64)
        labels[radial < r_q1] = 1  # pipe
        labels[radial > r_q2] = 0  # flange
        bend_mask = np.abs(z - z.mean()) > 0.2 * z_span
        labels[bend_mask] = 2  # elbow

        conf = np.zeros((pts.shape[0], 3), dtype=np.float32)
        conf[np.arange(pts.shape[0]), labels] = 1.0
        return MethodPrediction(
            labels=labels,
            confidence=conf,
            meta={"method": self.method_name},
        )

    def save(self, output_dir: Path) -> Path | None:
        return None

    def load(self, checkpoint: Path) -> None:
        return None

