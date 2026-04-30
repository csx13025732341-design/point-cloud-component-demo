from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LabelSchema:
    class_names: list[str]
    class_rgb: list[tuple[int, int, int]]

    @property
    def class_to_index(self) -> dict[str, int]:
        return {name: idx for idx, name in enumerate(self.class_names)}


@dataclass(frozen=True)
class LabeledPointCloud:
    path: Path
    semantic_label: str


@dataclass(frozen=True)
class DatasetSplit:
    train: list[LabeledPointCloud]
    val: list[LabeledPointCloud]
    test: list[Path]


@dataclass(frozen=True)
class PointCloudBatch:
    xyz: np.ndarray
    labels: np.ndarray
    cloud_path: Path


@dataclass(frozen=True)
class MethodPrediction:
    labels: np.ndarray
    confidence: np.ndarray | None
    meta: dict[str, Any]


@dataclass(frozen=True)
class EvaluationResult:
    overall_acc: float
    mean_class_acc: float
    miou: float
    class_iou: dict[str, float]
    class_acc: dict[str, float]
    confusion_matrix: np.ndarray

