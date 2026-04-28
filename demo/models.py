from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

ComponentType = Literal["pipe", "flange", "elbow", "unknown"]


@dataclass(frozen=True)
class SegmentationParams:
    voxel_size: float = 5.0
    normal_radius: float = 20.0
    cluster_eps: float = 35.0
    min_cluster_points: int = 80
    confidence_threshold: float = 0.15
    max_nn: int = 30
    # Skeleton-first topology split: slightly stricter defaults reduce flange/elbow adhesion.
    topology_direction_deg: float = 22.0
    topology_radius_jump: float = 1.28


@dataclass
class PointCloudData:
    points: np.ndarray
    original_indices: np.ndarray
    source_path: Path


@dataclass
class CandidateFeatures:
    point_count: int
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    centroid: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    length: float
    width: float
    height: float
    elongation: float
    flatness: float
    compactness: float
    radius_mean: float
    radius_std: float
    direction_change: float = 0.0


@dataclass
class ComponentCandidate:
    component_id: int
    point_indices: np.ndarray
    component_type: ComponentType
    confidence: float
    features: CandidateFeatures
    scores: dict[str, float] = field(default_factory=dict)
    neighbors: list[int] = field(default_factory=list)
