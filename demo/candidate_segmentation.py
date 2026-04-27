from __future__ import annotations

import numpy as np

from demo.models import PointCloudData, SegmentationParams
from demo.point_io import to_open3d_cloud


def segment_candidates(data: PointCloudData, params: SegmentationParams) -> list[np.ndarray]:
    cloud = to_open3d_cloud(data.points)
    labels = np.asarray(
        cloud.cluster_dbscan(
            eps=params.cluster_eps,
            min_points=params.min_cluster_points,
            print_progress=False,
        ),
        dtype=np.int64,
    )
    candidates = _extract_candidate_indices(labels, params.min_cluster_points)

    if len(candidates) == 1 and _is_oversized_candidate(candidates[0], len(labels)):
        refined = _refine_single_candidate(
            data.points,
            candidates[0],
            max(params.cluster_eps * 0.35, 1.0),
            max(20, params.min_cluster_points // 2),
        )
        if len(refined) > 1:
            candidates = refined

    if not candidates:
        raise ValueError("No candidate components were found")

    return candidates


def _extract_candidate_indices(labels: np.ndarray, min_points: int) -> list[np.ndarray]:
    candidates: list[np.ndarray] = []
    for label in sorted(set(labels.tolist())):
        if label < 0:
            continue
        local_indices = np.flatnonzero(labels == label)
        if len(local_indices) >= min_points:
            candidates.append(local_indices)
    return candidates


def _is_oversized_candidate(indices: np.ndarray, total_points: int) -> bool:
    if total_points <= 0:
        return False
    return len(indices) >= max(120, int(total_points * 0.85))


def _refine_single_candidate(
    all_points: np.ndarray,
    indices: np.ndarray,
    eps: float,
    min_points: int,
) -> list[np.ndarray]:
    if len(indices) < max(min_points * 2, 120):
        return [indices]
    sub_cloud = to_open3d_cloud(all_points[indices])
    sub_labels = np.asarray(
        sub_cloud.cluster_dbscan(
            eps=eps,
            min_points=min_points,
            print_progress=False,
        ),
        dtype=np.int64,
    )
    refined_local = _extract_candidate_indices(sub_labels, min_points)
    if len(refined_local) <= 1:
        return [indices]
    return [indices[local] for local in refined_local]
