from __future__ import annotations

import numpy as np


def refine_instances(
    points: np.ndarray,
    candidates: list[np.ndarray],
    min_points: int,
) -> list[np.ndarray]:
    refined = _merge_tiny_fragments(points, candidates, min_points)
    refined = _split_oversized_candidates(points, refined, min_points)
    return [np.asarray(indices, dtype=np.int64) for indices in refined if len(indices) > 0]


def _merge_tiny_fragments(
    points: np.ndarray,
    candidates: list[np.ndarray],
    min_points: int,
) -> list[np.ndarray]:
    if not candidates:
        return []

    normalized = [np.asarray(indices, dtype=np.int64) for indices in candidates]
    large = [indices for indices in normalized if len(indices) >= min_points]
    tiny = [indices for indices in normalized if len(indices) < min_points]
    if not tiny or not large:
        return normalized

    merged = [indices.copy() for indices in large]
    large_centroids = [_centroid(points, indices) for indices in merged]
    for fragment in tiny:
        fragment_center = _centroid(points, fragment)
        nearest_idx = int(
            np.argmin([np.linalg.norm(fragment_center - center) for center in large_centroids])
        )
        merged[nearest_idx] = np.unique(np.concatenate([merged[nearest_idx], fragment])).astype(np.int64)
        large_centroids[nearest_idx] = _centroid(points, merged[nearest_idx])
    return merged


def _split_oversized_candidates(
    points: np.ndarray,
    candidates: list[np.ndarray],
    min_points: int,
) -> list[np.ndarray]:
    if len(candidates) != 1:
        return [np.asarray(indices, dtype=np.int64) for indices in candidates]

    split_results: list[np.ndarray] = []
    oversized_threshold = max(min_points * 4, 200)
    for indices in candidates:
        if len(indices) < oversized_threshold:
            split_results.append(np.asarray(indices, dtype=np.int64))
            continue

        cluster_points = points[indices]
        axis_spreads = np.ptp(cluster_points, axis=0)
        dominant_axis = int(np.argmax(axis_spreads))
        if float(axis_spreads[dominant_axis]) <= 0.0:
            split_results.append(np.asarray(indices, dtype=np.int64))
            continue

        axis_values = cluster_points[:, dominant_axis]
        threshold = float(np.median(axis_values))
        left_mask = axis_values <= threshold
        right_mask = ~left_mask
        left = indices[left_mask]
        right = indices[right_mask]
        if len(left) >= min_points and len(right) >= min_points:
            split_results.append(np.asarray(left, dtype=np.int64))
            split_results.append(np.asarray(right, dtype=np.int64))
        else:
            split_results.append(np.asarray(indices, dtype=np.int64))
    return split_results


def _centroid(points: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return points[indices].mean(axis=0)
