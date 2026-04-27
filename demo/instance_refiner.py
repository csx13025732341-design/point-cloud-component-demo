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
        distances = np.asarray(
            [np.linalg.norm(fragment_center - center) for center in large_centroids],
            dtype=float,
        )
        nearest_idx = int(np.argmin(distances))
        nearest_distance = float(distances[nearest_idx])
        nearest_scale = _component_scale(points, merged[nearest_idx], large_centroids[nearest_idx])

        # Only absorb tiny fragments when they are spatially close enough.
        max_merge_distance = max(nearest_scale * 3.0, 1e-6)
        if nearest_distance <= max_merge_distance:
            merged[nearest_idx] = np.unique(np.concatenate([merged[nearest_idx], fragment])).astype(np.int64)
            large_centroids[nearest_idx] = _centroid(points, merged[nearest_idx])
        else:
            merged.append(fragment.copy())
            large_centroids.append(fragment_center)
    return merged


def _split_oversized_candidates(
    points: np.ndarray,
    candidates: list[np.ndarray],
    min_points: int,
) -> list[np.ndarray]:
    if not candidates:
        return []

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
        order = np.argsort(axis_values)
        sorted_values = axis_values[order]
        if len(sorted_values) < 2:
            split_results.append(np.asarray(indices, dtype=np.int64))
            continue

        gaps = np.diff(sorted_values)
        largest_gap_idx = int(np.argmax(gaps))
        largest_gap = float(gaps[largest_gap_idx])
        typical_gap = float(np.median(gaps))
        gap_threshold = max(typical_gap * 5.0, float(axis_spreads[dominant_axis]) * 0.05)
        if largest_gap <= gap_threshold:
            split_results.append(np.asarray(indices, dtype=np.int64))
            continue

        threshold = float((sorted_values[largest_gap_idx] + sorted_values[largest_gap_idx + 1]) * 0.5)
        left_mask = axis_values <= threshold
        right_mask = axis_values > threshold
        left = indices[left_mask]
        right = indices[right_mask]
        smaller_side = min(len(left), len(right))
        split_balance = float(smaller_side) / float(len(indices))
        min_split_balance = 0.2
        if len(left) >= min_points and len(right) >= min_points and split_balance >= min_split_balance:
            split_results.append(np.asarray(left, dtype=np.int64))
            split_results.append(np.asarray(right, dtype=np.int64))
        else:
            split_results.append(np.asarray(indices, dtype=np.int64))
    return split_results


def _centroid(points: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return points[indices].mean(axis=0)


def _component_scale(points: np.ndarray, indices: np.ndarray, centroid: np.ndarray) -> float:
    if len(indices) <= 1:
        return 0.0
    distances = np.linalg.norm(points[indices] - centroid, axis=1)
    return float(np.percentile(distances, 90))
