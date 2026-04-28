from __future__ import annotations

import numpy as np

# Merge tiny fragments only when local elongation axes roughly align (less adhesion).
_MERGE_MAX_ANGLE_DEG = 32.0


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
    large_dirs = [_merge_direction(points, indices) for indices in merged]
    for fragment in tiny:
        fragment_center = _centroid(points, fragment)
        fragment_dir = _merge_direction(points, fragment)
        distances = np.asarray(
            [np.linalg.norm(fragment_center - center) for center in large_centroids],
            dtype=float,
        )
        nearest_idx = int(np.argmin(distances))
        nearest_distance = float(distances[nearest_idx])
        nearest_scale = _component_scale(points, merged[nearest_idx], large_centroids[nearest_idx])
        merge_angle = _angle_between_dirs_deg(large_dirs[nearest_idx], fragment_dir)

        # Only absorb tiny fragments when they are spatially close enough.
        max_merge_distance = max(nearest_scale * 3.0, 1e-6)
        directions_compatible = merge_angle <= _MERGE_MAX_ANGLE_DEG
        if nearest_distance <= max_merge_distance and directions_compatible:
            merged[nearest_idx] = np.unique(np.concatenate([merged[nearest_idx], fragment])).astype(np.int64)
            large_centroids[nearest_idx] = _centroid(points, merged[nearest_idx])
            large_dirs[nearest_idx] = _merge_direction(points, merged[nearest_idx])
        else:
            merged.append(fragment.copy())
            large_centroids.append(fragment_center)
            large_dirs.append(fragment_dir)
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


def _merge_direction(points: np.ndarray, indices: np.ndarray) -> np.ndarray:
    coords = np.asarray(points[indices, :3], dtype=float)
    if len(coords) < 2:
        return np.array([1.0, 0.0, 0.0], dtype=float)
    if len(coords) <= 5:
        return _short_segment_direction(coords)
    return _principal_direction(coords)


def _short_segment_direction(coords: np.ndarray) -> np.ndarray:
    best_vec = coords[1] - coords[0]
    best_norm = float(np.linalg.norm(best_vec))
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            vec = coords[j] - coords[i]
            norm = float(np.linalg.norm(vec))
            if norm > best_norm:
                best_norm = norm
                best_vec = vec
    if best_norm <= 1e-9 or not np.isfinite(best_norm):
        return np.array([1.0, 0.0, 0.0], dtype=float)
    return best_vec / best_norm


def _principal_direction(coords: np.ndarray) -> np.ndarray:
    points_xyz = np.asarray(coords[:, :3], dtype=float)
    if len(points_xyz) < 2:
        return np.array([1.0, 0.0, 0.0], dtype=float)
    centered = points_xyz - points_xyz.mean(axis=0)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    direction = np.asarray(vh[0], dtype=float)
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-9 or not np.isfinite(norm):
        return np.array([1.0, 0.0, 0.0], dtype=float)
    return direction / norm


def _angle_between_dirs_deg(dir_a: np.ndarray, dir_b: np.ndarray) -> float:
    a = np.asarray(dir_a, dtype=float)
    b = np.asarray(dir_b, dtype=float)
    a_norm = float(np.linalg.norm(a))
    b_norm = float(np.linalg.norm(b))
    if a_norm <= 1e-9 or b_norm <= 1e-9:
        return float("inf")
    a = a / a_norm
    b = b / b_norm
    dot = float(np.clip(np.abs(np.dot(a, b)), -1.0, 1.0))
    angle = float(np.degrees(np.arccos(dot)))
    return angle if np.isfinite(angle) else float("inf")
