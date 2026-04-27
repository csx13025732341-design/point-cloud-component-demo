from __future__ import annotations

import numpy as np

from demo.models import CandidateFeatures


def compute_candidate_features(points: np.ndarray) -> CandidateFeatures:
    if len(points) < 3:
        raise ValueError("At least three points are required for candidate features")

    bbox_min = points.min(axis=0)
    bbox_max = points.max(axis=0)
    centroid = points.mean(axis=0)
    centered = points - centroid

    covariance = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    sorted_eigenvalues = eigenvalues[order]
    covariance_scale = max(
        float(np.max(np.abs(sorted_eigenvalues))),
        float(np.mean(np.abs(sorted_eigenvalues))),
        float(np.finfo(float).eps),
    )
    stabilization_floor = covariance_scale * 1e-9
    eigenvalues = np.maximum(sorted_eigenvalues, stabilization_floor)
    eigenvectors = eigenvectors[:, order]

    spans = np.sort(bbox_max - bbox_min)[::-1]
    length = float(spans[0])
    width = float(spans[1]) if len(spans) > 1 else 0.0
    height = float(spans[2]) if len(spans) > 2 else 0.0

    axis = eigenvectors[:, 0]
    axial_positions = centered @ axis
    radial_vectors = centered - np.outer(axial_positions, axis)
    radii = np.linalg.norm(radial_vectors, axis=1)

    elongation = float(eigenvalues[0] / eigenvalues[1])
    flatness = float(eigenvalues[1] / eigenvalues[2])
    compactness = float(eigenvalues[2] / eigenvalues[0])
    radius_mean = float(np.mean(radii))
    radius_std = float(np.std(radii))
    direction_change = _estimate_direction_change(centered, axis)

    return CandidateFeatures(
        point_count=int(len(points)),
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        centroid=centroid,
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        length=length,
        width=width,
        height=height,
        elongation=elongation,
        flatness=flatness,
        compactness=compactness,
        radius_mean=radius_mean,
        radius_std=radius_std,
        direction_change=direction_change,
    )


def _estimate_direction_change(centered: np.ndarray, axis: np.ndarray) -> float:
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-8:
        return 0.0
    unit_axis = axis / axis_norm

    axial_positions = centered @ unit_axis
    if len(axial_positions) < 20:
        return 0.0

    lo = float(np.min(axial_positions))
    hi = float(np.max(axial_positions))
    if hi - lo < 1e-6:
        return 0.0

    # Use more sections than before to better capture smooth bends.
    bin_edges = np.linspace(lo, hi, 9)
    section_centroids: list[np.ndarray] = []
    for i in range(len(bin_edges) - 1):
        if i == len(bin_edges) - 2:
            mask = (axial_positions >= bin_edges[i]) & (axial_positions <= bin_edges[i + 1])
        else:
            mask = (axial_positions >= bin_edges[i]) & (axial_positions < bin_edges[i + 1])
        if np.count_nonzero(mask) >= 5:
            section_points = centered[mask]
            radial_vectors = section_points - np.outer(section_points @ unit_axis, unit_axis)
            radial_norms = np.linalg.norm(radial_vectors, axis=1)
            keep = radial_norms <= np.quantile(radial_norms, 0.9)
            if np.count_nonzero(keep) >= 3:
                section_points = section_points[keep]
            section_centroids.append(section_points.mean(axis=0))

    if len(section_centroids) < 3:
        return 0.0

    turns: list[float] = []
    for i in range(1, len(section_centroids) - 1):
        prev_vec = section_centroids[i] - section_centroids[i - 1]
        next_vec = section_centroids[i + 1] - section_centroids[i]
        prev_norm = float(np.linalg.norm(prev_vec))
        next_norm = float(np.linalg.norm(next_vec))
        if prev_norm < 1e-8 or next_norm < 1e-8:
            continue
        cos_angle = float(np.dot(prev_vec, next_vec) / (prev_norm * next_norm))
        cos_angle = max(-1.0, min(1.0, cos_angle))
        turns.append(float(np.arccos(cos_angle)))

    if not turns:
        return 0.0
    # A trimmed mean keeps the signal from being dominated by noisy sections.
    if len(turns) >= 5:
        sorted_turns = np.sort(np.asarray(turns, dtype=float))
        return float(np.mean(sorted_turns[1:-1]))
    return float(np.mean(turns))
