from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import open3d as o3d


@dataclass
class AxisNode:
    idx: int
    center: np.ndarray
    direction: np.ndarray
    radius: float


@dataclass
class AxisGraph:
    nodes: list[AxisNode]
    edges: list[tuple[int, int]]


def build_axis_graph(points: np.ndarray, voxel_size: float) -> AxisGraph:
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if len(points) == 0:
        return AxisGraph(nodes=[], edges=[])
    if voxel_size <= 0:
        raise ValueError("voxel_size must be positive")

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    downsampled = cloud.voxel_down_sample(voxel_size)
    sampled_points = np.asarray(downsampled.points, dtype=np.float64)
    if len(sampled_points) == 0:
        sampled_points = np.asarray(points, dtype=np.float64)

    sampled_cloud = o3d.geometry.PointCloud()
    sampled_cloud.points = o3d.utility.Vector3dVector(sampled_points)
    tree = o3d.geometry.KDTreeFlann(sampled_cloud)

    neighbor_count = min(12, len(sampled_points))
    nodes: list[AxisNode] = []
    for idx, center in enumerate(sampled_points):
        _, nn_idx, _ = tree.search_knn_vector_3d(center, neighbor_count)
        neighborhood = sampled_points[np.asarray(nn_idx, dtype=np.int64)]

        if len(neighborhood) < 2:
            direction = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            radius = 0.0
        else:
            offsets = neighborhood - center
            covariance = np.cov(offsets.T)
            eigvals, eigvecs = np.linalg.eigh(covariance)
            direction = eigvecs[:, int(np.argmax(eigvals))]
            norm = float(np.linalg.norm(direction))
            direction = direction / norm if norm > 0 else np.array([1.0, 0.0, 0.0])

            projections = offsets @ direction
            axis_points = np.outer(projections, direction)
            radial_dist = np.linalg.norm(offsets - axis_points, axis=1)
            radius = float(np.mean(radial_dist))

        nodes.append(AxisNode(idx=idx, center=center, direction=direction, radius=radius))

    max_radius = voxel_size * 2.5
    edges: set[tuple[int, int]] = set()
    for idx, center in enumerate(sampled_points):
        _, nn_idx, nn_dist2 = tree.search_knn_vector_3d(center, min(5, len(sampled_points)))
        for neighbor, dist2 in zip(nn_idx, nn_dist2):
            j = int(neighbor)
            if j == idx:
                continue
            if float(np.sqrt(dist2)) > max_radius:
                continue
            edge = (idx, j) if idx < j else (j, idx)
            edges.add(edge)

    return AxisGraph(nodes=nodes, edges=sorted(edges))
