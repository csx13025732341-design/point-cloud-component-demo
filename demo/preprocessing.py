from __future__ import annotations

import numpy as np
import open3d as o3d

from demo.models import PointCloudData, SegmentationParams
from demo.point_io import to_open3d_cloud


def preprocess_point_cloud(data: PointCloudData, params: SegmentationParams) -> PointCloudData:
    if len(data.points) < params.min_cluster_points:
        raise ValueError("Too few input points for segmentation")

    cloud = to_open3d_cloud(data.points)

    if params.voxel_size > 0:
        cloud = cloud.voxel_down_sample(params.voxel_size)

    if len(cloud.points) >= params.min_cluster_points:
        cloud, _ = cloud.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    if len(cloud.points) < params.min_cluster_points:
        raise ValueError("Too few points remain after preprocessing")

    cloud.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=params.normal_radius,
            max_nn=params.max_nn,
        )
    )

    points = np.asarray(cloud.points, dtype=np.float64)
    original_indices = _nearest_original_indices(data.points, points)
    return PointCloudData(points=points, original_indices=original_indices, source_path=data.source_path)


def _nearest_original_indices(original: np.ndarray, sampled: np.ndarray) -> np.ndarray:
    original_cloud = to_open3d_cloud(original)
    tree = o3d.geometry.KDTreeFlann(original_cloud)
    indices: list[int] = []
    for point in sampled:
        _, idx, _ = tree.search_knn_vector_3d(point, 1)
        indices.append(int(idx[0]))
    return np.asarray(indices, dtype=np.int64)
