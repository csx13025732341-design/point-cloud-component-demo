import numpy as np

from demo.models import PointCloudData, SegmentationParams
from demo.segment_pipeline import segment_point_cloud_data


def test_pipeline_segments_synthetic_cloud(tmp_path) -> None:
    t = np.linspace(0, 200, 500)
    a = np.linspace(0, 8 * np.pi, 500)
    pipe = np.column_stack([t, 8 * np.cos(a), 8 * np.sin(a)])
    data = PointCloudData(
        points=pipe,
        original_indices=np.arange(len(pipe)),
        source_path=tmp_path / "synthetic.ply",
    )

    components = segment_point_cloud_data(
        data,
        SegmentationParams(voxel_size=0.0, cluster_eps=15.0, min_cluster_points=20),
    )

    assert components
    assert all(isinstance(c.component_id, int) for c in components)
    assert all(c.component_type in {"pipe", "flange", "elbow", "unknown"} for c in components)
    assert all(0.0 <= c.confidence <= 1.0 for c in components)
    assert all(len(c.point_indices) > 0 for c in components)
    assert components[0].component_type in {"pipe", "unknown"}
