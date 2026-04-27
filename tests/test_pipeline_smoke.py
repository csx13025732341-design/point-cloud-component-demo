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


def test_pipeline_segments_disconnected_groups_into_multiple_components(tmp_path) -> None:
    t = np.linspace(0, 60, 500)
    a = np.linspace(0, 6 * np.pi, 500)

    group_a = np.column_stack([t, 7 * np.cos(a), 7 * np.sin(a)])
    group_b = np.column_stack([t + 120.0, 7 * np.cos(a), 7 * np.sin(a)])
    points = np.vstack([group_a, group_b])

    data = PointCloudData(
        points=points,
        original_indices=np.arange(len(points)),
        source_path=tmp_path / "disconnected.ply",
    )
    components = segment_point_cloud_data(
        data,
        SegmentationParams(voxel_size=0.0, cluster_eps=140.0, min_cluster_points=20),
    )

    assert len(components) == 2


def test_pipeline_does_not_excessively_split_single_pipe(tmp_path) -> None:
    t = np.linspace(0, 200, 600)
    a = np.linspace(0, 8 * np.pi, 600)
    pipe = np.column_stack([t, 8 * np.cos(a), 8 * np.sin(a)])
    data = PointCloudData(
        points=pipe,
        original_indices=np.arange(len(pipe)),
        source_path=tmp_path / "single_pipe.ply",
    )

    components = segment_point_cloud_data(
        data,
        SegmentationParams(voxel_size=0.0, cluster_eps=15.0, min_cluster_points=20),
    )

    # A continuous synthetic pipe should not fragment into many components.
    assert 1 <= len(components) <= 2


def test_pipeline_runs_skeleton_first_path(tmp_path, monkeypatch) -> None:
    t = np.linspace(0, 200, 500)
    a = np.linspace(0, 8 * np.pi, 500)
    pipe = np.column_stack([t, 8 * np.cos(a), 8 * np.sin(a)])
    data = PointCloudData(
        points=pipe,
        original_indices=np.arange(len(pipe)),
        source_path=tmp_path / "skeleton_first.ply",
    )
    params = SegmentationParams(voxel_size=6.0, cluster_eps=15.0, min_cluster_points=20)

    calls = {"axis": 0, "split": 0}

    class _AxisGraph:
        def __init__(self) -> None:
            self.nodes = [type("N", (), {"center": p}) for p in pipe]
            self.edges = []

    def fake_axis_graph(points, voxel_size):
        calls["axis"] += 1
        return _AxisGraph()

    def fake_split(axis_graph, direction_deg=30.0, radius_jump=1.4, min_len=20):
        calls["split"] += 1
        return [np.arange(len(pipe))]

    monkeypatch.setattr("demo.segment_pipeline.build_axis_graph", fake_axis_graph)
    monkeypatch.setattr("demo.segment_pipeline.split_by_topology", fake_split)

    components = segment_point_cloud_data(data, params)
    assert components
    assert calls["axis"] == 1
    assert calls["split"] == 1
