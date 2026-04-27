import numpy as np

from demo.models import ComponentCandidate, PointCloudData, SegmentationParams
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


def test_mixed_topology_parts_keep_valid_retained_component_adjacency(tmp_path, monkeypatch) -> None:
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.1],
            [0.0, 0.0, 0.2],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [3.0, 0.0, 0.1],
            [3.0, 0.0, 0.2],
        ],
        dtype=np.float64,
    )
    data = PointCloudData(
        points=points,
        original_indices=np.arange(len(points)),
        source_path=tmp_path / "mixed_topology.ply",
    )
    params = SegmentationParams(voxel_size=0.0, cluster_eps=1.0, min_cluster_points=3)

    class _AxisGraph:
        def __init__(self) -> None:
            self.nodes = [type("N", (), {"center": np.array([float(i), 0.0, 0.0])}) for i in range(5)]
            self.edges = [(0, 1), (1, 2), (2, 3), (3, 4)]

    def fake_split(axis_graph, direction_deg=30.0, radius_jump=1.4, min_len=2):
        return [np.array([0, 1]), np.array([2]), np.array([3, 4])]

    def fake_assign(points_arr, node_centers):
        return np.array([0, 0, 1, 2, 3, 3, 4, 4], dtype=int)

    def fake_refine(all_points, candidates, min_cluster_points):
        return candidates

    def fake_build_component(component_id, local_indices, features):
        return ComponentCandidate(
            component_id=component_id,
            point_indices=local_indices,
            component_type="unknown",
            confidence=0.9,
            features=features,
            neighbors=[],
            scores={},
        )

    monkeypatch.setattr("demo.segment_pipeline.build_axis_graph", lambda *_: _AxisGraph())
    monkeypatch.setattr("demo.segment_pipeline.split_by_topology", fake_split)
    monkeypatch.setattr("demo.segment_pipeline._assign_points_to_axis_nodes", fake_assign)
    monkeypatch.setattr("demo.segment_pipeline.refine_instances", fake_refine)
    monkeypatch.setattr("demo.segment_pipeline.compute_candidate_features", lambda *_: object())
    monkeypatch.setattr("demo.segment_pipeline.build_component", fake_build_component)
    monkeypatch.setattr("demo.segment_pipeline.smooth_semantic_labels", lambda labels, adjacency: labels)

    components = segment_point_cloud_data(data, params)
    assert len(components) == 2
    assert components[0].neighbors == []
    assert components[1].neighbors == []


def test_unexpected_skeleton_exception_is_not_swallowed(tmp_path, monkeypatch) -> None:
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    data = PointCloudData(
        points=points,
        original_indices=np.arange(len(points)),
        source_path=tmp_path / "raise_runtime_error.ply",
    )
    params = SegmentationParams(voxel_size=0.0, cluster_eps=1.0, min_cluster_points=2)

    def boom(*args, **kwargs):
        raise RuntimeError("unexpected failure")

    monkeypatch.setattr("demo.segment_pipeline.build_axis_graph", boom)

    try:
        segment_point_cloud_data(data, params)
        assert False, "expected RuntimeError to propagate"
    except RuntimeError as exc:
        assert "unexpected failure" in str(exc)
