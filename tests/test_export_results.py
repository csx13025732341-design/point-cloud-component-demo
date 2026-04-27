import json
from pathlib import Path

import numpy as np

from demo.component_classifier import build_component
from demo.export_results import export_all, write_components_json
from demo.geometry_features import compute_candidate_features
from demo.models import PointCloudData


def test_writes_components_json(tmp_path) -> None:
    points = np.array(
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [30.0, 0.0, 0.0]]
    )
    features = compute_candidate_features(points)
    component = build_component(0, np.array([0, 1, 2, 3]), features)

    output = tmp_path / "components.json"
    write_components_json(output, "source.ply", [component])

    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["source"] == "source.ply"
    assert data["components"][0]["id"] == 0
    assert data["components"][0]["point_indices"] == [0, 1, 2, 3]
    assert "neighbors" in data["components"][0]


def test_export_all_writes_debug_metadata_when_enabled(tmp_path) -> None:
    points = np.array(
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [30.0, 0.0, 0.0]]
    )
    data = PointCloudData(
        points=points,
        original_indices=np.arange(len(points), dtype=int),
        source_path=Path("source.ply"),
    )
    features = compute_candidate_features(points)
    component = build_component(0, np.array([0, 1, 2, 3]), features)

    debug_graph_path = tmp_path / "nested" / "debug_axis_graph.ply"
    export_all(
        tmp_path,
        data,
        [component],
        debug_enabled=True,
        debug_axis_graph_path=debug_graph_path,
    )

    payload = json.loads((tmp_path / "components.json").read_text(encoding="utf-8"))
    assert "debug" in payload
    assert payload["debug"]["axis_graph_path"] == str(debug_graph_path)
    assert payload["debug"]["enabled"] is True
