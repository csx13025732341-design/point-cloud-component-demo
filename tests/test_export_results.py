import json

import numpy as np

from demo.component_classifier import build_component
from demo.export_results import write_components_json
from demo.geometry_features import compute_candidate_features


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
