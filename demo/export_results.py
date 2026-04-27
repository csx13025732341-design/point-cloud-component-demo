from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from demo.models import ComponentCandidate, PointCloudData
from demo.point_io import write_point_cloud

CLASS_COLORS = {
    "pipe": np.array([1.0, 0.1, 0.1]),
    "flange": np.array([0.1, 0.3, 1.0]),
    "elbow": np.array([0.1, 0.8, 0.2]),
    "unknown": np.array([0.55, 0.55, 0.55]),
}


def export_all(
    output_dir: str | Path,
    data: PointCloudData,
    components: list[ComponentCandidate],
    debug_enabled: bool = False,
    debug_axis_graph_path: str | Path | None = None,
) -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    resolved_debug_axis_graph_path: Path | None = None
    if debug_enabled:
        resolved_debug_axis_graph_path = (
            Path(debug_axis_graph_path)
            if debug_axis_graph_path is not None
            else root / "debug_axis_graph.ply"
        )
        write_debug_axis_graph(resolved_debug_axis_graph_path, data)
    write_colored_components(root / "colored_components.ply", data, components)
    debug_payload: dict[str, object] | None = None
    if debug_enabled and resolved_debug_axis_graph_path is not None:
        debug_payload = {
            "enabled": True,
            "axis_graph_path": resolved_debug_axis_graph_path.name,
        }
    write_components_json(
        root / "components.json",
        str(data.source_path),
        components,
        debug=debug_payload,
    )
    write_component_clouds(root / "components", data, components)


def write_colored_components(
    path: str | Path, data: PointCloudData, components: list[ComponentCandidate]
) -> None:
    colors = np.tile(CLASS_COLORS["unknown"], (len(data.points), 1))
    for component in components:
        colors[component.point_indices] = CLASS_COLORS[component.component_type]
    write_point_cloud(path, data.points, colors)


def write_component_clouds(
    output_dir: str | Path, data: PointCloudData, components: list[ComponentCandidate]
) -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    for component in components:
        name = f"component_{component.component_id:03d}_{component.component_type}.ply"
        points = data.points[component.point_indices]
        colors = np.tile(CLASS_COLORS[component.component_type], (len(points), 1))
        write_point_cloud(root / name, points, colors)


def write_components_json(
    path: str | Path,
    source: str,
    components: list[ComponentCandidate],
    debug: dict[str, object] | None = None,
) -> None:
    payload = {
        "source": source,
        "components": [_component_to_dict(component) for component in components],
    }
    if debug is not None:
        payload["debug"] = debug
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_debug_axis_graph(path: str | Path, data: PointCloudData) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Diagnostic output hook: currently writes processed cloud in a neutral color.
    colors = np.tile(np.array([1.0, 1.0, 0.0]), (len(data.points), 1))
    write_point_cloud(target, data.points, colors)


def _component_to_dict(component: ComponentCandidate) -> dict[str, object]:
    features = component.features
    return {
        "id": component.component_id,
        "type": component.component_type,
        "confidence": round(float(component.confidence), 4),
        "point_count": int(features.point_count),
        "point_indices": component.point_indices.astype(int).tolist(),
        "neighbors": [int(neighbor_id) for neighbor_id in component.neighbors],
        "bbox_min": features.bbox_min.astype(float).tolist(),
        "bbox_max": features.bbox_max.astype(float).tolist(),
        "scores": {key: round(float(value), 4) for key, value in component.scores.items()},
    }
