from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from demo.axis_graph import build_axis_graph
from demo.candidate_segmentation import segment_candidates
from demo.component_classifier import build_component
from demo.export_results import export_all
from demo.geometry_features import compute_candidate_features
from demo.instance_refiner import refine_instances
from demo.models import ComponentCandidate, PointCloudData, SegmentationParams
from demo.point_io import load_point_cloud
from demo.preprocessing import preprocess_point_cloud
from demo.semantic_refine import smooth_semantic_labels
from demo.topology_split import split_by_topology


def _assign_points_to_axis_nodes(points: np.ndarray, node_centers: np.ndarray) -> np.ndarray:
    if len(node_centers) == 0:
        raise ValueError("axis graph has no nodes")
    delta = points[:, None, :] - node_centers[None, :, :]
    dist2 = np.sum(delta * delta, axis=2)
    return np.argmin(dist2, axis=1)


def _skeleton_first_candidates(
    data: PointCloudData,
    params: SegmentationParams,
) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    axis_graph = build_axis_graph(data.points, params.voxel_size)
    node_parts = split_by_topology(axis_graph, min_len=max(2, params.min_cluster_points // 4))
    if not node_parts:
        raise ValueError("topology split produced no components")

    node_centers = np.array([node.center for node in axis_graph.nodes], dtype=np.float64)
    node_to_point = _assign_points_to_axis_nodes(data.points, node_centers)
    node_part_sets = [set(int(node_idx) for node_idx in part) for part in node_parts]

    candidates: list[np.ndarray] = []
    for node_set in node_part_sets:
        local_indices = np.flatnonzero(np.isin(node_to_point, list(node_set)))
        if len(local_indices) >= params.min_cluster_points:
            candidates.append(local_indices)
    if not candidates:
        raise ValueError("skeleton-first candidate mapping produced no valid components")

    node_to_component: dict[int, int] = {}
    for component_idx, node_set in enumerate(node_part_sets):
        for node_idx in node_set:
            node_to_component[node_idx] = component_idx

    adjacency: set[tuple[int, int]] = set()
    for a, b in axis_graph.edges:
        comp_a = node_to_component.get(int(a))
        comp_b = node_to_component.get(int(b))
        if comp_a is None or comp_b is None or comp_a == comp_b:
            continue
        edge = (comp_a, comp_b) if comp_a < comp_b else (comp_b, comp_a)
        adjacency.add(edge)
    return candidates, sorted(adjacency)


def segment_point_cloud_data(
    data: PointCloudData,
    params: SegmentationParams,
    force_color_by_top_score: bool = False,
) -> list[ComponentCandidate]:
    component_adjacency: list[tuple[int, int]] = []
    try:
        candidates, component_adjacency = _skeleton_first_candidates(data, params)
    except Exception:
        candidates = segment_candidates(data, params)
    candidates = refine_instances(data.points, candidates, params.min_cluster_points)
    components: list[ComponentCandidate] = []
    for component_id, local_indices in enumerate(candidates):
        features = compute_candidate_features(data.points[local_indices])
        component = build_component(component_id, local_indices, features)
        if component.confidence < params.confidence_threshold and not force_color_by_top_score:
            component.component_type = "unknown"
        components.append(component)

    if components and component_adjacency:
        labels = [f"{component.component_type}:{component.confidence}" for component in components]
        refined_types = smooth_semantic_labels(labels, component_adjacency)
        for component, refined_type in zip(components, refined_types):
            component.component_type = refined_type

        for left, right in component_adjacency:
            if left < 0 or right < 0 or left >= len(components) or right >= len(components):
                continue
            components[left].neighbors.append(right)
            components[right].neighbors.append(left)
    return components


def run_pipeline(
    input_path: str | Path,
    output_dir: str | Path,
    params: SegmentationParams,
    force_color_by_top_score: bool = False,
) -> list[ComponentCandidate]:
    raw = load_point_cloud(input_path)
    processed = preprocess_point_cloud(raw, params)
    components = segment_point_cloud_data(
        processed, params, force_color_by_top_score=force_color_by_top_score
    )
    export_all(output_dir, processed, components)
    return components


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Segment pipeline point cloud components.")
    parser.add_argument("--input", required=True, help="Input PLY point cloud path.")
    parser.add_argument("--output", required=True, help="Output directory.")
    parser.add_argument("--voxel-size", type=float, default=5.0)
    parser.add_argument("--normal-radius", type=float, default=20.0)
    parser.add_argument("--cluster-eps", type=float, default=35.0)
    parser.add_argument("--min-cluster-points", type=int, default=80)
    parser.add_argument("--confidence-threshold", type=float, default=0.15)
    parser.add_argument(
        "--force-color-by-top-score",
        action="store_true",
        help="Keep top predicted class for visualization even below confidence threshold.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    params = SegmentationParams(
        voxel_size=args.voxel_size,
        normal_radius=args.normal_radius,
        cluster_eps=args.cluster_eps,
        min_cluster_points=args.min_cluster_points,
        confidence_threshold=args.confidence_threshold,
    )
    components = run_pipeline(
        args.input,
        args.output,
        params,
        force_color_by_top_score=args.force_color_by_top_score,
    )
    print(f"Exported {len(components)} components to {args.output}")


if __name__ == "__main__":
    main()
