from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d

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
    node_cloud = o3d.geometry.PointCloud()
    node_cloud.points = o3d.utility.Vector3dVector(np.asarray(node_centers, dtype=np.float64))
    tree = o3d.geometry.KDTreeFlann(node_cloud)

    nearest = np.empty(len(points), dtype=np.int64)
    for point_idx, point in enumerate(points):
        count, idx, _ = tree.search_knn_vector_3d(np.asarray(point, dtype=np.float64), 1)
        if count < 1:
            raise ValueError("failed to map point to nearest axis node")
        nearest[point_idx] = int(idx[0])
    return nearest


def _skeleton_first_candidates(
    data: PointCloudData,
    params: SegmentationParams,
) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    axis_graph = build_axis_graph(data.points, params.voxel_size)
    node_parts = split_by_topology(
        axis_graph,
        direction_deg=params.topology_direction_deg,
        radius_jump=params.topology_radius_jump,
        min_len=max(2, params.min_cluster_points // 4),
    )
    if not node_parts:
        raise ValueError("topology split produced no components")

    node_centers = np.array([node.center for node in axis_graph.nodes], dtype=np.float64)
    node_to_point = _assign_points_to_axis_nodes(data.points, node_centers)
    node_part_sets = [set(int(node_idx) for node_idx in part) for part in node_parts]

    candidates: list[np.ndarray] = []
    retained_node_sets: list[set[int]] = []
    for node_set in node_part_sets:
        local_indices = np.flatnonzero(np.isin(node_to_point, list(node_set)))
        if len(local_indices) >= params.min_cluster_points:
            candidates.append(local_indices)
            retained_node_sets.append(node_set)
    if not candidates:
        raise ValueError("skeleton-first candidate mapping produced no valid components")

    node_to_component: dict[int, int] = {}
    for component_idx, node_set in enumerate(retained_node_sets):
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
    except ValueError:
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
    debug_export_axis_graph: bool = False,
    debug_axis_graph_path: str | Path | None = None,
) -> list[ComponentCandidate]:
    raw = load_point_cloud(input_path)
    processed = preprocess_point_cloud(raw, params)
    components = segment_point_cloud_data(
        processed, params, force_color_by_top_score=force_color_by_top_score
    )
    export_all(
        output_dir,
        processed,
        components,
        debug_enabled=debug_export_axis_graph,
        debug_axis_graph_path=debug_axis_graph_path,
    )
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
        "--topology-direction-deg",
        type=float,
        default=SegmentationParams.topology_direction_deg,
        help="Skeleton-first split: cut edge when axis directions differ more than this angle.",
    )
    parser.add_argument(
        "--topology-radius-jump",
        type=float,
        default=SegmentationParams.topology_radius_jump,
        help="Skeleton-first split: cut edge when radius ratio exceeds this factor.",
    )
    parser.add_argument(
        "--force-color-by-top-score",
        action="store_true",
        help="Keep top predicted class for visualization even below confidence threshold.",
    )
    parser.add_argument(
        "--debug-export-axis-graph",
        action="store_true",
        help="Export diagnostic axis-graph cloud and include debug metadata in components.json.",
    )
    parser.add_argument(
        "--debug-axis-graph-path",
        default=None,
        help="Optional output path for debug axis graph PLY (default: <output>/debug_axis_graph.ply).",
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
        topology_direction_deg=args.topology_direction_deg,
        topology_radius_jump=args.topology_radius_jump,
    )
    components = run_pipeline(
        args.input,
        args.output,
        params,
        force_color_by_top_score=args.force_color_by_top_score,
        debug_export_axis_graph=args.debug_export_axis_graph,
        debug_axis_graph_path=args.debug_axis_graph_path,
    )
    print(f"Exported {len(components)} components to {args.output}")


if __name__ == "__main__":
    main()
