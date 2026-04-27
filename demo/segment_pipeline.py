from __future__ import annotations

import argparse
from pathlib import Path

from demo.candidate_segmentation import segment_candidates
from demo.component_classifier import build_component
from demo.export_results import export_all
from demo.geometry_features import compute_candidate_features
from demo.instance_refiner import refine_instances
from demo.models import ComponentCandidate, PointCloudData, SegmentationParams
from demo.point_io import load_point_cloud
from demo.preprocessing import preprocess_point_cloud


def segment_point_cloud_data(
    data: PointCloudData,
    params: SegmentationParams,
    force_color_by_top_score: bool = False,
) -> list[ComponentCandidate]:
    candidates = segment_candidates(data, params)
    candidates = refine_instances(data.points, candidates, params.min_cluster_points)
    components: list[ComponentCandidate] = []
    for component_id, local_indices in enumerate(candidates):
        features = compute_candidate_features(data.points[local_indices])
        component = build_component(component_id, local_indices, features)
        if component.confidence < params.confidence_threshold and not force_color_by_top_score:
            component.component_type = "unknown"
        components.append(component)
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
