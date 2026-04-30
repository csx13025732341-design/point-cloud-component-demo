from __future__ import annotations

import argparse
from pathlib import Path

from pipeline_points.segmentation.config import YamlDatasetAdapter, load_unified_config
from pipeline_points.segmentation.methods import (
    GeometryHeuristicAdapter,
    PointNetPPAdapter,
    PointNetPPPointwiseAdapter,
)
from pipeline_points.segmentation.pipeline import SegmentationPipeline
from pipeline_points.segmentation.registry import MethodRegistry


def _build_registry() -> MethodRegistry:
    registry = MethodRegistry()
    registry.register("geometry", lambda cfg: GeometryHeuristicAdapter(cfg))
    registry.register("pointnetpp", lambda cfg: PointNetPPAdapter(cfg))
    # 逐点分割路线：训练时基于单部件云合成混合云 + 自动逐点 GT。
    registry.register("pointnetpp_pp", lambda cfg: PointNetPPPointwiseAdapter(cfg))
    return registry


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified semantic segmentation benchmark entry.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method", type=str)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--train", choices=("true", "false"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_unified_config(args.config)
    method_name = args.method if args.method else cfg.method
    output_dir = args.output_dir if args.output_dir is not None else cfg.output_dir / method_name
    train_first = cfg.train if args.train is None else args.train == "true"

    registry = _build_registry()
    method = registry.create(method_name, cfg.method_config)
    pipeline = SegmentationPipeline(
        dataset=YamlDatasetAdapter(cfg.dataset),
        method=method,
        output_dir=output_dir,
    )
    metrics = pipeline.run(train_first=train_first)
    print(
        f"{method_name}\toverall_acc={metrics.overall_acc:.4f}\t"
        f"mean_class_acc={metrics.mean_class_acc:.4f}\tmiou={metrics.miou:.4f}"
    )


if __name__ == "__main__":
    main()

