from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from pipeline_points.core.export import export_semantic_run
from pipeline_points.segmentation.domain import EvaluationResult, LabelSchema


class UnifiedSegmentationExporter:
    def export_case(
        self,
        *,
        output_root: Path,
        case_name: str,
        xyz: np.ndarray,
        pred_labels: np.ndarray,
        schema: LabelSchema,
        meta: dict[str, Any],
    ) -> Path:
        case_dir = output_root / "cases" / case_name
        export_semantic_run(
            case_dir,
            xyz=xyz,
            labels=pred_labels,
            class_names=schema.class_names,
            class_rgb=schema.class_rgb,
            meta_extra=meta,
        )
        return case_dir

    def export_metrics(
        self,
        *,
        output_root: Path,
        metrics: EvaluationResult,
        method_name: str,
    ) -> None:
        metrics_dir = output_root / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)

        payload = {
            "method": method_name,
            "overall_acc": metrics.overall_acc,
            "mean_class_acc": metrics.mean_class_acc,
            "miou": metrics.miou,
            "class_iou": metrics.class_iou,
            "class_acc": metrics.class_acc,
            "confusion_matrix": metrics.confusion_matrix.tolist(),
        }
        (metrics_dir / "summary.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        with (metrics_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["method", "overall_acc", "mean_class_acc", "miou"])
            writer.writerow(
                [
                    method_name,
                    f"{metrics.overall_acc:.6f}",
                    f"{metrics.mean_class_acc:.6f}",
                    f"{metrics.miou:.6f}",
                ]
            )
            writer.writerow([])
            writer.writerow(["class_name", "class_acc", "class_iou"])
            for name in metrics.class_acc:
                writer.writerow(
                    [
                        name,
                        f"{metrics.class_acc[name]:.6f}",
                        f"{metrics.class_iou[name]:.6f}",
                    ]
                )

