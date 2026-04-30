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

    def export_per_case(
        self,
        *,
        output_root: Path,
        method_name: str,
        rows: list[dict[str, Any]],
        schema: LabelSchema,
    ) -> None:
        # 把每个 case 的真值/预测/是否正确写成 CSV，方便你直接看哪个 case 错了。
        # 同时输出一个简单的混淆矩阵 CSV（行=真值，列=预测）。
        metrics_dir = output_root / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)

        with (metrics_dir / "per_case.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "method",
                    "case_name",
                    "gt_label",
                    "pred_label",
                    "correct",
                    "n_points",
                ]
            )
            for r in rows:
                writer.writerow(
                    [
                        method_name,
                        r["case_name"],
                        r["gt_label"],
                        r["pred_label"],
                        "yes" if r["correct"] else "no",
                        r["n_points"],
                    ]
                )

        names = schema.class_names
        cm = np.zeros((len(names), len(names)), dtype=np.int64)
        idx_of = {n: i for i, n in enumerate(names)}
        for r in rows:
            cm[idx_of[r["gt_label"]], idx_of[r["pred_label"]]] += 1
        with (metrics_dir / "confusion_cases.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["gt\\pred"] + names)
            for i, name in enumerate(names):
                writer.writerow([name] + cm[i].tolist())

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

