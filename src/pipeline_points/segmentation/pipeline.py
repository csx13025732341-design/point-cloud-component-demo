from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from pipeline_points.segmentation.domain import EvaluationResult
from pipeline_points.segmentation.evaluation import SemanticSegmentationEvaluator
from pipeline_points.segmentation.exporting import UnifiedSegmentationExporter
from pipeline_points.segmentation.ports import DatasetAdapter, MethodAdapter


class SegmentationPipeline:
    def __init__(
        self,
        *,
        dataset: DatasetAdapter,
        method: MethodAdapter,
        output_dir: Path,
    ) -> None:
        self.dataset = dataset
        self.method = method
        self.output_dir = output_dir
        self.evaluator = SemanticSegmentationEvaluator()
        self.exporter = UnifiedSegmentationExporter()

    def run(self, train_first: bool) -> EvaluationResult:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        schema = self.dataset.label_schema()
        split = self.dataset.splits()

        training_meta: dict[str, Any] = {}
        if train_first:
            training_meta = self.method.fit(self.dataset)
            ckpt = self.method.save(self.output_dir / "artifacts")
            if ckpt is not None:
                training_meta["checkpoint"] = str(ckpt)

        y_true_all: list[np.ndarray] = []
        y_pred_all: list[np.ndarray] = []
        per_case_rows: list[dict[str, Any]] = []
        for cloud in split.val:
            xyz = self.dataset.load_cloud(cloud)
            pred = self.method.predict(xyz)
            gt = np.full((xyz.shape[0],), schema.class_to_index[cloud.semantic_label], dtype=np.int64)
            y_true_all.append(gt)
            y_pred_all.append(pred.labels)
            self.exporter.export_case(
                output_root=self.output_dir,
                case_name=cloud.path.stem,
                xyz=xyz,
                pred_labels=pred.labels,
                schema=schema,
                meta={
                    "method": self.method.method_name,
                    "cloud_path": str(cloud.path),
                    **training_meta,
                    **pred.meta,
                },
            )
            # 当前是“整云分类”任务，所以每个 case 的预测取众数即可代表整云预测。
            pred_idx = int(np.bincount(pred.labels, minlength=len(schema.class_names)).argmax())
            gt_idx = schema.class_to_index[cloud.semantic_label]
            per_case_rows.append(
                {
                    "case_name": cloud.path.stem,
                    "gt_label": cloud.semantic_label,
                    "pred_label": schema.class_names[pred_idx],
                    "correct": pred_idx == gt_idx,
                    "n_points": int(xyz.shape[0]),
                }
            )

        if not y_true_all:
            raise ValueError("val split is empty; cannot evaluate")
        metrics = self.evaluator.evaluate(
            y_true=np.concatenate(y_true_all, axis=0),
            y_pred=np.concatenate(y_pred_all, axis=0),
            class_names=schema.class_names,
        )
        self.exporter.export_metrics(
            output_root=self.output_dir,
            metrics=metrics,
            method_name=self.method.method_name,
        )
        self.exporter.export_per_case(
            output_root=self.output_dir,
            method_name=self.method.method_name,
            rows=per_case_rows,
            schema=schema,
        )
        self._export_run_manifest(metrics, training_meta)
        return metrics

    def _export_run_manifest(self, metrics: EvaluationResult, training_meta: dict[str, Any]) -> None:
        payload = {
            "method": self.method.method_name,
            "training": training_meta,
            "metrics": {
                "overall_acc": metrics.overall_acc,
                "mean_class_acc": metrics.mean_class_acc,
                "miou": metrics.miou,
                "class_iou": metrics.class_iou,
                "class_acc": metrics.class_acc,
            },
        }
        (self.output_dir / "run_manifest.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

