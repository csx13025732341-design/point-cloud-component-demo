from __future__ import annotations

import numpy as np

from pipeline_points.segmentation.domain import EvaluationResult


class SemanticSegmentationEvaluator:
    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        class_names: list[str],
    ) -> EvaluationResult:
        true = np.asarray(y_true, dtype=np.int64).reshape(-1)
        pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
        if true.shape != pred.shape:
            raise ValueError("y_true and y_pred must share shape")
        num_classes = len(class_names)
        if num_classes < 1:
            raise ValueError("class_names must not be empty")

        cm = np.zeros((num_classes, num_classes), dtype=np.int64)
        for gt, pd in zip(true, pred):
            if not 0 <= gt < num_classes:
                raise ValueError(f"y_true has value {gt} outside class range")
            if not 0 <= pd < num_classes:
                raise ValueError(f"y_pred has value {pd} outside class range")
            cm[gt, pd] += 1

        total = int(cm.sum())
        overall_acc = float(np.trace(cm) / total) if total else 0.0

        class_acc: dict[str, float] = {}
        class_iou: dict[str, float] = {}
        acc_values: list[float] = []
        iou_values: list[float] = []
        for i, name in enumerate(class_names):
            tp = cm[i, i]
            gt_count = int(cm[i, :].sum())
            pred_count = int(cm[:, i].sum())
            acc = float(tp / gt_count) if gt_count else 0.0
            union = gt_count + pred_count - tp
            iou = float(tp / union) if union else 0.0
            class_acc[name] = acc
            class_iou[name] = iou
            acc_values.append(acc)
            iou_values.append(iou)

        return EvaluationResult(
            overall_acc=overall_acc,
            mean_class_acc=float(np.mean(acc_values)),
            miou=float(np.mean(iou_values)),
            class_iou=class_iou,
            class_acc=class_acc,
            confusion_matrix=cm,
        )

