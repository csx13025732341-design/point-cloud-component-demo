from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from pipeline_points.segmentation.domain import (
    DatasetSplit,
    LabelSchema,
    LabeledPointCloud,
    MethodPrediction,
)


class DatasetAdapter(Protocol):
    def label_schema(self) -> LabelSchema: ...

    def splits(self) -> DatasetSplit: ...

    def load_cloud(self, cloud: LabeledPointCloud | Path) -> Any: ...


class MethodAdapter(Protocol):
    method_name: str

    def fit(self, dataset: DatasetAdapter) -> dict[str, Any]: ...

    def predict(self, xyz: Any) -> MethodPrediction: ...

    def save(self, output_dir: Path) -> Path | None: ...

    def load(self, checkpoint: Path) -> None: ...


class Evaluator(Protocol):
    def evaluate(
        self,
        y_true: Any,
        y_pred: Any,
        class_names: list[str],
    ) -> Any: ...


class Exporter(Protocol):
    def export_case(
        self,
        *,
        output_root: Path,
        case_name: str,
        xyz: Any,
        pred_labels: Any,
        schema: LabelSchema,
        meta: dict[str, Any],
    ) -> Path: ...

