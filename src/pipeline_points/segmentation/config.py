from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from pipeline_points.core.io_ply import load_xyz
from pipeline_points.core.paths import resolve_repo_path
from pipeline_points.segmentation.domain import DatasetSplit, LabelSchema, LabeledPointCloud
from pipeline_points.segmentation.ports import DatasetAdapter

DEFAULT_LABELS = ["flange", "pipe", "elbow"]
DEFAULT_COLORS = {
    "flange": (255, 60, 60),
    "pipe": (0, 120, 255),
    "elbow": (60, 200, 80),
}


@dataclass(frozen=True)
class UnifiedExperimentConfig:
    dataset: Path
    method: str
    method_config: dict[str, Any]
    output_dir: Path
    train: bool


class YamlDatasetAdapter(DatasetAdapter):
    def __init__(self, dataset_cfg_path: str | Path) -> None:
        path = resolve_repo_path(dataset_cfg_path)
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("dataset config root must be a mapping")

        data_root = resolve_repo_path(raw["data_root"])
        classes = list(raw.get("classes", DEFAULT_LABELS))
        missing = [name for name in DEFAULT_LABELS if name not in classes]
        if missing:
            raise ValueError(f"dataset classes missing required labels: {missing}")

        colors_raw = raw.get("colors", DEFAULT_COLORS)
        class_rgb = [tuple(colors_raw[name]) for name in DEFAULT_LABELS]
        self._schema = LabelSchema(class_names=DEFAULT_LABELS, class_rgb=class_rgb)

        self._split = DatasetSplit(
            train=[
                LabeledPointCloud(path=data_root / item["path"], semantic_label=item["label"])
                for item in raw.get("train", [])
                if item["label"] in DEFAULT_LABELS
            ],
            val=[
                LabeledPointCloud(path=data_root / item["path"], semantic_label=item["label"])
                for item in raw.get("val", [])
                if item["label"] in DEFAULT_LABELS
            ],
            test=[data_root / item["path"] for item in raw.get("test", [])],
        )

    def label_schema(self) -> LabelSchema:
        return self._schema

    def splits(self) -> DatasetSplit:
        return self._split

    def load_cloud(self, cloud: LabeledPointCloud | Path) -> np.ndarray:
        path = cloud.path if isinstance(cloud, LabeledPointCloud) else cloud
        return load_xyz(path)


def load_unified_config(path: str | Path) -> UnifiedExperimentConfig:
    cfg_path = resolve_repo_path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("experiment config root must be a mapping")
    return UnifiedExperimentConfig(
        dataset=resolve_repo_path(raw["dataset"]),
        method=str(raw["method"]),
        method_config=dict(raw.get("method_config", {})),
        output_dir=resolve_repo_path(raw["output_dir"]),
        train=bool(raw.get("train", True)),
    )

