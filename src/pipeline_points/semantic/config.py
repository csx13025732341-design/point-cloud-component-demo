from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from pipeline_points.core.paths import resolve_repo_path

CLASS_NAMES = ["pipe", "flange", "elbow", "unknown"]
CLASS_PIPE = 0
CLASS_FLANGE = 1
CLASS_ELBOW = 2
CLASS_UNKNOWN = 3


@dataclass(frozen=True)
class LabeledCloud:
    path: str
    label: str


@dataclass(frozen=True)
class TestCloud:
    path: str


@dataclass(frozen=True)
class DatasetConfig:
    classes: list[str]
    colors: dict[str, tuple[int, int, int]]
    data_root: Path
    train: list[LabeledCloud]
    val: list[LabeledCloud]
    test: list[TestCloud]

    @property
    def class_to_index(self) -> dict[str, int]:
        return {name: i for i, name in enumerate(self.classes)}

    @property
    def class_rgb(self) -> list[tuple[int, int, int]]:
        return [self.colors[name] for name in self.classes]


@dataclass(frozen=True)
class ModelConfig:
    name: str
    d_feat: int


@dataclass(frozen=True)
class TrainConfig:
    epochs: int
    batch_points: int
    mixed_fraction: float
    delta: float
    lr: float
    seed: int
    device: str
    out_dir: Path


@dataclass(frozen=True)
class InferConfig:
    window_size: float
    stride: float
    points_per_window: int
    voxel_size: float
    output_dir: Path


@dataclass(frozen=True)
class ExperimentConfig:
    dataset_path: Path
    dataset: DatasetConfig
    model: ModelConfig
    train: TrainConfig
    infer: InferConfig


def _read_yaml(path: str | Path) -> dict[str, Any]:
    p = resolve_repo_path(path)
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {p}")
    return data


def _parse_colors(
    raw_colors: Any,
    classes: list[str],
) -> dict[str, tuple[int, int, int]]:
    if not isinstance(raw_colors, Mapping):
        raise ValueError("colors must be a mapping")

    expected = set(classes)
    actual = set(raw_colors)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        details: list[str] = []
        if missing:
            details.append(f"missing keys: {missing}")
        if extra:
            details.append(f"extra keys: {extra}")
        raise ValueError(f"color keys must exactly match classes ({'; '.join(details)})")

    colors: dict[str, tuple[int, int, int]] = {}
    for name in classes:
        raw_value = raw_colors[name]
        if (
            not isinstance(raw_value, Sequence)
            or isinstance(raw_value, (str, bytes))
            or len(raw_value) != 3
        ):
            raise ValueError(f"color for {name!r} must be a sequence of exactly 3 channels")

        channels: list[int] = []
        for channel in raw_value:
            if not isinstance(channel, int) or isinstance(channel, bool):
                raise ValueError(f"color channel for {name!r} must be an integer")
            if not 0 <= channel <= 255:
                raise ValueError(f"color channel for {name!r} must be in range 0..255")
            channels.append(channel)
        colors[name] = (channels[0], channels[1], channels[2])
    return colors


def load_dataset_config(path: str | Path) -> DatasetConfig:
    raw = _read_yaml(path)
    classes = list(raw["classes"])
    if classes != CLASS_NAMES:
        raise ValueError(f"classes must be {CLASS_NAMES}")

    colors = _parse_colors(raw["colors"], classes)
    data_root = resolve_repo_path(raw["data_root"])
    train = [LabeledCloud(path=item["path"], label=item["label"]) for item in raw["train"]]
    val = [LabeledCloud(path=item["path"], label=item["label"]) for item in raw["val"]]
    test = [TestCloud(path=item["path"]) for item in raw["test"]]

    valid = set(classes)
    for item in [*train, *val]:
        if item.label not in valid:
            raise ValueError(f"unknown label {item.label!r} for {item.path}")

    return DatasetConfig(
        classes=classes,
        colors=colors,
        data_root=data_root,
        train=train,
        val=val,
        test=test,
    )


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    raw = _read_yaml(path)
    dataset_path = resolve_repo_path(raw["dataset"])
    dataset = load_dataset_config(dataset_path)

    model = ModelConfig(
        name=str(raw["model"]["name"]),
        d_feat=int(raw["model"]["d_feat"]),
    )
    if model.name != "pointnet_seg":
        raise ValueError("only pointnet_seg is supported")

    train = TrainConfig(
        epochs=int(raw["train"]["epochs"]),
        batch_points=int(raw["train"]["batch_points"]),
        mixed_fraction=float(raw["train"]["mixed_fraction"]),
        delta=float(raw["train"]["delta"]),
        lr=float(raw["train"]["lr"]),
        seed=int(raw["train"]["seed"]),
        device=str(raw["train"]["device"]),
        out_dir=resolve_repo_path(raw["train"]["out_dir"]),
    )
    infer = InferConfig(
        window_size=float(raw["infer"]["window_size"]),
        stride=float(raw["infer"]["stride"]),
        points_per_window=int(raw["infer"]["points_per_window"]),
        voxel_size=float(raw["infer"]["voxel_size"]),
        output_dir=resolve_repo_path(raw["infer"]["output_dir"]),
    )
    return ExperimentConfig(
        dataset_path=dataset_path,
        dataset=dataset,
        model=model,
        train=train,
        infer=infer,
    )
