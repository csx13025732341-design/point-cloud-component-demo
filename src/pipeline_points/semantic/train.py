from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from pipeline_points.core.io_ply import load_xyz
from pipeline_points.semantic.augment import augment_training_xyz
from pipeline_points.semantic.config import (
    CLASS_UNKNOWN,
    DatasetConfig,
    LabeledCloud,
    load_experiment_config,
)
from pipeline_points.semantic.dataset import label_index, sample_points
from pipeline_points.semantic.mixed_batch import merge_two_clouds_with_boundary_unknown
from pipeline_points.semantic.model import PointNetSeg


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train semantic point-cloud model.")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-points", type=int)
    p.add_argument("--mixed-fraction", type=float)
    p.add_argument("--delta", type=float)
    p.add_argument("--lr", type=float)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"))
    p.add_argument("--seed", type=int)
    return p.parse_args()


def _cloud_path(dataset: DatasetConfig, item: LabeledCloud) -> Path:
    return dataset.data_root / item.path


def _normalized_cloud_path(dataset: DatasetConfig, item: LabeledCloud) -> Path:
    path = os.path.normpath(str(_cloud_path(dataset, item)))
    return Path(os.path.normcase(path))


def build_train_pairs(dataset: DatasetConfig) -> list[tuple[Path, int]]:
    val_paths = {_normalized_cloud_path(dataset, item) for item in dataset.val}
    return [
        (_cloud_path(dataset, item), label_index(dataset, item.label))
        for item in dataset.train
        if _normalized_cloud_path(dataset, item) not in val_paths
    ]


def build_val_pairs(dataset: DatasetConfig) -> list[tuple[Path, int]]:
    return [
        (_cloud_path(dataset, item), label_index(dataset, item.label))
        for item in dataset.val
    ]


def validate_training_setup(
    *,
    train_pairs: list[tuple[Path, int]],
    val_pairs: list[tuple[Path, int]],
    epochs: int,
    batch_points: int,
    mixed_fraction: float,
    delta: float,
    lr: float,
    device_name: str,
) -> None:
    if not train_pairs:
        raise ValueError("train split is empty")
    if not val_pairs:
        raise ValueError("val split is empty")
    bad_labels = sorted({label for _, label in train_pairs if not 0 <= label < CLASS_UNKNOWN})
    if bad_labels:
        raise ValueError(
            f"train labels must be known source class ids 0..{CLASS_UNKNOWN - 1}; "
            f"got {bad_labels}"
        )
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if batch_points < 2:
        raise ValueError("batch_points must be at least 2")
    if not 0 <= mixed_fraction <= 1:
        raise ValueError("mixed_fraction must be in range 0..1")
    if delta <= 0:
        raise ValueError("delta must be positive")
    if lr <= 0:
        raise ValueError("lr must be positive")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")


def _random_path_for_class(
    train_pairs: list[tuple[Path, int]], cls: int, rng: np.random.Generator
) -> Path:
    paths = [path for path, label in train_pairs if label == cls]
    if not paths:
        raise ValueError(f"no training paths for class {cls}")
    return paths[int(rng.integers(0, len(paths)))]


def _train_step_batch(
    *,
    train_pairs: list[tuple[Path, int]],
    cache: dict[Path, np.ndarray],
    batch_points: int,
    mixed_fraction: float,
    delta: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if not train_pairs:
        raise ValueError("train_pairs must not be empty")

    source_pairs = [(path, label) for path, label in train_pairs if 0 <= label < CLASS_UNKNOWN]
    if not source_pairs:
        raise ValueError("train_pairs must include at least one known source class")

    labels_present = sorted({label for _, label in source_pairs})
    use_mixed = len(labels_present) >= 2 and rng.random() < mixed_fraction
    if use_mixed:
        a, b = rng.choice(labels_present, size=2, replace=False)
        class_a, class_b = int(a), int(b)
        path_a = _random_path_for_class(source_pairs, class_a, rng)
        path_b = _random_path_for_class(source_pairs, class_b, rng)
        return merge_two_clouds_with_boundary_unknown(
            cache[path_a],
            class_a,
            cache[path_b],
            class_b,
            delta=delta,
            max_points=batch_points,
            seed=int(rng.integers(1 << 30)),
        )

    path, file_label = source_pairs[int(rng.integers(0, len(source_pairs)))]
    pts = sample_points(
        cache[path],
        batch_points,
        np.random.default_rng(int(rng.integers(1 << 30))),
    )
    return pts, np.full((pts.shape[0],), file_label, dtype=np.int64)


def _checkpoint_args(
    *,
    d_feat: int,
    batch_points: int,
    mixed_fraction: float,
    delta: float,
    lr: float,
    seed: int,
    device: str,
) -> dict[str, Any]:
    return {
        "d_feat": d_feat,
        "batch_points": batch_points,
        "mixed_fraction": mixed_fraction,
        "delta": delta,
        "lr": lr,
        "seed": seed,
        "device": device,
    }


def _path_string(path: Path) -> str:
    return path.as_posix()


def _checkpoint_payload(
    *,
    model_state: dict[str, Any],
    model_name: str,
    class_names: list[str],
    class_rgb: list[tuple[int, int, int]],
    dataset_config: Path,
    experiment_config: Path,
    train_pairs: list[tuple[Path, int]],
    val_pairs: list[tuple[Path, int]],
    args: dict[str, Any],
    best_val: float,
    best_epoch: int,
) -> dict[str, Any]:
    return {
        "checkpoint_version": 1,
        "model": model_state,
        "model_name": model_name,
        "class_names": list(class_names),
        "class_rgb": list(class_rgb),
        "dataset_config": _path_string(dataset_config),
        "experiment_config": _path_string(experiment_config),
        "train_files": [_path_string(path) for path, _ in train_pairs],
        "val_files": [_path_string(path) for path, _ in val_pairs],
        "args": dict(args),
        "best_val": float(best_val),
        "best_epoch": int(best_epoch),
    }


def main() -> None:
    args = parse_args()
    cfg = load_experiment_config(args.config)

    epochs = args.epochs if args.epochs is not None else cfg.train.epochs
    batch_points = (
        args.batch_points if args.batch_points is not None else cfg.train.batch_points
    )
    mixed_fraction = (
        args.mixed_fraction
        if args.mixed_fraction is not None
        else cfg.train.mixed_fraction
    )
    delta = args.delta if args.delta is not None else cfg.train.delta
    lr = args.lr if args.lr is not None else cfg.train.lr
    out_dir = args.out_dir if args.out_dir is not None else cfg.train.out_dir
    device_name = args.device if args.device is not None else cfg.train.device
    seed = args.seed if args.seed is not None else cfg.train.seed

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    train_pairs = build_train_pairs(cfg.dataset)
    val_pairs = build_val_pairs(cfg.dataset)
    validate_training_setup(
        train_pairs=train_pairs,
        val_pairs=val_pairs,
        epochs=epochs,
        batch_points=batch_points,
        mixed_fraction=mixed_fraction,
        delta=delta,
        lr=lr,
        device_name=device_name,
    )
    device = torch.device(device_name)

    all_paths = sorted(
        {path for path, _ in [*train_pairs, *val_pairs]},
        key=lambda path: path.as_posix(),
    )
    cache = {path: load_xyz(path) for path in all_paths}

    model = PointNetSeg(num_classes=len(cfg.dataset.classes), d_feat=cfg.model.d_feat)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    steps_per_epoch = max(64, 24 * len(train_pairs))
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    best_epoch = -1

    for epoch in range(epochs):
        model.train()
        train_loss_acc = 0.0
        for _ in range(steps_per_epoch):
            pts, lbl = _train_step_batch(
                train_pairs=train_pairs,
                cache=cache,
                batch_points=batch_points,
                mixed_fraction=mixed_fraction,
                delta=delta,
                rng=rng,
            )
            pts = augment_training_xyz(pts, seed=int(rng.integers(1 << 30)))
            x = torch.from_numpy(pts).to(device).unsqueeze(0).float()
            y = torch.from_numpy(lbl).to(device).unsqueeze(0).long()

            opt.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, len(cfg.dataset.classes)),
                y.reshape(-1),
            )
            loss.backward()
            opt.step()
            train_loss_acc += float(loss.detach().cpu())

        model.eval()
        val_loss_acc = 0.0
        with torch.no_grad():
            for vi, (path, file_label) in enumerate(val_pairs):
                v_rng = np.random.default_rng(seed + epoch * 1_000_003 + vi)
                pts = sample_points(cache[path], batch_points, v_rng)
                lbl = np.full((pts.shape[0],), file_label, dtype=np.int64)
                x = torch.from_numpy(pts).to(device).unsqueeze(0).float()
                y = torch.from_numpy(lbl).to(device).unsqueeze(0).long()
                logits = model(x)
                val_loss_acc += float(
                    F.cross_entropy(
                        logits.reshape(-1, len(cfg.dataset.classes)),
                        y.reshape(-1),
                    ).cpu()
                )

        train_loss = train_loss_acc / steps_per_epoch
        val_loss = val_loss_acc / len(val_pairs)
        print(f"{epoch}\t{train_loss:.6f}\t{val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            torch.save(
                _checkpoint_payload(
                    model_state=model.state_dict(),
                    model_name=cfg.model.name,
                    class_names=list(cfg.dataset.classes),
                    class_rgb=list(cfg.dataset.class_rgb),
                    dataset_config=cfg.dataset_path,
                    experiment_config=args.config,
                    train_pairs=train_pairs,
                    val_pairs=val_pairs,
                    args=_checkpoint_args(
                        d_feat=cfg.model.d_feat,
                        batch_points=batch_points,
                        mixed_fraction=mixed_fraction,
                        delta=delta,
                        lr=lr,
                        seed=seed,
                        device=device_name,
                    ),
                    best_val=best_val,
                    best_epoch=best_epoch,
                ),
                out_dir / "checkpoint.pt",
            )


if __name__ == "__main__":
    main()
