from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from pipeline_points.core.io_ply import load_xyz
from pipeline_points.semantic.augment import augment_training_xyz
from pipeline_points.semantic.config import DatasetConfig, load_experiment_config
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


def build_train_pairs(dataset: DatasetConfig) -> list[tuple[Path, int]]:
    val_names = {Path(item.path).name for item in dataset.val}
    return [
        (dataset.data_root / item.path, label_index(dataset, item.label))
        for item in dataset.train
        if Path(item.path).name not in val_names
    ]


def build_val_pairs(dataset: DatasetConfig) -> list[tuple[Path, int]]:
    return [
        (dataset.data_root / item.path, label_index(dataset, item.label))
        for item in dataset.val
    ]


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

    labels_present = sorted({label for _, label in train_pairs})
    use_mixed = len(labels_present) >= 2 and rng.random() < mixed_fraction
    if use_mixed:
        a, b = rng.choice(labels_present, size=2, replace=False)
        class_a, class_b = int(a), int(b)
        path_a = _random_path_for_class(train_pairs, class_a, rng)
        path_b = _random_path_for_class(train_pairs, class_b, rng)
        return merge_two_clouds_with_boundary_unknown(
            cache[path_a],
            class_a,
            cache[path_b],
            class_b,
            delta=delta,
            max_points=batch_points,
            seed=int(rng.integers(1 << 30)),
        )

    path, file_label = train_pairs[int(rng.integers(0, len(train_pairs)))]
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
    device = torch.device(device_name)

    train_pairs = build_train_pairs(cfg.dataset)
    val_pairs = build_val_pairs(cfg.dataset)
    if not train_pairs:
        raise RuntimeError("train split is empty")
    if not val_pairs:
        raise RuntimeError("val split is empty")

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
            torch.save(
                {
                    "model": model.state_dict(),
                    "class_names": list(cfg.dataset.classes),
                    "class_rgb": list(cfg.dataset.class_rgb),
                    "dataset_config": str(cfg.dataset_path),
                    "train_files": [str(path) for path, _ in train_pairs],
                    "val_files": [str(path) for path, _ in val_pairs],
                    "args": _checkpoint_args(
                        d_feat=cfg.model.d_feat,
                        batch_points=batch_points,
                        mixed_fraction=mixed_fraction,
                        delta=delta,
                        lr=lr,
                        seed=seed,
                        device=device_name,
                    ),
                },
                out_dir / "checkpoint.pt",
            )


if __name__ == "__main__":
    main()
