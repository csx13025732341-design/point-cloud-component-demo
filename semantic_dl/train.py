from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from semantic_dl.augment import augment_training_xyz
from semantic_dl.constants import (
    CLASS_NAMES,
    TRAINING_LABELS,
    TRAINING_PLY_REL_PATHS,
    VAL_HOLDOUT_REL_PATHS,
)
from semantic_dl.dataset import sample_points
from semantic_dl.io_ply import load_xyz
from semantic_dl.mixed_batch import merge_two_clouds_with_boundary_unknown
from semantic_dl.model import PointNetSeg


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train PointNetSeg semantic model on pipeline PLYs.")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-points", type=int, default=16384)
    p.add_argument("--mixed-fraction", type=float, default=0.2)
    p.add_argument("--delta", type=float, default=0.02)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out-dir", type=Path, default=Path("runs/semantic_dl"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--d-feat", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _path_to_label() -> dict[str, int]:
    return dict(zip(TRAINING_PLY_REL_PATHS, TRAINING_LABELS, strict=True))


def _args_to_checkpoint_dict(args: argparse.Namespace) -> dict:
    d = vars(args).copy()
    if "out_dir" in d and isinstance(d["out_dir"], Path):
        d["out_dir"] = str(d["out_dir"])
    return d


def _random_path_for_class(
    train_pairs: list[tuple[str, int]], cls: int, rng: np.random.Generator
) -> str:
    paths = [rel for rel, lab in train_pairs if lab == cls]
    i = int(rng.integers(0, len(paths)))
    return paths[i]


def _train_step_batch(
    *,
    train_pairs: list[tuple[str, int]],
    cache: dict[str, np.ndarray],
    batch_points: int,
    mixed_fraction: float,
    delta: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    labels_present = sorted({lab for _, lab in train_pairs})
    use_mixed = (
        len(labels_present) >= 2 and rng.random() < mixed_fraction
    )
    if use_mixed:
        a, b = rng.choice(labels_present, size=2, replace=False)
        class_a, class_b = int(a), int(b)
        rel_a = _random_path_for_class(train_pairs, class_a, rng)
        rel_b = _random_path_for_class(train_pairs, class_b, rng)
        xyz_a = cache[rel_a]
        xyz_b = cache[rel_b]
        merge_seed = int(rng.integers(1 << 30))
        pts, lbl = merge_two_clouds_with_boundary_unknown(
            xyz_a,
            class_a,
            xyz_b,
            class_b,
            delta=delta,
            max_points=batch_points,
            seed=merge_seed,
        )
        return pts, lbl
    idx = int(rng.integers(0, len(train_pairs)))
    rel, file_label = train_pairs[idx]
    xyz = cache[rel]
    sp_rng = np.random.default_rng(int(rng.integers(1 << 30)))
    pts = sample_points(xyz, batch_points, sp_rng)
    lbl = np.full((pts.shape[0],), file_label, dtype=np.int64)
    return pts, lbl


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    root = Path(__file__).resolve().parents[1]
    holdout = set(VAL_HOLDOUT_REL_PATHS)
    train_pairs = [
        (rel, lab)
        for rel, lab in zip(TRAINING_PLY_REL_PATHS, TRAINING_LABELS, strict=True)
        if rel not in holdout
    ]
    path_to_label = _path_to_label()
    val_pairs = [(rel, path_to_label[rel]) for rel in VAL_HOLDOUT_REL_PATHS]

    if not train_pairs:
        raise RuntimeError("train split is empty")

    cache: dict[str, np.ndarray] = {}
    for rel in TRAINING_PLY_REL_PATHS:
        cache[rel] = load_xyz(root / rel)

    model = PointNetSeg(num_classes=4, d_feat=args.d_feat).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    train_rels = [rel for rel, _ in train_pairs]
    steps_per_epoch = max(64, 24 * len(train_pairs))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    for epoch in range(args.epochs):
        model.train()
        train_loss_acc = 0.0
        for _ in range(steps_per_epoch):
            pts, lbl = _train_step_batch(
                train_pairs=train_pairs,
                cache=cache,
                batch_points=args.batch_points,
                mixed_fraction=args.mixed_fraction,
                delta=args.delta,
                rng=rng,
            )
            aug_seed = int(rng.integers(1 << 30))
            pts = augment_training_xyz(pts, seed=aug_seed)

            x = torch.from_numpy(pts).to(device).unsqueeze(0).float()
            y = torch.from_numpy(lbl).to(device).unsqueeze(0).long()
            opt.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, 4), y.reshape(-1))
            loss.backward()
            opt.step()
            train_loss_acc += float(loss.detach().cpu())

        train_loss = train_loss_acc / steps_per_epoch

        model.eval()
        val_loss_acc = 0.0
        with torch.no_grad():
            for vi, (rel, file_label) in enumerate(val_pairs):
                v_rng = np.random.default_rng(args.seed + epoch * 1_000_003 + vi)
                xyz = cache[rel]
                pts = sample_points(xyz, args.batch_points, v_rng)
                lbl = np.full((pts.shape[0],), file_label, dtype=np.int64)
                x = torch.from_numpy(pts).to(device).unsqueeze(0).float()
                y = torch.from_numpy(lbl).to(device).unsqueeze(0).long()
                logits = model(x)
                val_loss_acc += float(
                    F.cross_entropy(logits.reshape(-1, 4), y.reshape(-1)).cpu()
                )
        val_loss = val_loss_acc / len(val_pairs)

        print(f"{epoch}\t{train_loss:.6f}\t{val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            ckpt = {
                "model": model.state_dict(),
                "class_names": list(CLASS_NAMES),
                "train_files": list(train_rels),
                "val_files": list(VAL_HOLDOUT_REL_PATHS),
                "args": _args_to_checkpoint_dict(args),
            }
            torch.save(ckpt, args.out_dir / "checkpoint.pt")


if __name__ == "__main__":
    main()
