from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
import torch.nn as nn
import torch.nn.functional as F

from semantic_dl.constants import CLASS_NAMES, CLASS_RGB
from semantic_dl.export_run import export_semantic_run
from semantic_dl.io_ply import load_xyz
from semantic_dl.model import PointNetSeg


def _axis_window_starts(mn: float, mx: float, window_size: float, stride: float) -> np.ndarray:
    """Starts along one axis for axis-aligned cubes of side window_size, step stride."""
    span = mx - mn
    if span <= window_size + 1e-12:
        return np.array([mn], dtype=np.float64)
    starts: list[float] = []
    s = float(mn)
    while s + window_size <= mx + 1e-9:
        starts.append(s)
        if abs(s + window_size - mx) < 1e-9:
            break
        s += stride
    last = mx - window_size
    if not starts or starts[-1] < last - 1e-9:
        starts.append(last)
    out: list[float] = []
    for x in starts:
        if not out or abs(x - out[-1]) > 1e-9:
            out.append(x)
    return np.array(out, dtype=np.float64)


def infer_xyz_tiled(
    model: nn.Module,
    xyz: np.ndarray,
    window_size: float,
    stride: float,
    points_per_window: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sliding axis-aligned windows on the bbox of xyz; fuse per-point softmax by averaging
    over windows that contain each point.

    Returns:
        pred: (N,) int64 class indices
        prob: (N, C) float32 fused class probabilities
    """
    pts = np.asarray(xyz, dtype=np.float32, copy=False)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("xyz must be (N, 3)")
    n = pts.shape[0]

    model.eval()
    model = model.to(device)
    with torch.no_grad():
        probe = torch.zeros(1, min(max(points_per_window, 2), 8), 3, device=device, dtype=torch.float32)
        num_classes = int(model(probe).shape[-1])

    if n == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0, num_classes), dtype=np.float32)

    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    xs = _axis_window_starts(float(mn[0]), float(mx[0]), window_size, stride)
    ys = _axis_window_starts(float(mn[1]), float(mx[1]), window_size, stride)
    zs = _axis_window_starts(float(mn[2]), float(mx[2]), window_size, stride)

    sum_probs = np.zeros((n, num_classes), dtype=np.float64)
    counts = np.zeros((n,), dtype=np.float64)
    rng = np.random.default_rng()

    with torch.no_grad():
        for ox in xs:
            for oy in ys:
                for oz in zs:
                    inside = (
                        (pts[:, 0] >= ox)
                        & (pts[:, 0] <= ox + window_size)
                        & (pts[:, 1] >= oy)
                        & (pts[:, 1] <= oy + window_size)
                        & (pts[:, 2] >= oz)
                        & (pts[:, 2] <= oz + window_size)
                    )
                    idx = np.flatnonzero(inside)
                    k = int(idx.size)
                    if k == 0:
                        continue
                    if k >= points_per_window:
                        sel = rng.choice(idx, size=points_per_window, replace=False)
                    else:
                        sel = rng.choice(idx, size=points_per_window, replace=True)
                    batch = torch.from_numpy(pts[sel]).to(device=device, dtype=torch.float32)
                    batch = batch.unsqueeze(0)
                    logits = model(batch)
                    probs = F.softmax(logits, dim=-1)[0].detach().cpu().numpy()
                    for j in range(points_per_window):
                        pj = int(sel[j])
                        sum_probs[pj] += probs[j]
                        counts[pj] += 1.0

    denom = np.maximum(counts, 1e-6)[:, np.newaxis]
    fused = (sum_probs / denom).astype(np.float32)
    pred = fused.argmax(axis=1).astype(np.int64)
    return pred, fused


def _maybe_voxel_downsample(xyz: np.ndarray, voxel_size: float) -> np.ndarray:
    if voxel_size <= 0:
        return xyz
    pts = np.asarray(xyz, dtype=np.float32, copy=False)
    if pts.shape[0] == 0:
        return pts
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    pcd = pcd.voxel_down_sample(voxel_size=float(voxel_size))
    return np.asarray(pcd.points, dtype=np.float32)


def parse_infer_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tiled semantic inference on a PLY point cloud.")
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to checkpoint.pt")
    p.add_argument("--input", type=Path, required=True, help="Input PLY path")
    p.add_argument("--output", type=Path, required=True, help="Output parent directory (case subdir = input stem)")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--voxel-size", type=float, default=0.0, help="Open3D voxel size; 0 disables downsampling")
    p.add_argument(
        "--window-size",
        type=float,
        default=2.0,
        help="Axis-aligned inference cube side length (same units as cloud)",
    )
    p.add_argument(
        "--stride",
        type=float,
        default=1.5,
        help="Sliding window step (use <= 0.75 * window-size for >= 25%% overlap)",
    )
    p.add_argument(
        "--points-per-window",
        type=int,
        default=8192,
        help="Points sampled per window for forward pass",
    )
    return p.parse_args(argv)


def _load_model_from_checkpoint(ckpt_path: Path, device: torch.device) -> nn.Module:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args_saved = ckpt.get("args") or {}
    d_feat = int(args_saved.get("d_feat", 64))
    model = PointNetSeg(num_classes=4, d_feat=d_feat)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    return model


def run_infer_cli(args: argparse.Namespace) -> Path:
    device = torch.device(args.device)
    ckpt_path = args.checkpoint.expanduser().resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)

    model = _load_model_from_checkpoint(ckpt_path, device)
    xyz = load_xyz(args.input.expanduser().resolve())
    xyz = _maybe_voxel_downsample(xyz, float(args.voxel_size))

    pred, _prob = infer_xyz_tiled(
        model,
        xyz,
        window_size=float(args.window_size),
        stride=float(args.stride),
        points_per_window=int(args.points_per_window),
        device=device,
    )

    case_dir = args.output.expanduser().resolve() / args.input.stem
    meta_extra: dict = {
        "checkpoint": str(ckpt_path),
        "input": str(args.input.expanduser().resolve()),
        "voxel_size": float(args.voxel_size),
        "window_size": float(args.window_size),
        "stride": float(args.stride),
        "points_per_window": int(args.points_per_window),
        "device": str(device),
    }
    export_semantic_run(
        case_dir,
        xyz=xyz,
        labels=pred,
        class_names=list(CLASS_NAMES),
        class_rgb=list(CLASS_RGB),
        meta_extra=meta_extra,
    )
    return case_dir


def main_cli() -> None:
    args = parse_infer_args()
    case_dir = run_infer_cli(args)
    print(case_dir)


if __name__ == "__main__":
    main_cli()
