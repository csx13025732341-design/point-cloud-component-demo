from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline_points.core.export import export_semantic_run
from pipeline_points.core.io_ply import load_xyz
from pipeline_points.semantic.config import load_experiment_config
from pipeline_points.semantic.model import PointNetSeg


def _axis_window_starts(
    mn: float,
    mx: float,
    window_size: float,
    stride: float,
) -> np.ndarray:
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if stride <= 0:
        raise ValueError("stride must be positive")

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

    deduped: list[float] = []
    for start in starts:
        if not deduped or abs(start - deduped[-1]) > 1e-9:
            deduped.append(start)
    return np.array(deduped, dtype=np.float64)


def infer_xyz_tiled(
    model: nn.Module,
    xyz: np.ndarray,
    window_size: float,
    stride: float,
    points_per_window: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(xyz, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("xyz must be shaped (N, 3)")
    validate_inference_setup(
        device=device,
        window_size=window_size,
        stride=stride,
        points_per_window=points_per_window,
        voxel_size=0.0,
    )

    model.eval()
    model = model.to(device)
    with torch.no_grad():
        probe_n = min(max(points_per_window, 1), 8)
        probe = torch.zeros(1, probe_n, 3, device=device, dtype=torch.float32)
        num_classes = int(model(probe).shape[-1])

    n = pts.shape[0]
    if n == 0:
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, num_classes), dtype=np.float32),
        )

    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    xs = _axis_window_starts(float(mn[0]), float(mx[0]), window_size, stride)
    ys = _axis_window_starts(float(mn[1]), float(mx[1]), window_size, stride)
    zs = _axis_window_starts(float(mn[2]), float(mx[2]), window_size, stride)

    sum_probs = np.zeros((n, num_classes), dtype=np.float64)
    counts = np.zeros((n,), dtype=np.float64)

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
                    if idx.size == 0:
                        continue

                    for start in range(0, idx.size, points_per_window):
                        real_idx = idx[start : start + points_per_window]
                        batch = torch.from_numpy(pts[real_idx])
                        batch = batch.to(device=device, dtype=torch.float32).unsqueeze(0)
                        probs = F.softmax(model(batch), dim=-1)[0].detach().cpu().numpy()
                        sum_probs[real_idx] += probs
                        counts[real_idx] += 1.0

    missed = np.flatnonzero(counts == 0)
    if missed.size:
        raise RuntimeError(
            f"tiled inference left {missed.size} covered point(s) without predictions"
        )

    fused = (sum_probs / counts[:, np.newaxis]).astype(np.float32)
    return fused.argmax(axis=1).astype(np.int64), fused


def _maybe_voxel_downsample(xyz: np.ndarray, voxel_size: float) -> np.ndarray:
    if voxel_size <= 0:
        return xyz

    pts = np.asarray(xyz, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("xyz must be shaped (N, 3)")
    if pts.shape[0] == 0:
        return pts

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    downsampled = pcd.voxel_down_sample(voxel_size=float(voxel_size))
    return np.asarray(downsampled.points, dtype=np.float32)


def validate_inference_setup(
    *,
    device: torch.device,
    window_size: float,
    stride: float,
    points_per_window: int,
    voxel_size: float,
) -> None:
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if stride <= 0:
        raise ValueError("stride must be positive")
    if points_per_window < 1:
        raise ValueError("points_per_window must be at least 1")
    if voxel_size < 0:
        raise ValueError("voxel_size must be non-negative")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run tiled semantic inference on a PLY point cloud."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--voxel-size", type=float)
    parser.add_argument("--window-size", type=float)
    parser.add_argument("--stride", type=float)
    parser.add_argument("--points-per-window", type=int)
    return parser.parse_args()


def _load_model_from_checkpoint(ckpt_path: Path, device: torch.device) -> PointNetSeg:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise ValueError("checkpoint must contain a model state dict")

    args_saved = ckpt.get("args") or {}
    if not isinstance(args_saved, dict):
        args_saved = {}

    d_feat = int(args_saved.get("d_feat", 64))
    class_names = ckpt.get("class_names")
    if class_names is None:
        num_classes = 4
    elif isinstance(class_names, list) and class_names:
        num_classes = len(class_names)
    else:
        raise ValueError("checkpoint class_names must be a non-empty list")
    model = PointNetSeg(num_classes=num_classes, d_feat=d_feat)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model


def _case_metadata(
    *,
    checkpoint: Path,
    input_path: Path,
    dataset_config: Path,
    voxel_size: float,
    window_size: float,
    stride: float,
    points_per_window: int,
    device: torch.device,
) -> dict[str, Any]:
    return {
        "checkpoint": str(checkpoint),
        "input": str(input_path),
        "dataset_config": str(dataset_config),
        "voxel_size": float(voxel_size),
        "window_size": float(window_size),
        "stride": float(stride),
        "points_per_window": int(points_per_window),
        "device": str(device),
    }


def main() -> None:
    args = parse_args()
    cfg = load_experiment_config(args.config)

    device_name = args.device if args.device is not None else cfg.train.device
    device = torch.device(device_name)
    voxel_size = args.voxel_size if args.voxel_size is not None else cfg.infer.voxel_size
    window_size = args.window_size if args.window_size is not None else cfg.infer.window_size
    stride = args.stride if args.stride is not None else cfg.infer.stride
    points_per_window = (
        args.points_per_window
        if args.points_per_window is not None
        else cfg.infer.points_per_window
    )
    output_dir = args.output if args.output is not None else cfg.infer.output_dir

    validate_inference_setup(
        device=device,
        window_size=window_size,
        stride=stride,
        points_per_window=points_per_window,
        voxel_size=voxel_size,
    )

    checkpoint = args.checkpoint.expanduser().resolve()
    input_path = args.input.expanduser().resolve()
    model = _load_model_from_checkpoint(checkpoint, device)
    xyz = _maybe_voxel_downsample(load_xyz(input_path), voxel_size)
    pred, _prob = infer_xyz_tiled(
        model,
        xyz,
        window_size=window_size,
        stride=stride,
        points_per_window=points_per_window,
        device=device,
    )

    case_dir = output_dir.expanduser().resolve() / input_path.stem
    export_semantic_run(
        case_dir,
        xyz=xyz,
        labels=pred,
        class_names=list(cfg.dataset.classes),
        class_rgb=list(cfg.dataset.class_rgb),
        meta_extra=_case_metadata(
            checkpoint=checkpoint,
            input_path=input_path,
            dataset_config=cfg.dataset_path,
            voxel_size=voxel_size,
            window_size=window_size,
            stride=stride,
            points_per_window=points_per_window,
            device=device,
        ),
    )
    print(case_dir)


if __name__ == "__main__":
    main()
