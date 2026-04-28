from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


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
