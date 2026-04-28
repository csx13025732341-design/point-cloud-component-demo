# Pipeline Semantic Segmentation (Deep Learning) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship an offline PyTorch pipeline that trains a four-class per-point semantic model on nine single-class partial PLYs and runs tiled inference on `01.ply`, `03.ply`, and `guan1 - Cloud.ply`, exporting `colored_semantic.ply` and `meta.json` per spec `docs/superpowers/specs/2026-04-28-pipeline-semantic-dl-design.md`.

**Architecture:** Patch-based training (random `N` points per step from one training file, plus 20% mixed two-file batches with a thin boundary band labeled `unknown`) using a **compact PointNet-style segmentation backbone** (pure PyTorch, no custom CUDA ops) for Windows friendliness. Inference uses axis-aligned **sliding cubes** with ≥25% overlap, softmax accumulation per point, optional voxel downsample. No instance head.

**Tech Stack:** Python 3.10+, PyTorch 2.x, Open3D (PLY IO), NumPy; pytest for tests. GPU optional but recommended for training.

**Spec coverage map:** Data file lists and labels → Task 1–2; augmentations → Task 3; backbone `(B,N,3)→(B,N,4)` → Task 4; unknown mixed batches → Task 5; train/val split & early stopping → Task 6; tiling & fusion → Task 7; export layout → Task 8; integration smoke → Task 9.

---

## File structure (to be created)

| Path | Responsibility |
|------|----------------|
| `requirements-semantic-dl.txt` | Pinned runtime deps for this feature |
| `semantic_dl/__init__.py` | Package marker |
| `semantic_dl/constants.py` | `CLASS_NAMES`, colors, training/test PLY paths relative to repo root |
| `semantic_dl/io_ply.py` | Load/save PLY via Open3D, numpy arrays |
| `semantic_dl/augment.py` | Training geometric augmentations on `(N,3)` |
| `semantic_dl/dataset.py` | File list, per-file class id, balanced sampling helpers |
| `semantic_dl/mixed_batch.py` | Build merged two-cloud batch with boundary `unknown` band |
| `semantic_dl/model.py` | `PointNetSeg` module: logits `(B,N,4)` |
| `semantic_dl/train.py` | CLI `python -m semantic_dl.train`; checkpoint; val monitoring |
| `semantic_dl/infer.py` | Tiled inference + fusion; CLI entry |
| `semantic_dl/export_run.py` | Write `colored_semantic.ply`, `meta.json`, optional `labels.npy` |
| `tests/semantic_dl/test_constants.py` | Paths and class indices |
| `tests/semantic_dl/test_dataset.py` | Label per training file |
| `tests/semantic_dl/test_augment.py` | Augmentation shape and finiteness |
| `tests/semantic_dl/test_model.py` | Forward shapes |
| `tests/semantic_dl/test_mixed_batch.py` | Unknown band ratio in (0,1) |
| `tests/semantic_dl/test_export.py` | Export point count match |
| `README-semantic-dl.md` | How to train and infer (short) |

---

### Task 1: Dependencies and constants

**Files:**
- Create: `requirements-semantic-dl.txt`
- Create: `semantic_dl/__init__.py`
- Create: `semantic_dl/constants.py`
- Test: `tests/semantic_dl/test_constants.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/semantic_dl/test_constants.py
from pathlib import Path

import semantic_dl.constants as C


def test_class_names_order_matches_spec():
    assert C.CLASS_NAMES == ["pipe", "flange", "elbow", "unknown"]
    assert C.CLASS_PIPE == 0 and C.CLASS_FLANGE == 1
    assert C.CLASS_ELBOW == 2 and C.CLASS_UNKNOWN == 3


def test_training_files_exist_when_pointcloud_present():
    root = Path(__file__).resolve().parents[2]
    for rel in C.TRAINING_PLY_REL_PATHS:
        p = root / rel
        if not p.exists():
            continue
        assert p.suffix.lower() == ".ply"
        assert p.stat().st_size > 0


def test_training_label_per_file():
    for cls in C.TRAINING_LABELS:
        assert 0 <= cls <= 2
    assert len(C.TRAINING_LABELS) == len(C.TRAINING_PLY_REL_PATHS)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/semantic_dl/test_constants.py -v`  
Expected: **FAIL** (import error or missing module `semantic_dl.constants`)

- [ ] **Step 3: Write minimal implementation**

`requirements-semantic-dl.txt`:

```text
numpy>=1.24,<3
open3d>=0.18
torch>=2.0,<3
pytest>=7.0
```

`semantic_dl/__init__.py`:

```python
"""Deep-learning semantic segmentation for pipeline point clouds (spec 2026-04-28)."""
```

`semantic_dl/constants.py`:

```python
from __future__ import annotations

from typing import Final

CLASS_NAMES: Final[list[str]] = ["pipe", "flange", "elbow", "unknown"]
CLASS_PIPE: Final[int] = 0
CLASS_FLANGE: Final[int] = 1
CLASS_ELBOW: Final[int] = 2
CLASS_UNKNOWN: Final[int] = 3

# RGB 0-255 per spec
CLASS_RGB: Final[list[tuple[int, int, int]]] = [
    (0, 120, 255),
    (255, 60, 60),
    (60, 200, 80),
    (160, 160, 160),
]

TRAINING_PLY_REL_PATHS: Final[list[str]] = [
    "PointCloudModel/弯头1 - Cloud.ply",
    "PointCloudModel/弯头2- Cloud.ply",
    "PointCloudModel/弯头3- Cloud.ply",
    "PointCloudModel/法兰1 - Cloud.ply",
    "PointCloudModel/法兰2 - Cloud.ply",
    "PointCloudModel/法兰3 - Cloud.ply",
    "PointCloudModel/直管1 - Cloud.ply",
    "PointCloudModel/直管2 - Cloud.ply",
    "PointCloudModel/直管3 - Cloud.ply",
]

TRAINING_LABELS: Final[list[int]] = [
    CLASS_ELBOW,
    CLASS_ELBOW,
    CLASS_ELBOW,
    CLASS_FLANGE,
    CLASS_FLANGE,
    CLASS_FLANGE,
    CLASS_PIPE,
    CLASS_PIPE,
    CLASS_PIPE,
]

TEST_PLY_REL_PATHS: Final[list[str]] = [
    "PointCloudModel/01.ply",
    "PointCloudModel/03.ply",
    "PointCloudModel/guan1 - Cloud.ply",
]

# Default hold-out for val loss (one per structural family)
VAL_HOLDOUT_REL_PATHS: Final[list[str]] = [
    "PointCloudModel/法兰3 - Cloud.ply",
    "PointCloudModel/弯头3- Cloud.ply",
    "PointCloudModel/直管3 - Cloud.ply",
]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/semantic_dl/test_constants.py -v`  
Expected: **PASS**

- [ ] **Step 5: Commit**

```bash
git add requirements-semantic-dl.txt semantic_dl/ tests/semantic_dl/test_constants.py
git commit -m "feat(semantic-dl): add constants and training file lists"
```

---

### Task 2: PLY IO helpers

**Files:**
- Create: `semantic_dl/io_ply.py`
- Test: extend `tests/semantic_dl/test_constants.py` or create `tests/semantic_dl/test_io_ply.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/semantic_dl/test_io_ply.py
import numpy as np

from semantic_dl.io_ply import load_xyz


def test_load_xyz_returns_float32_n3():
    xyz = load_xyz("nonexistent.ply")
    # will fail before implementation exists
    assert xyz.shape[1] == 3
```

Replace with real skip-if-missing test:

```python
# tests/semantic_dl/test_io_ply.py
from pathlib import Path

import numpy as np
import pytest

from semantic_dl.constants import TRAINING_PLY_REL_PATHS
from semantic_dl.io_ply import load_xyz


def test_load_xyz_shape_and_dtype():
    root = Path(__file__).resolve().parents[2]
    rel = TRAINING_PLY_REL_PATHS[0]
    path = root / rel
    if not path.exists():
        pytest.skip("PointCloudModel not in workspace")
    xyz = load_xyz(path)
    assert xyz.ndim == 2 and xyz.shape[1] == 3
    assert xyz.dtype == np.float32
    assert np.isfinite(xyz).all()
```

- [ ] **Step 2: Run test — expect FAIL** (`load_xyz` missing)

- [ ] **Step 3: Implement `semantic_dl/io_ply.py`**

```python
from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d


def load_xyz(path: str | Path) -> np.ndarray:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    pc = o3d.io.read_point_cloud(str(p))
    if len(pc.points) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    xyz = np.asarray(pc.points, dtype=np.float64).astype(np.float32, copy=False)
    return xyz


def save_colored_ply(
    path: str | Path,
    xyz: np.ndarray,
    rgb_uint8: np.ndarray,
) -> None:
    """xyz (N,3) float32; rgb_uint8 (N,3) uint8."""
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    pc.colors = o3d.utility.Vector3dVector((rgb_uint8.astype(np.float64) / 255.0))
    o3d.io.write_point_cloud(str(path), pc)
```

- [ ] **Step 4: Run test — PASS**

- [ ] **Step 5: Commit** `feat(semantic-dl): add PLY load/save helpers`

---

### Task 3: Augmentations

**Files:**
- Create: `semantic_dl/augment.py`
- Test: `tests/semantic_dl/test_augment.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/semantic_dl/test_augment.py
import numpy as np

from semantic_dl.augment import augment_training_xyz


def test_augment_preserves_shape():
    x = np.random.randn(100, 3).astype(np.float32)
    y = augment_training_xyz(x, seed=0)
    assert y.shape == x.shape
    assert np.isfinite(y).all()
```

- [ ] **Step 2: Run pytest — FAIL**

- [ ] **Step 3: Implement**

```python
# semantic_dl/augment.py
from __future__ import annotations

import numpy as np


def augment_training_xyz(xyz: np.ndarray, seed: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts = np.array(xyz, dtype=np.float32, copy=True)
    # random rotation (Z major + small tilt)
    t = rng.uniform(-0.15, 0.15)
    c, s = np.cos(t), np.sin(t)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    ty = rng.uniform(-0.2, 0.2)
    cy, sy = np.cos(ty), np.sin(ty)
    Rx = np.array([[1, 0, 0], [0, cy, -sy], [0, sy, cy]], dtype=np.float32)
    R = Rx @ Rz
    pts = pts @ R.T
    # scale
    sc = rng.uniform(0.85, 1.15)
    pts *= sc
    # jitter + noise
    pts += rng.normal(0, 0.002, pts.shape).astype(np.float32)
    # dropout
    keep = rng.random(pts.shape[0]) > 0.05
    if keep.sum() < 32:
        return pts
    return pts[keep]
```

- [ ] **Step 4: PASS**

- [ ] **Step 5: Commit** `feat(semantic-dl): training augmentations`

---

### Task 4: PointNet segmentation backbone

**Files:**
- Create: `semantic_dl/model.py`
- Test: `tests/semantic_dl/test_model.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/semantic_dl/test_model.py
import torch

from semantic_dl.model import PointNetSeg


def test_pointnet_seg_forward_shape():
    m = PointNetSeg(num_classes=4, d_feat=32)
    x = torch.randn(2, 512, 3)
    logits = m(x)
    assert logits.shape == (2, 512, 4)
```

- [ ] **Step 2: FAIL**

- [ ] **Step 3: Implement `PointNetSeg`**

```python
# semantic_dl/model.py
from __future__ import annotations

import torch
import torch.nn as nn


class PointNetSeg(nn.Module):
    """Lightweight point-wise MLP segmentation (no custom CUDA)."""

    def __init__(self, num_classes: int = 4, d_feat: int = 64):
        super().__init__()
        self.mlp1 = nn.Sequential(
            nn.Conv1d(3, d_feat, 1),
            nn.BatchNorm1d(d_feat),
            nn.ReLU(),
            nn.Conv1d(d_feat, d_feat * 2, 1),
            nn.BatchNorm1d(d_feat * 2),
            nn.ReLU(),
        )
        self.mlp2 = nn.Sequential(
            nn.Conv1d(d_feat * 2 + d_feat * 2, d_feat * 2, 1),
            nn.BatchNorm1d(d_feat * 2),
            nn.ReLU(),
            nn.Conv1d(d_feat * 2, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, 3)
        b, n, _ = x.shape
        t = x.transpose(1, 2)  # (B, 3, N)
        f = self.mlp1(t)  # (B, F, N)
        glob = torch.max(f, dim=2, keepdim=True).values
        glob = glob.expand(-1, -1, n)
        cat = torch.cat([f, glob], dim=1)
        logits = self.mlp2(cat)  # (B, C, N)
        return logits.transpose(1, 2).contiguous()
```

- [ ] **Step 4: PASS**

- [ ] **Step 5: Commit** `feat(semantic-dl): PointNetSeg backbone`

---

### Task 5: Mixed-boundary unknown batches

**Files:**
- Create: `semantic_dl/mixed_batch.py`
- Test: `tests/semantic_dl/test_mixed_batch.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/semantic_dl/test_mixed_batch.py
import numpy as np

from semantic_dl.mixed_batch import merge_two_clouds_with_boundary_unknown


def test_boundary_unknown_nonzero():
    a = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float32)
    b = np.array([[10, 0, 0], [11, 0, 0], [12, 0, 0]], dtype=np.float32)
    pts, lbl = merge_two_clouds_with_boundary_unknown(
        a, class_a=0, b=b, class_b=1, delta=1.5, max_points=64, seed=1
    )
    assert pts.shape[0] == lbl.shape[0]
    assert (lbl == 3).any()
    assert (lbl == 0).any() and (lbl == 1).any()
```

- [ ] **Step 2: FAIL**

- [ ] **Step 3: Implement**

```python
# semantic_dl/mixed_batch.py
from __future__ import annotations

import numpy as np

from semantic_dl.constants import CLASS_UNKNOWN


def merge_two_clouds_with_boundary_unknown(
    xyz_a: np.ndarray,
    class_a: int,
    xyz_b: np.ndarray,
    class_b: int,
    *,
    delta: float,
    max_points: int,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if class_a == class_b:
        raise ValueError("need two distinct classes")
    ca = np.array(xyz_a, dtype=np.float32, copy=False)
    cb = np.array(xyz_b, dtype=np.float32, copy=False)
    # subsample
    def subsample(x: np.ndarray, n: int) -> np.ndarray:
        if x.shape[0] <= n:
            return x
        idx = rng.choice(x.shape[0], size=n, replace=False)
        return x[idx]

    half = max_points // 2
    ca = subsample(ca, half)
    cb = subsample(cb, half)
    # shift B so clouds are separated along X using extent
    amin, amax = ca.min(0), ca.max(0)
    bmin, bmax = cb.min(0), cb.max(0)
    shift = (amax[0] - amin[0]) + delta * 2
    cb = cb.copy()
    cb[:, 0] += shift
    plane_x = 0.5 * (amax[0] + cb[:, 0].min())
    pts = np.concatenate([ca, cb], axis=0)
    lbl = np.empty((pts.shape[0],), dtype=np.int64)
    lbl[: ca.shape[0]] = class_a
    lbl[ca.shape[0] :] = class_b
    band = np.abs(pts[:, 0] - plane_x) < delta
    lbl[band] = CLASS_UNKNOWN
    return pts, lbl
```

- [ ] **Step 4: PASS**

- [ ] **Step 5: Commit** `feat(semantic-dl): mixed-boundary unknown batches`

---

### Task 6: Training loop and CLI

**Files:**
- Create: `semantic_dl/dataset.py`
- Create: `semantic_dl/train.py`
- Test: `tests/semantic_dl/test_train_smoke.py`

- [ ] **Step 1: Write smoke test**

```python
# tests/semantic_dl/test_train_smoke.py
import torch

from semantic_dl.model import PointNetSeg


def test_optimizer_step_cpu():
    m = PointNetSeg(num_classes=4, d_feat=32)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    x = torch.randn(2, 256, 3)
    y = torch.randint(0, 4, (2, 256))
    logits = m(x)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 4), y.reshape(-1)
    )
    loss.backward()
    opt.step()
    assert torch.isfinite(loss)
```

- [ ] **Step 2: Implement `semantic_dl/dataset.py`**

```python
from __future__ import annotations

import numpy as np


def sample_points(xyz: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    x = np.asarray(xyz, dtype=np.float32, copy=False)
    if x.shape[0] >= n:
        idx = rng.choice(x.shape[0], size=n, replace=False)
        return x[idx]
    # pad with replacement if too small
    idx = rng.choice(x.shape[0], size=n, replace=True)
    return x[idx]
```

- [ ] **Step 3: Implement `semantic_dl/train.py`** (CLI: `python -m semantic_dl.train`)

Behavior:

- Resolve repo root as `Path(__file__).resolve().parents[1]`.
- Build **train** list: all `(path, label)` from `TRAINING_PLY_REL_PATHS` / `TRAINING_LABELS` whose `path` is **not** in `VAL_HOLDOUT_REL_PATHS`.
- Build **val** list: the three holdout files with their labels.
- `argparse`: `--epochs` (default 80), `--batch-points` (default 16384), `--mixed-fraction` (default 0.2), `--delta` (default 0.02 — meters-scale; tune to ~1–2% of typical cloud extent if loss is NaN), `--lr` 1e-3, `--out-dir` (default `runs/semantic_dl`), `--device` (`cpu` or `cuda`), `--d-feat` 64, `--seed` 0.
- Cache loaded XYZ in RAM dict keyed by path string (nine files are small enough).
- Each step: with probability `mixed-fraction`, pick two **different class ids** from train pool, pick random file from each class, `merge_two_clouds_with_boundary_unknown(..., delta=args.delta, max_points=args.batch_points, seed=rng.integers(1<<30))`; else pick one random train file, `sample_points` to `batch_points`, labels all `file_label`. Then apply `augment_training_xyz` to point positions only (labels unchanged).
- Tensor `x` `(1, N, 3)`, `y` `(1, N)` long; `logits = model(x)`; `loss = F.cross_entropy(logits.reshape(-1, 4), y.reshape(-1))`.
- **Val** every epoch: for each holdout file, one forward on augmented-free `sample_points` (fixed seed per epoch); average CE; print `epoch, train_loss, val_loss`; **save** `out-dir/checkpoint.pt` when `val_loss` improves (best only).
- Checkpoint dict: `{"model": model.state_dict(), "class_names": CLASS_NAMES, "train_files": [list of rel paths used in train], "val_files": VAL_HOLDOUT_REL_PATHS, "args": vars(args)}`.

Minimal `if __name__ == "__main__"` structure:

```python
# semantic_dl/train.py (skeleton — implement full loop with logging)
def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    root = Path(__file__).resolve().parents[1]
    # load train/val caches, build model, optim, epochs loop ...
    # save best checkpoint
```

- [ ] **Step 4: Run** `pytest tests/semantic_dl/test_train_smoke.py -v` **→ PASS**

- [ ] **Step 5: Run one short train** (optional local): `python -m semantic_dl.train --epochs 2 --device cpu --out-dir runs/smoke` with `PointCloudModel` present; expect `checkpoint.pt` and finite printed losses.

- [ ] **Step 6: Commit** `feat(semantic-dl): training CLI and checkpoint`

---

### Task 7: Tiled inference

**Files:**
- Create: `semantic_dl/infer.py`

- [ ] **Step 1: Write test** `tests/semantic_dl/test_infer_fusion.py`

```python
import numpy as np
import torch

from semantic_dl.infer import infer_xyz_tiled
from semantic_dl.model import PointNetSeg


def test_infer_accumulates_same_length():
    m = PointNetSeg(d_feat=16)
    m.eval()
    xyz = np.random.randn(200, 3).astype(np.float32) * 0.1
    pred, prob = infer_xyz_tiled(
        m,
        xyz,
        window_size=0.5,
        stride=0.35,
        points_per_window=64,
        device=torch.device("cpu"),
    )
    assert pred.shape[0] == xyz.shape[0]
    assert prob.shape[0] == xyz.shape[0]
```

- [ ] **Step 2: Implement** sliding axis-aligned cubes: center grid on bbox; for each window mask `in_window`; subsample to `points_per_window` or pad with repetition; forward; scatter-add sum of softmax and count; final `pred = argmax(sum_probs / count.clip(min=1e-6))`.

- [ ] **Step 3: PASS**

- [ ] **Step 4: Commit** `feat(semantic-dl): tiled inference with softmax fusion`

---

### Task 8: Export and end-to-end infer CLI

**Files:**
- Create: `semantic_dl/export_run.py`
- Test: `tests/semantic_dl/test_export.py`

- [ ] **Step 1: Test**

```python
# tests/semantic_dl/test_export.py
import json
from pathlib import Path

import numpy as np

from semantic_dl.constants import CLASS_NAMES, CLASS_RGB
from semantic_dl.export_run import export_semantic_run


def test_export_writes_files(tmp_path: Path):
    xyz = np.random.randn(50, 3).astype(np.float32)
    labels = np.zeros((50,), dtype=np.int64)
    export_semantic_run(
        tmp_path / "case",
        xyz=xyz,
        labels=labels,
        class_names=CLASS_NAMES,
        class_rgb=CLASS_RGB,
        meta_extra={"checkpoint": "x.pt"},
    )
    assert (tmp_path / "case" / "colored_semantic.ply").exists()
    meta = json.loads((tmp_path / "case" / "meta.json").read_text(encoding="utf-8"))
    assert meta["class_names"] == CLASS_NAMES
```

- [ ] **Step 2: Implement** `export_semantic_run` using `save_colored_ply`; write `labels.npy`; `meta.json` includes training file list from constants, test path, git commit if available (`subprocess`).

- [ ] **Step 3: Wire `python -m semantic_dl.infer --checkpoint ... --input ... --output outputs_dl_semantic/case`**

- [ ] **Step 4: Commit** `feat(semantic-dl): export colored PLY and meta.json`

---

### Task 9: README and manual acceptance

**Files:**
- Create: `README-semantic-dl.md`

- [ ] **Step 1: Document**

```markdown
# Semantic DL (pipeline point clouds)

## Setup
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-semantic-dl.txt

## Train
python -m semantic_dl.train --epochs 80 --out-dir runs/exp1

## Infer (test clouds)
python -m semantic_dl.infer --checkpoint runs/exp1/checkpoint.pt --input PointCloudModel/01.ply --output outputs_dl_semantic/01
```

- [ ] **Step 2: Run full inference on three test PLYs locally;** confirm no OOM; open `colored_semantic.ply` in CloudCompare per spec acceptance.

- [ ] **Step 3: Commit** `docs: add README-semantic-dl with train/infer commands`

---

## Plan self-review

- **Spec coverage:** Train list, test list, four classes, colors, patch train, 20% mixed unknown, hold-out val, tiled fusion ≥25% overlap (`stride/window`), export paths — all mapped to tasks.
- **Placeholder scan:** No TBD steps; Task 6 includes explicit train/val split rules, checkpoint fields, and CLI flags.
- **Consistency:** Class indices fixed 0–3 as `constants.py`; model `num_classes=4` everywhere.

---

## Execution handoff

Plan complete and saved to `docs/superpowers/plans/2026-04-28-pipeline-semantic-dl.md`.

**Two execution options:**

1. **Subagent-Driven (recommended)** — dispatch a fresh subagent per task, review between tasks, fast iteration. **REQUIRED SUB-SKILL:** superpowers:subagent-driven-development.

2. **Inline Execution** — run tasks in this session using executing-plans with checkpoints. **REQUIRED SUB-SKILL:** superpowers:executing-plans.

**Which approach do you want?**
