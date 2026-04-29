# 项目框架重构实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 按 `docs/superpowers/specs/2026-04-29-project-framework-refactor-design.md` 把当前点云语义分割项目重构成清晰的研究实验工作台。

**Architecture:** 新结构以 `src/pipeline_points/` 为源码根目录，`core` 放可复用点云 I/O、导出和路径工具，`semantic` 放当前唯一可运行的深度学习语义分割路线。数据集和实验参数迁移到 `configs/`，真实 PLY 数据移动到 `data/raw/PointCloudModel/`，非 DL 路线只保留精简设计文档。

**Tech Stack:** Python 3、PyTorch、Open3D、NumPy、PyYAML、pytest。

---

## 文件结构

本计划完成后，仓库的主要结构如下：

```text
src/
  pipeline_points/
    __init__.py
    core/
      __init__.py
      export.py
      io_ply.py
      paths.py
    semantic/
      __init__.py
      augment.py
      config.py
      dataset.py
      infer.py
      mixed_batch.py
      model.py
      train.py
configs/
  datasets/
    pipeline_semantic.yaml
  experiments/
    semantic_pointnet_baseline.yaml
data/
  raw/
    PointCloudModel/
docs/
  designs/
    geometry-first.md
    instance-segmentation.md
    semantic-dl.md
    skeleton-first.md
tests/
  core/
  semantic/
tools/
  inspect_pointclouds.py
README.md
requirements.txt
pytest.ini
```

`semantic_dl/` 和 `tests/semantic_dl/` 在迁移完成后删除。`README-semantic-dl.md` 内容合并到 `README.md` 后删除。`docs/superpowers/plans/` 中旧计划和重复历史 spec 在文档清理任务中删除或合并。

---

### Task 1: 基础目录、依赖和忽略规则

**Files:**
- Create: `src/pipeline_points/__init__.py`
- Create: `src/pipeline_points/core/__init__.py`
- Create: `src/pipeline_points/semantic/__init__.py`
- Create: `configs/datasets/pipeline_semantic.yaml`
- Create: `configs/experiments/semantic_pointnet_baseline.yaml`
- Modify: `requirements-semantic-dl.txt`
- Create: `requirements.txt`
- Modify: `.gitignore`
- Modify: `pytest.ini`
- Test: `tests/semantic/test_config_files_exist.py`

- [ ] **Step 1: Write the failing test**

Create `tests/semantic/test_config_files_exist.py`:

```python
from pathlib import Path


def test_refactor_config_files_exist():
    root = Path(__file__).resolve().parents[2]
    assert (root / "configs/datasets/pipeline_semantic.yaml").is_file()
    assert (root / "configs/experiments/semantic_pointnet_baseline.yaml").is_file()


def test_src_package_exists():
    root = Path(__file__).resolve().parents[2]
    assert (root / "src/pipeline_points/__init__.py").is_file()
    assert (root / "src/pipeline_points/core/__init__.py").is_file()
    assert (root / "src/pipeline_points/semantic/__init__.py").is_file()
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```powershell
pytest tests/semantic/test_config_files_exist.py -v
```

Expected: FAIL because `src/pipeline_points/` and config files do not exist yet.

- [ ] **Step 3: Create package markers**

Create `src/pipeline_points/__init__.py`:

```python
"""Research workspace for pipeline point-cloud experiments."""
```

Create `src/pipeline_points/core/__init__.py`:

```python
"""Reusable point-cloud I/O, export, and path helpers."""
```

Create `src/pipeline_points/semantic/__init__.py`:

```python
"""Deep-learning semantic segmentation route for pipeline point clouds."""
```

- [ ] **Step 4: Add dataset config**

Create `configs/datasets/pipeline_semantic.yaml`:

```yaml
classes:
  - pipe
  - flange
  - elbow
  - unknown
colors:
  pipe: [0, 120, 255]
  flange: [255, 60, 60]
  elbow: [60, 200, 80]
  unknown: [160, 160, 160]
data_root: data/raw/PointCloudModel
train:
  - path: 弯头1 - Cloud.ply
    label: elbow
  - path: 弯头2- Cloud.ply
    label: elbow
  - path: 弯头3- Cloud.ply
    label: elbow
  - path: 法兰1 - Cloud.ply
    label: flange
  - path: 法兰2 - Cloud.ply
    label: flange
  - path: 法兰3 - Cloud.ply
    label: flange
  - path: 直管1 - Cloud.ply
    label: pipe
  - path: 直管2 - Cloud.ply
    label: pipe
  - path: 直管3 - Cloud.ply
    label: pipe
val:
  - path: 法兰3 - Cloud.ply
    label: flange
  - path: 弯头3- Cloud.ply
    label: elbow
  - path: 直管3 - Cloud.ply
    label: pipe
test:
  - path: 01.ply
  - path: 03.ply
  - path: guan1 - Cloud.ply
```

- [ ] **Step 5: Add experiment config**

Create `configs/experiments/semantic_pointnet_baseline.yaml`:

```yaml
dataset: configs/datasets/pipeline_semantic.yaml
model:
  name: pointnet_seg
  d_feat: 64
train:
  epochs: 80
  batch_points: 16384
  mixed_fraction: 0.2
  delta: 0.02
  lr: 0.001
  seed: 0
  device: cpu
  out_dir: runs/semantic_pointnet_baseline
infer:
  window_size: 2.0
  stride: 1.5
  points_per_window: 8192
  voxel_size: 0.0
  output_dir: outputs/semantic
```

- [ ] **Step 6: Update dependencies**

Replace `requirements-semantic-dl.txt` with:

```text
numpy>=1.24,<3
open3d>=0.18
PyYAML>=6.0
torch>=2.0,<3
pytest>=7.0
```

Create `requirements.txt` with the same content:

```text
numpy>=1.24,<3
open3d>=0.18
PyYAML>=6.0
torch>=2.0,<3
pytest>=7.0
```

- [ ] **Step 7: Update pytest path**

Replace `pytest.ini` with:

```ini
[pytest]
pythonpath = src .
```

- [ ] **Step 8: Update gitignore**

Replace `.gitignore` with:

```gitignore
.worktrees/

__pycache__/
.pytest_cache/

# Local data and experiment outputs
data/raw/
runs/
outputs/
outputs_dl_semantic/
outputs_dl_semantic_smoke/

# Local brainstorming companion state
.superpowers/
```

- [ ] **Step 9: Run test to verify it passes**

Run:

```powershell
pytest tests/semantic/test_config_files_exist.py -v
```

Expected: PASS.

- [ ] **Step 10: Commit**

```powershell
git add .gitignore pytest.ini requirements.txt requirements-semantic-dl.txt configs src/pipeline_points tests/semantic/test_config_files_exist.py
git commit -m "chore: scaffold refactored experiment workspace"
```

---

### Task 2: Core path, PLY I/O, and export helpers

**Files:**
- Create: `src/pipeline_points/core/paths.py`
- Create: `src/pipeline_points/core/io_ply.py`
- Create: `src/pipeline_points/core/export.py`
- Test: `tests/core/test_paths.py`
- Test: `tests/core/test_io_ply.py`
- Test: `tests/core/test_export.py`

- [ ] **Step 1: Write failing path tests**

Create `tests/core/test_paths.py`:

```python
from pathlib import Path

from pipeline_points.core.paths import repo_root, resolve_repo_path


def test_repo_root_contains_pytest_ini():
    assert (repo_root() / "pytest.ini").is_file()


def test_resolve_repo_path_returns_absolute_path():
    p = resolve_repo_path("configs/datasets/pipeline_semantic.yaml")
    assert p.is_absolute()
    assert p == repo_root() / Path("configs/datasets/pipeline_semantic.yaml")
```

- [ ] **Step 2: Write failing I/O and export tests**

Create `tests/core/test_io_ply.py`:

```python
from pathlib import Path

import numpy as np
import pytest

from pipeline_points.core.io_ply import load_xyz, save_colored_ply


def test_load_xyz_shape_and_dtype():
    path = Path("data/raw/PointCloudModel/弯头1 - Cloud.ply")
    if not path.exists():
        pytest.skip("local point cloud data is not present")
    xyz = load_xyz(path)
    assert xyz.ndim == 2
    assert xyz.shape[1] == 3
    assert xyz.dtype == np.float32
    assert np.isfinite(xyz).all()


def test_save_colored_ply_writes_file(tmp_path: Path):
    xyz = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
    rgb = np.array([[255, 0, 0], [0, 255, 0]], dtype=np.uint8)
    out = tmp_path / "colored.ply"
    save_colored_ply(out, xyz, rgb)
    assert out.is_file()
    assert out.stat().st_size > 0
```

Create `tests/core/test_export.py`:

```python
import json
from pathlib import Path

import numpy as np

from pipeline_points.core.export import export_semantic_run


def test_export_semantic_run_writes_expected_files(tmp_path: Path):
    xyz = np.random.randn(8, 3).astype(np.float32)
    labels = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64)
    export_semantic_run(
        tmp_path / "case",
        xyz=xyz,
        labels=labels,
        class_names=["pipe", "flange", "elbow", "unknown"],
        class_rgb=[(0, 120, 255), (255, 60, 60), (60, 200, 80), (160, 160, 160)],
        meta_extra={"checkpoint": "runs/x/checkpoint.pt"},
    )

    assert (tmp_path / "case/colored_semantic.ply").is_file()
    assert (tmp_path / "case/labels.npy").is_file()
    meta = json.loads((tmp_path / "case/meta.json").read_text(encoding="utf-8"))
    assert meta["class_names"] == ["pipe", "flange", "elbow", "unknown"]
    assert meta["checkpoint"] == "runs/x/checkpoint.pt"
    assert np.load(tmp_path / "case/labels.npy").dtype == np.int32
```

- [ ] **Step 3: Run tests to verify they fail**

Run:

```powershell
pytest tests/core -v
```

Expected: FAIL because `pipeline_points.core.paths`, `io_ply`, and `export` are missing.

- [ ] **Step 4: Implement path helpers**

Create `src/pipeline_points/core/paths.py`:

```python
from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    """Return the repository root from the installed source tree."""
    return Path(__file__).resolve().parents[3]


def resolve_repo_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return repo_root() / p
```

- [ ] **Step 5: Implement PLY I/O**

Create `src/pipeline_points/core/io_ply.py`:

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
    return np.asarray(pc.points, dtype=np.float64).astype(np.float32, copy=False)


def save_colored_ply(path: str | Path, xyz: np.ndarray, rgb_uint8: np.ndarray) -> None:
    pts = np.asarray(xyz, dtype=np.float32)
    rgb = np.asarray(rgb_uint8, dtype=np.uint8)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("xyz must be shaped (N, 3)")
    if rgb.shape != pts.shape:
        raise ValueError("rgb_uint8 must be shaped (N, 3)")

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    pc.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64) / 255.0)
    o3d.io.write_point_cloud(str(p), pc)
```

- [ ] **Step 6: Implement export helper**

Create `src/pipeline_points/core/export.py`:

```python
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from pipeline_points.core.io_ply import save_colored_ply
from pipeline_points.core.paths import repo_root


def _git_head() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root(),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def export_semantic_run(
    output_dir: str | Path,
    *,
    xyz: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    class_rgb: list[tuple[int, int, int]],
    meta_extra: dict[str, Any] | None = None,
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    pts = np.asarray(xyz, dtype=np.float32)
    lab = np.asarray(labels, dtype=np.int64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("xyz must be shaped (N, 3)")
    if lab.shape != (pts.shape[0],):
        raise ValueError("labels length must match xyz rows")

    pal = np.asarray(class_rgb, dtype=np.uint8)
    if pal.ndim != 2 or pal.shape[1] != 3:
        raise ValueError("class_rgb must be shaped (C, 3)")
    if lab.size and (lab.min() < 0 or lab.max() >= pal.shape[0]):
        raise ValueError("labels out of range for class_rgb")

    save_colored_ply(out / "colored_semantic.ply", pts, pal[lab])
    np.save(out / "labels.npy", lab.astype(np.int32, copy=False))

    meta: dict[str, Any] = {
        "class_names": list(class_names),
        "class_rgb": [list(t) for t in class_rgb],
    }
    gh = _git_head()
    if gh is not None:
        meta["git_commit"] = gh
    if meta_extra:
        meta.update(meta_extra)

    (out / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
```

- [ ] **Step 7: Run core tests**

Run:

```powershell
pytest tests/core -v
```

Expected: PASS, with `test_load_xyz_shape_and_dtype` skipped if local data has not been moved yet.

- [ ] **Step 8: Commit**

```powershell
git add src/pipeline_points/core tests/core
git commit -m "feat: add core point cloud helpers"
```

---

### Task 3: Semantic config loader and class metadata

**Files:**
- Create: `src/pipeline_points/semantic/config.py`
- Test: `tests/semantic/test_config.py`

- [ ] **Step 1: Write failing config tests**

Create `tests/semantic/test_config.py`:

```python
from pipeline_points.semantic.config import (
    CLASS_ELBOW,
    CLASS_FLANGE,
    CLASS_NAMES,
    CLASS_PIPE,
    CLASS_UNKNOWN,
    load_experiment_config,
)


def test_class_indices_match_design():
    assert CLASS_NAMES == ["pipe", "flange", "elbow", "unknown"]
    assert CLASS_PIPE == 0
    assert CLASS_FLANGE == 1
    assert CLASS_ELBOW == 2
    assert CLASS_UNKNOWN == 3


def test_load_baseline_experiment_config():
    cfg = load_experiment_config("configs/experiments/semantic_pointnet_baseline.yaml")
    assert cfg.dataset.classes == CLASS_NAMES
    assert cfg.dataset.class_to_index["pipe"] == 0
    assert len(cfg.dataset.train) == 9
    assert len(cfg.dataset.val) == 3
    assert len(cfg.dataset.test) == 3
    assert cfg.model.d_feat == 64
    assert cfg.train.batch_points == 16384
    assert cfg.infer.points_per_window == 8192
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```powershell
pytest tests/semantic/test_config.py -v
```

Expected: FAIL because `pipeline_points.semantic.config` is missing.

- [ ] **Step 3: Implement config loader**

Create `src/pipeline_points/semantic/config.py`:

```python
from __future__ import annotations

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


def load_dataset_config(path: str | Path) -> DatasetConfig:
    raw = _read_yaml(path)
    classes = list(raw["classes"])
    if classes != CLASS_NAMES:
        raise ValueError(f"classes must be {CLASS_NAMES}")

    colors = {
        name: tuple(int(v) for v in raw["colors"][name])
        for name in classes
    }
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
```

- [ ] **Step 4: Run config tests**

Run:

```powershell
pytest tests/semantic/test_config.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add src/pipeline_points/semantic/config.py tests/semantic/test_config.py
git commit -m "feat: load semantic experiment configs"
```

---

### Task 4: Move semantic dataset, augmentation, model, and mixed batches

**Files:**
- Create: `src/pipeline_points/semantic/dataset.py`
- Create: `src/pipeline_points/semantic/augment.py`
- Create: `src/pipeline_points/semantic/mixed_batch.py`
- Create: `src/pipeline_points/semantic/model.py`
- Test: `tests/semantic/test_dataset.py`
- Move/update: `tests/semantic/test_augment.py`
- Move/update: `tests/semantic/test_mixed_batch.py`
- Move/update: `tests/semantic/test_model.py`
- Move/update: `tests/semantic/test_train_smoke.py`

- [ ] **Step 1: Write failing dataset test**

Create `tests/semantic/test_dataset.py`:

```python
import numpy as np

from pipeline_points.semantic.config import load_experiment_config
from pipeline_points.semantic.dataset import label_index, sample_points


def test_sample_points_returns_requested_count():
    rng = np.random.default_rng(0)
    xyz = np.arange(15, dtype=np.float32).reshape(5, 3)
    out = sample_points(xyz, 8, rng)
    assert out.shape == (8, 3)
    assert out.dtype == np.float32


def test_label_index_uses_config_mapping():
    cfg = load_experiment_config("configs/experiments/semantic_pointnet_baseline.yaml")
    assert label_index(cfg.dataset, "pipe") == 0
    assert label_index(cfg.dataset, "flange") == 1
    assert label_index(cfg.dataset, "elbow") == 2
```

- [ ] **Step 2: Move and update existing semantic tests**

Move tests from `tests/semantic_dl/` into `tests/semantic/` and update imports:

```text
tests/semantic_dl/test_augment.py       -> tests/semantic/test_augment.py
tests/semantic_dl/test_mixed_batch.py   -> tests/semantic/test_mixed_batch.py
tests/semantic_dl/test_model.py         -> tests/semantic/test_model.py
tests/semantic_dl/test_train_smoke.py   -> tests/semantic/test_train_smoke.py
```

Use these import replacements:

```text
semantic_dl.augment     -> pipeline_points.semantic.augment
semantic_dl.mixed_batch -> pipeline_points.semantic.mixed_batch
semantic_dl.model       -> pipeline_points.semantic.model
```

In `tests/semantic/test_mixed_batch.py`, keep the assertion that label `3` appears because `CLASS_UNKNOWN == 3`.

- [ ] **Step 3: Run tests to verify they fail**

Run:

```powershell
pytest tests/semantic/test_dataset.py tests/semantic/test_augment.py tests/semantic/test_mixed_batch.py tests/semantic/test_model.py tests/semantic/test_train_smoke.py -v
```

Expected: FAIL because the new semantic modules are missing.

- [ ] **Step 4: Implement dataset helper**

Create `src/pipeline_points/semantic/dataset.py`:

```python
from __future__ import annotations

import numpy as np

from pipeline_points.semantic.config import DatasetConfig


def sample_points(xyz: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    x = np.asarray(xyz, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("xyz must be shaped (N, 3)")
    if x.shape[0] == 0:
        raise ValueError("cannot sample from an empty cloud")
    replace = x.shape[0] < n
    idx = rng.choice(x.shape[0], size=n, replace=replace)
    return x[idx]


def label_index(dataset: DatasetConfig, label: str) -> int:
    try:
        return dataset.class_to_index[label]
    except KeyError as e:
        raise ValueError(f"unknown label {label!r}") from e
```

- [ ] **Step 5: Implement augmentation**

Create `src/pipeline_points/semantic/augment.py` using the current implementation:

```python
from __future__ import annotations

import numpy as np


def augment_training_xyz(xyz: np.ndarray, seed: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts = np.array(xyz, dtype=np.float32, copy=True)

    t = rng.uniform(-0.15, 0.15)
    c, s = np.cos(t), np.sin(t)
    rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    tx = rng.uniform(-0.2, 0.2)
    cx, sx = np.cos(tx), np.sin(tx)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    pts = pts @ (rx @ rz).T

    pts *= rng.uniform(0.85, 1.15)
    pts += rng.normal(0, 0.002, pts.shape).astype(np.float32)

    keep = rng.random(pts.shape[0]) > 0.05
    if keep.sum() < 32:
        return pts
    kept = pts[keep]
    idx = rng.choice(kept.shape[0], size=pts.shape[0], replace=True)
    return kept[idx]
```

- [ ] **Step 6: Implement mixed batch helper**

Create `src/pipeline_points/semantic/mixed_batch.py`:

```python
from __future__ import annotations

import numpy as np

from pipeline_points.semantic.config import CLASS_UNKNOWN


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
    if ca.ndim != 2 or ca.shape[1] != 3 or cb.ndim != 2 or cb.shape[1] != 3:
        raise ValueError("both clouds must be shaped (N, 3)")

    def subsample(x: np.ndarray, n: int) -> np.ndarray:
        if x.shape[0] <= n:
            return x
        idx = rng.choice(x.shape[0], size=n, replace=False)
        return x[idx]

    half = max_points // 2
    ca = subsample(ca, half)
    cb = subsample(cb, half)
    amax = ca.max(0)
    bmin_x = float(cb[:, 0].min())
    target_b_min = amax[0] + 2.0 * float(delta)
    cb = cb.copy()
    cb[:, 0] += target_b_min - bmin_x

    plane_x = 0.5 * float(amax[0] + cb[:, 0].min())
    pts = np.concatenate([ca, cb], axis=0)
    lbl = np.empty((pts.shape[0],), dtype=np.int64)
    lbl[: ca.shape[0]] = class_a
    lbl[ca.shape[0] :] = class_b
    lbl[np.abs(pts[:, 0] - plane_x) <= float(delta)] = CLASS_UNKNOWN
    return pts, lbl
```

- [ ] **Step 7: Implement model**

Create `src/pipeline_points/semantic/model.py`:

```python
from __future__ import annotations

import torch
import torch.nn as nn


class PointNetSeg(nn.Module):
    """Lightweight point-wise MLP segmentation model."""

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
            nn.Conv1d(d_feat * 4, d_feat * 2, 1),
            nn.BatchNorm1d(d_feat * 2),
            nn.ReLU(),
            nn.Conv1d(d_feat * 2, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        t = x.transpose(1, 2)
        f = self.mlp1(t)
        glob = torch.max(f, dim=2, keepdim=True).values.expand(-1, -1, n)
        logits = self.mlp2(torch.cat([f, glob], dim=1))
        return logits.transpose(1, 2).contiguous()
```

- [ ] **Step 8: Run semantic model tests**

Run:

```powershell
pytest tests/semantic/test_dataset.py tests/semantic/test_augment.py tests/semantic/test_mixed_batch.py tests/semantic/test_model.py tests/semantic/test_train_smoke.py -v
```

Expected: PASS.

- [ ] **Step 9: Commit**

```powershell
git add src/pipeline_points/semantic/dataset.py src/pipeline_points/semantic/augment.py src/pipeline_points/semantic/mixed_batch.py src/pipeline_points/semantic/model.py tests/semantic
git commit -m "feat: move semantic model primitives"
```

---

### Task 5: Config-based training CLI

**Files:**
- Create: `src/pipeline_points/semantic/train.py`
- Test: `tests/semantic/test_train_cli.py`

- [ ] **Step 1: Write failing training helper tests**

Create `tests/semantic/test_train_cli.py`:

```python
import numpy as np

from pipeline_points.semantic.config import load_experiment_config
from pipeline_points.semantic.train import build_train_pairs


def test_build_train_pairs_excludes_val_files():
    cfg = load_experiment_config("configs/experiments/semantic_pointnet_baseline.yaml")
    train_pairs = build_train_pairs(cfg.dataset)
    train_names = {path.name for path, _ in train_pairs}
    assert "法兰3 - Cloud.ply" not in train_names
    assert "弯头3- Cloud.ply" not in train_names
    assert "直管3 - Cloud.ply" not in train_names
    assert len(train_pairs) == 6


def test_build_train_pairs_uses_class_indices():
    cfg = load_experiment_config("configs/experiments/semantic_pointnet_baseline.yaml")
    labels = [label for _, label in build_train_pairs(cfg.dataset)]
    assert set(labels) == {0, 1, 2}
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```powershell
pytest tests/semantic/test_train_cli.py -v
```

Expected: FAIL because `pipeline_points.semantic.train` is missing.

- [ ] **Step 3: Implement training CLI**

Create `src/pipeline_points/semantic/train.py` by adapting the current `semantic_dl/train.py` to config-based paths and new imports:

```python
from __future__ import annotations

import argparse
from pathlib import Path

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
    val_names = {item.path for item in dataset.val}
    return [
        (dataset.data_root / item.path, label_index(dataset, item.label))
        for item in dataset.train
        if item.path not in val_names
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


def main() -> None:
    args = parse_args()
    cfg = load_experiment_config(args.config)

    epochs = args.epochs if args.epochs is not None else cfg.train.epochs
    batch_points = args.batch_points if args.batch_points is not None else cfg.train.batch_points
    mixed_fraction = args.mixed_fraction if args.mixed_fraction is not None else cfg.train.mixed_fraction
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

    all_paths = sorted({path for path, _ in [*train_pairs, *val_pairs]})
    cache = {path: load_xyz(path) for path in all_paths}

    model = PointNetSeg(num_classes=len(cfg.dataset.classes), d_feat=cfg.model.d_feat).to(device)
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
            loss = F.cross_entropy(logits.reshape(-1, len(cfg.dataset.classes)), y.reshape(-1))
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
                    F.cross_entropy(logits.reshape(-1, len(cfg.dataset.classes)), y.reshape(-1)).cpu()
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
                    "args": {
                        "d_feat": cfg.model.d_feat,
                        "batch_points": batch_points,
                        "mixed_fraction": mixed_fraction,
                        "delta": delta,
                        "lr": lr,
                        "seed": seed,
                        "device": device_name,
                    },
                },
                out_dir / "checkpoint.pt",
            )


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run training helper tests**

Run:

```powershell
pytest tests/semantic/test_train_cli.py tests/semantic/test_train_smoke.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add src/pipeline_points/semantic/train.py tests/semantic/test_train_cli.py
git commit -m "feat: add config-based semantic training CLI"
```

---

### Task 6: Config-based inference CLI and fusion tests

**Files:**
- Create: `src/pipeline_points/semantic/infer.py`
- Move/update: `tests/semantic/test_infer_fusion.py`

- [ ] **Step 1: Move and update inference test**

Move `tests/semantic_dl/test_infer_fusion.py` to `tests/semantic/test_infer_fusion.py` and update imports:

```python
import numpy as np
import torch

from pipeline_points.semantic.infer import infer_xyz_tiled
from pipeline_points.semantic.model import PointNetSeg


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

- [ ] **Step 2: Run test to verify it fails**

Run:

```powershell
pytest tests/semantic/test_infer_fusion.py -v
```

Expected: FAIL because `pipeline_points.semantic.infer` is missing.

- [ ] **Step 3: Implement inference CLI**

Create `src/pipeline_points/semantic/infer.py` by adapting current inference behavior:

```python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline_points.core.export import export_semantic_run
from pipeline_points.core.io_ply import load_xyz
from pipeline_points.semantic.config import load_experiment_config
from pipeline_points.semantic.model import PointNetSeg


def _axis_window_starts(mn: float, mx: float, window_size: float, stride: float) -> np.ndarray:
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
    pts = np.asarray(xyz, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("xyz must be shaped (N, 3)")
    n = pts.shape[0]

    model.eval()
    model = model.to(device)
    with torch.no_grad():
        probe = torch.zeros(
            1,
            min(max(points_per_window, 2), 8),
            3,
            device=device,
            dtype=torch.float32,
        )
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
                    if idx.size == 0:
                        continue
                    if idx.size >= points_per_window:
                        sel = rng.choice(idx, size=points_per_window, replace=False)
                    else:
                        sel = rng.choice(idx, size=points_per_window, replace=True)
                    batch = torch.from_numpy(pts[sel]).to(device=device, dtype=torch.float32).unsqueeze(0)
                    probs = F.softmax(model(batch), dim=-1)[0].detach().cpu().numpy()
                    for j, point_index in enumerate(sel):
                        sum_probs[int(point_index)] += probs[j]
                        counts[int(point_index)] += 1.0

    fused = (sum_probs / np.maximum(counts, 1e-6)[:, np.newaxis]).astype(np.float32)
    return fused.argmax(axis=1).astype(np.int64), fused


def _maybe_voxel_downsample(xyz: np.ndarray, voxel_size: float) -> np.ndarray:
    if voxel_size <= 0:
        return xyz
    pts = np.asarray(xyz, dtype=np.float32)
    if pts.shape[0] == 0:
        return pts
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    pcd = pcd.voxel_down_sample(voxel_size=float(voxel_size))
    return np.asarray(pcd.points, dtype=np.float32)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run tiled semantic inference on a PLY point cloud.")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"))
    p.add_argument("--voxel-size", type=float)
    p.add_argument("--window-size", type=float)
    p.add_argument("--stride", type=float)
    p.add_argument("--points-per-window", type=int)
    return p.parse_args()


def _load_model_from_checkpoint(ckpt_path: Path, device: torch.device) -> PointNetSeg:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args_saved = ckpt.get("args") or {}
    model = PointNetSeg(num_classes=4, d_feat=int(args_saved.get("d_feat", 64)))
    model.load_state_dict(ckpt["model"])
    model.to(device)
    return model


def main() -> None:
    args = parse_args()
    cfg = load_experiment_config(args.config)
    device = torch.device(args.device if args.device is not None else cfg.train.device)
    voxel_size = args.voxel_size if args.voxel_size is not None else cfg.infer.voxel_size
    window_size = args.window_size if args.window_size is not None else cfg.infer.window_size
    stride = args.stride if args.stride is not None else cfg.infer.stride
    points_per_window = (
        args.points_per_window
        if args.points_per_window is not None
        else cfg.infer.points_per_window
    )
    output_dir = args.output if args.output is not None else cfg.infer.output_dir

    model = _load_model_from_checkpoint(args.checkpoint.expanduser().resolve(), device)
    xyz = _maybe_voxel_downsample(load_xyz(args.input.expanduser().resolve()), voxel_size)
    pred, _prob = infer_xyz_tiled(
        model,
        xyz,
        window_size=window_size,
        stride=stride,
        points_per_window=points_per_window,
        device=device,
    )

    case_dir = output_dir.expanduser().resolve() / args.input.stem
    export_semantic_run(
        case_dir,
        xyz=xyz,
        labels=pred,
        class_names=list(cfg.dataset.classes),
        class_rgb=list(cfg.dataset.class_rgb),
        meta_extra={
            "checkpoint": str(args.checkpoint.expanduser().resolve()),
            "input": str(args.input.expanduser().resolve()),
            "dataset_config": str(cfg.dataset_path),
            "voxel_size": float(voxel_size),
            "window_size": float(window_size),
            "stride": float(stride),
            "points_per_window": int(points_per_window),
            "device": str(device),
        },
    )
    print(case_dir)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run inference tests**

Run:

```powershell
pytest tests/semantic/test_infer_fusion.py tests/core/test_export.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add src/pipeline_points/semantic/infer.py tests/semantic/test_infer_fusion.py
git commit -m "feat: add config-based semantic inference CLI"
```

---

### Task 7: Move local data and update inspection tool

**Files:**
- Move: `PointCloudModel/` -> `data/raw/PointCloudModel/`
- Modify: `tools/inspect_pointclouds.py`
- Test: `tests/core/test_inspect_tool_path.py`

- [ ] **Step 1: Write failing inspection path test**

Create `tests/core/test_inspect_tool_path.py`:

```python
from tools.inspect_pointclouds import pointcloud_root


def test_inspect_tool_uses_refactored_data_path():
    assert pointcloud_root().as_posix().endswith("data/raw/PointCloudModel")
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```powershell
pytest tests/core/test_inspect_tool_path.py -v
```

Expected: FAIL because `pointcloud_root()` does not exist yet.

- [ ] **Step 3: Move data locally**

Run:

```powershell
New-Item -ItemType Directory -Force -Path "data/raw" | Out-Null
Move-Item -Path "PointCloudModel" -Destination "data/raw/PointCloudModel"
```

Expected: `data/raw/PointCloudModel/01.ply` exists locally. Because `data/raw/` is ignored, PLY files remain local and are not committed.

- [ ] **Step 4: Update inspection tool**

Replace `tools/inspect_pointclouds.py` with:

```python
"""Quick Open3D load smoke test for PLY files under data/raw/PointCloudModel/."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import open3d as o3d


def pointcloud_root() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "raw" / "PointCloudModel"


def main() -> int:
    root = pointcloud_root()
    if not root.is_dir():
        print(f"Missing folder: {root}", file=sys.stderr)
        return 1

    files = sorted(
        {p.resolve(): p for p in root.glob("*.ply")}.values(),
        key=lambda p: p.name.lower(),
    )
    print(f"Found {len(files)} PLY file(s) under {root}\n", flush=True)

    for p in files:
        rel = p.relative_to(root.parents[2])
        try:
            print(f"Loading {rel} ...", flush=True)
            pc = o3d.io.read_point_cloud(str(p))
            n = len(pc.points)
            if n == 0:
                print("  EMPTY\n", flush=True)
                continue
            pts = np.asarray(pc.points)
            mn = pts.min(axis=0)
            mx = pts.max(axis=0)
            print(
                f"  points={n:,}  normals={pc.has_normals()}  "
                f"bbox_min=({mn[0]:.4f},{mn[1]:.4f},{mn[2]:.4f}) "
                f"bbox_max=({mx[0]:.4f},{mx[1]:.4f},{mx[2]:.4f})\n",
                flush=True,
            )
        except Exception as e:
            print(f"  ERROR: {e}\n", flush=True)

    for t in sorted(root.glob("*.txt")):
        print(f"[TXT] {t.name}  bytes={t.stat().st_size:,} (skipped, not PLY)", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 5: Run inspection tests**

Run:

```powershell
pytest tests/core/test_inspect_tool_path.py tests/core/test_io_ply.py -v
```

Expected: PASS.

- [ ] **Step 6: Commit**

```powershell
git add tools/inspect_pointclouds.py tests/core/test_inspect_tool_path.py
git commit -m "chore: move local point cloud data path"
```

Do not add `data/raw/PointCloudModel/` because `.gitignore` excludes it.

---

### Task 8: README and route design document cleanup

**Files:**
- Create: `README.md`
- Create: `docs/designs/semantic-dl.md`
- Create: `docs/designs/geometry-first.md`
- Create: `docs/designs/skeleton-first.md`
- Create: `docs/designs/instance-segmentation.md`
- Delete: `README-semantic-dl.md`
- Delete: old duplicate specs and plans under `docs/superpowers/` after their conclusions are merged

- [ ] **Step 1: Create root README**

Create `README.md`:

```markdown
# Pipeline Point Cloud Experiments

本项目是管道点云分割的研究实验工作台。当前唯一可运行路线是深度学习语义分割：把点云逐点分成 `pipe`、`flange`、`elbow`、`unknown` 四类。

## 安装

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 数据放置

把本地点云数据放在：

```text
data/raw/PointCloudModel/
```

例如：

```text
data/raw/PointCloudModel/01.ply
data/raw/PointCloudModel/03.ply
data/raw/PointCloudModel/弯头1 - Cloud.ply
```

`data/raw/` 默认不进入 git。

## 训练

```powershell
python -m pipeline_points.semantic.train --config configs/experiments/semantic_pointnet_baseline.yaml --device cpu
```

有 CUDA 环境时可以使用：

```powershell
python -m pipeline_points.semantic.train --config configs/experiments/semantic_pointnet_baseline.yaml --device cuda
```

默认 checkpoint 输出到：

```text
runs/semantic_pointnet_baseline/checkpoint.pt
```

## 推理

```powershell
python -m pipeline_points.semantic.infer --config configs/experiments/semantic_pointnet_baseline.yaml --checkpoint runs/semantic_pointnet_baseline/checkpoint.pt --input data/raw/PointCloudModel/01.ply
```

输出目录默认为：

```text
outputs/semantic/<case>/
  colored_semantic.ply
  labels.npy
  meta.json
```

## 点云检查

```powershell
python tools/inspect_pointclouds.py
```

## 技术路线文档

精简路线说明位于 `docs/designs/`：

- `semantic-dl.md`
- `geometry-first.md`
- `skeleton-first.md`
- `instance-segmentation.md`
```

- [ ] **Step 2: Create semantic design summary**

Create `docs/designs/semantic-dl.md`:

```markdown
# 深度学习语义分割路线

当前可运行路线。目标是把管道点云逐点分成四类：`pipe`、`flange`、`elbow`、`unknown`。

核心流程：

1. 从 `configs/datasets/pipeline_semantic.yaml` 加载文件和标签。
2. 训练时从单类 PLY 中采样点，并用混合边界 batch 构造 `unknown` 信号。
3. 使用轻量 PointNet 风格模型输出 `(B, N, 4)` logits。
4. 推理时用三维滑窗覆盖大点云，对同一点的 softmax 概率做平均融合。
5. 输出 `colored_semantic.ply`、`labels.npy` 和 `meta.json`。

本路线适合当前小样本、离线实验场景。它不做实例分割，也不生成 CAD/BIM 几何。
```

- [ ] **Step 3: Create geometry-first design summary**

Create `docs/designs/geometry-first.md`:

```markdown
# 几何优先路线

几何优先路线把点云分割问题拆成预处理、候选区域生成、几何特征提取、规则分类和导出。

适用场景：

- 希望结果可解释。
- 标注数据不足。
- 需要快速建立非深度学习 baseline。

核心想法：

1. 体素下采样和离群点去除。
2. 法线和局部几何特征估计。
3. 基于空间聚类生成候选组件。
4. 用长宽比、半径稳定性、曲率变化等规则区分 `pipe`、`flange`、`elbow`、`unknown`。

当前状态：仅保留设计结论，不创建代码模块。
```

- [ ] **Step 4: Create skeleton-first design summary**

Create `docs/designs/skeleton-first.md`:

```markdown
# 骨架优先路线

骨架优先路线先提取近似中心线或轴线图，再基于拓扑和方向变化切分实例，最后做语义判断。

适用场景：

- 管道连续性比局部聚类更重要。
- 需要减少连续管段上的标签跳变。
- 需要更稳定的实例边界。

核心想法：

1. 估计局部主方向。
2. 构建稀疏轴线图。
3. 在方向突变、半径突变、拓扑节点处切分。
4. 对切分后的实例做 `pipe`、`flange`、`elbow`、`unknown` 语义判断。

当前状态：仅保留设计结论，不创建代码模块。
```

- [ ] **Step 5: Create instance segmentation design summary**

Create `docs/designs/instance-segmentation.md`:

```markdown
# 实例分割路线

实例分割路线目标是为每个物理组件输出独立实例 ID，并给每个实例分配语义类别。

目标输出：

- `colored_components.ply`
- `components.json`
- 每个组件的独立 PLY

核心想法：

1. 先生成候选组件。
2. 为每个候选组件提取几何描述子。
3. 分类为 `pipe`、`flange`、`elbow` 或 `unknown`。
4. 做合并、拆分和边界修正。

当前状态：未来方向，仅保留设计结论。本次重构不实现该路线。
```

- [ ] **Step 6: Delete merged old README and duplicate planning docs**

Delete:

```text
README-semantic-dl.md
docs/superpowers/plans/2026-04-27-point-cloud-component-demo.md
docs/superpowers/plans/2026-04-27-pipeline-instance-segmentation.md
docs/superpowers/plans/2026-04-27-pipeline-skeleton-first-segmentation.md
docs/superpowers/plans/2026-04-28-pipeline-semantic-dl.md
docs/superpowers/specs/2026-04-27-point-cloud-component-demo-design.md
docs/superpowers/specs/2026-04-27-pipeline-instance-segmentation-design.md
docs/superpowers/specs/2026-04-27-pipeline-skeleton-first-segmentation-design.md
docs/superpowers/specs/2026-04-28-pipeline-semantic-dl-design.md
```

Keep:

```text
docs/superpowers/specs/2026-04-29-project-framework-refactor-design.md
docs/superpowers/plans/2026-04-29-project-framework-refactor.md
```

- [ ] **Step 7: Commit**

```powershell
git add README.md docs/designs
git rm README-semantic-dl.md docs/superpowers/plans/2026-04-27-point-cloud-component-demo.md docs/superpowers/plans/2026-04-27-pipeline-instance-segmentation.md docs/superpowers/plans/2026-04-27-pipeline-skeleton-first-segmentation.md docs/superpowers/plans/2026-04-28-pipeline-semantic-dl.md docs/superpowers/specs/2026-04-27-point-cloud-component-demo-design.md docs/superpowers/specs/2026-04-27-pipeline-instance-segmentation-design.md docs/superpowers/specs/2026-04-27-pipeline-skeleton-first-segmentation-design.md docs/superpowers/specs/2026-04-28-pipeline-semantic-dl-design.md
git commit -m "docs: consolidate project documentation"
```

---

### Task 9: Remove old package and finish verification

**Files:**
- Delete: `semantic_dl/`
- Delete: `tests/semantic_dl/`
- Modify imports if any old references remain

- [ ] **Step 1: Search for old import references**

Run:

```powershell
rg "semantic_dl|README-semantic-dl|PointCloudModel/" .
```

Expected: remaining matches are either:

- in the refactor spec/plan as historical references,
- in `configs/datasets/pipeline_semantic.yaml` file names without old root path,
- or in git history not shown by working tree search.

- [ ] **Step 2: Delete old package and old tests**

Run:

```powershell
Remove-Item -Recurse -Force "semantic_dl"
Remove-Item -Recurse -Force "tests/semantic_dl"
```

- [ ] **Step 3: Run full tests**

Run:

```powershell
pytest -v
```

Expected: PASS. Data-dependent tests skip only when `data/raw/PointCloudModel/` is missing.

- [ ] **Step 4: Run import smoke checks**

Run:

```powershell
python -c "from pipeline_points.semantic.model import PointNetSeg; print(PointNetSeg().__class__.__name__)"
python -c "from pipeline_points.semantic.config import load_experiment_config; cfg=load_experiment_config('configs/experiments/semantic_pointnet_baseline.yaml'); print(cfg.dataset.classes)"
```

Expected output includes:

```text
PointNetSeg
['pipe', 'flange', 'elbow', 'unknown']
```

- [ ] **Step 5: Check git status**

Run:

```powershell
git status --short
```

Expected: no tracked modifications except local ignored data under `data/raw/`, which should not appear.

- [ ] **Step 6: Commit**

```powershell
git add src tests configs tools README.md requirements.txt requirements-semantic-dl.txt pytest.ini .gitignore docs
git add -u semantic_dl tests/semantic_dl
git commit -m "refactor: reorganize point cloud experiment workspace"
```

---

## 自检结果

Spec 覆盖：

- 多路线并列但不选主线：Task 8 用 `docs/designs/` 保留路线设计，未创建空代码模块。
- 强清理：Task 8 和 Task 9 删除旧 README、旧计划、重复 specs、旧包和旧测试目录。
- 研究实验型结构：Task 1 建立 `src/`、`configs/`、`data/`、`docs/designs/`、`tests/`。
- 数据移到 `data/raw/PointCloudModel/`：Task 7 执行本地移动并更新工具。
- 配置化：Task 1 和 Task 3 建立 YAML 配置和 loader。
- 当前 DL 路线可运行：Task 4、Task 5、Task 6 迁移模型、训练和推理入口。
- 测试与验证：每个任务都有 targeted pytest，Task 9 有 full pytest 和 import smoke checks。

完整性检查：

- 本计划没有未填写的实施项、未定义函数名或延后补充的实现步骤。
- 每个新增 Python 文件都有明确代码内容。
- 每个任务都有验证命令和提交命令。
