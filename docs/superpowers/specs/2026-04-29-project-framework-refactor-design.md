# Project Framework Refactor Design

## Background

The repository currently contains one working implementation path, `semantic_dl`, plus several historical design and plan documents for geometry-first, skeleton-first, instance segmentation, and deep-learning semantic segmentation approaches. The current code is small and usable, but project concerns are mixed at the repository root: source code, local point-cloud data, experiment outputs, route design notes, and agent planning artifacts are not clearly separated.

This refactor keeps multiple technical routes conceptually available, but it does not create placeholder code for routes that are not implemented. The goal is a cleaner research workspace where experiments can move quickly without accumulating confusing structure.

## Goal

Refactor the project into an experiment-oriented workspace that:

1. Keeps the current deep-learning semantic segmentation implementation runnable.
2. Separates reusable point-cloud utilities from semantic-model code.
3. Moves dataset paths and experiment parameters out of Python source and into configuration files.
4. Moves local PLY data under a standard data directory.
5. Strongly cleans historical documents and obsolete planning artifacts.
6. Keeps only concise design notes for non-implemented routes.

## Confirmed Decisions

| Topic | Decision |
| --- | --- |
| Technical routes | Keep multiple routes as project concepts, but do not choose a single long-term main route yet. |
| Cleanup level | Strong cleanup: keep runnable code, necessary docs, and valuable design conclusions only. |
| Project style | Research experiment workspace. Fast iteration and clear experiments matter more than stable external API compatibility. |
| Data location | Move point-cloud data to `data/raw/PointCloudModel/`. |
| Non-DL routes | Keep concise design documents only; do not create empty modules or "not implemented" CLIs. |
| CLI compatibility | Do not preserve old module paths if cleaner paths are better. README will document new commands. |

## Non-Goals

- Do not implement geometry-first, skeleton-first, or instance-segmentation algorithms in this refactor.
- Do not preserve `python -m semantic_dl.train` or `python -m semantic_dl.infer` compatibility.
- Do not introduce a route registry framework before there are multiple runnable routes.
- Do not add production packaging, deployment, or service APIs.
- Do not tune model quality or change the segmentation algorithm as part of the structural refactor.

## Recommended Structure

```text
src/
  pipeline_points/
    __init__.py
    core/
      __init__.py
      io_ply.py
      export.py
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
    semantic-dl.md
    geometry-first.md
    skeleton-first.md
    instance-segmentation.md
tests/
  core/
  semantic/
tools/
  inspect_pointclouds.py
README.md
requirements.txt
pytest.ini
```

### Module Boundaries

`pipeline_points.core` owns reusable point-cloud and run-output behavior:

- PLY loading and colored PLY saving.
- Exporting labels, metadata, and visualization artifacts.
- Path resolution for repository-relative config paths and output paths.
- Lightweight validation of point arrays and label arrays.

`pipeline_points.semantic` owns the current deep-learning semantic segmentation route:

- Dataset construction from config.
- Sampling, augmentation, and mixed-boundary `unknown` batches.
- The PointNet-style segmentation model.
- Training CLI and checkpoint writing.
- Tiled inference and softmax fusion.

Non-implemented routes remain documentation only under `docs/designs/`.

## Configuration Design

Move file lists and experiment parameters out of source code.

`configs/datasets/pipeline_semantic.yaml` describes the dataset:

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

`configs/experiments/semantic_pointnet_baseline.yaml` describes a runnable experiment:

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

The implementation may use dataclasses or typed helper functions for parsed configuration, but the source code should not hard-code the active dataset file list.

## Data Flow

Training:

```text
dataset config
  -> resolve data/raw/PointCloudModel paths
  -> load PLY files
  -> sample points
  -> optional mixed-boundary unknown batch
  -> augment points
  -> PointNet-style model
  -> cross-entropy loss
  -> checkpoint under runs/
```

Inference:

```text
experiment config + checkpoint + input PLY
  -> optional voxel downsample
  -> sliding 3D windows
  -> model softmax per window
  -> per-point probability averaging
  -> labels, colored PLY, and meta.json under outputs/
```

The algorithmic behavior should remain equivalent to the current implementation unless a later implementation plan explicitly changes it.

## Cleanup Plan

Keep and migrate:

- Current runnable semantic DL code from `semantic_dl/`.
- Current semantic DL tests from `tests/semantic_dl/`.
- Reusable PLY I/O and export behavior.
- `tools/inspect_pointclouds.py`, updated for the new data path.
- The current PLY data, moved locally to `data/raw/PointCloudModel/`.

Merge and rewrite:

- `README-semantic-dl.md` becomes the new root `README.md`.
- The semantic DL spec becomes `docs/designs/semantic-dl.md`.
- Geometry-first, skeleton-first, and instance-segmentation design conclusions become concise docs in `docs/designs/`.

Remove or stop tracking:

- Obsolete implementation plans.
- Duplicate historical specs.
- Agent-process documents that no longer describe the active project.
- Old root-level semantic-only README after its content is merged.

Update `.gitignore` to exclude local and generated state:

```text
data/raw/
runs/
outputs/
outputs_dl_semantic/
.superpowers/
__pycache__/
.pytest_cache/
```

## CLI Design

Use clean module paths for the refactored package:

```powershell
python -m pipeline_points.semantic.train --config configs/experiments/semantic_pointnet_baseline.yaml
python -m pipeline_points.semantic.infer --config configs/experiments/semantic_pointnet_baseline.yaml --checkpoint runs/semantic_pointnet_baseline/checkpoint.pt --input data/raw/PointCloudModel/01.ply
```

The CLI may keep familiar overrides such as `--device`, `--epochs`, `--output`, and `--voxel-size` if they are simple to support. The README should present the config-first command as the normal path.

## Testing Strategy

Restructure tests by module:

```text
tests/core/
  test_io_ply.py
  test_export.py
tests/semantic/
  test_config.py
  test_dataset.py
  test_augment.py
  test_mixed_batch.py
  test_model.py
  test_infer_fusion.py
  test_train_smoke.py
```

The tests should verify:

- Dataset and experiment configs load successfully.
- Class names, colors, and label indices are stable.
- PLY loading and colored PLY export preserve point counts.
- `labels.npy` and `meta.json` are written with expected fields.
- The model output shape remains `(B, N, 4)`.
- Mixed-boundary batches still produce at least some `unknown` labels.
- Tiled inference returns one prediction and one probability row per input point.
- A CPU optimizer smoke test still runs.

## Risks and Mitigations

| Risk | Mitigation |
| --- | --- |
| Path migration breaks existing commands | Document new commands in `README.md`; tests load config paths through the same resolver used by CLIs. |
| Strong cleanup removes useful route context | Preserve one concise design note per route under `docs/designs/`. |
| Config flexibility creates ambiguity | Keep one canonical dataset config and one baseline experiment config. |
| Data movement creates accidental git churn | Add `data/raw/` to `.gitignore`; move files locally but do not commit PLY data. |
| Refactor changes algorithm behavior | Keep migration focused on structure and config; compare current tests before and after. |

## Acceptance Criteria

- `pytest` passes after migration.
- New README explains setup, data placement, training, inference, and output locations.
- The semantic route trains and infers through `pipeline_points.semantic` module paths.
- No obsolete root `semantic_dl/` package remains after migration.
- No empty code modules are created for non-implemented routes.
- Historical route context is reduced to concise files under `docs/designs/`.

## Revision History

- 2026-04-29: Initial design. User confirmed: parallel route concepts, strong cleanup, research experiment workspace, data under `data/raw/PointCloudModel/`, non-DL routes as docs only, and clean new CLI paths without old-entry compatibility.
