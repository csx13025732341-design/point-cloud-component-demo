# Pipeline Point Cloud Semantic Segmentation (Deep Learning) Design

## Background

The project goal is to take a **full pipeline-system point cloud** containing multiple physical components and produce **per-point semantic labels** so that regions corresponding to **flanges, straight pipe, and elbows** are clearly distinguished, with a fallback class for everything else. Earlier geometry-first specs remain valid as an alternate path; this document defines a **deep-learning semantic segmentation** path aligned with the current data layout under `PointCloudModel/`.

**First version scope:** semantic labels only — **no instance IDs**, no CAD/BIM reconstruction, no production real-time requirement.

## Goal

Build an offline training and inference pipeline that:

1. **Trains** a point-wise semantic model using **file-level single-class supervision** on nine partial clouds (three elbows, three flanges, three straight pipes).
2. **Evaluates** on a **fixed holdout set** of three full-scene clouds: `01.ply`, `03.ply`, `guan1 - Cloud.ply`.
3. **Exports** per-point predictions for visual review (e.g. CloudCompare) as colored PLY and optional numeric label sidecars.

**Success criterion (v1):** subjective visual quality on the three test clouds — contiguous plausible regions for pipe/flange/elbow, and `unknown` covering obvious non-target structure — not a numeric mIoU target (no per-point ground truth on test scenes).

## Scope Decisions (Confirmed)

| Topic | Decision |
|--------|-----------|
| Output | Per-point **four-class** semantics: `pipe`, `flange`, `elbow`, `unknown`. |
| Instances | **Out of scope** for v1. |
| Training supervision | **A:** entire file shares one class for the nine partial training files (filename → class). |
| Training files | Only **弯头 / 法兰 / 直管** partial `.ply` files (nine files). |
| Excluded from supervised training | `guan2 - Cloud.ply`, `guan3 - Cloud.ply`, `guan4 - Cloud.ply` (reserved for future use). |
| Fixed test set | `01.ply`, `03.ply`, `guan1 - Cloud.ply`. |
| `unknown` class | **Required** — model must not force every point into pipe/flange/elbow. |

## Non-Goals (v1)

- Instance segmentation and stable component IDs.
- Supervised use of `guan2`–`guan4` without a later spec update (adding weak/self-supervised use is future work).
- Per-point manual annotation of the three test scenes as a requirement.
- Deep learning training on merged full scenes with a single global class label.
- Tee, valve, or additional semantic classes beyond the four above.
- Guaranteed quantitative metrics on test scenes without labels.

## Data Layout and Label Mapping

### Training set (supervised)

Include exactly these nine files (paths relative to repo root), subject to presence on disk:

- `PointCloudModel/弯头1 - Cloud.ply`, `PointCloudModel/弯头2- Cloud.ply`, `PointCloudModel/弯头3- Cloud.ply` → label **`elbow`** for all points in file.
- `PointCloudModel/法兰1 - Cloud.ply`, `PointCloudModel/法兰2 - Cloud.ply`, `PointCloudModel/法兰3 - Cloud.ply` → **`flange`**.
- `PointCloudModel/直管1 - Cloud.ply`, `PointCloudModel/直管2 - Cloud.ply`, `PointCloudModel/直管3 - Cloud.ply` → **`pipe`**.

**Rule:** If a file name matches one of the above patterns, **every point** in that PLY receives the mapped class index. No partial multi-class labels inside these files in v1.

### Fixed test set

- `PointCloudModel/01.ply`
- `PointCloudModel/03.ply`
- `PointCloudModel/guan1 - Cloud.ply`

No training gradients from these files. Acceptance is **visual** on exported results.

### Excluded / non-PLY

- `guan2`–`guan4`: not used in supervised training in v1; may be added in a future spec (e.g. self-supervised pretraining).
- `guan1 - Cloud.txt` (if present): not part of this pipeline unless a future spec defines conversion.

### Class index and visualization convention

Fixed mapping for exporters and JSON metadata:

| Index | Name | Suggested RGB (0–255) | Notes |
|-------|------|------------------------|--------|
| 0 | `pipe` | (0, 120, 255) | blue — align with prior geometry demo convention where practical |
| 1 | `flange` | (255, 60, 60) | red |
| 2 | `elbow` | (60, 200, 80) | green |
| 3 | `unknown` | (160, 160, 160) | gray |

Implementations may allow overriding colors via config without changing class indices.

## Recommended Architecture (v1)

**Primary approach:** **patch-based training + tiled inference with overlap fusion.**

**Rationale:** Training data are **small single-class crops**; test data are **large multi-class scenes**. An end-to-end model trained only on full-scene scale is a poor fit. Patch sampling with strong augmentation matches the supervision; sliding-window (or spherical crop) inference with voting/averaging handles full clouds within GPU memory.

**Alternatives (documented, not default v1):**

- **End-to-end large-scene backbone** (e.g. RandLA-Net, PTv3-style): higher implementation and data regime expectations; consider after v1 baseline.
- **Geometric over-segmentation + patch classifier:** useful as ablation or hybrid post-process; segmentation quality caps semantic quality.

## Model and Training Specification

### Backbone selection

- **Default:** one **maintained PyTorch** point segmentation implementation (concrete choice left to implementation plan: e.g. library-backed RandLA / PointNet++ / PTv3 — must be pinned with version in the plan).
- **Interface contract:** module accepts a batch of point tensors `(B, N, 3)` optional normals `(B, N, 3)` and outputs `(B, N, 4)` logits for the four classes.

### Sampling

- Per optimization step, sample **one or more** training files with **balanced sampling** across the nine sources (equal probability per file, or equal probability per class with three files per class).
- From the chosen point set, draw **`N_train`** points (recommended range **16,384–32,768**, configurable) via random choice or farthest-point subsampling.
- Optional **class rebalancing** within a batch is not required because each crop is single-class except where `unknown` augmentation applies.

### Data augmentation (training)

Apply **at least:** random rotation (primary axis + small tilt), uniform scaling in a bounded range, anisotropic or isotropic jitter, random point dropout, small Gaussian noise on coordinates.

### `unknown` class training signal

The network must not collapse to only three classes on scenes containing clutter. **Default strategy for v1:**

- **Mixed-boundary batches:** a fraction of training steps (configurable, default **20%**) construct a second point set by **merging** random subsamples from **two different** training files (different classes). Points are labeled with their **true** class where sourced; a thin **interface band** (points within distance `δ` of the artificial merge plane or within k-NN overlap region) is labeled **`unknown`**, with `δ` a tunable hyperparameter (implementation plan sets initial `δ` from voxel scale or median NN distance).

If this proves unstable in practice, the implementation plan may switch to an alternative explicitly listed here: **ignore-mask unknown** (only three logits trained on pure crops, fourth class inferred via confidence threshold at inference) — requires a spec amendment if adopted as the **primary** strategy.

### Optimization

- Loss: **cross-entropy** on labeled points (ignore index disabled unless using masked regions not in v1 default).
- Optimizer: Adam or AdamW; weight decay small; **early stopping** monitored on a **held-out subset of the nine files** (e.g. hold out one flange, one elbow, one pipe file for monitoring) to detect overfitting.
- **No claim** of optimal hyperparameters in this spec; tuning notes belong in the implementation plan and experiment log.

### Validation split

- **Internal:** leave 1–3 of the nine files out for loss/metric monitoring only.
- **External:** fixed three-file test set; **no** gradient updates from test files.

## Inference and Export

### Preprocessing

- Optional **voxel downsample** before tiling (configurable voxel size) to control runtime; must document scale consistency if training and inference resolutions differ (prefer training augmentation that mimics inference resolution).

### Tiling

- Cover the scene with overlapping **3D windows** (axis-aligned cubes or spheres). Overlap ratio **≥ 25%** recommended so boundary artifacts average out.
- For each window, subsample or pad to **`N_infer`** compatible with the network.
- **Fusion:** for each original point (or each voxel representative), accumulate **mean softmax** or **vote** across windows that contain it; then **argmax** to final class.

### Post-processing (optional, non-default)

- Majority vote or CRF-style smoothing on k-NN graph: optional; not required for v1 acceptance.

### Artifacts

For each test run, write under a configurable output directory:

```text
outputs_dl_semantic/<case>/
  colored_semantic.ply
  meta.json          # class names, indices, colors, git commit or run id, model checkpoint path
  labels.npy         # optional, int32 per point, same order as exported PLY points
```

`meta.json` must record the **exact** list of training files and test file path for reproducibility.

## Testing Strategy

### Unit / smoke

- Data loader returns correct label for each of the nine training files.
- Single forward pass shape correctness on synthetic random points.
- Export round-trip: written PLY point count matches input.

### Integration

- Full inference on `01.ply`, `03.ply`, `guan1 - Cloud.ply` completes without OOM; outputs exist and load in Open3D or CloudCompare.

### Acceptance (manual)

On each of the three test clouds:

1. Major **straight pipe** runs are predominantly **`pipe`** (blue) without excessive fragmentation.
2. **Flange-like** bulk regions are predominantly **`flange`** (red).
3. **Elbow-like** curved junctions are predominantly **`elbow`** (green) where such geometry exists.
4. **Clutter / non-pipe** regions tend toward **`unknown`** (gray) rather than confident wrong class.

Failures are categorized as: needs augmentation, needs tiling/fusion tuning, needs architecture change, or needs additional labeled or unlabeled data (future spec).

## Risks and Mitigations

| Risk | Mitigation |
|------|------------|
| Domain gap (crops vs full scenes) | Patch training + tiled inference; strong augmentation; future optional self-supervised use of `guan2`–`guan4`. |
| Tiny labeled corpus (nine files) | Heavy augmentation; hold-out monitoring; avoid over-trust in training accuracy. |
| Class imbalance at inference | Four-way softmax; `unknown` training via mixed batches; optional confidence thresholding in implementation plan. |
| Boundary blur between windows | Increase overlap; softmax averaging. |

## Relation to Other Specs

- `2026-04-27-point-cloud-component-demo-design.md` — geometry-first demo; **parallel** track.
- `2026-04-27-pipeline-instance-segmentation-design.md` — instance refinement; **future** combination possible (DL semantics + geometry instance split).
- `2026-04-27-pipeline-skeleton-first-segmentation-design.md` — skeleton-first; **orthogonal**; may fuse later.

## Implementation Readiness

This spec is bounded for one implementation plan cycle:

- Explicit train/test file lists and label rule.
- Clear v1 architecture choice (patch + tile + fuse).
- Export contract and acceptance criteria.
- Documented `unknown` training default and fallback option.
- No dependency on unwritten annotation of test scenes.

## Revision History

- **2026-04-28:** Initial version — user-approved scope: DL semantic segmentation, nine-file supervision, fixed three-file test set, four classes including `unknown`, no instances, no `guan2`–`guan4` in supervised training for v1.
