# Pipeline Point Cloud Instance Segmentation Design

## Background

The current point cloud demo can run end-to-end and export colored results, but it does not yet reliably separate a full pipeline system into correct semantic components. The user goal is not color itself; color is only a visual verification aid for segmentation quality in CloudCompare.

The target scene is a pipeline system containing components such as straight pipes, flanges, and elbows. The desired behavior is automatic component recognition and instance-level segmentation.

## Goal

Build an offline Python segmentation pipeline that takes one pipeline point cloud (`.ply`) and produces:

- instance-level segmentation (each component is a separate instance id),
- semantic labels per instance (`pipe`, `flange`, `elbow`, `unknown`),
- verification outputs for visual inspection in CloudCompare.

This version prioritizes a balanced trade-off between precision and recall.

## Scope Decisions (Confirmed)

- Priority: balanced precision and recall.
- Semantic classes in v1: `pipe`, `flange`, `elbow` (+ `unknown` fallback).
- Segmentation granularity: instance segmentation (not only semantic regions).
- Acceptance criterion: visual subjective validation in CloudCompare.

## Non-Goals

This version does not include:

- tee/valve or other extended classes,
- supervised deep learning training,
- production real-time optimization,
- CAD/BIM model reconstruction.

## Inputs

Command-line input remains aligned with existing demo style:

```text
python -m demo.segment_pipeline --input "PointCloudModel/guan1 - Cloud.ply" --output "outputs/guan1"
```

Required:

- `--input`: path to input `.ply`.

Current tunable parameters remain valid:

- `--voxel-size`
- `--normal-radius`
- `--cluster-eps`
- `--min-cluster-points`
- `--confidence-threshold`

Optional debug behavior may keep low-confidence top-score labels for visualization-only verification.

## Outputs

For each run:

```text
outputs/<case>/
  colored_components.ply
  components.json
  components/
    component_000_<type>.ply
    component_001_<type>.ply
    ...
```

`components.json` includes one record per instance with:

- stable `id`,
- `type`,
- `confidence`,
- `point_count`,
- `point_indices`,
- bounding box fields,
- class score breakdown.

Color mapping is a visualization convention only and does not define segmentation correctness.

## Architecture

The design uses a geometry-first, explainable architecture with six focused modules:

1. `preprocess`
   - voxel downsampling,
   - denoising/outlier removal,
   - normal estimation.
2. `candidate_generator`
   - multi-scale clustering to generate initial component candidates.
3. `feature_extractor`
   - per-candidate geometric descriptors.
4. `classifier`
   - rule-based scoring for `pipe`/`flange`/`elbow`/`unknown`.
5. `instance_refiner`
   - merge/split correction and boundary reassignment.
6. `exporter`
   - colored point cloud, JSON metadata, per-instance PLY.

## Data Flow

```text
input cloud
  -> preprocess
  -> candidate generation
  -> candidate feature extraction
  -> semantic scoring
  -> instance refinement
  -> export + visual review
```

## Semantic Rules (V1)

### Pipe

High score when candidate is:

- elongated (high length-to-width/aspect),
- radius-stable (low radial coefficient of variation),
- low axis-direction change (mostly straight).

### Flange

High score when candidate is:

- disk-like / ring-like (low thickness ratio),
- with stronger local planar support,
- and geometry consistent with pipe junction neighborhoods.

### Elbow

High score when candidate is:

- tube-like enough,
- but with clear axis direction change along its extent (curvature cue).

### Unknown

Fallback when:

- confidence is too low,
- class scores are ambiguous,
- or topology checks are inconsistent.

## Instance Refinement Strategy

To improve instance segmentation quality:

- **split oversized clusters** when one cluster likely contains multiple components,
- **merge tiny fragments** into nearest compatible neighbor by spatial + normal consistency,
- **reassign boundary points** by nearest-neighbor with semantic consistency constraints.

This keeps component ids more stable and reduces over-merged instances.

## Error Handling

Fail clearly for:

- missing input file,
- unreadable/empty point cloud,
- too few points after preprocessing,
- no candidate instances found,
- export/write failures.

Do not crash on weak classification. Export such regions as `unknown` with confidence and score details.

## Validation Plan

Primary acceptance is visual review in CloudCompare on:

- `guan1`, `guan2`, `guan3`, `guan4`, `01`, `03`.

Per case, review:

1. whether instance boundaries roughly match physical component boundaries,
2. whether semantic labels are broadly reasonable,
3. whether uncertain regions are downgraded to `unknown` rather than overconfident mislabels.

Record each case as:

- acceptable,
- needs parameter tuning,
- or needs rule update.

## Risks and Mitigations

- **Risk:** Adjacent connected components (pipe-flange-elbow joints) may merge.
  - **Mitigation:** multi-scale clustering + split refinement.
- **Risk:** Rule thresholds are sensitive across different scans.
  - **Mitigation:** expose small set of tunable parameters and track per-case tuning notes.
- **Risk:** Curvature proxy may overfire on noisy scans.
  - **Mitigation:** combine curvature with shape constraints and confidence fallback.

## Out of Scope for This Spec

- Learning-based semantic classifier training.
- Additional classes (`tee`, `valve`) in v1.
- Integration as a production DLL/shared library.

## Implementation Readiness

This design is intentionally bounded to one implementation plan cycle:

- clear module responsibilities,
- explicit acceptance criteria,
- no unresolved placeholder requirements.
