# Version Record: Skeleton-First Segmentation v1

## Version Metadata

- Version name: `skeleton-first-v1`
- Record date: `2026-04-27`
- Branch: `feature/point-cloud-demo-exec`
- Scope type: algorithm refactor + quality hardening
- Status: development baseline complete (validated in local workspace)

## Development Declaration

This version is a major iteration from clustering-first segmentation to a **skeleton-first segmentation flow** focused on pipeline point clouds.  
The objective of this cycle is to improve `pipe` semantic stability and reduce fragmentation/label flicker on continuous pipe runs, while preserving a fallback path for robustness.

Color output remains a visualization aid only. The core deliverable is improved instance segmentation and semantic consistency.

## What Was Implemented

### 1) Skeleton-first core path

- Added axis-graph extraction module:
  - `demo/axis_graph.py`
- Added topology-aware split module:
  - `demo/topology_split.py`
- Added semantic neighborhood smoothing module:
  - `demo/semantic_refine.py`

### 2) Pipeline integration and fallback

- Integrated skeleton-first path into main pipeline:
  - `demo/segment_pipeline.py`
- Added controlled fallback behavior:
  - fallback to clustering path on expected skeleton insufficiency conditions
  - unexpected exceptions are not silently swallowed

### 3) Pipe-first semantic stability improvements

- Retuned semantic classifier to reduce pipe misclassification in borderline cases:
  - `demo/component_classifier.py`
- Kept unknown fallback for weak/ambiguous evidence.

### 4) Export/diagnostic improvements

- Added debug export support and metadata:
  - `demo/export_results.py`
- Fixed debug metadata path correctness for custom nested paths.

### 5) Test coverage expansion and hardening

- Added/expanded tests:
  - `tests/test_axis_graph.py`
  - `tests/test_topology_split.py`
  - `tests/test_semantic_refine.py`
  - `tests/test_pipeline_smoke.py`
  - `tests/test_component_classifier.py`
  - `tests/test_export_results.py`

## Verification Summary

- Full automated suite in worktree:
  - `pytest -q` -> `35 passed`
- Scenario outputs generated successfully without crashes for skeleton-first flow:
  - `outputs_skeleton_v1/01`
  - `outputs_skeleton_v1/03`
  - `outputs_skeleton_v1/guan1`
  - `outputs_skeleton_v1/guan3`

## Notable Engineering Decisions

- Prioritized **split correctness before semantic classification**.
- Added iterative merge-back logic to reduce over-fragmentation.
- Introduced branchpoint-based topology splitting (instead of endpoint-triggered splitting).
- Replaced expensive full pairwise point-node assignment with KD-tree nearest mapping to avoid memory blowups on larger clouds.

## Known Limitations in This Version

- Result quality on dense/noisy industrial layouts is improved but not yet production-final.
- Debug axis graph export is currently a diagnostic hook; visualization semantics may be refined in later versions.
- Some cases still require parameter tuning and threshold calibration for best balance across `pipe/flange/elbow`.

## Out-of-Scope (Not Included Here)

- Deep learning semantic model training.
- Additional classes (e.g., valve, tee) as first-class labels.
- Real-time optimization and production deployment packaging.

## Recommended Next Steps

1. Add golden-case end-to-end regression set for the most problematic scenes.
2. Add metric reporting (per-class instance consistency) to complement visual checks.
3. Refine flange/elbow boundary behavior after `pipe` stability target is met.
4. Prepare PR with curated artifacts excluded (outputs/cache directories remain untracked).

## Commit Lineage (Key)

Representative commits included in this version track:

- `8938ae5` Add axis graph extraction for skeleton-first segmentation
- `604713e` Strengthen axis graph validity tests
- `07a3c8c` Add topology-aware instance split rules
- `95e4775` Harden topology split and merge-back behavior
- `d8527be` Add neighborhood semantic consistency refinement
- `4ff87b2` Harden semantic refine label parsing
- `1ac26cc` Integrate skeleton-first segmentation with clustering fallback
- `bb2e0a7` Harden skeleton path fallback and node assignment
- `68bb093` Retune classifier for pipe-first semantic stability
- `9c1a0c3` Finalize skeleton-first outputs and validation guide
- `9baa274` Fix debug axis graph path metadata
