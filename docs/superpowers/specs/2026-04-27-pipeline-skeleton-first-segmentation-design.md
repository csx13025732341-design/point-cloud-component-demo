# Pipeline Skeleton-First Segmentation Design

## Background

The current geometry-first segmentation pipeline can run end-to-end, but visual results show two critical quality problems:

- semantic inconsistency on continuous pipe runs (same physical run gets different labels),
- unstable instance boundaries near joints (over-split or cross-part mixing).

For this iteration, color remains only a verification aid. The core target is better automatic instance segmentation and semantic stability.

## Goal

Build a new segmentation path that prioritizes **skeleton-first instance splitting** for pipeline point clouds, then applies semantic classification on top of stable instances.

Primary objective for this iteration:

- improve `pipe` semantic stability first (`pipe` vs non-`pipe`).

Secondary objective:

- reduce boundary fragmentation and cross-segment semantic jumping.

## Scope Decisions (Confirmed)

- Strategy: skeleton-first segmentation (not pure clustering-first).
- Priority: both segmentation and semantics matter, but fix semantic errors first.
- Semantic stabilization priority: `pipe` first.
- Tradeoff mode: balanced precision/recall.
- Acceptance: visual subjective validation on problematic samples.

## Non-Goals

This iteration does not include:

- new semantic classes beyond current set,
- deep learning training,
- production-level runtime optimization,
- full CAD reconstruction.

## Architecture

The new path uses four stages:

1. **Axis Graph Extraction**
   - estimate local principal directions,
   - generate axis proxy nodes and adjacency edges,
   - produce a sparse centerline-like graph.
2. **Topology-Aware Instance Split**
   - split by direction change, radius jump, and graph topology events.
3. **Instance Semantic Classification**
   - classify stable instances into `pipe` / `flange` / `elbow` / `unknown`.
4. **Neighborhood Consistency Refinement**
   - smooth semantic labels on adjacency graph to reduce label flicker.

Core design principle: **split correctly first, classify second**.

## Data Flow

```text
input point cloud
  -> preprocess
  -> axis graph extraction
  -> topology-aware instance split
  -> instance semantic scoring
  -> neighborhood consistency refinement
  -> export + visual validation
```

## Key Split Rules

### 1) Direction-Change Split

Along axis graph paths, mark split candidates where local direction angle change exceeds threshold (initial tuning range: 25°-35°).

### 2) Radius-Jump Split

Mark split candidates where local radius changes abruptly (initial relative jump threshold around 1.4x).

### 3) Topology-Node Split

At branch/intersection-like graph nodes (degree > 2), enforce boundary candidates to prevent multi-part fusion.

### 4) Minimum-Length Merge-Back

After splitting, merge tiny segments back to nearest compatible neighbor to prevent over-fragmentation.

## Semantic Rules (Applied After Split)

### Pipe

High confidence when:

- axis continuity is high,
- radius variation is low,
- elongation is strong.

### Elbow

High confidence when:

- tube-like radial behavior remains,
- direction changes continuously along local axis path.

### Flange

High confidence when:

- compact disk/ring-like shape appears,
- local planar evidence is high,
- often near pipe terminal/transition zones.

### Unknown

Fallback when class evidence is weak or conflicting.

## Failure Handling and Fallbacks

- If axis graph extraction fails:
  - fallback to current candidate clustering path (no hard crash).
- If split result is too fragmented:
  - trigger merge-back using minimum-length and compatibility rules.
- If semantic conflict remains:
  - keep instance boundary, downgrade semantic label to `unknown`.
- If case remains problematic:
  - export debug graph artifact for diagnosis.

## Outputs

Per case:

```text
outputs_skeleton_v1/<case>/
  colored_components.ply
  components.json
  components/
  debug_axis_graph.ply   # debug mode only
```

`components.json` keeps current compatibility fields (`id`, `type`, `confidence`, `point_indices`, bbox, scores), with optional neighbor/debug metadata.

## Testing Strategy

### Unit Tests

- direction-threshold split trigger,
- radius-jump split trigger,
- minimum-length merge-back behavior,
- semantic classifier separability for canonical `pipe` / `elbow` / `flange`.

### Integration Tests

- full pipeline run succeeds with skeleton-first path,
- fallback path succeeds when axis graph fails,
- exporter writes expected artifact set.

### Scenario Validation (Visual)

Run on the four currently poor-result cases first, then full set.

Primary checks:

1. continuous pipe runs no longer exhibit obvious semantic flicker,
2. major pipe segments are not swallowed by `unknown`,
3. boundary fragmentation is reduced near joints.

## Acceptance Criteria For This Iteration

Must pass:

- clear improvement in `pipe` semantic consistency on target bad cases,
- reduced obvious cross-color jumping on same physical runs,
- no pipeline crash on provided sample set.

Nice-to-have:

- fewer over-split tiny instances near transitions,
- better flange/elbow isolation without harming `pipe` stability.

## Risks and Mitigations

- **Risk:** graph extraction may be noisy on sparse scans.
  - **Mitigation:** keep fallback to clustering-first segmentation.
- **Risk:** aggressive split thresholds may over-fragment.
  - **Mitigation:** minimum-length merge-back plus bounded threshold ranges.
- **Risk:** `pipe` stabilization may degrade flange/elbow recall.
  - **Mitigation:** neighbor-aware semantic smoothing and staged threshold tuning.

## Implementation Readiness

This spec is bounded for one implementation cycle:

- clear architecture and split rules,
- explicit failure fallback behavior,
- concrete validation target and acceptance criteria,
- no placeholder requirements.
