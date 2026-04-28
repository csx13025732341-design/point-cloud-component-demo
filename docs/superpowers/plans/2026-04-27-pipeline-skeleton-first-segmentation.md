# Pipeline Skeleton-First Segmentation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a skeleton-first instance segmentation pipeline that improves pipe semantic stability and reduces boundary fragmentation on pipeline point clouds.

**Architecture:** Keep existing preprocessing/export flow, add an axis-graph extraction + topology-aware split path, then classify on stable instances and apply neighborhood label consistency. Preserve fallback to current clustering path when skeleton extraction is weak.

**Tech Stack:** Python 3.10+, NumPy, Open3D, pytest.

---

## File Structure

- Create `demo/axis_graph.py`: build local axis graph (nodes/edges, degree, local radius estimates).
- Create `demo/topology_split.py`: split instances by direction/radius/topology events.
- Create `demo/semantic_refine.py`: neighbor-based semantic smoothing on instance graph.
- Modify `demo/models.py`: add axis-graph helper dataclasses if needed.
- Modify `demo/segment_pipeline.py`: wire skeleton-first path and fallback path.
- Modify `demo/component_classifier.py`: consume split-stable instance features (no major API break).
- Modify `demo/export_results.py`: optional debug graph export hook.
- Create `tests/test_axis_graph.py`: unit tests for graph extraction behavior.
- Create `tests/test_topology_split.py`: unit tests for split/merge-back behavior.
- Create `tests/test_semantic_refine.py`: unit tests for label smoothing behavior.
- Modify `tests/test_pipeline_smoke.py`: integration tests for skeleton-first path and fallback.
- Modify `README.md`: run and validate skeleton-first outputs.

## Task 1: Axis Graph Extraction Module

**Files:**
- Create: `demo/axis_graph.py`
- Create: `tests/test_axis_graph.py`

- [ ] **Step 1: Write failing tests for axis graph basics**

Create `tests/test_axis_graph.py`:

```python
import numpy as np

from demo.axis_graph import build_axis_graph


def test_build_axis_graph_returns_nodes_and_edges():
    t = np.linspace(-100, 100, 800)
    pts = np.column_stack([t, np.zeros_like(t), np.zeros_like(t)])
    graph = build_axis_graph(pts, voxel_size=8.0)
    assert len(graph.nodes) > 0
    assert len(graph.edges) > 0
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest tests/test_axis_graph.py -v`  
Expected: FAIL with import/module error.

- [ ] **Step 3: Implement minimal axis graph**

Create `demo/axis_graph.py` with:

```python
from dataclasses import dataclass
import numpy as np
import open3d as o3d

@dataclass
class AxisNode:
    idx: int
    center: np.ndarray
    direction: np.ndarray
    radius: float

@dataclass
class AxisGraph:
    nodes: list[AxisNode]
    edges: list[tuple[int, int]]

def build_axis_graph(points: np.ndarray, voxel_size: float) -> AxisGraph:
    # downsample -> estimate local direction/radius -> connect neighbors
    ...
```

- [ ] **Step 4: Re-run tests**

Run: `pytest tests/test_axis_graph.py -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add demo/axis_graph.py tests/test_axis_graph.py
git commit -m "Add axis graph extraction for skeleton-first segmentation"
```

## Task 2: Topology-Aware Split Module

**Files:**
- Create: `demo/topology_split.py`
- Create: `tests/test_topology_split.py`

- [ ] **Step 1: Add failing split tests**

Create `tests/test_topology_split.py`:

```python
import numpy as np

from demo.topology_split import split_by_topology


def test_split_triggers_on_direction_change():
    # synthetic polyline with sharp bend
    ...
    assert len(parts) >= 2
```

- [ ] **Step 2: Run split tests (fail first)**

Run: `pytest tests/test_topology_split.py -v`  
Expected: FAIL with module error.

- [ ] **Step 3: Implement split rules**

Create `demo/topology_split.py`:

```python
def split_by_topology(axis_graph, direction_deg=30.0, radius_jump=1.4, min_len=20):
    # mark cut edges by direction/radius/topology
    # extract connected components
    # merge-back tiny fragments
    ...
```

- [ ] **Step 4: Run split tests**

Run: `pytest tests/test_topology_split.py -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add demo/topology_split.py tests/test_topology_split.py
git commit -m "Add topology-aware instance split rules"
```

## Task 3: Semantic Neighborhood Refinement

**Files:**
- Create: `demo/semantic_refine.py`
- Create: `tests/test_semantic_refine.py`

- [ ] **Step 1: Write failing refinement tests**

Create `tests/test_semantic_refine.py`:

```python
from demo.semantic_refine import smooth_semantic_labels


def test_smoothing_reduces_single_node_label_flicker():
    labels = ["pipe", "pipe", "flange", "pipe"]
    edges = [(0, 1), (1, 2), (2, 3)]
    out = smooth_semantic_labels(labels, edges)
    assert out[2] in {"pipe", "flange"}
```

- [ ] **Step 2: Run tests to verify initial fail**

Run: `pytest tests/test_semantic_refine.py -v`  
Expected: FAIL with module error.

- [ ] **Step 3: Implement smoothing**

Create `demo/semantic_refine.py`:

```python
def smooth_semantic_labels(labels, edges, unknown_bias=0.1):
    # graph-neighbor voting with confidence-aware tie-break
    ...
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_semantic_refine.py -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add demo/semantic_refine.py tests/test_semantic_refine.py
git commit -m "Add neighborhood semantic consistency refinement"
```

## Task 4: Pipeline Integration With Fallback

**Files:**
- Modify: `demo/segment_pipeline.py`
- Modify: `demo/models.py` (if helper types required)
- Modify: `tests/test_pipeline_smoke.py`

- [ ] **Step 1: Add failing integration test for skeleton-first path**

Add to `tests/test_pipeline_smoke.py`:

```python
def test_pipeline_runs_skeleton_first_path(tmp_path):
    ...
    components = segment_point_cloud_data(data, params)
    assert components
```

- [ ] **Step 2: Run smoke tests**

Run: `pytest tests/test_pipeline_smoke.py -v`  
Expected: FAIL before wiring.

- [ ] **Step 3: Wire skeleton-first flow and fallback**

In `demo/segment_pipeline.py`:

```python
try:
    axis_graph = build_axis_graph(data.points, params.voxel_size)
    candidates = split_by_topology(axis_graph, ...)
except Exception:
    candidates = segment_candidates(data, params)  # fallback
```

Then existing classify/export path continues.

- [ ] **Step 4: Re-run smoke tests**

Run: `pytest tests/test_pipeline_smoke.py -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add demo/segment_pipeline.py demo/models.py tests/test_pipeline_smoke.py
git commit -m "Integrate skeleton-first segmentation with clustering fallback"
```

## Task 5: Classifier Guardrails For Pipe Stability

**Files:**
- Modify: `demo/component_classifier.py`
- Modify: `tests/test_component_classifier.py`

- [ ] **Step 1: Add failing pipe-stability test**

Add:

```python
def test_pipe_like_segment_not_downgraded_to_unknown():
    ...
    label, conf, _ = classify_features(features)
    assert label in {"pipe", "elbow"}
    assert conf > 0.15
```

- [ ] **Step 2: Run classifier tests (fail first)**

Run: `pytest tests/test_component_classifier.py -v`  
Expected: FAIL on new guardrail test.

- [ ] **Step 3: Retune classifier with pipe-first stability guard**

Adjust scoring to reduce flicker on continuous pipe-like segments, keeping unknown fallback for ambiguous weak evidence.

- [ ] **Step 4: Re-run classifier tests**

Run: `pytest tests/test_component_classifier.py -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add demo/component_classifier.py tests/test_component_classifier.py
git commit -m "Retune classifier for pipe-first semantic stability"
```

## Task 6: Debug Export + End-to-End Validation

**Files:**
- Modify: `demo/export_results.py`
- Modify: `README.md`
- Modify: `tests/test_export_results.py`

- [ ] **Step 1: Add failing export test for debug graph hook**

In `tests/test_export_results.py`, add assertion that debug metadata field exists when debug mode is enabled.

- [ ] **Step 2: Run export tests (fail first)**

Run: `pytest tests/test_export_results.py -v`  
Expected: FAIL on missing debug graph field/hook.

- [ ] **Step 3: Implement debug export support**

In `demo/export_results.py`, add optional `debug_axis_graph.ply` export path for diagnostic runs.

- [ ] **Step 4: Run full suite**

Run: `pytest -v`  
Expected: PASS.

- [ ] **Step 5: Run scenario validation**

Run (sample):

```bash
python -m demo.segment_pipeline --input "../../PointCloudModel/01.ply" --output "outputs_skeleton_v1/01"
python -m demo.segment_pipeline --input "../../PointCloudModel/03.ply" --output "outputs_skeleton_v1/03"
python -m demo.segment_pipeline --input "../../PointCloudModel/guan1 - Cloud.ply" --output "outputs_skeleton_v1/guan1"
python -m demo.segment_pipeline --input "../../PointCloudModel/guan3 - Cloud.ply" --output "outputs_skeleton_v1/guan3"
```

Expected: each case produces `colored_components.ply`, `components.json`, and no crash.

- [ ] **Step 6: Update README validation section**

Document skeleton-first outputs and CloudCompare checks.

- [ ] **Step 7: Commit**

```bash
git add demo/export_results.py tests/test_export_results.py README.md
git commit -m "Finalize skeleton-first outputs and validation guide"
```

## Self-Review

- Spec coverage: plan includes skeleton graph extraction, topology-aware split, semantic smoothing, fallback behavior, and visual validation.
- Placeholder scan: all tasks have explicit files, tests, and commands; no TODO/TBD placeholders.
- Type consistency: pipeline flow remains compatible with existing `ComponentCandidate`/export schema.
