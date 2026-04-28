# Pipeline Instance Segmentation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a runnable offline point-cloud pipeline that performs instance segmentation and semantic labeling (`pipe`, `flange`, `elbow`, `unknown`) for pipeline systems.

**Architecture:** Extend the current geometry-first demo with three targeted upgrades: multi-stage candidate generation, stronger feature extraction (including direction-change and planarity cues), and instance refinement (split/merge/boundary reassign). Keep outputs compatible with current PLY/JSON export and CloudCompare visual verification workflow.

**Tech Stack:** Python 3.10+, NumPy, Open3D, pytest.

---

## File Structure

- Modify: `demo/models.py` - add feature fields and optional instance-neighbor metadata.
- Modify: `demo/geometry_features.py` - compute robust candidate descriptors for semantic scoring.
- Modify: `demo/candidate_segmentation.py` - add multi-stage clustering and candidate extraction helpers.
- Create: `demo/instance_refiner.py` - split oversized clusters, merge tiny fragments, boundary reassignment.
- Modify: `demo/component_classifier.py` - balanced rules for `pipe`/`flange`/`elbow` with explicit fallback behavior.
- Modify: `demo/segment_pipeline.py` - orchestrate new pipeline stages and expose debug controls.
- Modify: `demo/export_results.py` - export optional neighbor list and keep semantic color mapping.
- Modify: `tests/test_component_classifier.py` - add tests for elbow and unknown behavior.
- Create: `tests/test_instance_refiner.py` - tests for split/merge/refine logic.
- Modify: `tests/test_pipeline_smoke.py` - verify instance ids and class labels are produced.
- Modify: `README.md` - document instance-segmentation objective and validation workflow.

## Task 1: Expand Shared Models For Instance Segmentation

**Files:**
- Modify: `demo/models.py`
- Test: `tests/test_pipeline_smoke.py`

- [ ] **Step 1: Write failing smoke assertion for instance metadata**

Update `tests/test_pipeline_smoke.py` by adding assertions:

```python
assert all(isinstance(c.component_id, int) for c in components)
assert all(c.component_type in {"pipe", "flange", "elbow", "unknown"} for c in components)
```

- [ ] **Step 2: Run smoke test and verify current model gap**

Run: `pytest tests/test_pipeline_smoke.py -v`  
Expected: FAIL if model fields/types are inconsistent with assertions.

- [ ] **Step 3: Update models for richer instance output**

In `demo/models.py`, ensure `ComponentCandidate` includes optional neighbor ids:

```python
@dataclass
class ComponentCandidate:
    component_id: int
    point_indices: np.ndarray
    component_type: ComponentType
    confidence: float
    features: CandidateFeatures
    scores: dict[str, float] = field(default_factory=dict)
    neighbors: list[int] = field(default_factory=list)
```

- [ ] **Step 4: Re-run smoke test**

Run: `pytest tests/test_pipeline_smoke.py -v`  
Expected: PASS for type-level assertions.

- [ ] **Step 5: Commit model update**

```bash
git add demo/models.py tests/test_pipeline_smoke.py
git commit -m "Add instance metadata fields for segmentation outputs"
```

## Task 2: Strengthen Geometry Feature Extraction

**Files:**
- Modify: `demo/geometry_features.py`
- Modify: `demo/models.py` (if adding feature fields)
- Test: `tests/test_component_classifier.py`

- [ ] **Step 1: Add failing test for elbow-like curvature signal**

Add to `tests/test_component_classifier.py`:

```python
def test_elbow_like_points_have_nonzero_direction_change():
    t = np.linspace(0, np.pi / 2, 600)
    x = 100 * np.cos(t)
    y = 100 * np.sin(t)
    z = np.linspace(-5, 5, 600)
    points = np.column_stack([x, y, z])
    features = compute_candidate_features(points)
    assert features.direction_change > 0.1
```

- [ ] **Step 2: Run test and verify failure**

Run: `pytest tests/test_component_classifier.py::test_elbow_like_points_have_nonzero_direction_change -v`  
Expected: FAIL if direction-change is missing/too weak.

- [ ] **Step 3: Implement robust direction-change and planarity cues**

In `demo/geometry_features.py`, compute section-wise direction-change and keep stable fallback:

```python
direction_change = _estimate_direction_change(centered, axis)
...
return CandidateFeatures(
    ...
    radius_mean=radius_mean,
    radius_std=radius_std,
    direction_change=direction_change,
)
```

And helper:

```python
def _estimate_direction_change(centered: np.ndarray, axis: np.ndarray) -> float:
    # section centroids across axial bins -> mean turn angle
    ...
```

- [ ] **Step 4: Run classifier tests**

Run: `pytest tests/test_component_classifier.py -v`  
Expected: PASS for existing class tests and new curvature test.

- [ ] **Step 5: Commit feature extraction changes**

```bash
git add demo/geometry_features.py demo/models.py tests/test_component_classifier.py
git commit -m "Improve geometric features for elbow and instance scoring"
```

## Task 3: Multi-Stage Candidate Generation

**Files:**
- Modify: `demo/candidate_segmentation.py`
- Test: `tests/test_pipeline_smoke.py`

- [ ] **Step 1: Add failing test for single-cluster refinement path**

In `tests/test_pipeline_smoke.py`, add a test that expects more than one candidate when synthetic data has separable groups:

```python
assert len(components) >= 2
```

(Use a synthetic cloud with two disconnected groups in the test body.)

- [ ] **Step 2: Run the focused test**

Run: `pytest tests/test_pipeline_smoke.py::test_pipeline_segments_synthetic_cloud -v`  
Expected: FAIL when only one cluster is produced.

- [ ] **Step 3: Implement candidate extraction helpers and refine-single-cluster fallback**

In `demo/candidate_segmentation.py`:

```python
def _extract_candidate_indices(labels: np.ndarray, min_points: int) -> list[np.ndarray]:
    ...

def _refine_single_candidate(all_points: np.ndarray, indices: np.ndarray, eps: float, min_points: int) -> list[np.ndarray]:
    ...
```

Use fallback when initial clustering returns exactly one oversized candidate.

- [ ] **Step 4: Re-run smoke test**

Run: `pytest tests/test_pipeline_smoke.py -v`  
Expected: PASS with multi-candidate support where separable.

- [ ] **Step 5: Commit segmentation changes**

```bash
git add demo/candidate_segmentation.py tests/test_pipeline_smoke.py
git commit -m "Add multi-stage candidate segmentation fallback"
```

## Task 4: Instance Refinement Module (Split/Merge/Boundary)

**Files:**
- Create: `demo/instance_refiner.py`
- Create: `tests/test_instance_refiner.py`
- Modify: `demo/segment_pipeline.py`

- [ ] **Step 1: Write failing unit tests for refinement behaviors**

Create `tests/test_instance_refiner.py`:

```python
def test_merges_tiny_fragment_into_nearest_large_component():
    ...
    assert len(refined) == 1

def test_keeps_two_far_components_separate():
    ...
    assert len(refined) == 2
```

- [ ] **Step 2: Run new refiner tests**

Run: `pytest tests/test_instance_refiner.py -v`  
Expected: FAIL with import error before module exists.

- [ ] **Step 3: Implement refinement module**

Create `demo/instance_refiner.py` with minimal API:

```python
def refine_instances(points: np.ndarray, candidates: list[np.ndarray], min_points: int) -> list[np.ndarray]:
    candidates = _merge_tiny_fragments(points, candidates, min_points)
    candidates = _split_oversized_candidates(points, candidates, min_points)
    return candidates
```

Include helpers:

```python
def _merge_tiny_fragments(...): ...
def _split_oversized_candidates(...): ...
```

- [ ] **Step 4: Wire refiner into pipeline orchestration**

In `demo/segment_pipeline.py`, apply refinement after `segment_candidates(...)` and before feature/classification loop:

```python
candidates = segment_candidates(data, params)
candidates = refine_instances(data.points, candidates, params.min_cluster_points)
```

- [ ] **Step 5: Run refiner + smoke tests**

Run: `pytest tests/test_instance_refiner.py tests/test_pipeline_smoke.py -v`  
Expected: PASS.

- [ ] **Step 6: Commit refinement integration**

```bash
git add demo/instance_refiner.py demo/segment_pipeline.py tests/test_instance_refiner.py tests/test_pipeline_smoke.py
git commit -m "Add instance refinement for split merge and boundary cleanup"
```

## Task 5: Balanced Semantic Classifier Rules

**Files:**
- Modify: `demo/component_classifier.py`
- Modify: `tests/test_component_classifier.py`

- [ ] **Step 1: Add failing test for unknown fallback**

Add test:

```python
def test_ambiguous_component_can_fall_back_to_unknown():
    points = np.random.normal(size=(300, 3))
    ctype, conf, _ = classify_features(compute_candidate_features(points))
    assert ctype in {"unknown", "pipe", "flange", "elbow"}
    assert 0.0 <= conf <= 1.0
```

Then tighten expectation once scoring is deterministic for ambiguity.

- [ ] **Step 2: Run classifier tests**

Run: `pytest tests/test_component_classifier.py -v`  
Expected: FAIL if scoring not bounded/consistent.

- [ ] **Step 3: Implement balanced scoring with explicit elbow gating**

In `demo/component_classifier.py`:

```python
pipe_score = ...
flange_score = ...
elbow_score = ...
scores = {"pipe": ..., "flange": ..., "elbow": ..., "unknown": 0.05}
component_type = max(scores, key=scores.get)
```

Keep confidence in `[0, 1]` and use pipeline-level threshold for downgrade behavior.

- [ ] **Step 4: Re-run classifier tests**

Run: `pytest tests/test_component_classifier.py -v`  
Expected: PASS.

- [ ] **Step 5: Commit classifier updates**

```bash
git add demo/component_classifier.py tests/test_component_classifier.py
git commit -m "Retune semantic classifier for balanced pipe flange elbow detection"
```

## Task 6: Export And End-to-End Validation

**Files:**
- Modify: `demo/export_results.py`
- Modify: `README.md`
- Test: `tests/test_export_results.py`

- [ ] **Step 1: Add failing test for neighbor-aware JSON shape**

In `tests/test_export_results.py`, add assertion:

```python
assert "neighbors" in data["components"][0]
```

- [ ] **Step 2: Run export test**

Run: `pytest tests/test_export_results.py -v`  
Expected: FAIL before exporter emits neighbors.

- [ ] **Step 3: Update exporter JSON payload and preserve semantic color mapping**

In `_component_to_dict` (`demo/export_results.py`):

```python
"neighbors": [int(n) for n in component.neighbors],
```

Keep semantic colors:

```python
CLASS_COLORS = {
    "pipe": np.array([1.0, 0.1, 0.1]),
    "flange": np.array([0.1, 0.3, 1.0]),
    "elbow": np.array([0.1, 0.8, 0.2]),
    "unknown": np.array([0.55, 0.55, 0.55]),
}
```

- [ ] **Step 4: Run full test suite**

Run: `pytest -v`  
Expected: PASS.

- [ ] **Step 5: Run full visual validation set**

Run:

```bash
python -m demo.segment_pipeline --input "PointCloudModel/guan1 - Cloud.ply" --output "outputs_semantic/guan1" --force-color-by-top-score
python -m demo.segment_pipeline --input "PointCloudModel/guan2 - Cloud.ply" --output "outputs_semantic/guan2" --force-color-by-top-score
python -m demo.segment_pipeline --input "PointCloudModel/guan3 - Cloud.ply" --output "outputs_semantic/guan3" --force-color-by-top-score
python -m demo.segment_pipeline --input "PointCloudModel/guan4 - Cloud.ply" --output "outputs_semantic/guan4" --force-color-by-top-score
python -m demo.segment_pipeline --input "PointCloudModel/01.ply" --output "outputs_semantic/01" --force-color-by-top-score
python -m demo.segment_pipeline --input "PointCloudModel/03.ply" --output "outputs_semantic/03" --force-color-by-top-score
```

Expected: all commands complete and each case has `colored_components.ply`, `components.json`, `components/`.

- [ ] **Step 6: Update README with validation instructions**

Add section:

```markdown
## Validation in CloudCompare

Open `outputs_semantic/<case>/colored_components.ply` and verify:
- instance boundaries are plausible,
- class labels (`pipe`, `flange`, `elbow`) are broadly consistent,
- uncertain regions remain `unknown`.
```

- [ ] **Step 7: Commit export and docs updates**

```bash
git add demo/export_results.py tests/test_export_results.py README.md
git commit -m "Finalize instance segmentation outputs and validation guide"
```

## Self-Review

- Spec coverage: plan covers instance segmentation, semantic labeling, refinement, error-safe export, and CloudCompare visual validation on required cases.
- Placeholder scan: no TODO/TBD placeholders; each task has concrete files, commands, and code snippets.
- Type consistency: `ComponentCandidate`/feature fields and pipeline flow are used consistently across model, classifier, refiner, exporter, and tests.
