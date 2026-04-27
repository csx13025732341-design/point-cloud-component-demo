# Point Cloud Component Demo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a runnable offline Python demo that loads a pipeline `.ply` point cloud, separates candidate components into `pipe`, `flange`, `elbow`, and `unknown`, and exports colored PLY, JSON metadata, and per-component PLY files.

**Architecture:** The demo is a small Python package under `demo/`. It uses Open3D for point cloud IO and preprocessing, NumPy for geometry descriptors, DBSCAN for initial candidate extraction, and rule-based scoring for first-pass component classification.

**Tech Stack:** Python 3.10+, Open3D, NumPy, pytest.

---

## File Structure

- Create `requirements.txt`: runtime and test dependencies.
- Create `demo/__init__.py`: marks demo as a package.
- Create `demo/models.py`: dataclasses for parameters, point cloud data, features, and component candidates.
- Create `demo/point_io.py`: PLY loading and writing helpers.
- Create `demo/preprocessing.py`: voxel downsampling, outlier removal, normal estimation.
- Create `demo/geometry_features.py`: PCA and candidate geometry feature extraction.
- Create `demo/candidate_segmentation.py`: DBSCAN-based initial candidate extraction.
- Create `demo/component_classifier.py`: rule-based `pipe`/`flange`/`elbow`/`unknown` scoring.
- Create `demo/export_results.py`: colored PLY, component PLY, and JSON exports.
- Create `demo/segment_pipeline.py`: command-line entry point and orchestration.
- Create `tests/test_component_classifier.py`: unit tests for classification behavior.
- Create `tests/test_export_results.py`: unit tests for JSON export shape.
- Create `tests/test_pipeline_smoke.py`: smoke test with a synthetic point cloud.

## Task 1: Project Skeleton And Dependencies

**Files:**
- Create: `requirements.txt`
- Create: `demo/__init__.py`
- Create: `demo/models.py`
- Test: none

- [ ] **Step 1: Create dependency file**

Create `requirements.txt`:

```text
numpy
open3d
pytest
```

- [ ] **Step 2: Create package marker**

Create `demo/__init__.py`:

```python
"""Point cloud component segmentation demo."""
```

- [ ] **Step 3: Create shared models**

Create `demo/models.py`:

```python
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

ComponentType = Literal["pipe", "flange", "elbow", "unknown"]


@dataclass(frozen=True)
class SegmentationParams:
    voxel_size: float = 5.0
    normal_radius: float = 20.0
    cluster_eps: float = 35.0
    min_cluster_points: int = 80
    confidence_threshold: float = 0.15
    max_nn: int = 30


@dataclass
class PointCloudData:
    points: np.ndarray
    original_indices: np.ndarray
    source_path: Path


@dataclass
class CandidateFeatures:
    point_count: int
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    centroid: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    length: float
    width: float
    height: float
    elongation: float
    flatness: float
    compactness: float
    radius_mean: float
    radius_std: float
    direction_change: float = 0.0


@dataclass
class ComponentCandidate:
    component_id: int
    point_indices: np.ndarray
    component_type: ComponentType
    confidence: float
    features: CandidateFeatures
    scores: dict[str, float] = field(default_factory=dict)
```

- [ ] **Step 4: Verify Python can import the package**

Run:

```bash
python -c "from demo.models import SegmentationParams; print(SegmentationParams())"
```

Expected: prints a `SegmentationParams(...)` object.

- [ ] **Step 5: Commit skeleton**

```bash
git add requirements.txt demo/__init__.py demo/models.py
git commit -m "Add point cloud demo skeleton"
```

## Task 2: PLY IO

**Files:**
- Create: `demo/point_io.py`
- Test: none

- [ ] **Step 1: Implement point cloud loading and writing**

Create `demo/point_io.py`:

```python
from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d

from demo.models import PointCloudData


def load_point_cloud(path: str | Path) -> PointCloudData:
    source_path = Path(path)
    if not source_path.exists():
        raise FileNotFoundError(f"Input point cloud does not exist: {source_path}")

    cloud = o3d.io.read_point_cloud(str(source_path))
    points = np.asarray(cloud.points, dtype=np.float64)
    if points.size == 0:
        raise ValueError(f"PLY has no readable vertices: {source_path}")

    return PointCloudData(
        points=points,
        original_indices=np.arange(len(points), dtype=np.int64),
        source_path=source_path,
    )


def to_open3d_cloud(points: np.ndarray, colors: np.ndarray | None = None) -> o3d.geometry.PointCloud:
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    if colors is not None:
        cloud.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
    return cloud


def write_point_cloud(path: str | Path, points: np.ndarray, colors: np.ndarray | None = None) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    cloud = to_open3d_cloud(points, colors)
    ok = o3d.io.write_point_cloud(str(target), cloud, write_ascii=True)
    if not ok:
        raise RuntimeError(f"Failed to write point cloud: {target}")
```

- [ ] **Step 2: Manually verify loading one provided PLY**

Run:

```bash
python -c "from demo.point_io import load_point_cloud; c=load_point_cloud('PointCloudModel/guan1 - Cloud.ply'); print(c.points.shape)"
```

Expected: prints a two-item shape where the second value is `3`.

- [ ] **Step 3: Commit IO**

```bash
git add demo/point_io.py
git commit -m "Add point cloud IO helpers"
```

## Task 3: Preprocessing

**Files:**
- Create: `demo/preprocessing.py`
- Test: none

- [ ] **Step 1: Implement preprocessing**

Create `demo/preprocessing.py`:

```python
from __future__ import annotations

import numpy as np
import open3d as o3d

from demo.models import PointCloudData, SegmentationParams
from demo.point_io import to_open3d_cloud


def preprocess_point_cloud(data: PointCloudData, params: SegmentationParams) -> PointCloudData:
    if len(data.points) < params.min_cluster_points:
        raise ValueError("Too few input points for segmentation")

    cloud = to_open3d_cloud(data.points)

    if params.voxel_size > 0:
        cloud = cloud.voxel_down_sample(params.voxel_size)

    if len(cloud.points) >= params.min_cluster_points:
        cloud, _ = cloud.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    if len(cloud.points) < params.min_cluster_points:
        raise ValueError("Too few points remain after preprocessing")

    cloud.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=params.normal_radius,
            max_nn=params.max_nn,
        )
    )

    points = np.asarray(cloud.points, dtype=np.float64)
    original_indices = _nearest_original_indices(data.points, points)
    return PointCloudData(points=points, original_indices=original_indices, source_path=data.source_path)


def _nearest_original_indices(original: np.ndarray, sampled: np.ndarray) -> np.ndarray:
    original_cloud = to_open3d_cloud(original)
    tree = o3d.geometry.KDTreeFlann(original_cloud)
    indices: list[int] = []
    for point in sampled:
        _, idx, _ = tree.search_knn_vector_3d(point, 1)
        indices.append(int(idx[0]))
    return np.asarray(indices, dtype=np.int64)
```

- [ ] **Step 2: Verify preprocessing on a provided PLY**

Run:

```bash
python -c "from demo.models import SegmentationParams; from demo.point_io import load_point_cloud; from demo.preprocessing import preprocess_point_cloud; d=load_point_cloud('PointCloudModel/guan1 - Cloud.ply'); p=preprocess_point_cloud(d, SegmentationParams()); print(d.points.shape, p.points.shape)"
```

Expected: prints original and preprocessed point counts, with preprocessed count lower than or equal to original count.

- [ ] **Step 3: Commit preprocessing**

```bash
git add demo/preprocessing.py
git commit -m "Add point cloud preprocessing"
```

## Task 4: Geometry Features

**Files:**
- Create: `demo/geometry_features.py`
- Test: none

- [ ] **Step 1: Implement candidate feature extraction**

Create `demo/geometry_features.py`:

```python
from __future__ import annotations

import numpy as np

from demo.models import CandidateFeatures


def compute_candidate_features(points: np.ndarray) -> CandidateFeatures:
    if len(points) < 3:
        raise ValueError("At least three points are required for candidate features")

    bbox_min = points.min(axis=0)
    bbox_max = points.max(axis=0)
    centroid = points.mean(axis=0)
    centered = points - centroid

    covariance = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 1e-9)
    eigenvectors = eigenvectors[:, order]

    spans = np.sort(bbox_max - bbox_min)[::-1]
    length = float(spans[0])
    width = float(spans[1]) if len(spans) > 1 else 0.0
    height = float(spans[2]) if len(spans) > 2 else 0.0

    axis = eigenvectors[:, 0]
    axial_positions = centered @ axis
    radial_vectors = centered - np.outer(axial_positions, axis)
    radii = np.linalg.norm(radial_vectors, axis=1)

    elongation = float(eigenvalues[0] / eigenvalues[1])
    flatness = float(eigenvalues[1] / eigenvalues[2])
    compactness = float(eigenvalues[2] / eigenvalues[0])
    radius_mean = float(np.mean(radii))
    radius_std = float(np.std(radii))

    return CandidateFeatures(
        point_count=int(len(points)),
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        centroid=centroid,
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        length=length,
        width=width,
        height=height,
        elongation=elongation,
        flatness=flatness,
        compactness=compactness,
        radius_mean=radius_mean,
        radius_std=radius_std,
    )
```

- [ ] **Step 2: Verify feature extraction with synthetic cylinder-like points**

Run:

```bash
python - <<'PY'
import numpy as np
from demo.geometry_features import compute_candidate_features
t = np.linspace(0, 100, 300)
a = np.linspace(0, 2*np.pi, 300)
points = np.column_stack([t, 10*np.cos(a), 10*np.sin(a)])
f = compute_candidate_features(points)
print(round(f.elongation, 2), round(f.radius_mean, 2))
PY
```

Expected: prints positive elongation and a radius mean near `10`.

- [ ] **Step 3: Commit geometry features**

```bash
git add demo/geometry_features.py
git commit -m "Add geometry feature extraction"
```

## Task 5: Candidate Segmentation

**Files:**
- Create: `demo/candidate_segmentation.py`
- Test: none

- [ ] **Step 1: Implement DBSCAN candidate extraction**

Create `demo/candidate_segmentation.py`:

```python
from __future__ import annotations

import numpy as np

from demo.models import PointCloudData, SegmentationParams
from demo.point_io import to_open3d_cloud


def segment_candidates(data: PointCloudData, params: SegmentationParams) -> list[np.ndarray]:
    cloud = to_open3d_cloud(data.points)
    labels = np.asarray(
        cloud.cluster_dbscan(
            eps=params.cluster_eps,
            min_points=params.min_cluster_points,
            print_progress=False,
        ),
        dtype=np.int64,
    )

    candidates: list[np.ndarray] = []
    for label in sorted(set(labels.tolist())):
        if label < 0:
            continue
        local_indices = np.flatnonzero(labels == label)
        if len(local_indices) >= params.min_cluster_points:
            candidates.append(local_indices)

    if not candidates:
        raise ValueError("No candidate components were found")

    return candidates
```

- [ ] **Step 2: Verify segmentation on a provided PLY**

Run:

```bash
python -c "from demo.models import SegmentationParams; from demo.point_io import load_point_cloud; from demo.preprocessing import preprocess_point_cloud; from demo.candidate_segmentation import segment_candidates; p=SegmentationParams(); d=preprocess_point_cloud(load_point_cloud('PointCloudModel/guan1 - Cloud.ply'), p); c=segment_candidates(d, p); print(len(c), [len(x) for x in c[:5]])"
```

Expected: prints at least one candidate count.

- [ ] **Step 3: Commit candidate segmentation**

```bash
git add demo/candidate_segmentation.py
git commit -m "Add candidate segmentation"
```

## Task 6: Rule-Based Component Classifier

**Files:**
- Create: `demo/component_classifier.py`
- Create: `tests/test_component_classifier.py`

- [ ] **Step 1: Write classifier tests**

Create `tests/test_component_classifier.py`:

```python
import numpy as np

from demo.component_classifier import classify_features
from demo.geometry_features import compute_candidate_features


def test_classifies_long_stable_cylinder_as_pipe():
    t = np.linspace(0, 200, 500)
    a = np.linspace(0, 8 * np.pi, 500)
    points = np.column_stack([t, 8 * np.cos(a), 8 * np.sin(a)])

    result = classify_features(compute_candidate_features(points))

    assert result[0] == "pipe"
    assert result[1] > 0.4


def test_classifies_short_wide_disk_as_flange():
    a = np.linspace(0, 2 * np.pi, 500)
    r = np.linspace(18, 25, 500)
    z = np.linspace(-2, 2, 500)
    points = np.column_stack([r * np.cos(a), r * np.sin(a), z])

    result = classify_features(compute_candidate_features(points))

    assert result[0] == "flange"
    assert result[1] > 0.2
```

- [ ] **Step 2: Run tests and verify they fail because classifier does not exist**

Run:

```bash
pytest tests/test_component_classifier.py -v
```

Expected: FAIL with an import error for `demo.component_classifier`.

- [ ] **Step 3: Implement classifier**

Create `demo/component_classifier.py`:

```python
from __future__ import annotations

import numpy as np

from demo.models import CandidateFeatures, ComponentCandidate, ComponentType


def classify_features(features: CandidateFeatures) -> tuple[ComponentType, float, dict[str, float]]:
    radius_cv = features.radius_std / max(features.radius_mean, 1e-6)
    aspect = features.length / max(features.width, 1e-6)
    thickness_ratio = features.height / max(features.width, 1e-6)

    pipe_score = _clamp01((aspect - 2.0) / 5.0) * _clamp01((0.45 - radius_cv) / 0.45)
    flange_score = _clamp01((1.2 - aspect) / 1.2) * _clamp01((0.35 - thickness_ratio) / 0.35)
    elbow_score = _clamp01((aspect - 1.2) / 3.0) * _clamp01(features.direction_change / 0.5)

    scores = {
        "pipe": float(pipe_score),
        "flange": float(flange_score),
        "elbow": float(elbow_score),
        "unknown": 0.1,
    }
    component_type = max(scores, key=scores.get)
    confidence = scores[component_type]
    if confidence < 0.15:
        return "unknown", float(confidence), scores
    return component_type, float(confidence), scores


def build_component(
    component_id: int,
    point_indices: np.ndarray,
    features: CandidateFeatures,
) -> ComponentCandidate:
    component_type, confidence, scores = classify_features(features)
    return ComponentCandidate(
        component_id=component_id,
        point_indices=point_indices,
        component_type=component_type,
        confidence=confidence,
        features=features,
        scores=scores,
    )


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
```

- [ ] **Step 4: Run classifier tests**

Run:

```bash
pytest tests/test_component_classifier.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit classifier**

```bash
git add demo/component_classifier.py tests/test_component_classifier.py
git commit -m "Add rule based component classifier"
```

## Task 7: Result Export

**Files:**
- Create: `demo/export_results.py`
- Create: `tests/test_export_results.py`

- [ ] **Step 1: Write export test**

Create `tests/test_export_results.py`:

```python
import json

import numpy as np

from demo.component_classifier import build_component
from demo.export_results import write_components_json
from demo.geometry_features import compute_candidate_features


def test_writes_components_json(tmp_path):
    points = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [30.0, 0.0, 0.0]])
    features = compute_candidate_features(points)
    component = build_component(0, np.array([0, 1, 2, 3]), features)

    output = tmp_path / "components.json"
    write_components_json(output, "source.ply", [component])

    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["source"] == "source.ply"
    assert data["components"][0]["id"] == 0
    assert data["components"][0]["point_indices"] == [0, 1, 2, 3]
```

- [ ] **Step 2: Run test and verify it fails because exporter does not exist**

Run:

```bash
pytest tests/test_export_results.py -v
```

Expected: FAIL with an import error for `demo.export_results`.

- [ ] **Step 3: Implement exports**

Create `demo/export_results.py`:

```python
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from demo.models import ComponentCandidate, PointCloudData
from demo.point_io import write_point_cloud

CLASS_COLORS = {
    "pipe": np.array([0.1, 0.3, 1.0]),
    "flange": np.array([1.0, 0.1, 0.1]),
    "elbow": np.array([0.1, 0.8, 0.2]),
    "unknown": np.array([0.55, 0.55, 0.55]),
}


def export_all(output_dir: str | Path, data: PointCloudData, components: list[ComponentCandidate]) -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    write_colored_components(root / "colored_components.ply", data, components)
    write_components_json(root / "components.json", str(data.source_path), components)
    write_component_clouds(root / "components", data, components)


def write_colored_components(path: str | Path, data: PointCloudData, components: list[ComponentCandidate]) -> None:
    colors = np.tile(CLASS_COLORS["unknown"], (len(data.points), 1))
    for component in components:
        colors[component.point_indices] = CLASS_COLORS[component.component_type]
    write_point_cloud(path, data.points, colors)


def write_component_clouds(output_dir: str | Path, data: PointCloudData, components: list[ComponentCandidate]) -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    for component in components:
        name = f"component_{component.component_id:03d}_{component.component_type}.ply"
        points = data.points[component.point_indices]
        colors = np.tile(CLASS_COLORS[component.component_type], (len(points), 1))
        write_point_cloud(root / name, points, colors)


def write_components_json(path: str | Path, source: str, components: list[ComponentCandidate]) -> None:
    payload = {
        "source": source,
        "components": [_component_to_dict(component) for component in components],
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _component_to_dict(component: ComponentCandidate) -> dict[str, object]:
    features = component.features
    return {
        "id": component.component_id,
        "type": component.component_type,
        "confidence": round(float(component.confidence), 4),
        "point_count": int(features.point_count),
        "point_indices": component.point_indices.astype(int).tolist(),
        "bbox_min": features.bbox_min.astype(float).tolist(),
        "bbox_max": features.bbox_max.astype(float).tolist(),
        "scores": {key: round(float(value), 4) for key, value in component.scores.items()},
    }
```

- [ ] **Step 4: Run export tests**

Run:

```bash
pytest tests/test_export_results.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit exports**

```bash
git add demo/export_results.py tests/test_export_results.py
git commit -m "Add component result exports"
```

## Task 8: Pipeline CLI

**Files:**
- Create: `demo/segment_pipeline.py`
- Create: `tests/test_pipeline_smoke.py`

- [ ] **Step 1: Write pipeline smoke test**

Create `tests/test_pipeline_smoke.py`:

```python
import numpy as np

from demo.models import PointCloudData, SegmentationParams
from demo.segment_pipeline import segment_point_cloud_data


def test_pipeline_segments_synthetic_cloud(tmp_path):
    t = np.linspace(0, 200, 500)
    a = np.linspace(0, 8 * np.pi, 500)
    pipe = np.column_stack([t, 8 * np.cos(a), 8 * np.sin(a)])
    data = PointCloudData(points=pipe, original_indices=np.arange(len(pipe)), source_path=tmp_path / "synthetic.ply")

    components = segment_point_cloud_data(
        data,
        SegmentationParams(voxel_size=0.0, cluster_eps=15.0, min_cluster_points=20),
    )

    assert components
    assert components[0].component_type in {"pipe", "unknown"}
```

- [ ] **Step 2: Run smoke test and verify it fails because pipeline does not exist**

Run:

```bash
pytest tests/test_pipeline_smoke.py -v
```

Expected: FAIL with an import error for `demo.segment_pipeline`.

- [ ] **Step 3: Implement pipeline CLI**

Create `demo/segment_pipeline.py`:

```python
from __future__ import annotations

import argparse
from pathlib import Path

from demo.candidate_segmentation import segment_candidates
from demo.component_classifier import build_component
from demo.export_results import export_all
from demo.geometry_features import compute_candidate_features
from demo.models import ComponentCandidate, PointCloudData, SegmentationParams
from demo.point_io import load_point_cloud
from demo.preprocessing import preprocess_point_cloud


def segment_point_cloud_data(
    data: PointCloudData,
    params: SegmentationParams,
) -> list[ComponentCandidate]:
    candidates = segment_candidates(data, params)
    components: list[ComponentCandidate] = []
    for component_id, local_indices in enumerate(candidates):
        features = compute_candidate_features(data.points[local_indices])
        component = build_component(component_id, local_indices, features)
        components.append(component)
    return components


def run_pipeline(input_path: str | Path, output_dir: str | Path, params: SegmentationParams) -> list[ComponentCandidate]:
    raw = load_point_cloud(input_path)
    processed = preprocess_point_cloud(raw, params)
    components = segment_point_cloud_data(processed, params)
    export_all(output_dir, processed, components)
    return components


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Segment pipeline point cloud components.")
    parser.add_argument("--input", required=True, help="Input PLY point cloud path.")
    parser.add_argument("--output", required=True, help="Output directory.")
    parser.add_argument("--voxel-size", type=float, default=5.0)
    parser.add_argument("--normal-radius", type=float, default=20.0)
    parser.add_argument("--cluster-eps", type=float, default=35.0)
    parser.add_argument("--min-cluster-points", type=int, default=80)
    parser.add_argument("--confidence-threshold", type=float, default=0.15)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    params = SegmentationParams(
        voxel_size=args.voxel_size,
        normal_radius=args.normal_radius,
        cluster_eps=args.cluster_eps,
        min_cluster_points=args.min_cluster_points,
        confidence_threshold=args.confidence_threshold,
    )
    components = run_pipeline(args.input, args.output, params)
    print(f"Exported {len(components)} components to {args.output}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run all tests**

Run:

```bash
pytest -v
```

Expected: PASS.

- [ ] **Step 5: Run demo on one provided point cloud**

Run:

```bash
python -m demo.segment_pipeline --input "PointCloudModel/guan1 - Cloud.ply" --output "outputs/guan1"
```

Expected: command completes and creates `outputs/guan1/colored_components.ply`, `outputs/guan1/components.json`, and `outputs/guan1/components/`.

- [ ] **Step 6: Commit pipeline**

```bash
git add demo/segment_pipeline.py tests/test_pipeline_smoke.py
git commit -m "Add point cloud segmentation pipeline"
```

## Task 9: Run Provided Models And Record Results

**Files:**
- Create or modify: `README.md`
- Generated but not committed unless requested: `outputs/`

- [ ] **Step 1: Run all provided point clouds**

Run:

```bash
python -m demo.segment_pipeline --input "PointCloudModel/guan1 - Cloud.ply" --output "outputs/guan1"
python -m demo.segment_pipeline --input "PointCloudModel/guan2 - Cloud.ply" --output "outputs/guan2"
python -m demo.segment_pipeline --input "PointCloudModel/guan3 - Cloud.ply" --output "outputs/guan3"
python -m demo.segment_pipeline --input "PointCloudModel/guan4 - Cloud.ply" --output "outputs/guan4"
python -m demo.segment_pipeline --input "PointCloudModel/01.ply" --output "outputs/01"
python -m demo.segment_pipeline --input "PointCloudModel/03.ply" --output "outputs/03"
```

Expected: each command creates one output directory. If one case fails because parameters are unsuitable, rerun that case with a larger `--cluster-eps` or smaller `--min-cluster-points` and record the command used.

- [ ] **Step 2: Create usage README**

Create `README.md`:

```markdown
# Point Cloud Component Demo

Offline demo for automatic component candidate extraction in pipeline reverse modeling.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python -m demo.segment_pipeline --input "PointCloudModel/guan1 - Cloud.ply" --output "outputs/guan1"
```

## Outputs

- `colored_components.ply`: visual segmentation result.
- `components.json`: component metadata and point indices.
- `components/`: per-component point clouds.

## Classes

- `pipe`: blue
- `flange`: red
- `elbow`: green
- `unknown`: gray

## Notes

`PointCloudModel/` is local test data and is not committed by default.
```

- [ ] **Step 3: Commit documentation**

```bash
git add README.md
git commit -m "Add demo usage documentation"
```

- [ ] **Step 4: Push changes**

Run with the corrected proxy environment if needed:

```bash
git push
```

Expected: local commits are pushed to `origin/master`.

## Self-Review

- Spec coverage: The plan covers input PLY loading, preprocessing, candidate segmentation, four-class classification, colored PLY output, JSON output, component PLY output, error handling through explicit exceptions, and visual validation on provided point clouds.
- Placeholder scan: The plan does not use TBD or TODO placeholders. Each code step includes concrete file contents or concrete commands.
- Type consistency: The shared types in `demo/models.py` are used consistently by IO, preprocessing, feature extraction, classifier, exporter, and pipeline modules.

