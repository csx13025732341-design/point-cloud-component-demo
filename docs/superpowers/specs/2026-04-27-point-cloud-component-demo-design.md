# Point Cloud Component Segmentation Demo Design

## Background

The existing reverse modeling workflow imports a pipeline point cloud, lets the user manually select points for a component, computes geometric dimensions, and then builds the model. The first demo should replace the manual point selection step with automatic component candidate extraction and classification.

The current test data is in `PointCloudModel/` and contains ASCII PLY files such as `01.ply`, `03.ply`, and `guan1 - Cloud.ply` through `guan4 - Cloud.ply`. Some files contain only vertices, while at least one file also contains faces. The demo will treat all inputs as point clouds and ignore mesh faces in the first version.

## Goal

Build an offline Python demo that reads one `.ply` file and separates the point cloud into four component classes:

- `pipe`
- `flange`
- `elbow`
- `unknown`

The demo should produce visual and structured outputs so the segmentation quality can be reviewed before integrating the method into the existing project as a dynamic library or other callable module.

## Non-Goals

The first version will not perform full reverse modeling, generate CAD/BIM geometry, detect bolts or holes, or handle every industrial component type. It will not require labeled training data. Deep learning enhancement is reserved for a later phase after the baseline is validated on real point clouds.

## Inputs

The command-line entry point will accept:

```text
python demo/segment_pipeline.py --input "PointCloudModel/guan1 - Cloud.ply" --output outputs/guan1
```

Required input:

- `--input`: path to an ASCII or binary `.ply` point cloud.

Optional inputs for later tuning:

- `--voxel-size`: downsampling size.
- `--normal-radius`: neighborhood radius for normal estimation.
- `--cluster-eps`: spatial clustering distance.
- `--min-cluster-points`: minimum candidate component size.
- `--confidence-threshold`: threshold for retaining classified components.

## Outputs

For each run, the demo will write:

```text
outputs/<case>/
  colored_components.ply
  components.json
  components/
    component_000_pipe.ply
    component_001_flange.ply
    component_002_elbow.ply
    component_003_unknown.ply
```

`colored_components.ply` will assign colors by predicted class:

- pipe: blue
- flange: red
- elbow: green
- unknown: gray

`components.json` will contain one record per candidate:

```json
{
  "source": "PointCloudModel/guan1 - Cloud.ply",
  "components": [
    {
      "id": 0,
      "type": "pipe",
      "confidence": 0.86,
      "point_count": 12840,
      "point_indices": [0, 1, 5, 8],
      "bbox_min": [0.0, 0.0, 0.0],
      "bbox_max": [100.0, 20.0, 20.0]
    }
  ]
}
```

This output format keeps the integration boundary simple: the existing project can pass component point indices or component sub-clouds into its current geometry calculation methods.

## Pipeline

The first demo will use an explainable geometry-first pipeline:

1. Load the PLY file with Open3D.
2. Keep vertex coordinates as the primary data. Existing mesh faces are ignored.
3. Downsample with a voxel grid to reduce noise and runtime.
4. Remove statistical outliers.
5. Estimate normals and local covariance features.
6. Build initial candidate regions with spatial clustering.
7. Compute candidate-level descriptors: point count, bounding box, principal axes, elongation, compactness, approximate radius stability, and curvature variation.
8. Classify each candidate with rule-based scoring:
   - `pipe`: elongated cylindrical region with stable radius and consistent axis.
   - `flange`: short disk-like or ring-like region with larger local radius than nearby pipe regions.
   - `elbow`: tube-like region whose local principal direction changes along its extent.
   - `unknown`: candidates that do not pass the above tests.
9. Apply geometric consistency checks to downgrade weak predictions to `unknown`.
10. Write colored visualization, JSON metadata, and per-component PLY files.

## Architecture

The demo will be organized as a small Python package:

```text
demo/
  segment_pipeline.py
  point_io.py
  preprocessing.py
  geometry_features.py
  candidate_segmentation.py
  component_classifier.py
  export_results.py
```

Responsibilities:

- `segment_pipeline.py`: command-line orchestration.
- `point_io.py`: PLY reading and writing.
- `preprocessing.py`: downsampling, denoising, normal estimation.
- `geometry_features.py`: local and candidate-level geometric descriptors.
- `candidate_segmentation.py`: initial candidate extraction.
- `component_classifier.py`: class scoring and geometric consistency checks.
- `export_results.py`: colored PLY, JSON, and component sub-cloud output.

This keeps the first version easy to inspect and makes later C++ or dynamic library migration more direct, because the callable boundary can stay close to `segment(input_path, output_dir, params)`.

## Error Handling

The demo should fail with clear messages when:

- the input file does not exist;
- the PLY has no vertices;
- Open3D cannot parse the file;
- too few points remain after preprocessing;
- no candidate components are found.

Weakly classified regions should not crash the pipeline. They should be exported as `unknown` with a low confidence value.

## Testing And Validation

Initial validation will run the demo on the provided PLY files in `PointCloudModel/`.

The review criteria are:

- the command completes without errors;
- output files are created;
- `colored_components.ply` can be opened in CloudCompare or Open3D;
- obvious straight pipes are mostly blue;
- obvious flanges are mostly red;
- curved pipe sections, if present, are mostly green;
- noisy or unsupported regions are gray rather than confidently misclassified.

Because there is no labeled ground truth yet, accuracy will be judged visually in the first pass. Misclassified cases should be saved as examples for later parameter tuning or a learning-based classifier.

## Later Deep Learning Enhancement

After the geometry-first demo is validated, the innovation module can be added in a second phase:

- collect accepted/rejected component candidates from real runs;
- use those candidates as weak labels or training samples;
- add PointNeXt, Point Transformer, or Point-MAE features for candidate classification;
- keep the geometry checks as a post-processing guardrail.

This path supports both engineering delivery and a stronger technical story: automatic component selection for pipeline reverse modeling using learned point cloud features fused with industrial geometric priors.

