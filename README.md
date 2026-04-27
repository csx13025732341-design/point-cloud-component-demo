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

### Skeleton-First Validation Batch

```bash
python -m demo.segment_pipeline --input "../../PointCloudModel/01.ply" --output "outputs_skeleton_v1/01"
python -m demo.segment_pipeline --input "../../PointCloudModel/03.ply" --output "outputs_skeleton_v1/03"
python -m demo.segment_pipeline --input "../../PointCloudModel/guan1 - Cloud.ply" --output "outputs_skeleton_v1/guan1"
python -m demo.segment_pipeline --input "../../PointCloudModel/guan3 - Cloud.ply" --output "outputs_skeleton_v1/guan3"
```

## Outputs

- `colored_components.ply`: visual segmentation result.
- `components.json`: component metadata and point indices.
- `components/`: per-component point clouds.
- `debug_axis_graph.ply` (optional): diagnostic export emitted when using `--debug-export-axis-graph`.

## Classes

- `pipe`: red
- `flange`: blue
- `elbow`: green
- `unknown`: gray

## Validation in CloudCompare

Open `outputs_skeleton_v1/<case>/colored_components.ply` and verify:

- instance boundaries are plausible,
- class labels (`pipe`, `flange`, `elbow`) are broadly consistent,
- uncertain regions remain `unknown`.
- local color transitions happen at topology changes (elbows/branch points), not random noise.

Then open `outputs_skeleton_v1/<case>/components.json` and verify:

- each component entry has stable `point_count`, `bbox_min`, `bbox_max`, and `scores`,
- neighbor relations are present when adjacency exists (`neighbors` field),
- debug runs include a `debug` object with `enabled: true` and `axis_graph_path`.

## Notes

`PointCloudModel/` is local test data and is not committed by default.
