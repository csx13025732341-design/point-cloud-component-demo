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

- `pipe`: red
- `flange`: blue
- `elbow`: green
- `unknown`: gray

## Validation in CloudCompare

Open `outputs_semantic/<case>/colored_components.ply` and verify:

- instance boundaries are plausible,
- class labels (`pipe`, `flange`, `elbow`) are broadly consistent,
- uncertain regions remain `unknown`.

## Notes

`PointCloudModel/` is local test data and is not committed by default.
