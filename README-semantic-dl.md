# Semantic DL (pipeline point clouds)

Offline PyTorch semantic segmentation for pipeline point clouds: four classes (`pipe`, `flange`, `elbow`, `unknown`), tiled inference with softmax fusion.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-semantic-dl.txt
```

On Linux or macOS, activate with `source .venv/bin/activate` instead.

## Train

Training on GPU is strongly recommended for reasonable wall-clock time:

```powershell
python -m semantic_dl.train --epochs 80 --out-dir runs/exp1
```

Use `--device cuda` when a CUDA-capable GPU and drivers are available.

## Infer (fixed test clouds)

Outputs go under `--output`; each run writes a case folder named after the input stem (`colored_semantic.ply`, `meta.json`).

```powershell
python -m semantic_dl.infer --checkpoint runs/exp1/checkpoint.pt --input "PointCloudModel/01.ply" --output outputs_dl_semantic/01
python -m semantic_dl.infer --checkpoint runs/exp1/checkpoint.pt --input "PointCloudModel/03.ply" --output outputs_dl_semantic/03
python -m semantic_dl.infer --checkpoint runs/exp1/checkpoint.pt --input "PointCloudModel/guan1 - Cloud.ply" --output outputs_dl_semantic/guan1
```

### CPU-friendly infer (fewer points / wider steps)

If inference is slow or memory-heavy on CPU, increase voxel downsampling and stride so fewer tiles run and fewer points are processed—for example:

```powershell
python -m semantic_dl.infer --checkpoint runs/exp1/checkpoint.pt --input "PointCloudModel/01.ply" --output outputs_dl_semantic/01_cpu --device cpu --voxel-size 0.05 --stride 1.25
```

Adjust `--voxel-size` and `--stride` as needed; keep `--stride` at or below about `0.75 * --window-size` if you rely on overlapping windows (spec: at least ~25% overlap).

## Fixed test PLY paths (relative to repo root)

- `PointCloudModel/01.ply`
- `PointCloudModel/03.ply`
- `PointCloudModel/guan1 - Cloud.ply`
