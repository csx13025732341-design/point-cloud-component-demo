# Pipeline Point Cloud Experiments

本项目是管道点云研究实验工作台，用于组织点云分割路线、配置、实验输出和验证脚本。当前支持统一分割框架，可在同一入口下横向比较几何法与 PointNet++ 基线，目标类别为 `flange`、`pipe`、`elbow`。

## 安装

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH="src"
```

后续训练和推理命令都在这个已激活、已设置 `PYTHONPATH` 的 shell 中运行。Linux/macOS 可使用 `export PYTHONPATH=src`。

## 数据放置

把本地点云数据放在：

```text
data/raw/PointCloudModel/
```

例如：

```text
data/raw/PointCloudModel/01.ply
data/raw/PointCloudModel/03.ply
data/raw/PointCloudModel/弯头1 - Cloud.ply
```

`data/raw/` 默认被 git 忽略，不提交真实 PLY 数据。

## 训练

CPU：

```powershell
python -m pipeline_points.semantic.train --config configs/experiments/semantic_pointnet_baseline.yaml --device cpu
```

CUDA：

```powershell
python -m pipeline_points.semantic.train --config configs/experiments/semantic_pointnet_baseline.yaml --device cuda
```

默认 checkpoint 输出到：

```text
runs/semantic_pointnet_baseline/checkpoint.pt
```

## 推理

```powershell
python -m pipeline_points.semantic.infer --config configs/experiments/semantic_pointnet_baseline.yaml --checkpoint runs/semantic_pointnet_baseline/checkpoint.pt --input data/raw/PointCloudModel/01.ply
```

默认输出目录：

```text
outputs/semantic/<case>/
  colored_semantic.ply
  labels.npy
  meta.json
```

## 点云检查

```powershell
python tools/inspect_pointclouds.py
```

## 统一框架横评入口

几何法（无需训练权重）：

```powershell
python -m pipeline_points.segmentation.run --config configs/experiments/segmentation_unified.yaml --method geometry --train false
```

PointNet++ 基线（统一入口训练+评测+导出）：

```powershell
python -m pipeline_points.segmentation.run --config configs/experiments/segmentation_unified.yaml --method pointnetpp --train true
```

统一输出目录（示例）：

```text
outputs/segmentation_unified/<method>/
  run_manifest.json
  artifacts/
  metrics/summary.json
  metrics/summary.csv
  cases/<cloud_name>/
```

## 技术路线文档

精简路线说明位于 `docs/designs/`：

- [`semantic-dl.md`](docs/designs/semantic-dl.md)
- [`geometry-first.md`](docs/designs/geometry-first.md)
- [`skeleton-first.md`](docs/designs/skeleton-first.md)
- [`instance-segmentation.md`](docs/designs/instance-segmentation.md)
- [`unified-segmentation-framework.md`](docs/designs/unified-segmentation-framework.md)
