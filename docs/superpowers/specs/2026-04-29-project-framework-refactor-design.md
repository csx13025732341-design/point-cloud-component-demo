# 项目框架重构设计

## 背景

当前仓库里有一条已经能运行的实现路径：`semantic_dl`。同时，仓库里还保留了几条历史设计和计划文档，包括几何优先、骨架优先、实例分割、深度学习语义分割等方向。

现有代码规模不大，也能使用，但项目里的不同内容混在一起：源码、本地点云数据、实验输出、路线设计文档、agent 过程文档都散在仓库中。随着后续继续实验，这种结构会越来越难维护。

这次重构会保留多条技术路线作为项目概念，但不会为还没实现的路线创建空代码。目标是把仓库整理成一个清晰的研究实验工作台，方便快速试验，同时减少无用文件和历史噪音。

## 目标

把项目重构成一个面向研究实验的工作区，满足以下目标：

1. 保持当前深度学习语义分割实现可运行。
2. 把可复用的点云工具能力和语义分割模型代码分开。
3. 把数据集路径和实验参数从 Python 源码里移到配置文件中。
4. 把本地 PLY 点云数据移动到标准数据目录下。
5. 强清理历史文档和过时计划。
6. 对未实现的路线只保留精简设计说明。

## 已确认决策

| 主题 | 决策 |
| --- | --- |
| 技术路线 | 多条路线作为项目概念并列保留，暂时不指定唯一长期主线。 |
| 清理力度 | 强清理：只保留可运行代码、必要文档和有价值的设计结论。 |
| 项目定位 | 研究实验工作台。快速迭代和实验清晰度优先，不追求稳定外部 API 兼容。 |
| 数据位置 | 点云数据移动到 `data/raw/PointCloudModel/`。 |
| 非 DL 路线 | 只保留精简设计文档，不创建空模块，也不创建 “not implemented” CLI。 |
| CLI 兼容 | 如果新路径更干净，不保留旧模块路径兼容；README 负责说明新命令。 |

## 非目标

- 本次重构不实现几何优先、骨架优先或实例分割算法。
- 不保留 `python -m semantic_dl.train` 或 `python -m semantic_dl.infer` 兼容。
- 在只有一条可运行路线时，不引入路线注册框架。
- 不加入生产级打包、部署或服务 API。
- 不在结构重构中调模型效果，也不改变现有分割算法。

## 推荐目录结构

```text
src/
  pipeline_points/
    __init__.py
    core/
      __init__.py
      io_ply.py
      export.py
      paths.py
    semantic/
      __init__.py
      augment.py
      config.py
      dataset.py
      infer.py
      mixed_batch.py
      model.py
      train.py
configs/
  datasets/
    pipeline_semantic.yaml
  experiments/
    semantic_pointnet_baseline.yaml
data/
  raw/
    PointCloudModel/
docs/
  designs/
    semantic-dl.md
    geometry-first.md
    skeleton-first.md
    instance-segmentation.md
tests/
  core/
  semantic/
tools/
  inspect_pointclouds.py
README.md
requirements.txt
pytest.ini
```

### 模块边界

`pipeline_points.core` 负责可复用的点云与运行输出能力：

- 读取 PLY。
- 写出带颜色的 PLY。
- 导出标签、元数据和可视化结果。
- 解析仓库相对路径、配置路径和输出路径。
- 对点云数组和标签数组做轻量校验。

`pipeline_points.semantic` 负责当前深度学习语义分割路线：

- 从配置构造数据集。
- 点采样、数据增强、混合边界 `unknown` batch。
- PointNet 风格语义分割模型。
- 训练 CLI 和 checkpoint 写出。
- 滑窗推理和 softmax 融合。

未实现的路线只保留在 `docs/designs/` 文档中，不进入源码目录。

## 配置设计

把文件列表和实验参数从源码中移出。

`configs/datasets/pipeline_semantic.yaml` 描述数据集：

```yaml
classes:
  - pipe
  - flange
  - elbow
  - unknown
colors:
  pipe: [0, 120, 255]
  flange: [255, 60, 60]
  elbow: [60, 200, 80]
  unknown: [160, 160, 160]
data_root: data/raw/PointCloudModel
train:
  - path: 弯头1 - Cloud.ply
    label: elbow
  - path: 弯头2- Cloud.ply
    label: elbow
  - path: 弯头3- Cloud.ply
    label: elbow
  - path: 法兰1 - Cloud.ply
    label: flange
  - path: 法兰2 - Cloud.ply
    label: flange
  - path: 法兰3 - Cloud.ply
    label: flange
  - path: 直管1 - Cloud.ply
    label: pipe
  - path: 直管2 - Cloud.ply
    label: pipe
  - path: 直管3 - Cloud.ply
    label: pipe
val:
  - path: 法兰3 - Cloud.ply
    label: flange
  - path: 弯头3- Cloud.ply
    label: elbow
  - path: 直管3 - Cloud.ply
    label: pipe
test:
  - path: 01.ply
  - path: 03.ply
  - path: guan1 - Cloud.ply
```

`configs/experiments/semantic_pointnet_baseline.yaml` 描述一个可运行实验：

```yaml
dataset: configs/datasets/pipeline_semantic.yaml
model:
  name: pointnet_seg
  d_feat: 64
train:
  epochs: 80
  batch_points: 16384
  mixed_fraction: 0.2
  delta: 0.02
  lr: 0.001
  seed: 0
  device: cpu
  out_dir: runs/semantic_pointnet_baseline
infer:
  window_size: 2.0
  stride: 1.5
  points_per_window: 8192
  voxel_size: 0.0
  output_dir: outputs/semantic
```

实现时可以用 dataclass 或带类型的辅助函数来承载解析后的配置，但源码中不再硬编码当前数据集文件列表。

## 数据流

训练流程：

```text
数据集配置
  -> 解析 data/raw/PointCloudModel 路径
  -> 读取 PLY 文件
  -> 采样点
  -> 可选混合边界 unknown batch
  -> 点云增强
  -> PointNet 风格模型
  -> 交叉熵损失
  -> checkpoint 写入 runs/
```

推理流程：

```text
实验配置 + checkpoint + 输入 PLY
  -> 可选体素下采样
  -> 三维滑窗
  -> 每个窗口模型 softmax
  -> 按点平均概率
  -> labels、colored PLY、meta.json 写入 outputs/
```

除非后续实现计划明确说明要改算法，否则本次迁移后的算法行为应与当前实现保持等价。

## 清理计划

保留并迁移：

- 当前可运行的 `semantic_dl/` 语义分割代码。
- 当前 `tests/semantic_dl/` 里的语义分割测试。
- 可复用的 PLY I/O 和导出逻辑。
- `tools/inspect_pointclouds.py`，但要更新为新的数据路径。
- 当前 PLY 数据，本地移动到 `data/raw/PointCloudModel/`。

合并并重写：

- `README-semantic-dl.md` 合并为新的根目录 `README.md`。
- 语义分割 DL 设计文档精简为 `docs/designs/semantic-dl.md`。
- 几何优先、骨架优先、实例分割设计结论分别精简为 `docs/designs/` 下的短文档。

删除或停止跟踪：

- 过时的 implementation plans。
- 重复的历史 specs。
- 不再描述当前项目的 agent 过程文档。
- 内容合并到 `README.md` 后，删除旧的 `README-semantic-dl.md`。

更新 `.gitignore`，排除本地数据和生成内容：

```text
data/raw/
runs/
outputs/
outputs_dl_semantic/
.superpowers/
__pycache__/
.pytest_cache/
```

## CLI 设计

重构后使用干净的模块路径：

```powershell
python -m pipeline_points.semantic.train --config configs/experiments/semantic_pointnet_baseline.yaml
python -m pipeline_points.semantic.infer --config configs/experiments/semantic_pointnet_baseline.yaml --checkpoint runs/semantic_pointnet_baseline/checkpoint.pt --input data/raw/PointCloudModel/01.ply
```

如果实现成本不高，CLI 可以继续支持常用覆盖参数，例如 `--device`、`--epochs`、`--output`、`--voxel-size`。README 中应把配置优先的命令作为标准用法。

## 测试策略

按模块重组测试：

```text
tests/core/
  test_io_ply.py
  test_export.py
tests/semantic/
  test_config.py
  test_dataset.py
  test_augment.py
  test_mixed_batch.py
  test_model.py
  test_infer_fusion.py
  test_train_smoke.py
```

测试需要验证：

- 数据集配置和实验配置能成功加载。
- 类别名、颜色、标签索引保持稳定。
- PLY 读取和带颜色 PLY 导出能保持点数一致。
- `labels.npy` 和 `meta.json` 能写出预期字段。
- 模型输出形状仍为 `(B, N, 4)`。
- 混合边界 batch 仍然能产生 `unknown` 标签。
- 滑窗推理对每个输入点都返回一个预测和一行概率。
- CPU 上的 optimizer smoke test 仍能运行。

## 风险与缓解

| 风险 | 缓解 |
| --- | --- |
| 路径迁移导致旧命令不可用 | 在 `README.md` 里明确新命令；测试使用和 CLI 相同的路径解析逻辑加载配置。 |
| 强清理误删有价值的路线背景 | 每条路线在 `docs/designs/` 下保留一份精简设计说明。 |
| 配置灵活性带来歧义 | 只保留一个标准数据集配置和一个 baseline 实验配置。 |
| 数据移动造成意外 git 变更 | 把 `data/raw/` 加入 `.gitignore`；本地移动文件，但不提交 PLY 数据。 |
| 重构改变算法行为 | 迁移只关注结构和配置；重构前后对比当前测试。 |

## 验收标准

- 迁移后 `pytest` 通过。
- 新 `README.md` 说明环境安装、数据放置、训练、推理和输出位置。
- 语义分割路线通过 `pipeline_points.semantic` 模块路径训练和推理。
- 迁移完成后不再保留旧的根目录 `semantic_dl/` 包。
- 不为未实现路线创建空代码模块。
- 历史路线背景被压缩为 `docs/designs/` 下的精简文件。

## 修订记录

- 2026-04-29：初版设计。用户确认：多路线概念并列、强清理、研究实验工作台、数据放在 `data/raw/PointCloudModel/`、非 DL 路线只保留文档、使用干净的新 CLI 路径且不兼容旧入口。
- 2026-04-29：将设计文档改为中文，便于用户审阅。
