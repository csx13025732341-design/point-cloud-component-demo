# 深度学习语义分割路线

这是当前唯一可运行路线。目标是对管道点云做逐点语义分类，类别固定为 `pipe`、`flange`、`elbow`、`unknown`。

## 流程概览

1. 从 `configs/experiments/semantic_pointnet_baseline.yaml` 读取实验参数，并加载 `configs/datasets/pipeline_semantic.yaml` 中的文件列表、类别和颜色。
2. 训练时使用单类 PLY 文件级标签，从点云中采样固定数量的点。
3. 使用混合边界 batch 构造一部分 `unknown` 训练信号，避免模型把所有点强行分到三类组件。
4. 轻量 PointNet 风格模型输出 `(B, N, 4)` logits。
5. 推理时用三维滑窗覆盖大点云，对同一点的 softmax 概率做平均融合。
6. 导出 `colored_semantic.ply`、`labels.npy` 和 `meta.json`，用于 CloudCompare 或脚本检查。

## 当前边界

本路线适合小样本、离线实验和可视化验证。它只输出语义标签，不做实例分割，不生成稳定组件 ID，也不做 CAD/BIM 重建。
