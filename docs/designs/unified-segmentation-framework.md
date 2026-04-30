# 点云语义分割统一框架

本文档解释统一接口、统一测评、统一导出的框架结构，重点保证解耦、可扩展和开闭原则（OCP）。

## 框架图

```mermaid
flowchart LR
    cli["run.py (统一入口)"] --> config["UnifiedExperimentConfig"]
    cli --> registry["MethodRegistry (Factory + Registry)"]
    config --> dataset["YamlDatasetAdapter (DatasetPort)"]
    registry --> method["MethodAdapter (Strategy)"]
    dataset --> pipeline["SegmentationPipeline (Template Method)"]
    method --> pipeline
    pipeline --> evaluator["SemanticSegmentationEvaluator"]
    pipeline --> exporter["UnifiedSegmentationExporter"]
    exporter --> outputs["统一输出目录"]
```

## 类图

```mermaid
classDiagram
    class DatasetAdapter {
      <<interface>>
      +label_schema()
      +splits()
      +load_cloud()
    }
    class MethodAdapter {
      <<interface>>
      +fit(dataset)
      +predict(xyz)
      +save(output_dir)
      +load(checkpoint)
    }
    class Evaluator {
      <<interface>>
      +evaluate(y_true, y_pred, class_names)
    }
    class Exporter {
      <<interface>>
      +export_case(...)
      +export_metrics(...)
    }
    class YamlDatasetAdapter
    class GeometryHeuristicAdapter
    class PointNetPPAdapter
    class SemanticSegmentationEvaluator
    class UnifiedSegmentationExporter
    class SegmentationPipeline
    class MethodRegistry

    DatasetAdapter <|.. YamlDatasetAdapter
    MethodAdapter <|.. GeometryHeuristicAdapter
    MethodAdapter <|.. PointNetPPAdapter
    Evaluator <|.. SemanticSegmentationEvaluator
    Exporter <|.. UnifiedSegmentationExporter
    SegmentationPipeline --> DatasetAdapter
    SegmentationPipeline --> MethodAdapter
    SegmentationPipeline --> Evaluator
    SegmentationPipeline --> Exporter
    MethodRegistry --> MethodAdapter
```

## 运行逻辑

1. 命令入口 `pipeline_points.segmentation.run` 读取统一实验配置。
2. `MethodRegistry` 根据 `--method` 创建方法适配器（几何法 / PointNet++）。
3. `SegmentationPipeline` 固定执行骨架：`fit(可选) -> val推理 -> 统一评测 -> 统一导出`。
4. 每个方法仅负责算法本身，输入输出由 `MethodAdapter` 契约约束。
5. 评测统一由 `SemanticSegmentationEvaluator` 计算 `overall_acc`、`mean_class_acc`、`mIoU`、每类 IoU/Acc。
6. 导出统一由 `UnifiedSegmentationExporter` 写入同结构目录，便于横向比较与复现实验。

## 注释与扩展点约定

- 接口注释优先说明“职责边界”，不描述显而易见语法细节。
- 关键流程注释优先写“为什么这么做”，例如几何法无训练权重。
- 扩展新方法时只需：
  1) 新增 `MethodAdapter` 实现；
  2) 在 `MethodRegistry` 注册；
  3) 不修改 `SegmentationPipeline` 主流程。

这就是开闭原则在本框架中的落地方式。

