from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from pipeline_points.segmentation.domain import MethodPrediction
from pipeline_points.segmentation.ports import DatasetAdapter, MethodAdapter


class GeometryHeuristicAdapter(MethodAdapter):
    """基于整体几何特征的『整云分类』规则方法。

    任务定义：当前数据集的标签是“整云一个类别”（flange / pipe / elbow），
    所以这里不再做逐点硬切分，而是先用全局几何特征判定整云属于哪一类，
    再把同一个类别复制给该云的每个点。这样：
      - 输入是“纯法兰”→ 输出整云全是法兰色（红）。
      - 输入是“纯直管”→ 输出整云全是直管色（蓝）。
      - 输入是“纯弯头”→ 输出整云全是弯头色（绿）。
    """

    method_name = "geometry"

    def __init__(self, config: dict[str, Any]) -> None:
        self._config = config

    def fit(self, dataset: DatasetAdapter) -> dict[str, Any]:
        # 几何法是规则驱动的整云分类器，没有可训练参数。
        return {"trained": False, "rule": "whole_cloud_pca_shape"}

    def predict(self, xyz: np.ndarray) -> MethodPrediction:
        pts = np.asarray(xyz, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError("xyz must be shaped (N, 3)")
        if pts.shape[0] == 0:
            return MethodPrediction(
                labels=np.zeros((0,), dtype=np.int64),
                confidence=np.zeros((0, 3), dtype=np.float32),
                meta={"method": self.method_name},
            )

        cls_idx, scores, features = self._classify_cloud(pts)

        # 把整云类别复制给每个点；可视化时整片云会是同一颜色。
        labels = np.full((pts.shape[0],), cls_idx, dtype=np.int64)
        # 输出一份逐点的“伪置信度”，每行就是整云的分类得分，
        # 这样保持与 MethodPrediction 的契约一致，方便后续如果要换成逐点模型。
        conf = np.tile(scores.astype(np.float32), (pts.shape[0], 1))
        meta = {
            "method": self.method_name,
            "cloud_class_idx": int(cls_idx),
            "cloud_class_scores": scores.tolist(),
            "shape_features": features,
        }
        return MethodPrediction(labels=labels, confidence=conf, meta=meta)

    def save(self, output_dir: Path) -> Path | None:
        return None

    def load(self, checkpoint: Path) -> None:
        return None

    # 下面是“整云分类”的核心实现：用 PCA 主轴比例 + 体形比例做判定。
    # 直管 (pipe)  ：高度细长，主轴方向唯一突出 -> 线性度 L 大。
    # 法兰 (flange)：盘状，两个主方向尺寸接近，第三方向被压扁 -> 平面度 P 大。
    # 弯头 (elbow) ：仍然细长但有明显弯曲 -> L 较大但不是极端，主轴方向比例介于直管和法兰之间。
    # 注意：类别索引顺序与 segmentation/config.py::DEFAULT_LABELS 保持一致：
    #   0 = flange, 1 = pipe, 2 = elbow
    def _classify_cloud(
        self, pts: np.ndarray
    ) -> tuple[int, np.ndarray, dict[str, float]]:
        center = pts.mean(axis=0, keepdims=True)
        centered = pts - center

        # PCA：用协方差矩阵的特征值反映三个主方向上的尺度分布。
        cov = np.cov(centered.T)
        eigvals = np.linalg.eigvalsh(cov)  # 升序
        eigvals = np.clip(eigvals[::-1], a_min=1e-12, a_max=None)  # 降序、避免除 0
        l1, l2, l3 = float(eigvals[0]), float(eigvals[1]), float(eigvals[2])

        linearity = (l1 - l2) / l1            # 越大 -> 越像“一根线”，对应直管
        planarity = (l2 - l3) / l1            # 越大 -> 越像“一张盘”，对应法兰
        sphericity = l3 / l1                  # 越大 -> 越像“一团球”，弯头比直管略大

        # 包围盒比例：把点云按主轴投影后看跨度比例，防止极端噪声让 PCA 失真。
        # 这里直接用 axis-aligned bbox 的简化版即可，保留可解释性。
        spans = pts.max(axis=0) - pts.min(axis=0)
        spans = np.clip(spans, a_min=1e-9, a_max=None)
        s_sorted = np.sort(spans)[::-1]       # 长 / 中 / 短
        elong = float(s_sorted[0] / s_sorted[1])      # 主跨度 / 次跨度
        flat = float(s_sorted[1] / s_sorted[2])       # 次跨度 / 短跨度

        # 简单可解释打分：每个类别给一个 [0,1] 的分数，最高者胜出。
        # 这里的权重是常识性设定，不依赖训练集统计，可以保证“纯单部件 -> 单色”这个直觉成立。
        flange_score = 0.7 * planarity + 0.3 * (1.0 / max(elong, 1.0))
        pipe_score = 0.7 * linearity + 0.3 * (elong / (elong + flat))
        # 弯头：既要有一定线性度（细长），又不能太“纯线性”（要有弯曲带来的厚度）。
        elbow_score = 0.5 * linearity * (1.0 - linearity) * 4.0 + 0.5 * sphericity

        scores = np.array([flange_score, pipe_score, elbow_score], dtype=np.float32)
        # 归一化成概率形式，便于后续 MethodPrediction.confidence 字段使用。
        scores = np.clip(scores, a_min=0.0, a_max=None)
        if scores.sum() <= 0:
            scores = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        scores = scores / scores.sum()

        cls_idx = int(np.argmax(scores))
        features = {
            "linearity": float(linearity),
            "planarity": float(planarity),
            "sphericity": float(sphericity),
            "elong_ratio": elong,
            "flat_ratio": flat,
            "eigvals_desc": [l1, l2, l3],
        }
        return cls_idx, scores, features
