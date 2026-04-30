from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline_points.semantic.dataset import sample_points
from pipeline_points.segmentation.domain import MethodPrediction
from pipeline_points.segmentation.ports import DatasetAdapter, MethodAdapter


class PointNetPPAdapter(MethodAdapter):
    """PointNet++ 简化版『整云分类』方法。

    任务定义：当前数据集每个云只有一个语义标签（整云=flange/pipe/elbow），
    所以这里把模型训练成“整云分类器”而不是“逐点分类器”：
      - 训练：每个 batch 输入一片云的若干采样点，监督信号是整云的类别。
      - 推理：对整云算一个全局向量 -> 一个类别 -> 把该类别复制给每个点。
    这样可视化里同一片云会是单一颜色，且颜色对应该云的整体语义类别。
    """

    method_name = "pointnetpp"

    def __init__(self, config: dict[str, Any]) -> None:
        self._config = config
        self._device = torch.device(config.get("device", "cpu"))
        self._d_feat = int(config.get("d_feat", 64))
        self._epochs = int(config.get("epochs", 8))
        self._batch_points = int(config.get("batch_points", 2048))
        self._seed = int(config.get("seed", 0))
        self._model: _PointNetCls | None = None
        self._num_classes: int | None = None

    def fit(self, dataset: DatasetAdapter) -> dict[str, Any]:
        schema = dataset.label_schema()
        split = dataset.splits()
        class_to_idx = schema.class_to_index
        train_items = split.train
        if not train_items:
            raise ValueError("train split is empty")

        torch.manual_seed(self._seed)
        rng = np.random.default_rng(self._seed)
        num_classes = len(schema.class_names)
        self._num_classes = num_classes
        model = _PointNetCls(num_classes=num_classes, d_feat=self._d_feat).to(self._device)
        opt = torch.optim.Adam(
            model.parameters(),
            lr=float(self._config.get("lr", 1e-3)),
        )
        steps_per_epoch = max(8, len(train_items) * 3)

        # 一次性把训练数据加载到内存，并归一化到单位球。
        # 归一化必须在“训练阶段”和“推理阶段”都做（见 predict），保证分布一致。
        cache = {
            item.path: _normalize_cloud(dataset.load_cloud(item))
            for item in train_items
        }
        # 关键经验值：BatchNorm + batch_size=1 在 eval 时统计会严重漂移，
        # 导致训练时收敛、推理时全部塌成一类。这里强制每个 step 用多片云组成 batch。
        batch_size = max(2, min(len(train_items), int(self._config.get("batch_size", 4))))
        for _ in range(self._epochs):
            model.train()
            for _ in range(steps_per_epoch):
                indices = rng.integers(0, len(train_items), size=batch_size)
                xb = np.empty((batch_size, self._batch_points, 3), dtype=np.float32)
                yb = np.empty((batch_size,), dtype=np.int64)
                for i, k in enumerate(indices):
                    item = train_items[int(k)]
                    pts = sample_points(cache[item.path], self._batch_points, rng)
                    # 训练增强：保形扰动（旋转/缩放/抖动），让模型对姿态和尺寸鲁棒。
                    xb[i] = _augment_cloud(pts, rng)
                    yb[i] = class_to_idx[item.semantic_label]

                # 关键改动：监督目标是“整云一个类别”，每个 batch 内多片云同时进 BN。
                x_t = torch.from_numpy(xb).to(self._device)
                y_t = torch.from_numpy(yb).to(self._device)

                opt.zero_grad()
                logits = model(x_t)  # 形状 (B, num_classes)
                loss = F.cross_entropy(logits, y_t)
                loss.backward()
                opt.step()

        self._model = model.eval()
        return {
            "trained": True,
            "epochs": self._epochs,
            "batch_points": self._batch_points,
            "head": "whole_cloud_classification",
        }

    def predict(self, xyz: np.ndarray) -> MethodPrediction:
        if self._model is None or self._num_classes is None:
            raise RuntimeError("pointnetpp adapter must be fitted or loaded first")
        pts = np.asarray(xyz, dtype=np.float32)
        if pts.shape[0] == 0:
            return MethodPrediction(
                labels=np.zeros((0,), dtype=np.int64),
                confidence=np.zeros((0, self._num_classes), dtype=np.float32),
                meta={"method": self.method_name},
            )

        # 推理阶段也必须做和训练相同的归一化（单位球），否则尺度分布不一致会导致塌陷。
        pts_norm = _normalize_cloud(pts)
        # 推理时如果点数过多，先降采样，避免显存/速度问题；预测的是“整云一类”，
        # 所以采样不会改变语义结论，只影响运算量。
        rng = np.random.default_rng(self._seed)
        sample_n = min(self._batch_points * 4, pts_norm.shape[0])
        idx = rng.choice(pts_norm.shape[0], size=sample_n, replace=False)
        pts_sampled = pts_norm[idx]

        with torch.no_grad():
            x_t = torch.from_numpy(pts_sampled).float().unsqueeze(0).to(self._device)
            logits = self._model(x_t)
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

        cls_idx = int(np.argmax(probs))
        # 把整云预测类别复制给每个点；可视化时整云会是同一颜色。
        labels = np.full((pts.shape[0],), cls_idx, dtype=np.int64)
        conf = np.tile(probs.astype(np.float32), (pts.shape[0], 1))
        return MethodPrediction(
            labels=labels,
            confidence=conf,
            meta={
                "method": self.method_name,
                "cloud_class_idx": cls_idx,
                "cloud_class_probs": probs.tolist(),
            },
        )

    def save(self, output_dir: Path) -> Path | None:
        if self._model is None or self._num_classes is None:
            return None
        output_dir.mkdir(parents=True, exist_ok=True)
        ckpt = output_dir / "pointnetpp.pt"
        torch.save(
            {
                "state_dict": self._model.state_dict(),
                "d_feat": self._d_feat,
                "num_classes": self._num_classes,
                "head": "whole_cloud_classification",
            },
            ckpt,
        )
        return ckpt

    def load(self, checkpoint: Path) -> None:
        payload = torch.load(checkpoint, map_location=self._device, weights_only=False)
        if not isinstance(payload, dict) or "state_dict" not in payload:
            raise ValueError("invalid checkpoint payload")
        d_feat = int(payload.get("d_feat", self._d_feat))
        num_classes = int(payload.get("num_classes", 3))
        model = _PointNetCls(num_classes=num_classes, d_feat=d_feat).to(self._device)
        model.load_state_dict(payload["state_dict"])
        self._model = model.eval()
        self._num_classes = num_classes


def _normalize_cloud(pts: np.ndarray) -> np.ndarray:
    """把点云平移到原点 + 缩放到单位球。

    这一步是 PointNet 系列的标准前处理：让模型只看“形状”不看“绝对尺寸/位置”。
    没有归一化时，不同零件的坐标量级差异会让特征和损失被尺度主导，模型很难学出形状判别。
    """
    p = pts.astype(np.float32, copy=True)
    p -= p.mean(axis=0, keepdims=True)
    radii = np.linalg.norm(p, axis=1)
    scale = float(radii.max())
    if scale > 1e-9:
        p /= scale
    return p


def _augment_cloud(pts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """在已经归一化的点云上做“保形”增强（不改变类别）。

    设计原则（小数据集很关键）：
      - 不做随机轴翻转，避免破坏 flange/pipe/elbow 的关键比例和拓扑。
      - 仅做：绕 Z 轴随机旋转 + 极小尺度抖动 + 极弱高斯噪声。
      - 这些扰动保持“线性度/平面度/弯曲度”这些判别特征。
    """
    p = pts.astype(np.float32, copy=True)

    scale = float(rng.uniform(0.97, 1.03))
    p *= scale

    theta = float(rng.uniform(0.0, 2.0 * np.pi))
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    p = p @ rot.T

    jitter = rng.normal(0.0, 0.002, size=p.shape).astype(np.float32)
    p = p + jitter
    return p


class _PointNetCls(nn.Module):
    """PointNet 风格的『整云分类器』：逐点共享 MLP -> 全局最大池化 -> 分类头。

    这里的设计动机：
      - 我们要的是“整片点云属于哪一类”，所以最后一定要做全局池化把 N 个点
        汇总成一个全局向量，再走分类头。
      - 全局最大池化对点的顺序、采样数量都鲁棒，是 PointNet 系列的核心组件。
      - 分类头有意做得很小（两层 MLP），避免在小数据集上过拟合。
    """

    def __init__(self, num_classes: int = 3, d_feat: int = 64) -> None:
        super().__init__()
        # 重要决策：当前训练数据极小（每类约 3 片云），BatchNorm 的滑动统计在
        # eval 时会严重漂移，会让模型“训练像在学，推理全塌一类”。
        # 这里用 GroupNorm，它不依赖 batch 维统计，对小数据/小 batch 友好。
        self.point_mlp = nn.Sequential(
            nn.Conv1d(3, d_feat, 1),
            nn.GroupNorm(num_groups=8, num_channels=d_feat),
            nn.ReLU(),
            nn.Conv1d(d_feat, d_feat * 2, 1),
            nn.GroupNorm(num_groups=8, num_channels=d_feat * 2),
            nn.ReLU(),
            nn.Conv1d(d_feat * 2, d_feat * 4, 1),
            nn.GroupNorm(num_groups=8, num_channels=d_feat * 4),
            nn.ReLU(),
        )
        # 同样原因：小数据集去掉 dropout，避免欠拟合。
        self.cls_head = nn.Sequential(
            nn.Linear(d_feat * 4, d_feat * 2),
            nn.ReLU(),
            nn.Linear(d_feat * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[2] != 3:
            raise ValueError("x must be shaped (B, N, 3)")
        if x.shape[1] == 0:
            raise ValueError("cannot classify an empty point dimension")
        # (B, N, 3) -> (B, 3, N) 以便用 Conv1d 对每个点共享权重做特征映射。
        t = x.transpose(1, 2)
        feat = self.point_mlp(t)            # (B, d_feat*4, N)
        glob = torch.max(feat, dim=2).values  # (B, d_feat*4)：全局最大池化
        return self.cls_head(glob)
