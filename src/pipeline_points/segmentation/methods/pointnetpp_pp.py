from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline_points.segmentation.domain import MethodPrediction
from pipeline_points.segmentation.methods.pointnetpp import _augment_cloud, _normalize_cloud
from pipeline_points.segmentation.ports import DatasetAdapter, MethodAdapter


class PointNetPPPointwiseAdapter(MethodAdapter):
    """PointNet 风格的『逐点语义分割』方法。

    任务定义：与“整云分类”不同，这里输出每个点的类别（flange/pipe/elbow）。
    监督来源：当前数据集只有单部件云（每片云只属于一个类别），所以用『合成
    混合云 + 自动逐点 GT』来构造训练样本：
      - 随机挑 1~3 片单部件云，分别归一化、平移到不同空间位置后拼接。
      - 拼接后每个点天然带着它来自哪个单部件 -> 即逐点真值类别。
      - 由此“没有逐点人工标注”也能训练出逐点分割模型。
    """

    method_name = "pointnetpp_pp"

    def __init__(self, config: dict[str, Any]) -> None:
        self._config = config
        self._device = torch.device(config.get("device", "cpu"))
        self._d_feat = int(config.get("d_feat", 64))
        self._epochs = int(config.get("epochs", 30))
        self._batch_points = int(config.get("batch_points", 2048))
        self._batch_size = max(1, int(config.get("batch_size", 6)))
        self._seed = int(config.get("seed", 0))
        self._parts_per_cloud = max(1, int(config.get("parts_per_cloud", 3)))
        self._steps_per_epoch = max(8, int(config.get("steps_per_epoch", 32)))
        self._chunk_points = int(config.get("chunk_points", 4096))
        self._model: _PointNetSeg | None = None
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

        model = _PointNetSeg(num_classes=num_classes, d_feat=self._d_feat).to(self._device)
        opt = torch.optim.Adam(model.parameters(), lr=float(self._config.get("lr", 1e-3)))

        # 把每片单部件云预先归一化（单位球），训练 / 推理用同一套坐标空间。
        # 关键：归一化后所有零件半径都是 1，拼接时通过偏移就可以模拟真实管道场景。
        bank: dict[int, list[np.ndarray]] = {idx: [] for idx in range(num_classes)}
        for item in train_items:
            xyz = _normalize_cloud(dataset.load_cloud(item))
            bank[class_to_idx[item.semantic_label]].append(xyz)

        non_empty_classes = [c for c, v in bank.items() if v]
        if not non_empty_classes:
            raise ValueError("all train clouds are empty after normalization")

        for _ in range(self._epochs):
            model.train()
            for _ in range(self._steps_per_epoch):
                xb = np.empty((self._batch_size, self._batch_points, 3), dtype=np.float32)
                yb = np.empty((self._batch_size, self._batch_points), dtype=np.int64)
                for i in range(self._batch_size):
                    mixed_xyz, mixed_lab = _synthesize_mixed_cloud(
                        bank=bank,
                        rng=rng,
                        n_points=self._batch_points,
                        parts_per_cloud=self._parts_per_cloud,
                        non_empty_classes=non_empty_classes,
                    )
                    # 同样对合成结果做保形增强（旋转/微缩放/抖动），让模型对姿态鲁棒。
                    xb[i] = _augment_cloud(mixed_xyz, rng)
                    yb[i] = mixed_lab

                x_t = torch.from_numpy(xb).to(self._device)
                y_t = torch.from_numpy(yb).to(self._device)

                opt.zero_grad()
                logits = model(x_t)  # (B, N, C)
                loss = F.cross_entropy(
                    logits.reshape(-1, num_classes), y_t.reshape(-1)
                )
                loss.backward()
                opt.step()

        self._model = model.eval()
        return {
            "trained": True,
            "epochs": self._epochs,
            "batch_points": self._batch_points,
            "batch_size": self._batch_size,
            "parts_per_cloud": self._parts_per_cloud,
            "head": "pointwise_segmentation",
        }

    def predict(self, xyz: np.ndarray) -> MethodPrediction:
        if self._model is None or self._num_classes is None:
            raise RuntimeError("pointnetpp_pp adapter must be fitted or loaded first")
        pts = np.asarray(xyz, dtype=np.float32)
        if pts.shape[0] == 0:
            return MethodPrediction(
                labels=np.zeros((0,), dtype=np.int64),
                confidence=np.zeros((0, self._num_classes), dtype=np.float32),
                meta={"method": self.method_name},
            )

        # 推理也要做和训练相同的归一化（单位球），否则尺度分布不一致会塌掉。
        pts_norm = _normalize_cloud(pts)
        # 大点云分块预测：保留逐点分辨率，避免一次性塞进显存或损失精度。
        labels = np.zeros((pts_norm.shape[0],), dtype=np.int64)
        probs = np.zeros((pts_norm.shape[0], self._num_classes), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, pts_norm.shape[0], self._chunk_points):
                end = min(start + self._chunk_points, pts_norm.shape[0])
                chunk = pts_norm[start:end]
                # 不足一块时直接喂给模型（PointNet 对点数不敏感）。
                x_t = torch.from_numpy(chunk).float().unsqueeze(0).to(self._device)
                logits = self._model(x_t)
                p = torch.softmax(logits, dim=-1)[0].cpu().numpy()
                probs[start:end] = p
                labels[start:end] = p.argmax(axis=1).astype(np.int64)

        # 统计预测的类别分布，方便在元数据里直接看出“主要预测了什么”。
        unique, counts = np.unique(labels, return_counts=True)
        class_distribution = {int(c): int(n) for c, n in zip(unique, counts)}
        return MethodPrediction(
            labels=labels,
            confidence=probs,
            meta={
                "method": self.method_name,
                "class_distribution": class_distribution,
            },
        )

    def save(self, output_dir: Path) -> Path | None:
        if self._model is None or self._num_classes is None:
            return None
        output_dir.mkdir(parents=True, exist_ok=True)
        ckpt = output_dir / "pointnetpp_pp.pt"
        torch.save(
            {
                "state_dict": self._model.state_dict(),
                "d_feat": self._d_feat,
                "num_classes": self._num_classes,
                "head": "pointwise_segmentation",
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
        model = _PointNetSeg(num_classes=num_classes, d_feat=d_feat).to(self._device)
        model.load_state_dict(payload["state_dict"])
        self._model = model.eval()
        self._num_classes = num_classes


def _synthesize_mixed_cloud(
    *,
    bank: dict[int, list[np.ndarray]],
    rng: np.random.Generator,
    n_points: int,
    parts_per_cloud: int,
    non_empty_classes: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """从单部件 bank 里抽 1~parts_per_cloud 片合成一个混合云，并给出逐点 GT。

    - 偏移策略：在一个随机方向上把多片云依次平移开，模拟“管道串联”的真实样貌。
    - 平移距离选 2.5（>2 即可保证两片单位球分离，避免几何上重叠在一起）。
    - 每片云都从原始 N 个点里采 n_points/parts 个，最后保证总点数恰好为 n_points。
    """
    actual_parts = int(rng.integers(1, parts_per_cloud + 1))
    # 至少一片云必含；其它从 non_empty_classes 任选（允许同类重复以增加多样性）。
    chosen_classes = [int(c) for c in rng.choice(non_empty_classes, size=actual_parts)]

    # 在一个随机单位向量方向上做线性串联，每片云中心间距 2.5。
    direction = rng.normal(size=3).astype(np.float32)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        direction = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        direction = direction / norm
    spacing = 2.5

    base_per_part = max(1, n_points // actual_parts)
    parts_xyz: list[np.ndarray] = []
    parts_lab: list[np.ndarray] = []
    for k, cls in enumerate(chosen_classes):
        candidates = bank[cls]
        cloud = candidates[int(rng.integers(0, len(candidates)))]
        idx = rng.choice(cloud.shape[0], size=base_per_part, replace=cloud.shape[0] < base_per_part)
        sampled = cloud[idx].astype(np.float32, copy=True)
        offset = direction * spacing * (k - (actual_parts - 1) / 2.0)
        sampled = sampled + offset
        parts_xyz.append(sampled)
        parts_lab.append(np.full((sampled.shape[0],), cls, dtype=np.int64))

    mixed_xyz = np.concatenate(parts_xyz, axis=0)
    mixed_lab = np.concatenate(parts_lab, axis=0)

    # 凑齐恰好 n_points：多则随机丢，少则随机补。
    if mixed_xyz.shape[0] > n_points:
        keep = rng.choice(mixed_xyz.shape[0], size=n_points, replace=False)
        mixed_xyz = mixed_xyz[keep]
        mixed_lab = mixed_lab[keep]
    elif mixed_xyz.shape[0] < n_points:
        extra = rng.choice(mixed_xyz.shape[0], size=n_points - mixed_xyz.shape[0], replace=True)
        mixed_xyz = np.concatenate([mixed_xyz, mixed_xyz[extra]], axis=0)
        mixed_lab = np.concatenate([mixed_lab, mixed_lab[extra]], axis=0)

    # 合成完成后再次归一化到单位球，保证训练输入空间分布稳定。
    mixed_xyz = _normalize_cloud(mixed_xyz)
    return mixed_xyz, mixed_lab


class _PointNetSeg(nn.Module):
    """PointNet 风格的逐点分割网络：本地特征 + 全局上下文 -> 逐点分类。

    设计要点：
      - 用 GroupNorm 而不是 BatchNorm（小数据集 + 多样合成 batch，不依赖 batch 维统计）。
      - 全局池化后把全局向量广播回每个点，与本地特征拼接，赋予“整体语境”。
      - 最终 1x1 卷积输出每个点的类别 logits。
    """

    def __init__(self, num_classes: int = 3, d_feat: int = 64) -> None:
        super().__init__()
        self.local_mlp = nn.Sequential(
            nn.Conv1d(3, d_feat, 1),
            nn.GroupNorm(8, d_feat),
            nn.ReLU(),
            nn.Conv1d(d_feat, d_feat * 2, 1),
            nn.GroupNorm(8, d_feat * 2),
            nn.ReLU(),
        )
        self.global_mlp = nn.Sequential(
            nn.Conv1d(d_feat * 2, d_feat * 4, 1),
            nn.GroupNorm(8, d_feat * 4),
            nn.ReLU(),
        )
        self.seg_head = nn.Sequential(
            nn.Conv1d(d_feat * 6, d_feat * 2, 1),
            nn.GroupNorm(8, d_feat * 2),
            nn.ReLU(),
            nn.Conv1d(d_feat * 2, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[2] != 3:
            raise ValueError("x must be shaped (B, N, 3)")
        if x.shape[1] == 0:
            raise ValueError("cannot segment an empty point dimension")
        n = x.shape[1]
        t = x.transpose(1, 2)              # (B, 3, N)
        local = self.local_mlp(t)          # (B, d_feat*2, N)
        glob = self.global_mlp(local)      # (B, d_feat*4, N)
        glob_vec = torch.max(glob, dim=2, keepdim=True).values  # (B, d_feat*4, 1)
        glob_vec = glob_vec.expand(-1, -1, n)                   # 广播回每个点
        feat = torch.cat([local, glob_vec], dim=1)              # (B, d_feat*6, N)
        logits = self.seg_head(feat)                            # (B, C, N)
        return logits.transpose(1, 2).contiguous()              # (B, N, C)
