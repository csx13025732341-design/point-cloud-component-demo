from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from pipeline_points.semantic.dataset import sample_points
from pipeline_points.semantic.model import PointNetSeg
from pipeline_points.segmentation.domain import MethodPrediction
from pipeline_points.segmentation.ports import DatasetAdapter, MethodAdapter


class PointNetPPAdapter(MethodAdapter):
    method_name = "pointnetpp"

    def __init__(self, config: dict[str, Any]) -> None:
        self._config = config
        self._device = torch.device(config.get("device", "cpu"))
        self._d_feat = int(config.get("d_feat", 64))
        self._epochs = int(config.get("epochs", 4))
        self._batch_points = int(config.get("batch_points", 2048))
        self._seed = int(config.get("seed", 0))
        self._model: PointNetSeg | None = None

    def fit(self, dataset: DatasetAdapter) -> dict[str, Any]:
        schema = dataset.label_schema()
        split = dataset.splits()
        class_to_idx = schema.class_to_index
        train_items = split.train
        if not train_items:
            raise ValueError("train split is empty")

        torch.manual_seed(self._seed)
        rng = np.random.default_rng(self._seed)
        model = PointNetSeg(num_classes=len(schema.class_names), d_feat=self._d_feat).to(self._device)
        opt = torch.optim.Adam(model.parameters(), lr=float(self._config.get("lr", 1e-3)))
        steps_per_epoch = max(8, len(train_items) * 3)

        cache = {item.path: dataset.load_cloud(item) for item in train_items}
        for _ in range(self._epochs):
            model.train()
            for _ in range(steps_per_epoch):
                item = train_items[int(rng.integers(0, len(train_items)))]
                pts = sample_points(cache[item.path], self._batch_points, rng)
                cls = class_to_idx[item.semantic_label]
                y = np.full((pts.shape[0],), cls, dtype=np.int64)
                x_t = torch.from_numpy(pts).float().unsqueeze(0).to(self._device)
                y_t = torch.from_numpy(y).long().unsqueeze(0).to(self._device)
                opt.zero_grad()
                logits = model(x_t)
                loss = F.cross_entropy(logits.reshape(-1, len(schema.class_names)), y_t.reshape(-1))
                loss.backward()
                opt.step()

        self._model = model.eval()
        return {"trained": True, "epochs": self._epochs, "batch_points": self._batch_points}

    def predict(self, xyz: np.ndarray) -> MethodPrediction:
        if self._model is None:
            raise RuntimeError("pointnetpp adapter must be fitted or loaded first")
        pts = np.asarray(xyz, dtype=np.float32)
        if pts.shape[0] == 0:
            return MethodPrediction(
                labels=np.zeros((0,), dtype=np.int64),
                confidence=np.zeros((0, 3), dtype=np.float32),
                meta={"method": self.method_name},
            )
        with torch.no_grad():
            x_t = torch.from_numpy(pts).float().unsqueeze(0).to(self._device)
            probs = torch.softmax(self._model(x_t), dim=-1)[0].cpu().numpy()
        labels = probs.argmax(axis=1).astype(np.int64)
        return MethodPrediction(labels=labels, confidence=probs, meta={"method": self.method_name})

    def save(self, output_dir: Path) -> Path | None:
        if self._model is None:
            return None
        output_dir.mkdir(parents=True, exist_ok=True)
        ckpt = output_dir / "pointnetpp.pt"
        torch.save({"state_dict": self._model.state_dict(), "d_feat": self._d_feat}, ckpt)
        return ckpt

    def load(self, checkpoint: Path) -> None:
        payload = torch.load(checkpoint, map_location=self._device, weights_only=False)
        if not isinstance(payload, dict) or "state_dict" not in payload:
            raise ValueError("invalid checkpoint payload")
        d_feat = int(payload.get("d_feat", self._d_feat))
        model = PointNetSeg(num_classes=3, d_feat=d_feat).to(self._device)
        model.load_state_dict(payload["state_dict"])
        self._model = model.eval()

