from pathlib import Path

import numpy as np

from pipeline_points.segmentation.evaluation import SemanticSegmentationEvaluator
from pipeline_points.segmentation.methods.geometry import GeometryHeuristicAdapter
from pipeline_points.segmentation.registry import MethodRegistry


def test_registry_creates_registered_method():
    registry = MethodRegistry()
    registry.register("geometry", lambda cfg: GeometryHeuristicAdapter(cfg))
    method = registry.create("geometry", {})
    assert method.method_name == "geometry"


def test_geometry_adapter_returns_prediction_shape():
    method = GeometryHeuristicAdapter({})
    xyz = np.random.randn(128, 3).astype(np.float32)
    pred = method.predict(xyz)
    assert pred.labels.shape == (128,)
    assert pred.confidence is not None
    assert pred.confidence.shape == (128, 3)


def test_evaluator_metrics_are_bounded():
    evaluator = SemanticSegmentationEvaluator()
    y_true = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    y_pred = np.array([0, 1, 1, 1, 2, 0], dtype=np.int64)
    result = evaluator.evaluate(y_true, y_pred, ["flange", "pipe", "elbow"])
    assert 0.0 <= result.overall_acc <= 1.0
    assert 0.0 <= result.mean_class_acc <= 1.0
    assert 0.0 <= result.miou <= 1.0
    assert result.confusion_matrix.shape == (3, 3)

