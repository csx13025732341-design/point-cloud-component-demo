import numpy as np

from pipeline_points.semantic.augment import augment_training_xyz


def test_augment_preserves_shape():
    x = np.random.randn(100, 3).astype(np.float32)
    y = augment_training_xyz(x, seed=0)
    assert y.shape == x.shape
    assert np.isfinite(y).all()
