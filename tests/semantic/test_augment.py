import numpy as np

from pipeline_points.semantic.augment import augment_training_xyz


def test_augment_preserves_shape():
    x = np.random.randn(100, 3).astype(np.float32)
    y = augment_training_xyz(x, seed=0)
    assert y.shape == x.shape
    assert y.dtype == np.float32
    assert np.isfinite(y).all()


def test_augment_preserves_empty_cloud():
    x = np.zeros((0, 3), dtype=np.float64)
    y = augment_training_xyz(x, seed=0)
    assert y.shape == (0, 3)
    assert y.dtype == np.float32


def test_augment_handles_small_point_counts():
    x = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.int64)
    y = augment_training_xyz(x, seed=0)
    assert y.shape == (2, 3)
    assert y.dtype == np.float32
    assert np.isfinite(y).all()
