import numpy as np

from demo.component_classifier import classify_features
from demo.geometry_features import compute_candidate_features


def test_classifies_long_stable_cylinder_as_pipe() -> None:
    t = np.linspace(0, 200, 500)
    a = np.linspace(0, 8 * np.pi, 500)
    points = np.column_stack([t, 8 * np.cos(a), 8 * np.sin(a)])

    result = classify_features(compute_candidate_features(points))

    assert result[0] == "pipe"
    assert result[1] > 0.4


def test_classifies_short_wide_disk_as_flange() -> None:
    a = np.linspace(0, 2 * np.pi, 500)
    r = np.linspace(18, 25, 500)
    z = np.linspace(-2, 2, 500)
    points = np.column_stack([r * np.cos(a), r * np.sin(a), z])

    result = classify_features(compute_candidate_features(points))

    assert result[0] == "flange"
    assert result[1] > 0.2


def test_elbow_like_points_have_nonzero_direction_change() -> None:
    t = np.linspace(0, np.pi / 2, 600)
    x = 100 * np.cos(t)
    y = 100 * np.sin(t)
    z = np.linspace(-5, 5, 600)
    points = np.column_stack([x, y, z])

    features = compute_candidate_features(points)

    assert features.direction_change > 0.1
