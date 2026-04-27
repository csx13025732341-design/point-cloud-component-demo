import numpy as np

from demo.component_classifier import classify_features
from demo.geometry_features import compute_candidate_features
from demo.models import CandidateFeatures


def test_classifies_long_stable_cylinder_as_pipe() -> None:
    t = np.linspace(0, 200, 500)
    a = np.linspace(0, 8 * np.pi, 500)
    points = np.column_stack([t, 8 * np.cos(a), 8 * np.sin(a)])

    result = classify_features(compute_candidate_features(points))

    assert result[0] == "pipe"
    assert result[1] > 0.4


def test_classifies_short_wide_disk_as_flange() -> None:
    rng = np.random.default_rng(7)
    a = rng.uniform(0.0, 2 * np.pi, size=1200)
    r = rng.uniform(18.0, 25.0, size=1200)
    z = rng.uniform(-2.0, 2.0, size=1200)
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


def test_straight_noisy_cylinder_has_lower_direction_change_than_elbow() -> None:
    rng = np.random.default_rng(11)
    t = np.linspace(-120, 120, 1200)
    a = rng.uniform(0.0, 2 * np.pi, size=t.size)
    radius = 12.0 + rng.normal(0.0, 0.5, size=t.size)
    straight_points = np.column_stack([t, radius * np.cos(a), radius * np.sin(a)])
    straight_points += rng.normal(0.0, 0.3, size=straight_points.shape)

    elbow_t = np.linspace(0, np.pi / 2, 1200)
    elbow_points = np.column_stack(
        [
            120 * np.cos(elbow_t),
            120 * np.sin(elbow_t),
            rng.normal(0.0, 2.0, size=elbow_t.size),
        ]
    )

    straight_features = compute_candidate_features(straight_points)
    elbow_features = compute_candidate_features(elbow_points)

    assert straight_features.direction_change < 0.08
    assert straight_features.direction_change < elbow_features.direction_change


def test_scaled_geometry_keeps_plausible_classification_signal() -> None:
    t = np.linspace(-80, 80, 900)
    a = np.linspace(0, 10 * np.pi, 900)
    base_points = np.column_stack([t, 6 * np.cos(a), 6 * np.sin(a)])
    scaled_points = base_points * 1e-4

    base_result = classify_features(compute_candidate_features(base_points))
    scaled_result = classify_features(compute_candidate_features(scaled_points))

    assert base_result[2]["pipe"] > base_result[2]["flange"]
    assert scaled_result[2]["pipe"] > scaled_result[2]["flange"]
    assert base_result[0] in {"pipe", "elbow"}
    assert scaled_result[0] in {"pipe", "elbow"}


def test_ambiguous_component_can_fall_back_to_unknown() -> None:
    rng = np.random.default_rng(123)
    points = rng.normal(0.0, 1.0, size=(300, 3))

    ctype, conf, scores = classify_features(compute_candidate_features(points))

    assert ctype in {"unknown", "pipe", "flange", "elbow"}
    assert 0.0 <= conf <= 1.0
    assert all(0.0 <= value <= 1.0 for value in scores.values())
    assert ctype == "unknown"


def test_pipe_like_segment_not_downgraded_to_unknown() -> None:
    features = CandidateFeatures(
        point_count=400,
        bbox_min=np.array([0.0, 0.0, 0.0]),
        bbox_max=np.array([1.0, 1.0, 1.0]),
        centroid=np.array([0.5, 0.5, 0.5]),
        eigenvalues=np.array([1.0, 0.4, 0.1]),
        eigenvectors=np.eye(3),
        length=150.0,
        width=100.0,
        height=35.0,
        elongation=1.5,
        flatness=2.6,
        compactness=0.4,
        radius_mean=12.0,
        radius_std=4.2,
        direction_change=0.04,
    )

    label, conf, _ = classify_features(features)

    assert label in {"pipe", "elbow"}
    assert conf > 0.15
