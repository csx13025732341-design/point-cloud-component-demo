import numpy as np

from demo.instance_refiner import refine_instances


def test_merges_tiny_fragment_into_nearest_large_component() -> None:
    large = np.array([[float(i), 0.0, 0.0] for i in range(20)], dtype=float)
    tiny = np.array([[20.2, 0.0, 0.0], [20.4, 0.1, 0.0], [20.3, -0.1, 0.0]], dtype=float)
    points = np.vstack([large, tiny])

    candidates = [np.arange(0, len(large), dtype=np.int64), np.arange(len(large), len(points), dtype=np.int64)]
    refined = refine_instances(points, candidates, min_points=10)

    assert len(refined) == 1
    assert set(refined[0].tolist()) == set(range(len(points)))


def test_keeps_two_far_components_separate() -> None:
    first = np.array([[float(i), 0.0, 0.0] for i in range(15)], dtype=float)
    second = np.array([[float(i), 0.0, 0.0] for i in range(15)], dtype=float)
    second[:, 0] += 200.0
    points = np.vstack([first, second])

    candidates = [np.arange(0, len(first), dtype=np.int64), np.arange(len(first), len(points), dtype=np.int64)]
    refined = refine_instances(points, candidates, min_points=10)

    assert len(refined) == 2
    refined_sets = {frozenset(indices.tolist()) for indices in refined}
    assert refined_sets == {
        frozenset(range(0, len(first))),
        frozenset(range(len(first), len(points))),
    }


def test_does_not_merge_far_tiny_fragment_into_distant_component() -> None:
    large = np.array([[float(i), 0.0, 0.0] for i in range(18)], dtype=float)
    tiny_far = np.array([[200.0, 0.0, 0.0], [200.3, 0.2, 0.0], [199.9, -0.2, 0.0]], dtype=float)
    points = np.vstack([large, tiny_far])

    candidates = [np.arange(0, len(large), dtype=np.int64), np.arange(len(large), len(points), dtype=np.int64)]
    refined = refine_instances(points, candidates, min_points=10)

    assert len(refined) == 2
    refined_sets = {frozenset(indices.tolist()) for indices in refined}
    assert refined_sets == {
        frozenset(range(0, len(large))),
        frozenset(range(len(large), len(points))),
    }


def test_does_not_merge_perpendicular_stub_even_when_close() -> None:
    """Nearby perpendicular attachment should stay separate from axial pipe."""
    large = np.array([[float(i), 0.0, 0.0] for i in range(20)], dtype=float)
    stub = np.array([[19.8, 2.5, 0.0], [19.9, 3.5, 0.0], [20.1, 4.5, 0.0]], dtype=float)
    points = np.vstack([large, stub])

    candidates = [np.arange(0, len(large), dtype=np.int64), np.arange(len(large), len(points), dtype=np.int64)]
    refined = refine_instances(points, candidates, min_points=10)

    assert len(refined) == 2
    refined_sets = {frozenset(indices.tolist()) for indices in refined}
    assert refined_sets == {
        frozenset(range(0, len(large))),
        frozenset(range(len(large), len(points))),
    }


def test_does_not_split_single_continuous_elongated_structure() -> None:
    elongated = np.array([[float(i), 0.0, 0.0] for i in range(240)], dtype=float)
    points = elongated
    candidates = [np.arange(0, len(points), dtype=np.int64)]

    refined = refine_instances(points, candidates, min_points=40)

    assert len(refined) == 1
    assert set(refined[0].tolist()) == set(range(len(points)))


def test_splits_oversized_candidate_with_other_candidates_present() -> None:
    left = np.array([[float(i), 0.0, 0.0] for i in range(120)], dtype=float)
    right = np.array([[float(i), 0.0, 0.0] for i in range(120, 240)], dtype=float)
    right[:, 0] += 300.0
    small = np.array([[700.0 + float(i), 0.0, 0.0] for i in range(50)], dtype=float)
    points = np.vstack([left, right, small])

    oversized = np.arange(0, len(left) + len(right), dtype=np.int64)
    non_oversized = np.arange(len(left) + len(right), len(points), dtype=np.int64)
    refined = refine_instances(points, [oversized, non_oversized], min_points=40)

    assert len(refined) == 3
    refined_sets = {frozenset(indices.tolist()) for indices in refined}
    assert refined_sets == {
        frozenset(range(0, len(left))),
        frozenset(range(len(left), len(left) + len(right))),
        frozenset(range(len(left) + len(right), len(points))),
    }
