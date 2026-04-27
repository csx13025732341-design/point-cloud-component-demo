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
