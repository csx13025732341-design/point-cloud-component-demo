import numpy as np
import pytest

from pipeline_points.semantic.config import CLASS_UNKNOWN
from pipeline_points.semantic.mixed_batch import merge_two_clouds_with_boundary_unknown


def _cloud(offset: float = 0.0) -> np.ndarray:
    return np.array(
        [[offset, 0, 0], [offset + 1, 0, 0], [offset + 2, 0, 0]],
        dtype=np.float32,
    )


def test_boundary_unknown_nonzero():
    a = _cloud()
    b = _cloud(10)
    pts, lbl = merge_two_clouds_with_boundary_unknown(
        a,
        class_a=0,
        xyz_b=b,
        class_b=1,
        delta=1.5,
        max_points=64,
        seed=1,
    )
    assert pts.shape[0] == lbl.shape[0]
    assert (lbl == 3).any()
    assert (lbl == 0).any() and (lbl == 1).any()


def test_merge_accepts_float64_and_integer_cloud_inputs():
    a = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float64)
    b = np.array([[10, 0, 0], [11, 0, 0], [12, 0, 0]], dtype=np.int64)
    pts, lbl = merge_two_clouds_with_boundary_unknown(
        a,
        class_a=0,
        xyz_b=b,
        class_b=1,
        delta=0.5,
        max_points=4,
        seed=1,
    )
    assert pts.dtype == np.float32
    assert lbl.dtype == np.int64


@pytest.mark.parametrize(
    ("xyz_a", "xyz_b"),
    [
        (np.zeros((0, 3), dtype=np.float32), _cloud(10)),
        (_cloud(), np.zeros((0, 3), dtype=np.float32)),
    ],
)
def test_merge_rejects_empty_clouds(xyz_a, xyz_b):
    with pytest.raises(ValueError, match="empty"):
        merge_two_clouds_with_boundary_unknown(
            xyz_a,
            class_a=0,
            xyz_b=xyz_b,
            class_b=1,
            delta=0.5,
            max_points=4,
        )


@pytest.mark.parametrize(
    ("xyz_a", "xyz_b"),
    [
        (np.zeros((3, 2), dtype=np.float32), _cloud(10)),
        (_cloud(), np.zeros((3,), dtype=np.float32)),
    ],
)
def test_merge_rejects_invalid_cloud_shapes(xyz_a, xyz_b):
    with pytest.raises(ValueError, match=r"\(N, 3\)"):
        merge_two_clouds_with_boundary_unknown(
            xyz_a,
            class_a=0,
            xyz_b=xyz_b,
            class_b=1,
            delta=0.5,
            max_points=4,
        )


@pytest.mark.parametrize("delta", [0.0, -0.1])
def test_merge_rejects_non_positive_delta(delta):
    with pytest.raises(ValueError, match="delta"):
        merge_two_clouds_with_boundary_unknown(
            _cloud(),
            class_a=0,
            xyz_b=_cloud(10),
            class_b=1,
            delta=delta,
            max_points=4,
        )


@pytest.mark.parametrize("max_points", [0, 1])
def test_merge_rejects_too_few_max_points(max_points):
    with pytest.raises(ValueError, match="max_points"):
        merge_two_clouds_with_boundary_unknown(
            _cloud(),
            class_a=0,
            xyz_b=_cloud(10),
            class_b=1,
            delta=0.5,
            max_points=max_points,
        )


@pytest.mark.parametrize(
    ("class_a", "class_b"),
    [
        (-1, 1),
        (0, -1),
        (CLASS_UNKNOWN, 1),
        (0, CLASS_UNKNOWN),
        (CLASS_UNKNOWN + 1, 1),
        (0, CLASS_UNKNOWN + 1),
    ],
)
def test_merge_rejects_invalid_source_classes(class_a, class_b):
    with pytest.raises(ValueError, match="class"):
        merge_two_clouds_with_boundary_unknown(
            _cloud(),
            class_a=class_a,
            xyz_b=_cloud(10),
            class_b=class_b,
            delta=0.5,
            max_points=4,
        )


def test_merge_rejects_equal_classes():
    with pytest.raises(ValueError, match="distinct"):
        merge_two_clouds_with_boundary_unknown(
            _cloud(),
            class_a=1,
            xyz_b=_cloud(10),
            class_b=1,
            delta=0.5,
            max_points=4,
        )
