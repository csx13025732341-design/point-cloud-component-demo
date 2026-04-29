import numpy as np

from pipeline_points.semantic.mixed_batch import merge_two_clouds_with_boundary_unknown


def test_boundary_unknown_nonzero():
    a = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float32)
    b = np.array([[10, 0, 0], [11, 0, 0], [12, 0, 0]], dtype=np.float32)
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
