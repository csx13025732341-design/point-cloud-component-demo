import torch
import pytest

from pipeline_points.semantic.model import PointNetSeg


def test_pointnet_seg_forward_shape():
    m = PointNetSeg(num_classes=4, d_feat=32)
    x = torch.randn(2, 512, 3)
    logits = m(x)
    assert logits.shape == (2, 512, 4)


@pytest.mark.parametrize("shape", [(2, 512), (2, 512, 2), (2, 512, 3, 1)])
def test_pointnet_seg_rejects_invalid_input_shape(shape):
    m = PointNetSeg(num_classes=4, d_feat=32)
    with pytest.raises(ValueError, match=r"\(B, N, 3\)"):
        m(torch.randn(*shape))


def test_pointnet_seg_rejects_empty_point_dimension():
    m = PointNetSeg(num_classes=4, d_feat=32)
    with pytest.raises(ValueError, match="empty"):
        m(torch.randn(2, 0, 3))
