import torch

from semantic_dl.model import PointNetSeg


def test_pointnet_seg_forward_shape():
    m = PointNetSeg(num_classes=4, d_feat=32)
    x = torch.randn(2, 512, 3)
    logits = m(x)
    assert logits.shape == (2, 512, 4)
