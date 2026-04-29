import torch

from pipeline_points.semantic.model import PointNetSeg


def test_optimizer_step_cpu():
    m = PointNetSeg(num_classes=4, d_feat=32)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    x = torch.randn(2, 256, 3)
    y = torch.randint(0, 4, (2, 256))
    logits = m(x)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 4), y.reshape(-1)
    )
    loss.backward()
    opt.step()
    assert torch.isfinite(loss)
