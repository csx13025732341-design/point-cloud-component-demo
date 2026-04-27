import numpy as np

from demo.axis_graph import build_axis_graph


def test_build_axis_graph_returns_nodes_and_edges():
    t = np.linspace(-100, 100, 800)
    pts = np.column_stack([t, np.zeros_like(t), np.zeros_like(t)])
    graph = build_axis_graph(pts, voxel_size=8.0)
    assert len(graph.nodes) > 0
    assert len(graph.edges) > 0
