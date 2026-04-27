import numpy as np

from demo.axis_graph import AxisGraph, AxisNode
from demo.topology_split import split_by_topology


def _make_graph(directions: list[np.ndarray], radii: list[float] | None = None) -> AxisGraph:
    if radii is None:
        radii = [1.0] * len(directions)

    nodes: list[AxisNode] = []
    for idx, direction in enumerate(directions):
        unit_dir = direction / np.linalg.norm(direction)
        nodes.append(
            AxisNode(
                idx=idx,
                center=np.array([float(idx), 0.0, 0.0], dtype=np.float64),
                direction=unit_dir.astype(np.float64),
                radius=float(radii[idx]),
            )
        )

    edges = [(i, i + 1) for i in range(len(nodes) - 1)]
    return AxisGraph(nodes=nodes, edges=edges)


def test_split_triggers_on_direction_change():
    straight = [np.array([1.0, 0.0, 0.0], dtype=np.float64)] * 30
    bend = [np.array([0.0, 1.0, 0.0], dtype=np.float64)] * 30
    graph = _make_graph(straight + bend)

    parts = split_by_topology(graph, direction_deg=30.0, radius_jump=10.0, min_len=5)

    assert len(parts) >= 2
    assert sorted(len(p) for p in parts)[-1] >= 25


def test_split_triggers_on_radius_jump():
    directions = [np.array([1.0, 0.0, 0.0], dtype=np.float64)] * 40
    radii = [1.0] * 20 + [2.0] * 20
    graph = _make_graph(directions, radii=radii)

    parts = split_by_topology(graph, direction_deg=180.0, radius_jump=1.4, min_len=5)

    assert len(parts) >= 2


def test_small_fragment_merges_back():
    directions = [np.array([1.0, 0.0, 0.0], dtype=np.float64)] * 8
    graph = _make_graph(directions)
    # create a tiny middle fragment of 1 node
    graph.edges = [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)]

    parts = split_by_topology(graph, direction_deg=180.0, radius_jump=10.0, min_len=3)
    merged_sizes = sorted(len(p) for p in parts)

    assert 1 not in merged_sizes
    assert sum(merged_sizes) == len(graph.nodes)
