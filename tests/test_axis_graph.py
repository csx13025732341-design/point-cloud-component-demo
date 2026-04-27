import numpy as np

from demo.axis_graph import build_axis_graph


def test_build_axis_graph_returns_nodes_and_edges():
    t = np.linspace(-100, 100, 800)
    pts = np.column_stack([t, np.zeros_like(t), np.zeros_like(t)])
    graph = build_axis_graph(pts, voxel_size=8.0)
    assert len(graph.nodes) > 0
    assert len(graph.edges) > 0

    # Principal directions should always be unit vectors.
    norms = np.array([np.linalg.norm(node.direction) for node in graph.nodes], dtype=np.float64)
    assert np.allclose(norms, 1.0, atol=1e-6)


def test_build_axis_graph_estimates_cylinder_radius_median():
    rng = np.random.default_rng(7)
    radius = 2.5
    n = 3000
    x = rng.uniform(-80.0, 80.0, size=n)
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n)
    y = radius * np.cos(theta)
    z = radius * np.sin(theta)
    pts = np.column_stack([x, y, z])

    graph = build_axis_graph(pts, voxel_size=4.0)
    node_radii = np.array([node.radius for node in graph.nodes], dtype=np.float64)
    median_radius = float(np.median(node_radii))

    assert np.isfinite(median_radius)
    assert abs(median_radius - radius) < 0.4


def test_build_axis_graph_keeps_distant_line_groups_disconnected():
    t = np.linspace(-40.0, 40.0, 700)
    line_a = np.column_stack([t, np.zeros_like(t), np.zeros_like(t)])
    line_b = np.column_stack([t, np.full_like(t, 200.0), np.zeros_like(t)])
    pts = np.vstack([line_a, line_b])

    graph = build_axis_graph(pts, voxel_size=4.0)

    adjacency: dict[int, set[int]] = {i: set() for i in range(len(graph.nodes))}
    for i, j in graph.edges:
        adjacency[i].add(j)
        adjacency[j].add(i)

    visited: set[int] = set()
    component_count = 0
    for start in range(len(graph.nodes)):
        if start in visited:
            continue
        component_count += 1
        stack = [start]
        visited.add(start)
        while stack:
            current = stack.pop()
            for nxt in adjacency[current]:
                if nxt in visited:
                    continue
                visited.add(nxt)
                stack.append(nxt)

    assert component_count >= 2
