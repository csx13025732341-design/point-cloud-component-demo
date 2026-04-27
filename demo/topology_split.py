from __future__ import annotations

from collections import deque

import numpy as np


def _build_adjacency(node_count: int, edges: list[tuple[int, int]]) -> list[set[int]]:
    adjacency = [set() for _ in range(node_count)]
    for a, b in edges:
        adjacency[a].add(b)
        adjacency[b].add(a)
    return adjacency


def _should_cut_direction(dir_a: np.ndarray, dir_b: np.ndarray, threshold_deg: float) -> bool:
    if threshold_deg <= 0:
        return True
    dot = float(np.clip(np.abs(np.dot(dir_a, dir_b)), -1.0, 1.0))
    angle = float(np.degrees(np.arccos(dot)))
    return angle > threshold_deg


def _should_cut_radius(radius_a: float, radius_b: float, ratio_threshold: float) -> bool:
    if ratio_threshold <= 1.0:
        return True
    floor = 1e-9
    ratio = max(radius_a, radius_b) / max(min(radius_a, radius_b), floor)
    return ratio > ratio_threshold


def _extract_components(node_count: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    adjacency = _build_adjacency(node_count, edges)
    components: list[list[int]] = []
    visited = [False] * node_count

    for start in range(node_count):
        if visited[start]:
            continue
        queue: deque[int] = deque([start])
        visited[start] = True
        members: list[int] = []
        while queue:
            node = queue.popleft()
            members.append(node)
            for nxt in adjacency[node]:
                if visited[nxt]:
                    continue
                visited[nxt] = True
                queue.append(nxt)
        components.append(sorted(members))
    return components


def split_by_topology(axis_graph, direction_deg=30.0, radius_jump=1.4, min_len=20):
    node_count = len(axis_graph.nodes)
    if node_count == 0:
        return []
    if node_count == 1:
        return [[0]]

    base_adjacency = _build_adjacency(node_count, axis_graph.edges)
    degrees = [len(neighbors) for neighbors in base_adjacency]

    kept_edges: list[tuple[int, int]] = []
    for a, b in axis_graph.edges:
        node_a = axis_graph.nodes[a]
        node_b = axis_graph.nodes[b]

        # Use true branch points as topology split signals; simple path endpoints should
        # not be cut just because their degree differs from 2.
        topology_break = degrees[a] > 2 or degrees[b] > 2
        direction_break = _should_cut_direction(node_a.direction, node_b.direction, direction_deg)
        radius_break = _should_cut_radius(node_a.radius, node_b.radius, radius_jump)

        if topology_break or direction_break or radius_break:
            continue
        kept_edges.append((a, b))

    components = _extract_components(node_count, kept_edges)
    if min_len <= 1:
        return components

    # Merge tiny pieces back to the strongest adjacent component via original edges.
    # Recompute tiny components each round until no further merges are possible.
    while True:
        node_to_component: dict[int, int] = {}
        for comp_idx, comp in enumerate(components):
            for node in comp:
                node_to_component[node] = comp_idx

        tiny_indices = [i for i, comp in enumerate(components) if 0 < len(comp) < min_len]
        if not tiny_indices:
            break

        merged_any = False
        for tiny_idx in tiny_indices:
            if len(components[tiny_idx]) == 0 or len(components[tiny_idx]) >= min_len:
                continue

            neighbor_counts: dict[int, int] = {}
            for node in components[tiny_idx]:
                for neighbor in base_adjacency[node]:
                    target = node_to_component.get(neighbor)
                    if target is None or target == tiny_idx or len(components[target]) == 0:
                        continue
                    neighbor_counts[target] = neighbor_counts.get(target, 0) + 1

            if not neighbor_counts:
                continue

            non_tiny_targets = [idx for idx in neighbor_counts if len(components[idx]) >= min_len]
            candidate_targets = non_tiny_targets if non_tiny_targets else list(neighbor_counts.keys())
            target_idx = max(
                candidate_targets,
                key=lambda idx: (neighbor_counts[idx], len(components[idx]), -idx),
            )
            components[target_idx].extend(components[tiny_idx])
            for node in components[tiny_idx]:
                node_to_component[node] = target_idx
            components[tiny_idx] = []
            merged_any = True

        if not merged_any:
            break

    merged = [sorted(comp) for comp in components if comp]
    merged.sort(key=lambda comp: comp[0])
    return merged
