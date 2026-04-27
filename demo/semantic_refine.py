from __future__ import annotations

from collections import defaultdict


def _parse_label_and_confidence(raw_label: str) -> tuple[str, float]:
    if ":" not in raw_label:
        return raw_label.strip(), 1.0

    label, confidence_text = raw_label.rsplit(":", 1)
    label = label.strip()
    confidence_text = confidence_text.strip()
    try:
        confidence = float(confidence_text)
    except ValueError:
        return label, 1.0
    return label, max(0.0, confidence)


def smooth_semantic_labels(labels, edges, unknown_bias=0.1):
    """Refine per-node semantics with graph-neighbor confidence voting."""
    node_count = len(labels)
    if node_count == 0:
        return []

    parsed = [_parse_label_and_confidence(label) for label in labels]
    adjacency: list[set[int]] = [set() for _ in range(node_count)]
    for a, b in edges:
        if a < 0 or b < 0 or a >= node_count or b >= node_count or a == b:
            continue
        adjacency[a].add(b)
        adjacency[b].add(a)

    refined: list[str] = []
    for node_idx, (current_label, current_confidence) in enumerate(parsed):
        score_by_label: dict[str, float] = defaultdict(float)
        max_neighbor_confidence: dict[str, float] = defaultdict(float)

        # Keep some inertia from the current node label to avoid over-flipping.
        score_by_label[current_label] += current_confidence
        max_neighbor_confidence[current_label] = max(
            max_neighbor_confidence[current_label], current_confidence
        )

        for neighbor_idx in adjacency[node_idx]:
            neighbor_label, neighbor_confidence = parsed[neighbor_idx]
            score_by_label[neighbor_label] += neighbor_confidence
            if neighbor_confidence > max_neighbor_confidence[neighbor_label]:
                max_neighbor_confidence[neighbor_label] = neighbor_confidence

        score_by_label["unknown"] += float(unknown_bias)

        winner = max(
            score_by_label.items(),
            key=lambda item: (
                item[1],
                max_neighbor_confidence[item[0]],
                1 if item[0] == current_label else 0,
                item[0],
            ),
        )[0]
        refined.append(winner)

    return refined
