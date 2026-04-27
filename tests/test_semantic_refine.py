from demo.semantic_refine import _parse_label_and_confidence, smooth_semantic_labels


def test_smoothing_reduces_single_node_label_flicker():
    labels = ["pipe", "pipe", "flange", "pipe"]
    edges = [(0, 1), (1, 2), (2, 3)]

    out = smooth_semantic_labels(labels, edges)

    assert out == ["pipe", "pipe", "pipe", "pipe"]


def test_tie_break_prefers_higher_neighbor_confidence():
    labels = ["pipe:0.30", "elbow:0.90", "unknown:0.40", "pipe:0.80", "elbow:0.20"]
    edges = [(2, 0), (2, 1), (2, 3), (2, 4)]

    out = smooth_semantic_labels(labels, edges, unknown_bias=0.1)

    assert out[2] == "elbow"


def test_unknown_bias_preserves_unknown_when_evidence_is_weak():
    labels = ["unknown:0.70", "pipe:0.51", "unknown:0.40"]
    edges = [(0, 1), (1, 2)]

    out = smooth_semantic_labels(labels, edges, unknown_bias=0.6)

    assert out[1] == "unknown"


def test_parse_label_and_confidence_falls_back_for_malformed_confidence():
    label, confidence = _parse_label_and_confidence("pipe:bad")

    assert label == "pipe"
    assert confidence == 1.0


def test_parse_label_and_confidence_trims_whitespace():
    label, confidence = _parse_label_and_confidence("  pipe  : 0.25 ")

    assert label == "pipe"
    assert confidence == 0.25
