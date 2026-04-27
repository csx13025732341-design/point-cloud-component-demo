from __future__ import annotations

import numpy as np

from demo.models import CandidateFeatures, ComponentCandidate, ComponentType


def classify_features(
    features: CandidateFeatures,
) -> tuple[ComponentType, float, dict[str, float]]:
    radius_cv = features.radius_std / max(features.radius_mean, 1e-6)
    aspect = features.length / max(features.width, 1e-6)
    thickness_ratio = features.height / max(features.width, 1e-6)

    pipe_shape = _clamp01((aspect - 1.4) / 2.6)
    pipe_radius_stability = _clamp01((0.85 - radius_cv) / 0.85)
    pipe_score = 0.7 * pipe_shape + 0.3 * pipe_radius_stability
    flange_diskness = _clamp01((1.6 - aspect) / 1.6)
    flange_thinness = _clamp01((0.48 - thickness_ratio) / 0.48)
    flange_planarity = _clamp01((features.flatness - 2.0) / 4.0)
    flange_score = 0.45 * flange_diskness + 0.35 * flange_thinness + 0.2 * flange_planarity
    elbow_curve = _clamp01((features.direction_change - 0.32) / 0.45)
    elbow_span_gate = _clamp01((aspect - 1.1) / 0.7) * _clamp01((3.0 - aspect) / 1.3)
    elbow_shape = _clamp01((aspect - 1.1) / 1.4) * _clamp01((2.6 - aspect) / 1.6)
    elbow_tubeness = _clamp01((0.22 - radius_cv) / 0.22)
    elbow_score = (0.55 * elbow_curve + 0.2 * elbow_shape + 0.25 * elbow_tubeness) * elbow_span_gate

    shape_scores = {
        "pipe": float(_clamp01(pipe_score)),
        "flange": float(_clamp01(flange_score)),
        "elbow": float(_clamp01(elbow_score)),
    }
    ranked = sorted(shape_scores.values(), reverse=True)
    top_score = ranked[0]
    second_score = ranked[1]

    margin = top_score - second_score
    ambiguity = _clamp01((0.12 - margin) / 0.12)
    weak_evidence = _clamp01((0.25 - top_score) / 0.25)
    unknown_score = _clamp01(0.03 + 0.4 * ambiguity + 0.28 * weak_evidence)

    # Preserve pipe continuity on borderline-but-structured tube segments while
    # still allowing unknown for weak or strongly ambiguous non-pipe evidence.
    pipe_aspect_term = _clamp01((aspect - 1.2) / 0.6)
    pipe_radius_term = _clamp01((0.6 - radius_cv) / 0.6)
    pipe_straight_term = _clamp01((0.25 - features.direction_change) / 0.25)
    pipe_continuity = _clamp01(
        0.45 * pipe_aspect_term + 0.4 * pipe_radius_term + 0.15 * pipe_straight_term
    )
    pipe_guard = pipe_continuity * _clamp01((0.35 - shape_scores["flange"]) / 0.35)
    shape_scores["pipe"] = _clamp01(shape_scores["pipe"] + 0.22 * pipe_guard)
    unknown_score = _clamp01(unknown_score * (1.0 - 0.7 * pipe_guard))

    scores = {
        "pipe": shape_scores["pipe"],
        "flange": shape_scores["flange"],
        "elbow": shape_scores["elbow"],
        "unknown": float(unknown_score),
    }
    component_type = max(scores, key=scores.get)
    confidence = _clamp01(scores[component_type])
    return component_type, float(confidence), scores


def build_component(
    component_id: int,
    point_indices: np.ndarray,
    features: CandidateFeatures,
) -> ComponentCandidate:
    component_type, confidence, scores = classify_features(features)
    return ComponentCandidate(
        component_id=component_id,
        point_indices=point_indices,
        component_type=component_type,
        confidence=confidence,
        features=features,
        scores=scores,
    )


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
