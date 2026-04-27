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
    flange_diskness = _clamp01((1.5 - aspect) / 1.5)
    flange_thinness = _clamp01((0.4 - thickness_ratio) / 0.4)
    flange_score = 0.6 * flange_diskness + 0.4 * flange_thinness
    elbow_curve = _clamp01((features.direction_change - 0.45) / 0.35)
    elbow_span_gate = _clamp01((aspect - 1.15) / 0.65) * _clamp01((2.9 - aspect) / 1.2)
    elbow_shape = _clamp01((aspect - 1.1) / 1.4) * _clamp01((2.6 - aspect) / 1.6)
    elbow_score = (0.7 * elbow_curve + 0.3 * elbow_shape) * elbow_span_gate

    shape_scores = {
        "pipe": float(_clamp01(pipe_score)),
        "flange": float(_clamp01(flange_score)),
        "elbow": float(_clamp01(elbow_score)),
    }
    ranked = sorted(shape_scores.values(), reverse=True)
    top_score = ranked[0]
    second_score = ranked[1]

    margin = top_score - second_score
    ambiguity = _clamp01((0.22 - margin) / 0.22)
    weak_evidence = _clamp01((0.35 - top_score) / 0.35)
    unknown_score = _clamp01(0.05 + 0.55 * ambiguity + 0.4 * weak_evidence)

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
