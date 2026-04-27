import numpy as np

from demo.models import CandidateFeatures, ComponentCandidate, SegmentationParams


def _sample_features() -> CandidateFeatures:
    zeros3 = np.zeros(3, dtype=float)
    eye3 = np.eye(3, dtype=float)
    return CandidateFeatures(
        point_count=1,
        bbox_min=zeros3,
        bbox_max=zeros3,
        centroid=zeros3,
        eigenvalues=zeros3,
        eigenvectors=eye3,
        length=1.0,
        width=1.0,
        height=1.0,
        elongation=1.0,
        flatness=1.0,
        compactness=1.0,
        radius_mean=1.0,
        radius_std=0.0,
    )


def test_segmentation_params_defaults_sanity() -> None:
    params = SegmentationParams()

    assert params.voxel_size > 0
    assert params.normal_radius > 0
    assert params.cluster_eps > 0
    assert params.min_cluster_points > 0
    assert 0.0 <= params.confidence_threshold <= 1.0
    assert params.max_nn > 0


def test_component_candidate_mutable_defaults_are_independent() -> None:
    features = _sample_features()
    first = ComponentCandidate(
        component_id=1,
        point_indices=np.array([0, 1]),
        component_type="unknown",
        confidence=0.2,
        features=features,
    )
    second = ComponentCandidate(
        component_id=2,
        point_indices=np.array([2, 3]),
        component_type="unknown",
        confidence=0.7,
        features=features,
    )

    first.scores["pipe"] = 0.8
    first.neighbors.append(99)

    assert first.scores is not second.scores
    assert first.neighbors is not second.neighbors
    assert second.scores == {}
    assert second.neighbors == []
