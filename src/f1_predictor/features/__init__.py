"""Feature engineering pipeline: corner segmentation, stint filtering, and normalization."""

from f1_predictor.features.corners import (
    CornerRegimeResult,
    classify_corner_speed,
    extract_corner_and_speed_features,
)
from f1_predictor.features.dataset import build_multi_weekend_dataset, build_weekend_features
from f1_predictor.features.normalize import (
    aggregate_session_features,
    normalize_session_deltas,
)
from f1_predictor.features.stints import extract_stint_features

__all__ = [
    "CornerRegimeResult",
    "classify_corner_speed",
    "extract_corner_and_speed_features",
    "extract_stint_features",
    "normalize_session_deltas",
    "aggregate_session_features",
    "build_weekend_features",
    "build_multi_weekend_dataset",
]
