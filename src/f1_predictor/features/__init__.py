"""Feature engineering pipeline: corner segmentation, stint filtering, and normalization."""

from f1_predictor.features.corners import (
    CornerRegimeResult,
    classify_corner_speed,
    extract_corner_and_speed_features,
)
from f1_predictor.features.dataset import build_multi_weekend_dataset, build_weekend_features
from f1_predictor.features.hierarchical import (
    CONSTRUCTOR_LINEAGE_ALIASES,
    HIERARCHICAL_COLUMNS,
    apply_teammate_practice_imputation,
    compute_hierarchical_features,
    compute_weekend_standardized_signals,
    ensure_round_num_column,
    resolve_constructor_lineage,
)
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
    "CONSTRUCTOR_LINEAGE_ALIASES",
    "HIERARCHICAL_COLUMNS",
    "resolve_constructor_lineage",
    "apply_teammate_practice_imputation",
    "ensure_round_num_column",
    "compute_weekend_standardized_signals",
    "compute_hierarchical_features",
]
