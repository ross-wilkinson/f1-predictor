"""Modeling strategy: Regularized within-track, pooled track-interaction, hierarchical attrition, and championship models."""

from f1_predictor.models.attrition import (
    AttritionRaceForecast,
    HierarchicalAttritionModel,
    compute_hdi,
    score_race_probabilities,
)
from f1_predictor.models.championship import (
    evaluate_championship_backtest,
    simulate_remaining_championship,
)
from f1_predictor.models.evaluation import (
    BacktestSummary,
    CausalBacktestBundle,
    compute_order_effect,
    compute_weekend_ranking_metrics,
    evaluate_models_causal,
    evaluate_models_loyo,
    extract_seat_swap_check,
)
from f1_predictor.models.pooled_interaction import (
    INTERACTION_PAIRS_QUALI,
    INTERACTION_PAIRS_RACE,
    PooledInteractionModel,
)
from f1_predictor.models.within_track import WithinTrackModel

__all__ = [
    "WithinTrackModel",
    "PooledInteractionModel",
    "INTERACTION_PAIRS_QUALI",
    "INTERACTION_PAIRS_RACE",
    "HierarchicalAttritionModel",
    "AttritionRaceForecast",
    "compute_hdi",
    "score_race_probabilities",
    "evaluate_championship_backtest",
    "simulate_remaining_championship",
    "BacktestSummary",
    "CausalBacktestBundle",
    "compute_order_effect",
    "compute_weekend_ranking_metrics",
    "evaluate_models_causal",
    "evaluate_models_loyo",
    "extract_seat_swap_check",
]
