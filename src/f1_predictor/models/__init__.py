"""Modeling strategy: Regularized circuit-specific, pooled track-interaction, hierarchical attrition, and championship models."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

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

if TYPE_CHECKING:
    from f1_predictor.models.bayesian_gamm import (
        BayesianQualiGAMM,
        HorseshoeSplineAttritionModel,
        OrthogonalInteractionBasis,
    )
    from f1_predictor.models.dual_gpboost_gamm import (
        GPBoostGuidedHorseshoeAttrition,
        GPBoostGuidedQualiGAMM,
    )
    from f1_predictor.models.dynamic_pl import (
        DynamicReversePLModel,
        LinearFixedOnlyModel,
        generate_causal_stage1_scores,
        score_dynamic_race_probabilities,
    )
    from f1_predictor.models.gpboost_model import GPBoostMixedEffectsModel

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "GPBoostMixedEffectsModel": (
        "f1_predictor.models.gpboost_model",
        "GPBoostMixedEffectsModel",
    ),
    "BayesianQualiGAMM": (
        "f1_predictor.models.bayesian_gamm",
        "BayesianQualiGAMM",
    ),
    "HorseshoeSplineAttritionModel": (
        "f1_predictor.models.bayesian_gamm",
        "HorseshoeSplineAttritionModel",
    ),
    "OrthogonalInteractionBasis": (
        "f1_predictor.models.bayesian_gamm",
        "OrthogonalInteractionBasis",
    ),
    "GPBoostGuidedQualiGAMM": (
        "f1_predictor.models.dual_gpboost_gamm",
        "GPBoostGuidedQualiGAMM",
    ),
    "GPBoostGuidedHorseshoeAttrition": (
        "f1_predictor.models.dual_gpboost_gamm",
        "GPBoostGuidedHorseshoeAttrition",
    ),
    "DynamicReversePLModel": (
        "f1_predictor.models.dynamic_pl",
        "DynamicReversePLModel",
    ),
    "LinearFixedOnlyModel": (
        "f1_predictor.models.dynamic_pl",
        "LinearFixedOnlyModel",
    ),
    "generate_causal_stage1_scores": (
        "f1_predictor.models.dynamic_pl",
        "generate_causal_stage1_scores",
    ),
    "score_dynamic_race_probabilities": (
        "f1_predictor.models.dynamic_pl",
        "score_dynamic_race_probabilities",
    ),
}


def __getattr__(name: str) -> Any:
    """Lazily import optional/heavy Tier-3 models (GPBoost, PyMC) on first access."""
    if name in _LAZY_EXPORTS:
        module_path, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(module_path)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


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
    "GPBoostMixedEffectsModel",
    "BayesianQualiGAMM",
    "HorseshoeSplineAttritionModel",
    "OrthogonalInteractionBasis",
    "GPBoostGuidedQualiGAMM",
    "GPBoostGuidedHorseshoeAttrition",
    "DynamicReversePLModel",
    "LinearFixedOnlyModel",
    "generate_causal_stage1_scores",
    "score_dynamic_race_probabilities",
]
