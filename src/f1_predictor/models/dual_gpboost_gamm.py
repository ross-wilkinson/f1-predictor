"""Strictly causal Two-Stage GPBoost TreeSHAP -> Bayesian GAMM / Horseshoe-Attrition wrappers.

Stage 1 (strictly on ``train_df``):
    Fits ``GPBoostMixedEffectsModel`` and runs ``shap.TreeExplainer`` pairwise
    ``shap_interaction_values`` strictly on ``train_df``, ranking off-diagonal pairs
    ``(feat_a, feat_b)`` by ``mean(|SHAP_ij|)`` (skipping self-pairs and ties broken
    deterministically) to extract the Top-K candidate interactions.

Stage 2 (strictly on ``train_df``):
    Passes those discovered pairs into ``BayesianQualiGAMM(..., extra_interaction_pairs=pairs)``
    or ``HorseshoeSplineAttritionModel(..., extra_interaction_pairs=pairs)``, which
    orthogonalizes each ``z_a * z_b`` against ``1 + z_a + z_b`` on ``train_df`` (frozen for
    ``test_df``) and gates every candidate through a dedicated conservative Regularized
    Horseshoe prior (``p0_int = 1.5``, separate ``tau_int``, ``lam_int``, ``c2_int``).

Windows backend note:
    ``PYTENSOR_FLAGS="cxx="`` is enforced before importing ``pymc`` / ``pytensor``,
    and sampling always uses ``nuts_sampler="nutpie"``.
"""

from __future__ import annotations

import os

os.environ["PYTENSOR_FLAGS"] = "cxx="

from typing import Any, Sequence

import numpy as np
import pandas as pd

from f1_predictor.models.attrition import AttritionRaceForecast
from f1_predictor.models.bayesian_gamm import (
    BayesianQualiGAMM,
    HorseshoeSplineAttritionModel,
    TargetKindRace,
)
from f1_predictor.models.gpboost_model import (
    GPBoostMixedEffectsModel,
    _resolve_race_classified_mask,
)
from f1_predictor.models.within_track import TargetKind


def _filter_stage1_rows(
    train_df: pd.DataFrame,
    *,
    target_kind: TargetKind,
    target_col: str,
    train_on_classified_only: bool,
) -> pd.DataFrame:
    """Select the exact subset of ``train_df`` on which Stage-1 GPBoost fits & runs SHAP."""
    work = train_df.copy()
    if target_kind != "quali" and train_on_classified_only:
        cls_mask = (
            work["_is_classified"].to_numpy(dtype=bool)
            if "_is_classified" in work.columns
            else _resolve_race_classified_mask(work).to_numpy(dtype=bool)
        )
        if int(cls_mask.sum()) >= 15:
            work = work.loc[cls_mask].copy()
    vals = pd.to_numeric(work[target_col], errors="coerce")
    work = work.loc[np.isfinite(vals.to_numpy(dtype=np.float64))].copy().reset_index(drop=True)
    return work


def discover_gpboost_interactions(
    gpboost_model: GPBoostMixedEffectsModel,
    stage1_df: pd.DataFrame,
    *,
    top_k_interactions: int = 6,
    year: int = 0,
) -> tuple[list[tuple[str, str]], list[dict[str, Any]], float]:
    """Extract Top-K off-diagonal pairwise TreeSHAP interactions strictly on ``stage1_df``."""
    k = max(0, int(top_k_interactions))
    if k == 0 or len(stage1_df) == 0:
        return [], [], 0.0

    fold_shap = gpboost_model.explain_shap_fold(stage1_df, year=year)
    feats = fold_shap.feature_names
    p = len(feats)
    siv = fold_shap.shap_interaction_values
    sv = fold_shap.shap_values
    total_abs_shap = float(np.sum(np.mean(np.abs(sv), axis=0))) if sv.size > 0 else 0.0

    candidates: list[dict[str, Any]] = []
    for i in range(p):
        for j in range(i + 1, p):
            m_abs = float(np.mean(np.abs(siv[:, i, j])))
            if not np.isfinite(m_abs) or m_abs <= 1e-12:
                continue
            a, b = feats[i], feats[j]
            candidates.append(
                {
                    "feature_a": a,
                    "feature_b": b,
                    "column": f"{a}__x__{b}",
                    "mean_abs_interaction": m_abs,
                    "mean_abs_interaction_total": 2.0 * m_abs,
                    "share_of_total_abs_shap": (2.0 * m_abs) / total_abs_shap
                    if total_abs_shap > 1e-12
                    else 0.0,
                }
            )

    # Deterministic tie-breaking by pair names
    candidates.sort(key=lambda r: (-r["mean_abs_interaction"], r["feature_a"], r["feature_b"]))
    selected = candidates[:k]
    for rank_idx, rec in enumerate(selected, start=1):
        rec["rank"] = rank_idx

    pairs = [(r["feature_a"], r["feature_b"]) for r in selected]
    return pairs, selected, float(fold_shap.max_abs_additivity_error)


def _merge_discovery_and_posterior(
    discovered: list[dict[str, Any]],
    posterior_summary: dict[str, Any],
) -> dict[str, Any]:
    """Combine Stage-1 TreeSHAP discovery scores with Stage-2 Horseshoe posteriors."""
    by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in discovered:
        a, b = rec["feature_a"], rec["feature_b"]
        key = (a, b) if a <= b else (b, a)
        by_pair[key] = rec

    merged_rows: list[dict[str, Any]] = []
    for row in posterior_summary.get("interactions", []):
        a, b = row["feature_a"], row["feature_b"]
        key = (a, b) if a <= b else (b, a)
        disc = by_pair.get(key, {})
        combined = dict(row)
        combined["shap_rank"] = disc.get("rank")
        combined["mean_abs_shap_ij"] = disc.get("mean_abs_interaction")
        combined["share_of_total_abs_shap"] = disc.get("share_of_total_abs_shap")
        merged_rows.append(combined)

    out = dict(posterior_summary)
    out["interactions"] = merged_rows
    return out


class GPBoostGuidedQualiGAMM:
    """Two-Stage GPBoost TreeSHAP interaction discovery -> Student-t BayesianQualiGAMM."""

    def __init__(
        self,
        *,
        top_k_interactions: int = 6,
        p0_int: float = 1.5,
        slab_df_int: float = 4.0,
        slab_scale_int: float | None = None,
        gpboost_kwargs: dict[str, Any] | None = None,
        gamm_kwargs: dict[str, Any] | None = None,
        spline_features: Sequence[str] | None = None,
        linear_features: Sequence[str] | None = None,
        spline_df: int = 4,
        target_clip: float = 3.5,
        effective_p0: float = 5.0,
        slab_df: float = 4.0,
        slab_scale: float = 1.0,
        draws: int = 400,
        tune: int = 400,
        chains: int = 2,
        cores: int = 1,
        target_accept: float = 0.92,
        predict_n_sims: int = 2000,
        random_state: int = 42,
    ) -> None:
        self.top_k_interactions = int(top_k_interactions)
        self.p0_int = float(p0_int)
        self.slab_df_int = float(slab_df_int)
        self.slab_scale_int = slab_scale_int
        self.gpboost_kwargs = dict(gpboost_kwargs or {})
        self.gamm_kwargs = dict(gamm_kwargs or {})
        self.spline_features = list(spline_features) if spline_features is not None else None
        self.linear_features = list(linear_features) if linear_features is not None else None
        self.spline_df = int(spline_df)
        self.target_clip = float(target_clip)
        self.effective_p0 = float(effective_p0)
        self.slab_df = float(slab_df)
        self.slab_scale = float(slab_scale)
        self.draws = int(draws)
        self.tune = int(tune)
        self.chains = int(chains)
        self.cores = int(cores)
        self.target_accept = float(target_accept)
        self.predict_n_sims = int(predict_n_sims)
        self.random_state = int(random_state)

        self.gpboost_model_: GPBoostMixedEffectsModel | None = None
        self.stage2_model_: BayesianQualiGAMM | None = None
        self.discovered_pairs_: list[tuple[str, str]] = []
        self.discovered_interactions_: list[dict[str, Any]] = []
        self.shap_additivity_error_: float = 0.0
        self.interaction_posterior_summary_: dict[str, Any] = {}
        self.fitted_: bool = False

    def fit(self, train_df: pd.DataFrame, target_col: str = "quali_time_delta") -> "GPBoostGuidedQualiGAMM":
        # Strictly operate on train_df only (copy to guard against accidental caller mutation)
        tr = train_df.copy()
        stage1_df = _filter_stage1_rows(
            tr,
            target_kind="quali",
            target_col=target_col,
            train_on_classified_only=False,
        )

        gpb_params: dict[str, Any] = {
            "target_kind": "quali",
            "include_rolling_priors": True,
            "target_transform": "raw",
            "quali_clip_seconds": self.target_clip,
            "random_state": self.random_state,
        }
        gpb_params.update(self.gpboost_kwargs)
        self.gpboost_model_ = GPBoostMixedEffectsModel(**gpb_params)
        self.gpboost_model_.target_col = target_col
        self.gpboost_model_.fit(stage1_df)

        max_yr = (
            int(pd.to_numeric(stage1_df["year"], errors="coerce").max())
            if "year" in stage1_df.columns and stage1_df["year"].notna().any()
            else 0
        )
        pairs, discovered, add_err = discover_gpboost_interactions(
            self.gpboost_model_,
            stage1_df,
            top_k_interactions=self.top_k_interactions,
            year=max_yr,
        )
        self.discovered_pairs_ = pairs
        self.discovered_interactions_ = discovered
        self.shap_additivity_error_ = add_err

        s2_params: dict[str, Any] = {
            "spline_features": self.spline_features,
            "linear_features": self.linear_features,
            "extra_interaction_pairs": pairs,
            "p0_int": self.p0_int,
            "slab_df_int": self.slab_df_int,
            "slab_scale_int": self.slab_scale_int,
            "spline_df": self.spline_df,
            "target_clip": self.target_clip,
            "effective_p0": self.effective_p0,
            "slab_df": self.slab_df,
            "slab_scale": self.slab_scale,
            "draws": self.draws,
            "tune": self.tune,
            "chains": self.chains,
            "cores": self.cores,
            "target_accept": self.target_accept,
            "predict_n_sims": self.predict_n_sims,
            "random_state": self.random_state,
        }
        s2_params.update(self.gamm_kwargs)
        self.stage2_model_ = BayesianQualiGAMM(**s2_params)
        self.stage2_model_.fit(tr, target_col=target_col)
        self.interaction_posterior_summary_ = _merge_discovery_and_posterior(
            self.discovered_interactions_,
            self.stage2_model_.get_interaction_summary(),
        )
        self.fitted_ = True
        return self

    def simulate_weekend(
        self,
        weekend_df: pd.DataFrame,
        *,
        target_year: int | None = None,
        n_sims: int | None = None,
        rng: np.random.Generator | int | None = None,
    ) -> AttritionRaceForecast:
        if not self.fitted_ or self.stage2_model_ is None:
            raise RuntimeError("GPBoostGuidedQualiGAMM must be fitted before simulate_weekend().")
        return self.stage2_model_.simulate_weekend(
            weekend_df, target_year=target_year, n_sims=n_sims, rng=rng
        )

    def score_predictive_student_t(
        self,
        weekend_df: pd.DataFrame,
        *,
        target_col: str = "quali_time_delta",
        target_year: int | None = None,
        n_sims: int = 1000,
        rng: np.random.Generator | int | None = None,
    ) -> float:
        if not self.fitted_ or self.stage2_model_ is None:
            raise RuntimeError("GPBoostGuidedQualiGAMM must be fitted first.")
        return self.stage2_model_.score_predictive_student_t(
            weekend_df, target_col=target_col, target_year=target_year, n_sims=n_sims, rng=rng
        )

    def predict(self, test_df: pd.DataFrame) -> np.ndarray:
        if not self.fitted_ or self.stage2_model_ is None:
            raise RuntimeError("GPBoostGuidedQualiGAMM must be fitted before predict().")
        return self.stage2_model_.predict(test_df)

    def get_diagnostics(self) -> dict[str, Any]:
        if self.stage2_model_ is None:
            return {}
        diag = self.stage2_model_.get_diagnostics()
        if self.gpboost_model_ is not None:
            diag["stage1_gpboost_params"] = dict(self.gpboost_model_.selected_params_)
            diag["stage1_shap_additivity_error"] = float(self.shap_additivity_error_)
        diag["n_discovered_interactions"] = int(len(self.discovered_pairs_))
        return diag

    def get_feature_summary(self) -> dict[str, Any]:
        return self.stage2_model_.get_feature_summary() if self.stage2_model_ is not None else {}

    def get_interaction_summary(self) -> dict[str, Any]:
        return dict(self.interaction_posterior_summary_)


class GPBoostGuidedHorseshoeAttrition:
    """Two-Stage GPBoost TreeSHAP interaction discovery -> HorseshoeSplineAttritionModel."""

    def __init__(
        self,
        target_kind: TargetKindRace = "race",
        *,
        top_k_interactions: int = 6,
        p0_int: float = 1.5,
        slab_df_int: float = 4.0,
        slab_scale_int: float | None = None,
        gpboost_kwargs: dict[str, Any] | None = None,
        attrition_kwargs: dict[str, Any] | None = None,
        spline_features: Sequence[str] | None = None,
        linear_features: Sequence[str] | None = None,
        spline_df: int = 4,
        xi: float = 0.9970,
        reg_break_discount: float = 0.20,
        effective_p0: float = 5.0,
        slab_df: float = 4.0,
        slab_scale: float = 1.5,
        quali_delta_clip: float = 3.5,
        draws: int = 400,
        tune: int = 400,
        chains: int = 2,
        cores: int = 1,
        target_accept: float = 0.92,
        predict_n_sims: int = 2000,
        random_state: int = 42,
    ) -> None:
        self.target_kind: TargetKindRace = target_kind
        self.top_k_interactions = int(top_k_interactions)
        self.p0_int = float(p0_int)
        self.slab_df_int = float(slab_df_int)
        self.slab_scale_int = slab_scale_int
        self.gpboost_kwargs = dict(gpboost_kwargs or {})
        self.attrition_kwargs = dict(attrition_kwargs or {})
        self.spline_features = list(spline_features) if spline_features is not None else None
        self.linear_features = list(linear_features) if linear_features is not None else None
        self.spline_df = int(spline_df)
        self.xi = float(xi)
        self.reg_break_discount = float(reg_break_discount)
        self.effective_p0 = float(effective_p0)
        self.slab_df = float(slab_df)
        self.slab_scale = float(slab_scale)
        self.quali_delta_clip = float(quali_delta_clip)
        self.draws = int(draws)
        self.tune = int(tune)
        self.chains = int(chains)
        self.cores = int(cores)
        self.target_accept = float(target_accept)
        self.predict_n_sims = int(predict_n_sims)
        self.random_state = int(random_state)

        self.gpboost_model_: GPBoostMixedEffectsModel | None = None
        self.stage2_model_: HorseshoeSplineAttritionModel | None = None
        self.discovered_pairs_: list[tuple[str, str]] = []
        self.discovered_interactions_: list[dict[str, Any]] = []
        self.shap_additivity_error_: float = 0.0
        self.interaction_posterior_summary_: dict[str, Any] = {}
        self.fitted_: bool = False

    def fit(
        self,
        train_df: pd.DataFrame,
        target_col: str = "race_position",
        reference_date: str | pd.Timestamp | None = None,
        *,
        reference_year: int | None = None,
    ) -> "GPBoostGuidedHorseshoeAttrition":
        tr = train_df.copy()
        stage1_df = _filter_stage1_rows(
            tr,
            target_kind=self.target_kind,
            target_col=target_col,
            train_on_classified_only=True,
        )

        gpb_params: dict[str, Any] = {
            "target_kind": self.target_kind,
            "include_rolling_priors": True,
            "target_transform": "rankit",
            "train_on_classified_only": True,
            "quali_clip_seconds": self.quali_delta_clip,
            "random_state": self.random_state,
        }
        gpb_params.update(self.gpboost_kwargs)
        self.gpboost_model_ = GPBoostMixedEffectsModel(**gpb_params)
        self.gpboost_model_.target_col = target_col
        self.gpboost_model_.fit(stage1_df)

        max_yr = (
            int(pd.to_numeric(stage1_df["year"], errors="coerce").max())
            if "year" in stage1_df.columns and stage1_df["year"].notna().any()
            else 0
        )
        pairs, discovered, add_err = discover_gpboost_interactions(
            self.gpboost_model_,
            stage1_df,
            top_k_interactions=self.top_k_interactions,
            year=max_yr,
        )
        self.discovered_pairs_ = pairs
        self.discovered_interactions_ = discovered
        self.shap_additivity_error_ = add_err

        s2_params: dict[str, Any] = {
            "target_kind": self.target_kind,
            "spline_features": self.spline_features,
            "linear_features": self.linear_features,
            "extra_interaction_pairs": pairs,
            "p0_int": self.p0_int,
            "slab_df_int": self.slab_df_int,
            "slab_scale_int": self.slab_scale_int,
            "spline_df": self.spline_df,
            "xi": self.xi,
            "reg_break_discount": self.reg_break_discount,
            "effective_p0": self.effective_p0,
            "slab_df": self.slab_df,
            "slab_scale": self.slab_scale,
            "quali_delta_clip": self.quali_delta_clip,
            "draws": self.draws,
            "tune": self.tune,
            "chains": self.chains,
            "cores": self.cores,
            "target_accept": self.target_accept,
            "predict_n_sims": self.predict_n_sims,
            "random_state": self.random_state,
        }
        s2_params.update(self.attrition_kwargs)
        self.stage2_model_ = HorseshoeSplineAttritionModel(**s2_params)
        self.stage2_model_.fit(
            tr,
            target_col=target_col,
            reference_date=reference_date,
            reference_year=reference_year,
        )
        self.interaction_posterior_summary_ = _merge_discovery_and_posterior(
            self.discovered_interactions_,
            self.stage2_model_.get_interaction_summary(),
        )
        self.fitted_ = True
        return self

    def simulate_weekend(
        self,
        weekend_df: pd.DataFrame,
        *,
        target_year: int | None = None,
        n_sims: int | None = None,
        rng: np.random.Generator | int | None = None,
    ) -> AttritionRaceForecast:
        if not self.fitted_ or self.stage2_model_ is None:
            raise RuntimeError("GPBoostGuidedHorseshoeAttrition must be fitted before simulate_weekend().")
        return self.stage2_model_.simulate_weekend(
            weekend_df, target_year=target_year, n_sims=n_sims, rng=rng
        )

    def predict(self, test_df: pd.DataFrame) -> np.ndarray:
        if not self.fitted_ or self.stage2_model_ is None:
            raise RuntimeError("GPBoostGuidedHorseshoeAttrition must be fitted before predict().")
        return self.stage2_model_.predict(test_df)

    def get_diagnostics(self) -> dict[str, Any]:
        if self.stage2_model_ is None:
            return {}
        diag = self.stage2_model_.get_diagnostics()
        if self.gpboost_model_ is not None:
            diag["stage1_gpboost_params"] = dict(self.gpboost_model_.selected_params_)
            diag["stage1_shap_additivity_error"] = float(self.shap_additivity_error_)
        diag["n_discovered_interactions"] = int(len(self.discovered_pairs_))
        return diag

    def get_feature_summary(self) -> dict[str, Any]:
        return self.stage2_model_.get_feature_summary() if self.stage2_model_ is not None else {}

    def get_interaction_summary(self) -> dict[str, Any]:
        return dict(self.interaction_posterior_summary_)
