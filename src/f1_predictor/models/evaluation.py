"""Causal forward-chaining & LOYO backtesting, Model Complexity Ladder, and motorsport ranking metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from f1_predictor.config import (
    BASE_QUALI_FEATURES,
    BASE_RACE_FEATURES,
    HIERARCHICAL_QUALI_PRIOR_FEATURES,
    HIERARCHICAL_RACE_PRIOR_FEATURES,
    POST_QUALI_RACE_FEATURES,
)
from f1_predictor.features.hierarchical import (
    apply_teammate_practice_imputation,
    compute_hierarchical_features,
    ensure_round_num_column,
    resolve_constructor_lineage,
)
from f1_predictor.models.attrition import (
    AttritionRaceForecast,
    HierarchicalAttritionModel,
    resolve_race_timestamps,
    score_race_probabilities,
)
from f1_predictor.models.pooled_interaction import (
    INTERACTION_PAIRS_QUALI,
    INTERACTION_PAIRS_RACE,
    INTERACTION_PAIRS_RACE_POST_QUALI,
    PooledInteractionModel,
)
from f1_predictor.models.within_track import (
    TargetKind,
    TargetTransform,
    WithinTrackModel,
    compute_rankit_targets,
    invert_rankit_predictions,
)

MODEL_METADATA: dict[str, dict[str, object]] = {
    "random_shuffle": {
        "tier": 0,
        "tier_label": "Tier 0 · Guessing",
        "label": "Random Guess (Shuffle)",
        "hypothesis": "Zero-skill reference floor (average over 50 random permutations per GP).",
        "is_primary_baseline": False,
    },
    "team_prior_baseline": {
        "tier": 0,
        "tier_label": "Tier 0 · Guessing",
        "label": "Historical Team Prior",
        "hypothesis": "Ignores weekend practice/telemetry completely; guesses solely from each constructor lineage's prior mean.",
        "is_primary_baseline": False,
    },
    "hierarchical_prior_baseline": {
        "tier": 0,
        "tier_label": "Tier 0 · Online Prior",
        "label": "Hierarchical Rolling Prior (No FP)",
        "hypothesis": "Primary Pre-Quali baseline bar — zero practice telemetry, predicting solely from causal cross-year conjugate Car + Driver|Car rolling form.",
        "is_primary_baseline": True,
    },
    "attrition_pure_history": {
        "tier": 0,
        "tier_label": "Tier 0 · Probabilistic Attrition Baseline",
        "label": "Hierarchical Attrition Pure History (a.tw)",
        "hypothesis": "Tier-0 probabilistic Reverse Plackett-Luce baseline (Henderson & Kirrane 2018 + nested constructor/season/driver hierarchy); updates sequentially after each completed GP with zero practice/telemetry covariates.",
        "is_primary_baseline": True,
    },
    "fp_pace_baseline": {
        "tier": 0,
        "tier_label": "Tier 0 · Naive Sort",
        "label": "Raw Practice Pace Sort",
        "hypothesis": "No ML, no corner splits — literally sorts drivers by fastest Practice lap (or long-run pace).",
        "is_primary_baseline": False,
    },
    "quali_grid_baseline": {
        "tier": 0,
        "tier_label": "Tier 0 · Naive Sort",
        "label": "Starting Grid Order",
        "hypothesis": "No ML — predicts Sunday finish equals official post-penalty starting grid position (falling back to Qualifying only when grid is null).",
        "is_primary_baseline": False,
    },
    "global_pace_ridge": {
        "tier": 1,
        "tier_label": "Tier 1 · Global (No Track)",
        "label": "Global Ridge (Pace Only)",
        "hypothesis": "Same regularized weights everywhere using only lap/long-run pace (no corner regimes, no track specificity).",
        "is_primary_baseline": False,
    },
    "global_all_ridge": {
        "tier": 1,
        "tier_label": "Tier 1 · Global (No Track)",
        "label": "Global Ridge (All Features)",
        "hypothesis": "Direct control for track specificity: uses pace + slow/med/fast corners + straights, but identical weights on every circuit.",
        "is_primary_baseline": False,
    },
    "pooled_interaction_ridge": {
        "tier": 2,
        "tier_label": "Tier 2 · Track-Aware",
        "label": "Pooled Track-Interaction Ridge",
        "hypothesis": "Shares data across all circuits while adapting feature slopes via circuit fingerprint interactions (e.g., straights at Monza, slow corners at Monaco).",
        "is_primary_baseline": False,
    },
    "pooled_interaction_elasticnet": {
        "tier": 2,
        "tier_label": "Tier 2 · Track-Aware",
        "label": "Pooled Track-Interaction ElasticNet",
        "hypothesis": "Sparse L1+L2 pooled model with circuit fingerprint interactions.",
        "is_primary_baseline": False,
    },
    "pooled_hierarchical_elasticnet": {
        "tier": 2,
        "tier_label": "Tier 2 · Track + Prior",
        "label": "Pooled Hierarchical ElasticNet",
        "hypothesis": "Pooled track-interaction ElasticNet augmented with causal constructor rolling form and driver-within-constructor skill offset.",
        "is_primary_baseline": False,
    },
    "within_track_ridge": {
        "tier": 2,
        "tier_label": "Tier 2 · Track-Specific",
        "label": "Circuit-Specific Ridge (Per Circuit)",
        "hypothesis": "Fits a completely separate Ridge model per circuit; maximum track specificity, highest small-n variance risk.",
        "is_primary_baseline": False,
    },
    "within_track_elasticnet": {
        "tier": 2,
        "tier_label": "Tier 2 · Track-Specific",
        "label": "Circuit-Specific ElasticNet",
        "hypothesis": "Fits a separate sparse ElasticNet per circuit.",
        "is_primary_baseline": False,
    },
    "global_gbr": {
        "tier": 2,
        "tier_label": "Tier 2 · Non-Linear Tree",
        "label": "Gradient Boosted Trees",
        "hypothesis": "Non-linear tree ensemble on all features + circuit fingerprints; tests if non-linear splits help or overfit.",
        "is_primary_baseline": False,
    },
    "attrition_covariate": {
        "tier": 2,
        "tier_label": "Tier 2 · Probabilistic Attrition + Telemetry/Grid",
        "label": "Hierarchical Attrition + Covariates",
        "hypothesis": "Reverse Plackett-Luce survival model combining nested hierarchical priors with weekend telemetry/grid covariates and Laplace posterior simulation.",
        "is_primary_baseline": False,
    },
}

PACE_ONLY_FEATURES: dict[TargetKind, list[str]] = {
    "quali": ["quali_pace_delta", "best_lap_delta", "theoretical_best_delta"],
    "race": ["long_run_pace_delta", "quali_pace_delta", "best_lap_delta", "tire_deg_slope_delta"],
    "race_post_quali": [
        "grid_position",
        "quali_position",
        "quali_time_delta",
        "grid_penalty_delta",
        "long_run_pace_delta",
        "tire_deg_slope_delta",
    ],
}


def _resolve_lineage_series(df: pd.DataFrame) -> pd.Series:
    if "constructor_lineage_id" in df.columns:
        return df["constructor_lineage_id"].fillna("").astype(str)
    teams_seq = df["Team"].tolist() if "Team" in df.columns else [None] * len(df)
    drivers_seq = df["Driver"].tolist() if "Driver" in df.columns else [""] * len(df)
    return pd.Series(
        [resolve_constructor_lineage(t, d)[0] for t, d in zip(teams_seq, drivers_seq)],
        index=df.index,
        dtype=str,
    )


def _prepare_model_matrix(df: pd.DataFrame, cols: Sequence[str], *, allow_grid_fallback: bool) -> pd.DataFrame:
    mat = pd.DataFrame(index=df.index)
    for c in cols:
        if c == "grid_position":
            has_grid = (
                "grid_position" in df.columns
                and pd.to_numeric(df["grid_position"], errors="coerce").notna().any()
            )
            if has_grid:
                g = pd.to_numeric(df["grid_position"], errors="coerce")
                if "quali_position" in df.columns:
                    mat[c] = g.combine_first(pd.to_numeric(df["quali_position"], errors="coerce"))
                else:
                    mat[c] = g
            elif allow_grid_fallback and "quali_position" in df.columns:
                mat[c] = pd.to_numeric(df["quali_position"], errors="coerce")
            else:
                mat[c] = np.nan
        elif c in df.columns:
            mat[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            mat[c] = np.nan
    return mat


class _GlobalLinearModel:
    """Track-agnostic global Ridge model (identical weights on every circuit)."""

    def __init__(
        self,
        target_kind: TargetKind,
        feature_cols: list[str],
        target_transform: TargetTransform = "raw",
    ) -> None:
        self.target_col = "quali_time_delta" if target_kind == "quali" else "race_position"
        self.feature_cols = list(feature_cols)
        self.target_transform = target_transform
        self.cols_: list[str] = []
        self.pipe_: Pipeline | None = None

    def fit(self, df: pd.DataFrame) -> "_GlobalLinearModel":
        work = apply_teammate_practice_imputation(df, self.feature_cols)
        train = work.dropna(subset=[self.target_col]).copy()
        use_rankit = self.target_transform == "rankit" and self.target_col == "race_position"
        y_target = (
            compute_rankit_targets(train, self.target_col)
            if use_rankit
            else train[self.target_col].to_numpy(dtype=float)
        )
        train["_fit_target"] = y_target
        train = train.dropna(subset=["_fit_target"]).copy()

        X = _prepare_model_matrix(train, self.feature_cols, allow_grid_fallback=False)
        self.cols_ = [c for c in self.feature_cols if X[c].notna().any()]
        self.pipe_ = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("regressor", RidgeCV(alphas=np.logspace(0.0, 4.0, 33))),
            ]
        )
        self.pipe_.fit(X[self.cols_], train["_fit_target"].to_numpy(dtype=float))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        assert self.pipe_ is not None
        work = apply_teammate_practice_imputation(df, self.feature_cols)
        X = _prepare_model_matrix(work, self.cols_, allow_grid_fallback=True)
        preds = self.pipe_.predict(X[self.cols_])
        if getattr(self, "target_transform", "raw") == "rankit" and self.target_col == "race_position":
            preds = invert_rankit_predictions(work, preds)
        return preds


class _GlobalGBRModel:
    """Shallow regularized Gradient Boosting check for non-linear feature & circuit interactions."""

    def __init__(
        self,
        target_kind: TargetKind,
        target_transform: TargetTransform = "raw",
    ) -> None:
        self.target_col = "quali_time_delta" if target_kind == "quali" else "race_position"
        base = (
            list(BASE_QUALI_FEATURES)
            if target_kind == "quali"
            else (list(POST_QUALI_RACE_FEATURES) if target_kind == "race_post_quali" else list(BASE_RACE_FEATURES))
        )
        self.feature_cols = base + ["pct_slow_corners", "pct_medium_corners", "pct_fast_corners", "straight_fraction"]
        self.target_transform = target_transform
        self.cols_: list[str] = []
        self.pipe_: Pipeline | None = None

    def fit(self, df: pd.DataFrame) -> "_GlobalGBRModel":
        work = apply_teammate_practice_imputation(df, self.feature_cols)
        train = work.dropna(subset=[self.target_col]).copy()
        use_rankit = self.target_transform == "rankit" and self.target_col == "race_position"
        y_target = (
            compute_rankit_targets(train, self.target_col)
            if use_rankit
            else train[self.target_col].to_numpy(dtype=float)
        )
        train["_fit_target"] = y_target
        train = train.dropna(subset=["_fit_target"]).copy()

        X = _prepare_model_matrix(train, self.feature_cols, allow_grid_fallback=False)
        self.cols_ = [c for c in self.feature_cols if X[c].notna().any()]
        self.pipe_ = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "regressor",
                    GradientBoostingRegressor(
                        n_estimators=60,
                        max_depth=2,
                        learning_rate=0.05,
                        min_samples_leaf=8,
                        subsample=0.8,
                        random_state=42,
                    ),
                ),
            ]
        )
        self.pipe_.fit(X[self.cols_], train["_fit_target"].to_numpy(dtype=float))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        assert self.pipe_ is not None
        work = apply_teammate_practice_imputation(df, self.feature_cols)
        X = _prepare_model_matrix(work, self.cols_, allow_grid_fallback=True)
        preds = self.pipe_.predict(X[self.cols_])
        if getattr(self, "target_transform", "raw") == "rankit" and self.target_col == "race_position":
            preds = invert_rankit_predictions(work, preds)
        return preds


class _TeamPriorModel:
    """Tier-0 'Guessing' baseline: predicts solely from each constructor lineage's historical mean target."""

    def __init__(self, target_kind: TargetKind) -> None:
        self.target_col = "quali_time_delta" if target_kind == "quali" else "race_position"
        self.lineage_means_: dict[str, float] = {}
        self.team_means_: dict[str, float] = {}
        self.global_mean_: float = 0.0

    def fit(self, df: pd.DataFrame) -> "_TeamPriorModel":
        train = df.dropna(subset=[self.target_col]).copy()
        if len(train) == 0:
            self.global_mean_ = 0.0
            self.lineage_means_ = {}
            self.team_means_ = {}
            return self
        self.global_mean_ = float(train[self.target_col].mean())
        lineages = _resolve_lineage_series(train)
        train = train.assign(_lineage_id=lineages)
        known = train[~train["_lineage_id"].str.startswith("unknown_") & (train["_lineage_id"] != "")]
        self.lineage_means_ = {
            str(k): float(v)
            for k, v in known.groupby("_lineage_id")[self.target_col].mean().items()
        }
        self.team_means_ = dict(self.lineage_means_)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if len(df) == 0:
            return np.array([], dtype=float)
        lineages = _resolve_lineage_series(df)
        return np.array(
            [
                self.global_mean_
                if (not lin or lin.startswith("unknown_"))
                else self.lineage_means_.get(lin, self.global_mean_)
                for lin in lineages
            ],
            dtype=float,
        )


class _HierarchicalPriorModel:
    """Tier-0 online prior: cleanly passes through causal cross-year `hierarchical_prior_score`."""

    def __init__(self, target_kind: TargetKind, **_: Any) -> None:
        self.target_kind = target_kind
        self.prefix = "quali_" if target_kind == "quali" else "race_"

    def fit(self, df: pd.DataFrame) -> "_HierarchicalPriorModel":
        # Strictly zero-leakage: all cross-year & within-season state is computed causally in compute_hierarchical_features.
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        score_col = f"{self.prefix}hierarchical_prior_score"
        work = df if score_col in df.columns else compute_hierarchical_features(df)
        return pd.to_numeric(work[score_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)


PROB_METRIC_COLS: tuple[str, ...] = (
    "brier_win",
    "brier_top3",
    "brier_top10",
    "log_loss_win",
    "order_log_score",
)

PROB_OUTPUT_COLS: tuple[str, ...] = (
    "p_win",
    "p_top3",
    "p_top10",
    "p_top15",
    "rank_hdi_low",
    "rank_hdi_high",
    "rank_p10",
    "rank_p25",
    "rank_p50",
    "rank_p75",
    "rank_p90",
)


class _CausalAttritionAdapter:
    """Causal adapter wrapping `HierarchicalAttritionModel` with teammate practice imputation & grid fallback."""

    def __init__(
        self,
        target_kind: TargetKind,
        mode: Literal["pure_history", "covariate"] = "pure_history",
        *,
        hierarchical: bool = True,
        predict_n_sims: int = 2000,
        random_state: int = 42,
    ) -> None:
        self.target_kind = target_kind
        self.mode: Literal["pure_history", "covariate"] = mode
        self.hierarchical = bool(hierarchical)
        self.pos_col = "quali_position" if target_kind == "quali" else "race_position"
        if mode == "covariate":
            if target_kind == "quali":
                self.feature_cols = list(BASE_QUALI_FEATURES)
            elif target_kind == "race_post_quali":
                self.feature_cols = list(POST_QUALI_RACE_FEATURES)
            else:
                self.feature_cols = list(BASE_RACE_FEATURES)
        else:
            self.feature_cols = []
        self.predict_n_sims = int(predict_n_sims)
        self.random_state = int(random_state)
        self.model_: HierarchicalAttritionModel | None = None
        self._has_grid_in_train: bool = False

    def _prepare_frame(self, df: pd.DataFrame, *, fit_mode: bool) -> pd.DataFrame:
        if self.mode != "covariate" or not self.feature_cols:
            return df
        work = apply_teammate_practice_imputation(df, self.feature_cols)
        if "grid_position" in self.feature_cols:
            has_grid = (
                "grid_position" in work.columns
                and pd.to_numeric(work["grid_position"], errors="coerce").notna().any()
            )
            if fit_mode:
                self._has_grid_in_train = bool(has_grid)
            if has_grid:
                g = pd.to_numeric(work["grid_position"], errors="coerce")
                if "quali_position" in work.columns:
                    work["grid_position"] = g.combine_first(pd.to_numeric(work["quali_position"], errors="coerce"))
                else:
                    work["grid_position"] = g
            elif not fit_mode and self._has_grid_in_train and "quali_position" in work.columns:
                work["grid_position"] = pd.to_numeric(work["quali_position"], errors="coerce")
        return work

    def fit(
        self,
        df: pd.DataFrame,
        *,
        reference_date: str | pd.Timestamp | None = None,
        reference_year: int | None = None,
    ) -> "_CausalAttritionAdapter":
        work = self._prepare_frame(df, fit_mode=True)
        actual_mode: Literal["pure_history", "covariate"] = self.mode
        actual_cols: list[str] | None = None
        if self.mode == "covariate":
            valid_cols: list[str] = []
            for col in self.feature_cols:
                if col in work.columns:
                    vals = pd.to_numeric(work[col], errors="coerce")
                    if vals.notna().any() and float(vals.std(skipna=True) or 0.0) > 1e-12:
                        valid_cols.append(col)
            if valid_cols:
                actual_cols = valid_cols
            else:
                actual_mode = "pure_history"
                actual_cols = None

        self.model_ = HierarchicalAttritionModel(
            mode=actual_mode,
            hierarchical=self.hierarchical,
            feature_cols=actual_cols,
            predict_n_sims=self.predict_n_sims,
            random_state=self.random_state,
        ).fit(
            work,
            target_col=self.pos_col,
            reference_date=reference_date,
            reference_year=reference_year,
        )
        return self

    def simulate_weekend(
        self,
        weekend_df: pd.DataFrame,
        *,
        target_year: int | None = None,
        round_num: int | None = None,
    ) -> AttritionRaceForecast:
        if self.model_ is None:
            raise RuntimeError("_CausalAttritionAdapter must be fitted before simulate_weekend().")
        work = self._prepare_frame(weekend_df, fit_mode=False)
        if target_year is not None and round_num is not None:
            seed = self.random_state + int(target_year) * 1000 + int(round_num)
        else:
            seed = self.random_state
        return self.model_.simulate_race(
            work,
            target_year=target_year,
            n_sims=self.predict_n_sims,
            rng=seed,
        )

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("_CausalAttritionAdapter must be fitted before predict().")
        work = self._prepare_frame(df, fit_mode=False)
        return self.model_.predict(work)


def _make_pooled_hierarchical_model(
    target_kind: TargetKind,
    *,
    target_transform: TargetTransform = "raw",
) -> PooledInteractionModel:
    """Build Pooled Track-Interaction ElasticNet augmented with causal nested priors."""
    if target_kind == "quali":
        base_feats = list(BASE_QUALI_FEATURES) + list(HIERARCHICAL_QUALI_PRIOR_FEATURES)
        pairs = INTERACTION_PAIRS_QUALI
    elif target_kind == "race_post_quali":
        base_feats = list(POST_QUALI_RACE_FEATURES) + list(HIERARCHICAL_RACE_PRIOR_FEATURES)
        pairs = INTERACTION_PAIRS_RACE_POST_QUALI
    else:
        base_feats = list(BASE_RACE_FEATURES) + list(HIERARCHICAL_RACE_PRIOR_FEATURES)
        pairs = INTERACTION_PAIRS_RACE
    return PooledInteractionModel(
        target_kind=target_kind,
        regularizer="elasticnet",
        base_features=base_feats,
        interaction_pairs=pairs,
        target_transform=target_transform,
    )


@dataclass
class BacktestSummary:
    """Aggregated cross-validation comparison across models."""

    summary_table: pd.DataFrame
    per_weekend_metrics: pd.DataFrame
    oof_predictions: pd.DataFrame


@dataclass
class CausalBacktestBundle:
    """Strictly causal forward-chaining evaluation bundle separating 2023-2025 vs 2026 stress test."""

    summary_table: pd.DataFrame
    stress_test_2026_summary: pd.DataFrame
    classified_summary_table: pd.DataFrame
    classified_stress_2026_summary: pd.DataFrame
    per_weekend_metrics: pd.DataFrame
    predictions: pd.DataFrame
    target_kind: TargetKind = "quali"
    eval_years: tuple[int, ...] = (2023, 2024, 2025)
    stress_test_years: tuple[int, ...] = (2026,)

    @property
    def oof_predictions(self) -> pd.DataFrame:
        return self.predictions


def compute_weekend_ranking_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    actual_pos: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute MAE, Spearman rho, Kendall tau, mean position error, and Top-K hit rates.

    Separates `rank_mask` (requiring finite `actual_pos` and `y_pred`) from `mae_mask`
    (requiring finite `y_true` and `y_pred`) so Q1 non-qualifiers with `NaN` lap times
    remain included in rank metrics whenever `quali_position` is finite.
    """
    yt_arr = np.asarray(y_true, dtype=float)
    yp_arr = np.asarray(y_pred, dtype=float)
    mae_mask = np.isfinite(yt_arr) & np.isfinite(yp_arr)

    if actual_pos is not None:
        ap_arr = np.asarray(actual_pos, dtype=float)
        rank_mask = np.isfinite(ap_arr) & np.isfinite(yp_arr)
        true_for_rank = ap_arr[rank_mask]
    else:
        rank_mask = mae_mask
        true_for_rank = yt_arr[rank_mask]

    if int(rank_mask.sum()) < 3:
        return {
            "mae": np.nan,
            "spearman_rho": np.nan,
            "kendall_tau": np.nan,
            "mean_pos_error": np.nan,
            "top3_hits": np.nan,
            "top10_hits": np.nan,
            "p1_hit": np.nan,
            "n_drivers": float(rank_mask.sum()),
        }

    mae = (
        float(np.mean(np.abs(yt_arr[mae_mask] - yp_arr[mae_mask])))
        if int(mae_mask.sum()) >= 1
        else np.nan
    )

    yp = yp_arr[rank_mask]
    pred_rank = pd.Series(yp).rank(method="first").to_numpy()
    true_rank = pd.Series(true_for_rank).rank(method="first").to_numpy()

    rho = float(spearmanr(true_rank, pred_rank).statistic)
    tau = float(kendalltau(true_rank, pred_rank).statistic)
    mpe = float(np.mean(np.abs(true_rank - pred_rank)))

    pred_top3 = set(np.argsort(pred_rank)[:3])
    true_top3 = set(np.argsort(true_rank)[:3])
    top3_hits = float(len(pred_top3 & true_top3)) / 3.0

    k10 = min(10, len(pred_rank))
    pred_top10 = set(np.argsort(pred_rank)[:k10])
    true_top10 = set(np.argsort(true_rank)[:k10])
    top10_hits = float(len(pred_top10 & true_top10)) / float(k10)

    p1_hit = float(int(np.argmin(pred_rank) == np.argmin(true_rank)))

    return {
        "mae": mae,
        "spearman_rho": rho,
        "kendall_tau": tau,
        "mean_pos_error": mpe,
        "top3_hits": top3_hits,
        "top10_hits": top10_hits,
        "p1_hit": p1_hit,
        "n_drivers": float(len(yp)),
    }


def _baseline_predictions(test_df: pd.DataFrame, target_kind: TargetKind) -> np.ndarray:
    """Simple baseline: FP pace rank (pre-Quali) or post-penalty Starting Grid (post-Quali)."""
    if target_kind == "quali":
        if "quali_pace_delta" in test_df.columns:
            vals = pd.to_numeric(test_df["quali_pace_delta"], errors="coerce")
        elif "best_lap_delta" in test_df.columns:
            vals = pd.to_numeric(test_df["best_lap_delta"], errors="coerce")
        else:
            vals = pd.Series(0.0, index=test_df.index, dtype=float)
        return vals.fillna(0.0).to_numpy(dtype=float)

    if target_kind == "race_post_quali":
        gp = (
            pd.to_numeric(test_df["grid_position"], errors="coerce")
            if "grid_position" in test_df.columns
            else pd.Series(np.nan, index=test_df.index, dtype=float)
        )
        qp = (
            pd.to_numeric(test_df["quali_position"], errors="coerce")
            if "quali_position" in test_df.columns
            else pd.Series(np.nan, index=test_df.index, dtype=float)
        )
        lr_vals = (
            pd.to_numeric(test_df["long_run_pace_delta"], errors="coerce")
            if "long_run_pace_delta" in test_df.columns
            else pd.Series(0.0, index=test_df.index, dtype=float)
        )
        lr_rank = lr_vals.rank(method="first")
        return gp.combine_first(qp).fillna(lr_rank).to_numpy(dtype=float)

    # Pre-Quali race: use long_run_pace_delta where available, fallback to quali_pace_delta
    lr = (
        pd.to_numeric(test_df["long_run_pace_delta"], errors="coerce")
        if "long_run_pace_delta" in test_df.columns
        else pd.Series(np.nan, index=test_df.index, dtype=float)
    )
    qp = (
        pd.to_numeric(test_df["quali_pace_delta"], errors="coerce")
        if "quali_pace_delta" in test_df.columns
        else pd.Series(0.0, index=test_df.index, dtype=float)
    )
    pace = lr.fillna(qp).fillna(0.0)
    return pace.rank(method="first").to_numpy(dtype=float)


def _resolve_race_masks(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Identify DNS starters and classified finishers robustly across FastF1/OpenF1 schemas."""
    pos_ok = (
        pd.to_numeric(df["race_position"], errors="coerce").notna()
        if "race_position" in df.columns
        else pd.Series(False, index=df.index, dtype=bool)
    )
    if "race_status" in df.columns:
        raw_status = df["race_status"]
        st = raw_status.fillna("").astype(str).str.strip().str.upper()
        has_status = raw_status.notna() & (st != "") & (st != "NAN") & (st != "NONE")
        is_dns = st.isin({"DNS", "DID NOT START", "WD", "WITHDRAWN"})
        status_cls = st.isin({"FINISHED", "CLASSIFIED"}) | st.str.startswith("+") | st.str.contains("LAP", na=False)
        inferred_cls = pd.Series(np.where(has_status, status_cls, pos_ok), index=df.index, dtype=bool)
    else:
        is_dns = pd.Series(False, index=df.index, dtype=bool)
        inferred_cls = pos_ok.copy()

    if "race_classified" in df.columns:
        rc = df["race_classified"]
        has_rc = rc.notna()
        explicit_cls = rc.fillna(False).astype(bool)
        is_classified = pd.Series(np.where(has_rc, explicit_cls, inferred_cls), index=df.index, dtype=bool)
    else:
        is_classified = inferred_cls

    is_classified = is_classified & (~is_dns) & pos_ok
    return is_dns, is_classified


def _build_model_specs(
    target_kind: TargetKind,
    *,
    min_circuit_samples: int,
    target_transform: TargetTransform,
    include_probabilistic: bool = False,
) -> dict[str, Any]:
    baseline_name = "quali_grid_baseline" if target_kind == "race_post_quali" else "fp_pace_baseline"
    all_base_feats = (
        list(BASE_QUALI_FEATURES)
        if target_kind == "quali"
        else (list(POST_QUALI_RACE_FEATURES) if target_kind == "race_post_quali" else list(BASE_RACE_FEATURES))
    )
    reg_transform: TargetTransform = target_transform if target_kind != "quali" else "raw"
    specs: dict[str, Any] = {
        "random_shuffle": "random",
        "team_prior_baseline": lambda: _TeamPriorModel(target_kind=target_kind),
        "hierarchical_prior_baseline": lambda: _HierarchicalPriorModel(target_kind=target_kind),
        baseline_name: None,
        "global_pace_ridge": lambda: _GlobalLinearModel(
            target_kind=target_kind,
            feature_cols=PACE_ONLY_FEATURES[target_kind],
            target_transform=reg_transform,
        ),
        "global_all_ridge": lambda: _GlobalLinearModel(
            target_kind=target_kind,
            feature_cols=all_base_feats,
            target_transform=reg_transform,
        ),
        "pooled_interaction_ridge": lambda: PooledInteractionModel(
            target_kind=target_kind,
            regularizer="ridge",
            target_transform=reg_transform,
        ),
        "pooled_interaction_elasticnet": lambda: PooledInteractionModel(
            target_kind=target_kind,
            regularizer="elasticnet",
            target_transform=reg_transform,
        ),
        "pooled_hierarchical_elasticnet": lambda: _make_pooled_hierarchical_model(
            target_kind,
            target_transform=reg_transform,
        ),
        "within_track_ridge": lambda: WithinTrackModel(
            target_kind=target_kind,
            regularizer="ridge",
            min_circuit_samples=min_circuit_samples,
            target_transform=reg_transform,
        ),
        "within_track_elasticnet": lambda: WithinTrackModel(
            target_kind=target_kind,
            regularizer="elasticnet",
            min_circuit_samples=min_circuit_samples,
            target_transform=reg_transform,
        ),
        "global_gbr": lambda: _GlobalGBRModel(
            target_kind=target_kind,
            target_transform=reg_transform,
        ),
    }
    if include_probabilistic:
        specs["attrition_pure_history"] = lambda: _CausalAttritionAdapter(
            target_kind=target_kind,
            mode="pure_history",
            hierarchical=True,
        )
        specs["attrition_covariate"] = lambda: _CausalAttritionAdapter(
            target_kind=target_kind,
            mode="covariate",
            hierarchical=True,
        )
    return specs


def _enrich_summary_metadata(summary: pd.DataFrame) -> pd.DataFrame:
    summary["tier"] = summary["model"].map(lambda m: int(MODEL_METADATA.get(str(m), {}).get("tier", 2)))
    summary["tier_label"] = summary["model"].map(lambda m: str(MODEL_METADATA.get(str(m), {}).get("tier_label", "")))
    summary["label"] = summary["model"].map(lambda m: str(MODEL_METADATA.get(str(m), {}).get("label", m)))
    summary["hypothesis"] = summary["model"].map(lambda m: str(MODEL_METADATA.get(str(m), {}).get("hypothesis", "")))
    summary["is_primary_baseline"] = summary["model"].map(
        lambda m: bool(MODEL_METADATA.get(str(m), {}).get("is_primary_baseline", False))
    )
    return summary


def _aggregate_summary_table(per_weekend: pd.DataFrame) -> pd.DataFrame:
    base_cols = ["mae", "spearman_rho", "kendall_tau", "mean_pos_error", "top3_hits", "top10_hits", "p1_hit"]
    if len(per_weekend) == 0:
        cols = ["model"] + base_cols + list(PROB_METRIC_COLS) + ["n_weekends", "tier", "tier_label", "label", "hypothesis", "is_primary_baseline"]
        return pd.DataFrame(columns=cols)

    prob_cols = [c for c in PROB_METRIC_COLS if c in per_weekend.columns]
    agg_cols = base_cols + prob_cols
    summary = per_weekend.groupby("model", as_index=False)[agg_cols].mean()
    n_wk = (
        per_weekend.groupby("model", as_index=False)["spearman_rho"]
        .count()
        .rename(columns={"spearman_rho": "n_weekends"})
    )
    summary = (
        summary.merge(n_wk, on="model", how="left")
        .sort_values("spearman_rho", ascending=False)
        .reset_index(drop=True)
    )
    return _enrich_summary_metadata(summary)


def _simulate_probabilistic_subset(
    model: _CausalAttritionAdapter,
    test_df: pd.DataFrame,
    subset_df: pd.DataFrame,
    wk_group_cols: list[str],
    test_year: int,
    preds: np.ndarray,
    prob_arrays: dict[str, np.ndarray],
    weekend_forecasts: dict[tuple[int, str], AttritionRaceForecast],
) -> None:
    """Simulate every weekend in `subset_df` and scatter `expected_rank` + probabilities."""
    for gkey, idx in subset_df.groupby(wk_group_cols, sort=True).groups.items():
        r_num = int(gkey[0]) if isinstance(gkey, tuple) else 0
        ckey = str(gkey[-1]) if isinstance(gkey, tuple) else str(gkey)
        sub = test_df.loc[idx]
        fc = model.simulate_weekend(sub, target_year=test_year, round_num=r_num)
        weekend_forecasts[(r_num, ckey)] = fc
        pos_idx = test_df.index.get_indexer(idx)
        preds[pos_idx] = fc.driver_probs["expected_rank"].to_numpy(dtype=float)
        for pcol in PROB_OUTPUT_COLS:
            prob_arrays[pcol][pos_idx] = fc.driver_probs[pcol].to_numpy(dtype=float)


def _score_weekend_predictions(
    *,
    metric_rows: list[dict[str, object]],
    sub: pd.DataFrame,
    sub_preds: np.ndarray,
    model_name: str,
    test_year: int,
    round_num: int,
    ckey: str,
    target_kind: TargetKind,
    target_col: str,
    pos_col: str,
    split_label: str | None = None,
    forecast: AttritionRaceForecast | None = None,
) -> None:
    nan_prob_metrics = {c: np.nan for c in PROB_METRIC_COLS}

    if target_kind == "quali":
        y_true = sub[target_col].to_numpy(dtype=float) if target_col in sub.columns else np.full(len(sub), np.nan)
        act_pos = sub[pos_col].to_numpy(dtype=float) if pos_col in sub.columns else None
        m: dict[str, object] = dict(compute_weekend_ranking_metrics(y_true, sub_preds, act_pos))
        if forecast is not None and act_pos is not None:
            prob_sc = score_race_probabilities(forecast, act_pos)
            m.update({c: prob_sc.get(c, np.nan) for c in PROB_METRIC_COLS})
        else:
            m.update(nan_prob_metrics)
        m.update(
            {
                "model": model_name,
                "year": int(test_year),
                "round_num": int(round_num),
                "circuit_key": str(ckey),
                "eval_subset": "quali_all",
            }
        )
        if split_label is not None:
            m["split"] = split_label
        metric_rows.append(m)
        return

    # Dual Race evaluation: all_starters + classified_finishers
    y_true = sub[target_col].to_numpy(dtype=float)
    act_pos = sub[pos_col].to_numpy(dtype=float) if pos_col in sub.columns else None
    m_all: dict[str, object] = dict(compute_weekend_ranking_metrics(y_true, sub_preds, act_pos))
    if forecast is not None and act_pos is not None:
        prob_sc = score_race_probabilities(forecast, act_pos)
        m_all.update({c: prob_sc.get(c, np.nan) for c in PROB_METRIC_COLS})
    else:
        m_all.update(nan_prob_metrics)
    m_all.update(
        {
            "model": model_name,
            "year": int(test_year),
            "round_num": int(round_num),
            "circuit_key": str(ckey),
            "eval_subset": "all_starters",
        }
    )
    if split_label is not None:
        m_all["split"] = split_label
    metric_rows.append(m_all)

    if "_is_classified" in sub.columns:
        cls_mask = sub["_is_classified"].to_numpy(dtype=bool)
        if int(cls_mask.sum()) >= 5:
            sub_cls = sub.iloc[cls_mask]
            cls_preds = sub_preds[cls_mask]
            cls_ranks = (
                pd.to_numeric(sub_cls[pos_col], errors="coerce")
                .rank(method="first")
                .to_numpy(dtype=float)
            )
            m_cls: dict[str, object] = dict(compute_weekend_ranking_metrics(cls_ranks, cls_preds, cls_ranks))
            if forecast is not None:
                fc_cls = AttritionRaceForecast(
                    driver_probs=forecast.driver_probs.iloc[cls_mask].reset_index(drop=True),
                    sim_orders=forecast.sim_orders,
                    sim_ranks=forecast.sim_ranks,
                    theta_draws=forecast.theta_draws[:, cls_mask] if forecast.theta_draws is not None else None,
                    target_year=forecast.target_year,
                    n_sims=forecast.n_sims,
                )
                prob_cls = score_race_probabilities(fc_cls, cls_ranks)
                m_cls.update({c: prob_cls.get(c, np.nan) for c in PROB_METRIC_COLS})
            else:
                m_cls.update(nan_prob_metrics)
            m_cls.update(
                {
                    "model": model_name,
                    "year": int(test_year),
                    "round_num": int(round_num),
                    "circuit_key": str(ckey),
                    "eval_subset": "classified_finishers",
                }
            )
            if split_label is not None:
                m_cls["split"] = split_label
            metric_rows.append(m_cls)


def evaluate_models_causal(
    dataset: pd.DataFrame,
    target_kind: TargetKind = "quali",
    eval_years: Sequence[int] = (2023, 2024, 2025),
    stress_test_years: Sequence[int] = (2026,),
    min_circuit_samples: int = 25,
    within_season_online: bool = False,
    use_rankit_target: bool = True,
    train_on_classified_only: bool = True,
) -> CausalBacktestBundle:
    """Run strictly causal expanding-window forward-chaining evaluation (`train_year < test_year`).

    Evaluates `eval_years` separately from `stress_test_years` (2026 regulation break),
    retains Q1 non-qualifiers on Qualifying via `rank_mask`, and computes dual race
    metrics (`all_starters` excluding DNS, plus `classified_finishers` re-ranked over >=5 cars).
    """
    target_col = "quali_time_delta" if target_kind == "quali" else "race_position"
    pos_col = "quali_position" if target_kind == "quali" else "race_position"

    enriched = compute_hierarchical_features(dataset)
    enriched["round_num"] = ensure_round_num_column(enriched)

    if target_kind == "quali":
        if pos_col in enriched.columns:
            keep_mask = pd.to_numeric(enriched[pos_col], errors="coerce").notna()
        else:
            keep_mask = pd.to_numeric(enriched[target_col], errors="coerce").notna()
        df = enriched[keep_mask].copy()
    else:
        is_dns, is_classified = _resolve_race_masks(enriched)
        enriched = enriched.copy()
        enriched["_is_dns"] = is_dns
        enriched["_is_classified"] = is_classified
        pos_valid = pd.to_numeric(enriched[pos_col], errors="coerce").notna()
        df = enriched[pos_valid & (~enriched["_is_dns"])].copy()

    avail_years = set(df["year"].dropna().astype(int).unique())
    stress_set = {int(y) for y in stress_test_years}
    year_splits: list[tuple[int, str]] = []
    for y in sorted({int(y) for y in eval_years} | stress_set):
        if y in avail_years:
            year_splits.append((y, "stress_test" if y in stress_set else "eval"))

    reg_transform: TargetTransform = "rankit" if (use_rankit_target and target_kind != "quali") else "raw"
    model_specs = _build_model_specs(
        target_kind,
        min_circuit_samples=min_circuit_samples,
        target_transform=reg_transform,
        include_probabilistic=True,
    )

    metric_rows: list[dict[str, object]] = []
    pred_frames: list[pd.DataFrame] = []
    rng = np.random.default_rng(42)

    for test_year, split_label in year_splits:
        prior_df = df[df["year"].astype(int) < test_year].copy()
        test_df = df[df["year"].astype(int) == test_year].copy().reset_index(drop=True)
        if len(prior_df) < 15 or len(test_df) == 0:
            continue

        pred_cols = [
            "year",
            "round_num",
            "circuit_key",
            "event_name",
            "Driver",
            "Team",
            "constructor_lineage_id",
            "quali_time_delta",
            "quali_position",
            "grid_position",
            "race_position",
            "race_status",
            "race_classified",
        ]
        pred_cols = [c for c in pred_cols if c in test_df.columns]
        year_preds = test_df[pred_cols].copy()
        year_preds["split"] = split_label
        if "_is_classified" in test_df.columns:
            year_preds["is_classified"] = test_df["_is_classified"].to_numpy(dtype=bool)

        wk_group_cols = ["round_num", "circuit_key"] if "round_num" in test_df.columns else ["circuit_key"]

        for model_name, factory in model_specs.items():
            if factory == "random":
                for gkey, idx in test_df.groupby(wk_group_cols, sort=True).groups.items():
                    r_num = int(gkey[0]) if isinstance(gkey, tuple) else 0
                    ckey = str(gkey[-1]) if isinstance(gkey, tuple) else str(gkey)
                    sub = test_df.loc[idx]
                    n_sub = len(sub)

                    # All starters / Quali full field
                    y_true = sub[target_col].to_numpy(dtype=float) if target_col in sub.columns else np.full(n_sub, np.nan)
                    act_pos = sub[pos_col].to_numpy(dtype=float) if pos_col in sub.columns else None
                    mc = [
                        compute_weekend_ranking_metrics(y_true, rng.permutation(n_sub).astype(float), act_pos)
                        for _ in range(50)
                    ]
                    mc_df = pd.DataFrame(mc)
                    m = {col: float(mc_df[col].mean()) for col in mc_df.columns}
                    m.update({c: np.nan for c in PROB_METRIC_COLS})
                    m.update(
                        {
                            "model": model_name,
                            "year": int(test_year),
                            "round_num": r_num,
                            "circuit_key": ckey,
                            "eval_subset": "quali_all" if target_kind == "quali" else "all_starters",
                            "split": split_label,
                        }
                    )
                    metric_rows.append(m)

                    if target_kind != "quali" and "_is_classified" in sub.columns:
                        cls_mask = sub["_is_classified"].to_numpy(dtype=bool)
                        n_cls = int(cls_mask.sum())
                        if n_cls >= 5:
                            sub_cls = sub.iloc[cls_mask]
                            cls_ranks = (
                                pd.to_numeric(sub_cls[pos_col], errors="coerce")
                                .rank(method="first")
                                .to_numpy(dtype=float)
                            )
                            mc_cls = [
                                compute_weekend_ranking_metrics(cls_ranks, rng.permutation(n_cls).astype(float), cls_ranks)
                                for _ in range(50)
                            ]
                            mc_cls_df = pd.DataFrame(mc_cls)
                            m_cls = {col: float(mc_cls_df[col].mean()) for col in mc_cls_df.columns}
                            m_cls.update({c: np.nan for c in PROB_METRIC_COLS})
                            m_cls.update(
                                {
                                    "model": model_name,
                                    "year": int(test_year),
                                    "round_num": r_num,
                                    "circuit_key": ckey,
                                    "eval_subset": "classified_finishers",
                                    "split": split_label,
                                }
                            )
                            metric_rows.append(m_cls)
                continue

            weekend_forecasts: dict[tuple[int, str], AttritionRaceForecast] = {}
            if model_name in {"attrition_pure_history", "attrition_covariate"}:
                preds = np.full(len(test_df), np.nan, dtype=float)
                prob_arrays = {c: np.full(len(test_df), np.nan, dtype=float) for c in PROB_OUTPUT_COLS}
                # Pure-history a.tw always updates causally after each prior round (just like hierarchical_prior_baseline);
                # covariate a.tw fits on train_year < test_year unless within_season_online=True.
                sequential_online = model_name == "attrition_pure_history" or within_season_online
                if not sequential_online:
                    ref_ts = resolve_race_timestamps(test_df).min()
                    model = factory().fit(prior_df, reference_date=ref_ts, reference_year=test_year)
                    _simulate_probabilistic_subset(
                        model, test_df, test_df, wk_group_cols, test_year, preds, prob_arrays, weekend_forecasts
                    )
                else:
                    for r_val in sorted(test_df["round_num"].unique()):
                        r_int = int(r_val)
                        te_r = test_df[test_df["round_num"] == r_int]
                        tr_exp = pd.concat(
                            [prior_df, test_df[test_df["round_num"] < r_int]],
                            ignore_index=True,
                        )
                        ref_ts = resolve_race_timestamps(te_r).iloc[0]
                        model = factory().fit(tr_exp, reference_date=ref_ts, reference_year=test_year)
                        _simulate_probabilistic_subset(
                            model, test_df, te_r, wk_group_cols, test_year, preds, prob_arrays, weekend_forecasts
                        )

                for pcol in PROB_OUTPUT_COLS:
                    year_preds[f"{model_name}_{pcol}"] = prob_arrays[pcol]
            elif factory is None:
                preds = np.full(len(test_df), np.nan, dtype=float)
                for _, idx in test_df.groupby(wk_group_cols, sort=True).groups.items():
                    preds[np.asarray(list(idx), dtype=int)] = _baseline_predictions(test_df.loc[idx], target_kind)
            elif not within_season_online:
                train_fit = prior_df
                if target_kind != "quali" and train_on_classified_only and "_is_classified" in prior_df.columns:
                    cls_train = prior_df[prior_df["_is_classified"]]
                    if len(cls_train) >= 15:
                        train_fit = cls_train
                model = factory()
                model.fit(train_fit)
                preds = model.predict(test_df)
            else:
                preds = np.full(len(test_df), np.nan, dtype=float)
                for r_val in sorted(test_df["round_num"].unique()):
                    r_int = int(r_val)
                    te_mask = test_df["round_num"] == r_int
                    te_r = test_df[te_mask]
                    tr_exp = pd.concat(
                        [prior_df, test_df[test_df["round_num"] < r_int]],
                        ignore_index=True,
                    )
                    if target_kind != "quali" and train_on_classified_only and "_is_classified" in tr_exp.columns:
                        cls_train = tr_exp[tr_exp["_is_classified"]]
                        if len(cls_train) >= 15:
                            tr_exp = cls_train
                    model = factory()
                    model.fit(tr_exp)
                    preds[te_mask.to_numpy()] = model.predict(te_r)

            year_preds[f"pred_{model_name}"] = preds

            for gkey, idx in test_df.groupby(wk_group_cols, sort=True).groups.items():
                r_num = int(gkey[0]) if isinstance(gkey, tuple) else 0
                ckey = str(gkey[-1]) if isinstance(gkey, tuple) else str(gkey)
                sub = test_df.loc[idx]
                sub_preds = preds[np.asarray(list(idx), dtype=int)]
                _score_weekend_predictions(
                    metric_rows=metric_rows,
                    sub=sub,
                    sub_preds=sub_preds,
                    model_name=model_name,
                    test_year=test_year,
                    round_num=r_num,
                    ckey=ckey,
                    target_kind=target_kind,
                    target_col=target_col,
                    pos_col=pos_col,
                    split_label=split_label,
                    forecast=weekend_forecasts.get((r_num, ckey)),
                )

        for pcol in PROB_OUTPUT_COLS:
            cov_col = f"attrition_covariate_{pcol}"
            ph_col = f"attrition_pure_history_{pcol}"
            if cov_col in year_preds.columns:
                year_preds[pcol] = year_preds[cov_col]
            elif ph_col in year_preds.columns:
                year_preds[pcol] = year_preds[ph_col]

        pred_frames.append(year_preds)

    per_weekend = pd.DataFrame(metric_rows)
    preds_df = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()

    primary_subset = "quali_all" if target_kind == "quali" else "all_starters"
    if len(per_weekend) > 0:
        eval_pw = per_weekend[(per_weekend["split"] == "eval") & (per_weekend["eval_subset"] == primary_subset)]
        stress_pw = per_weekend[(per_weekend["split"] == "stress_test") & (per_weekend["eval_subset"] == primary_subset)]
        summary_table = _aggregate_summary_table(eval_pw)
        stress_summary = _aggregate_summary_table(stress_pw)
        if target_kind != "quali":
            cls_eval_pw = per_weekend[
                (per_weekend["split"] == "eval") & (per_weekend["eval_subset"] == "classified_finishers")
            ]
            cls_stress_pw = per_weekend[
                (per_weekend["split"] == "stress_test") & (per_weekend["eval_subset"] == "classified_finishers")
            ]
            cls_summary = _aggregate_summary_table(cls_eval_pw)
            cls_stress_summary = _aggregate_summary_table(cls_stress_pw)
        else:
            cls_summary = pd.DataFrame()
            cls_stress_summary = pd.DataFrame()
    else:
        summary_table = _aggregate_summary_table(per_weekend)
        stress_summary = _aggregate_summary_table(per_weekend)
        cls_summary = pd.DataFrame()
        cls_stress_summary = pd.DataFrame()

    return CausalBacktestBundle(
        summary_table=summary_table,
        stress_test_2026_summary=stress_summary,
        classified_summary_table=cls_summary,
        classified_stress_2026_summary=cls_stress_summary,
        per_weekend_metrics=per_weekend,
        predictions=preds_df,
        target_kind=target_kind,
        eval_years=tuple(int(y) for y in eval_years),
        stress_test_years=tuple(int(y) for y in stress_test_years),
    )


def evaluate_models_loyo(
    dataset: pd.DataFrame,
    target_kind: TargetKind = "quali",
    min_circuit_samples: int = 25,
) -> BacktestSummary:
    """Run Leave-One-Year-Out cross-validation comparing Baseline, Circuit-Specific, and Pooled Interaction."""
    target_col = "quali_time_delta" if target_kind == "quali" else "race_position"
    pos_col = "quali_position" if target_kind == "quali" else "race_position"

    enriched = compute_hierarchical_features(dataset)
    if target_kind == "quali":
        if pos_col in enriched.columns:
            keep_mask = pd.to_numeric(enriched[pos_col], errors="coerce").notna()
        else:
            keep_mask = pd.to_numeric(enriched[target_col], errors="coerce").notna()
        df = enriched[keep_mask].copy()
    else:
        is_dns, _ = _resolve_race_masks(enriched)
        pos_valid = pd.to_numeric(enriched[pos_col], errors="coerce").notna()
        df = enriched[pos_valid & (~is_dns)].copy()

    years = sorted(df["year"].dropna().astype(int).unique())
    if len(years) < 2:
        raise ValueError(f"Need at least 2 years for LOYO evaluation; found {years}.")

    model_specs = _build_model_specs(
        target_kind,
        min_circuit_samples=min_circuit_samples,
        target_transform="raw",
    )

    metric_rows: list[dict[str, object]] = []
    oof_frames: list[pd.DataFrame] = []
    rng = np.random.default_rng(42)

    for test_year in years:
        train_df = df[df["year"] != test_year].copy()
        test_df = df[df["year"] == test_year].copy()
        if len(train_df) < 15 or len(test_df) == 0:
            continue

        oof_cols = ["year", "round_num", "circuit_key", "event_name", "Driver", "Team", target_col]
        oof_cols = [c for c in oof_cols if c in test_df.columns]
        year_oof = test_df[oof_cols].copy()
        if pos_col in test_df.columns and pos_col != target_col:
            year_oof[pos_col] = test_df[pos_col]

        for model_name, factory in model_specs.items():
            if factory == "random":
                # Exact Monte Carlo zero-skill guessing floor (50 seeded shuffles per weekend)
                for ckey, idx in test_df.groupby("circuit_key").groups.items():
                    sub = test_df.loc[idx]
                    y_true = sub[target_col].to_numpy(dtype=float) if target_col in sub.columns else np.full(len(sub), np.nan)
                    act_pos = sub[pos_col].to_numpy(dtype=float) if pos_col in sub.columns else None
                    n_sub = len(sub)
                    mc = [
                        compute_weekend_ranking_metrics(y_true, rng.permutation(n_sub).astype(float), act_pos)
                        for _ in range(50)
                    ]
                    mc_df = pd.DataFrame(mc)
                    m = {col: float(mc_df[col].mean()) for col in mc_df.columns}
                    m.update({"model": model_name, "year": int(test_year), "circuit_key": str(ckey)})
                    metric_rows.append(m)
                continue

            if factory is None:
                # Compute baseline per weekend so ranks stay per-event
                preds = np.full(len(test_df), np.nan, dtype=float)
                for _, idx in test_df.groupby("circuit_key").groups.items():
                    preds[test_df.index.get_indexer(idx)] = _baseline_predictions(
                        test_df.loc[idx], target_kind
                    )
            else:
                model = factory()
                model.fit(train_df)
                preds = model.predict(test_df)

            year_oof[f"pred_{model_name}"] = preds

            # Score each circuit-weekend separately
            for ckey, idx in test_df.groupby("circuit_key").groups.items():
                sub = test_df.loc[idx]
                sub_preds = preds[test_df.index.get_indexer(idx)]
                y_true = sub[target_col].to_numpy(dtype=float) if target_col in sub.columns else np.full(len(sub), np.nan)
                act_pos = (
                    sub[pos_col].to_numpy(dtype=float) if pos_col in sub.columns else None
                )
                m = compute_weekend_ranking_metrics(y_true, sub_preds, act_pos)
                m.update(
                    {
                        "model": model_name,
                        "year": int(test_year),
                        "circuit_key": str(ckey),
                    }
                )
                metric_rows.append(m)

        oof_frames.append(year_oof)

    per_weekend = pd.DataFrame(metric_rows)
    oof_df = pd.concat(oof_frames, ignore_index=True) if oof_frames else pd.DataFrame()

    agg_cols = ["mae", "spearman_rho", "kendall_tau", "mean_pos_error", "top3_hits", "top10_hits", "p1_hit"]
    summary = (
        per_weekend.groupby("model", as_index=False)[agg_cols]
        .mean()
        .sort_values("spearman_rho", ascending=False)
        .reset_index(drop=True)
    )
    summary = _enrich_summary_metadata(summary)
    return BacktestSummary(
        summary_table=summary,
        per_weekend_metrics=per_weekend,
        oof_predictions=oof_df,
    )


ORDER_EFFECT_STAGE_BINS: list[tuple[int, int, str]] = [
    (1, 4, "R1–4"),
    (5, 8, "R5–8"),
    (9, 12, "R9–12"),
    (13, 16, "R13–16"),
    (17, 20, "R17–20"),
    (21, 24, "R21–24"),
]

ORDER_EFFECT_LABELS: dict[str, str] = {
    "hierarchical_prior_baseline": "Hierarchical Prior Only (No FP)",
    "pooled_interaction_elasticnet": "Pooled Interaction ElasticNet (FP Only)",
    "pooled_hierarchical_elasticnet": "Pooled Hierarchical ElasticNet (FP + Prior)",
    "online_expanding_pooled_en": "Online Expanding Hierarchical ElasticNet",
}


def _opt_float(val: Any, digits: int = 4) -> float | None:
    if val is None:
        return None
    fval = float(val)
    if not math.isfinite(fval):
        return None
    return round(fval, digits)


def compute_order_effect(
    dataset: pd.DataFrame,
    target_kind: TargetKind = "quali",
    years: Sequence[int] = (2023, 2024, 2025, 2026),
    use_rankit_target: bool = True,
) -> dict[str, Any]:
    """Evaluate strictly causal within-season Round 1..24 learning curves across 4 model regimes.

    Compares (always enforcing `train_year < test_year` and within-season `r' < r`):
      1. `hierarchical_prior_baseline`: online nested Car + Driver|Car prior only
      2. `pooled_interaction_elasticnet`: frozen prior-year practice telemetry only
      3. `pooled_hierarchical_elasticnet`: frozen prior-year weights + online nested prior
      4. `online_expanding_pooled_en`: true round-by-round expanding-window refit
    """
    target_col = "quali_time_delta" if target_kind == "quali" else "race_position"
    pos_col = "quali_position" if target_kind == "quali" else "race_position"

    enriched = compute_hierarchical_features(dataset)
    enriched["round_num"] = ensure_round_num_column(enriched)
    if target_kind == "quali":
        if pos_col in enriched.columns:
            keep_mask = pd.to_numeric(enriched[pos_col], errors="coerce").notna()
        else:
            keep_mask = pd.to_numeric(enriched[target_col], errors="coerce").notna()
        df = enriched[keep_mask].copy()
    else:
        is_dns, _ = _resolve_race_masks(enriched)
        pos_valid = pd.to_numeric(enriched[pos_col], errors="coerce").notna()
        df = enriched[pos_valid & (~is_dns)].copy()

    avail_years = set(df["year"].dropna().astype(int).unique())
    eval_years = [
        int(y)
        for y in years
        if int(y) in avail_years and len(df[df["year"].astype(int) < int(y)]) >= 15
    ]

    reg_transform: TargetTransform = "rankit" if (use_rankit_target and target_kind != "quali") else "raw"

    metric_rows: list[dict[str, Any]] = []
    for test_year in eval_years:
        train_all = df[df["year"].astype(int) < test_year].copy()
        test_all = df[df["year"].astype(int) == test_year].copy()

        m_prior = _HierarchicalPriorModel(target_kind=target_kind).fit(train_all)
        m_en = PooledInteractionModel(
            target_kind=target_kind,
            regularizer="elasticnet",
            target_transform=reg_transform,
        ).fit(train_all)
        m_hen = _make_pooled_hierarchical_model(target_kind, target_transform=reg_transform).fit(train_all)

        for r_num in sorted(test_all["round_num"].unique()):
            r_int = int(r_num)
            te_r = test_all[test_all["round_num"] == r_int]
            if len(te_r) < 3:
                continue

            y_true = te_r[target_col].to_numpy(dtype=float) if target_col in te_r.columns else np.full(len(te_r), np.nan)
            act_pos = te_r[pos_col].to_numpy(dtype=float) if pos_col in te_r.columns else None

            tr_expanding = pd.concat(
                [train_all, test_all[test_all["round_num"] < r_int]],
                ignore_index=True,
            )
            m_exp = _make_pooled_hierarchical_model(target_kind, target_transform=reg_transform).fit(tr_expanding)

            preds_by_model = {
                "hierarchical_prior_baseline": m_prior.predict(te_r),
                "pooled_interaction_elasticnet": m_en.predict(te_r),
                "pooled_hierarchical_elasticnet": m_hen.predict(te_r),
                "online_expanding_pooled_en": m_exp.predict(te_r),
            }
            for mname, preds in preds_by_model.items():
                met = compute_weekend_ranking_metrics(y_true, preds, act_pos)
                metric_rows.append(
                    {
                        "model": mname,
                        "year": test_year,
                        "round_num": r_int,
                        "circuit_key": str(te_r["circuit_key"].iloc[0]),
                        "spearman_rho": met["spearman_rho"],
                        "mean_pos_error": met["mean_pos_error"],
                    }
                )

    pw = pd.DataFrame(metric_rows)
    model_order = [
        "hierarchical_prior_baseline",
        "pooled_interaction_elasticnet",
        "pooled_hierarchical_elasticnet",
        "online_expanding_pooled_en",
    ]
    curves: list[dict[str, Any]] = []
    for mname in model_order:
        mdf = pw[pw["model"] == mname] if len(pw) > 0 else pd.DataFrame()
        bins_out: list[dict[str, Any]] = []
        for lo, hi, stage_lbl in ORDER_EFFECT_STAGE_BINS:
            sub = mdf[(mdf["round_num"] >= lo) & (mdf["round_num"] <= hi)] if len(mdf) > 0 else pd.DataFrame()
            n_wk = int(sub["spearman_rho"].notna().sum()) if len(sub) > 0 else 0
            bins_out.append(
                {
                    "stage": stage_lbl,
                    "roundMin": lo,
                    "roundMax": hi,
                    "nWeekends": n_wk,
                    "spearmanRho": _opt_float(sub["spearman_rho"].mean()) if n_wk > 0 else None,
                    "meanPosError": _opt_float(sub["mean_pos_error"].mean()) if n_wk > 0 else None,
                }
            )

        rbr_out: list[dict[str, Any]] = []
        if len(mdf) > 0:
            for r_int, rgrp in mdf.groupby("round_num", sort=True):
                n_wk = int(rgrp["spearman_rho"].notna().sum())
                rbr_out.append(
                    {
                        "roundNum": int(r_int),
                        "nWeekends": n_wk,
                        "spearmanRho": _opt_float(rgrp["spearman_rho"].mean()) if n_wk > 0 else None,
                        "meanPosError": _opt_float(rgrp["mean_pos_error"].mean()) if n_wk > 0 else None,
                    }
                )

        valid_m = mdf.dropna(subset=["spearman_rho"]) if len(mdf) > 0 else pd.DataFrame()
        if len(valid_m) >= 3 and valid_m["round_num"].nunique() >= 2 and valid_m["spearman_rho"].std() > 0:
            sp = spearmanr(valid_m["round_num"].to_numpy(dtype=float), valid_m["spearman_rho"].to_numpy(dtype=float))
            r_trend = _opt_float(sp.statistic)
            p_val = _opt_float(sp.pvalue, digits=6)
        else:
            r_trend, p_val = None, None

        early_df = valid_m[valid_m["round_num"] <= 8] if len(valid_m) > 0 else pd.DataFrame()
        late_df = valid_m[valid_m["round_num"] >= 17] if len(valid_m) > 0 else pd.DataFrame()
        early_rho = _opt_float(early_df["spearman_rho"].mean()) if len(early_df) > 0 else None
        late_rho = _opt_float(late_df["spearman_rho"].mean()) if len(late_df) > 0 else None
        delta_le = (
            round(late_rho - early_rho, 4)
            if (early_rho is not None and late_rho is not None)
            else None
        )

        curves.append(
            {
                "model": mname,
                "label": ORDER_EFFECT_LABELS[mname],
                "bins": bins_out,
                "roundByRound": rbr_out,
                "rTrend": r_trend,
                "pValue": p_val,
                "earlyRho": early_rho,
                "lateRho": late_rho,
                "deltaLateMinusEarly": delta_le,
                "overallRho": _opt_float(valid_m["spearman_rho"].mean()) if len(valid_m) > 0 else None,
                "overallMpe": _opt_float(valid_m["mean_pos_error"].mean()) if len(valid_m) > 0 else None,
            }
        )

    return {
        "target": target_kind,
        "years": eval_years,
        "models": curves,
    }


def _weekend_pred_rank_for_driver(
    oof_df: pd.DataFrame,
    year: int,
    circuit_key: str,
    driver: str,
    pred_col: str,
) -> tuple[float | None, int | None]:
    """Return (raw_pred_score, predicted_rank_1_to_N) for `driver` on a single weekend."""
    if len(oof_df) == 0 or pred_col not in oof_df.columns:
        return None, None
    wk = oof_df[(oof_df["year"] == year) & (oof_df["circuit_key"] == circuit_key)].copy()
    if len(wk) == 0 or driver not in set(wk["Driver"].astype(str)):
        return None, None
    wk["_pred"] = pd.to_numeric(wk[pred_col], errors="coerce")
    valid = wk.dropna(subset=["_pred"])
    if len(valid) == 0 or driver not in set(valid["Driver"].astype(str)):
        return None, None
    valid = valid.copy()
    valid["_rank"] = valid["_pred"].rank(method="first").astype(int)
    hit = valid[valid["Driver"].astype(str) == driver].iloc[0]
    return _opt_float(hit["_pred"]), int(hit["_rank"])


def extract_seat_swap_check(
    dataset: pd.DataFrame,
    q_bt: BacktestSummary | CausalBacktestBundle,
    r_bt: BacktestSummary | CausalBacktestBundle,
    rpq_bt: BacktestSummary | CausalBacktestBundle,
    *,
    driver: str = "LAW",
    year: int = 2025,
    circuit_keys: Sequence[str] = (
        "melbourne",
        "shanghai",
        "suzuka",
        "bahrain",
        "jeddah",
        "austria",
        "baku",
    ),
) -> dict[str, Any]:
    """Extract Liam Lawson's 2025 Red Bull vs. Racing Bulls seat-swap validation rows."""
    enriched = compute_hierarchical_features(dataset)
    sub = enriched[
        (enriched["year"].astype(int) == int(year))
        & (enriched["Driver"].astype(str) == str(driver))
        & (enriched["circuit_key"].astype(str).isin(set(circuit_keys)))
    ].sort_values("round_num")

    rows: list[dict[str, Any]] = []
    for _, row in sub.iterrows():
        ckey = str(row["circuit_key"])
        q_hp_val, q_hp_rank = _weekend_pred_rank_for_driver(
            q_bt.oof_predictions, int(year), ckey, driver, "pred_hierarchical_prior_baseline"
        )
        q_ph_val, q_ph_rank = _weekend_pred_rank_for_driver(
            q_bt.oof_predictions, int(year), ckey, driver, "pred_pooled_hierarchical_elasticnet"
        )
        r_hp_val, r_hp_rank = _weekend_pred_rank_for_driver(
            r_bt.oof_predictions, int(year), ckey, driver, "pred_hierarchical_prior_baseline"
        )
        r_ph_val, r_ph_rank = _weekend_pred_rank_for_driver(
            r_bt.oof_predictions, int(year), ckey, driver, "pred_pooled_hierarchical_elasticnet"
        )
        rpq_ph_val, rpq_ph_rank = _weekend_pred_rank_for_driver(
            rpq_bt.oof_predictions, int(year), ckey, driver, "pred_pooled_hierarchical_elasticnet"
        )

        rows.append(
            {
                "year": int(year),
                "roundNum": int(row["round_num"]),
                "calendarRound": int(row["calendar_round"]) if "calendar_round" in row and pd.notna(row["calendar_round"]) else int(row["round_num"]),
                "circuitKey": ckey,
                "eventName": str(row.get("event_name", ckey.title())),
                "driver": driver,
                "team": str(row.get("Team", "")),
                "qualiConstructorRollingForm": _opt_float(row.get("quali_constructor_rolling_form")),
                "qualiDriverWithinConstructorOffset": _opt_float(row.get("quali_driver_within_constructor_offset")),
                "qualiHierarchicalPriorFeature": _opt_float(row.get("quali_hierarchical_prior_score")),
                "qualiHierarchicalPriorPred": q_hp_val,
                "qualiHierarchicalPriorPredRank": q_hp_rank,
                "qualiPooledHierarchicalPred": q_ph_val,
                "qualiPooledHierarchicalPredRank": q_ph_rank,
                "actualQualiPos": int(row["quali_position"]) if pd.notna(row.get("quali_position")) else None,
                "raceConstructorRollingForm": _opt_float(row.get("race_constructor_rolling_form")),
                "raceDriverWithinConstructorOffset": _opt_float(row.get("race_driver_within_constructor_offset")),
                "raceHierarchicalPriorFeature": _opt_float(row.get("race_hierarchical_prior_score")),
                "raceHierarchicalPriorPred": r_hp_val,
                "raceHierarchicalPriorPredRank": r_hp_rank,
                "racePooledHierarchicalPred": r_ph_val,
                "racePooledHierarchicalPredRank": r_ph_rank,
                "racePostQualiHierarchicalPred": rpq_ph_val,
                "racePostQualiHierarchicalPredRank": rpq_ph_rank,
                "actualRacePos": int(row["race_position"]) if pd.notna(row.get("race_position")) else None,
            }
        )

    return {
        "driver": driver,
        "year": int(year),
        "switchRound": 3,
        "fromTeam": "Red Bull Racing",
        "toTeam": "Racing Bulls",
        "rows": rows,
    }
