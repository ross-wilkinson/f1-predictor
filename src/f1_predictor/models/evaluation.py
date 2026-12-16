"""Leave-One-Year-Out backtesting, Model Complexity Ladder, and motorsport ranking metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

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
    CONSTRUCTOR_LINEAGE_ALIASES,
    HIERARCHICAL_COLUMNS,
    compute_hierarchical_features,
    compute_weekend_standardized_signals,
    ensure_round_num_column,
)
from f1_predictor.models.pooled_interaction import (
    INTERACTION_PAIRS_QUALI,
    INTERACTION_PAIRS_RACE,
    INTERACTION_PAIRS_RACE_POST_QUALI,
    PooledInteractionModel,
)
from f1_predictor.models.within_track import TargetKind, WithinTrackModel

MODEL_METADATA: dict[str, dict[str, object]] = {
    "random_shuffle": {
        "tier": 0,
        "tier_label": "Tier 0 · Guessing",
        "label": "Random Guess (Shuffle)",
        "hypothesis": "Zero-skill reference floor (average over 50 random permutations per GP).",
    },
    "team_prior_baseline": {
        "tier": 0,
        "tier_label": "Tier 0 · Guessing",
        "label": "Historical Team Prior",
        "hypothesis": "Ignores weekend practice/telemetry completely; guesses solely from each team's prior-year mean finish.",
    },
    "hierarchical_prior_baseline": {
        "tier": 0,
        "tier_label": "Tier 0 · Online Prior",
        "label": "Hierarchical Rolling Prior (No FP)",
        "hypothesis": "Zero practice telemetry — predicts solely from causal driver-nested-in-constructor rolling form (Car + Driver|Car), blended gently with prior-year constructor strength at Round 1.",
    },
    "fp_pace_baseline": {
        "tier": 0,
        "tier_label": "Tier 0 · Naive Sort",
        "label": "Raw Practice Pace Sort",
        "hypothesis": "No ML, no corner splits — literally sorts drivers by fastest Practice lap (or long-run pace).",
    },
    "quali_grid_baseline": {
        "tier": 0,
        "tier_label": "Tier 0 · Naive Sort",
        "label": "Qualifying Grid Order",
        "hypothesis": "No ML — predicts Sunday finish equals Saturday starting grid position.",
    },
    "global_pace_ridge": {
        "tier": 1,
        "tier_label": "Tier 1 · Global (No Track)",
        "label": "Global Ridge (Pace Only)",
        "hypothesis": "Same regularized weights everywhere using only lap/long-run pace (no corner regimes, no track specificity).",
    },
    "global_all_ridge": {
        "tier": 1,
        "tier_label": "Tier 1 · Global (No Track)",
        "label": "Global Ridge (All Features)",
        "hypothesis": "Direct control for track specificity: uses pace + slow/med/fast corners + straights, but identical weights on every circuit.",
    },
    "pooled_interaction_ridge": {
        "tier": 2,
        "tier_label": "Tier 2 · Track-Aware",
        "label": "Pooled Track-Interaction Ridge",
        "hypothesis": "Shares data across all circuits while adapting feature slopes via circuit fingerprint interactions (e.g., straights at Monza, slow corners at Monaco).",
    },
    "pooled_interaction_elasticnet": {
        "tier": 2,
        "tier_label": "Tier 2 · Track-Aware",
        "label": "Pooled Track-Interaction ElasticNet",
        "hypothesis": "Sparse L1+L2 pooled model with circuit fingerprint interactions.",
    },
    "pooled_hierarchical_elasticnet": {
        "tier": 2,
        "tier_label": "Tier 2 · Track + Prior",
        "label": "Pooled Hierarchical ElasticNet",
        "hypothesis": "Pooled track-interaction ElasticNet augmented with causal constructor rolling form and driver-within-constructor skill offset.",
    },
    "within_track_ridge": {
        "tier": 2,
        "tier_label": "Tier 2 · Track-Specific",
        "label": "Within-Track Ridge (Per Circuit)",
        "hypothesis": "Fits a completely separate Ridge model per circuit; maximum track specificity, highest small-n variance risk.",
    },
    "within_track_elasticnet": {
        "tier": 2,
        "tier_label": "Tier 2 · Track-Specific",
        "label": "Within-Track ElasticNet",
        "hypothesis": "Fits a separate sparse ElasticNet per circuit.",
    },
    "global_gbr": {
        "tier": 2,
        "tier_label": "Tier 2 · Non-Linear Tree",
        "label": "Gradient Boosted Trees",
        "hypothesis": "Non-linear tree ensemble on all features + circuit fingerprints; tests if non-linear splits help or overfit.",
    },
}

PACE_ONLY_FEATURES: dict[TargetKind, list[str]] = {
    "quali": ["quali_pace_delta", "best_lap_delta", "theoretical_best_delta"],
    "race": ["long_run_pace_delta", "quali_pace_delta", "best_lap_delta", "tire_deg_slope_delta"],
    "race_post_quali": ["quali_position", "quali_time_delta", "long_run_pace_delta", "tire_deg_slope_delta"],
}


class _GlobalLinearModel:
    """Track-agnostic global Ridge model (identical weights on every circuit)."""

    def __init__(self, target_kind: TargetKind, feature_cols: list[str]) -> None:
        self.target_col = "quali_time_delta" if target_kind == "quali" else "race_position"
        self.feature_cols = list(feature_cols)
        self.cols_: list[str] = []
        self.pipe_: Pipeline | None = None

    def fit(self, df: pd.DataFrame) -> "_GlobalLinearModel":
        train = df.dropna(subset=[self.target_col]).copy()
        self.cols_ = [c for c in self.feature_cols if c in train.columns and train[c].notna().any()]
        self.pipe_ = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("regressor", RidgeCV(alphas=np.logspace(0.0, 4.0, 33))),
            ]
        )
        self.pipe_.fit(train[self.cols_], train[self.target_col].to_numpy(dtype=float))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        assert self.pipe_ is not None
        return self.pipe_.predict(df.reindex(columns=self.cols_))


class _GlobalGBRModel:
    """Shallow regularized Gradient Boosting check for non-linear feature & circuit interactions."""

    def __init__(self, target_kind: TargetKind) -> None:
        self.target_col = "quali_time_delta" if target_kind == "quali" else "race_position"
        base = (
            list(BASE_QUALI_FEATURES)
            if target_kind == "quali"
            else (list(POST_QUALI_RACE_FEATURES) if target_kind == "race_post_quali" else list(BASE_RACE_FEATURES))
        )
        self.feature_cols = base + ["pct_slow_corners", "pct_medium_corners", "pct_fast_corners", "straight_fraction"]
        self.cols_: list[str] = []
        self.pipe_: Pipeline | None = None

    def fit(self, df: pd.DataFrame) -> "_GlobalGBRModel":
        train = df.dropna(subset=[self.target_col]).copy()
        self.cols_ = [c for c in self.feature_cols if c in train.columns and train[c].notna().any()]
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
        self.pipe_.fit(train[self.cols_], train[self.target_col].to_numpy(dtype=float))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        assert self.pipe_ is not None
        return self.pipe_.predict(df.reindex(columns=self.cols_))


class _TeamPriorModel:
    """Tier-0 'Guessing' baseline: predicts solely from each Team's historical mean target."""

    def __init__(self, target_kind: TargetKind) -> None:
        self.target_col = "quali_time_delta" if target_kind == "quali" else "race_position"
        self.team_means_: dict[str, float] = {}
        self.global_mean_: float = 0.0

    def fit(self, df: pd.DataFrame) -> "_TeamPriorModel":
        train = df.dropna(subset=[self.target_col]).copy()
        self.global_mean_ = float(train[self.target_col].mean())
        if "Team" in train.columns:
            self.team_means_ = {
                str(k): float(v)
                for k, v in train.groupby("Team")[self.target_col].mean().items()
            }
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if "Team" not in df.columns:
            return np.full(len(df), self.global_mean_, dtype=float)
        return np.array(
            [self.team_means_.get(str(t), self.global_mean_) for t in df["Team"]],
            dtype=float,
        )


class _HierarchicalPriorModel:
    """Tier-0 online prior: causal nested Car + Driver|Car rolling score with weak Round-1 prior."""

    def __init__(
        self,
        target_kind: TargetKind,
        *,
        round1_prior_weight: float = 0.25,
        k_c: float = 2.0,
    ) -> None:
        self.target_kind = target_kind
        self.round1_prior_weight = round1_prior_weight
        self.k_c = k_c
        self.prefix = "quali_" if target_kind == "quali" else "race_"
        self.team_prior_by_year_: dict[tuple[int, str], float] = {}
        self.lineage_prior_by_year_: dict[tuple[int, str], float] = {}
        self.team_prior_global_: dict[str, float] = {}
        self.lineage_prior_global_: dict[str, float] = {}

    def fit(self, df: pd.DataFrame) -> "_HierarchicalPriorModel":
        if "Team" not in df.columns or len(df) == 0:
            return self
        y_q, y_r = compute_weekend_standardized_signals(df)
        sig = y_q if self.target_kind == "quali" else y_r
        work = pd.DataFrame(
            {
                "year": df["year"].astype(int),
                "Team": df["Team"].fillna("").astype(str),
                "lineage": df["Team"].fillna("").astype(str).map(lambda t: CONSTRUCTOR_LINEAGE_ALIASES.get(t, t)),
                "sig": sig,
            },
            index=df.index,
        ).dropna(subset=["sig"])
        if len(work) == 0:
            return self
        self.team_prior_by_year_ = {
            (int(yr), str(tm)): float(val)
            for (yr, tm), val in work.groupby(["year", "Team"])["sig"].mean().items()
        }
        self.lineage_prior_by_year_ = {
            (int(yr), str(lin)): float(val)
            for (yr, lin), val in work.groupby(["year", "lineage"])["sig"].mean().items()
        }
        self.team_prior_global_ = {
            str(tm): float(val) for tm, val in work.groupby("Team")["sig"].mean().items()
        }
        self.lineage_prior_global_ = {
            str(lin): float(val) for lin, val in work.groupby("lineage")["sig"].mean().items()
        }
        return self

    def _lookup_prior_team_strength(self, year: int, team: str) -> float:
        prev_yr = int(year) - 1
        if (prev_yr, team) in self.team_prior_by_year_:
            return self.team_prior_by_year_[(prev_yr, team)]
        lin = CONSTRUCTOR_LINEAGE_ALIASES.get(team, team)
        if (prev_yr, lin) in self.lineage_prior_by_year_:
            return self.lineage_prior_by_year_[(prev_yr, lin)]
        if team in self.team_prior_global_:
            return self.team_prior_global_[team]
        return self.lineage_prior_global_.get(lin, 0.0)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        score_col = f"{self.prefix}hierarchical_prior_score"
        eff_col = f"{self.prefix}constructor_eff_n"
        work = df if (score_col in df.columns and eff_col in df.columns) else compute_hierarchical_features(df)

        scores = pd.to_numeric(work[score_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        w_eff = pd.to_numeric(work[eff_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)

        if "Team" in work.columns and "year" in work.columns:
            p_team = np.array(
                [
                    self._lookup_prior_team_strength(int(yr), str(tm))
                    for yr, tm in zip(work["year"], work["Team"].fillna("").astype(str))
                ],
                dtype=float,
            )
        else:
            p_team = np.zeros(len(work), dtype=float)

        decay_prior_w = self.round1_prior_weight * (self.k_c / (w_eff + self.k_c))
        return scores + decay_prior_w * p_team


def _make_pooled_hierarchical_model(target_kind: TargetKind) -> PooledInteractionModel:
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
    )


@dataclass
class BacktestSummary:
    """Aggregated cross-validation comparison across models."""

    summary_table: pd.DataFrame
    per_weekend_metrics: pd.DataFrame
    oof_predictions: pd.DataFrame


def compute_weekend_ranking_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    actual_pos: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute MAE, Spearman rho, Kendall tau, mean position error, and Top-K hit rates."""
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if actual_pos is not None:
        mask = mask & np.isfinite(actual_pos)
    if int(mask.sum()) < 3:
        return {
            "mae": np.nan,
            "spearman_rho": np.nan,
            "kendall_tau": np.nan,
            "mean_pos_error": np.nan,
            "top3_hits": np.nan,
            "top10_hits": np.nan,
            "p1_hit": np.nan,
            "n_drivers": float(mask.sum()),
        }

    yt = y_true[mask]
    yp = y_pred[mask]
    mae = float(np.mean(np.abs(yt - yp)))

    pred_rank = pd.Series(yp).rank(method="first").to_numpy()
    if actual_pos is not None:
        true_rank = pd.Series(actual_pos[mask]).rank(method="first").to_numpy()
    else:
        true_rank = pd.Series(yt).rank(method="first").to_numpy()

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
        "n_drivers": float(len(yt)),
    }


def _baseline_predictions(test_df: pd.DataFrame, target_kind: TargetKind) -> np.ndarray:
    """Simple baseline: FP pace rank (pre-Quali) or Qualifying Grid Position (post-Quali)."""
    if target_kind == "quali":
        col = "quali_pace_delta" if "quali_pace_delta" in test_df.columns else "best_lap_delta"
        vals = pd.to_numeric(test_df[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        return vals
    if target_kind == "race_post_quali":
        qp = pd.to_numeric(test_df.get("quali_position", np.nan), errors="coerce")
        lr = pd.to_numeric(test_df.get("long_run_pace_delta", 0.0), errors="coerce").rank(method="first")
        return qp.fillna(lr).to_numpy(dtype=float)
    # Pre-Quali race: use long_run_pace_delta where available, fallback to quali_pace_delta
    lr = pd.to_numeric(test_df.get("long_run_pace_delta", np.nan), errors="coerce")
    qp = pd.to_numeric(test_df.get("quali_pace_delta", 0.0), errors="coerce")
    pace = lr.fillna(qp).fillna(0.0)
    return pace.rank(method="first").to_numpy(dtype=float)


def evaluate_models_loyo(
    dataset: pd.DataFrame,
    target_kind: TargetKind = "quali",
    min_circuit_samples: int = 25,
) -> BacktestSummary:
    """Run Leave-One-Year-Out cross-validation comparing Baseline, Within-Track, and Pooled Interaction."""
    target_col = "quali_time_delta" if target_kind == "quali" else "race_position"
    pos_col = "quali_position" if target_kind == "quali" else "race_position"

    enriched = compute_hierarchical_features(dataset)
    df = enriched.dropna(subset=[target_col]).copy()
    years = sorted(df["year"].dropna().astype(int).unique())
    if len(years) < 2:
        raise ValueError(f"Need at least 2 years for LOYO evaluation; found {years}.")

    baseline_name = "quali_grid_baseline" if target_kind == "race_post_quali" else "fp_pace_baseline"
    all_base_feats = (
        list(BASE_QUALI_FEATURES)
        if target_kind == "quali"
        else (list(POST_QUALI_RACE_FEATURES) if target_kind == "race_post_quali" else list(BASE_RACE_FEATURES))
    )
    model_specs = {
        "random_shuffle": "random",
        "team_prior_baseline": lambda: _TeamPriorModel(target_kind=target_kind),
        "hierarchical_prior_baseline": lambda: _HierarchicalPriorModel(target_kind=target_kind),
        baseline_name: None,
        "global_pace_ridge": lambda: _GlobalLinearModel(
            target_kind=target_kind, feature_cols=PACE_ONLY_FEATURES[target_kind]
        ),
        "global_all_ridge": lambda: _GlobalLinearModel(
            target_kind=target_kind, feature_cols=all_base_feats
        ),
        "pooled_interaction_ridge": lambda: PooledInteractionModel(
            target_kind=target_kind,
            regularizer="ridge",
        ),
        "pooled_interaction_elasticnet": lambda: PooledInteractionModel(
            target_kind=target_kind,
            regularizer="elasticnet",
        ),
        "pooled_hierarchical_elasticnet": lambda: _make_pooled_hierarchical_model(target_kind),
        "within_track_ridge": lambda: WithinTrackModel(
            target_kind=target_kind,
            regularizer="ridge",
            min_circuit_samples=min_circuit_samples,
        ),
        "within_track_elasticnet": lambda: WithinTrackModel(
            target_kind=target_kind,
            regularizer="elasticnet",
            min_circuit_samples=min_circuit_samples,
        ),
        "global_gbr": lambda: _GlobalGBRModel(target_kind=target_kind),
    }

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
                    y_true = sub[target_col].to_numpy(dtype=float)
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
                y_true = sub[target_col].to_numpy(dtype=float)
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
    summary["tier"] = summary["model"].map(lambda m: int(MODEL_METADATA.get(str(m), {}).get("tier", 2)))
    summary["tier_label"] = summary["model"].map(lambda m: str(MODEL_METADATA.get(str(m), {}).get("tier_label", "")))
    summary["label"] = summary["model"].map(lambda m: str(MODEL_METADATA.get(str(m), {}).get("label", m)))
    summary["hypothesis"] = summary["model"].map(lambda m: str(MODEL_METADATA.get(str(m), {}).get("hypothesis", "")))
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
) -> dict[str, Any]:
    """Evaluate within-season Round 1..24 learning curves across 4 model regimes.

    Compares:
      1. `hierarchical_prior_baseline`: online nested Car + Driver|Car prior only
      2. `pooled_interaction_elasticnet`: frozen LOYO practice telemetry only
      3. `pooled_hierarchical_elasticnet`: frozen LOYO weights + online nested prior
      4. `online_expanding_pooled_en`: true round-by-round expanding-window refit
    """
    target_col = "quali_time_delta" if target_kind == "quali" else "race_position"
    pos_col = "quali_position" if target_kind == "quali" else "race_position"

    enriched = compute_hierarchical_features(dataset)
    df = enriched.dropna(subset=[target_col]).copy()
    df["round_num"] = ensure_round_num_column(df)

    avail_years = set(df["year"].dropna().astype(int).unique())
    eval_years = [int(y) for y in years if int(y) in avail_years and len(df[df["year"] != int(y)]) >= 15]

    metric_rows: list[dict[str, Any]] = []
    for test_year in eval_years:
        train_all = df[df["year"] != test_year].copy()
        test_all = df[df["year"] == test_year].copy()

        m_prior = _HierarchicalPriorModel(target_kind=target_kind).fit(train_all)
        m_en = PooledInteractionModel(target_kind=target_kind, regularizer="elasticnet").fit(train_all)
        m_hen = _make_pooled_hierarchical_model(target_kind).fit(train_all)

        for r_num in sorted(test_all["round_num"].unique()):
            r_int = int(r_num)
            te_r = test_all[test_all["round_num"] == r_int]
            if len(te_r) < 3:
                continue

            y_true = te_r[target_col].to_numpy(dtype=float)
            act_pos = te_r[pos_col].to_numpy(dtype=float) if pos_col in te_r.columns else None

            tr_expanding = pd.concat(
                [train_all, test_all[test_all["round_num"] < r_int]],
                ignore_index=True,
            )
            m_exp = _make_pooled_hierarchical_model(target_kind).fit(tr_expanding)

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
    q_bt: BacktestSummary,
    r_bt: BacktestSummary,
    rpq_bt: BacktestSummary,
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
