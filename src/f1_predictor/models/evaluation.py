"""Leave-One-Year-Out backtesting, Model Complexity Ladder, and motorsport ranking metrics."""

from __future__ import annotations

from dataclasses import dataclass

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
    POST_QUALI_RACE_FEATURES,
)
from f1_predictor.models.pooled_interaction import PooledInteractionModel
from f1_predictor.models.within_track import TargetKind, WithinTrackModel

MODEL_METADATA: dict[str, dict[str, object]] = {
    "random_shuffle": {
        "tier": 0,
        "tier_label": "Tier 0 · Guessing",
        "label": "Random Guess (Shuffle)",
        "hypothesis": "Zero-skill reference floor (average over 200 random permutations per weekend).",
    },
    "team_prior_baseline": {
        "tier": 0,
        "tier_label": "Tier 0 · Guessing",
        "label": "Historical Team Prior",
        "hypothesis": "Ignores weekend practice/telemetry completely; guesses solely from each team's prior-year mean finish.",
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

    df = dataset.dropna(subset=[target_col]).copy()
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

        year_oof = test_df[["year", "circuit_key", "event_name", "Driver", "Team", target_col]].copy()
        if pos_col in test_df.columns and pos_col != target_col:
            year_oof[pos_col] = test_df[pos_col]

        for model_name, factory in model_specs.items():
            if factory == "random":
                # Exact Monte Carlo zero-skill guessing floor (200 seeded shuffles per weekend)
                for ckey, idx in test_df.groupby("circuit_key").groups.items():
                    sub = test_df.loc[idx]
                    y_true = sub[target_col].to_numpy(dtype=float)
                    act_pos = sub[pos_col].to_numpy(dtype=float) if pos_col in sub.columns else None
                    n_sub = len(sub)
                    mc = [
                        compute_weekend_ranking_metrics(y_true, rng.permutation(n_sub).astype(float), act_pos)
                        for _ in range(200)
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
