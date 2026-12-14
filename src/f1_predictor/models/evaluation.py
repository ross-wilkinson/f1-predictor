"""Leave-One-Year-Out backtesting and motorsport ranking evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from f1_predictor.models.pooled_interaction import PooledInteractionModel
from f1_predictor.models.within_track import TargetKind, WithinTrackModel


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
    model_specs = {
        baseline_name: None,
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
        "pooled_interaction_ridge": lambda: PooledInteractionModel(
            target_kind=target_kind,
            regularizer="ridge",
        ),
        "pooled_interaction_elasticnet": lambda: PooledInteractionModel(
            target_kind=target_kind,
            regularizer="elasticnet",
        ),
    }

    metric_rows: list[dict[str, object]] = []
    oof_frames: list[pd.DataFrame] = []

    for test_year in years:
        train_df = df[df["year"] != test_year].copy()
        test_df = df[df["year"] == test_year].copy()
        if len(train_df) < 15 or len(test_df) == 0:
            continue

        year_oof = test_df[["year", "circuit_key", "event_name", "Driver", "Team", target_col]].copy()
        if pos_col in test_df.columns and pos_col != target_col:
            year_oof[pos_col] = test_df[pos_col]

        for model_name, factory in model_specs.items():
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
    return BacktestSummary(
        summary_table=summary,
        per_weekend_metrics=per_weekend,
        oof_predictions=oof_df,
    )
