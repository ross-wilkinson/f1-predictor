"""Tests for WithinTrackModel, PooledInteractionModel, and LOYO evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from f1_predictor.models.evaluation import evaluate_models_loyo
from f1_predictor.models.pooled_interaction import PooledInteractionModel
from f1_predictor.models.within_track import WithinTrackModel


def _make_synthetic_f1_dataset(n_years: int = 4, n_drivers: int = 16) -> pd.DataFrame:
    """Create a 2-circuit synthetic dataset reflecting the domain hypothesis:
      - Monaco (high pct_slow_corners): slow_corner_delta dominates qualifying time.
      - Monza (high straight_fraction): top_speed_delta dominates qualifying time.
    """
    rng = np.random.default_rng(123)
    rows = []
    circuits = {
        "monaco": {
            "pct_slow_corners": 0.70,
            "pct_medium_corners": 0.25,
            "pct_fast_corners": 0.05,
            "straight_fraction": 0.12,
            "corners_per_km": 5.7,
        },
        "monza": {
            "pct_slow_corners": 0.18,
            "pct_medium_corners": 0.36,
            "pct_fast_corners": 0.46,
            "straight_fraction": 0.62,
            "corners_per_km": 1.9,
        },
    }
    for year in range(2021, 2021 + n_years):
        for ckey, fp in circuits.items():
            slow = rng.normal(0.0, 2.5, size=n_drivers)
            med = rng.normal(0.0, 2.0, size=n_drivers)
            fast = rng.normal(0.0, 3.0, size=n_drivers)
            top = rng.normal(0.0, 3.5, size=n_drivers)
            qp = rng.normal(0.0, 0.35, size=n_drivers)
            lr = qp + rng.normal(0.0, 0.2, size=n_drivers)

            if ckey == "monaco":
                # Slow corners strongly improve (reduce) quali delta
                q_delta = 0.25 * qp - 0.30 * slow - 0.02 * top + rng.normal(0.0, 0.06, size=n_drivers)
            else:
                # Top speed & fast corners strongly improve (reduce) quali delta
                q_delta = 0.25 * qp - 0.02 * slow - 0.25 * top - 0.12 * fast + rng.normal(0.0, 0.06, size=n_drivers)

            q_pos = pd.Series(q_delta).rank(method="first").to_numpy()
            r_score = 0.6 * q_delta + 0.5 * lr + rng.normal(0.0, 0.25, size=n_drivers)
            r_pos = pd.Series(r_score).rank(method="first").to_numpy()

            for i in range(n_drivers):
                rows.append(
                    {
                        "year": year,
                        "circuit_key": ckey,
                        "event_name": ckey.title(),
                        "Driver": f"D{i:02d}",
                        "Team": f"T{i // 2}",
                        "quali_pace_delta": qp[i],
                        "best_lap_delta": qp[i],
                        "s1_delta": qp[i] / 3.0,
                        "s2_delta": qp[i] / 3.0,
                        "s3_delta": qp[i] / 3.0,
                        "theoretical_best_delta": qp[i],
                        "slow_corner_delta": slow[i],
                        "medium_corner_delta": med[i],
                        "fast_corner_delta": fast[i],
                        "speed_trap_delta": top[i],
                        "top_speed_delta": top[i],
                        "full_throttle_pct_delta": 0.0,
                        "long_run_pace_delta": lr[i],
                        "tire_deg_slope_delta": rng.normal(0.0, 0.03),
                        "long_run_consistency_delta": rng.normal(0.0, 0.05),
                        **fp,
                        "quali_time_delta": q_delta[i],
                        "quali_position": q_pos[i],
                        "race_position": r_pos[i],
                    }
                )
    return pd.DataFrame(rows)


def test_within_track_model_recovers_circuit_specific_weights(tmp_path):
    df = _make_synthetic_f1_dataset()
    model = WithinTrackModel(target_kind="quali", regularizer="ridge", min_circuit_samples=20).fit(df)

    w_monaco = model.get_circuit_weights("monaco")
    w_monza = model.get_circuit_weights("monza")

    # Monaco must weight slow_corner_delta much more negatively than Monza
    assert w_monaco["slow_corner_delta"] < w_monza["slow_corner_delta"] - 0.2
    # Monza must weight top_speed_delta much more negatively than Monaco
    assert w_monza["top_speed_delta"] < w_monaco["top_speed_delta"] - 0.2

    # Unseen circuit falls back cleanly to global model
    unseen = df[df["circuit_key"] == "monza"].head(5).copy()
    unseen["circuit_key"] = "suzuka"
    preds = model.predict(unseen)
    assert np.all(np.isfinite(preds))

    # Persistence roundtrip
    out = tmp_path / "wt.pkl"
    model.save(out)
    loaded = WithinTrackModel.load(out)
    assert np.allclose(loaded.predict(unseen), preds)


def test_pooled_interaction_model_recovers_track_sensitivities(tmp_path):
    df = _make_synthetic_f1_dataset()
    model = PooledInteractionModel(target_kind="quali", regularizer="ridge").fit(df)

    eff_monaco = model.effective_circuit_weights(
        {
            "pct_slow_corners": 0.70,
            "pct_medium_corners": 0.25,
            "pct_fast_corners": 0.05,
            "straight_fraction": 0.12,
            "corners_per_km": 5.7,
        }
    )
    eff_monza = model.effective_circuit_weights(
        {
            "pct_slow_corners": 0.18,
            "pct_medium_corners": 0.36,
            "pct_fast_corners": 0.46,
            "straight_fraction": 0.62,
            "corners_per_km": 1.9,
        }
    )

    assert eff_monaco["slow_corner_delta"] < eff_monza["slow_corner_delta"]
    assert eff_monza["top_speed_delta"] < eff_monaco["top_speed_delta"]

    out = tmp_path / "pi.pkl"
    model.save(out)
    loaded = PooledInteractionModel.load(out)
    assert np.allclose(loaded.predict(df.head(10)), model.predict(df.head(10)))


def test_loyo_backtest_beats_simple_pace_baseline():
    df = _make_synthetic_f1_dataset()
    bt = evaluate_models_loyo(df, target_kind="quali", min_circuit_samples=20)
    summary = bt.summary_table.set_index("model")

    assert summary.loc["within_track_ridge", "spearman_rho"] > summary.loc["fp_pace_baseline", "spearman_rho"]
    assert summary.loc["pooled_interaction_ridge", "spearman_rho"] > summary.loc["fp_pace_baseline", "spearman_rho"]
    assert summary.loc["pooled_interaction_ridge", "spearman_rho"] > 0.90


def test_post_quali_race_mode_loyo_and_models():
    df = _make_synthetic_f1_dataset()
    bt = evaluate_models_loyo(df, target_kind="race_post_quali", min_circuit_samples=20)
    summary = bt.summary_table.set_index("model")
    assert "quali_grid_baseline" in summary.index
    assert "within_track_ridge" in summary.index
    assert "pooled_interaction_ridge" in summary.index
    assert summary.loc["pooled_interaction_ridge", "spearman_rho"] > 0.70
