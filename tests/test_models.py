"""Tests for WithinTrackModel, PooledInteractionModel, and LOYO evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from f1_predictor.features.hierarchical import compute_hierarchical_features
from f1_predictor.models.evaluation import compute_order_effect, evaluate_models_loyo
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
    assert "hierarchical_prior_baseline" in summary.index
    assert "pooled_hierarchical_elasticnet" in summary.index
    assert len(summary) == 12
    assert summary.loc["pooled_interaction_ridge", "spearman_rho"] > 0.70


def _make_causal_swap_fixture() -> pd.DataFrame:
    """Create a 3-round, 2-team fixture where driver LAW swaps teams at Round 3."""
    rows = []
    # Round 1: Red Bull (VER=P1, LAW=P4 -> slow relative to VER); Racing Bulls (TSU=P2, HAD=P3)
    # Round 2: Red Bull (VER=P1, LAW=P4); Racing Bulls (TSU=P2, HAD=P3)
    # Round 3: LAW swaps from Red Bull -> Racing Bulls; TSU swaps Racing Bulls -> Red Bull
    schedule = [
        (1, "melbourne", [("VER", "Red Bull Racing", 0.0, 1, 1), ("TSU", "Racing Bulls", 0.3, 2, 2), ("HAD", "Racing Bulls", 0.5, 3, 3), ("LAW", "Red Bull Racing", 1.5, 4, 4)]),
        (2, "shanghai",  [("VER", "Red Bull Racing", 0.0, 1, 1), ("TSU", "Racing Bulls", 0.3, 2, 2), ("HAD", "Racing Bulls", 0.5, 3, 3), ("LAW", "Red Bull Racing", 1.5, 4, 4)]),
        (3, "suzuka",    [("VER", "Red Bull Racing", 0.0, 1, 1), ("LAW", "Racing Bulls", 0.4, 2, 2), ("HAD", "Racing Bulls", 0.6, 3, 3), ("TSU", "Red Bull Racing", 1.2, 4, 4)]),
    ]
    for rnum, ckey, entries in schedule:
        for drv, team, qt, qp, rp in entries:
            rows.append(
                {
                    "year": 2025,
                    "round_num": rnum,
                    "circuit_key": ckey,
                    "event_name": ckey.title(),
                    "Driver": drv,
                    "Team": team,
                    "quali_time_delta": qt,
                    "quali_position": float(qp),
                    "race_position": float(rp),
                }
            )
    return pd.DataFrame(rows)


def test_hierarchical_features_zero_temporal_leakage():
    """Round r features must depend strictly on rounds < r and never leak future or cross-session targets."""
    base_df = _make_causal_swap_fixture()
    base_feat = compute_hierarchical_features(base_df)

    # Round 1 starts with zero current-season observations
    r1 = base_feat[base_feat["round_num"] == 1]
    assert np.allclose(r1["quali_constructor_rolling_form"], 0.0)
    assert np.allclose(r1["quali_driver_within_constructor_offset"], 0.0)
    assert np.allclose(r1["race_constructor_rolling_form"], 0.0)
    assert np.allclose(r1["race_driver_within_constructor_offset"], 0.0)

    # Perturb Round 2 & Round 3 targets massively -> Round 1 & Round 2 features up to Round 2 must not change
    perturbed = base_df.copy()
    mask_r3 = perturbed["round_num"] == 3
    perturbed.loc[mask_r3, "quali_time_delta"] = [5.0, -4.0, 3.0, -2.0]
    perturbed.loc[mask_r3, "race_position"] = [4.0, 3.0, 2.0, 1.0]
    pert_feat = compute_hierarchical_features(perturbed)

    cols_to_check = [
        "quali_constructor_rolling_form",
        "quali_driver_within_constructor_offset",
        "race_constructor_rolling_form",
        "race_driver_within_constructor_offset",
    ]
    for r_le in (1, 2, 3):
        # Even Round 3's prior features MUST be identical when Round 3's own outcomes change!
        a = base_feat[base_feat["round_num"] == r_le].sort_values("Driver")[cols_to_check].to_numpy()
        b = pert_feat[pert_feat["round_num"] == r_le].sort_values("Driver")[cols_to_check].to_numpy()
        assert np.allclose(a, b), f"Leakage detected into round {r_le}!"

    # Qualifying priors must be completely invariant to race_position outcomes
    race_pert = base_df.copy()
    race_pert["race_position"] = race_pert["race_position"].iloc[::-1].to_numpy()
    race_pert_feat = compute_hierarchical_features(race_pert)
    assert np.allclose(
        base_feat["quali_constructor_rolling_form"],
        race_pert_feat["quali_constructor_rolling_form"],
    )
    assert np.allclose(
        base_feat["quali_driver_within_constructor_offset"],
        race_pert_feat["quali_driver_within_constructor_offset"],
    )

    # Shuffling DataFrame row order must produce identical features per (round_num, Driver)
    shuffled = compute_hierarchical_features(base_df.sample(frac=1.0, random_state=7))
    m_orig = base_feat.sort_values(["round_num", "Driver"])[cols_to_check].to_numpy()
    m_shuf = shuffled.sort_values(["round_num", "Driver"])[cols_to_check].to_numpy()
    assert np.allclose(m_orig, m_shuf)


def test_hierarchical_seat_swap_inherits_new_constructor_form():
    """When a driver switches Team at Round r, constructor_rolling_form immediately reflects new Team's prior rounds."""
    df = _make_causal_swap_fixture()
    feat = compute_hierarchical_features(df)

    r3 = feat[feat["round_num"] == 3].set_index("Driver")
    # At Round 3, LAW (Racing Bulls) and HAD (Racing Bulls) share Racing Bulls' exact R1-R2 constructor form
    assert r3.loc["LAW", "quali_constructor_rolling_form"] == pytest.approx(
        r3.loc["HAD", "quali_constructor_rolling_form"]
    )
    assert r3.loc["LAW", "race_constructor_rolling_form"] == pytest.approx(
        r3.loc["HAD", "race_constructor_rolling_form"]
    )
    # Meanwhile TSU (moved to Red Bull Racing) inherits Red Bull Racing's exact R1-R2 constructor form
    assert r3.loc["TSU", "quali_constructor_rolling_form"] == pytest.approx(
        r3.loc["VER", "quali_constructor_rolling_form"]
    )
    # And Racing Bulls' R1-R2 constructor form (positions 2 & 3, fast avg) differs from Red Bull's (1 & 4, pulled down by 1.5s gap)
    assert r3.loc["LAW", "quali_constructor_rolling_form"] < r3.loc["VER", "quali_constructor_rolling_form"]
    # While LAW's driver_within_constructor_offset remains positive (slower than VER in R1-R2) vs HAD (slower than TSU, smaller offset)
    assert r3.loc["LAW", "quali_driver_within_constructor_offset"] > r3.loc["HAD", "quali_driver_within_constructor_offset"]


def test_order_effect_and_12_model_ladder_on_synthetic():
    df = _make_synthetic_f1_dataset(n_years=3, n_drivers=12)
    # Add 6 rounds per year by copying circuit entries with distinct round_num
    parts = []
    for r in range(1, 7):
        part = df.copy()
        part["round_num"] = r
        part["circuit_key"] = [f"{ck}_{r}" if r > 1 else ck for ck in part["circuit_key"]]
        parts.append(part)
    multi = pd.concat(parts, ignore_index=True)

    oe = compute_order_effect(multi, target_kind="quali", years=sorted(multi["year"].unique()))
    assert oe["target"] == "quali"
    assert len(oe["models"]) == 4
    for m in oe["models"]:
        assert len(m["bins"]) == 6
        assert m["overallRho"] is not None
