"""Tests for WithinTrackModel, PooledInteractionModel, and LOYO evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from f1_predictor.config import (
    NIGHT_CIRCUITS,
    POST_QUALI_RACE_FEATURES,
    REGULATION_BREAK_YEARS,
    CornerConfig,
    StintConfig,
    WorkflowConfig,
    canonicalize_circuit_key,
)
from f1_predictor.features.hierarchical import (
    apply_teammate_practice_imputation,
    compute_hierarchical_features,
    compute_weekend_standardized_signals,
    resolve_constructor_lineage,
)
from f1_predictor.models.evaluation import (
    CausalBacktestBundle,
    _HierarchicalPriorModel,
    _TeamPriorModel,
    _baseline_predictions,
    compute_order_effect,
    compute_weekend_ranking_metrics,
    evaluate_models_causal,
    evaluate_models_loyo,
)
from f1_predictor.models.pooled_interaction import (
    INTERACTION_PAIRS_RACE_POST_QUALI,
    PooledInteractionModel,
)
from f1_predictor.models.within_track import (
    WithinTrackModel,
    compute_rankit_targets,
    invert_rankit_predictions,
)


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


def test_canonicalize_circuit_key_all_aliases_and_configs():
    expected = {
        "spa": "spa_francorchamps",
        "spa-francorchamps": "spa_francorchamps",
        "Spa-Francorchamps": "spa_francorchamps",
        "abu_dhabi": "yas_marina_circuit",
        "yas_marina": "yas_marina_circuit",
        "Yas Island": "yas_marina_circuit",
        "qatar": "lusail",
        "Lusail": "lusail",
        "barcelona": "catalunya",
        "Montmeló": "catalunya",
        "budapest": "hungaroring",
        "mexico": "mexico_city",
        "Mexico City": "mexico_city",
        "madrid": "madring",
        "Madring": "madring",
        "sakhir": "bahrain",
        "monte_carlo": "monaco",
        "Monte Carlo": "monaco",
        "spielberg": "austria",
        "red_bull_ring": "austria",
        "Red Bull Ring": "austria",
        "sao_paulo": "interlagos",
        "São Paulo": "interlagos",
        "Montréal": "montreal",
        "kuala_lumpur": "kuala_lumpur",
        "Sepang": "kuala_lumpur",
    }
    for raw, canon in expected.items():
        assert canonicalize_circuit_key(raw) == canon

    # Substring guard: 'spain' must NEVER match 'spa' -> 'spa_francorchamps'
    assert canonicalize_circuit_key("Spain") == "catalunya"
    assert canonicalize_circuit_key("imola", "Italy Grand Prix") == "imola"
    assert canonicalize_circuit_key("las_vegas", "United States Grand Prix") == "las_vegas"

    assert REGULATION_BREAK_YEARS == frozenset({2026})
    assert NIGHT_CIRCUITS == frozenset(
        {"bahrain", "jeddah", "lusail", "yas_marina_circuit", "singapore", "las_vegas"}
    )

    sc = StintConfig()
    assert sc.fuel_burn_s_per_lap == pytest.approx(0.059)
    assert sc.fuel_burn_2026_s_per_lap == pytest.approx(0.045)
    assert sc.compound_prior_pct == {"SOFT": 0.0, "MEDIUM": 0.60, "HARD": 1.05}
    assert sc.steady_run_max_step_pct == pytest.approx(0.025)
    assert sc.deg_prior_tau_sq == pytest.approx(0.02 ** 2)
    assert sc.deg_min_lap_sigma_sq == pytest.approx(0.15 ** 2)

    wc = WorkflowConfig()
    assert wc.night_session_weights == {"FP2": 0.50, "FP3": 0.35, "FP1": 0.15}
    assert wc.sprint_2022_2023_pre_quali_weights == {"FP1": 1.0}

    cc = CornerConfig()
    assert cc.regime_mode == "fixed_kmh"
    assert cc.lateral_g_thresholds == (2.5, 4.0)

    for col in (
        "grid_position",
        "quali_time_delta",
        "grid_penalty_delta",
        "quali_position",
        "pit_lane_start_flag",
        "quali_no_time_flag",
    ):
        assert col in POST_QUALI_RACE_FEATURES
    assert ("corners_per_km", "grid_position") in INTERACTION_PAIRS_RACE_POST_QUALI
    assert ("pct_slow_corners", "grid_position") in INTERACTION_PAIRS_RACE_POST_QUALI


def test_cross_year_lineage_carryover_reg_break_and_cadillac_cold_start():
    """Verify cross-year conjugate carryover across rebrands, 2026 reg-break shrinkage, and Cadillac cold start."""
    rows = []
    # 2023-2025: 3 constructors across rebrands + 2 rounds/year
    # Red Bull (fast), AlphaTauri->RB->Racing Bulls (midfield), Alfa Romeo->Kick Sauber->Audi (slow)
    yearly_rosters = {
        2023: [
            ("VER", "Red Bull Racing", -1.2, 1),
            ("PER", "Red Bull Racing", -0.8, 2),
            ("TSU", "AlphaTauri", 0.0, 3),
            ("RIC", "AlphaTauri", 0.2, 4),
            ("BOT", "Alfa Romeo", 0.8, 5),
            ("ZHO", "Alfa Romeo", 1.0, 6),
        ],
        2024: [
            ("VER", "Red Bull Racing", -1.2, 1),
            ("PER", "Red Bull Racing", -0.8, 2),
            ("TSU", "RB", 0.0, 3),
            ("RIC", "RB", 0.2, 4),
            ("BOT", "Kick Sauber", 0.8, 5),
            ("ZHO", "Kick Sauber", 1.0, 6),
        ],
        2025: [
            ("VER", "Red Bull Racing", -1.2, 1),
            ("LAW", "Red Bull Racing", -0.6, 2),
            ("TSU", "Racing Bulls", -0.1, 3),
            ("HAD", "Racing Bulls", 0.1, 4),
            ("HUL", "Kick Sauber", 0.7, 5),
            ("BOR", "Kick Sauber", 0.9, 6),
        ],
        2026: [
            ("VER", "Red Bull Racing", -0.5, 1),
            ("LAW", "Red Bull Racing", -0.3, 2),
            ("TSU", "Racing Bulls", -0.1, 3),
            ("HAD", "Racing Bulls", 0.1, 4),
            ("HUL", "Audi", 0.2, 5),
            ("BOR", "Audi", 0.4, 6),
            ("BOT", "Cadillac", 0.0, 7),
            ("PER", "Cadillac", 0.2, 8),
        ],
    }
    for yr, entries in yearly_rosters.items():
        for rnum, ckey in ((1, "bahrain"), (2, "jeddah")):
            for drv, team, qt, pos in entries:
                rows.append(
                    {
                        "year": yr,
                        "round_num": rnum,
                        "circuit_key": ckey,
                        "Driver": drv,
                        "Team": team,
                        "quali_time_delta": qt,
                        "quali_position": float(pos),
                        "race_position": float(pos),
                    }
                )
    df = pd.DataFrame(rows)
    feat = compute_hierarchical_features(df)

    # Lineage ID checks
    assert set(feat.loc[feat["Team"].isin(["AlphaTauri", "RB", "Racing Bulls"]), "constructor_lineage_id"]) == {"rb_faenza"}
    assert set(feat.loc[feat["Team"].isin(["Alfa Romeo", "Kick Sauber", "Audi"]), "constructor_lineage_id"]) == {"sauber_hinwil"}
    assert set(feat.loc[feat["Team"] == "Cadillac", "constructor_lineage_id"]) == {"cadillac_2026"}

    # Round 1 of 2023 (min_dataset_year) starts at 0.0
    r1_2023 = feat[(feat["year"] == 2023) & (feat["round_num"] == 1)]
    assert np.allclose(r1_2023["quali_constructor_rolling_form"], 0.0)

    # Standard off-season 2023 -> 2024: Red Bull & Sauber carry 0.55 * c_end_2023 (non-zero, faster RBR < slower Sauber)
    r1_2024 = feat[(feat["year"] == 2024) & (feat["round_num"] == 1)].set_index("Driver")
    assert r1_2024.loc["VER", "quali_constructor_rolling_form"] < -0.3
    assert r1_2024.loc["BOT", "quali_constructor_rolling_form"] > 0.3
    assert not bool(r1_2024.loc["BOT", "is_new_entrant"])
    assert not bool(r1_2024.loc["TSU", "is_new_entrant"])

    # 2026 regulation break: Audi (sauber_hinwil) inherits sharply shrunk 0.15 * c_end_2025 vs 2025's 0.55 carryover
    r1_2025 = feat[(feat["year"] == 2025) & (feat["round_num"] == 1)].set_index("Driver")
    r1_2026 = feat[(feat["year"] == 2026) & (feat["round_num"] == 1)].set_index("Driver")
    assert abs(r1_2026.loc["VER", "quali_constructor_rolling_form"]) < 0.4 * abs(
        r1_2025.loc["VER", "quali_constructor_rolling_form"]
    )
    assert abs(r1_2026.loc["HUL", "quali_constructor_rolling_form"]) < 0.4 * abs(
        r1_2025.loc["HUL", "quali_constructor_rolling_form"]
    )
    assert not bool(r1_2026.loc["HUL", "is_new_entrant"])

    # Cadillac in 2026 is a genuine new entrant: is_new_entrant=True and cold-start constructor prior = 0.0
    assert bool(r1_2026.loc["BOT", "is_new_entrant"])
    assert r1_2026.loc["BOT", "quali_constructor_rolling_form"] == pytest.approx(0.0)
    # Round 2 of 2026 uses cold-start k_c_new_entrant = 1.0 (faster adaptation than k_c = 2.0)
    r2_2026 = feat[(feat["year"] == 2026) & (feat["round_num"] == 2)].set_index("Driver")
    y_q, _ = compute_weekend_standardized_signals(df)
    r1_cad_sig = y_q[(df["year"] == 2026) & (df["round_num"] == 1) & (df["Team"] == "Cadillac")].mean()
    # With k_c_new_entrant=1.0 and 2 drivers in R1 (w_sum=2.0), c_hat = (2 * r1_cad_sig) / (1.0 + 2.0)
    assert r2_2026.loc["BOT", "quali_constructor_rolling_form"] == pytest.approx((2.0 * r1_cad_sig) / 3.0)

    # Zero future-year leakage: truncating 2026 must yield bitwise-identical 2023-2025 priors
    feat_no_2026 = compute_hierarchical_features(df[df["year"] < 2026].copy())
    cols = ["quali_constructor_rolling_form", "quali_driver_within_constructor_offset", "race_hierarchical_prior_score"]
    a = feat[feat["year"] < 2026].sort_values(["year", "round_num", "Driver"])[cols].to_numpy()
    b = feat_no_2026.sort_values(["year", "round_num", "Driver"])[cols].to_numpy()
    assert np.allclose(a, b)


def test_unknown_team_nan_guard_never_pools_unrelated_drivers():
    assert resolve_constructor_lineage(np.nan, "SAR") == ("unknown_SAR", False)
    assert resolve_constructor_lineage("", "BOR") == ("unknown_BOR", False)
    assert resolve_constructor_lineage(None, "STR") == ("unknown_STR", False)
    assert resolve_constructor_lineage("Red Bull Racing", "VER") == ("red_bull", True)

    df = pd.DataFrame(
        [
            # Round 1: SAR has NaN Team (fast), BOR has empty Team (slow), VER & PER at Red Bull
            {"year": 2024, "round_num": 1, "circuit_key": "bahrain", "Driver": "SAR", "Team": np.nan, "quali_time_delta": -1.0, "quali_position": 1.0, "race_position": 1.0, "quali_pace_delta": np.nan},
            {"year": 2024, "round_num": 1, "circuit_key": "bahrain", "Driver": "BOR", "Team": "", "quali_time_delta": 1.5, "quali_position": 4.0, "race_position": 4.0, "quali_pace_delta": 1.4},
            {"year": 2024, "round_num": 1, "circuit_key": "bahrain", "Driver": "VER", "Team": "Red Bull Racing", "quali_time_delta": -0.4, "quali_position": 2.0, "race_position": 2.0, "quali_pace_delta": -0.4},
            {"year": 2024, "round_num": 1, "circuit_key": "bahrain", "Driver": "PER", "Team": "Red Bull Racing", "quali_time_delta": 0.0, "quali_position": 3.0, "race_position": 3.0, "quali_pace_delta": np.nan},
            # Round 2
            {"year": 2024, "round_num": 2, "circuit_key": "jeddah", "Driver": "SAR", "Team": np.nan, "quali_time_delta": 0.2, "quali_position": 3.0, "race_position": 3.0, "quali_pace_delta": np.nan},
            {"year": 2024, "round_num": 2, "circuit_key": "jeddah", "Driver": "BOR", "Team": "", "quali_time_delta": 1.2, "quali_position": 4.0, "race_position": 4.0, "quali_pace_delta": 1.0},
            {"year": 2024, "round_num": 2, "circuit_key": "jeddah", "Driver": "VER", "Team": "Red Bull Racing", "quali_time_delta": -0.5, "quali_position": 1.0, "race_position": 1.0, "quali_pace_delta": -0.5},
            {"year": 2024, "round_num": 2, "circuit_key": "jeddah", "Driver": "PER", "Team": "Red Bull Racing", "quali_time_delta": -0.2, "quali_position": 2.0, "race_position": 2.0, "quali_pace_delta": -0.2},
        ]
    )
    feat = compute_hierarchical_features(df)
    r2 = feat[feat["round_num"] == 2].set_index("Driver")
    assert r2.loc["SAR", "constructor_lineage_id"] == "unknown_SAR"
    assert r2.loc["BOR", "constructor_lineage_id"] == "unknown_BOR"
    assert not bool(r2.loc["SAR", "is_new_entrant"])
    assert not bool(r2.loc["BOR", "is_new_entrant"])
    assert r2.loc["SAR", "quali_constructor_rolling_form"] == pytest.approx(0.0)
    assert r2.loc["BOR", "quali_constructor_rolling_form"] == pytest.approx(0.0)
    assert r2.loc["SAR", "quali_driver_within_constructor_offset"] == pytest.approx(0.0)
    assert r2.loc["BOR", "quali_driver_within_constructor_offset"] == pytest.approx(0.0)

    # Teammate borrowing must skip unknown_* (SAR stays NaN) while borrowing for PER from VER (-0.4 * 0.85)
    imp = apply_teammate_practice_imputation(feat, ["quali_pace_delta"])
    r1_imp = imp[imp["round_num"] == 1].set_index("Driver")
    assert pd.isna(r1_imp.loc["SAR", "quali_pace_delta"])
    assert r1_imp.loc["PER", "quali_pace_delta"] == pytest.approx(-0.4 * 0.85)
    assert r1_imp.loc["PER", "missing_fp_quali_flag"] == pytest.approx(1.0)
    assert r1_imp.loc["VER", "missing_fp_quali_flag"] == pytest.approx(0.0)

    # _TeamPriorModel groups by constructor_lineage_id and falls back to global mean for unknown_*
    tp = _TeamPriorModel("quali").fit(feat[feat["round_num"] == 1])
    assert "red_bull" in tp.lineage_means_
    assert "unknown_SAR" not in tp.lineage_means_
    preds = tp.predict(feat[feat["round_num"] == 2])
    r2_idx = list(feat[feat["round_num"] == 2]["Driver"])
    assert preds[r2_idx.index("SAR")] == pytest.approx(tp.global_mean_)
    assert preds[r2_idx.index("VER")] == pytest.approx(tp.lineage_means_["red_bull"])


def test_teammate_practice_imputation_never_leaks_across_weekends_or_post_quali():
    df = pd.DataFrame(
        [
            {"year": 2025, "round_num": 1, "circuit_key": "bahrain", "Driver": "LEC", "Team": "Ferrari", "quali_pace_delta": -0.60, "long_run_pace_delta": -0.50, "quali_time_delta": -0.70, "grid_position": 1.0},
            {"year": 2025, "round_num": 1, "circuit_key": "bahrain", "Driver": "HAM", "Team": "Ferrari", "quali_pace_delta": np.nan, "long_run_pace_delta": np.nan, "quali_time_delta": np.nan, "grid_position": 19.0},
            {"year": 2025, "round_num": 1, "circuit_key": "bahrain", "Driver": "NOR", "Team": "McLaren", "quali_pace_delta": -0.20, "long_run_pace_delta": -0.10, "quali_time_delta": -0.25, "grid_position": 3.0},
            {"year": 2025, "round_num": 2, "circuit_key": "jeddah", "Driver": "LEC", "Team": "Ferrari", "quali_pace_delta": np.nan, "long_run_pace_delta": 0.10, "quali_time_delta": -0.10, "grid_position": 4.0},
            {"year": 2025, "round_num": 2, "circuit_key": "jeddah", "Driver": "HAM", "Team": "Ferrari", "quali_pace_delta": np.nan, "long_run_pace_delta": 0.20, "quali_time_delta": 0.10, "grid_position": 6.0},
        ]
    )
    imp = apply_teammate_practice_imputation(
        df,
        ["quali_pace_delta", "long_run_pace_delta", "quali_time_delta", "grid_position"],
        shrink=0.85,
    )
    # Round 1 HAM borrows Ferrari teammate LEC's R1 practice deltas, NOT McLaren or R2, and NEVER quali_time_delta
    assert imp.loc[1, "quali_pace_delta"] == pytest.approx(-0.60 * 0.85)
    assert imp.loc[1, "long_run_pace_delta"] == pytest.approx(-0.50 * 0.85)
    assert imp.loc[1, "missing_fp_quali_flag"] == pytest.approx(1.0)
    assert imp.loc[1, "missing_fp_long_run_flag"] == pytest.approx(1.0)
    assert pd.isna(imp.loc[1, "quali_time_delta"])
    # Round 2 both Ferraris missing quali_pace_delta -> must remain NaN (no R1 borrowing!)
    assert pd.isna(imp.loc[3, "quali_pace_delta"])
    assert pd.isna(imp.loc[4, "quali_pace_delta"])


def _make_causal_multireg_dataset() -> pd.DataFrame:
    """Build a 2022-2026 synthetic dataset (20 cars 2022-2025, 22 cars 2026) with:
    - rebrands (AlphaTauri->RB->Racing Bulls, Alfa Romeo->Kick Sauber->Audi) + Cadillac 2026
    - Q1 non-qualifiers (quali_time_delta=NaN, finite quali_position)
    - grid penalties (grid_position != quali_position)
    - DNFs (race_classified=False, race_status='DNF') and DNS (race_status='DNS')
    """
    rng = np.random.default_rng(77)
    rows = []
    circuits = [
        (1, "bahrain", {"pct_slow_corners": 0.45, "pct_medium_corners": 0.35, "pct_fast_corners": 0.20, "straight_fraction": 0.45, "corners_per_km": 2.8}),
        (2, "monaco", {"pct_slow_corners": 0.70, "pct_medium_corners": 0.25, "pct_fast_corners": 0.05, "straight_fraction": 0.12, "corners_per_km": 5.7}),
        (3, "monza", {"pct_slow_corners": 0.18, "pct_medium_corners": 0.36, "pct_fast_corners": 0.46, "straight_fraction": 0.62, "corners_per_km": 1.9}),
    ]
    base_teams = [
        ("Red Bull Racing", -0.7),
        ("Ferrari", -0.5),
        ("McLaren", -0.35),
        ("Mercedes", -0.25),
        ("Aston Martin", 0.0),
        ("Alpine", 0.15),
        ("Williams", 0.30),
        ("Haas F1 Team", 0.45),
        ("AlphaTauri", 0.20),
        ("Alfa Romeo", 0.55),
    ]
    for yr in (2022, 2023, 2024, 2025, 2026):
        teams = []
        for tname, base_s in base_teams:
            if tname == "AlphaTauri":
                tn = "AlphaTauri" if yr <= 2023 else ("RB" if yr == 2024 else "Racing Bulls")
            elif tname == "Alfa Romeo":
                tn = "Alfa Romeo" if yr <= 2023 else ("Kick Sauber" if yr <= 2025 else "Audi")
            else:
                tn = tname
            # Huge 2026 reset shift for stress test
            s_val = base_s * (0.2 if yr == 2026 else 1.0) + (0.4 if (yr == 2026 and tn == "Red Bull Racing") else 0.0)
            teams.append((tn, s_val))
        if yr == 2026:
            teams.append(("Cadillac", 0.35))

        for rnum, ckey, fp in circuits:
            car_entries = []
            for ti, (tn, t_pace) in enumerate(teams):
                for seat in (0, 1):
                    drv = f"D{ti:02d}{seat}"
                    drv_off = -0.10 if seat == 0 else 0.10
                    slow = rng.normal(0.0, 1.5)
                    top = rng.normal(0.0, 2.0)
                    qp_delta = t_pace + drv_off + rng.normal(0.0, 0.12)
                    lr_delta = t_pace + drv_off + rng.normal(0.0, 0.15)
                    if ckey == "monaco":
                        q_true = qp_delta - 0.15 * slow + rng.normal(0.0, 0.05)
                    elif ckey == "monza":
                        q_true = qp_delta - 0.12 * top + rng.normal(0.0, 0.05)
                    else:
                        q_true = qp_delta - 0.08 * slow - 0.08 * top + rng.normal(0.0, 0.05)
                    car_entries.append((drv, tn, slow, top, qp_delta, lr_delta, q_true))

            n_cars = len(car_entries)
            q_order = pd.Series([e[6] for e in car_entries]).rank(method="first").to_numpy()
            grid_pos = q_order.copy()
            pen_delta = np.zeros(n_cars, dtype=float)
            # Apply +10 grid penalty to P1 qualifier on round 1 & 3
            if rnum in (1, 3):
                p1_idx = int(np.argmin(q_order))
                grid_pos[p1_idx] = min(float(n_cars), q_order[p1_idx] + 10.0)
                # Shift cars 2..11 forward cleanly
                for k in range(n_cars):
                    if k != p1_idx and 2 <= q_order[k] <= 11:
                        grid_pos[k] -= 1.0
                pen_delta[p1_idx] = grid_pos[p1_idx] - q_order[p1_idx]

            # Race score depends strongly on starting grid + long-run pace
            r_latent = 0.65 * (grid_pos - np.mean(grid_pos)) / np.std(grid_pos) + 0.45 * np.array([e[5] for e in car_entries]) + rng.normal(0.0, 0.15, size=n_cars)
            r_order = pd.Series(r_latent).rank(method="first").to_numpy()

            # Simulate 1 Q1 non-qualifier (last qualifier has NaN quali_time_delta)
            q_last_idx = int(np.argmax(q_order))
            # Simulate 2 DNFs and 1 DNS
            r_sorted = np.argsort(r_order)
            dns_idx = int(r_sorted[-1])
            dnf_indices = {int(r_sorted[-2]), int(r_sorted[-3])}

            for idx, (drv, tn, slow, top, qp_delta, lr_delta, q_true) in enumerate(car_entries):
                is_q_notime = idx == q_last_idx
                is_dns = idx == dns_idx
                is_dnf = idx in dnf_indices
                rows.append(
                    {
                        "year": yr,
                        "round_num": rnum,
                        "circuit_key": ckey,
                        "event_name": ckey.title(),
                        "Driver": drv,
                        "Team": tn,
                        "quali_pace_delta": qp_delta,
                        "best_lap_delta": qp_delta,
                        "s1_delta": qp_delta / 3.0,
                        "s2_delta": qp_delta / 3.0,
                        "s3_delta": qp_delta / 3.0,
                        "theoretical_best_delta": qp_delta,
                        "slow_corner_delta": slow,
                        "medium_corner_delta": 0.0,
                        "fast_corner_delta": 0.0,
                        "speed_trap_delta": top,
                        "top_speed_delta": top,
                        "full_throttle_pct_delta": 0.0,
                        "long_run_pace_delta": lr_delta,
                        "tire_deg_slope_delta": 0.0,
                        "long_run_consistency_delta": 0.0,
                        **fp,
                        "quali_time_delta": np.nan if is_q_notime else q_true,
                        "quali_position": q_order[idx],
                        "grid_position": grid_pos[idx],
                        "grid_penalty_delta": pen_delta[idx],
                        "pit_lane_start_flag": 0.0,
                        "quali_no_time_flag": 1.0 if is_q_notime else 0.0,
                        "race_position": r_order[idx],
                        "race_status": "DNS" if is_dns else ("DNF" if is_dnf else "Finished"),
                        "race_classified": False if (is_dns or is_dnf) else True,
                    }
                )
    return pd.DataFrame(rows)


def test_q1_non_qualifier_retention_and_rankit_scale_invariance():
    df = _make_causal_multireg_dataset()
    y_q, _ = compute_weekend_standardized_signals(df)
    # Q1 non-qualifiers (quali_time_delta is NaN) must still get finite tail z-scores <= 2.5
    q_nan_mask = df["quali_time_delta"].isna() & df["quali_position"].notna()
    assert q_nan_mask.any()
    assert y_q[q_nan_mask].notna().all()
    assert (y_q[q_nan_mask] > 0.5).all()
    assert (y_q[q_nan_mask] <= 2.5).all()

    # compute_weekend_ranking_metrics retains NaN y_true in rank_mask when actual_pos is finite
    y_true = np.array([-1.0, -0.5, 0.0, 0.5, np.nan])
    y_pred = np.array([-0.9, -0.4, 0.1, 0.6, 1.5])
    act_pos = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    met = compute_weekend_ranking_metrics(y_true, y_pred, act_pos)
    assert met["n_drivers"] == 5.0
    assert met["spearman_rho"] == pytest.approx(1.0)
    assert np.isfinite(met["mae"])

    # Rankit transforms 20-car and 22-car fields to symmetric z-scores and inverts to 1..N
    z = compute_rankit_targets(df, "race_position")
    mask_20 = df["year"] == 2025
    mask_22 = df["year"] == 2026
    assert abs(float(np.mean(z[mask_20]))) < 1e-6
    assert abs(float(np.mean(z[mask_22]))) < 1e-6
    inv = invert_rankit_predictions(df, z)
    assert np.allclose(inv[mask_20], df.loc[mask_20, "race_position"], atol=0.6)
    assert np.allclose(inv[mask_22], df.loc[mask_22, "race_position"], atol=0.6)


def test_evaluate_models_causal_zero_leakage_dual_race_and_2026_stress_test():
    df = _make_causal_multireg_dataset()

    # 1. Qualifying causal evaluation: retains all 20 drivers in 2023-2025 and 22 in 2026 (including Q1 no-time)
    q_bt = evaluate_models_causal(df, target_kind="quali", min_circuit_samples=40)
    assert isinstance(q_bt, CausalBacktestBundle)
    assert q_bt.classified_summary_table.empty
    assert set(q_bt.predictions[q_bt.predictions["split"] == "eval"]["year"].unique()) == {2023, 2024, 2025}
    assert set(q_bt.predictions[q_bt.predictions["split"] == "stress_test"]["year"].unique()) == {2026}

    q_eval_pw = q_bt.per_weekend_metrics[
        (q_bt.per_weekend_metrics["split"] == "eval")
        & (q_bt.per_weekend_metrics["model"] == "pooled_interaction_ridge")
    ]
    assert (q_eval_pw["n_drivers"] == 20.0).all()
    q_2026_pw = q_bt.per_weekend_metrics[
        (q_bt.per_weekend_metrics["split"] == "stress_test")
        & (q_bt.per_weekend_metrics["model"] == "pooled_interaction_ridge")
    ]
    assert (q_2026_pw["n_drivers"] == 22.0).all()

    q_sum = q_bt.summary_table.set_index("model")
    assert bool(q_sum.loc["hierarchical_prior_baseline", "is_primary_baseline"]) is True
    assert bool(q_sum.loc["pooled_interaction_ridge", "is_primary_baseline"]) is False
    assert q_sum.loc["pooled_interaction_ridge", "spearman_rho"] > 0.80
    assert not q_bt.stress_test_2026_summary.empty

    # 2. Strict zero future-year leakage: corrupt 2026 wildly -> 2023-2025 predictions & metrics MUST be identical!
    df_corrupt = df.copy()
    m26 = df_corrupt["year"] == 2026
    df_corrupt.loc[m26, "quali_time_delta"] = -df_corrupt.loc[m26, "quali_time_delta"].fillna(1.0) * 5.0
    df_corrupt.loc[m26, "quali_position"] = 23.0 - df_corrupt.loc[m26, "quali_position"]
    q_bt_corrupt = evaluate_models_causal(df_corrupt, target_kind="quali", min_circuit_samples=40)

    a_eval = q_bt.predictions[q_bt.predictions["split"] == "eval"].sort_values(["year", "round_num", "Driver"])
    b_eval = q_bt_corrupt.predictions[q_bt_corrupt.predictions["split"] == "eval"].sort_values(["year", "round_num", "Driver"])
    pred_cols = [c for c in a_eval.columns if c.startswith("pred_")]
    assert np.allclose(a_eval[pred_cols].to_numpy(), b_eval[pred_cols].to_numpy(), equal_nan=True)

    # 3. Post-quali race: dual all_starters (19 after DNS excluded) + classified_finishers (17 after 2 DNFs excluded)
    rpq_bt = evaluate_models_causal(
        df,
        target_kind="race_post_quali",
        min_circuit_samples=40,
        within_season_online=True,
    )
    assert not rpq_bt.summary_table.empty
    assert not rpq_bt.classified_summary_table.empty
    assert not rpq_bt.stress_test_2026_summary.empty
    assert not rpq_bt.classified_stress_2026_summary.empty

    # DNS must be excluded from predictions & all_starters
    assert not (rpq_bt.predictions["race_status"] == "DNS").any()
    pw_all = rpq_bt.per_weekend_metrics[
        (rpq_bt.per_weekend_metrics["split"] == "eval")
        & (rpq_bt.per_weekend_metrics["eval_subset"] == "all_starters")
        & (rpq_bt.per_weekend_metrics["model"] == "pooled_hierarchical_elasticnet")
    ]
    pw_cls = rpq_bt.per_weekend_metrics[
        (rpq_bt.per_weekend_metrics["split"] == "eval")
        & (rpq_bt.per_weekend_metrics["eval_subset"] == "classified_finishers")
        & (rpq_bt.per_weekend_metrics["model"] == "pooled_hierarchical_elasticnet")
    ]
    assert (pw_all["n_drivers"] == 19.0).all()
    assert (pw_cls["n_drivers"] == 17.0).all()

    # quali_grid_baseline must sort by grid_position (not unpenalized quali_position)
    wk_pen = df[(df["year"] == 2024) & (df["round_num"] == 1)].copy()
    grid_bl = _baseline_predictions(wk_pen, "race_post_quali")
    assert np.allclose(grid_bl, wk_pen["grid_position"].to_numpy(dtype=float))
    wk_no_grid = wk_pen.drop(columns=["grid_position"])
    grid_bl_fallback = _baseline_predictions(wk_no_grid, "race_post_quali")
    assert np.allclose(grid_bl_fallback, wk_no_grid["quali_position"].to_numpy(dtype=float))

    # _HierarchicalPriorModel passes through causal score cleanly with zero fit leakage
    hp = _HierarchicalPriorModel("quali").fit(df[df["year"] < 2026])
    feat_full = compute_hierarchical_features(df)
    hp_preds = hp.predict(feat_full[feat_full["year"] == 2026])
    assert np.allclose(hp_preds, feat_full.loc[feat_full["year"] == 2026, "quali_hierarchical_prior_score"])

    # compute_order_effect must be strictly causal (train_year < test_year)
    oe = compute_order_effect(df, target_kind="race_post_quali", years=(2022, 2023, 2024, 2025))
    assert 2022 not in oe["years"]
    assert oe["years"] == [2023, 2024, 2025]


def test_attrition_models_in_evaluate_models_causal_and_zero_leakage():
    """Verify attrition_pure_history & attrition_covariate in evaluate_models_causal with proper scores & zero leakage."""
    from f1_predictor.models import (
        AttritionRaceForecast,
        CausalBacktestBundle as ExportedCausalBundle,
        HierarchicalAttritionModel,
        evaluate_championship_backtest,
        evaluate_models_causal as exported_eval_causal,
        score_race_probabilities,
        simulate_remaining_championship,
    )

    assert ExportedCausalBundle is CausalBacktestBundle
    assert exported_eval_causal is evaluate_models_causal
    assert HierarchicalAttritionModel is not None
    assert AttritionRaceForecast is not None
    assert callable(score_race_probabilities)
    assert callable(evaluate_championship_backtest)
    assert callable(simulate_remaining_championship)

    df = _make_causal_multireg_dataset()
    prob_metric_cols = ["brier_win", "brier_top3", "brier_top10", "log_loss_win", "order_log_score"]
    prob_pred_cols = ["p_win", "p_top3", "p_top10", "rank_p10", "rank_p50", "rank_p90"]

    for tkind in ("race", "race_post_quali"):
        bt = evaluate_models_causal(df, target_kind=tkind, min_circuit_samples=40, within_season_online=False)
        assert isinstance(bt, CausalBacktestBundle)

        for tbl in (bt.summary_table, bt.stress_test_2026_summary):
            idx_tbl = tbl.set_index("model")
            assert "attrition_pure_history" in idx_tbl.index
            assert "attrition_covariate" in idx_tbl.index
            assert int(idx_tbl.loc["attrition_pure_history", "tier"]) == 0
            assert bool(idx_tbl.loc["attrition_pure_history", "is_primary_baseline"]) is True
            assert int(idx_tbl.loc["attrition_covariate", "tier"]) == 2
            assert bool(idx_tbl.loc["attrition_covariate", "is_primary_baseline"]) is False

            for mname in ("attrition_pure_history", "attrition_covariate"):
                vals = idx_tbl.loc[mname, prob_metric_cols].to_numpy(dtype=float)
                assert np.all(np.isfinite(vals)), f"{tkind}/{mname} has non-finite prob metrics: {vals}"
                assert 0.0 <= float(idx_tbl.loc[mname, "brier_win"]) <= 1.0
                assert 0.0 <= float(idx_tbl.loc[mname, "brier_top3"]) <= 1.0
                assert float(idx_tbl.loc[mname, "order_log_score"]) < 0.0

            # Point-only models must have NaN probabilistic metrics
            for pt_model in ("pooled_interaction_ridge", "hierarchical_prior_baseline", "random_shuffle"):
                pt_vals = idx_tbl.loc[pt_model, prob_metric_cols].to_numpy(dtype=float)
                assert np.all(np.isnan(pt_vals))

        # per_weekend_metrics checks
        pw = bt.per_weekend_metrics
        for mname in ("attrition_pure_history", "attrition_covariate"):
            sub_pw = pw[pw["model"] == mname]
            assert len(sub_pw) > 0
            assert np.all(np.isfinite(sub_pw[prob_metric_cols].to_numpy(dtype=float)))
        sub_pt = pw[pw["model"] == "pooled_interaction_ridge"]
        assert np.all(np.isnan(sub_pt[prob_metric_cols].to_numpy(dtype=float)))

        # Per-driver prediction & probability columns in CausalBacktestBundle.predictions
        preds_df = bt.predictions
        for col in (
            ["pred_attrition_pure_history", "pred_attrition_covariate"]
            + prob_pred_cols
            + [f"attrition_pure_history_{c}" for c in prob_pred_cols]
            + [f"attrition_covariate_{c}" for c in prob_pred_cols]
        ):
            assert col in preds_df.columns
            assert np.all(np.isfinite(preds_df[col].to_numpy(dtype=float)))

        assert (preds_df["rank_p10"] <= preds_df["rank_p50"]).all()
        assert (preds_df["rank_p50"] <= preds_df["rank_p90"]).all()
        for _, wk in preds_df.groupby(["year", "round_num"]):
            assert wk["p_win"].sum() == pytest.approx(1.0, abs=1e-6)
            assert wk["p_top3"].sum() == pytest.approx(3.0, abs=1e-6)
            assert wk["p_top10"].sum() == pytest.approx(10.0, abs=1e-6)
            assert wk["attrition_pure_history_p_win"].sum() == pytest.approx(1.0, abs=1e-6)

        assert bt.summary_table.set_index("model").loc["attrition_covariate", "spearman_rho"] > 0.70

    # Strict zero future leakage: corrupt 2026 AND Round 3 of 2025 -> 2023-2024 and 2025 R1-R2 must be identical!
    rpq_base = evaluate_models_causal(df, target_kind="race_post_quali", min_circuit_samples=40, within_season_online=False)
    df_future_corrupt = df.copy()
    fut_mask = (df_future_corrupt["year"] == 2026) | (
        (df_future_corrupt["year"] == 2025) & (df_future_corrupt["round_num"] >= 3)
    )
    df_future_corrupt.loc[fut_mask, "race_position"] = 23.0 - df_future_corrupt.loc[fut_mask, "race_position"]
    df_future_corrupt.loc[fut_mask, "grid_position"] = 23.0 - df_future_corrupt.loc[fut_mask, "grid_position"]
    df_future_corrupt.loc[fut_mask, "long_run_pace_delta"] = -df_future_corrupt.loc[fut_mask, "long_run_pace_delta"] * 3.0
    rpq_corrupt = evaluate_models_causal(
        df_future_corrupt, target_kind="race_post_quali", min_circuit_samples=40, within_season_online=False
    )

    past_mask_a = (rpq_base.predictions["year"] < 2025) | (
        (rpq_base.predictions["year"] == 2025) & (rpq_base.predictions["round_num"] <= 2)
    )
    past_mask_b = (rpq_corrupt.predictions["year"] < 2025) | (
        (rpq_corrupt.predictions["year"] == 2025) & (rpq_corrupt.predictions["round_num"] <= 2)
    )
    a_sub = rpq_base.predictions[past_mask_a].sort_values(["year", "round_num", "Driver"])
    b_sub = rpq_corrupt.predictions[past_mask_b].sort_values(["year", "round_num", "Driver"])
    check_cols = (
        ["pred_attrition_pure_history", "pred_attrition_covariate"]
        + prob_pred_cols
        + [f"attrition_pure_history_{c}" for c in prob_pred_cols]
        + [f"attrition_covariate_{c}" for c in prob_pred_cols]
    )
    assert np.allclose(a_sub[check_cols].to_numpy(), b_sub[check_cols].to_numpy(), equal_nan=True)

    pw_past_a = rpq_base.per_weekend_metrics[
        (rpq_base.per_weekend_metrics["model"].isin(["attrition_pure_history", "attrition_covariate"]))
        & (
            (rpq_base.per_weekend_metrics["year"] < 2025)
            | ((rpq_base.per_weekend_metrics["year"] == 2025) & (rpq_base.per_weekend_metrics["round_num"] <= 2))
        )
    ].sort_values(["model", "year", "round_num", "eval_subset"])
    pw_past_b = rpq_corrupt.per_weekend_metrics[
        (rpq_corrupt.per_weekend_metrics["model"].isin(["attrition_pure_history", "attrition_covariate"]))
        & (
            (rpq_corrupt.per_weekend_metrics["year"] < 2025)
            | ((rpq_corrupt.per_weekend_metrics["year"] == 2025) & (rpq_corrupt.per_weekend_metrics["round_num"] <= 2))
        )
    ].sort_values(["model", "year", "round_num", "eval_subset"])
    assert np.allclose(pw_past_a[prob_metric_cols].to_numpy(), pw_past_b[prob_metric_cols].to_numpy(), equal_nan=True)

    # Sequential live update check: perturbing 2025 Round 1 race_position leaves 2025 Round 1 unchanged
    # while updating 2025 Round 2 attrition_pure_history predictions (even when within_season_online=False)
    df_r1_pert = df.copy()
    r1_25_mask = (df_r1_pert["year"] == 2025) & (df_r1_pert["round_num"] == 1)
    df_r1_pert.loc[r1_25_mask, "race_position"] = 21.0 - df_r1_pert.loc[r1_25_mask, "race_position"]
    rpq_r1 = evaluate_models_causal(
        df_r1_pert, target_kind="race_post_quali", min_circuit_samples=40, within_season_online=False
    )

    r1_base = rpq_base.predictions[(rpq_base.predictions["year"] == 2025) & (rpq_base.predictions["round_num"] == 1)].sort_values("Driver")
    r1_pert = rpq_r1.predictions[(rpq_r1.predictions["year"] == 2025) & (rpq_r1.predictions["round_num"] == 1)].sort_values("Driver")
    assert np.allclose(
        r1_base["pred_attrition_pure_history"].to_numpy(),
        r1_pert["pred_attrition_pure_history"].to_numpy(),
    )

    r2_base = rpq_base.predictions[(rpq_base.predictions["year"] == 2025) & (rpq_base.predictions["round_num"] == 2)].sort_values("Driver")
    r2_pert = rpq_r1.predictions[(rpq_r1.predictions["year"] == 2025) & (rpq_r1.predictions["round_num"] == 2)].sort_values("Driver")
    assert not np.allclose(
        r2_base["pred_attrition_pure_history"].to_numpy(),
        r2_pert["pred_attrition_pure_history"].to_numpy(),
    )
    # Whereas static attrition_covariate (within_season_online=False) stays invariant to 2025 Round 1
    assert np.allclose(
        r2_base["pred_attrition_covariate"].to_numpy(),
        r2_pert["pred_attrition_covariate"].to_numpy(),
    )


