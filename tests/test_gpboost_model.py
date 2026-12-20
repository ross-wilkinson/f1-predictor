"""Unit tests for GPBoostMixedEffectsModel and TreeSHAP interaction auditing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from f1_predictor.models.gpboost_model import (
    GPBoostMixedEffectsModel,
    build_group_data_matrix,
    compute_shap_audit,
)


def _make_synthetic_f1_panel(
    *,
    years: tuple[int, ...] = (2022, 2023, 2024),
    n_rounds: int = 6,
    seed: int = 42,
    nonlinear: bool = False,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    teams = [
        ("Red Bull Racing", "VER", "PER", -0.8),
        ("Ferrari", "LEC", "SAI", -0.4),
        ("McLaren", "NOR", "PIA", 0.0),
        ("Mercedes", "HAM", "RUS", 0.1),
        ("Haas F1 Team", "MAG", "HUL", 0.7),
    ]
    rows: list[dict[str, object]] = []
    for yr in years:
        # Season shock per team
        season_shock = {t[0]: float(rng.normal(scale=0.15)) for t in teams}
        for r in range(1, n_rounds + 1):
            ckey = f"track_{r % 3}"
            pct_slow = 0.25 if r % 3 == 0 else (0.55 if r % 3 == 1 else 0.35)
            pct_fast = 0.50 if r % 3 == 0 else (0.15 if r % 3 == 1 else 0.35)
            straight_frac = 0.70 if r % 3 == 0 else (0.35 if r % 3 == 1 else 0.50)
            corners_km = 2.2 if r % 3 == 0 else (4.1 if r % 3 == 1 else 3.1)

            wk_rows: list[dict[str, object]] = []
            for team_name, d1, d2, base_car in teams:
                for drv, d_skill in ((d1, -0.15), (d2, 0.15)):
                    q_pace = base_car + season_shock[team_name] + d_skill + float(rng.normal(scale=0.25))
                    lr_pace = base_car + season_shock[team_name] + d_skill + float(rng.normal(scale=0.30))
                    tire_deg = float(rng.normal(scale=0.05))
                    top_spd = float(rng.normal(scale=0.8))
                    slow_c = float(rng.normal(scale=0.2)) + 0.3 * q_pace
                    med_c = float(rng.normal(scale=0.2)) + 0.3 * q_pace
                    fast_c = float(rng.normal(scale=0.2)) + 0.3 * q_pace

                    if nonlinear:
                        # Strong threshold cliff + pairwise interaction
                        q_true = (
                            1.5 * np.where(q_pace > 0.0, 0.8, -0.8)
                            + 0.7 * (slow_c * pct_slow * 4.0)
                            + float(rng.normal(scale=0.10))
                        )
                    else:
                        q_true = (
                            0.85 * q_pace
                            + 0.25 * base_car
                            + 0.20 * season_shock[team_name]
                            + 0.15 * d_skill
                            + float(rng.normal(scale=0.15))
                        )
                    wk_rows.append(
                        {
                            "year": yr,
                            "round_num": r,
                            "circuit_key": ckey,
                            "Team": team_name,
                            "Driver": drv,
                            "quali_pace_delta": q_pace,
                            "best_lap_delta": q_pace + float(rng.normal(scale=0.08)),
                            "s1_delta": 0.33 * q_pace + float(rng.normal(scale=0.05)),
                            "s2_delta": 0.33 * q_pace + float(rng.normal(scale=0.05)),
                            "s3_delta": 0.33 * q_pace + float(rng.normal(scale=0.05)),
                            "theoretical_best_delta": q_pace - 0.1,
                            "slow_corner_delta": slow_c,
                            "medium_corner_delta": med_c,
                            "fast_corner_delta": fast_c,
                            "speed_trap_delta": top_spd + float(rng.normal(scale=0.2)),
                            "top_speed_delta": top_spd,
                            "full_throttle_pct_delta": float(rng.normal(scale=0.5)),
                            "long_run_pace_delta": lr_pace,
                            "tire_deg_slope_delta": tire_deg,
                            "long_run_consistency_delta": float(rng.normal(scale=0.1)),
                            "sprint_race_pos": np.nan,
                            "sprint_quali_pos": np.nan if yr == 2022 else float(rng.integers(1, 11)),
                            "sprint_quali_pace_delta": np.nan if yr == 2022 else float(rng.normal(scale=0.3)),
                            "pct_slow_corners": pct_slow,
                            "pct_medium_corners": max(0.05, 1.0 - pct_slow - pct_fast),
                            "pct_fast_corners": pct_fast,
                            "straight_fraction": straight_frac,
                            "corners_per_km": corners_km,
                            "quali_time_delta": q_true,
                            "race_score_latent": lr_pace + 0.5 * q_true + float(rng.normal(scale=0.2)),
                            "race_classified": True,
                            "race_status": "Finished",
                            "grid_penalty_delta": 0.0,
                            "pit_lane_start_flag": 0.0,
                            "quali_no_time_flag": 0.0,
                        }
                    )
            wk_df = pd.DataFrame(wk_rows)
            wk_df["quali_position"] = wk_df["quali_time_delta"].rank(method="first").astype(float)
            wk_df["grid_position"] = wk_df["quali_position"]
            wk_df["race_position"] = wk_df["race_score_latent"].rank(method="first").astype(float)
            rows.extend(wk_df.drop(columns=["race_score_latent"]).to_dict(orient="records"))
    return pd.DataFrame(rows)


def test_fit_predict_all_targets_and_variants() -> None:
    df = _make_synthetic_f1_panel()
    train_df = df[df["year"] < 2024].copy()
    test_df = df[df["year"] == 2024].copy()

    # Inject a Q1 non-qualifier (NaN quali_time_delta) in test_df
    test_df.loc[test_df.index[0], "quali_time_delta"] = np.nan

    for tk in ("quali", "race", "race_post_quali"):
        for include_rolling in (True, False):
            m = GPBoostMixedEffectsModel(
                target_kind=tk,
                include_rolling_priors=include_rolling,
                max_depth_candidates=(2, 3),
                max_boost_round=80,
                early_stopping_rounds=15,
                random_state=42,
            ).fit(train_df)
            preds = m.predict(test_df)
            assert preds.shape == (len(test_df),)
            assert np.all(np.isfinite(preds))
            assert "constructor_lineage_id_var" in m.variance_components_
            assert "constructor_lineage_season_var" in m.variance_components_
            assert "driver_var" in m.variance_components_
            assert m.selected_params_["max_depth"] in (2, 3)


def test_unseen_team_and_new_season_handling() -> None:
    df = _make_synthetic_f1_panel(years=(2022, 2023), n_rounds=8, seed=7)
    # Give VER a clear skill advantage over PER in training
    m = GPBoostMixedEffectsModel(
        target_kind="quali",
        include_rolling_priors=False,
        max_depth_candidates=(2,),
        max_boost_round=40,
        random_state=7,
    ).fit(df)

    # Construct 2026 Cadillac rows: one known driver (VER), one brand-new driver (NEW)
    base_row = df.iloc[0].to_dict()
    cad_known = dict(base_row, year=2026, round_num=1, Team="Cadillac", Driver="VER")
    cad_new = dict(base_row, year=2026, round_num=1, Team="Cadillac", Driver="NEW")
    rb_new_yr = dict(base_row, year=2026, round_num=1, Team="Red Bull Racing", Driver="NEW")
    test_df = pd.DataFrame([cad_known, cad_new, rb_new_yr])
    for col in ("constructor_lineage_id", "quali_constructor_rolling_form", "quali_driver_within_constructor_offset", "quali_hierarchical_prior_score"):
        test_df.pop(col, None) if col in test_df else None

    comps = m.predict_components(test_df)
    gmat = comps["group_data"]
    assert gmat[0, 0] == "cadillac_2026"
    assert gmat[0, 1] == "cadillac_2026_2026"
    assert gmat[2, 0] == "red_bull"
    assert gmat[2, 1] == "red_bull_2026"

    # Brand-new team + brand-new driver + new season => exact zero random effect
    assert comps["random_effect_mean"][1] == pytest.approx(0.0, abs=1e-12)
    # Known driver on Cadillac still differs only by driver RE (not NaN / error)
    assert np.isfinite(comps["random_effect_mean"][0])
    assert np.isfinite(comps["random_effect_mean"][2])
    assert np.all(np.isfinite(comps["response_pred"]))


def test_unknown_team_never_pooled_together() -> None:
    df = pd.DataFrame(
        [
            {"year": 2024, "Team": None, "Driver": "AAA"},
            {"year": 2024, "Team": np.nan, "Driver": "BBB"},
            {"year": 2024, "Team": "", "Driver": "CCC"},
        ]
    )
    g = build_group_data_matrix(df)
    assert list(g[:, 0]) == ["unknown_AAA", "unknown_BBB", "unknown_CCC"]
    assert list(g[:, 1]) == ["unknown_AAA_2024", "unknown_BBB_2024", "unknown_CCC_2024"]
    assert len(set(g[:, 0])) == 3


def test_zero_future_leakage_in_fit_and_predict() -> None:
    df = _make_synthetic_f1_panel(years=(2022, 2023, 2024), n_rounds=6, seed=11)
    train_df = df[df["year"] < 2024].copy()
    test_a = df[df["year"] == 2024].copy().reset_index(drop=True)
    test_b = test_a.copy()

    # Corrupt future rounds (round_num >= 3) strictly: rounds 1-2 must be byte-identical
    fut_mask = test_b["round_num"] >= 3
    test_b.loc[fut_mask, "quali_time_delta"] = test_b.loc[fut_mask, "quali_time_delta"] + 999.0
    test_b.loc[fut_mask, "quali_position"] = 20.0
    test_b.loc[fut_mask, "race_position"] = 1.0

    m = GPBoostMixedEffectsModel(
        target_kind="quali",
        include_rolling_priors=True,
        max_boost_round=60,
        random_state=11,
    ).fit(train_df)

    pa = m.predict(test_a)
    pb = m.predict(test_b)
    early_mask = (test_a["round_num"] < 3).to_numpy()
    np.testing.assert_allclose(pa[early_mask], pb[early_mask], atol=1e-12)

    # Also verify race_post_quali doesn't leak future round targets backward
    m_rpq = GPBoostMixedEffectsModel(
        target_kind="race_post_quali",
        include_rolling_priors=True,
        max_boost_round=60,
        random_state=11,
    ).fit(train_df)
    ra = m_rpq.predict(test_a)
    rb = m_rpq.predict(test_b)
    np.testing.assert_allclose(ra[early_mask], rb[early_mask], atol=1e-12)

    # Verify corrupting ALL future test targets on a pre-computed feature table changes nothing
    test_c = test_a.copy()
    test_c["quali_time_delta"] = -999.0
    test_c["race_position"] = 20.0
    m_pure = GPBoostMixedEffectsModel(
        target_kind="quali",
        include_rolling_priors=False,
        max_boost_round=60,
        random_state=11,
    ).fit(train_df)
    np.testing.assert_allclose(m_pure.predict(test_a), m_pure.predict(test_c), atol=1e-12)


def test_shap_audit_shapes_additivity_alignment_and_nonlinearity() -> None:
    # Build panel with strong non-linearity + interaction; notice sprint_quali_pos absent in 2022
    df = _make_synthetic_f1_panel(years=(2022, 2023, 2024), n_rounds=8, seed=21, nonlinear=True)
    m_2023 = GPBoostMixedEffectsModel(
        target_kind="race",
        include_rolling_priors=False,
        max_depth_candidates=(2,),
        max_boost_round=100,
        early_stopping_rounds=20,
        random_state=21,
    ).fit(df[df["year"] < 2023])
    fd_2023 = m_2023.explain_shap_fold(df[df["year"] == 2023].reset_index(drop=True), year=2023)

    m_2024 = GPBoostMixedEffectsModel(
        target_kind="race",
        include_rolling_priors=False,
        max_depth_candidates=(2,),
        max_boost_round=100,
        early_stopping_rounds=20,
        random_state=21,
    ).fit(df[df["year"] < 2024])
    fd_2024 = m_2024.explain_shap_fold(df[df["year"] == 2024].reset_index(drop=True), year=2024)

    # Confirm expanding-window column mismatch was handled cleanly
    assert "sprint_quali_pos" not in fd_2023.feature_names
    assert "sprint_quali_pos" in fd_2024.feature_names

    assert fd_2023.shap_values.shape == (fd_2023.X_values.shape[0], len(fd_2023.feature_names))
    assert fd_2023.shap_interaction_values.shape == (
        fd_2023.X_values.shape[0],
        len(fd_2023.feature_names),
        len(fd_2023.feature_names),
    )
    assert fd_2023.max_abs_additivity_error < 1e-6
    assert fd_2024.max_abs_additivity_error < 1e-6

    audit = compute_shap_audit([fd_2023, fd_2024], top_main=12, top_interactions=10)
    assert audit["years"] == [2023, 2024]
    assert audit["n_rows"] == fd_2023.X_values.shape[0] + fd_2024.X_values.shape[0]
    assert len(audit["top_features"]) == 12
    assert audit["max_abs_additivity_error"] < 1e-6
    assert len(audit["top_interactions"]) > 0
    for row in audit["top_features"]:
        if row["r2_linear"] is not None:
            assert 0.0 <= row["r2_linear"] <= 1.0
            assert 0.0 <= row["nonlinearity_score"] <= 1.0
            assert abs((row["r2_linear"] + row["nonlinearity_score"]) - 1.0) < 1e-3
    for irow in audit["top_interactions"]:
        assert irow["feature_a"] != irow["feature_b"]
        assert irow["mean_abs_interaction_total"] == pytest.approx(
            2.0 * irow["mean_abs_interaction"], abs=2e-5
        )


def test_single_year_drops_collinear_season_group() -> None:
    df = _make_synthetic_f1_panel(years=(2022,), n_rounds=10, seed=99)
    m = GPBoostMixedEffectsModel(
        target_kind="quali",
        include_rolling_priors=False,
        max_depth_candidates=(2,),
        max_boost_round=60,
        early_stopping_rounds=15,
        random_state=99,
    ).fit(df)
    assert m.use_season_group_ is False
    assert m.selected_params_["include_season_group"] is False
    assert m.variance_components_["include_season_group"] is False
    assert m.variance_components_["constructor_lineage_season_var"] == 0.0
    assert m.selected_params_["num_boost_round"] >= 1
    comps = m.predict_components(df.head(10))
    assert comps["group_data"].shape == (10, 2)
    assert np.all(np.isfinite(comps["response_pred"]))
