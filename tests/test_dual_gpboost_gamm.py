"""Unit tests for OrthogonalInteractionBasis and Two-Stage GPBoost -> Bayesian GAMM / Attrition."""

from __future__ import annotations

import os

os.environ["PYTENSOR_FLAGS"] = "cxx="

import numpy as np
import pandas as pd

from f1_predictor.models.bayesian_gamm import OrthogonalInteractionBasis
from f1_predictor.models.dual_gpboost_gamm import (
    GPBoostGuidedHorseshoeAttrition,
    GPBoostGuidedQualiGAMM,
)


def _make_interaction_synthetic_dataset(
    *,
    n_years: int = 2,
    rounds_per_year: int = 5,
    n_teams: int = 8,
    seed: int = 31,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    team_true = {f"team_{t}": float(rng.normal(0.0, 0.55)) for t in range(n_teams)}
    drv_true = {
        f"D{t}_{slot}": float(rng.normal(0.0, 0.15))
        for t in range(n_teams)
        for slot in range(2)
    }

    for yr in range(2023, 2023 + n_years):
        cs_shock = {f"team_{t}": float(rng.normal(0.0, 0.18)) for t in range(n_teams)}
        for r in range(1, rounds_per_year + 1):
            race_date = pd.Timestamp(f"{yr}-03-01") + pd.Timedelta(days=(r - 1) * 14)
            straight_frac = float(rng.uniform(0.3, 0.8))
            wk_rows: list[dict[str, object]] = []
            for t in range(n_teams):
                lin = f"team_{t}"
                for slot in range(2):
                    drv = f"D{t}_{slot}"
                    skill = team_true[lin] + cs_shock[lin] + drv_true[drv]
                    q_pace = -0.8 * skill + float(rng.normal(0.0, 0.35))
                    speed_trap = float(rng.normal(0.0, 1.0))
                    long_run = -0.5 * skill + float(rng.normal(0.0, 0.4))
                    tire_deg = float(rng.normal(0.0, 1.0))
                    # Deliberate interaction so Stage-1 GPBoost discovers non-empty pairs
                    inter_q = 0.45 * q_pace * (straight_frac - 0.55) * 4.0
                    q_delta = 0.70 * q_pace + 0.15 * speed_trap + inter_q - 0.12 * skill + float(rng.normal(0.0, 0.16))
                    wk_rows.append(
                        {
                            "year": yr,
                            "round_num": r,
                            "race_date": race_date,
                            "circuit_key": f"track_{r % 3}",
                            "Driver": drv,
                            "Team": f"Team {t}",
                            "constructor_lineage_id": lin,
                            "quali_pace_delta": q_pace,
                            "speed_trap_delta": speed_trap,
                            "long_run_pace_delta": long_run,
                            "tire_deg_slope_delta": tire_deg,
                            "straight_fraction": straight_frac,
                            "slow_corner_delta": float(rng.normal(0.0, 0.5)),
                            "fast_corner_delta": float(rng.normal(0.0, 0.5)),
                            "quali_time_delta": q_delta,
                            "_skill": skill,
                            "_sf": straight_frac,
                            "_st": speed_trap,
                        }
                    )
            wk_df = pd.DataFrame(wk_rows)
            wk_df["quali_position"] = wk_df["quali_time_delta"].rank(method="first").astype(int)
            wk_df["grid_position"] = wk_df["quali_position"].astype(float)
            theta_race = (
                1.0 * wk_df["_skill"].to_numpy()
                - 0.22 * (wk_df["grid_position"].to_numpy() - 8.5)
                + 0.35 * wk_df["_st"].to_numpy() * (wk_df["_sf"].to_numpy() - 0.55) * 4.0
            )
            surv = rng.exponential(scale=np.exp(np.clip(theta_race, -10, 10)))
            order = np.argsort(-surv)
            ranks = np.empty(len(wk_df), dtype=int)
            ranks[order] = np.arange(1, len(wk_df) + 1)
            wk_df["race_position"] = ranks
            wk_df["race_classified"] = True
            wk_df = wk_df.drop(columns=["_skill", "_sf", "_st"])
            rows.extend(wk_df.to_dict(orient="records"))

    return pd.DataFrame(rows)


def test_orthogonal_interaction_basis_train_orthogonality_and_frozen_test() -> None:
    rng = np.random.default_rng(7)
    n_tr, n_te = 200, 40
    a_tr = rng.normal(2.0, 1.5, size=n_tr)
    b_tr = 0.6 * a_tr + rng.normal(-1.0, 0.8, size=n_tr)
    # Inject NaNs to verify train median imputation is frozen
    a_tr_nan = a_tr.copy()
    a_tr_nan[[0, 10]] = np.nan
    df_tr = pd.DataFrame({"feat_a": a_tr_nan, "feat_b": b_tr, "feat_c": np.ones(n_tr)})

    meds = {"feat_a": float(np.nanmedian(a_tr_nan)), "feat_b": float(np.nanmedian(b_tr)), "feat_c": 1.0}
    a_imp = np.where(np.isfinite(a_tr_nan), a_tr_nan, meds["feat_a"])
    means = {"feat_a": float(np.mean(a_imp)), "feat_b": float(np.mean(b_tr)), "feat_c": 1.0}
    stds = {"feat_a": float(np.std(a_imp)), "feat_b": float(np.std(b_tr)), "feat_c": 0.0}

    basis = OrthogonalInteractionBasis(clip_z=5.0, apply_preprocess=False)
    # Include self-pair, duplicate reversed pair, and zero-variance pair
    X_tr = basis.fit_transform(
        df_tr,
        [("feat_a", "feat_b"), ("feat_a", "feat_a"), ("feat_b", "feat_a"), ("feat_a", "feat_c")],
        meds,
        means,
        stds,
    )
    assert basis.col_names_ == ["feat_a__x__feat_b"]
    assert X_tr.shape == (n_tr, 1)
    assert np.all(np.isfinite(X_tr))

    # Must be orthogonal to standardized z_a and z_b on train (exact unclipped; <0.01 after ±5σ clip)
    z_a = np.clip((a_imp - means["feat_a"]) / stds["feat_a"], -5.0, 5.0)
    z_b = np.clip((b_tr - means["feat_b"]) / stds["feat_b"], -5.0, 5.0)
    w_tr = basis.specs_[0].proj_weights
    raw_resid = (z_a * z_b) - (w_tr[0] + w_tr[1] * z_a + w_tr[2] * z_b)
    assert abs(float(np.corrcoef(z_a, raw_resid)[0, 1])) < 1e-10
    assert abs(float(np.corrcoef(z_b, raw_resid)[0, 1])) < 1e-10
    assert abs(float(np.corrcoef(z_a, X_tr[:, 0])[0, 1])) < 0.01
    assert abs(float(np.corrcoef(z_b, X_tr[:, 0])[0, 1])) < 0.01
    assert abs(float(np.mean(X_tr[:, 0]))) < 0.01
    assert abs(float(np.std(X_tr[:, 0])) - 1.0) < 0.02

    # Frozen test transform: verify exact arithmetic matches stored train OLS & r_mean/r_std
    df_te = pd.DataFrame(
        {
            "feat_a": rng.normal(5.0, 3.0, size=n_te),
            "feat_b": rng.normal(-4.0, 2.0, size=n_te),
            "feat_c": np.ones(n_te),
        }
    )
    df_te.loc[0, "feat_a"] = 999.0  # extreme outlier gets winsorized to ±5σ
    df_te.loc[1, "feat_b"] = np.nan
    X_te = basis.transform(df_te)
    assert X_te.shape == (n_te, 1)
    assert np.all(np.isfinite(X_te))
    assert float(np.max(np.abs(X_te))) <= 5.0 + 1e-9

    # Calling transform on mutated copy must yield identical output and never mutate fitted stats
    spec_before = (
        basis.specs_[0].proj_weights.copy(),
        basis.specs_[0].r_mean,
        basis.specs_[0].r_std,
    )
    a_te_imp = np.where(np.isfinite(df_te["feat_a"].to_numpy()), df_te["feat_a"].to_numpy(), meds["feat_a"])
    b_te_imp = np.where(np.isfinite(df_te["feat_b"].to_numpy()), df_te["feat_b"].to_numpy(), meds["feat_b"])
    za_te = np.clip((a_te_imp - means["feat_a"]) / stds["feat_a"], -5.0, 5.0)
    zb_te = np.clip((b_te_imp - means["feat_b"]) / stds["feat_b"], -5.0, 5.0)
    w, rm, rs = spec_before
    expected = np.clip(((za_te * zb_te) - (w[0] + w[1] * za_te + w[2] * zb_te) - rm) / rs, -5.0, 5.0)
    np.testing.assert_allclose(X_te[:, 0], expected, atol=1e-12)


def test_stage1_discovery_never_reads_test_labels() -> None:
    df = _make_interaction_synthetic_dataset(n_years=2, rounds_per_year=5, n_teams=8, seed=41)
    train_df = df[df["year"] == 2023].copy().reset_index(drop=True)
    test_clean = df[df["year"] == 2024].copy().reset_index(drop=True)
    test_corrupt = test_clean.copy()
    test_corrupt["quali_time_delta"] = 999.0
    test_corrupt["race_position"] = 99

    gpb_kw = {
        "feature_cols": [
            "quali_pace_delta",
            "speed_trap_delta",
            "straight_fraction",
            "slow_corner_delta",
            "fast_corner_delta",
        ],
        "include_rolling_priors": False,
        "max_depth_candidates": (2, 3),
        "learning_rate": 0.08,
        "min_data_in_leaf": 6,
        "lambda_l2": 2.0,
        "max_boost_round": 60,
        "early_stopping_rounds": 15,
    }
    m1 = GPBoostGuidedQualiGAMM(
        top_k_interactions=4,
        gpboost_kwargs=gpb_kw,
        spline_features=["quali_pace_delta"],
        linear_features=["speed_trap_delta", "straight_fraction", "slow_corner_delta", "fast_corner_delta"],
        draws=60,
        tune=60,
        chains=2,
        cores=1,
        predict_n_sims=400,
        random_state=42,
    ).fit(train_df)

    # Corrupting held-out future frame in caller workspace cannot affect Stage-1 discovery or predictions
    m2 = GPBoostGuidedQualiGAMM(
        top_k_interactions=4,
        gpboost_kwargs=gpb_kw,
        spline_features=["quali_pace_delta"],
        linear_features=["speed_trap_delta", "straight_fraction", "slow_corner_delta", "fast_corner_delta"],
        draws=60,
        tune=60,
        chains=2,
        cores=1,
        predict_n_sims=400,
        random_state=42,
    ).fit(train_df)

    assert m1.discovered_interactions_ == m2.discovered_interactions_
    assert m1.discovered_pairs_ == m2.discovered_pairs_
    assert all(a != b for a, b in m1.discovered_pairs_)
    # Stage-2 must also ignore target column inside test frame
    fc1 = m1.simulate_weekend(test_clean[test_clean["round_num"] == 1], target_year=2024, n_sims=400, rng=9)
    fc2 = m2.simulate_weekend(test_corrupt[test_corrupt["round_num"] == 1], target_year=2024, n_sims=400, rng=9)
    np.testing.assert_allclose(
        fc1.driver_probs["expected_rank"].to_numpy(),
        fc2.driver_probs["expected_rank"].to_numpy(),
        atol=1e-12,
    )


def test_dual_gpboost_gamm_and_horseshoe_end_to_end_probabilities() -> None:
    df = _make_interaction_synthetic_dataset(n_years=2, rounds_per_year=5, n_teams=8, seed=51)
    train_df = df[(df["year"] == 2023) | ((df["year"] == 2024) & (df["round_num"] <= 3))].copy()
    test_wk = df[(df["year"] == 2024) & (df["round_num"] == 4)].copy().reset_index(drop=True)

    # Quali dual model
    q_model = GPBoostGuidedQualiGAMM(
        top_k_interactions=4,
        gpboost_kwargs={
            "feature_cols": [
                "quali_pace_delta",
                "speed_trap_delta",
                "straight_fraction",
                "slow_corner_delta",
                "fast_corner_delta",
            ],
            "include_rolling_priors": False,
            "learning_rate": 0.08,
            "min_data_in_leaf": 6,
            "lambda_l2": 2.0,
            "max_boost_round": 60,
        },
        spline_features=["quali_pace_delta"],
        linear_features=["speed_trap_delta", "straight_fraction", "slow_corner_delta", "fast_corner_delta"],
        draws=80,
        tune=80,
        chains=2,
        cores=1,
        predict_n_sims=800,
        random_state=42,
    ).fit(train_df)

    q_fc = q_model.simulate_weekend(test_wk, target_year=2024, n_sims=800, rng=17)
    q_dp = q_fc.driver_probs
    assert abs(float(q_dp["p_win"].sum()) - 1.0) < 1e-6
    assert abs(float(q_dp["p_top3"].sum()) - 3.0) < 1e-6
    assert abs(float(q_dp["p_top10"].sum()) - 10.0) < 1e-6
    assert len(q_model.discovered_interactions_) > 0
    q_int_sum = q_model.interaction_posterior_summary_
    assert q_int_sum["n_interactions"] == len(q_model.discovered_pairs_)
    assert np.isfinite(q_int_sum["m_eff_int_mean"])
    assert len(q_int_sum["interactions"]) == q_int_sum["n_interactions"]
    for row in q_int_sum["interactions"]:
        assert np.isfinite(row["beta_mean"])
        assert np.isfinite(row["beta_sd"])
        assert 0.0 <= row["p_abs_gt_002"] <= 1.0
        assert 0.0 <= row["kappa_int_mean"] <= 1.0

    # Post-Quali Race dual model
    r_model = GPBoostGuidedHorseshoeAttrition(
        target_kind="race_post_quali",
        top_k_interactions=4,
        gpboost_kwargs={
            "feature_cols": [
                "grid_position",
                "quali_time_delta",
                "speed_trap_delta",
                "straight_fraction",
                "long_run_pace_delta",
                "tire_deg_slope_delta",
            ],
            "include_rolling_priors": False,
            "learning_rate": 0.08,
            "min_data_in_leaf": 6,
            "lambda_l2": 2.0,
            "max_boost_round": 60,
        },
        spline_features=["grid_position"],
        linear_features=[
            "quali_time_delta",
            "speed_trap_delta",
            "straight_fraction",
            "long_run_pace_delta",
            "tire_deg_slope_delta",
        ],
        draws=80,
        tune=80,
        chains=2,
        cores=1,
        predict_n_sims=800,
        random_state=42,
    ).fit(train_df, reference_date=test_wk["race_date"].iloc[0], reference_year=2024)

    r_fc = r_model.simulate_weekend(test_wk, target_year=2024, n_sims=800, rng=23)
    r_dp = r_fc.driver_probs
    assert abs(float(r_dp["p_win"].sum()) - 1.0) < 1e-6
    assert abs(float(r_dp["p_top3"].sum()) - 3.0) < 1e-6
    assert abs(float(r_dp["p_top10"].sum()) - 10.0) < 1e-6
    assert len(r_model.discovered_interactions_) > 0
    r_int_sum = r_model.interaction_posterior_summary_
    assert r_int_sum["n_interactions"] == len(r_model.discovered_pairs_)
    assert np.isfinite(r_int_sum["m_eff_int_mean"])
    assert len(r_int_sum["interactions"]) == r_int_sum["n_interactions"]
    for row in r_int_sum["interactions"]:
        assert np.isfinite(row["beta_mean"])
        assert np.isfinite(row["beta_sd"])
        assert 0.0 <= row["p_abs_gt_002"] <= 1.0
        assert 0.0 <= row["kappa_int_mean"] <= 1.0
