"""Unit & mathematical verification tests for Stage-1 + Dynamic State-Space Reverse-PL."""

from __future__ import annotations

import os

os.environ["PYTENSOR_FLAGS"] = "cxx="

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad
from scipy.special import logsumexp

from f1_predictor.models.attrition import (
    HierarchicalAttritionModel,
    reverse_pl_loglik_single,
)
from f1_predictor.models.dynamic_pl import (
    DynamicReversePLModel,
    LinearFixedOnlyModel,
    forward_pl_loglik_single,
    generate_causal_stage1_scores,
    load_pre_2022_driver_starts,
    score_dynamic_race_probabilities,
    standardize_within_weekend,
)


def _make_synthetic_f1_season(
    *,
    years: tuple[int, ...] = (2022, 2023),
    rounds_per_year: int = 8,
    seed: int = 7,
    midseason_jump: tuple[int, int, str, float] | None = None,
    include_new_entrant_year: int | None = None,
) -> pd.DataFrame:
    """Create a realistic synthetic multi-season F1 dataset with practice/grid/track features."""
    rng = np.random.default_rng(seed)
    teams = ["red_bull", "ferrari", "mercedes", "mclaren", "alpine_enstone", "haas"]
    base_team_strength = {
        "red_bull": 1.6,
        "ferrari": 1.0,
        "mercedes": 0.6,
        "mclaren": 0.0,
        "alpine_enstone": -0.7,
        "haas": -1.4,
    }
    team_drivers = {
        "red_bull": ["VER", "PER"],
        "ferrari": ["LEC", "SAI"],
        "mercedes": ["HAM", "RUS"],
        "mclaren": ["NOR", "PIA"],
        "alpine_enstone": ["GAS", "OCO"],
        "haas": ["MAG", "HUL"],
    }
    driver_skill = {
        "VER": 0.55, "PER": -0.15,
        "LEC": 0.30, "SAI": 0.15,
        "HAM": 0.35, "RUS": 0.20,
        "NOR": 0.30, "PIA": 0.10,
        "GAS": 0.05, "OCO": 0.00,
        "MAG": -0.15, "HUL": 0.05,
        "BOT": -0.05, "ZHO": -0.20,
    }
    circuits = ["bahrain", "jeddah", "melbourne", "suzuka", "monaco", "silverstone", "monza", "interlagos"]

    rows: list[dict] = []
    alpha = dict(base_team_strength)
    for yr in years:
        if yr > years[0]:
            for t in teams:
                rho = 0.30 if yr == 2026 else 0.72
                sig = 0.5 if yr == 2026 else 0.35
                alpha[t] = rho * alpha[t] + rng.normal(0.0, sig)
        active_teams = list(teams)
        if include_new_entrant_year is not None and yr >= include_new_entrant_year:
            active_teams.append("cadillac_2026")
            team_drivers["cadillac_2026"] = ["BOT", "ZHO"]
            alpha.setdefault("cadillac_2026", -1.2)

        for rn in range(1, rounds_per_year + 1):
            ckey = circuits[(rn - 1) % len(circuits)]
            if midseason_jump is not None:
                jy, jr, jt, jdelta = midseason_jump
                if yr == jy and rn == jr:
                    alpha[jt] += jdelta

            # Build true weekend strength with within-weekend covariate effect
            entries = []
            for t in active_teams:
                if rn > 1:
                    alpha[t] = 0.99 * alpha[t] + rng.normal(0.0, 0.08)
                for drv in team_drivers[t]:
                    wk_cov = rng.normal(0.0, 0.5)
                    theta = alpha[t] + driver_skill[drv] + 0.7 * wk_cov
                    entries.append((t, drv, wk_cov, theta))

            n = len(entries)
            thetas = np.array([e[3] for e in entries], dtype=np.float64)
            u = rng.uniform(1e-12, 1.0 - 1e-12, size=n)
            surv = thetas + np.log(-np.log(u))
            order = np.argsort(-surv)
            ranks = np.empty(n, dtype=int)
            ranks[order] = np.arange(1, n + 1)

            # Correlated quali_time_delta (lower = faster) & practice deltas
            q_delta = -0.35 * thetas + rng.normal(0.0, 0.12, size=n)
            q_order = np.argsort(q_delta)
            q_pos = np.empty(n, dtype=int)
            q_pos[q_order] = np.arange(1, n + 1)

            race_date = pd.Timestamp(f"{yr}-03-01") + pd.Timedelta(days=(rn - 1) * 14)
            for i, (t, drv, wk_cov, theta) in enumerate(entries):
                rows.append(
                    {
                        "year": yr,
                        "round_num": rn,
                        "round_number": rn,
                        "circuit_key": ckey,
                        "race_date": race_date,
                        "weekend_format": "sprint" if rn % 4 == 0 else "standard",
                        "Driver": drv,
                        "Team": t,
                        "constructor_lineage_id": t,
                        "race_position": float(ranks[i]),
                        "race_classified": True,
                        "race_status": "Finished",
                        "quali_position": float(q_pos[i]),
                        "quali_time_delta": float(q_delta[i]),
                        "grid_position": float(q_pos[i]),
                        "grid_penalty_delta": 0.0,
                        "pit_lane_start_flag": 0.0,
                        "quali_no_time_flag": 0.0,
                        "long_run_pace_delta": float(-0.4 * wk_cov - 0.15 * alpha[t] + rng.normal(0.0, 0.15)),
                        "tire_deg_slope_delta": float(-0.15 * wk_cov + rng.normal(0.0, 0.1)),
                        "quali_pace_delta": float(-0.35 * wk_cov - 0.15 * alpha[t] + rng.normal(0.0, 0.15)),
                        "best_lap_delta": float(-0.3 * wk_cov - 0.15 * alpha[t] + rng.normal(0.0, 0.15)),
                        "s1_delta": float(-0.12 * wk_cov + rng.normal(0.0, 0.1)),
                        "s2_delta": float(-0.12 * wk_cov + rng.normal(0.0, 0.1)),
                        "s3_delta": float(-0.12 * wk_cov + rng.normal(0.0, 0.1)),
                        "theoretical_best_delta": float(-0.3 * wk_cov + rng.normal(0.0, 0.15)),
                        "slow_corner_delta": float(-0.1 * wk_cov + rng.normal(0.0, 0.1)),
                        "medium_corner_delta": float(-0.1 * wk_cov + rng.normal(0.0, 0.1)),
                        "fast_corner_delta": float(-0.1 * wk_cov + rng.normal(0.0, 0.1)),
                        "speed_trap_delta": float(0.1 * wk_cov + rng.normal(0.0, 0.1)),
                        "top_speed_delta": float(0.1 * wk_cov + rng.normal(0.0, 0.1)),
                        "full_throttle_pct_delta": float(0.1 * wk_cov + rng.normal(0.0, 0.1)),
                        "long_run_consistency_delta": float(-0.1 * wk_cov + rng.normal(0.0, 0.1)),
                        "pct_slow_corners": 0.35,
                        "pct_medium_corners": 0.30,
                        "pct_fast_corners": 0.35,
                        "straight_fraction": 0.25,
                        "corners_per_km": 3.1,
                    }
                )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("likelihood", ["reverse_pl", "forward_pl"])
@pytest.mark.parametrize("use_s1", [False, True])
def test_analytical_gradient_and_hessian_exact(likelihood: str, use_s1: bool) -> None:
    df = _make_synthetic_f1_season(years=(2025, 2026), rounds_per_year=4, include_new_entrant_year=2026, seed=11)
    # Drop one mid-season entry for one team to also test gap > 1 edge math
    df = df[~((df["year"] == 2025) & (df["round_num"] == 2) & (df["Team"] == "haas"))].copy()
    df["s1_score"] = standardize_within_weekend(df, -df["quali_time_delta"].to_numpy())

    model = DynamicReversePLModel(
        likelihood=likelihood,  # type: ignore[arg-type]
        backend="laplace",
        stage1_col="s1_score" if use_s1 else None,
        random_state=11,
    ).fit(df, target_col="race_position")

    assert model.opt_success_
    assert model._last_problem_ is not None
    obj_and_grad = model._last_problem_["obj_and_grad"]
    H_csc = model._last_problem_["H_csc"]
    Q_prior = model._last_problem_["Q_prior"]

    # Check exact analytical gradient via centered FD (< 1e-7) and scipy check_grad (< 1e-4)
    rng = np.random.default_rng(123)
    for pt in (model.psi_hat_, model.psi_hat_ + rng.normal(0.0, 0.25, size=model.n_params_)):
        g_ana = obj_and_grad(pt)[1]
        eps_g = 1e-6
        g_cfd = np.empty_like(g_ana)
        for j in range(model.n_params_):
            pp = pt.copy()
            pm_ = pt.copy()
            pp[j] += eps_g
            pm_[j] -= eps_g
            g_cfd[j] = (obj_and_grad(pp)[0] - obj_and_grad(pm_)[0]) / (2.0 * eps_g)
        cfd_err = float(np.linalg.norm(g_ana - g_cfd))
        max_cfd_err = float(np.max(np.abs(g_ana - g_cfd)))
        assert cfd_err < 1e-5, f"centered FD grad norm err={cfd_err}"
        assert max_cfd_err < 1e-6, f"centered FD max entry err={max_cfd_err}"
        scipy_err = float(check_grad(lambda x: obj_and_grad(x)[0], lambda x: obj_and_grad(x)[1], pt))
        assert scipy_err < 1e-4, f"scipy check_grad err={scipy_err}"

    # Check exact log|Q_prior| identity
    prob = model._build_problem(df, target_col="race_position")
    Q_check, half_logdet_Q = model._build_prior_precision(prob, model.effective_sigma_rw_)
    _, slogdet_Q = np.linalg.slogdet(Q_check.toarray())
    assert abs(half_logdet_Q - 0.5 * slogdet_Q) < 1e-9

    # Check sparse splu covariance matches dense inverse Hessian & finite-difference inverse Hessian
    H_dense = H_csc.toarray()
    cov_dense = np.linalg.inv(H_dense)[np.ix_(model.suff_indices_, model.suff_indices_)]
    np.testing.assert_allclose(model.suff_cov_, cov_dense, atol=1e-8, rtol=1e-6)

    # Also verify Hessian matches centered FD of analytical gradient on a slice of columns
    eps = 1e-5
    check_cols = model.suff_indices_[:6]
    for j in check_cols:
        p_plus = model.psi_hat_.copy()
        p_minus = model.psi_hat_.copy()
        p_plus[j] += eps
        p_minus[j] -= eps
        fd_col = (obj_and_grad(p_plus)[1] - obj_and_grad(p_minus)[1]) / (2.0 * eps)
        np.testing.assert_allclose(H_dense[:, j], fd_col, atol=1e-5, rtol=1e-4)

    # Verify likelihood identities agree with single-race scalar functions
    th = rng.normal(0.0, 1.0, size=10)
    if likelihood == "reverse_pl":
        ll = reverse_pl_loglik_single(th)
        # Check P1..PN matches direct sum
        direct = sum(-th[k] - np.log(np.sum(np.exp(-th[: k + 1]))) for k in range(len(th)))
        assert abs(ll - direct) < 1e-12
    else:
        ll = forward_pl_loglik_single(th)
        direct = sum(th[k] - np.log(np.sum(np.exp(th[k:]))) for k in range(len(th)))
        assert abs(ll - direct) < 1e-12


def test_unseen_entrant_and_offseason_uncertainty() -> None:
    df = _make_synthetic_f1_season(years=(2024, 2025), rounds_per_year=6, seed=21)
    model = DynamicReversePLModel(backend="laplace", random_state=21).fit(df, target_col="race_position")

    # Compare uncertainty for known constructor in next in-season round vs standard off-season vs 2026 reg break vs new entrant
    entry = pd.DataFrame(
        [
            {"Driver": "VER", "Team": "red_bull", "constructor_lineage_id": "red_bull"},
            {"Driver": "PER", "Team": "red_bull", "constructor_lineage_id": "red_bull"},
            {"Driver": "BOT", "Team": "cadillac_2026", "constructor_lineage_id": "cadillac_2026"},
            {"Driver": "ZHO", "Team": "cadillac_2026", "constructor_lineage_id": "cadillac_2026"},
        ]
    )
    fc_in = model.simulate_next_race(entry, target_year=2025, target_round=7, n_sims=4000, rng=1)
    fc_reg = model.simulate_next_race(entry, target_year=2026, target_round=1, n_sims=4000, rng=1)

    se_in_rb = float(fc_in.driver_probs.loc[fc_in.driver_probs["Driver"] == "VER", "theta_se"].iloc[0])
    se_reg_rb = float(fc_reg.driver_probs.loc[fc_reg.driver_probs["Driver"] == "VER", "theta_se"].iloc[0])
    se_reg_cad = float(fc_reg.driver_probs.loc[fc_reg.driver_probs["Driver"] == "BOT", "theta_se"].iloc[0])

    assert se_reg_rb > se_in_rb + 0.5, f"Reg-break SE {se_reg_rb} should exceed in-season {se_in_rb}"
    # Under Option 1 N(-1.0, 0.75^2), clean-sheet expansion entrant Cadillac has wider SE than an
    # in-season known step, tighter SE than a returning team's full regulation-break reset (1.15),
    # and a negative prior mean (-1.0) vs 0.0 for initial-season anchors.
    assert se_reg_cad > se_in_rb, f"New entrant Cadillac SE {se_reg_cad} should exceed in-season {se_in_rb}"
    assert se_reg_cad < se_reg_rb, f"Expansion prior SD (0.75) should be tighter than reg-break SD (1.15): {se_reg_cad} vs {se_reg_rb}"
    th_cad = float(fc_reg.driver_probs.loc[fc_reg.driver_probs["Driver"] == "BOT", "theta_hat"].iloc[0])
    assert th_cad < -0.5, f"Expected expansion entrant BOT theta_hat anchored near -1.0, got {th_cad}"

    # Verify proper scoring probability conservation
    assert abs(float(fc_reg.driver_probs["p_win"].sum()) - 1.0) < 1e-6
    sc = score_dynamic_race_probabilities(fc_reg, np.array([1.0, 2.0, 3.0, 4.0]), likelihood="reverse_pl")
    assert np.isfinite(sc["order_log_score"])
    assert 0.0 <= sc["brier_win"] <= 1.0


def test_causal_oof_stage1_zero_future_leakage() -> None:
    df = _make_synthetic_f1_season(years=(2022, 2023, 2024), rounds_per_year=6, seed=31)
    train_22 = df[df["year"] == 2022].copy()
    test_23 = df[df["year"] == 2023].copy()
    test_23_corrupt = test_23.copy()
    test_23_corrupt["race_position"] = 21.0 - test_23_corrupt["race_position"]
    test_23_corrupt["quali_time_delta"] = -10.0 * test_23_corrupt["quali_time_delta"]

    for enc in ("linear_fixed_only", "gpboost_fixed_only"):
        # Single-year 4-block CV
        z_tr_a, z_te_a, meta_a = generate_causal_stage1_scores(
            train_22, test_23, target_kind="race_post_quali", encoder=enc, random_state=31  # type: ignore[arg-type]
        )
        z_tr_b, _, _ = generate_causal_stage1_scores(
            train_22, test_23_corrupt, target_kind="race_post_quali", encoder=enc, random_state=31  # type: ignore[arg-type]
        )
        np.testing.assert_allclose(z_tr_a, z_tr_b, atol=0.0)
        assert meta_a["oof_scheme"] == "chronological_4block_cv"
        assert meta_a["corr_with_neg_pos_train_oof"] is not None and meta_a["corr_with_neg_pos_train_oof"] > 0.2
        assert np.all(np.abs(z_tr_a) <= 4.0 + 1e-9)
        assert np.all(np.abs(z_te_a) <= 4.0 + 1e-9)

        # Within-weekend standardization check
        chk = train_22[["year", "round_num"]].copy()
        chk["z"] = z_tr_a
        for _, grp in chk.groupby(["year", "round_num"]):
            assert abs(float(grp["z"].mean())) < 1e-6
            assert abs(float(grp["z"].std(ddof=0)) - 1.0) < 1e-2

        # Multi-year LOYO inside train_df (zero touch of test_df=2024)
        tr_2223 = df[df["year"] < 2024].copy()
        te_24 = df[df["year"] == 2024].copy()
        te_24_corrupt = te_24.copy()
        te_24_corrupt["race_position"] = 1.0
        z_tr_m1, _, meta_m = generate_causal_stage1_scores(
            tr_2223, te_24, target_kind="race_post_quali", encoder=enc, random_state=31  # type: ignore[arg-type]
        )
        z_tr_m2, _, _ = generate_causal_stage1_scores(
            tr_2223, te_24_corrupt, target_kind="race_post_quali", encoder=enc, random_state=31  # type: ignore[arg-type]
        )
        np.testing.assert_allclose(z_tr_m1, z_tr_m2, atol=0.0)
        assert meta_m["oof_scheme"] == "loyo_within_train_2y"

    # Reject non-causal split
    with pytest.raises(ValueError, match="Causal violation"):
        generate_causal_stage1_scores(df, df[df["year"] == 2024], target_kind="quali", encoder="linear_fixed_only")


def test_dynamic_tracks_midseason_upgrade_faster_than_static() -> None:
    # Haas jumps by +3.2 latent units starting at 2023 R7 (dominant mid-season upgrade)
    df = _make_synthetic_f1_season(
        years=(2022, 2023),
        rounds_per_year=12,
        seed=41,
        midseason_jump=(2023, 7, "haas", 3.2),
    )
    train_obs = df[(df["year"] == 2022) | ((df["year"] == 2023) & (df["round_num"] <= 10))].copy()
    pred_r11 = df[(df["year"] == 2023) & (df["round_num"] == 11)].copy()

    dyn = DynamicReversePLModel(backend="laplace", sigma_rw=0.22, random_state=41).fit(
        train_obs, target_col="race_position"
    )
    stat = HierarchicalAttritionModel(mode="pure_history", hierarchical=True, random_state=41).fit(
        train_obs, reference_date=train_obs["race_date"].max(), reference_year=2023
    )

    fc_dyn = dyn.simulate_next_race(pred_r11, target_year=2023, target_round=11, n_sims=3000, rng=7)
    fc_stat = stat.simulate_race(pred_r11, target_year=2023, n_sims=3000, rng=7)

    haas_dyn_rank = float(
        fc_dyn.driver_probs.loc[fc_dyn.driver_probs["constructor_lineage_id"] == "haas", "expected_rank"].mean()
    )
    haas_stat_rank = float(
        fc_stat.driver_probs.loc[fc_stat.driver_probs["constructor_lineage_id"] == "haas", "expected_rank"].mean()
    )
    assert haas_dyn_rank < haas_stat_rank, (
        f"Expected dynamic state-space ({haas_dyn_rank:.2f}) to adapt faster to Haas upgrade than static ({haas_stat_rank:.2f})"
    )


def test_nutpie_matches_laplace_on_synthetic() -> None:
    df = _make_synthetic_f1_season(years=(2024, 2025), rounds_per_year=6, seed=53)
    df["s1_score"] = standardize_within_weekend(df, -df["quali_time_delta"].to_numpy())

    lap = DynamicReversePLModel(
        backend="laplace",
        likelihood="reverse_pl",
        sigma_rw=0.14,
        sigma_off=0.60,
        sigma_d=0.55,
        stage1_col="s1_score",
        random_state=53,
    ).fit(df, target_col="race_position")

    nuts = DynamicReversePLModel(
        backend="nutpie",
        likelihood="reverse_pl",
        stage1_col="s1_score",
        draws=400,
        tune=400,
        chains=2,
        cores=1,
        target_accept=0.90,
        random_state=53,
    ).fit(df, target_col="race_position")

    lap_matched = DynamicReversePLModel(
        backend="laplace",
        likelihood="reverse_pl",
        sigma_rw=nuts.effective_sigma_rw_,
        sigma_off=nuts.effective_sigma_off_,
        sigma_d=nuts.effective_sigma_d_,
        stage1_col="s1_score",
        random_state=53,
    ).fit(df, target_col="race_position")

    corr_mean = float(np.corrcoef(lap_matched.suff_mean_, nuts.suff_mean_)[0, 1])
    assert corr_mean > 0.98, (
        f"Expected Laplace (at nutpie hypers) vs nutpie mean corr > 0.98, got {corr_mean:.4f} "
        f"(rw={nuts.effective_sigma_rw_:.3f}, off={nuts.effective_sigma_off_:.3f}, d={nuts.effective_sigma_d_:.3f})"
    )
    assert nuts.diagnostics_["max_r_hat"] is not None and nuts.diagnostics_["max_r_hat"] <= 1.06
    assert nuts.diagnostics_["beta_s1_mean"] is not None and nuts.diagnostics_["beta_s1_mean"] > 0.0

    # Verify championship simulator runs cleanly off fitted nutpie posterior draws
    season_25 = df[df["year"] == 2025].copy()
    fc_champ = nuts.simulate_championship_dynamic(season_25, upto_round=3, n_sims=500, rng=9)
    assert abs(float(fc_champ.wdc_table["p_champion"].sum()) - 1.0) < 1e-6
    assert abs(float(fc_champ.wcc_table["p_champion"].sum()) - 1.0) < 1e-6


@pytest.mark.parametrize("likelihood", ["reverse_pl", "forward_pl"])
@pytest.mark.parametrize("use_s1", [False, True])
def test_dynamic_driver_form_gradient_hessian_and_gap(likelihood: str, use_s1: bool) -> None:
    df = _make_synthetic_f1_season(
        years=(2023, 2024, 2025),
        rounds_per_year=4,
        seed=71,
    )
    # Drop PER across all of 2024 to test multi-year sit-out gap (gap=2 AR(1) transition)
    df = df[~((df["year"] == 2024) & (df["Driver"] == "PER"))].copy()
    df["s1_score"] = standardize_within_weekend(df, -df["quali_time_delta"].to_numpy())

    model = DynamicReversePLModel(
        likelihood=likelihood,  # type: ignore[arg-type]
        backend="laplace",
        stage1_col="s1_score" if use_s1 else None,
        dynamic_driver_form=True,
        rho_d_off=0.80,
        sigma_d_off=0.35,
        random_state=71,
    ).fit(df, target_col="race_position")

    assert model.opt_success_
    assert model._last_problem_ is not None
    # PER appears in 2023 and 2025 (gap=2), so n_d_ > len(d_vocab_)
    assert model.n_d_ == 3 * len(model.d_vocab_) - 1
    gap_edges = [e for e in model.d_edges_ if e.gap == 2]
    assert len(gap_edges) == 1
    rho_g, sig_g = model._driver_edge_params(gap_edges[0])
    assert abs(rho_g - 0.80**2) < 1e-12
    expected_sig = 0.35 * np.sqrt((1.0 - 0.80**4) / (1.0 - 0.80**2))
    assert abs(sig_g - expected_sig) < 1e-12

    obj_and_grad = model._last_problem_["obj_and_grad"]
    H_csc = model._last_problem_["H_csc"]

    rng = np.random.default_rng(77)
    for pt in (model.psi_hat_, model.psi_hat_ + rng.normal(0.0, 0.20, size=model.n_params_)):
        g_ana = obj_and_grad(pt)[1]
        eps_g = 1e-6
        g_cfd = np.empty_like(g_ana)
        for j in range(model.n_params_):
            pp = pt.copy()
            pm_ = pt.copy()
            pp[j] += eps_g
            pm_[j] -= eps_g
            g_cfd[j] = (obj_and_grad(pp)[0] - obj_and_grad(pm_)[0]) / (2.0 * eps_g)
        max_cfd_err = float(np.max(np.abs(g_ana - g_cfd)))
        assert max_cfd_err < 1e-6, f"centered FD max entry err={max_cfd_err}"
        scipy_err = float(check_grad(lambda x: obj_and_grad(x)[0], lambda x: obj_and_grad(x)[1], pt))
        assert scipy_err < 1e-4, f"scipy check_grad err={scipy_err}"

    # Verify exact log|Q_prior| identity
    prob = model._build_problem(df, target_col="race_position")
    Q_check, half_logdet_Q = model._build_prior_precision(prob, model.effective_sigma_rw_)
    _, slogdet_Q = np.linalg.slogdet(Q_check.toarray())
    assert abs(half_logdet_Q - 0.5 * slogdet_Q) < 1e-9

    # Verify sparse CSC Hessian & splu covariance match dense inverse AND centered FD of gradient
    H_dense = H_csc.toarray()
    cov_dense = np.linalg.inv(H_dense)[np.ix_(model.suff_indices_, model.suff_indices_)]
    np.testing.assert_allclose(model.suff_cov_, cov_dense, atol=1e-8, rtol=1e-6)

    eps_h = 1e-5
    # Check both constructor and seasonal driver Hessian columns
    check_cols = list(model.suff_indices_[:3]) + list(model.suff_indices_[len(model.c_vocab_) : len(model.c_vocab_) + 4])
    for j in check_cols:
        p_plus = model.psi_hat_.copy()
        p_minus = model.psi_hat_.copy()
        p_plus[j] += eps_h
        p_minus[j] -= eps_h
        fd_col = (obj_and_grad(p_plus)[1] - obj_and_grad(p_minus)[1]) / (2.0 * eps_h)
        np.testing.assert_allclose(H_dense[:, j], fd_col, atol=1e-5, rtol=1e-4)

    # Confirm nutpie raises clearly instead of silently ignoring flag
    with pytest.raises(NotImplementedError, match="dynamic_driver_form"):
        DynamicReversePLModel(backend="nutpie", dynamic_driver_form=True).fit(df, target_col="race_position")


def test_dynamic_driver_form_adapts_faster_to_rookie_sophomore_jump() -> None:
    """Driver PIA jumps from rookie (-0.7) in Season 1 to star (+1.3) in Season 2 while car is unchanged."""
    rng = np.random.default_rng(101)
    teams = ["red_bull", "ferrari", "mercedes", "mclaren", "alpine_enstone", "haas"]
    team_drivers = {
        "red_bull": ["VER", "PER"],
        "ferrari": ["LEC", "SAI"],
        "mercedes": ["HAM", "RUS"],
        "mclaren": ["NOR", "PIA"],
        "alpine_enstone": ["GAS", "OCO"],
        "haas": ["MAG", "HUL"],
    }
    alpha = {"red_bull": 1.2, "ferrari": 0.7, "mercedes": 0.4, "mclaren": 0.5, "alpine_enstone": -0.8, "haas": -1.3}
    drv_s1 = {
        "VER": 0.4, "PER": -0.1, "LEC": 0.25, "SAI": 0.1, "HAM": 0.25, "RUS": 0.15,
        "NOR": 0.3, "PIA": -0.7, "GAS": 0.0, "OCO": -0.05, "MAG": -0.15, "HUL": 0.0,
    }
    drv_s2 = dict(drv_s1)
    drv_s2["PIA"] = 1.3  # Massive sophomore step-up (+2.0 latent units)

    rows = []
    for yr, drv_map in ((2024, drv_s1), (2025, drv_s2)):
        for rn in range(1, 13):
            entries = [(t, d, alpha[t] + drv_map[d]) for t in teams for d in team_drivers[t]]
            thetas = np.array([e[2] for e in entries], dtype=np.float64)
            u = rng.uniform(1e-12, 1.0 - 1e-12, size=len(entries))
            surv = thetas + np.log(-np.log(u))
            order = np.argsort(-surv)
            ranks = np.empty(len(entries), dtype=int)
            ranks[order] = np.arange(1, len(entries) + 1)
            for i, (t, d, _th) in enumerate(entries):
                rows.append(
                    {
                        "year": yr,
                        "round_num": rn,
                        "Driver": d,
                        "Team": t,
                        "constructor_lineage_id": t,
                        "race_position": float(ranks[i]),
                    }
                )
    df = pd.DataFrame(rows)
    # Train on all of 2024 + first 8 rounds of 2025; evaluate PIA vs NOR latent gap
    train = df[(df["year"] == 2024) | ((df["year"] == 2025) & (df["round_num"] <= 8))].copy()
    m_stat = DynamicReversePLModel(backend="laplace", dynamic_driver_form=False, sigma_rw=0.10).fit(
        train, target_col="race_position"
    )
    m_dyn = DynamicReversePLModel(
        backend="laplace",
        dynamic_driver_form=True,
        rho_d_off=0.80,
        sigma_d_off=0.35,
        sigma_rw=0.10,
    ).fit(train, target_col="race_position")

    pia_stat = m_stat.delta_hat_["PIA"]
    pia_dyn = m_dyn.delta_hat_["PIA"]
    gap_stat = pia_stat - m_stat.delta_hat_["NOR"]
    gap_dyn = pia_dyn - m_dyn.delta_hat_["NOR"]
    assert pia_dyn > pia_stat + 0.25, f"Expected dynamic PIA ({pia_dyn:.3f}) > static PIA ({pia_stat:.3f}) + 0.25"
    assert gap_dyn > gap_stat + 0.25, f"Expected dynamic PIA-NOR gap ({gap_dyn:.3f}) > static ({gap_stat:.3f}) + 0.25"
    # Verify Season-1 PIA remained negative while Season-2 PIA jumped positive
    assert m_dyn.delta_season_hat_[("PIA", 2024)] < 0.0 < m_dyn.delta_season_hat_[("PIA", 2025)]


def test_dynamic_driver_form_r0_propagation_widens_se_by_sigma_d_off() -> None:
    df = _make_synthetic_f1_season(years=(2024, 2025), rounds_per_year=6, seed=89)
    m_dyn = DynamicReversePLModel(
        backend="laplace",
        dynamic_driver_form=True,
        rho_d_off=0.80,
        sigma_d_off=0.35,
        random_state=89,
    ).fit(df, target_col="race_position")

    entry = pd.DataFrame(
        [
            {"Driver": "VER", "Team": "red_bull", "constructor_lineage_id": "red_bull"},
            {"Driver": "PER", "Team": "red_bull", "constructor_lineage_id": "red_bull"},
            {"Driver": "LEC", "Team": "ferrari", "constructor_lineage_id": "ferrari"},
            {"Driver": "SAI", "Team": "ferrari", "constructor_lineage_id": "ferrari"},
        ]
    )
    # Exact analytical predictive variance of driver difference (VER - PER) cancels constructor alpha completely!
    # In-season (2025 R7): Var(d_VER - d_PER)
    # Next-season R0 (2026 R1): rho_d_off^2 * Var(d_VER - d_PER) + 2 * sigma_d_off^2
    fc_in = m_dyn.simulate_next_race(entry, target_year=2025, target_round=7, n_sims=60000, rng=1)
    fc_next = m_dyn.simulate_next_race(entry, target_year=2026, target_round=1, n_sims=60000, rng=1)

    diff_in = fc_in.theta_draws[:, 0] - fc_in.theta_draws[:, 1]
    diff_next = fc_next.theta_draws[:, 0] - fc_next.theta_draws[:, 1]
    var_in = float(np.var(diff_in))
    var_next = float(np.var(diff_next))
    expected_var_next = (0.80**2) * var_in + 2.0 * (0.35**2)
    assert abs(var_next - expected_var_next) < 0.015, (
        f"Expected R0 driver-diff var ~ {expected_var_next:.4f}, got {var_next:.4f} (in-season={var_in:.4f})"
    )
    # Mean of (VER - PER) shrinks by exact factor rho_d_off = 0.80 at R0
    mu_in = float(fc_in.driver_probs.loc[0, "theta_hat"] - fc_in.driver_probs.loc[1, "theta_hat"])
    mu_next = float(fc_next.driver_probs.loc[0, "theta_hat"] - fc_next.driver_probs.loc[1, "theta_hat"])
    assert abs(mu_next - 0.80 * mu_in) < 1e-12


@pytest.mark.parametrize("likelihood", ["reverse_pl", "forward_pl"])
@pytest.mark.parametrize("use_s1", [False, True])
def test_experience_decay_variance_and_analytical_gradient(likelihood: str, use_s1: bool) -> None:
    """Verify experience_decay assigns larger variance to a 1-season rookie than a 3-season veteran."""
    df = _make_synthetic_f1_season(
        years=(2022, 2023, 2024, 2025),
        rounds_per_year=12,
        seed=131,
    )
    # Make PIA a 1-season developing driver entering 2025 (debuts in 2024, only 12 starts < 35)
    # while VER has 3 full seasons (36 starts >= 35 -> veteran entering 2025).
    df = df[~((df["year"].isin([2022, 2023])) & (df["Driver"] == "PIA"))].copy()
    df["s1_score"] = standardize_within_weekend(df, -df["quali_time_delta"].to_numpy())

    model = DynamicReversePLModel(
        likelihood=likelihood,  # type: ignore[arg-type]
        backend="laplace",
        stage1_col="s1_score" if use_s1 else None,
        dynamic_driver_form=True,
        driver_experience_mode="experience_decay",
        rho_d_vet=0.96,
        sigma_d_off_vet=0.10,
        rho_d_rookie=0.70,
        sigma_d_off_rookie=0.35,
        veteran_min_starts=35,
        random_state=131,
    ).fit(df, target_col="race_position")

    assert model.opt_success_
    assert model._last_problem_ is not None

    # Check causal transition hyperparameters for VER (36 prior starts) vs PIA (12 prior starts) entering 2025
    assert model.d_prior_starts_before_year_[("VER", 2025)] == 36
    assert model.d_prior_starts_before_year_[("PIA", 2025)] == 12
    ver_edges_25 = [e for e in model.d_edges_ if model.d_node_meta_[e.v] == ("VER", 2025)]
    pia_edges_25 = [e for e in model.d_edges_ if model.d_node_meta_[e.v] == ("PIA", 2025)]
    assert len(ver_edges_25) == 1 and len(pia_edges_25) == 1
    rho_ver_e, sig_ver_e = model._driver_edge_params(ver_edges_25[0])
    rho_pia_e, sig_pia_e = model._driver_edge_params(pia_edges_25[0])
    assert sig_pia_e > sig_ver_e
    assert abs(sig_pia_e - 0.35) < 1e-12 and abs(rho_pia_e - 0.70) < 1e-12
    assert abs(sig_ver_e - 0.10) < 1e-12 and abs(rho_ver_e - 0.96) < 1e-12

    # Check forward prediction step entering 2026: VER (48 starts >= 35) vs PIA (24 starts < 35)
    rho_ver_26, sig_ver_26, k_ver = model._driver_step_params("VER", 2026)
    rho_pia_26, sig_pia_26, k_pia = model._driver_step_params("PIA", 2026)
    assert k_ver and k_pia
    assert sig_pia_26 > sig_ver_26
    assert abs(rho_ver_26 - 0.96) < 1e-12 and abs(sig_ver_26 - 0.10) < 1e-12
    assert abs(rho_pia_26 - 0.70) < 1e-12 and abs(sig_pia_26 - 0.35) < 1e-12

    # Exact analytical gradient check:
    # (1) centered FD across all 334 params (< 1e-6 max entry, < 1e-5 L2 norm)
    # (2) scipy 1-sided check_grad (< 1e-4) on a compact 4-season experience_decay problem
    obj_and_grad = model._last_problem_["obj_and_grad"]
    rng = np.random.default_rng(137)
    for pt in (model.psi_hat_, model.psi_hat_ + rng.normal(0.0, 0.15, size=model.n_params_)):
        g_ana = obj_and_grad(pt)[1]
        eps_g = 1e-6
        g_cfd = np.empty_like(g_ana)
        for j in range(model.n_params_):
            pp = pt.copy()
            pm_ = pt.copy()
            pp[j] += eps_g
            pm_[j] -= eps_g
            g_cfd[j] = (obj_and_grad(pp)[0] - obj_and_grad(pm_)[0]) / (2.0 * eps_g)
        assert float(np.max(np.abs(g_ana - g_cfd))) < 1e-6
        assert float(np.linalg.norm(g_ana - g_cfd)) < 1e-5

    df_small = _make_synthetic_f1_season(years=(2022, 2023, 2024, 2025), rounds_per_year=3, seed=139)
    df_small = df_small[~((df_small["year"].isin([2022, 2023])) & (df_small["Driver"] == "PIA"))].copy()
    df_small["s1_score"] = standardize_within_weekend(df_small, -df_small["quali_time_delta"].to_numpy())
    m_small = DynamicReversePLModel(
        likelihood=likelihood,  # type: ignore[arg-type]
        backend="laplace",
        stage1_col="s1_score" if use_s1 else None,
        dynamic_driver_form=True,
        driver_experience_mode="experience_decay",
        veteran_min_starts=9,
        random_state=139,
    ).fit(df_small, target_col="race_position")
    assert m_small._last_problem_ is not None
    og_s = m_small._last_problem_["obj_and_grad"]
    for pt_s in (m_small.psi_hat_, m_small.psi_hat_ + rng.normal(0.0, 0.15, size=m_small.n_params_)):
        scipy_err = float(check_grad(lambda x: og_s(x)[0], lambda x: og_s(x)[1], pt_s))
        assert scipy_err < 1e-4, f"scipy check_grad err={scipy_err}"

    # Verify exact log|Q_prior| identity
    prob = model._build_problem(df, target_col="race_position")
    Q_check, half_logdet_Q = model._build_prior_precision(prob, model.effective_sigma_rw_)
    _, slogdet_Q = np.linalg.slogdet(Q_check.toarray())
    assert abs(half_logdet_Q - 0.5 * slogdet_Q) < 1e-9

    # Verify rookie_prior_sd_mult scales rookie transition variance only
    m_mult = DynamicReversePLModel(
        likelihood=likelihood,  # type: ignore[arg-type]
        backend="laplace",
        dynamic_driver_form=True,
        driver_experience_mode="experience_decay",
        rookie_prior_sd_mult=1.2,
        veteran_min_starts=35,
        random_state=131,
    ).fit(df, target_col="race_position")
    assert abs(m_mult._driver_step_params("PIA", 2026)[1] - 0.35 * 1.2) < 1e-12
    assert abs(m_mult._driver_step_params("VER", 2026)[1] - 0.10) < 1e-12


def test_eb_sigma_d_off_selection_and_single_year_fallback() -> None:
    df_multi = _make_synthetic_f1_season(years=(2023, 2024, 2025), rounds_per_year=6, seed=149)
    grid = (0.05, 0.10, 0.15, 0.20, 0.25, 0.35)
    m_eb = DynamicReversePLModel(
        backend="laplace",
        dynamic_driver_form=True,
        eb_sigma_rw=False,
        eb_sigma_d_off=True,
        sigma_d_off_grid=grid,
        sigma_rw=0.12,
        random_state=149,
    ).fit(df_multi, target_col="race_position")
    assert m_eb.opt_success_
    assert m_eb.diagnostics_["has_driver_off_season"] is True
    assert m_eb.effective_sigma_d_off_ in grid
    assert len(m_eb.eb_d_off_history_) == len(grid)
    best_row = max(m_eb.eb_d_off_history_, key=lambda r: r["lml"])
    assert abs(m_eb.effective_sigma_d_off_ - best_row["sigma_d_off"]) < 1e-12

    # Single-year fit has no off-season driver transitions -> falls back cleanly to self.sigma_d_off
    df_single = df_multi[df_multi["year"] == 2023].copy()
    m_single = DynamicReversePLModel(
        backend="laplace",
        dynamic_driver_form=True,
        eb_sigma_d_off=True,
        sigma_d_off=0.35,
        sigma_d_off_grid=grid,
        random_state=149,
    ).fit(df_single, target_col="race_position")
    assert m_single.diagnostics_["has_driver_off_season"] is False
    assert abs(m_single.effective_sigma_d_off_ - 0.35) < 1e-12
    assert m_single.eb_d_off_history_ == []


def test_experience_decay_prior_career_starts_uncensors_veterans() -> None:
    """Verify pre-2022 starts uncensor veterans while keeping 2022+ rookies developing."""
    starts = load_pre_2022_driver_starts()
    assert starts["ALO"] == 334
    assert starts["HAM"] == 288
    assert starts["VER"] == 141
    assert starts["HUL"] == 179
    assert starts["PIA"] == 0
    assert starts["ANT"] == 0
    assert starts["LIN"] == 0

    # Synthetic 2022-2023 grid: ALO (334 pre-2022), HUL (179 pre-2022, 2 starts in 2022),
    # and ZHO (0 pre-2022, 10 starts in 2022). Entering 2023, ALO & HUL are veterans while ZHO is developing.
    df = _make_synthetic_f1_season(years=(2022, 2023), rounds_per_year=10, seed=173)
    df["Driver"] = df["Driver"].replace({"VER": "ALO", "HUL": "VET", "PER": "HUL", "MAG": "ZHO"})
    # Give HUL only 2 starts in 2022 (mimicking 2022 sub appearances)
    df = df[~((df["year"] == 2022) & (df["Driver"] == "HUL") & (df["round_num"] > 2))].copy()

    model = DynamicReversePLModel(
        backend="laplace",
        dynamic_driver_form=True,
        driver_experience_mode="experience_decay",
        prior_career_starts=starts,
        veteran_min_starts=35,
        random_state=173,
    ).fit(df, target_col="race_position")

    assert model.d_prior_starts_before_year_[("ALO", 2023)] == 334 + 10
    assert model.d_prior_starts_before_year_[("HUL", 2023)] == 179 + 2
    assert model.d_prior_starts_before_year_[("ZHO", 2023)] == 0 + 10

    # Entering 2024: ALO/HUL stay veterans, ZHO stays developing (20 < 35), unseen ANT is debutant
    assert model._driver_step_params("ALO", 2024) == pytest.approx((0.96, 0.10, True))
    assert model._driver_step_params("HUL", 2024) == pytest.approx((0.96, 0.10, True))
    assert model._driver_step_params("ZHO", 2024) == pytest.approx((0.70, 0.35, True))
    assert model._driver_step_params("ANT", 2024) == pytest.approx((0.0, 0.55, False))


def test_expansion_entrant_prior_vs_grid_anchor_and_lineage_takeover() -> None:
    """Verify Option 1 N(-1.0, 0.75^2) expansion prior vs N(0, 1.50^2) anchor & Audi lineage continuity."""
    from f1_predictor.models.attrition import resolve_lineage_safe

    # Build 2022-2025 history containing sauber_hinwil (rebranding Alfa Romeo -> Kick Sauber -> Audi)
    df = _make_synthetic_f1_season(years=(2022, 2023, 2024, 2025), rounds_per_year=4, seed=202)
    df.loc[df["Team"] == "haas", "constructor_lineage_id"] = "sauber_hinwil"
    df.loc[df["year"].isin([2022, 2023]) & (df["constructor_lineage_id"] == "sauber_hinwil"), "Team"] = "Alfa Romeo"
    df.loc[df["year"].isin([2024, 2025]) & (df["constructor_lineage_id"] == "sauber_hinwil"), "Team"] = "Kick Sauber"

    # Also add cadillac_2026 in 2026 to verify _build_problem edge kinds and prior mean vector
    df_with_26 = df.copy()
    r1_26 = df[df["year"] == 2025].copy()
    r1_26 = r1_26[r1_26["round_num"] == 1].copy()
    r1_26["year"] = 2026
    r1_26.loc[r1_26["constructor_lineage_id"] == "sauber_hinwil", "Team"] = "Audi"
    cad_rows = r1_26.iloc[:2].copy()
    cad_rows["Team"] = "Cadillac"
    cad_rows["constructor_lineage_id"] = "cadillac_2026"
    cad_rows["Driver"] = ["BOT", "PER"]
    cad_rows["race_position"] = [13.0, 14.0]
    df_with_26 = pd.concat([df_with_26, r1_26, cad_rows], ignore_index=True)

    # Lineage resolution: Audi stays on sauber_hinwil; Cadillac maps to cadillac_2026
    assert resolve_lineage_safe("Alfa Romeo", "BOT") == "sauber_hinwil"
    assert resolve_lineage_safe("Kick Sauber", "HUL") == "sauber_hinwil"
    assert resolve_lineage_safe("Audi", "HUL") == "sauber_hinwil"
    assert resolve_lineage_safe("Cadillac", "BOT") == "cadillac_2026"

    model = DynamicReversePLModel(backend="laplace", random_state=202).fit(df, target_col="race_position")
    assert model.min_year_ == 2022

    # 1. Initial-season grid anchor (year == min_year == 2022) uses N(0.0, 1.50^2)
    assert model._unseen_constructor_prior(2022) == pytest.approx((0.0, 1.50))
    assert model._step_params("unseen_anchor", 2022, 1, sigma_rw=0.14, sigma_off=0.60) == pytest.approx(
        (0.0, 1.50, False)
    )

    # 2. Clean-sheet expansion entrant (cadillac_2026, unseen at year > min_year) uses N(-1.0, 0.75^2)
    assert model._unseen_constructor_prior(2026) == pytest.approx((-1.0, 0.75))
    assert model._step_params("cadillac_2026", 2026, 1, sigma_rw=0.14, sigma_off=0.60) == pytest.approx(
        (0.0, 0.75, False)
    )

    # 3. Audi (sauber_hinwil) stays strictly on the returning-team reg-break path (0.30, 1.15)
    assert model._step_params("sauber_hinwil", 2026, 1, sigma_rw=0.14, sigma_off=0.60) == pytest.approx(
        (0.30, 1.15, True)
    )

    # Verify _build_problem assigns exact edge kinds and prior means across 2022 anchors, 2026 Audi, 2026 Cadillac
    prob = model._build_problem(df_with_26, target_col="race_position")
    m_prior = model._build_prior_mean(prob)
    deb_22 = [e for e in prob["edges"] if e.kind == "debut"]
    exp_26 = [e for e in prob["edges"] if e.kind == "expansion_debut"]
    audi_26 = [
        e
        for e in prob["edges"]
        if prob["node_meta"][e.v][0] == "sauber_hinwil" and prob["node_meta"][e.v][1] == 2026
    ]
    assert len(deb_22) == len({m[0] for m in prob["node_meta"] if m[1] == 2022})
    assert all(prob["node_meta"][e.v][1] == 2022 for e in deb_22)
    assert all(m_prior[e.v] == pytest.approx(0.0) for e in deb_22)
    assert all(model._edge_params(e, 0.14) == pytest.approx((0.0, 1.50)) for e in deb_22)

    assert len(exp_26) == 1
    assert prob["node_meta"][exp_26[0].v][0] == "cadillac_2026"
    assert m_prior[exp_26[0].v] == pytest.approx(-1.0)
    assert model._edge_params(exp_26[0], 0.14) == pytest.approx((0.0, 0.75))

    assert len(audi_26) == 1 and audi_26[0].kind == "reg_break"
    assert m_prior[audi_26[0].v] == pytest.approx(0.0)
    assert model._edge_params(audi_26[0], 0.14) == pytest.approx((0.30, 1.15))

    # Verify simulate_next_race applies (-1.0, 0.75) to unseen cadillac_2026 and (0.30, 1.15) to Audi
    entry = pd.DataFrame(
        [
            {"Driver": "BOT", "Team": "Cadillac", "constructor_lineage_id": "cadillac_2026"},
            {"Driver": "HUL", "Team": "Audi", "constructor_lineage_id": "sauber_hinwil"},
        ]
    )
    fc = model.simulate_next_race(entry, target_year=2026, target_round=1, n_sims=40000, rng=7)
    bot_hat = float(fc.driver_probs.loc[fc.driver_probs["Driver"] == "BOT", "theta_hat"].iloc[0])
    hul_hat = float(fc.driver_probs.loc[fc.driver_probs["Driver"] == "HUL", "theta_hat"].iloc[0])
    expected_hul = 0.30 * model.alpha_last_hat_["sauber_hinwil"] + model.delta_hat_["HUL"]
    assert bot_hat == pytest.approx(-1.0, abs=1e-12)
    assert hul_hat == pytest.approx(expected_hul, abs=1e-12)

    # Verify simulate_championship_dynamic initializes unseen cadillac_2026 near -1.0 (not 0.0)
    fc_champ = model.simulate_championship_dynamic(
        df_with_26[df_with_26["year"] == 2026].copy(), upto_round=0, n_sims=2000, rng=7
    )
    cad_row = fc_champ.wcc_table.loc[fc_champ.wcc_table["constructor_lineage_id"] == "cadillac_2026"].iloc[0]
    assert float(cad_row["p_champion"]) < 0.05
