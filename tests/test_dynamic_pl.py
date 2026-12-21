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
    assert se_reg_cad > se_reg_rb, f"New entrant Cadillac SE {se_reg_cad} should exceed known team {se_reg_rb}"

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
