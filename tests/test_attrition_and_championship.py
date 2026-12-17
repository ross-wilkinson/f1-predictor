"""Comprehensive tests for HierarchicalAttritionModel (a.tw) and WDC/WCC Championship Simulator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad

from f1_predictor.models.attrition import (
    HierarchicalAttritionModel,
    _reverse_pl_batch_nll_and_grad,
    compute_hdi,
    resolve_lineage_safe,
    reverse_pl_loglik_single,
    score_race_probabilities,
)
from f1_predictor.models.championship import (
    FIA_MAIN_POINTS,
    FIA_SPRINT_POINTS,
    build_ytd_ledger,
    evaluate_championship_backtest,
    has_fastest_lap_point,
    rank_with_countback,
    simulate_remaining_championship,
)


def _make_synthetic_championship_dataset(
    years: tuple[int, ...] = (2023, 2024, 2025, 2026),
    n_rounds: int = 8,
    n_teams: int = 10,
    seed: int = 123,
) -> pd.DataFrame:
    """Create a realistic multi-year synthetic F1 dataset with team hierarchy, sprints, covariates, and 2026 Cadillac."""
    rng = np.random.default_rng(seed)
    base_teams = [
        ("Red Bull Racing", 1.8),
        ("Ferrari", 1.3),
        ("McLaren", 1.1),
        ("Mercedes", 0.9),
        ("Aston Martin", 0.3),
        ("Alpine", -0.1),
        ("Williams", -0.5),
        ("Haas F1 Team", -0.7),
        ("Racing Bulls", -0.4),
        ("Kick Sauber", -1.2),
    ]
    rows: list[dict[str, object]] = []
    for yr in years:
        teams = list(base_teams[:n_teams])
        if yr >= 2025:
            # Rebrand Sauber -> Audi in 2026 while keeping canonical lineage
            teams = [
                ("Audi" if tm == "Kick Sauber" and yr >= 2026 else tm, st)
                for tm, st in teams
            ]
        if yr >= 2026:
            teams.append(("Cadillac", -0.9))

        n_drvs = len(teams) * 2
        for r in range(1, n_rounds + 1):
            wk_fmt = "sprint" if r in (2, 6) else "standard"
            true_thetas = []
            entries = []
            for t_idx, (tm_name, tm_str) in enumerate(teams):
                for slot in (0, 1):
                    drv = f"D{t_idx:02d}_{slot}"
                    if tm_name == "Cadillac":
                        drv = f"CAD_{slot}"
                    drv_skill = 0.25 if slot == 0 else -0.15
                    pace_cov = -(tm_str + drv_skill) + rng.normal(0.0, 0.3)
                    th = tm_str + drv_skill
                    true_thetas.append(th)
                    entries.append((drv, tm_name, pace_cov, th))

            th_arr = np.asarray(true_thetas, dtype=float)
            u_r = rng.uniform(1e-9, 1.0 - 1e-9, size=n_drvs)
            race_scores = th_arr + np.log(-np.log(u_r))
            race_order = np.argsort(-race_scores)
            race_pos = np.empty(n_drvs, dtype=int)
            race_pos[race_order] = np.arange(1, n_drvs + 1)

            if wk_fmt == "sprint":
                u_s = rng.uniform(1e-9, 1.0 - 1e-9, size=n_drvs)
                sprint_scores = th_arr + np.log(-np.log(u_s))
                sprint_order = np.argsort(-sprint_scores)
                sprint_pos = np.empty(n_drvs, dtype=int)
                sprint_pos[sprint_order] = np.arange(1, n_drvs + 1)
            else:
                sprint_pos = np.full(n_drvs, np.nan)

            for i, (drv, tm_name, pace_cov, _) in enumerate(entries):
                rows.append(
                    {
                        "year": yr,
                        "round_num": r,
                        "circuit_key": f"track_{r:02d}",
                        "event_name": f"GP {r}",
                        "weekend_format": wk_fmt,
                        "Driver": drv,
                        "Team": tm_name,
                        "long_run_pace_delta": pace_cov,
                        "quali_pace_delta": pace_cov * 0.9 + rng.normal(0.0, 0.1),
                        "race_position": float(race_pos[i]),
                        "sprint_race_pos": float(sprint_pos[i]) if np.isfinite(sprint_pos[i]) else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def test_lineage_resolution_and_era_fastest_lap_rules():
    assert resolve_lineage_safe("AlphaTauri", "TSU") == "rb_faenza"
    assert resolve_lineage_safe("RB", "TSU") == "rb_faenza"
    assert resolve_lineage_safe("Racing Bulls", "LAW") == "rb_faenza"
    assert resolve_lineage_safe("Alfa Romeo", "BOT") == "sauber_hinwil"
    assert resolve_lineage_safe("Kick Sauber", "HUL") == "sauber_hinwil"
    assert resolve_lineage_safe("Audi", "BOR") == "sauber_hinwil"
    assert resolve_lineage_safe("Renault", "ALO") == "alpine_enstone"
    assert resolve_lineage_safe("Alpine", "GAS") == "alpine_enstone"
    assert resolve_lineage_safe("Racing Point", "PER") == "aston_silverstone"
    assert resolve_lineage_safe("Aston Martin", "ALO") == "aston_silverstone"
    assert resolve_lineage_safe("Red Bull Racing", "VER") == "red_bull"
    assert resolve_lineage_safe("Haas F1 Team", "BEA") == "haas"
    assert resolve_lineage_safe("Cadillac", "BOT") == "cadillac_2026"
    assert resolve_lineage_safe("Ferrari", "LEC") == "ferrari"
    assert resolve_lineage_safe(np.nan, "VER") == "unknown_VER"
    assert resolve_lineage_safe("", "SAI") == "unknown_SAI"

    assert has_fastest_lap_point(2022) is True
    assert has_fastest_lap_point(2023) is True
    assert has_fastest_lap_point(2024) is True
    assert has_fastest_lap_point(2025) is False
    assert has_fastest_lap_point(2026) is False


@pytest.mark.parametrize("mode", ["pure_history", "covariate"])
def test_attrition_analytical_gradient_check_grad(mode: str):
    """Exact numerical gradient verification (`check_grad < 1e-5`) for pure_history and covariate modes."""
    df = _make_synthetic_championship_dataset(years=(2024, 2025), n_rounds=4, n_teams=5, seed=77)
    feat_cols = ["long_run_pace_delta", "quali_pace_delta"] if mode == "covariate" else None

    # Verify batch Reverse-PL likelihood + gradient directly via scipy.optimize.check_grad
    rng = np.random.default_rng(11)
    R, N_max = 6, 8
    mask = np.ones((R, N_max), dtype=bool)
    mask[1, 7] = False
    mask[4, 6:] = False
    w = rng.uniform(0.2, 1.0, size=R)

    def _fn(theta_flat: np.ndarray) -> float:
        eta = np.full((R, N_max), -np.inf, dtype=np.float64)
        eta[mask] = -theta_flat
        val, _ = _reverse_pl_batch_nll_and_grad(eta, mask, w)
        return val

    def _gr(theta_flat: np.ndarray) -> np.ndarray:
        eta = np.full((R, N_max), -np.inf, dtype=np.float64)
        eta[mask] = -theta_flat
        _, grad_2d = _reverse_pl_batch_nll_and_grad(eta, mask, w)
        return grad_2d[mask]

    th0 = rng.normal(0.0, 1.2, size=int(mask.sum()))
    err_batch = check_grad(_fn, _gr, th0)
    assert err_batch < 1e-5

    # Verify full parameter objective + gradient including L2 hierarchical & covariate priors
    model = HierarchicalAttritionModel(
        mode=mode,
        hierarchical=True,
        feature_cols=feat_cols,
    ).fit(df)

    # Reconstruct exact full objective+grad at psi_hat and perturb around psi_hat
    assert model.fitted_ and model.opt_success_
    work = df.copy()
    work["_driver"] = work["Driver"].astype(str)
    work["_lineage"] = [resolve_lineage_safe(t, d) for t, d in zip(work["Team"], work["_driver"])]
    work = work.sort_values(["year", "round_num", "race_position", "_driver"]).reset_index(drop=True)

    X_std = model._transform_covariates(work)
    n_c, n_cs, n_d, n_b = len(model.c_vocab_), len(model.cs_vocab_), len(model.d_vocab_), len(model.active_feature_cols_)
    P = len(model.psi_hat_)
    off_c, off_cs, off_d, off_b = 0, n_c, n_c + n_cs, n_c + n_cs + n_d
    inv_var = np.concatenate(
        [
            np.full(n_c, 1.0 / (model.sigma_c**2)),
            np.full(n_cs, 1.0 / (model.sigma_cs**2)),
            np.full(n_d, 1.0 / (model.sigma_d**2)),
            np.full(n_b, 1.0 / (model.sigma_beta**2)),
        ]
    )

    race_groups = [np.asarray(list(idx), dtype=np.int64) for _, idx in work.groupby(["year", "round_num"], sort=True).groups.items()]
    used_idx = np.concatenate(race_groups)
    R_full, N_full = len(race_groups), max(len(g) for g in race_groups)
    mask_f = np.zeros((R_full, N_full), dtype=bool)
    for ri, g in enumerate(race_groups):
        mask_f[ri, : len(g)] = True
    w_f = np.ones(R_full, dtype=np.float64)
    c_flat = np.array([model.c_to_idx_[work["_lineage"].iat[i]] for i in used_idx], dtype=np.int64)
    cs_flat = np.array([model.cs_to_idx_[(work["_lineage"].iat[i], int(work["year"].iat[i]))] for i in used_idx], dtype=np.int64)
    d_flat = np.array([model.d_to_idx_[work["_driver"].iat[i]] for i in used_idx], dtype=np.int64)
    X_flat = X_std[used_idx]

    def _full_obj_grad(psi: np.ndarray) -> tuple[float, np.ndarray]:
        th = psi[off_c + c_flat] + psi[off_cs + cs_flat] + psi[off_d + d_flat]
        if n_b > 0:
            th = th + X_flat @ psi[off_b:P]
        eta = np.full((R_full, N_full), -np.inf, dtype=np.float64)
        eta[mask_f] = -th
        nll, g_2d = _reverse_pl_batch_nll_and_grad(eta, mask_f, w_f)
        gf = g_2d[mask_f]
        gp = np.empty(P, dtype=np.float64)
        gp[off_c:off_cs] = np.bincount(c_flat, weights=gf, minlength=n_c)
        gp[off_cs:off_d] = np.bincount(cs_flat, weights=gf, minlength=n_cs)
        gp[off_d:off_b] = np.bincount(d_flat, weights=gf, minlength=n_d)
        if n_b > 0:
            gp[off_b:P] = X_flat.T @ gf
        nll += 0.5 * float(np.dot(psi * psi, inv_var))
        gp += psi * inv_var
        return nll, gp

    err_full = check_grad(
        lambda p: _full_obj_grad(p)[0],
        lambda p: _full_obj_grad(p)[1],
        rng.normal(0.0, 0.25, size=P),
    )
    assert err_full < 1e-5


def test_reverse_pl_handles_front_runner_dnfs_and_calibrates_probabilities(tmp_path):
    """Reverse-PL should tolerate random front-runner DNFs and output calibrated probabilities."""
    rng = np.random.default_rng(101)
    n_drivers = 20
    drivers = [f"D{i:02d}" for i in range(n_drivers)]
    teams = [f"T{i // 2}" for i in range(n_drivers)]
    true_strength = np.linspace(2.2, -2.0, n_drivers)
    # Give dominant front-runner D00 clear top pace (+3.4) before suffering 2 random P20 DNFs
    true_strength[0] = 3.4

    rows = []
    for r in range(1, 13):
        u = rng.uniform(1e-9, 1.0 - 1e-9, size=n_drivers)
        scores = true_strength + np.log(-np.log(u))
        order = list(np.argsort(-scores))
        # Inject random mechanical DNF for dominant driver D00 in 2 races (lands at P20)
        if r in (3, 8):
            order.remove(0)
            order.append(0)
        pos = np.empty(n_drivers, dtype=int)
        for rank0, idx_d in enumerate(order):
            pos[idx_d] = rank0 + 1

        for i in range(n_drivers):
            rows.append(
                {
                    "year": 2025,
                    "round_num": r,
                    "circuit_key": f"c_{r}",
                    "Driver": drivers[i],
                    "Team": teams[i],
                    "race_position": float(pos[i]),
                }
            )
    train_df = pd.DataFrame(rows)
    model = HierarchicalAttritionModel(mode="pure_history", hierarchical=True).fit(train_df)

    # Strongest driver D00 must still rank #1 in latent strength despite 2 random P20 DNFs!
    entry = train_df[train_df["round_num"] == 1][["Driver", "Team", "year"]].copy()
    fc = model.simulate_race(entry, target_year=2025, n_sims=4000, rng=42)
    dp = fc.driver_probs

    assert fc.sim_orders.shape == (4000, 20)
    assert fc.sim_orders.dtype == np.int16
    assert dp["p_win"].sum() == pytest.approx(1.0, abs=1e-6)
    assert dp["p_top3"].sum() == pytest.approx(3.0, abs=1e-6)
    assert dp["p_top10"].sum() == pytest.approx(10.0, abs=1e-6)
    assert dp["p_top15"].sum() == pytest.approx(15.0, abs=1e-6)
    assert (dp["rank_hdi_low"] <= dp["rank_hdi_high"]).all()
    assert (dp["rank_p10"] <= dp["rank_p25"]).all()
    assert (dp["rank_p25"] <= dp["rank_p50"]).all()
    assert (dp["rank_p50"] <= dp["rank_p75"]).all()
    assert (dp["rank_p75"] <= dp["rank_p90"]).all()
    # Exact shortest-interval check for compute_hdi on skewed 2D draws
    skew_col = np.concatenate([np.zeros(700), np.linspace(1.0, 10.0, 300)])
    sym_col = np.linspace(-2.0, 2.0, 1000)
    hdi_lo, hdi_hi = compute_hdi(np.column_stack([skew_col, sym_col]), cred_mass=0.6827)
    assert hdi_lo[0] == pytest.approx(0.0, abs=1e-9)
    assert hdi_hi[0] == pytest.approx(0.0, abs=1e-9)
    assert (hdi_hi[1] - hdi_lo[1]) == pytest.approx(4.0 * 0.6827, abs=0.02)
    assert dp.sort_values("expected_rank").iloc[0]["Driver"] == "D00"
    assert dp.set_index("Driver").loc["D00", "theta_hat"] > dp.set_index("Driver").loc["D19", "theta_hat"] + 2.0

    # Check Laplace covariance & unseen entrant (cadillac_2026) wider SE
    entry_2026 = pd.DataFrame(
        {
            "Driver": ["D00", "NEW_CAD"],
            "Team": ["T0", "Cadillac"],
            "year": [2026, 2026],
        }
    )
    fc_2026 = model.simulate_race(entry_2026, target_year=2026, n_sims=2000, rng=42)
    se_map = fc_2026.driver_probs.set_index("Driver")["theta_se"]
    assert se_map["NEW_CAD"] > se_map["D00"]

    # Check sklearn predict() & score_race_probabilities()
    preds = model.predict(entry)
    assert preds.shape == (20,)
    assert np.argmin(preds) == 0  # lower expected_rank = better

    good_order = np.arange(1, n_drivers + 1, dtype=float)
    bad_order = np.arange(n_drivers, 0, -1, dtype=float)
    sc_good = score_race_probabilities(fc, good_order)
    sc_bad = score_race_probabilities(fc, bad_order)
    assert sc_good["order_log_score"] > sc_bad["order_log_score"]
    assert sc_good["brier_win"] < sc_bad["brier_win"]
    assert sc_good["log_loss_win"] < sc_bad["log_loss_win"]

    # Save / load round-trip
    pkl_path = tmp_path / "attrition.pkl"
    model.save(pkl_path)
    loaded = HierarchicalAttritionModel.load(pkl_path)
    assert np.allclose(loaded.psi_hat_, model.psi_hat_)


def test_fia_art_7_2_countback_tie_breaker():
    """Exact lexicographic FIA Art. 7.2 countback: points -> P1 count -> P2 count -> P3 count."""
    # All 4 entities tied on 100 points:
    # A: 2 wins, 1 P2
    # B: 2 wins, 2 P2s  -> beats A on P2 count!
    # C: 3 wins, 0 P2s  -> beats B and A on P1 count!
    # D: 1 win, 5 P2s   -> loses to all above on P1 count!
    points = np.array(
        [
            [100.0, 100.0, 100.0, 100.0],
            [105.0, 100.0, 100.0, 100.0],  # Sim 2: A leads outright on points
        ]
    )
    pos_counts = np.zeros((2, 4, 5), dtype=np.int32)
    # Sim 0 tie-break
    pos_counts[0, 0, :3] = [2, 1, 0]  # A
    pos_counts[0, 1, :3] = [2, 2, 0]  # B
    pos_counts[0, 2, :3] = [3, 0, 1]  # C
    pos_counts[0, 3, :3] = [1, 5, 0]  # D
    # Sim 1 points override countback
    pos_counts[1, :, :3] = pos_counts[0, :, :3]

    ranks = rank_with_countback(points, pos_counts)
    assert list(ranks[0]) == [3, 2, 1, 4]  # C=1, B=2, A=3, D=4
    assert ranks[1, 0] == 1  # A=105 pts beats C=100 pts even with fewer wins

    # 1D input support
    ranks_1d = rank_with_countback(points[0], pos_counts[0])
    assert list(ranks_1d) == [3, 2, 1, 4]


def test_era_fastest_lap_point_allocation_2024_vs_2025():
    """2024 must award +1 FL point per GP among top-10 finishers; 2025 must award 0 FL points."""
    base_df = _make_synthetic_championship_dataset(years=(2024, 2025), n_rounds=6, n_teams=6, seed=99)
    # Standardize all weekends to non-sprint so total points per GP are exact (101 vs 102)
    base_df["weekend_format"] = "standard"
    base_df["sprint_race_pos"] = np.nan

    fc_2024 = simulate_remaining_championship(base_df, target_year=2024, upto_round=1, n_sims=200, seed=42)
    fc_2025 = simulate_remaining_championship(base_df, target_year=2025, upto_round=1, n_sims=200, seed=42)

    # 5 remaining standard GPs in both 2024 and 2025:
    # Sum of FIA_MAIN_POINTS = 101 per GP
    # 2024: 5 * (101 + 1) = 510 remaining points across field
    # 2025: 5 * 101 = 505 remaining points across field
    rem_pts_2024 = float((fc_2024.wdc_table["expected_final_points"] - fc_2024.wdc_table["ytd_points"]).sum())
    rem_pts_2025 = float((fc_2025.wdc_table["expected_final_points"] - fc_2025.wdc_table["ytd_points"]).sum())

    assert rem_pts_2024 == pytest.approx(5.0 * (sum(FIA_MAIN_POINTS) + 1), abs=1e-6)
    assert rem_pts_2025 == pytest.approx(5.0 * sum(FIA_MAIN_POINTS), abs=1e-6)


def test_mid_season_seat_swap_wdc_vs_wcc_ledger_attribution():
    """WDC points must follow driver across seat swap while WCC points stay with constructor."""
    # R1-R2: LAW drives Red Bull Racing (P4=12pts, P5=10pts -> 22 pts), TSU drives Racing Bulls (P6=8pts, P7=6pts -> 14 pts)
    # R3-R4: LAW moves to Racing Bulls (P8=4pts, P9=2pts -> +6 pts), TSU moves to Red Bull Racing (P3=15pts, P4=12pts -> +27 pts)
    rows = []
    schedule = [
        (1, [("VER", "Red Bull Racing", 1), ("LAW", "Red Bull Racing", 4), ("TSU", "Racing Bulls", 6), ("HAD", "Racing Bulls", 10)]),
        (2, [("VER", "Red Bull Racing", 1), ("LAW", "Red Bull Racing", 5), ("TSU", "Racing Bulls", 7), ("HAD", "Racing Bulls", 9)]),
        (3, [("VER", "Red Bull Racing", 1), ("TSU", "Red Bull Racing", 3), ("LAW", "Racing Bulls", 8), ("HAD", "Racing Bulls", 10)]),
        (4, [("VER", "Red Bull Racing", 1), ("TSU", "Red Bull Racing", 4), ("LAW", "Racing Bulls", 9), ("HAD", "Racing Bulls", 10)]),
    ]
    for rnum, entries in schedule:
        for drv, team, pos in entries:
            rows.append(
                {
                    "year": 2025,
                    "round_num": rnum,
                    "circuit_key": f"track_{rnum}",
                    "Driver": drv,
                    "Team": team,
                    "race_position": float(pos),
                }
            )
    season_df = pd.DataFrame(rows)

    ledger_r2 = build_ytd_ledger(season_df, upto_round=2)
    assert ledger_r2.active_driver_team["LAW"] == "red_bull"
    assert ledger_r2.active_driver_team["TSU"] == "rb_faenza"
    assert ledger_r2.wdc_pts["LAW"] == pytest.approx(22.0)
    assert ledger_r2.wcc_pts["red_bull"] == pytest.approx(50.0 + 22.0)

    ledger_r4 = build_ytd_ledger(season_df, upto_round=4)
    # Active rosters updated at R3+
    assert ledger_r4.active_driver_team["LAW"] == "rb_faenza"
    assert ledger_r4.active_driver_team["TSU"] == "red_bull"
    assert set(ledger_r4.active_lineup["red_bull"]) == {"VER", "TSU"}
    assert set(ledger_r4.active_lineup["rb_faenza"]) == {"LAW", "HAD"}

    # WDC follows driver
    assert ledger_r4.wdc_pts["LAW"] == pytest.approx(22.0 + 6.0)
    assert ledger_r4.wdc_pts["TSU"] == pytest.approx(14.0 + 27.0)
    assert ledger_r4.wdc_pts["VER"] == pytest.approx(100.0)
    assert ledger_r4.wdc_pts["HAD"] == pytest.approx(1.0 + 2.0 + 1.0 + 1.0)

    # WCC stays with constructor
    assert ledger_r4.wcc_pts["red_bull"] == pytest.approx(100.0 + 22.0 + 27.0)
    assert ledger_r4.wcc_pts["rb_faenza"] == pytest.approx(14.0 + 6.0 + 5.0)


def test_correlated_wcc_variance_and_jensens_inequality():
    """Correlated team shocks must widen WCC points spread vs independent i.i.d. draws;
    exact MC must differ from evaluating convex FIA points at mean predicted rank (Jensen's inequality).
    """
    df = _make_synthetic_championship_dataset(years=(2024, 2025), n_rounds=10, n_teams=6, seed=55)
    train_df = df[(df["year"] == 2024) | ((df["year"] == 2025) & (df["round_num"] <= 2))].copy()
    model = HierarchicalAttritionModel(mode="pure_history", hierarchical=True).fit(train_df)

    fc_corr = simulate_remaining_championship(
        df, target_year=2025, upto_round=2, model=model, correlated=True, n_sims=2500, seed=12
    )
    fc_iid = simulate_remaining_championship(
        df, target_year=2025, upto_round=2, model=model, correlated=False, n_sims=2500, seed=12
    )

    wcc_c = fc_corr.wcc_table.set_index("constructor_lineage_id")
    wcc_i = fc_iid.wcc_table.set_index("constructor_lineage_id")
    iqr_corr = (wcc_c["points_p90"] - wcc_c["points_p10"]).mean()
    iqr_iid = (wcc_i["points_p90"] - wcc_i["points_p10"]).mean()
    assert iqr_corr > iqr_iid * 1.10

    # Calibration invariants
    assert fc_corr.wdc_table["p_champion"].sum() == pytest.approx(1.0, abs=1e-6)
    assert fc_corr.wdc_table["p_top3"].sum() == pytest.approx(3.0, abs=1e-6)
    assert fc_corr.wcc_table["p_champion"].sum() == pytest.approx(1.0, abs=1e-6)
    assert fc_corr.wcc_table["p_top3"].sum() == pytest.approx(3.0, abs=1e-6)

    # Jensen's inequality check: a backmarker with expected_rank ~ 11.5 (mean rank -> 0 FIA pts!)
    # must have strictly positive expected points under full permutation MC!
    wdc_c = fc_corr.wdc_table
    tail = wdc_c[wdc_c["expected_final_rank"] >= 10.5]
    assert len(tail) > 0
    assert (tail["expected_final_points"] > tail["ytd_points"]).all()


def test_strict_causality_no_future_leakage():
    """Forecasts at checkpoint `r` must be 100% invariant to arbitrary perturbations of rounds > r and future years."""
    base_df = _make_synthetic_championship_dataset(years=(2024, 2025, 2026), n_rounds=6, n_teams=5, seed=33)

    # Perturb future rounds > 2 in 2025 and ALL of 2026 dramatically
    pert_df = base_df.copy()
    future_mask = (pert_df["year"] > 2025) | ((pert_df["year"] == 2025) & (pert_df["round_num"] > 2))
    # Reverse finishing orders and swap teams in future rounds
    pert_df.loc[future_mask, "race_position"] = 13.0 - pert_df.loc[future_mask, "race_position"]
    pert_df.loc[future_mask & pert_df["sprint_race_pos"].notna(), "sprint_race_pos"] = 13.0 - pert_df.loc[future_mask & pert_df["sprint_race_pos"].notna(), "sprint_race_pos"]

    for r in (0, 1, 2):
        fc_base = simulate_remaining_championship(base_df, target_year=2025, upto_round=r, n_sims=600, seed=101)
        fc_pert = simulate_remaining_championship(pert_df, target_year=2025, upto_round=r, n_sims=600, seed=101)

        pd.testing.assert_frame_equal(fc_base.wdc_table, fc_pert.wdc_table)
        pd.testing.assert_frame_equal(fc_base.wcc_table, fc_pert.wcc_table)

    # Also verify r=0 does not leak Round 1 results (only reads R1 Driver/Team roster)
    r1_res_pert = base_df.copy()
    r1_mask = (r1_res_pert["year"] == 2025) & (r1_res_pert["round_num"] == 1)
    r1_res_pert.loc[r1_mask, "race_position"] = 13.0 - r1_res_pert.loc[r1_mask, "race_position"]
    fc_r0_a = simulate_remaining_championship(base_df, target_year=2025, upto_round=0, n_sims=600, seed=7)
    fc_r0_b = simulate_remaining_championship(r1_res_pert, target_year=2025, upto_round=0, n_sims=600, seed=7)
    pd.testing.assert_frame_equal(fc_r0_a.wdc_table, fc_r0_b.wdc_table)
    pd.testing.assert_frame_equal(fc_r0_a.wcc_table, fc_r0_b.wcc_table)


def test_championship_backtest_end_to_end_synthetic():
    """Smoke & structural test of all-rounds causal backtest separating 2023-2025 from 2026."""
    df = _make_synthetic_championship_dataset(years=(2022, 2023, 2024, 2025, 2026), n_rounds=6, n_teams=5, seed=21)
    bundle = evaluate_championship_backtest(
        df,
        eval_years=(2023, 2024, 2025),
        stress_test_years=(2026,),
        n_sims=200,
        seed=42,
    )
    assert set(bundle.per_checkpoint_metrics["model"].unique()) == {
        "naive_ytd_pace",
        "attrition_pure_history_iid",
        "attrition_hierarchical_correlated",
    }
    assert set(bundle.per_checkpoint_metrics["estimand"].unique()) == {"wdc", "wcc"}
    # 3 eval years * 6 rounds (0..5) + 1 stress year * 6 rounds = 24 checkpoints * 3 models * 2 estimands = 144 rows
    assert len(bundle.per_checkpoint_metrics) == 144
    assert set(bundle.summary_eval["model"].unique()) == {
        "naive_ytd_pace",
        "attrition_pure_history_iid",
        "attrition_hierarchical_correlated",
    }
    assert set(bundle.summary_stress_test["model"].unique()) == {
        "naive_ytd_pace",
        "attrition_pure_history_iid",
        "attrition_hierarchical_correlated",
    }
    for col in ("pos_error_sum", "pos_mae"):
        assert col in bundle.per_checkpoint_metrics.columns
        assert col in bundle.summary_eval.columns
        assert col in bundle.summary_stress_test.columns
        assert (bundle.per_checkpoint_metrics[col] >= 0.0).all()
    # Verify pos_error_sum == n_entities * pos_mae on every checkpoint row (10/5 in 2023-2025; 12/6 in 2026 with Cadillac)
    wdc_rows = bundle.per_checkpoint_metrics[bundle.per_checkpoint_metrics["estimand"] == "wdc"]
    wcc_rows = bundle.per_checkpoint_metrics[bundle.per_checkpoint_metrics["estimand"] == "wcc"]
    expected_n_wdc = np.where(wdc_rows["year"] == 2026, 12.0, 10.0)
    expected_n_wcc = np.where(wcc_rows["year"] == 2026, 6.0, 5.0)
    assert np.allclose(wdc_rows["pos_error_sum"], wdc_rows["pos_mae"] * expected_n_wdc, atol=1e-6)
    assert np.allclose(wcc_rows["pos_error_sum"], wcc_rows["pos_mae"] * expected_n_wcc, atol=1e-6)
    # Verify championship HDI & IQR columns
    fc_sample = simulate_remaining_championship(df, target_year=2025, upto_round=1, n_sims=400, seed=42)
    for tbl in (fc_sample.wdc_table, fc_sample.wcc_table):
        assert (tbl["points_hdi_low"] <= tbl["points_hdi_high"]).all()
        assert (tbl["points_p10"] <= tbl["points_p25"]).all()
        assert (tbl["points_p25"] <= tbl["points_p50"]).all()
        assert (tbl["points_p50"] <= tbl["points_p75"]).all()
        assert (tbl["points_p75"] <= tbl["points_p90"]).all()
    # Verify hierarchical correlated beats naive_ytd_pace on pooled 2023-2025 Brier champion score
    ev = bundle.summary_eval.set_index(["estimand", "model"])
    assert (
        ev.loc[("wdc", "attrition_hierarchical_correlated"), "brier_champion"]
        < ev.loc[("wdc", "naive_ytd_pace"), "brier_champion"]
    )
    assert (
        ev.loc[("wcc", "attrition_hierarchical_correlated"), "brier_champion"]
        < ev.loc[("wcc", "naive_ytd_pace"), "brier_champion"]
    )


def test_hierarchical_seat_swap_transfer_vs_flat_and_reg_break_discount():
    """Hierarchical a.tw immediately transfers car strength on seat swap; 2026 reg-break widens uncertainty."""
    df = _make_synthetic_championship_dataset(years=(2024, 2025), n_rounds=6, n_teams=6, seed=88)
    m_hier = HierarchicalAttritionModel(mode="pure_history", hierarchical=True).fit(
        df, reference_date="2025-12-01", reference_year=2025
    )
    m_flat = HierarchicalAttritionModel(mode="pure_history", hierarchical=False).fit(
        df, reference_date="2025-12-01", reference_year=2025
    )

    # Swap slow-car driver D05_1 (Alpine) into Red Bull Racing vs keep D00_0 (Red Bull) in Alpine
    swap_entry = pd.DataFrame(
        {
            "Driver": ["D05_1", "D00_0"],
            "Team": ["Red Bull Racing", "Alpine"],
            "year": [2025, 2025],
        }
    )
    fc_hier = m_hier.simulate_race(swap_entry, target_year=2025, n_sims=1000, rng=42)
    fc_flat = m_flat.simulate_race(swap_entry, target_year=2025, n_sims=1000, rng=42)

    th_hier = fc_hier.driver_probs.set_index("Driver")["theta_hat"]
    th_flat = fc_flat.driver_probs.set_index("Driver")["theta_hat"]
    # Hierarchical transfers Red Bull car pace to D05_1; flat a.tw ignores team swap completely
    assert th_hier["D05_1"] > th_hier["D00_0"]
    assert th_flat["D00_0"] > th_flat["D05_1"]

    # Across 2026 regulation break, reg_break_discount=0.20 widens posterior SE vs 2025
    m_2026 = HierarchicalAttritionModel(mode="pure_history", hierarchical=True, reg_break_discount=0.20).fit(
        df, reference_date="2026-03-01", reference_year=2026
    )
    entry_25 = df[(df["year"] == 2025) & (df["round_num"] == 1)][["Driver", "Team", "year"]].copy()
    entry_26 = entry_25.copy()
    entry_26["year"] = 2026
    se_25 = m_hier.simulate_race(entry_25, target_year=2025, n_sims=500, rng=1).driver_probs["theta_se"].mean()
    se_26 = m_2026.simulate_race(entry_26, target_year=2026, n_sims=500, rng=1).driver_probs["theta_se"].mean()
    assert se_26 > se_25


def test_explicit_points_columns_and_multi_weekend_predict():
    """build_ytd_ledger uses explicit race_points + sprint_points when present, and predict handles multi-race df."""
    df = pd.DataFrame(
        [
            {"year": 2024, "round_num": 1, "circuit_key": "bahrain", "Driver": "VER", "Team": "Red Bull Racing", "race_position": 1.0, "race_points": 26.0, "sprint_race_pos": np.nan, "sprint_points": np.nan},
            {"year": 2024, "round_num": 1, "circuit_key": "bahrain", "Driver": "LEC", "Team": "Ferrari", "race_position": 2.0, "race_points": 18.0, "sprint_race_pos": np.nan, "sprint_points": np.nan},
            {"year": 2024, "round_num": 2, "circuit_key": "jeddah", "Driver": "VER", "Team": "Red Bull Racing", "race_position": 2.0, "race_points": np.nan, "sprint_race_pos": 1.0, "sprint_points": 8.0},
            {"year": 2024, "round_num": 2, "circuit_key": "jeddah", "Driver": "LEC", "Team": "Ferrari", "race_position": 1.0, "race_points": 25.0, "sprint_race_pos": 2.0, "sprint_points": np.nan},
        ]
    )
    ledger = build_ytd_ledger(df, upto_round=2)
    # VER: R1 explicit 26 + R2 fallback main P2 (18) + R2 explicit sprint 8 = 52
    assert ledger.wdc_pts["VER"] == pytest.approx(52.0)
    # LEC: R1 explicit 18 + R2 explicit main 25 + R2 fallback sprint P2 (7) = 50
    assert ledger.wdc_pts["LEC"] == pytest.approx(50.0)

    model = HierarchicalAttritionModel(mode="pure_history", hierarchical=True).fit(df)
    preds = model.predict(df)
    assert preds.shape == (4,)
    assert np.all(np.isfinite(preds))

