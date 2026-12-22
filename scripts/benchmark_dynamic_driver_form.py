"""Strictly causal benchmark for Fix #1: Dynamic Seasonal Driver Form (AR(1) delta_{d,s}).

Grounded in van Kesteren & Bergkamp (2023) [S13] Table 3 & Appendix D:
    delta_{d, s_0} ~ Normal(0, sigma_d^2)              (sigma_d = 0.55)
    delta_{d, s_k} | delta_{d, s_{k-1}} ~ Normal(rho_d^gap * delta_{d, s_{k-1}}, sig_gap^2)
    with sigma_d_off = 0.35 and rho_d_off in {0.75, 0.80, 0.85} (primary: 0.80 -> stationary SD ~ 0.583).

Evaluates strictly causally (train_year < test_year + online round-by-round filtering):
1. Pre-Testing Championships (R0..Final, all rounds) on 2023-2025 (70 checkpoints) & 2026 (23 checkpoints).
2. Post-Testing R0+ (lr_only_causal: constructor + within-team driver testing update, rolling R0..R5)
   on 2023-2025 & 2026.
3. Exact variance share Var(alpha_c) / (Var(alpha_c) + Var(delta_{d,s})) & driver/constructor realism
   diagnostics at 2025 End, 2026 R0, 2026 R0+, 2026 R1, 2026 R12, and 2026 R23.

Outputs: artifacts/dynamic_driver_form_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from f1_predictor.config import PATHS  # noqa: E402
from f1_predictor.features.hierarchical import (  # noqa: E402
    compute_hierarchical_features,
    ensure_round_num_column,
)
from f1_predictor.models.championship import (  # noqa: E402
    FIA_MAIN_POINTS,
    FIA_SPRINT_POINTS,
    ChampionshipForecast,
    _extract_remaining_schedule,
    _summarize_mc_standings,
    build_ytd_ledger,
    has_fastest_lap_point,
    rank_with_countback,
)
from f1_predictor.models.dynamic_pl import DynamicReversePLModel, _safe_cholesky  # noqa: E402
from scripts.benchmark_preseason_testing import (  # noqa: E402
    _clean_for_json,
    _resolve_r1_driver_testing_observations,
    _resolve_r1_testing_observations,
    _score_with_hits,
    build_constructor_testing_matrix,
    build_driver_testing_matrix,
    fit_causal_driver_testing_map,
    fit_causal_testing_prior_map,
)

EVAL_YEARS: tuple[int, ...] = (2023, 2024, 2025)
STRESS_YEARS: tuple[int, ...] = (2026,)

MODEL_SPECS: list[dict[str, Any]] = [
    {"name": "static", "dynamic_driver_form": False, "rho_d_off": 0.80, "sigma_d_off": 0.35},
    {"name": "dynamic_rho0.75", "dynamic_driver_form": True, "rho_d_off": 0.75, "sigma_d_off": 0.35},
    {"name": "dynamic_rho0.80", "dynamic_driver_form": True, "rho_d_off": 0.80, "sigma_d_off": 0.35},
    {"name": "dynamic_rho0.85", "dynamic_driver_form": True, "rho_d_off": 0.85, "sigma_d_off": 0.35},
]

DIAG_DRIVERS: tuple[str, ...] = ("VER", "ANT", "ALO", "RUS", "PER", "TSU")
DIAG_CONSTRUCTORS: tuple[str, ...] = ("red_bull", "mercedes", "aston_silverstone", "ferrari", "mclaren", "cadillac_2026")

MET_COLS: list[str] = [
    "pos_error_sum",
    "pos_mae",
    "spearman_rho",
    "kendall_tau",
    "brier_champion",
    "logloss_champion",
    "champion_nll",
    "brier_top3",
    "logloss_top3",
    "points_mae",
    "exact_hits",
    "top3_hits",
]


def _fit_laplace_with_r1_testing_prior_ddf(
    train_df: pd.DataFrame,
    test_year: int,
    *,
    sigma_rw: float,
    dynamic_driver_form: bool,
    rho_d_off: float,
    sigma_d_off: float,
    y_test: dict[str, float],
    tau_test: dict[str, float],
    drv_diff_test: dict[tuple[str, str], float] | None = None,
    drv_diff_tau: dict[tuple[str, str], float] | None = None,
    random_state: int = 42,
) -> DynamicReversePLModel:
    """Fit exact joint Laplace posterior with R1 constructor & within-team driver testing likelihoods.

    Supports both ``dynamic_driver_form=False`` (static ``delta_d``) and ``dynamic_driver_form=True``
    (attaching within-team driver testing diffs cleanly to each driver's ``test_year`` node ``delta_{d, test_year}``).
    """
    mod = DynamicReversePLModel(
        likelihood="reverse_pl",
        backend="laplace",
        sigma_rw=sigma_rw,
        eb_sigma_rw=False,
        dynamic_driver_form=dynamic_driver_form,
        rho_d_off=rho_d_off,
        sigma_d_off=sigma_d_off,
        random_state=random_state,
    )
    prob = mod._build_problem(train_df, target_col="race_position")
    if prob.get("empty", False):
        mod._init_empty_fit()
        return mod

    Q_prior, _ = mod._build_prior_precision(prob, sigma_rw)
    P = prob["P"]
    b_vec = np.zeros(P, dtype=np.float64)
    rows_e: list[int] = []
    cols_e: list[int] = []
    vals_e: list[float] = []

    if y_test:
        first_node_in_yr: dict[str, int] = {}
        for node_id, (lin, yr, _rn, _tidx) in enumerate(prob["node_meta"]):
            if int(yr) == int(test_year) and lin not in first_node_in_yr:
                first_node_in_yr[lin] = int(node_id)

        for lin, nid in first_node_in_yr.items():
            if lin in y_test and lin in tau_test and tau_test[lin] > 0.0:
                prec = 1.0 / (float(tau_test[lin]) ** 2)
                rows_e.append(nid)
                cols_e.append(nid)
                vals_e.append(prec)
                b_vec[nid] += prec * float(y_test[lin])

    if drv_diff_test and drv_diff_tau:
        off_d = int(prob["n_alpha"])
        if dynamic_driver_form:
            d_target_node: dict[str, int] = {}
            for dnid, (drv, yr_d) in enumerate(prob["d_node_meta"]):
                if int(yr_d) == int(test_year):
                    d_target_node[str(drv)] = int(dnid)
        else:
            d_target_node = {str(d): int(i) for d, i in prob["d_to_idx"].items()}

        for (d1, d2), y_diff in drv_diff_test.items():
            tv = float(drv_diff_tau.get((d1, d2), 0.0))
            if tv > 0.0 and d1 in d_target_node and d2 in d_target_node:
                i1 = off_d + d_target_node[d1]
                i2 = off_d + d_target_node[d2]
                prec = 1.0 / (tv * tv)
                rows_e.extend([i1, i2, i1, i2])
                cols_e.extend([i1, i2, i2, i1])
                vals_e.extend([prec, prec, -prec, -prec])
                b_vec[i1] += prec * float(y_diff)
                b_vec[i2] -= prec * float(y_diff)

    if rows_e:
        Q_obs = coo_matrix((vals_e, (rows_e, cols_e)), shape=(P, P), dtype=np.float64).tocsc()
        Q_prior = (Q_prior + Q_obs).tocsc()

    base_obj = mod._make_obj_and_grad(prob, Q_prior)

    def obj_and_grad(psi: np.ndarray) -> tuple[float, np.ndarray]:
        nll, g = base_obj(psi)
        if np.any(b_vec != 0.0):
            nll -= float(np.dot(b_vec, psi))
            g = g - b_vec
        return nll, g

    res = minimize(
        obj_and_grad,
        np.zeros(P, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 400, "ftol": 1e-11, "gtol": 1e-6},
    )
    psi_hat = np.asarray(res.x, dtype=np.float64)
    H_csc = mod._assemble_full_hessian_csc(prob, Q_prior, psi_hat)
    lu = splu(H_csc)

    mod.c_vocab_ = prob["c_vocab"]
    mod.d_vocab_ = prob["d_vocab"]
    mod.c_to_idx_ = prob["c_to_idx"]
    mod.d_to_idx_ = prob["d_to_idx"]
    mod.c_last_node_ = prob["c_last_node"]
    mod.c_last_year_ = prob["c_last_year"]
    mod.c_last_round_ = prob["c_last_round"]
    mod.c_last_time_idx_ = prob["c_last_time_idx"]
    mod.d_last_node_ = prob["d_last_node"]
    mod.d_last_year_ = prob["d_last_year"]
    mod.d_node_meta_ = prob["d_node_meta"]
    mod.d_edges_ = prob["d_edges"]
    mod.node_meta_ = prob["node_meta"]
    mod.edges_ = prob["edges"]
    mod.race_keys_ = prob["race_keys"]
    mod.n_alpha_ = prob["n_alpha"]
    mod.n_d_ = prob["n_d"]
    mod.n_beta_ = prob["n_beta"]
    mod.n_params_ = P
    mod.use_stage1_ = False
    mod.n_train_races_ = prob["T"]
    mod.reference_year_, mod.reference_round_ = mod.race_keys_[-1]
    mod.effective_sigma_rw_ = float(sigma_rw)
    mod.effective_sigma_off_ = float(mod.sigma_off)
    mod.effective_sigma_d_ = float(mod.sigma_d)

    suff_idx_list = [mod.c_last_node_[c] for c in mod.c_vocab_]
    suff_idx_list.extend(mod.n_alpha_ + mod.d_last_node_[d] for d in mod.d_vocab_)
    suff_idx = np.asarray(suff_idx_list, dtype=np.int64)
    k_s = len(suff_idx)
    cov_s = np.empty((k_s, k_s), dtype=np.float64)
    for j, col_idx in enumerate(suff_idx):
        e = np.zeros(P, dtype=np.float64)
        e[int(col_idx)] = 1.0
        cov_s[:, j] = lu.solve(e)[suff_idx]
    cov_s = 0.5 * (cov_s + cov_s.T)

    mod.suff_indices_ = suff_idx
    mod.suff_mean_ = psi_hat[suff_idx].copy()
    mod.suff_cov_ = cov_s
    mod.suff_L_ = _safe_cholesky(cov_s)
    mod.suff_draws_ = None
    mod.psi_hat_ = psi_hat
    n_c = len(mod.c_vocab_)
    mod.alpha_last_hat_ = {c: float(mod.suff_mean_[i]) for i, c in enumerate(mod.c_vocab_)}
    mod.delta_hat_ = {d: float(mod.suff_mean_[n_c + j]) for j, d in enumerate(mod.d_vocab_)}
    if dynamic_driver_form and mod.d_node_meta_:
        mod.delta_season_hat_ = {
            (drv, yr): float(mod.psi_hat_[mod.n_alpha_ + idx])
            for idx, (drv, yr) in enumerate(mod.d_node_meta_)
        }
    else:
        mod.delta_season_hat_ = {}
    mod.fitted_ = True
    return mod


def _compute_r0_prior_and_post(
    model_seed: DynamicReversePLModel,
    season_df: pd.DataFrame,
    *,
    y_test: dict[str, float],
    tau_test: dict[str, float],
    drv_diff_test: dict[tuple[str, str], float] | None = None,
    drv_diff_tau: dict[tuple[str, str], float] | None = None,
) -> dict[str, Any]:
    """Compute exact joint R1 pre-testing Gaussian prior and post-testing Kalman posterior."""
    ledger = build_ytd_ledger(season_df, upto_round=0)
    remaining_schedule = _extract_remaining_schedule(season_df, upto_round=0)
    target_year = ledger.year

    all_drivers = ledger.drivers
    all_constructors = ledger.constructors
    drv_to_all_idx = {d: i for i, d in enumerate(all_drivers)}
    con_to_idx = {c: i for i, c in enumerate(all_constructors)}

    sim_drivers, sim_lineages, sim_c_idx_list, active_to_all_list = [], [], [], []
    for c in all_constructors:
        for d in ledger.active_lineup.get(c, []):
            sim_drivers.append(d)
            sim_lineages.append(c)
            sim_c_idx_list.append(con_to_idx[c])
            active_to_all_list.append(drv_to_all_idx[d])

    C_all = len(all_constructors)
    N_sim = len(sim_drivers)
    K = C_all + N_sim
    n_c_fit = len(model_seed.c_vocab_)
    k_s = len(model_seed.suff_indices_)
    A = np.zeros((K, k_s), dtype=np.float64)
    mu_offset = np.zeros(K, dtype=np.float64)
    q_diag = np.zeros(K, dtype=np.float64)

    first_r = int(remaining_schedule[0][0]) if remaining_schedule else 1
    for c_i, lin in enumerate(all_constructors):
        rho, sig, known = model_seed._step_params(
            lin,
            target_year,
            first_r,
            sigma_rw=model_seed.effective_sigma_rw_,
            sigma_off=model_seed.effective_sigma_off_,
        )
        if known:
            A[c_i, model_seed.c_to_idx_[lin]] = rho
            q_diag[c_i] = sig * sig
        else:
            mu_u, sig_u = model_seed._unseen_constructor_prior(target_year)
            mu_offset[c_i] = mu_u
            q_diag[c_i] = sig_u * sig_u

    for d_i, drv in enumerate(sim_drivers):
        row = C_all + d_i
        rho_d, sig_d, known_d = model_seed._driver_step_params(drv, target_year)
        if known_d:
            A[row, n_c_fit + model_seed.d_to_idx_[drv]] = rho_d
            q_diag[row] = sig_d * sig_d
        else:
            q_diag[row] = model_seed.effective_sigma_d_ * model_seed.effective_sigma_d_

    mu_pre = A @ model_seed.suff_mean_ + mu_offset
    Sigma_pre = A @ model_seed.suff_cov_ @ A.T
    Sigma_pre[np.diag_indices(K)] += q_diag

    sim_d_to_idx = {d: i for i, d in enumerate(sim_drivers)}
    H_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    r_rows: list[float] = []

    for c_i, lin in enumerate(all_constructors):
        if lin in y_test and lin in tau_test and tau_test[lin] > 0.0:
            h = np.zeros(K, dtype=np.float64)
            h[c_i] = 1.0
            H_rows.append(h)
            y_rows.append(float(y_test[lin]))
            r_rows.append(float(tau_test[lin]) ** 2)

    if drv_diff_test and drv_diff_tau:
        for (d1, d2), y_diff in drv_diff_test.items():
            tv = float(drv_diff_tau.get((d1, d2), 0.0))
            if tv > 0.0 and d1 in sim_d_to_idx and d2 in sim_d_to_idx:
                h = np.zeros(K, dtype=np.float64)
                h[C_all + sim_d_to_idx[d1]] = 1.0
                h[C_all + sim_d_to_idx[d2]] = -1.0
                H_rows.append(h)
                y_rows.append(float(y_diff))
                r_rows.append(tv * tv)

    if H_rows:
        H = np.vstack(H_rows)
        y_vec = np.asarray(y_rows, dtype=np.float64)
        r_vec = np.asarray(r_rows, dtype=np.float64)
        cross = Sigma_pre @ H.T
        S_obs = H @ cross + np.diag(r_vec)
        K_gain = np.linalg.solve(S_obs, cross.T).T
        mu_post = mu_pre + K_gain @ (y_vec - H @ mu_pre)
        Sigma_post = Sigma_pre - K_gain @ cross.T
        Sigma_post = 0.5 * (Sigma_post + Sigma_post.T)
    else:
        mu_post = mu_pre
        Sigma_post = Sigma_pre

    return {
        "ledger": ledger,
        "remaining_schedule": remaining_schedule,
        "target_year": target_year,
        "first_r": first_r,
        "all_drivers": all_drivers,
        "all_constructors": all_constructors,
        "sim_drivers": sim_drivers,
        "sim_c_idx": np.asarray(sim_c_idx_list, dtype=np.int64),
        "active_to_all": np.asarray(active_to_all_list, dtype=np.int64),
        "mu_pre": mu_pre,
        "Sigma_pre": Sigma_pre,
        "mu_post": mu_post,
        "Sigma_post": Sigma_post,
    }


def simulate_championship_r0_post_testing_ddf(
    model_seed: DynamicReversePLModel,
    season_df: pd.DataFrame,
    *,
    y_test: dict[str, float],
    tau_test: dict[str, float],
    drv_diff_test: dict[tuple[str, str], float] | None = None,
    drv_diff_tau: dict[tuple[str, str], float] | None = None,
    n_sims: int = 2000,
    seed: int = 42,
) -> ChampionshipForecast:
    gen = np.random.default_rng(seed)
    M = int(n_sims)
    kf = _compute_r0_prior_and_post(
        model_seed,
        season_df,
        y_test=y_test,
        tau_test=tau_test,
        drv_diff_test=drv_diff_test,
        drv_diff_tau=drv_diff_tau,
    )
    ledger = kf["ledger"]
    remaining_schedule = kf["remaining_schedule"]
    target_year = kf["target_year"]
    first_r = kf["first_r"]
    all_drivers = kf["all_drivers"]
    all_constructors = kf["all_constructors"]
    sim_drivers = kf["sim_drivers"]
    sim_c_idx = kf["sim_c_idx"]
    active_to_all = kf["active_to_all"]

    D_all = len(all_drivers)
    C_all = len(all_constructors)
    N_sim = len(sim_drivers)
    max_pos = ledger.max_pos
    K = C_all + N_sim

    L_post = _safe_cholesky(kf["Sigma_post"])
    draws_0 = kf["mu_post"][None, :] + gen.standard_normal((M, K)) @ L_post.T
    alpha_curr = draws_0[:, :C_all].copy()
    delta_sim = draws_0[:, C_all:].copy()

    fut_wdc_pts = np.zeros((M, N_sim), dtype=np.float64)
    fut_wdc_pos = np.zeros((M, N_sim, max_pos), dtype=np.int32)

    if len(remaining_schedule) > 0 and N_sim > 0:
        fl_active = has_fastest_lap_point(target_year)
        k_m = min(10, N_sim)
        k_s_pt = min(8, N_sim)
        main_pts_vec = np.array(FIA_MAIN_POINTS[:k_m], dtype=np.float64)[None, :]
        sprint_pts_vec = np.array(FIA_SPRINT_POINTS[:k_s_pt], dtype=np.float64)[None, :]
        sim_idx = np.arange(M, dtype=np.int64)[:, None]
        sim_1d = np.arange(M, dtype=np.int64)
        pos_idx = np.arange(N_sim, dtype=np.int64)[None, :]
        prev_r = first_r

        for step_i, (r_num, wk_fmt) in enumerate(remaining_schedule):
            if step_i > 0:
                gap = max(1, int(r_num) - prev_r)
                rho_g = model_seed.rho_in**gap
                scale = (
                    np.sqrt((1.0 - model_seed.rho_in ** (2 * gap)) / (1.0 - model_seed.rho_in**2))
                    if gap > 1
                    else 1.0
                )
                alpha_curr = (
                    rho_g * alpha_curr
                    + (model_seed.effective_sigma_rw_ * scale) * gen.standard_normal((M, C_all))
                )
                prev_r = int(r_num)

            theta_wk = alpha_curr[:, sim_c_idx] + delta_sim
            if wk_fmt == "sprint":
                order_s, _ = model_seed._draw_permutations(theta_wk, gen)
                fut_wdc_pts[sim_idx, order_s[:, :k_s_pt]] += sprint_pts_vec

            order_r, _ = model_seed._draw_permutations(theta_wk, gen)
            top_k_drv = order_r[:, :k_m]
            fut_wdc_pts[sim_idx, top_k_drv] += main_pts_vec
            fut_wdc_pos[sim_idx, order_r, pos_idx] += 1

            if fl_active and k_m > 0:
                logits_fl = 0.25 * theta_wk[sim_idx, top_k_drv]
                u_fl = gen.uniform(1e-12, 1.0 - 1e-12, size=(M, k_m))
                k_fl = np.argmax(logits_fl - np.log(-np.log(u_fl)), axis=1)
                fl_drv = top_k_drv[sim_1d, k_fl]
                fut_wdc_pts[sim_1d, fl_drv] += 1.0

    ytd_wdc_arr = np.zeros(D_all, dtype=np.float64)
    ytd_wcc_arr = np.zeros(C_all, dtype=np.float64)
    total_wdc_pts = np.zeros((M, D_all), dtype=np.float64)
    total_wdc_pos = np.zeros((M, D_all, max_pos), dtype=np.int32)
    if N_sim > 0:
        total_wdc_pts[:, active_to_all] += fut_wdc_pts
        total_wdc_pos[:, active_to_all, :] += fut_wdc_pos

    wdc_ranks = rank_with_countback(total_wdc_pts, total_wdc_pos)

    total_wcc_pts = np.zeros((M, C_all), dtype=np.float64)
    total_wcc_pos = np.zeros((M, C_all, max_pos), dtype=np.int32)
    if N_sim > 0 and C_all > 0:
        onehot_f = np.zeros((N_sim, C_all), dtype=np.float64)
        onehot_f[np.arange(N_sim), sim_c_idx] = 1.0
        total_wcc_pts += fut_wdc_pts @ onehot_f
        for c_i in range(C_all):
            mem = sim_c_idx == c_i
            if np.any(mem):
                total_wcc_pos[:, c_i, :] += fut_wdc_pos[:, mem, :].sum(axis=1)

    wcc_ranks = rank_with_countback(total_wcc_pts, total_wcc_pos)
    wdc_table = _summarize_mc_standings(
        all_drivers,
        ytd_wdc_arr,
        total_wdc_pts,
        wdc_ranks,
        id_col="Driver",
        extra_cols={
            "constructor_lineage_id": [ledger.active_driver_team[d] for d in all_drivers],
            "Team": [ledger.driver_team_labels.get(d, "") for d in all_drivers],
        },
    )
    wcc_table = _summarize_mc_standings(
        all_constructors,
        ytd_wcc_arr,
        total_wcc_pts,
        wcc_ranks,
        id_col="constructor_lineage_id",
    )
    return ChampionshipForecast(
        year=target_year,
        upto_round=0,
        remaining_rounds=[r for r, _ in remaining_schedule],
        n_sims=M,
        correlated=True,
        wdc_table=wdc_table,
        wcc_table=wcc_table,
        ledger=ledger,
    )


def _snapshot_from_model(
    model: DynamicReversePLModel,
    constructors: list[str],
    drivers: list[str],
    label: str,
) -> dict[str, Any]:
    n_c = len(model.c_vocab_)
    a_mu, a_var = [], []
    con_ratings: dict[str, dict[str, float | None]] = {}
    for c in constructors:
        if c in model.c_to_idx_:
            idx = model.c_to_idx_[c]
            mu = float(model.suff_mean_[idx])
            vr = float(model.suff_cov_[idx, idx])
            a_mu.append(mu)
            a_var.append(vr)
            if c in DIAG_CONSTRUCTORS:
                con_ratings[c] = {"mean": mu, "sd": math.sqrt(max(vr, 0.0))}
        elif c in DIAG_CONSTRUCTORS:
            con_ratings[c] = {"mean": None, "sd": None}

    d_mu, d_var = [], []
    drv_ratings: dict[str, dict[str, float | None]] = {}
    for d in drivers:
        if d in model.d_to_idx_:
            idx = n_c + model.d_to_idx_[d]
            mu = float(model.suff_mean_[idx])
            vr = float(model.suff_cov_[idx, idx])
            d_mu.append(mu)
            d_var.append(vr)
            if d in DIAG_DRIVERS:
                drv_ratings[d] = {"mean": mu, "sd": math.sqrt(max(vr, 0.0))}
        elif d in DIAG_DRIVERS:
            drv_ratings[d] = {"mean": None, "sd": None}

    # Include any diagnostic drivers not currently active if present in model vocab
    for d in DIAG_DRIVERS:
        if d not in drv_ratings:
            if d in model.d_to_idx_:
                idx = n_c + model.d_to_idx_[d]
                drv_ratings[d] = {
                    "mean": float(model.suff_mean_[idx]),
                    "sd": math.sqrt(max(float(model.suff_cov_[idx, idx]), 0.0)),
                }
            else:
                drv_ratings[d] = {"mean": None, "sd": None}

    va_hat = float(np.var(a_mu, ddof=0)) if a_mu else 0.0
    vd_hat = float(np.var(d_mu, ddof=0)) if d_mu else 0.0
    va_post = float(np.mean(a_var)) if a_var else 0.0
    vd_post = float(np.mean(d_var)) if d_var else 0.0
    va_tot = va_hat + va_post
    vd_tot = vd_hat + vd_post
    return {
        "checkpoint": label,
        "n_constructors": len(a_mu),
        "n_drivers": len(d_mu),
        "var_alpha_hat": va_hat,
        "var_delta_hat": vd_hat,
        "var_share_point": va_hat / (va_hat + vd_hat) if (va_hat + vd_hat) > 0 else None,
        "mean_post_var_alpha": va_post,
        "mean_post_var_delta": vd_post,
        "var_alpha_total_pred": va_tot,
        "var_delta_total_pred": vd_tot,
        "var_share_total_pred": va_tot / (va_tot + vd_tot) if (va_tot + vd_tot) > 0 else None,
        "constructors": con_ratings,
        "drivers": drv_ratings,
    }


def _snapshot_from_gaussian(
    mu: np.ndarray,
    cov: np.ndarray,
    constructors: list[str],
    drivers: list[str],
    label: str,
) -> dict[str, Any]:
    C = len(constructors)
    a_mu = mu[:C]
    a_var = np.diag(cov)[:C]
    d_mu = mu[C:]
    d_var = np.diag(cov)[C:]

    c_idx_map = {c: i for i, c in enumerate(constructors)}
    d_idx_map = {d: i for i, d in enumerate(drivers)}
    con_ratings = {
        c: (
            {"mean": float(a_mu[c_idx_map[c]]), "sd": math.sqrt(max(float(a_var[c_idx_map[c]]), 0.0))}
            if c in c_idx_map
            else {"mean": None, "sd": None}
        )
        for c in DIAG_CONSTRUCTORS
    }
    drv_ratings = {
        d: (
            {"mean": float(d_mu[d_idx_map[d]]), "sd": math.sqrt(max(float(d_var[d_idx_map[d]]), 0.0))}
            if d in d_idx_map
            else {"mean": None, "sd": None}
        )
        for d in DIAG_DRIVERS
    }

    va_hat = float(np.var(a_mu, ddof=0))
    vd_hat = float(np.var(d_mu, ddof=0))
    va_post = float(np.mean(a_var))
    vd_post = float(np.mean(d_var))
    va_tot = va_hat + va_post
    vd_tot = vd_hat + vd_post
    return {
        "checkpoint": label,
        "n_constructors": len(constructors),
        "n_drivers": len(drivers),
        "var_alpha_hat": va_hat,
        "var_delta_hat": vd_hat,
        "var_share_point": va_hat / (va_hat + vd_hat) if (va_hat + vd_hat) > 0 else None,
        "mean_post_var_alpha": va_post,
        "mean_post_var_delta": vd_post,
        "var_alpha_total_pred": va_tot,
        "var_delta_total_pred": vd_tot,
        "var_share_total_pred": va_tot / (va_tot + vd_tot) if (va_tot + vd_tot) > 0 else None,
        "constructors": con_ratings,
        "drivers": drv_ratings,
    }


def _paired_wilcoxon(
    df: pd.DataFrame,
    model_a: str,
    model_b: str,
    estimand: str,
    metrics: list[str],
) -> dict[str, Any]:
    sub = df[df["estimand"] == estimand]
    a = sub[sub["model"] == model_a]
    b = sub[sub["model"] == model_b]
    mrg = a.merge(b, on=["year", "round_r"], suffixes=("_a", "_b"))
    out: dict[str, Any] = {"n_pairs": int(len(mrg))}
    for met in metrics:
        diffs = (mrg[f"{met}_a"] - mrg[f"{met}_b"]).to_numpy(dtype=np.float64)
        diffs = diffs[np.isfinite(diffs)]
        if len(diffs) < 5 or np.allclose(diffs, 0.0):
            out[met] = {
                "mean_a": float(np.mean(mrg[f"{met}_a"])) if len(mrg) else None,
                "mean_b": float(np.mean(mrg[f"{met}_b"])) if len(mrg) else None,
                "delta": float(np.mean(diffs)) if len(diffs) else None,
                "p_value": 1.0,
            }
        else:
            out[met] = {
                "mean_a": float(np.mean(mrg[f"{met}_a"])),
                "mean_b": float(np.mean(mrg[f"{met}_b"])),
                "delta": float(np.mean(diffs)),
                "p_value": float(wilcoxon(diffs, zero_method="wilcox", alternative="two-sided").pvalue),
            }
    return out


def run_benchmark(*, n_sims: int = 2000, max_rolling_round: int = 5, seed: int = 42) -> dict[str, Any]:
    t0 = time.time()
    dataset = pd.read_parquet(PATHS.processed_dir / "f1_weekend_dataset.parquet")
    testing_df = pd.read_parquet(PATHS.processed_dir / "preseason_testing_features.parquet")

    work = compute_hierarchical_features(dataset)
    work["year"] = pd.to_numeric(work["year"], errors="coerce").astype(int)
    work["round_num"] = ensure_round_num_column(work).astype(int)
    con_test = testing_df[testing_df["level"] == "constructor"].copy()
    drv_test = testing_df[testing_df["level"] == "driver"].copy()

    pretest_rows: list[dict[str, Any]] = []
    posttest_rows: list[dict[str, Any]] = []
    eb_sigma_rw_log: dict[str, dict[str, float]] = {sp["name"]: {} for sp in MODEL_SPECS}
    diagnostics: dict[str, dict[str, Any]] = {sp["name"]: {} for sp in MODEL_SPECS}
    driver_season_trajectories: dict[str, dict[str, float]] = {}
    tables_2026_r0_post: dict[str, Any] = {}

    for yr in list(EVAL_YEARS) + list(STRESS_YEARS):
        sdf = work[work["year"] == yr].copy()
        R_total = int(sdf["round_num"].max())
        fin = build_ytd_ledger(sdf, upto_round=R_total)
        r0_ledger = build_ytd_ledger(sdf, upto_round=0)
        true_d_names = fin.drivers
        true_d_pts = np.array([fin.wdc_pts[d] for d in true_d_names], dtype=np.float64)
        true_d_ranks = rank_with_countback(true_d_pts, np.stack([fin.wdc_pos_counts[d] for d in true_d_names], axis=0))
        true_c_names = fin.constructors
        true_c_pts = np.array([fin.wcc_pts[c] for c in true_c_names], dtype=np.float64)
        true_c_ranks = rank_with_countback(true_c_pts, np.stack([fin.wcc_pos_counts[c] for c in true_c_names], axis=0))
        regime = "stress_test_2026" if yr in STRESS_YEARS else "eval_2023_2025"

        prior_df = work[work["year"] < yr].copy()

        # Causal testing maps (single-year fits: independent of dynamic_driver_form!)
        prior_map = fit_causal_testing_prior_map(work, con_test, yr, seed=seed)
        drv_prior_map = fit_causal_driver_testing_map(work, drv_test, yr, seed=seed)
        tmat_yr = build_constructor_testing_matrix(con_test, yr)
        dmat_yr = build_driver_testing_matrix(drv_test, yr)
        drv_diff_test_yr, drv_diff_tau_yr = _resolve_r1_driver_testing_observations(
            dmat_yr, drv_prior_map, active_lineups=r0_ledger.active_lineup
        )

        # Active 2025 final lineup for 2025 End diagnostics
        if yr == 2026:
            sdf25 = work[work["year"] == 2025].copy()
            fin25 = build_ytd_ledger(sdf25, upto_round=int(sdf25["round_num"].max()))
            c25_active = list(fin25.constructors)
            d25_active = [d for c in c25_active for d in fin25.active_lineup.get(c, [])]

        for sp in MODEL_SPECS:
            m_name = sp["name"]
            ddf = bool(sp["dynamic_driver_form"])
            rho_d = float(sp["rho_d_off"])
            sig_d = float(sp["sigma_d_off"])

            m_seed = DynamicReversePLModel(
                likelihood="reverse_pl",
                backend="laplace",
                eb_sigma_rw=True,
                dynamic_driver_form=ddf,
                rho_d_off=rho_d,
                sigma_d_off=sig_d,
                random_state=seed + yr,
            ).fit(prior_df, target_col="race_position")
            sigma_rw_yr = float(m_seed.effective_sigma_rw_)
            eb_sigma_rw_log[m_name][str(yr)] = sigma_rw_yr

            # Resolve lr_only_causal constructor testing observations
            y_test, tau_test = _resolve_r1_testing_observations(
                m_seed, true_c_names, yr, tmat_yr, prior_map, "lr_only_causal"
            )

            # Variance share & driver/constructor diagnostics for 2026 checkpoints
            if yr == 2026:
                diagnostics[m_name]["2025_End"] = _snapshot_from_model(
                    m_seed, c25_active, d25_active, "2025_End"
                )
                kf26 = _compute_r0_prior_and_post(
                    m_seed,
                    sdf,
                    y_test=y_test,
                    tau_test=tau_test,
                    drv_diff_test=drv_diff_test_yr,
                    drv_diff_tau=drv_diff_tau_yr,
                )
                diagnostics[m_name]["2026_R0"] = _snapshot_from_gaussian(
                    kf26["mu_pre"], kf26["Sigma_pre"], kf26["all_constructors"], kf26["sim_drivers"], "2026_R0"
                )
                diagnostics[m_name]["2026_R0+"] = _snapshot_from_gaussian(
                    kf26["mu_post"], kf26["Sigma_post"], kf26["all_constructors"], kf26["sim_drivers"], "2026_R0+"
                )

            # 1. Pre-Testing rolling checkpoints R0..R_total-1
            for r in range(0, R_total):
                in_yr_r = sdf[sdf["round_num"] <= r]
                train_r = pd.concat([prior_df, in_yr_r], ignore_index=True) if r > 0 else prior_df
                if r == 0:
                    mod_r = m_seed
                else:
                    mod_r = DynamicReversePLModel(
                        likelihood="reverse_pl",
                        backend="laplace",
                        sigma_rw=sigma_rw_yr,
                        eb_sigma_rw=False,
                        dynamic_driver_form=ddf,
                        rho_d_off=rho_d,
                        sigma_d_off=sig_d,
                        random_state=seed + yr * 100 + r,
                    ).fit(train_r, target_col="race_position")

                if yr == 2026 and r in (1, 12):
                    led_r = build_ytd_ledger(sdf, upto_round=r)
                    d_act_r = [d for c in led_r.constructors for d in led_r.active_lineup.get(c, [])]
                    diagnostics[m_name][f"2026_R{r}"] = _snapshot_from_model(
                        mod_r, list(led_r.constructors), d_act_r, f"2026_R{r}"
                    )

                mc_seed = seed + yr * 1000 + r * 10
                fc = mod_r.simulate_championship_dynamic(sdf, upto_round=r, n_sims=n_sims, rng=mc_seed)
                wdc_sc = _score_with_hits(fc.wdc_table, true_d_names, true_d_pts, true_d_ranks, id_col="Driver")
                wdc_sc.update({"estimand": "wdc", "model": m_name, "year": yr, "round_r": r, "regime": regime})
                pretest_rows.append(wdc_sc)

                wcc_sc = _score_with_hits(
                    fc.wcc_table, true_c_names, true_c_pts, true_c_ranks, id_col="constructor_lineage_id"
                )
                wcc_sc.update({"estimand": "wcc", "model": m_name, "year": yr, "round_r": r, "regime": regime})
                pretest_rows.append(wcc_sc)

            # End of 2026 (R23) diagnostic fit
            if yr == 2026:
                train_23 = pd.concat([prior_df, sdf], ignore_index=True)
                mod_23 = DynamicReversePLModel(
                    likelihood="reverse_pl",
                    backend="laplace",
                    sigma_rw=sigma_rw_yr,
                    eb_sigma_rw=False,
                    dynamic_driver_form=ddf,
                    rho_d_off=rho_d,
                    sigma_d_off=sig_d,
                    random_state=seed + yr * 100 + R_total,
                ).fit(train_23, target_col="race_position")
                d_act_23 = [d for c in fin.constructors for d in fin.active_lineup.get(c, [])]
                diagnostics[m_name][f"2026_R{R_total}"] = _snapshot_from_model(
                    mod_23, list(fin.constructors), d_act_23, f"2026_R{R_total}"
                )
                if m_name == "dynamic_rho0.80":
                    for drv in DIAG_DRIVERS:
                        driver_season_trajectories[drv] = {
                            str(y): round(v, 4)
                            for (d_k, y), v in sorted(mod_23.delta_season_hat_.items())
                            if d_k == drv
                        }

            # 2. Post-Testing R0+ (lr_only_causal, rolling R0..R5)
            for r in range(0, min(max_rolling_round, R_total - 1) + 1):
                mc_seed = seed + yr * 1000 + r * 10
                if r == 0:
                    fc_pt = simulate_championship_r0_post_testing_ddf(
                        m_seed,
                        sdf,
                        y_test=y_test,
                        tau_test=tau_test,
                        drv_diff_test=drv_diff_test_yr,
                        drv_diff_tau=drv_diff_tau_yr,
                        n_sims=n_sims,
                        seed=mc_seed,
                    )
                else:
                    in_yr_r = sdf[sdf["round_num"] <= r]
                    train_r = pd.concat([prior_df, in_yr_r], ignore_index=True)
                    mod_pt = _fit_laplace_with_r1_testing_prior_ddf(
                        train_r,
                        yr,
                        sigma_rw=sigma_rw_yr,
                        dynamic_driver_form=ddf,
                        rho_d_off=rho_d,
                        sigma_d_off=sig_d,
                        y_test=y_test,
                        tau_test=tau_test,
                        drv_diff_test=drv_diff_test_yr,
                        drv_diff_tau=drv_diff_tau_yr,
                        random_state=seed + yr * 100 + r,
                    )
                    fc_pt = mod_pt.simulate_championship_dynamic(sdf, upto_round=r, n_sims=n_sims, rng=mc_seed)

                wdc_sc = _score_with_hits(fc_pt.wdc_table, true_d_names, true_d_pts, true_d_ranks, id_col="Driver")
                wdc_sc.update({"estimand": "wdc", "model": m_name, "year": yr, "round_r": r, "regime": regime})
                posttest_rows.append(wdc_sc)

                wcc_sc = _score_with_hits(
                    fc_pt.wcc_table, true_c_names, true_c_pts, true_c_ranks, id_col="constructor_lineage_id"
                )
                wcc_sc.update({"estimand": "wcc", "model": m_name, "year": yr, "round_r": r, "regime": regime})
                posttest_rows.append(wcc_sc)

                if yr == 2026 and r == 0 and m_name in ("static", "dynamic_rho0.80"):
                    wcc_act_map = {c: int(rk) for c, rk in zip(true_c_names, true_c_ranks)}
                    wcc_pts_map = {c: float(pt) for c, pt in zip(true_c_names, true_c_pts)}
                    wdc_act_map = {d: int(rk) for d, rk in zip(true_d_names, true_d_ranks)}
                    wdc_pts_map = {d: float(pt) for d, pt in zip(true_d_names, true_d_pts)}

                    wt = fc_pt.wcc_table.copy()
                    wt["pred_rank"] = np.arange(1, len(wt) + 1)
                    wt["actual_rank"] = wt["constructor_lineage_id"].map(wcc_act_map)
                    wt["actual_points"] = wt["constructor_lineage_id"].map(wcc_pts_map)
                    wt["pos_err"] = (wt["pred_rank"] - wt["actual_rank"]).abs()

                    dt = fc_pt.wdc_table.copy()
                    dt["pred_rank"] = np.arange(1, len(dt) + 1)
                    dt["actual_rank"] = dt["Driver"].map(wdc_act_map)
                    dt["actual_points"] = dt["Driver"].map(wdc_pts_map)
                    dt["pos_err"] = (dt["pred_rank"] - dt["actual_rank"]).abs()

                    tables_2026_r0_post[m_name] = {
                        "wcc": wt[
                            [
                                "pred_rank",
                                "actual_rank",
                                "pos_err",
                                "constructor_lineage_id",
                                "expected_final_points",
                                "expected_final_rank",
                                "actual_points",
                                "p_champion",
                                "p_top3",
                            ]
                        ].to_dict(orient="records"),
                        "wdc": dt[
                            [
                                "pred_rank",
                                "actual_rank",
                                "pos_err",
                                "Driver",
                                "constructor_lineage_id",
                                "expected_final_points",
                                "expected_final_rank",
                                "actual_points",
                                "p_champion",
                                "p_top3",
                            ]
                        ].to_dict(orient="records"),
                    }

        print(
            f"  [{yr}] Done ({R_total} pre-test checkpoints + R0..R{max_rolling_round} post-test) "
            + ", ".join(f"{s['name']}:rw={eb_sigma_rw_log[s['name']][str(yr)]:.2f}" for s in MODEL_SPECS),
            flush=True,
        )

    pre_df = pd.DataFrame(pretest_rows)
    post_df = pd.DataFrame(posttest_rows)

    # Sanity check static vs saved preseason_testing_benchmark.json for lr_only_causal R0+
    ref_path = PATHS.root / "artifacts" / "preseason_testing_benchmark.json"
    static_repro_check: dict[str, Any] = {"checked": False}
    if ref_path.exists():
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        ref_eval = {
            r["estimand"]: r
            for r in ref.get("r0_eval_2023_2025", [])
            if r.get("mode") == "lr_only_causal"
        }
        ref_26 = {
            r["estimand"]: r
            for r in ref.get("r0_2026", [])
            if r.get("mode") == "lr_only_causal"
        }
        cur_eval = (
            post_df[(post_df["model"] == "static") & (post_df["round_r"] == 0) & (post_df["year"].isin(EVAL_YEARS))]
            .groupby("estimand")[["pos_error_sum", "spearman_rho", "points_mae", "brier_champion"]]
            .mean()
        )
        cur_26 = (
            post_df[(post_df["model"] == "static") & (post_df["round_r"] == 0) & (post_df["year"] == 2026)]
            .groupby("estimand")[["pos_error_sum", "spearman_rho", "points_mae", "brier_champion"]]
            .mean()
        )
        diffs: dict[str, float] = {}
        for est in ("wdc", "wcc"):
            if est in ref_eval and est in cur_eval.index:
                for col in ("pos_error_sum", "spearman_rho", "points_mae", "brier_champion"):
                    diffs[f"eval_{est}_{col}"] = abs(float(cur_eval.loc[est, col]) - float(ref_eval[est][col]))
            if est in ref_26 and est in cur_26.index:
                for col in ("pos_error_sum", "spearman_rho", "points_mae", "brier_champion"):
                    diffs[f"2026_{est}_{col}"] = abs(float(cur_26.loc[est, col]) - float(ref_26[est][col]))
        static_repro_check = {
            "checked": True,
            "max_abs_diff": max(diffs.values()) if diffs else None,
            "diffs": diffs,
        }
        print(f"  Static reproducibility check vs preseason_testing_benchmark.json: max_abs_diff={static_repro_check['max_abs_diff']}", flush=True)

    pre_eval = (
        pre_df[pre_df["year"].isin(EVAL_YEARS)]
        .groupby(["estimand", "model"], as_index=False)[MET_COLS]
        .mean()
        .to_dict(orient="records")
    )
    pre_2026 = (
        pre_df[pre_df["year"] == 2026]
        .groupby(["estimand", "model"], as_index=False)[MET_COLS]
        .mean()
        .to_dict(orient="records")
    )
    pre_r0_eval = (
        pre_df[(pre_df["year"].isin(EVAL_YEARS)) & (pre_df["round_r"] == 0)]
        .groupby(["estimand", "model"], as_index=False)[MET_COLS]
        .mean()
        .to_dict(orient="records")
    )
    pre_r0_2026 = (
        pre_df[(pre_df["year"] == 2026) & (pre_df["round_r"] == 0)]
        .groupby(["estimand", "model"], as_index=False)[MET_COLS]
        .mean()
        .to_dict(orient="records")
    )
    pre_per_year = (
        pre_df.groupby(["estimand", "year", "model"], as_index=False)[MET_COLS]
        .mean()
        .to_dict(orient="records")
    )

    post_r0_eval = (
        post_df[(post_df["year"].isin(EVAL_YEARS)) & (post_df["round_r"] == 0)]
        .groupby(["estimand", "model"], as_index=False)[MET_COLS]
        .mean()
        .to_dict(orient="records")
    )
    post_r0_2026 = (
        post_df[(post_df["year"] == 2026) & (post_df["round_r"] == 0)]
        .groupby(["estimand", "model"], as_index=False)[MET_COLS]
        .mean()
        .to_dict(orient="records")
    )
    post_r0_r5_eval = (
        post_df[post_df["year"].isin(EVAL_YEARS)]
        .groupby(["estimand", "model"], as_index=False)[MET_COLS]
        .mean()
        .to_dict(orient="records")
    )
    post_r0_r5_2026 = (
        post_df[post_df["year"] == 2026]
        .groupby(["estimand", "model"], as_index=False)[MET_COLS]
        .mean()
        .to_dict(orient="records")
    )
    post_rolling_eval = (
        post_df[post_df["year"].isin(EVAL_YEARS)]
        .groupby(["estimand", "round_r", "model"], as_index=False)[MET_COLS]
        .mean()
        .to_dict(orient="records")
    )
    post_rolling_2026 = (
        post_df[post_df["year"] == 2026]
        .groupby(["estimand", "round_r", "model"], as_index=False)[MET_COLS]
        .mean()
        .to_dict(orient="records")
    )

    wilc_mets = ["pos_error_sum", "spearman_rho", "brier_champion", "logloss_champion", "brier_top3", "points_mae"]
    wilcoxon_pre = {
        "eval_2023_2025": {
            est: _paired_wilcoxon(pre_df[pre_df["year"].isin(EVAL_YEARS)], "dynamic_rho0.80", "static", est, wilc_mets)
            for est in ("wdc", "wcc")
        },
        "stress_2026": {
            est: _paired_wilcoxon(pre_df[pre_df["year"] == 2026], "dynamic_rho0.80", "static", est, wilc_mets)
            for est in ("wdc", "wcc")
        },
    }
    wilcoxon_post_r0_r5 = {
        "eval_2023_2025": {
            est: _paired_wilcoxon(post_df[post_df["year"].isin(EVAL_YEARS)], "dynamic_rho0.80", "static", est, wilc_mets)
            for est in ("wdc", "wcc")
        },
        "stress_2026": {
            est: _paired_wilcoxon(post_df[post_df["year"] == 2026], "dynamic_rho0.80", "static", est, wilc_mets)
            for est in ("wdc", "wcc")
        },
    }

    payload = {
        "meta": {
            "n_sims": int(n_sims),
            "max_rolling_round": int(max_rolling_round),
            "seed": int(seed),
            "eval_years": list(EVAL_YEARS),
            "stress_years": list(STRESS_YEARS),
            "n_eval_checkpoints": int(len(pre_df[(pre_df["year"].isin(EVAL_YEARS)) & (pre_df["estimand"] == "wdc") & (pre_df["model"] == "static")])),
            "n_stress_checkpoints": int(len(pre_df[(pre_df["year"] == 2026) & (pre_df["estimand"] == "wdc") & (pre_df["model"] == "static")])),
            "model_specs": MODEL_SPECS,
            "eb_sigma_rw": eb_sigma_rw_log,
            "static_repro_check": static_repro_check,
            "elapsed_s": round(time.time() - t0, 2),
        },
        "pretest_all_rounds_eval_2023_2025": pre_eval,
        "pretest_all_rounds_2026": pre_2026,
        "pretest_r0_eval_2023_2025": pre_r0_eval,
        "pretest_r0_2026": pre_r0_2026,
        "pretest_per_year": pre_per_year,
        "posttest_r0_eval_2023_2025": post_r0_eval,
        "posttest_r0_2026": post_r0_2026,
        "posttest_r0_r5_mean_eval_2023_2025": post_r0_r5_eval,
        "posttest_r0_r5_mean_2026": post_r0_r5_2026,
        "posttest_rolling_eval_2023_2025": post_rolling_eval,
        "posttest_rolling_2026": post_rolling_2026,
        "paired_wilcoxon_pretest": wilcoxon_pre,
        "paired_wilcoxon_posttest_r0_r5": wilcoxon_post_r0_r5,
        "diagnostics": diagnostics,
        "driver_season_trajectories_dynamic_rho0.80": driver_season_trajectories,
        "tables_2026_r0_post": tables_2026_r0_post,
    }

    out_path = PATHS.root / "artifacts" / "dynamic_driver_form_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_clean_for_json(payload), indent=2), encoding="utf-8")
    print(f"\nSaved benchmark -> {out_path} ({payload['meta']['elapsed_s']}s)", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal benchmark for Dynamic Seasonal Driver Form (AR(1))")
    parser.add_argument("--n-sims", type=int, default=2000)
    parser.add_argument("--max-round", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_benchmark(n_sims=int(args.n_sims), max_rolling_round=int(args.max_round), seed=int(args.seed))


if __name__ == "__main__":
    main()
