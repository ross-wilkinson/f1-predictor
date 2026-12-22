"""Strictly causal benchmark for Hypotheses A & B on the full 115-GP (2022-2026) dataset.

Hypothesis A — Experience-Dependent Dynamic Driver Form (Bell 2016 [S15] vs. van Kesteren 2023 [S13]):
    - ``experience_decay``: assigns transition variance strictly from causal completed prior-season
      starts (``year < s_k``) inside training data — zero 2026 or driver-specific tuning:
        * Established veteran (``n_prior_starts >= 35``): ``rho_d_vet=0.96, sigma_d_off_vet=0.10``
        * Developing driver (``n_prior_starts < 35``): ``rho_d_rookie=0.70, sigma_d_off_rookie=0.35``
    - ``eb_uniform``: pure Empirical-Bayes Laplace LML selection of uniform ``sigma_d_off``
      over ``{0.05, 0.10, 0.15, 0.20, 0.25, 0.35}`` strictly on ``train_year < test_year``.

Hypothesis B — Zero-Rulebook-Flag Unstandardized Raw Testing Spread (``raw_lr_pct`` vs. ``z_lr``):
    - Compares current per-season z-scored ``z_lr`` (discards gap size in % lap time) against
      unstandardized fuel-corrected Bahrain testing ``raw_lr_pct = -(lr - median(lr))``
      (preserves wide vs. tight field spreads organically with zero rulebook-age flag).

Evaluates strictly causally on 2023-2025 (Primary Eval) and 2026 (Stress Test):
  - Pre-Testing Championships (R0..Final, all rounds): static vs eb_uniform vs experience_decay
  - Post-Testing R0+ (lr_only_causal, constructor + within-team driver testing, rolling R0..R5):
      * static + z_lr            (Current Live Baseline)
      * static + raw_lr_pct      (Hypothesis B in isolation)
      * experience_decay + z_lr  (Hypothesis A in isolation)
      * experience_decay + raw_lr_pct (A + B combined)
      * eb_uniform + raw_lr_pct

Outputs: artifacts/exp_driver_raw_test_benchmark.json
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
    build_ytd_ledger,
    rank_with_countback,
)
from f1_predictor.models.dynamic_pl import (  # noqa: E402
    DEFAULT_SIGMA_D_OFF_GRID,
    DynamicReversePLModel,
    _safe_cholesky,
    load_pre_2022_driver_starts,
)
from scripts.benchmark_dynamic_driver_form import (  # noqa: E402
    _compute_r0_prior_and_post,
    _snapshot_from_gaussian,
    _snapshot_from_model,
    simulate_championship_r0_post_testing_ddf,
)
from scripts.benchmark_preseason_testing import (  # noqa: E402
    _clean_for_json,
    _resolve_r1_driver_testing_observations,
    _score_with_hits,
    build_constructor_testing_matrix,
    build_driver_testing_matrix,
    fit_causal_driver_testing_map,
    fit_causal_testing_prior_map,
)

EVAL_YEARS: tuple[int, ...] = (2023, 2024, 2025)
STRESS_YEARS: tuple[int, ...] = (2026,)

PRETEST_SPECS: list[dict[str, Any]] = [
    {
        "name": "static",
        "dynamic_driver_form": False,
        "driver_experience_mode": "uniform",
        "eb_sigma_d_off": False,
    },
    {
        "name": "eb_uniform",
        "dynamic_driver_form": True,
        "driver_experience_mode": "uniform",
        "eb_sigma_d_off": True,
        "rho_d_off": 0.80,
        "sigma_d_off": 0.35,
    },
    {
        "name": "experience_decay",
        "dynamic_driver_form": True,
        "driver_experience_mode": "experience_decay",
        "eb_sigma_d_off": False,
        "rho_d_vet": 0.96,
        "sigma_d_off_vet": 0.10,
        "rho_d_rookie": 0.70,
        "sigma_d_off_rookie": 0.35,
        "veteran_min_starts": 35,
    },
]

POSTTEST_SPECS: list[dict[str, Any]] = [
    {"name": "static + z_lr", "driver_model": "static", "testing_feature": "z_lr"},
    {"name": "static + raw_lr_pct", "driver_model": "static", "testing_feature": "raw_lr_pct"},
    {"name": "experience_decay + z_lr", "driver_model": "experience_decay", "testing_feature": "z_lr"},
    {"name": "experience_decay + raw_lr_pct", "driver_model": "experience_decay", "testing_feature": "raw_lr_pct"},
    {"name": "eb_uniform + raw_lr_pct", "driver_model": "eb_uniform", "testing_feature": "raw_lr_pct"},
]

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

WILC_METS: list[str] = [
    "pos_error_sum",
    "spearman_rho",
    "brier_champion",
    "logloss_champion",
    "brier_top3",
    "points_mae",
]

KEY_DRIVERS: tuple[str, ...] = ("ANT", "ALO", "RUS", "VER")


def compute_raw_testing_spread_stats(con_test_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize unstandardized Bahrain testing fuel-corrected long-run pace spread by year."""
    out: dict[str, Any] = {}
    for yr, grp in con_test_df.groupby("year"):
        lr = pd.to_numeric(grp["test_long_run_pace_pct_delta"], errors="coerce").dropna().to_numpy(dtype=np.float64)
        bl = pd.to_numeric(grp["test_best_lap_pct_delta"], errors="coerce").dropna().to_numpy(dtype=np.float64)
        out[str(int(yr))] = {
            "n_teams": int(len(grp)),
            "n_lr": int(len(lr)),
            "mean_lr_pct": float(np.mean(lr)) if len(lr) else None,
            "median_lr_pct": float(np.median(lr)) if len(lr) else None,
            "std_lr_pct_ddof0": float(np.std(lr, ddof=0)) if len(lr) else None,
            "std_lr_pct_ddof1": float(np.std(lr, ddof=1)) if len(lr) > 1 else None,
            "iqr_lr_pct": float(np.percentile(lr, 75) - np.percentile(lr, 25)) if len(lr) else None,
            "min_lr_pct": float(np.min(lr)) if len(lr) else None,
            "max_lr_pct": float(np.max(lr)) if len(lr) else None,
            "range_lr_pct": float(np.max(lr) - np.min(lr)) if len(lr) else None,
            "std_bl_pct_ddof0": float(np.std(bl, ddof=0)) if len(bl) else None,
        }
    return out


def build_raw_lr_testing_matrix(con_test_df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Build unstandardized field-median-relative testing long-run pace matrix (higher = faster)."""
    sub = con_test_df[con_test_df["year"].astype(int) == int(year)].copy().reset_index(drop=True)
    if len(sub) == 0:
        return pd.DataFrame()
    lr = pd.to_numeric(sub["test_long_run_pace_pct_delta"], errors="coerce").to_numpy(dtype=np.float64)
    has_lr = np.isfinite(lr)
    raw_lr = np.zeros(len(sub), dtype=np.float64)
    if np.any(has_lr):
        med = float(np.median(lr[has_lr]))
        raw_lr[has_lr] = -(lr[has_lr] - med)
    return pd.DataFrame(
        {
            "year": int(year),
            "constructor_lineage_id": sub["constructor_lineage_id"].astype(str),
            "raw_lr_pct": raw_lr,
            "has_long_run": has_lr,
        }
    )


def fit_causal_raw_lr_testing_prior_map(
    work_df: pd.DataFrame,
    con_test_df: pd.DataFrame,
    test_year: int,
    *,
    ridge_penalty: float = 5.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit causal unstandardized ``raw_lr_pct`` -> constructor alpha map strictly on ``year < test_year``."""
    prior_years = sorted(int(y) for y in work_df["year"].unique() if int(y) < int(test_year))
    test_years_avail = sorted(int(y) for y in con_test_df["year"].unique() if int(y) < int(test_year))
    shared_years = sorted(set(prior_years) & set(test_years_avail))

    x_rows: list[float] = []
    y_rows: list[float] = []

    for yr in shared_years:
        sdf_y = work_df[work_df["year"] == yr].copy()
        m_y = DynamicReversePLModel(
            likelihood="reverse_pl",
            backend="laplace",
            eb_sigma_rw=False,
            sigma_rw=0.14,
            random_state=seed + yr,
        ).fit(sdf_y, target_col="race_position")

        rmat = build_raw_lr_testing_matrix(con_test_df, yr)
        vals = []
        raw_pairs = []
        for _, row in rmat.iterrows():
            lin = str(row["constructor_lineage_id"])
            if lin in m_y.alpha_last_hat_ and bool(row["has_long_run"]):
                raw_pairs.append((float(row["raw_lr_pct"]), float(m_y.alpha_last_hat_[lin])))
                vals.append(float(m_y.alpha_last_hat_[lin]))
        if len(raw_pairs) < 3:
            continue
        mu_a = float(np.mean(vals))
        for x_val, a_val in raw_pairs:
            x_rows.append(x_val)
            y_rows.append(a_val - mu_a)

    if len(y_rows) < 5:
        return {
            "n_train": int(len(y_rows)),
            "train_years": shared_years,
            "lr_slope": 0.6,
            "lr_tau": 1.0,
            "pearson_r": None,
        }

    x = np.asarray(x_rows, dtype=np.float64)
    y = np.asarray(y_rows, dtype=np.float64)
    denom = float(np.dot(x, x) + float(ridge_penalty))
    slope = float(np.clip(np.dot(x, y) / denom, 0.0, 2.0))
    resid = y - slope * x
    tau_raw = float(np.std(resid, ddof=1))
    tau = float(np.clip(tau_raw, 0.35, 2.00))
    pearson_r = float(np.corrcoef(x, y)[0, 1]) if (np.std(x) > 1e-12 and np.std(y) > 1e-12) else None

    return {
        "n_train": int(len(y)),
        "train_years": shared_years,
        "ridge_penalty": float(ridge_penalty),
        "lr_slope": slope,
        "lr_tau": tau,
        "lr_tau_raw": tau_raw,
        "pearson_r": pearson_r,
    }


def _resolve_testing_obs_generic(
    constructors: list[str],
    tmat_yr: pd.DataFrame,
    prior_map: dict[str, Any],
    feature_col: str,
) -> tuple[dict[str, float], dict[str, float]]:
    slope = float(prior_map["lr_slope"])
    tau = float(prior_map["lr_tau"])
    if len(tmat_yr) == 0 or slope <= 0.0 or tau <= 0.0:
        return {}, {}
    t_idx = tmat_yr.set_index("constructor_lineage_id")
    y_out: dict[str, float] = {}
    tau_out: dict[str, float] = {}
    for lin in constructors:
        if lin in t_idx.index and bool(t_idx.loc[lin, "has_long_run"]):
            y_out[lin] = slope * float(t_idx.loc[lin, feature_col])
            tau_out[lin] = tau
    return y_out, tau_out


def _make_model(
    spec: dict[str, Any],
    *,
    sigma_rw: float | None = None,
    sigma_d_off_override: float | None = None,
    eb_sigma_rw: bool = False,
    prior_career_starts: dict[str, int] | None = None,
    random_state: int = 42,
) -> DynamicReversePLModel:
    use_eb_d_off = bool(spec.get("eb_sigma_d_off", False)) and sigma_d_off_override is None
    sig_d_off = float(
        sigma_d_off_override
        if sigma_d_off_override is not None
        else spec.get("sigma_d_off", 0.35)
    )
    use_prior_starts = (
        prior_career_starts
        if spec.get("driver_experience_mode", "uniform") == "experience_decay"
        else None
    )
    return DynamicReversePLModel(
        likelihood="reverse_pl",
        backend="laplace",
        sigma_rw=0.14 if sigma_rw is None else float(sigma_rw),
        eb_sigma_rw=eb_sigma_rw,
        dynamic_driver_form=bool(spec["dynamic_driver_form"]),
        driver_experience_mode=spec.get("driver_experience_mode", "uniform"),
        rho_d_off=float(spec.get("rho_d_off", 0.80)),
        sigma_d_off=sig_d_off,
        rho_d_vet=float(spec.get("rho_d_vet", 0.96)),
        sigma_d_off_vet=float(spec.get("sigma_d_off_vet", 0.10)),
        rho_d_rookie=float(spec.get("rho_d_rookie", 0.70)),
        sigma_d_off_rookie=float(spec.get("sigma_d_off_rookie", 0.35)),
        veteran_min_starts=int(spec.get("veteran_min_starts", 35)),
        prior_career_starts=use_prior_starts,
        eb_sigma_d_off=use_eb_d_off,
        sigma_d_off_grid=DEFAULT_SIGMA_D_OFF_GRID,
        random_state=random_state,
    )


def _fit_laplace_with_r1_testing_prior_spec(
    train_df: pd.DataFrame,
    test_year: int,
    spec: dict[str, Any],
    *,
    sigma_rw: float,
    sigma_d_off_override: float | None,
    y_test: dict[str, float],
    tau_test: dict[str, float],
    drv_diff_test: dict[tuple[str, str], float] | None = None,
    drv_diff_tau: dict[tuple[str, str], float] | None = None,
    prior_career_starts: dict[str, int] | None = None,
    random_state: int = 42,
) -> DynamicReversePLModel:
    """Exact joint Laplace posterior combining history + realized rounds 1..r + R1 testing likelihoods."""
    mod = _make_model(
        spec,
        sigma_rw=sigma_rw,
        sigma_d_off_override=sigma_d_off_override,
        eb_sigma_rw=False,
        prior_career_starts=prior_career_starts,
        random_state=random_state,
    )
    # Lock eb_sigma_d_off off during online rounds since sigma_d_off was selected strictly pre-season
    mod.eb_sigma_d_off = False
    prob = mod._build_problem(train_df, target_col="race_position")
    if prob.get("empty", False):
        mod._init_empty_fit()
        return mod

    use_sig_d_off = float(
        sigma_d_off_override if sigma_d_off_override is not None else mod.sigma_d_off
    )
    Q_prior, _ = mod._build_prior_precision(prob, sigma_rw, sigma_d_off=use_sig_d_off)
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
        if mod.dynamic_driver_form:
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

    m_prior = mod._build_prior_mean(prob)
    if np.any(m_prior != 0.0):
        # Absorb non-zero prior mean into linear term before adding Q_obs so y_test stays unshifted
        b_vec = b_vec + (Q_prior @ m_prior)

    if rows_e:
        Q_obs = coo_matrix((vals_e, (rows_e, cols_e)), shape=(P, P), dtype=np.float64).tocsc()
        Q_prior = (Q_prior + Q_obs).tocsc()

    base_obj = mod._make_obj_and_grad(prob, Q_prior, use_prior_mean=False)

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
    mod.d_starts_by_year_ = prob["d_starts_by_year"]
    mod.d_prior_starts_before_year_ = prob["d_prior_starts_before_year"]
    mod.node_meta_ = prob["node_meta"]
    mod.edges_ = prob["edges"]
    mod.race_keys_ = prob["race_keys"]
    mod.n_alpha_ = prob["n_alpha"]
    mod.n_d_ = prob["n_d"]
    mod.n_beta_ = prob["n_beta"]
    mod.n_params_ = P
    mod.use_stage1_ = False
    mod.n_train_races_ = prob["T"]
    mod.min_year_ = int(prob["min_year"])
    mod.reference_year_, mod.reference_round_ = mod.race_keys_[-1]
    mod.effective_sigma_rw_ = float(sigma_rw)
    mod.effective_sigma_off_ = float(mod.sigma_off)
    mod.effective_sigma_d_ = float(mod.sigma_d)
    mod.effective_sigma_d_off_ = use_sig_d_off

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
    if mod.dynamic_driver_form and mod.d_node_meta_:
        mod.delta_season_hat_ = {
            (drv, yr): float(mod.psi_hat_[mod.n_alpha_ + idx])
            for idx, (drv, yr) in enumerate(mod.d_node_meta_)
        }
    else:
        mod.delta_season_hat_ = {}
    mod.fitted_ = True
    return mod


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


def _extract_key_driver_rows(
    wdc_table: pd.DataFrame,
    true_d_names: list[str],
    true_d_ranks: np.ndarray,
    true_d_pts: np.ndarray,
) -> dict[str, Any]:
    act_rk = {d: int(r) for d, r in zip(true_d_names, true_d_ranks)}
    act_pt = {d: float(p) for d, p in zip(true_d_names, true_d_pts)}
    wt = wdc_table.copy().reset_index(drop=True)
    wt["pred_rank"] = np.arange(1, len(wt) + 1)
    rows: dict[str, Any] = {}
    for drv in KEY_DRIVERS:
        m = wt[wt["Driver"] == drv]
        if len(m) == 0:
            continue
        r = m.iloc[0]
        rows[drv] = {
            "pred_rank": int(r["pred_rank"]),
            "actual_rank": act_rk.get(drv),
            "expected_final_rank": float(r["expected_final_rank"]),
            "expected_final_points": float(r["expected_final_points"]),
            "actual_points": act_pt.get(drv),
            "p_champion": float(r["p_champion"]),
            "p_top3": float(r["p_top3"]),
        }
    return rows


def run_benchmark(*, n_sims: int = 2000, max_rolling_round: int = 5, seed: int = 42) -> dict[str, Any]:
    t0 = time.time()
    dataset = pd.read_parquet(PATHS.processed_dir / "f1_weekend_dataset.parquet")
    testing_df = pd.read_parquet(PATHS.processed_dir / "preseason_testing_features.parquet")

    work = compute_hierarchical_features(dataset)
    work["year"] = pd.to_numeric(work["year"], errors="coerce").astype(int)
    work["round_num"] = ensure_round_num_column(work).astype(int)
    con_test = testing_df[testing_df["level"] == "constructor"].copy()
    drv_test = testing_df[testing_df["level"] == "driver"].copy()

    raw_spread_by_year = compute_raw_testing_spread_stats(con_test)
    print("Raw testing fuel-corrected long-run pace spread by year:")
    for yr_k, st in raw_spread_by_year.items():
        print(
            f"  {yr_k}: n={st['n_lr']}, std={st['std_lr_pct_ddof0']:.4f}% "
            f"(IQR={st['iqr_lr_pct']:.4f}%, range=[{st['min_lr_pct']:+.4f}%, {st['max_lr_pct']:+.4f}%])"
        )

    pretest_rows: list[dict[str, Any]] = []
    posttest_rows: list[dict[str, Any]] = []
    hyperparam_log: dict[str, dict[str, Any]] = {sp["name"]: {} for sp in PRETEST_SPECS}
    eb_d_off_lml_curves: dict[str, list[dict[str, float]]] = {}
    testing_map_log: dict[str, dict[str, Any]] = {}
    experience_audit_by_year: dict[str, Any] = {}
    diagnostics_2026: dict[str, dict[str, Any]] = {}
    key_driver_rows_2026_r0_post: dict[str, dict[str, Any]] = {}
    tables_2026_r0_post: dict[str, Any] = {}

    spec_by_name = {sp["name"]: sp for sp in PRETEST_SPECS}
    pre_2022_starts = load_pre_2022_driver_starts()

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

        # Causal testing maps (strictly train_year < yr)
        z_prior_map = fit_causal_testing_prior_map(work, con_test, yr, seed=seed)
        raw_prior_map = fit_causal_raw_lr_testing_prior_map(work, con_test, yr, seed=seed)
        drv_prior_map = fit_causal_driver_testing_map(work, drv_test, yr, seed=seed)

        z_mat_yr = build_constructor_testing_matrix(con_test, yr)
        raw_mat_yr = build_raw_lr_testing_matrix(con_test, yr)
        dmat_yr = build_driver_testing_matrix(drv_test, yr)
        drv_diff_test_yr, drv_diff_tau_yr = _resolve_r1_driver_testing_observations(
            dmat_yr, drv_prior_map, active_lineups=r0_ledger.active_lineup
        )

        y_z, tau_z = _resolve_testing_obs_generic(true_c_names, z_mat_yr, z_prior_map, "z_lr")
        y_raw, tau_raw = _resolve_testing_obs_generic(true_c_names, raw_mat_yr, raw_prior_map, "raw_lr_pct")

        testing_map_log[str(yr)] = {
            "z_lr": {
                "n_train": z_prior_map["n_train"],
                "slope": z_prior_map["lr_slope"],
                "tau": z_prior_map["lr_tau"],
                "y_test_std": float(np.std(list(y_z.values()), ddof=0)) if y_z else None,
                "y_test_min": float(np.min(list(y_z.values()))) if y_z else None,
                "y_test_max": float(np.max(list(y_z.values()))) if y_z else None,
            },
            "raw_lr_pct": {
                "n_train": raw_prior_map["n_train"],
                "slope": raw_prior_map["lr_slope"],
                "tau": raw_prior_map["lr_tau"],
                "lr_tau_raw": raw_prior_map.get("lr_tau_raw"),
                "pearson_r": raw_prior_map.get("pearson_r"),
                "y_test_std": float(np.std(list(y_raw.values()), ddof=0)) if y_raw else None,
                "y_test_min": float(np.min(list(y_raw.values()))) if y_raw else None,
                "y_test_max": float(np.max(list(y_raw.values()))) if y_raw else None,
                "y_test_by_team": {k: round(v, 4) for k, v in sorted(y_raw.items(), key=lambda kv: -kv[1])},
            },
            "driver_within_team": {
                "n_train_pairs": drv_prior_map["n_train_pairs"],
                "drv_lr_slope": drv_prior_map["drv_lr_slope"],
                "drv_lr_tau": drv_prior_map["drv_lr_tau"],
            },
        }

        # Audit causal experience tiers entering year `yr` (pre-2022 + causal 2022..yr-1)
        in_ds_prior: dict[str, int] = prior_df.groupby("Driver").size().to_dict()
        total_prior_starts = {
            d: int(pre_2022_starts.get(d, 0)) + int(in_ds_prior.get(d, 0))
            for d in true_d_names
        }
        dev_drivers = sorted(
            f"{d}({total_prior_starts[d]})"
            for d in true_d_names
            if 0 < total_prior_starts[d] < 35
        )
        rookie_drivers = sorted(
            d for d in true_d_names
            if int(in_ds_prior.get(d, 0)) == 0 and int(pre_2022_starts.get(d, 0)) == 0
        )
        vet_drivers = sorted(d for d in true_d_names if total_prior_starts[d] >= 35)
        experience_audit_by_year[str(yr)] = {
            "n_veterans_ge_35": len(vet_drivers),
            "n_developing_1_to_34": len(dev_drivers),
            "n_debutants_0": len(rookie_drivers),
            "developing_drivers": dev_drivers,
            "debutants": rookie_drivers,
        }

        if yr == 2026:
            sdf25 = work[work["year"] == 2025].copy()
            fin25 = build_ytd_ledger(sdf25, upto_round=int(sdf25["round_num"].max()))
            c25_active = list(fin25.constructors)
            d25_active = [d for c in c25_active for d in fin25.active_lineup.get(c, [])]

        # Fit seed model for each Pre-Testing driver model spec
        seed_models: dict[str, DynamicReversePLModel] = {}
        seed_rw: dict[str, float] = {}
        seed_d_off: dict[str, float] = {}

        for sp in PRETEST_SPECS:
            m_name = sp["name"]
            m_seed = _make_model(
                sp,
                eb_sigma_rw=True,
                prior_career_starts=pre_2022_starts,
                random_state=seed + yr,
            ).fit(prior_df, target_col="race_position")
            seed_models[m_name] = m_seed
            seed_rw[m_name] = float(m_seed.effective_sigma_rw_)
            seed_d_off[m_name] = float(m_seed.effective_sigma_d_off_)
            hyperparam_log[m_name][str(yr)] = {
                "sigma_rw": seed_rw[m_name],
                "sigma_d_off": seed_d_off[m_name],
                "has_driver_off_season": bool(m_seed.diagnostics_.get("has_driver_off_season", False)),
            }
            if m_name == "eb_uniform" and m_seed.eb_d_off_history_:
                # Best LML per sigma_d_off across sigma_rw grid
                best_per_d: dict[float, dict[str, float]] = {}
                for row_h in m_seed.eb_d_off_history_:
                    sd_k = float(row_h["sigma_d_off"])
                    if sd_k not in best_per_d or row_h["lml_penalized"] > best_per_d[sd_k]["lml_penalized"]:
                        best_per_d[sd_k] = row_h
                eb_d_off_lml_curves[str(yr)] = [best_per_d[k] for k in sorted(best_per_d)]

            # 1. Pre-Testing rolling checkpoints R0..R_total-1
            for r in range(0, R_total):
                if r == 0:
                    mod_r = m_seed
                else:
                    in_yr_r = sdf[sdf["round_num"] <= r]
                    train_r = pd.concat([prior_df, in_yr_r], ignore_index=True)
                    mod_r = _make_model(
                        sp,
                        sigma_rw=seed_rw[m_name],
                        sigma_d_off_override=seed_d_off[m_name],
                        eb_sigma_rw=False,
                        prior_career_starts=pre_2022_starts,
                        random_state=seed + yr * 100 + r,
                    ).fit(train_r, target_col="race_position")

                if yr == 2026 and r == 0:
                    diagnostics_2026.setdefault(m_name, {})["2025_End"] = _snapshot_from_model(
                        m_seed, c25_active, d25_active, "2025_End"
                    )
                    kf_pre = _compute_r0_prior_and_post(
                        m_seed, sdf, y_test={}, tau_test={}
                    )
                    diagnostics_2026[m_name]["2026_R0"] = _snapshot_from_gaussian(
                        kf_pre["mu_pre"], kf_pre["Sigma_pre"], kf_pre["all_constructors"], kf_pre["sim_drivers"], "2026_R0"
                    )
                if yr == 2026 and r in (1, 12):
                    led_r = build_ytd_ledger(sdf, upto_round=r)
                    d_act_r = [d for c in led_r.constructors for d in led_r.active_lineup.get(c, [])]
                    diagnostics_2026[m_name][f"2026_R{r}"] = _snapshot_from_model(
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

            if yr == 2026:
                train_23 = pd.concat([prior_df, sdf], ignore_index=True)
                mod_23 = _make_model(
                    sp,
                    sigma_rw=seed_rw[m_name],
                    sigma_d_off_override=seed_d_off[m_name],
                    eb_sigma_rw=False,
                    prior_career_starts=pre_2022_starts,
                    random_state=seed + yr * 100 + R_total,
                ).fit(train_23, target_col="race_position")
                d_act_23 = [d for c in fin.constructors for d in fin.active_lineup.get(c, [])]
                diagnostics_2026[m_name][f"2026_R{R_total}"] = _snapshot_from_model(
                    mod_23, list(fin.constructors), d_act_23, f"2026_R{R_total}"
                )

        # 2. Post-Testing R0+ (rolling R0..R5) across all 5 combinations
        for pspec in POSTTEST_SPECS:
            p_name = pspec["name"]
            dm_name = pspec["driver_model"]
            t_feat = pspec["testing_feature"]
            m_seed = seed_models[dm_name]
            d_sp = spec_by_name[dm_name]
            y_t, tau_t = (y_z, tau_z) if t_feat == "z_lr" else (y_raw, tau_raw)

            if yr == 2026:
                kf_pt = _compute_r0_prior_and_post(
                    m_seed,
                    sdf,
                    y_test=y_t,
                    tau_test=tau_t,
                    drv_diff_test=drv_diff_test_yr,
                    drv_diff_tau=drv_diff_tau_yr,
                )
                diagnostics_2026.setdefault(p_name, {})["2026_R0+"] = _snapshot_from_gaussian(
                    kf_pt["mu_post"], kf_pt["Sigma_post"], kf_pt["all_constructors"], kf_pt["sim_drivers"], "2026_R0+"
                )

            for r in range(0, min(max_rolling_round, R_total - 1) + 1):
                mc_seed = seed + yr * 1000 + r * 10
                if r == 0:
                    fc_pt = simulate_championship_r0_post_testing_ddf(
                        m_seed,
                        sdf,
                        y_test=y_t,
                        tau_test=tau_t,
                        drv_diff_test=drv_diff_test_yr,
                        drv_diff_tau=drv_diff_tau_yr,
                        n_sims=n_sims,
                        seed=mc_seed,
                    )
                else:
                    in_yr_r = sdf[sdf["round_num"] <= r]
                    train_r = pd.concat([prior_df, in_yr_r], ignore_index=True)
                    mod_pt = _fit_laplace_with_r1_testing_prior_spec(
                        train_r,
                        yr,
                        d_sp,
                        sigma_rw=seed_rw[dm_name],
                        sigma_d_off_override=seed_d_off[dm_name],
                        y_test=y_t,
                        tau_test=tau_t,
                        drv_diff_test=drv_diff_test_yr,
                        drv_diff_tau=drv_diff_tau_yr,
                        prior_career_starts=pre_2022_starts,
                        random_state=seed + yr * 100 + r,
                    )
                    fc_pt = mod_pt.simulate_championship_dynamic(sdf, upto_round=r, n_sims=n_sims, rng=mc_seed)

                wdc_sc = _score_with_hits(fc_pt.wdc_table, true_d_names, true_d_pts, true_d_ranks, id_col="Driver")
                wdc_sc.update({"estimand": "wdc", "model": p_name, "year": yr, "round_r": r, "regime": regime})
                posttest_rows.append(wdc_sc)

                wcc_sc = _score_with_hits(
                    fc_pt.wcc_table, true_c_names, true_c_pts, true_c_ranks, id_col="constructor_lineage_id"
                )
                wcc_sc.update({"estimand": "wcc", "model": p_name, "year": yr, "round_r": r, "regime": regime})
                posttest_rows.append(wcc_sc)

                if yr == 2026 and r == 0:
                    key_driver_rows_2026_r0_post[p_name] = _extract_key_driver_rows(
                        fc_pt.wdc_table, true_d_names, true_d_ranks, true_d_pts
                    )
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

                    tables_2026_r0_post[p_name] = {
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
            f"  [{yr}] Done | "
            f"static(rw={seed_rw['static']:.2f}), "
            f"eb_uniform(rw={seed_rw['eb_uniform']:.2f}, d_off={seed_d_off['eb_uniform']:.2f}), "
            f"exp_decay(rw={seed_rw['experience_decay']:.2f}) | "
            f"z_slope={z_prior_map['lr_slope']:.3f}/tau={z_prior_map['lr_tau']:.3f}, "
            f"raw_slope={raw_prior_map['lr_slope']:.3f}/tau={raw_prior_map['lr_tau']:.3f}",
            flush=True,
        )

    pre_df = pd.DataFrame(pretest_rows)
    post_df = pd.DataFrame(posttest_rows)

    # Reproducibility check for static + z_lr vs saved dynamic_driver_form_benchmark.json
    repro_check: dict[str, Any] = {"checked": False}
    prev_path = PATHS.root / "artifacts" / "dynamic_driver_form_benchmark.json"
    if prev_path.exists():
        prev = json.loads(prev_path.read_text(encoding="utf-8"))
        prev_r0 = {(r["estimand"], "eval"): r for r in prev.get("posttest_r0_eval_2023_2025", []) if r["model"] == "static"}
        prev_r0.update({(r["estimand"], "2026"): r for r in prev.get("posttest_r0_2026", []) if r["model"] == "static"})
        cur_eval = (
            post_df[(post_df["model"] == "static + z_lr") & (post_df["round_r"] == 0) & (post_df["year"].isin(EVAL_YEARS))]
            .groupby("estimand")[["pos_error_sum", "spearman_rho", "points_mae", "brier_champion"]]
            .mean()
        )
        cur_26 = (
            post_df[(post_df["model"] == "static + z_lr") & (post_df["round_r"] == 0) & (post_df["year"] == 2026)]
            .groupby("estimand")[["pos_error_sum", "spearman_rho", "points_mae", "brier_champion"]]
            .mean()
        )
        diffs: dict[str, float] = {}
        for est in ("wdc", "wcc"):
            for tag, cur_t in (("eval", cur_eval), ("2026", cur_26)):
                if (est, tag) in prev_r0 and est in cur_t.index:
                    for col in ("pos_error_sum", "spearman_rho", "points_mae", "brier_champion"):
                        diffs[f"{tag}_{est}_{col}"] = abs(float(cur_t.loc[est, col]) - float(prev_r0[(est, tag)][col]))
        repro_check = {
            "checked": True,
            "max_abs_diff": max(diffs.values()) if diffs else None,
            "diffs": diffs,
        }
        print(f"  Repro check static + z_lr vs dynamic_driver_form_benchmark.json: max_abs_diff={repro_check['max_abs_diff']}", flush=True)

    def _agg(df_in: pd.DataFrame, cols: list[str]) -> list[dict[str, Any]]:
        if len(df_in) == 0:
            return []
        return df_in.groupby(cols, as_index=False)[MET_COLS].mean().to_dict(orient="records")

    # Paired Wilcoxon tests on 2023-2025 primary (and 2024-2025 sub-check free of 2023 left-censoring)
    wilc_pre_23_25 = {
        f"{cand} vs static": {
            est: _paired_wilcoxon(pre_df[pre_df["year"].isin(EVAL_YEARS)], cand, "static", est, WILC_METS)
            for est in ("wdc", "wcc")
        }
        for cand in ("eb_uniform", "experience_decay")
    }
    wilc_pre_24_25 = {
        f"{cand} vs static": {
            est: _paired_wilcoxon(pre_df[pre_df["year"].isin((2024, 2025))], cand, "static", est, WILC_METS)
            for est in ("wdc", "wcc")
        }
        for cand in ("eb_uniform", "experience_decay")
    }
    wilc_pre_2026 = {
        f"{cand} vs static": {
            est: _paired_wilcoxon(pre_df[pre_df["year"] == 2026], cand, "static", est, WILC_METS)
            for est in ("wdc", "wcc")
        }
        for cand in ("eb_uniform", "experience_decay")
    }
    wilc_post_r0_r5_23_25 = {
        f"{cand} vs static + z_lr": {
            est: _paired_wilcoxon(post_df[post_df["year"].isin(EVAL_YEARS)], cand, "static + z_lr", est, WILC_METS)
            for est in ("wdc", "wcc")
        }
        for cand in (
            "static + raw_lr_pct",
            "experience_decay + z_lr",
            "experience_decay + raw_lr_pct",
            "eb_uniform + raw_lr_pct",
        )
    }
    wilc_post_r0_r5_24_25 = {
        f"{cand} vs static + z_lr": {
            est: _paired_wilcoxon(post_df[post_df["year"].isin((2024, 2025))], cand, "static + z_lr", est, WILC_METS)
            for est in ("wdc", "wcc")
        }
        for cand in (
            "static + raw_lr_pct",
            "experience_decay + z_lr",
            "experience_decay + raw_lr_pct",
            "eb_uniform + raw_lr_pct",
        )
    }
    wilc_post_r0_r5_2026 = {
        f"{cand} vs static + z_lr": {
            est: _paired_wilcoxon(post_df[post_df["year"] == 2026], cand, "static + z_lr", est, WILC_METS)
            for est in ("wdc", "wcc")
        }
        for cand in (
            "static + raw_lr_pct",
            "experience_decay + z_lr",
            "experience_decay + raw_lr_pct",
            "eb_uniform + raw_lr_pct",
        )
    }

    payload = {
        "meta": {
            "n_sims": int(n_sims),
            "max_rolling_round": int(max_rolling_round),
            "seed": int(seed),
            "eval_years": list(EVAL_YEARS),
            "stress_years": list(STRESS_YEARS),
            "n_eval_pretest_checkpoints": int(
                len(pre_df[(pre_df["year"].isin(EVAL_YEARS)) & (pre_df["estimand"] == "wdc") & (pre_df["model"] == "static")])
            ),
            "n_eval_posttest_r0_r5_checkpoints": int(
                len(post_df[(post_df["year"].isin(EVAL_YEARS)) & (post_df["estimand"] == "wdc") & (post_df["model"] == "static + z_lr")])
            ),
            "n_stress_checkpoints": int(
                len(pre_df[(pre_df["year"] == 2026) & (pre_df["estimand"] == "wdc") & (pre_df["model"] == "static")])
            ),
            "pretest_specs": PRETEST_SPECS,
            "posttest_specs": POSTTEST_SPECS,
            "hyperparam_log": hyperparam_log,
            "eb_d_off_lml_curves": eb_d_off_lml_curves,
            "experience_audit_by_year": experience_audit_by_year,
            "repro_check_static_z_lr": repro_check,
            "elapsed_s": round(time.time() - t0, 2),
        },
        "raw_testing_spread_by_year": raw_spread_by_year,
        "testing_map_log": testing_map_log,
        "pretest_all_rounds_eval_2023_2025": _agg(pre_df[pre_df["year"].isin(EVAL_YEARS)], ["estimand", "model"]),
        "pretest_all_rounds_eval_2024_2025": _agg(pre_df[pre_df["year"].isin((2024, 2025))], ["estimand", "model"]),
        "pretest_all_rounds_2026": _agg(pre_df[pre_df["year"] == 2026], ["estimand", "model"]),
        "pretest_r0_eval_2023_2025": _agg(pre_df[(pre_df["year"].isin(EVAL_YEARS)) & (pre_df["round_r"] == 0)], ["estimand", "model"]),
        "pretest_r0_2026": _agg(pre_df[(pre_df["year"] == 2026) & (pre_df["round_r"] == 0)], ["estimand", "model"]),
        "pretest_per_year": _agg(pre_df, ["estimand", "year", "model"]),
        "posttest_r0_eval_2023_2025": _agg(post_df[(post_df["year"].isin(EVAL_YEARS)) & (post_df["round_r"] == 0)], ["estimand", "model"]),
        "posttest_r0_eval_2024_2025": _agg(post_df[(post_df["year"].isin((2024, 2025))) & (post_df["round_r"] == 0)], ["estimand", "model"]),
        "posttest_r0_2026": _agg(post_df[(post_df["year"] == 2026) & (post_df["round_r"] == 0)], ["estimand", "model"]),
        "posttest_r0_per_year": _agg(post_df[post_df["round_r"] == 0], ["estimand", "year", "model"]),
        "posttest_r0_r5_mean_eval_2023_2025": _agg(post_df[post_df["year"].isin(EVAL_YEARS)], ["estimand", "model"]),
        "posttest_r0_r5_mean_eval_2024_2025": _agg(post_df[post_df["year"].isin((2024, 2025))], ["estimand", "model"]),
        "posttest_r0_r5_mean_2026": _agg(post_df[post_df["year"] == 2026], ["estimand", "model"]),
        "posttest_rolling_eval_2023_2025": _agg(post_df[post_df["year"].isin(EVAL_YEARS)], ["estimand", "round_r", "model"]),
        "posttest_rolling_2026": _agg(post_df[post_df["year"] == 2026], ["estimand", "round_r", "model"]),
        "paired_wilcoxon_pretest_2023_2025": wilc_pre_23_25,
        "paired_wilcoxon_pretest_2024_2025": wilc_pre_24_25,
        "paired_wilcoxon_pretest_2026": wilc_pre_2026,
        "paired_wilcoxon_posttest_r0_r5_2023_2025": wilc_post_r0_r5_23_25,
        "paired_wilcoxon_posttest_r0_r5_2024_2025": wilc_post_r0_r5_24_25,
        "paired_wilcoxon_posttest_r0_r5_2026": wilc_post_r0_r5_2026,
        "diagnostics_2026": diagnostics_2026,
        "key_driver_rows_2026_r0_post": key_driver_rows_2026_r0_post,
        "tables_2026_r0_post": tables_2026_r0_post,
    }

    out_path = PATHS.root / "artifacts" / "exp_driver_raw_test_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_clean_for_json(payload), indent=2), encoding="utf-8")
    print(f"\nSaved benchmark -> {out_path} ({payload['meta']['elapsed_s']}s)", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Causal benchmark: Experience-dependent driver form & unstandardized raw testing spread"
    )
    parser.add_argument("--n-sims", type=int, default=2000)
    parser.add_argument("--max-round", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_benchmark(n_sims=int(args.n_sims), max_rolling_round=int(args.max_round), seed=int(args.seed))


if __name__ == "__main__":
    main()
