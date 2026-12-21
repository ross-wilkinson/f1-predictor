"""Strictly causal Pre-Testing (R0) vs. Post-Testing (R0+) Benchmark (2022-2026).

Evaluates:
1. Raw Bahrain testing predictive correlations (Spearman rho & Kendall tau) against:
   - Round 1 Qualifying (`quali_position`)
   - Round 1 Race (`race_position`)
   - Final Season WCC & WDC Standings (per year 2022-2026 + pooled summaries)
2. Strictly causal Dynamic Reverse-PL comparison at R0 (and rolling R0..R5):
   - Pre-Testing (`R0`, `w_test=0.0`)
   - Fixed conservative Bayesian testing-weight ablation (`w_test in {0.25, 0.50, 0.75}`)
   - Strictly causal learned Ridge testing-to-strength prior (`ridge_causal`, `train_year < test_year`)
   - Strictly causal long-run-pace-only prior (`lr_only_causal`, `train_year < test_year`)
   Note: For R0+ at r=0 and r=1..5, testing enters as an exact Gaussian observation
   alpha_{c, 1} | y_test ~ N(y_test[c], tau_test[c]^2) on the test_year Round-1 constructor
   state node, so real races naturally override testing as r increases.
3. Exact 2026 Bahrain Testing Constructor ranking & 2026 R0/R0+ vs. Ross benchmark
   (WCC Pos Sum Err 10 / WDC Pos Sum Err 54).

Outputs: `artifacts/preseason_testing_benchmark.json`.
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
from scipy.sparse import csc_matrix, coo_matrix
from scipy.sparse.linalg import splu
from scipy.stats import kendalltau, spearmanr
from sklearn.linear_model import Ridge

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
    _score_championship_table,
    _summarize_mc_standings,
    build_ytd_ledger,
    has_fastest_lap_point,
    rank_with_countback,
)
from f1_predictor.models.dynamic_pl import DynamicReversePLModel, _safe_cholesky  # noqa: E402

EVAL_YEARS: tuple[int, ...] = (2023, 2024, 2025)
STRESS_YEARS: tuple[int, ...] = (2026,)
ROSS_2026_BENCHMARK = {"wcc_pos_error_sum": 10.0, "wdc_pos_error_sum": 54.0}

# Sign convention: True means lower raw value = better/faster (matches position 1..N)
RAW_TEST_METRICS: list[tuple[str, bool]] = [
    ("test_long_run_pace_pct_delta", True),
    ("test_best_lap_pct_delta", True),
    ("test_quali_pace_pct_delta", True),
    ("test_tire_deg_delta", True),
    ("test_consistency_pct_delta", True),
    ("test_speed_trap_delta", False),
    ("test_total_laps", False),
    ("test_laps_z", False),
]

# Fixed domain-prior weights for zero-peeking testing composite (anti-sandbagging lead)
COMPOSITE_WEIGHTS: dict[str, float] = {
    "test_long_run_pace_pct_delta": 0.50,
    "test_best_lap_pct_delta": 0.25,
    "test_laps_z": 0.15,
    "test_speed_trap_delta": 0.10,
}

RIDGE_FEATURES: tuple[str, ...] = (
    "z_lr",
    "z_bl",
    "z_lp",
    "z_sp",
    "z_deg",
)


def _clean_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_for_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else round(val, 6)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    return str(obj)


def _rank_corr(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 3 or np.std(x[mask]) <= 1e-12 or np.std(y[mask]) <= 1e-12:
        return {"n": n, "spearman_rho": None, "spearman_p": None, "kendall_tau": None, "kendall_p": None}
    sr = spearmanr(x[mask], y[mask])
    kt = kendalltau(x[mask], y[mask])
    return {
        "n": n,
        "spearman_rho": float(sr.statistic),
        "spearman_p": float(sr.pvalue),
        "kendall_tau": float(kt.statistic),
        "kendall_p": float(kt.pvalue),
    }


def _zscore_aligned(series: pd.Series, *, lower_is_better: bool) -> np.ndarray:
    """Return zero-mean unit-std array oriented so HIGHER = FASTER/BETTER; NaN -> 0.0 (flagged separately)."""
    vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    mask = np.isfinite(vals)
    if int(mask.sum()) < 2:
        return np.zeros(len(vals), dtype=np.float64)
    v = -vals[mask] if lower_is_better else vals[mask]
    mu = float(np.mean(v))
    sd = float(np.std(v, ddof=0))
    if sd <= 1e-12:
        return np.zeros(len(vals), dtype=np.float64)
    out = np.zeros(len(vals), dtype=np.float64)
    out[mask] = np.clip((v - mu) / sd, -3.5, 3.5)
    return out


def build_constructor_testing_matrix(test_con_df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Build clean zero-NaN standardized testing matrix per constructor for ONE season (zero leakage)."""
    sub = test_con_df[test_con_df["year"].astype(int) == int(year)].copy().reset_index(drop=True)
    if len(sub) == 0:
        return pd.DataFrame()

    z_lr_raw = _zscore_aligned(sub["test_long_run_pace_pct_delta"], lower_is_better=True)
    z_bl = _zscore_aligned(sub["test_best_lap_pct_delta"], lower_is_better=True)
    z_lp = _zscore_aligned(sub["test_total_laps"], lower_is_better=False)
    z_sp = _zscore_aligned(sub["test_speed_trap_delta"], lower_is_better=False)
    z_deg = _zscore_aligned(sub["test_tire_deg_delta"], lower_is_better=True)

    has_lr = pd.to_numeric(sub["test_long_run_pace_pct_delta"], errors="coerce").notna().to_numpy(dtype=bool)
    # Conservative fallback for missing long-run pace: 0.70 * z_bl (never drops team, never leaks NaN)
    z_lr = np.where(has_lr, z_lr_raw, 0.70 * z_bl)

    comp_raw = (
        COMPOSITE_WEIGHTS["test_long_run_pace_pct_delta"] * z_lr
        + COMPOSITE_WEIGHTS["test_best_lap_pct_delta"] * z_bl
        + COMPOSITE_WEIGHTS["test_laps_z"] * z_lp
        + COMPOSITE_WEIGHTS["test_speed_trap_delta"] * z_sp
    )
    comp_sd = float(np.std(comp_raw, ddof=0))
    z_comp = (comp_raw - float(np.mean(comp_raw))) / comp_sd if comp_sd > 1e-12 else np.zeros_like(comp_raw)

    out = pd.DataFrame(
        {
            "year": int(year),
            "constructor_lineage_id": sub["constructor_lineage_id"].astype(str),
            "z_lr": z_lr,
            "z_bl": z_bl,
            "z_lp": z_lp,
            "z_sp": z_sp,
            "z_deg": z_deg,
            "z_comp": z_comp,
            "has_long_run": has_lr,
        }
    )
    return out


def build_driver_testing_matrix(test_drv_df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Build within-team centered driver testing pace deltas for ONE season (car speed cancels out).

    Sign convention: HIGHER = FASTER than same-year, same-``constructor_lineage_id`` teammate(s).
    """
    sub = test_drv_df.copy()
    if "level" in sub.columns:
        sub = sub[sub["level"] == "driver"].copy()
    sub = sub[sub["year"].astype(int) == int(year)].copy().reset_index(drop=True)
    if len(sub) == 0:
        return pd.DataFrame(
            columns=[
                "year",
                "constructor_lineage_id",
                "Driver",
                "drv_within_team_lr",
                "drv_within_team_bl",
                "has_team_lr",
                "has_team_bl",
            ]
        )

    sub["constructor_lineage_id"] = sub["constructor_lineage_id"].astype(str)
    sub["Driver"] = sub["Driver"].astype(str)
    sub["_lr"] = pd.to_numeric(sub["test_long_run_pace_pct_delta"], errors="coerce")
    sub["_bl"] = (
        pd.to_numeric(sub["test_best_lap_pct_delta"], errors="coerce")
        if "test_best_lap_pct_delta" in sub.columns
        else np.nan
    )

    wt_lr = np.zeros(len(sub), dtype=np.float64)
    has_lr = np.zeros(len(sub), dtype=bool)
    wt_bl = np.zeros(len(sub), dtype=np.float64)
    has_bl = np.zeros(len(sub), dtype=bool)

    for _, idx in sub.groupby("constructor_lineage_id").groups.items():
        idx_arr = np.asarray(list(idx), dtype=np.int64)
        lr_vals = sub["_lr"].to_numpy(dtype=np.float64)[idx_arr]
        lr_fin = np.isfinite(lr_vals)
        if int(lr_fin.sum()) >= 2:
            mu_lr = float(np.mean(lr_vals[lr_fin]))
            wt_lr[idx_arr[lr_fin]] = -(lr_vals[lr_fin] - mu_lr)
            has_lr[idx_arr[lr_fin]] = True

        bl_vals = sub["_bl"].to_numpy(dtype=np.float64)[idx_arr]
        bl_fin = np.isfinite(bl_vals)
        if int(bl_fin.sum()) >= 2:
            mu_bl = float(np.mean(bl_vals[bl_fin]))
            wt_bl[idx_arr[bl_fin]] = -(bl_vals[bl_fin] - mu_bl)
            has_bl[idx_arr[bl_fin]] = True

    return pd.DataFrame(
        {
            "year": int(year),
            "constructor_lineage_id": sub["constructor_lineage_id"],
            "Driver": sub["Driver"],
            "drv_within_team_lr": wt_lr,
            "drv_within_team_bl": wt_bl,
            "has_team_lr": has_lr,
            "has_team_bl": has_bl,
        }
    )


def compute_raw_testing_correlations(
    dataset: pd.DataFrame,
    testing_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute Spearman rho & Kendall tau of raw Bahrain testing metrics vs R1 and Season standings."""
    work = dataset.copy()
    work["year"] = pd.to_numeric(work["year"], errors="coerce").astype(int)
    work["round_num"] = ensure_round_num_column(work).astype(int)

    con_test = testing_df[testing_df["level"] == "constructor"].copy()
    drv_test = testing_df[testing_df["level"] == "driver"].copy()

    years = sorted(int(y) for y in set(work["year"].unique()) & set(testing_df["year"].unique()))
    per_year: dict[str, Any] = {}
    pooled_con_rows: list[pd.DataFrame] = []
    pooled_drv_rows: list[pd.DataFrame] = []

    for yr in years:
        sdf = work[work["year"] == yr].copy()
        r1 = sdf[sdf["round_num"] == int(sdf["round_num"].min())].copy()
        r_max = int(sdf["round_num"].max())
        fin = build_ytd_ledger(sdf, upto_round=r_max)

        # Constructor final WCC ranks
        c_names = fin.constructors
        c_pts = np.array([fin.wcc_pts[c] for c in c_names], dtype=np.float64)
        c_ranks = rank_with_countback(c_pts, np.stack([fin.wcc_pos_counts[c] for c in c_names], axis=0))
        wcc_df = pd.DataFrame({"constructor_lineage_id": c_names, "wcc_rank": c_ranks.astype(float)})

        # Constructor R1 mean quali_position & mean race_position
        r1_c = (
            r1.groupby("constructor_lineage_id", as_index=False)
            .agg(
                r1_quali_pos=("quali_position", "mean"),
                r1_quali_best=("quali_position", "min"),
                r1_race_pos=("race_position", "mean"),
            )
        )
        cy = (
            con_test[con_test["year"] == yr]
            .merge(r1_c, on="constructor_lineage_id", how="inner")
            .merge(wcc_df, on="constructor_lineage_id", how="inner")
        )
        pooled_con_rows.append(cy)

        # Driver final WDC ranks & R1 positions
        d_names = fin.drivers
        d_pts = np.array([fin.wdc_pts[d] for d in d_names], dtype=np.float64)
        d_ranks = rank_with_countback(d_pts, np.stack([fin.wdc_pos_counts[d] for d in d_names], axis=0))
        wdc_df = pd.DataFrame({"Driver": d_names, "wdc_rank": d_ranks.astype(float)})

        r1_d = r1[["Driver", "quali_position", "race_position"]].rename(
            columns={"quali_position": "r1_quali_pos", "race_position": "r1_race_pos"}
        )
        dy = (
            drv_test[drv_test["year"] == yr]
            .merge(r1_d, on="Driver", how="inner")
            .merge(wdc_df, on="Driver", how="inner")
        )
        pooled_drv_rows.append(dy)

        yr_res: dict[str, Any] = {"constructor": {}, "driver": {}}
        for m_col, lower_better in RAW_TEST_METRICS:
            if m_col not in cy.columns:
                continue
            sign = 1.0 if lower_better else -1.0
            xc = sign * pd.to_numeric(cy[m_col], errors="coerce").to_numpy(dtype=np.float64)
            yr_res["constructor"][m_col] = {
                "r1_quali_mean": _rank_corr(xc, cy["r1_quali_pos"].to_numpy(dtype=np.float64)),
                "r1_quali_best": _rank_corr(xc, cy["r1_quali_best"].to_numpy(dtype=np.float64)),
                "r1_race_mean": _rank_corr(xc, cy["r1_race_pos"].to_numpy(dtype=np.float64)),
                "final_wcc": _rank_corr(xc, cy["wcc_rank"].to_numpy(dtype=np.float64)),
            }
            xd = sign * pd.to_numeric(dy[m_col], errors="coerce").to_numpy(dtype=np.float64)
            yr_res["driver"][m_col] = {
                "r1_quali": _rank_corr(xd, dy["r1_quali_pos"].to_numpy(dtype=np.float64)),
                "r1_race": _rank_corr(xd, dy["r1_race_pos"].to_numpy(dtype=np.float64)),
                "final_wdc": _rank_corr(xd, dy["wdc_rank"].to_numpy(dtype=np.float64)),
            }

        # 2026 Test 1 vs Test 2 diagnostic correlations
        if yr == 2026:
            yr_res["test1_vs_test2_constructor"] = {}
            for base_m, lower_better in (
                ("test_long_run_pace_pct_delta", True),
                ("test_best_lap_pct_delta", True),
                ("test_speed_trap_delta", False),
                ("test_total_laps", False),
            ):
                sign = 1.0 if lower_better else -1.0
                for suf in ("_t1", "_t2"):
                    col = f"{base_m}{suf}"
                    if col in cy.columns:
                        xc = sign * pd.to_numeric(cy[col], errors="coerce").to_numpy(dtype=np.float64)
                        yr_res["test1_vs_test2_constructor"][col] = {
                            "r1_quali_mean": _rank_corr(xc, cy["r1_quali_pos"].to_numpy(dtype=np.float64)),
                            "r1_race_mean": _rank_corr(xc, cy["r1_race_pos"].to_numpy(dtype=np.float64)),
                            "final_wcc": _rank_corr(xc, cy["wcc_rank"].to_numpy(dtype=np.float64)),
                        }

        per_year[str(yr)] = yr_res

    def _mean_across_years(yrs_subset: list[int], lvl: str, metric: str, tgt: str) -> dict[str, Any]:
        rhos, taus = [], []
        for y in yrs_subset:
            rec = per_year.get(str(y), {}).get(lvl, {}).get(metric, {}).get(tgt, {})
            if rec.get("spearman_rho") is not None:
                rhos.append(rec["spearman_rho"])
            if rec.get("kendall_tau") is not None:
                taus.append(rec["kendall_tau"])
        return {
            "years": yrs_subset,
            "mean_spearman_rho": float(np.mean(rhos)) if rhos else None,
            "mean_kendall_tau": float(np.mean(taus)) if taus else None,
        }

    mean_summary: dict[str, Any] = {}
    for label, ylist in (
        ("2022_2025", [y for y in years if y <= 2025]),
        ("2023_2025", [y for y in years if 2023 <= y <= 2025]),
        ("2022_2026", years),
    ):
        mean_summary[label] = {"constructor": {}, "driver": {}}
        for m_col, _ in RAW_TEST_METRICS:
            mean_summary[label]["constructor"][m_col] = {
                tgt: _mean_across_years(ylist, "constructor", m_col, tgt)
                for tgt in ("r1_quali_mean", "r1_quali_best", "r1_race_mean", "final_wcc")
            }
            mean_summary[label]["driver"][m_col] = {
                tgt: _mean_across_years(ylist, "driver", m_col, tgt)
                for tgt in ("r1_quali", "r1_race", "final_wdc")
            }

    return {
        "sign_convention": "Positive rho/tau = testing metric predicts faster/higher finishing position (pace deltas & deg are correlated directly with position 1..N; speed_trap & laps are negated vs position).",
        "per_year": per_year,
        "mean_across_years": mean_summary,
    }


def fit_causal_testing_prior_map(
    work_df: pd.DataFrame,
    con_test_df: pd.DataFrame,
    test_year: int,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit causal testing-to-constructor-strength mappings strictly on ``year < test_year``."""
    prior_years = sorted(int(y) for y in work_df["year"].unique() if int(y) < int(test_year))
    test_years_avail = sorted(int(y) for y in con_test_df["year"].unique() if int(y) < int(test_year))
    shared_years = sorted(set(prior_years) & set(test_years_avail))

    X_rows: list[np.ndarray] = []
    y_alpha_rows: list[float] = []
    lr_rows: list[float] = []

    for yr in shared_years:
        # Fit DynamicReversePLModel on single season `yr` to obtain realized constructor alpha for year `yr`
        # (strictly `yr < test_year` — zero future leakage!).
        sdf_y = work_df[work_df["year"] == yr].copy()
        m_y = DynamicReversePLModel(
            likelihood="reverse_pl",
            backend="laplace",
            eb_sigma_rw=False,
            sigma_rw=0.14,
            random_state=seed + yr,
        ).fit(sdf_y, target_col="race_position")

        # Mean realized constructor strength across the season (or final state centered across active teams)
        tmat = build_constructor_testing_matrix(con_test_df, yr)
        vals = []
        raw_pairs = []
        for _, row in tmat.iterrows():
            lin = str(row["constructor_lineage_id"])
            if lin in m_y.alpha_last_hat_:
                raw_pairs.append((row, float(m_y.alpha_last_hat_[lin])))
                vals.append(float(m_y.alpha_last_hat_[lin]))
        if len(raw_pairs) < 3:
            continue
        mu_a = float(np.mean(vals))
        for row, a_val in raw_pairs:
            a_c = a_val - mu_a
            X_rows.append(np.array([float(row[c]) for c in RIDGE_FEATURES], dtype=np.float64))
            y_alpha_rows.append(a_c)
            lr_rows.append(float(row["z_lr"]))

    if len(y_alpha_rows) < 5:
        return {
            "n_train": len(y_alpha_rows),
            "alpha_sd": 1.0,
            "ridge": None,
            "ridge_tau": 1.0,
            "lr_slope": 0.6,
            "lr_tau": 1.0,
        }

    X = np.vstack(X_rows)
    y = np.asarray(y_alpha_rows, dtype=np.float64)
    lr = np.asarray(lr_rows, dtype=np.float64)
    alpha_sd = float(np.clip(np.std(y, ddof=0), 0.50, 1.80))

    ridge = Ridge(alpha=10.0, fit_intercept=False)
    ridge.fit(X, y)
    r_resid = y - ridge.predict(X)
    ridge_tau = float(np.clip(np.std(r_resid, ddof=1), 0.35, 2.00))

    lr_denom = float(np.dot(lr, lr) + 5.0)
    lr_slope = float(np.clip(np.dot(lr, y) / lr_denom, 0.0, 2.0))
    lr_resid = y - lr_slope * lr
    lr_tau = float(np.clip(np.std(lr_resid, ddof=1), 0.35, 2.00))

    return {
        "n_train": int(len(y)),
        "train_years": shared_years,
        "alpha_sd": alpha_sd,
        "ridge": ridge,
        "ridge_coef": {c: float(v) for c, v in zip(RIDGE_FEATURES, ridge.coef_)},
        "ridge_tau": ridge_tau,
        "lr_slope": lr_slope,
        "lr_tau": lr_tau,
    }


def fit_causal_driver_testing_map(
    work_df: pd.DataFrame,
    drv_test_df: pd.DataFrame,
    test_year: int,
    *,
    ridge_penalty: float = 5.0,
    tau_floor: float = 0.35,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit causal within-team driver testing pace -> delta_d difference map strictly on ``year < test_year``.

    Regresses realized within-team latent skill difference ``(delta_i - delta_j)`` from each
    prior season ``yr < test_year`` on ``(drv_within_team_lr[i] - drv_within_team_lr[j])``
    (which equals ``-(lr_i - lr_j)``, canceling car speed identically).
    """
    sub_drv = drv_test_df
    if "level" in sub_drv.columns:
        sub_drv = sub_drv[sub_drv["level"] == "driver"]

    prior_years = sorted(int(y) for y in work_df["year"].unique() if int(y) < int(test_year))
    test_years_avail = sorted(int(y) for y in sub_drv["year"].unique() if int(y) < int(test_year))
    shared_years = sorted(set(prior_years) & set(test_years_avail))

    x_lr_pairs: list[float] = []
    x_bl_pairs: list[float] = []
    y_diff_pairs: list[float] = []

    for yr in shared_years:
        sdf_y = work_df[work_df["year"] == yr].copy()
        m_y = DynamicReversePLModel(
            likelihood="reverse_pl",
            backend="laplace",
            eb_sigma_rw=False,
            sigma_rw=0.14,
            random_state=seed + yr,
        ).fit(sdf_y, target_col="race_position")

        dmat = build_driver_testing_matrix(sub_drv, yr)
        dmat = dmat[dmat["has_team_lr"]].copy()
        for _, grp in dmat.groupby("constructor_lineage_id"):
            grp_in = grp[grp["Driver"].isin(m_y.delta_hat_)].sort_values("Driver")
            if len(grp_in) < 2:
                continue
            drivers_t = grp_in["Driver"].tolist()
            wt_lr_t = grp_in["drv_within_team_lr"].to_numpy(dtype=np.float64)
            wt_bl_t = grp_in["drv_within_team_bl"].to_numpy(dtype=np.float64)
            has_bl_t = grp_in["has_team_bl"].to_numpy(dtype=bool)
            for a in range(len(drivers_t)):
                for b in range(a + 1, len(drivers_t)):
                    d1, d2 = drivers_t[a], drivers_t[b]
                    x_lr_pairs.append(float(wt_lr_t[a] - wt_lr_t[b]))
                    y_diff_pairs.append(float(m_y.delta_hat_[d1] - m_y.delta_hat_[d2]))
                    if has_bl_t[a] and has_bl_t[b]:
                        x_bl_pairs.append(float(wt_bl_t[a] - wt_bl_t[b]))
                    else:
                        x_bl_pairs.append(np.nan)

    if len(y_diff_pairs) < 5:
        return {
            "n_train_pairs": int(len(y_diff_pairs)),
            "train_years": shared_years,
            "drv_lr_slope": 0.0,
            "drv_lr_tau": 1.0,
            "drv_lr_tau_raw": None,
            "drv_lr_pearson_r": None,
        }

    x = np.asarray(x_lr_pairs, dtype=np.float64)
    y = np.asarray(y_diff_pairs, dtype=np.float64)
    denom = float(np.dot(x, x) + float(ridge_penalty))
    slope = float(np.clip(np.dot(x, y) / denom, 0.0, 2.0))
    resid = y - slope * x
    tau_raw = float(np.std(resid, ddof=1))
    tau = float(np.clip(tau_raw, float(tau_floor), 2.00))
    pearson_r = (
        float(np.corrcoef(x, y)[0, 1]) if (np.std(x) > 1e-12 and np.std(y) > 1e-12) else None
    )

    return {
        "n_train_pairs": int(len(y)),
        "train_years": shared_years,
        "ridge_penalty": float(ridge_penalty),
        "tau_floor": float(tau_floor),
        "drv_lr_slope": slope,
        "drv_lr_tau": tau,
        "drv_lr_tau_raw": tau_raw,
        "drv_lr_pearson_r": pearson_r,
    }


def _resolve_r1_driver_testing_observations(
    dmat_yr: pd.DataFrame,
    drv_prior_map: dict[str, Any],
    *,
    active_lineups: dict[str, list[str]] | None = None,
) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], float]]:
    """Return ``(drv_diff_test, drv_diff_tau)`` for within-team ``(delta_i - delta_j)`` observations."""
    slope = float(drv_prior_map.get("drv_lr_slope", 0.0))
    tau = float(drv_prior_map.get("drv_lr_tau", 0.0))
    n_pairs = int(drv_prior_map.get("n_train_pairs", 0))
    if n_pairs < 5 or slope <= 0.0 or tau <= 0.0 or len(dmat_yr) == 0:
        return {}, {}

    sub = dmat_yr[dmat_yr["has_team_lr"]].copy()
    drv_diff_test: dict[tuple[str, str], float] = {}
    drv_diff_tau: dict[tuple[str, str], float] = {}

    for lin, grp in sub.groupby("constructor_lineage_id"):
        grp_in = grp.copy()
        if active_lineups is not None:
            allowed = set(active_lineups.get(str(lin), []))
            if not allowed:
                continue
            grp_in = grp_in[grp_in["Driver"].isin(allowed)]
        grp_in = grp_in.sort_values("Driver")
        m_lin = len(grp_in)
        if m_lin < 2:
            continue
        tau_pair = float(tau * math.sqrt(m_lin / 2.0))
        drivers_t = grp_in["Driver"].tolist()
        wt_lr_t = grp_in["drv_within_team_lr"].to_numpy(dtype=np.float64)
        for a in range(m_lin):
            for b in range(a + 1, m_lin):
                pair = (str(drivers_t[a]), str(drivers_t[b]))
                x_diff = float(wt_lr_t[a] - wt_lr_t[b])
                drv_diff_test[pair] = slope * x_diff
                drv_diff_tau[pair] = tau_pair

    return drv_diff_test, drv_diff_tau


def _resolve_r1_testing_observations(
    model_seed: DynamicReversePLModel,
    constructors: list[str],
    test_year: int,
    tmat_yr: pd.DataFrame,
    prior_map: dict[str, Any],
    mode: str,
) -> tuple[dict[str, float], dict[str, float]]:
    """Return ``(y_test_dict, tau_test_dict)`` for constructor Round-1 state ``alpha_{c, 1}``."""
    if mode == "w_0.00" or len(tmat_yr) == 0:
        return {}, {}

    t_idx = tmat_yr.set_index("constructor_lineage_id")

    # Typical returning-constructor Round-1 prior variance (used solely to calibrate fixed w_test ratios)
    ret_vars: list[float] = []
    for lin in constructors:
        if lin in model_seed.c_to_idx_:
            ci = model_seed.c_to_idx_[lin]
            rho, sig, _ = model_seed._step_params(
                lin,
                test_year,
                1,
                sigma_rw=model_seed.effective_sigma_rw_,
                sigma_off=model_seed.effective_sigma_off_,
            )
            ret_vars.append(float((rho ** 2) * model_seed.suff_cov_[ci, ci] + sig ** 2))
    var_typ = float(np.median(ret_vars)) if ret_vars else 1.0

    y_out: dict[str, float] = {}
    tau_out: dict[str, float] = {}

    if mode.startswith("w_"):
        w = float(mode.split("_")[1])
        if w <= 0.0:
            return {}, {}
        tau_fixed = float(np.sqrt(var_typ * (1.0 - w) / w))
        scale_a = float(prior_map["alpha_sd"])
        for lin in constructors:
            if lin in t_idx.index:
                y_out[lin] = scale_a * float(t_idx.loc[lin, "z_comp"])
                tau_out[lin] = tau_fixed
        return y_out, tau_out

    if mode == "ridge_causal":
        ridge = prior_map.get("ridge")
        if ridge is None:
            return {}, {}
        tau_r = float(prior_map["ridge_tau"])
        for lin in constructors:
            if lin in t_idx.index:
                x = np.array([[float(t_idx.loc[lin, c]) for c in RIDGE_FEATURES]], dtype=np.float64)
                y_out[lin] = float(ridge.predict(x)[0])
                tau_out[lin] = tau_r
        return y_out, tau_out

    if mode in ("lr_only_causal", "lr_only_con_only"):
        slope = float(prior_map["lr_slope"])
        tau_l = float(prior_map["lr_tau"])
        for lin in constructors:
            if lin in t_idx.index and bool(t_idx.loc[lin, "has_long_run"]):
                y_out[lin] = slope * float(t_idx.loc[lin, "z_lr"])
                tau_out[lin] = tau_l
        return y_out, tau_out

    raise ValueError(f"Unknown post-testing mode '{mode}'.")


def _fit_laplace_with_r1_testing_prior(
    train_df: pd.DataFrame,
    test_year: int,
    *,
    sigma_rw: float,
    y_test: dict[str, float],
    tau_test: dict[str, float],
    drv_diff_test: dict[tuple[str, str], float] | None = None,
    drv_diff_tau: dict[tuple[str, str], float] | None = None,
    random_state: int = 42,
) -> tuple[DynamicReversePLModel, np.ndarray, np.ndarray]:
    """Fit exact joint Laplace posterior combining history + realized rounds 1..r + R1 testing prior.

    Returns ``(fitted_model, suff_mean, suff_L)`` where:
    - Constructor testing obs ``alpha_{c, debut_in_test_year} | y_test ~ Normal(y_test[c], tau_test[c]^2)``
      enters on the constructor's first node in ``test_year``.
    - Optional within-team driver testing diff obs ``(delta_i - delta_j) | d_test ~ Normal(y_diff, tau_diff^2)``
      enters with exact precision ``1 / tau_diff^2`` on ``(delta_i - delta_j)`` so car speed cancels cleanly.
    """
    mod = DynamicReversePLModel(
        likelihood="reverse_pl",
        backend="laplace",
        sigma_rw=sigma_rw,
        eb_sigma_rw=False,
        random_state=random_state,
    )
    prob = mod._build_problem(train_df, target_col="race_position")
    if prob.get("empty", False):
        mod._init_empty_fit()
        return mod, mod.suff_mean_, mod.suff_L_

    Q_prior, _ = mod._build_prior_precision(prob, sigma_rw)
    P = prob["P"]
    b_vec = np.zeros(P, dtype=np.float64)
    rows_e: list[int] = []
    cols_e: list[int] = []
    vals_e: list[float] = []

    # Identify each constructor's FIRST node in `test_year` (the Round-1 post-testing entry node)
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

    # Within-team driver testing difference observations: (delta_i - delta_j) ~ N(y_diff, tau_diff^2)
    if drv_diff_test and drv_diff_tau:
        off_d = int(prob["n_alpha"])
        d_to_idx = prob["d_to_idx"]
        for (d1, d2), y_diff in drv_diff_test.items():
            tv = float(drv_diff_tau.get((d1, d2), 0.0))
            if tv > 0.0 and d1 in d_to_idx and d2 in d_to_idx:
                i1 = off_d + int(d_to_idx[d1])
                i2 = off_d + int(d_to_idx[d2])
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
    suff_idx_list.extend(mod.n_alpha_ + j for j in range(mod.n_d_))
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
    mod.fitted_ = True
    return mod, mod.suff_mean_, mod.suff_L_


def simulate_championship_r0_post_testing(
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
    """Exact Bayesian R0+ simulation applying constructor & within-team driver testing likelihoods at Round 1."""
    gen = np.random.default_rng(seed)
    M = int(n_sims)
    ledger = build_ytd_ledger(season_df, upto_round=0)
    remaining_schedule = _extract_remaining_schedule(season_df, upto_round=0)
    target_year = ledger.year

    all_drivers = ledger.drivers
    all_constructors = ledger.constructors
    D_all = len(all_drivers)
    C_all = len(all_constructors)
    max_pos = ledger.max_pos

    drv_to_all_idx = {d: i for i, d in enumerate(all_drivers)}
    con_to_idx = {c: i for i, c in enumerate(all_constructors)}

    sim_drivers, sim_teams, sim_lineages = [], [], []
    sim_c_idx_list, active_to_all_list = [], []
    for c in all_constructors:
        for d in ledger.active_lineup.get(c, []):
            sim_drivers.append(d)
            sim_teams.append(ledger.driver_team_labels.get(d, ""))
            sim_lineages.append(c)
            sim_c_idx_list.append(con_to_idx[c])
            active_to_all_list.append(drv_to_all_idx[d])

    N_sim = len(sim_drivers)
    sim_c_idx = np.asarray(sim_c_idx_list, dtype=np.int64)
    active_to_all = np.asarray(active_to_all_list, dtype=np.int64)

    # 1. Build joint Round-1 PRE-testing Gaussian prior over [alpha_{0..C_all-1, r=1}, delta_{0..N_sim-1}]
    K = C_all + N_sim
    mu_pre = np.zeros(K, dtype=np.float64)
    Sigma_pre = np.zeros((K, K), dtype=np.float64)
    n_c_fit = len(model_seed.c_vocab_)

    # Linear map A from fitted sufficient state S -> [alpha_{c, 1}, delta_d] + diagonal innovation var
    k_s = len(model_seed.suff_indices_)
    A = np.zeros((K, k_s), dtype=np.float64)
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
            q_diag[c_i] = model_seed.sigma_c0 * model_seed.sigma_c0

    for d_i, drv in enumerate(sim_drivers):
        row = C_all + d_i
        if drv in model_seed.d_to_idx_:
            A[row, n_c_fit + model_seed.d_to_idx_[drv]] = 1.0
        else:
            q_diag[row] = model_seed.effective_sigma_d_ * model_seed.effective_sigma_d_

    mu_pre = A @ model_seed.suff_mean_
    Sigma_pre = A @ model_seed.suff_cov_ @ A.T
    Sigma_pre[np.diag_indices(K)] += q_diag

    # 2. Exact linear-Gaussian Kalman conjugate update for constructor & within-team driver testing obs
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
        cross = Sigma_pre @ H.T  # (K, m_obs)
        S_obs = H @ cross + np.diag(r_vec)
        K_gain = np.linalg.solve(S_obs, cross.T).T  # (K, m_obs)
        mu_post = mu_pre + K_gain @ (y_vec - H @ mu_pre)
        Sigma_post = Sigma_pre - K_gain @ cross.T
        Sigma_post = 0.5 * (Sigma_post + Sigma_post.T)
    else:
        mu_post = mu_pre
        Sigma_post = Sigma_pre

    # 3. Sample Round-1 joint posterior state and roll remaining rounds via exact Markov RW
    L_post = _safe_cholesky(Sigma_post)
    draws_0 = mu_post[None, :] + gen.standard_normal((M, K)) @ L_post.T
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
                rho_g = model_seed.rho_in ** gap
                scale = (
                    np.sqrt((1.0 - model_seed.rho_in ** (2 * gap)) / (1.0 - model_seed.rho_in ** 2))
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


def _score_with_hits(
    pred_df: pd.DataFrame,
    true_names: list[str],
    true_pts: np.ndarray,
    true_ranks: np.ndarray,
    *,
    id_col: str,
) -> dict[str, Any]:
    sc = _score_championship_table(pred_df, true_names, true_pts, true_ranks, id_col=id_col)
    by_id = pred_df.set_index(id_col)
    k = len(true_names)
    pred_pts = np.array([float(by_id.loc[n, "expected_final_points"]) if n in by_id.index else 0.0 for n in true_names])
    pred_rank_raw = np.array([float(by_id.loc[n, "expected_final_rank"]) if n in by_id.index else float(k + 1) for n in true_names])
    pred_ranks = np.empty(k, dtype=int)
    pts_order = np.lexsort((pred_rank_raw, -pred_pts))
    pred_ranks[pts_order] = np.arange(1, k + 1, dtype=int)
    tr = np.asarray(true_ranks, dtype=int)
    sc["exact_hits"] = int(np.sum(pred_ranks == tr))
    sc["top3_hits"] = int(np.sum((pred_ranks <= 3) & (tr <= 3)))
    return sc


def run_benchmark(
    *,
    n_sims: int = 2000,
    max_rolling_round: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    t_start = time.time()
    dataset = pd.read_parquet(PATHS.processed_dir / "f1_weekend_dataset.parquet")
    testing_df = pd.read_parquet(PATHS.processed_dir / "preseason_testing_features.parquet")

    work = compute_hierarchical_features(dataset)
    work["year"] = pd.to_numeric(work["year"], errors="coerce").astype(int)
    work["round_num"] = ensure_round_num_column(work).astype(int)
    con_test = testing_df[testing_df["level"] == "constructor"].copy()
    drv_test = testing_df[testing_df["level"] == "driver"].copy()

    # 1. Raw testing correlations vs Round 1 & Final Season standings
    raw_corrs = compute_raw_testing_correlations(work, testing_df)

    # 2. Strictly causal R0 vs R0+ (and rolling R0..R5) comparison
    modes = ["w_0.00", "w_0.25", "w_0.50", "w_0.75", "ridge_causal", "lr_only_con_only", "lr_only_causal"]
    all_rows: list[dict[str, Any]] = []
    prior_map_info: dict[str, Any] = {}
    tables_2026_r0: dict[str, Any] = {}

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

        prior_df = work[work["year"] < yr].copy()
        m_seed = DynamicReversePLModel(
            likelihood="reverse_pl",
            backend="laplace",
            eb_sigma_rw=True,
            random_state=seed + yr,
        ).fit(prior_df, target_col="race_position")
        sigma_rw_yr = float(m_seed.effective_sigma_rw_)

        prior_map = fit_causal_testing_prior_map(work, con_test, yr, seed=seed)
        drv_prior_map = fit_causal_driver_testing_map(work, drv_test, yr, seed=seed)
        tmat_yr = build_constructor_testing_matrix(con_test, yr)
        dmat_yr = build_driver_testing_matrix(drv_test, yr)
        drv_diff_test_yr, drv_diff_tau_yr = _resolve_r1_driver_testing_observations(
            dmat_yr, drv_prior_map, active_lineups=r0_ledger.active_lineup
        )
        prior_map_info[str(yr)] = {
            "eb_sigma_rw": sigma_rw_yr,
            "n_train_pairs": prior_map["n_train"],
            "train_years": prior_map.get("train_years", []),
            "alpha_sd": prior_map["alpha_sd"],
            "ridge_coef": prior_map.get("ridge_coef"),
            "ridge_tau": prior_map["ridge_tau"],
            "lr_slope": prior_map["lr_slope"],
            "lr_tau": prior_map["lr_tau"],
            "drv_n_train_pairs": drv_prior_map["n_train_pairs"],
            "drv_train_years": drv_prior_map.get("train_years", []),
            "drv_lr_slope": drv_prior_map["drv_lr_slope"],
            "drv_lr_tau": drv_prior_map["drv_lr_tau"],
            "drv_lr_tau_raw": drv_prior_map.get("drv_lr_tau_raw"),
            "drv_lr_pearson_r": drv_prior_map.get("drv_lr_pearson_r"),
            "drv_n_obs_pairs_in_year": len(drv_diff_test_yr),
        }
        print(
            f"  [{yr}] Causal driver LR map (train<{yr}, n={drv_prior_map['n_train_pairs']}): "
            f"slope={drv_prior_map['drv_lr_slope']:+.4f}, tau={drv_prior_map['drv_lr_tau']:.4f} "
            f"(raw={drv_prior_map.get('drv_lr_tau_raw')}, r={drv_prior_map.get('drv_lr_pearson_r')}, "
            f"pairs_applied={len(drv_diff_test_yr)})",
            flush=True,
        )

        regime = "stress_test_2026" if yr in STRESS_YEARS else "eval_2023_2025"

        for mode in modes:
            y_test, tau_test = _resolve_r1_testing_observations(
                m_seed, true_c_names, yr, tmat_yr, prior_map, mode
            )
            use_drv = mode == "lr_only_causal"
            d_y = drv_diff_test_yr if use_drv else None
            d_t = drv_diff_tau_yr if use_drv else None

            for r in range(0, min(max_rolling_round, R_total - 1) + 1):
                mc_seed = seed + yr * 1000 + r * 10
                if r == 0:
                    if mode == "w_0.00":
                        fc = m_seed.simulate_championship_dynamic(
                            sdf, upto_round=0, n_sims=n_sims, rng=mc_seed
                        )
                    else:
                        fc = simulate_championship_r0_post_testing(
                            m_seed,
                            sdf,
                            y_test=y_test,
                            tau_test=tau_test,
                            drv_diff_test=d_y,
                            drv_diff_tau=d_t,
                            n_sims=n_sims,
                            seed=mc_seed,
                        )
                else:
                    in_yr_r = sdf[sdf["round_num"] <= r]
                    train_r = pd.concat([prior_df, in_yr_r], ignore_index=True)
                    if mode == "w_0.00":
                        mod_r = DynamicReversePLModel(
                            likelihood="reverse_pl",
                            backend="laplace",
                            sigma_rw=sigma_rw_yr,
                            eb_sigma_rw=False,
                            random_state=seed + yr * 100 + r,
                        ).fit(train_r, target_col="race_position")
                    else:
                        mod_r, _, _ = _fit_laplace_with_r1_testing_prior(
                            train_r,
                            yr,
                            sigma_rw=sigma_rw_yr,
                            y_test=y_test,
                            tau_test=tau_test,
                            drv_diff_test=d_y,
                            drv_diff_tau=d_t,
                            random_state=seed + yr * 100 + r,
                        )
                    fc = mod_r.simulate_championship_dynamic(
                        sdf, upto_round=r, n_sims=n_sims, rng=mc_seed
                    )

                wdc_sc = _score_with_hits(
                    fc.wdc_table, true_d_names, true_d_pts, true_d_ranks, id_col="Driver"
                )
                wdc_sc.update({"estimand": "wdc", "mode": mode, "year": yr, "round_r": r, "regime": regime})
                all_rows.append(wdc_sc)

                wcc_sc = _score_with_hits(
                    fc.wcc_table, true_c_names, true_c_pts, true_c_ranks, id_col="constructor_lineage_id"
                )
                wcc_sc.update({"estimand": "wcc", "mode": mode, "year": yr, "round_r": r, "regime": regime})
                all_rows.append(wcc_sc)

                if yr == 2026 and r == 0:
                    wcc_act_map = {c: int(rk) for c, rk in zip(true_c_names, true_c_ranks)}
                    wcc_pts_map = {c: float(pt) for c, pt in zip(true_c_names, true_c_pts)}
                    wdc_act_map = {d: int(rk) for d, rk in zip(true_d_names, true_d_ranks)}
                    wdc_pts_map = {d: float(pt) for d, pt in zip(true_d_names, true_d_pts)}

                    wt = fc.wcc_table.copy()
                    wt["pred_rank"] = np.arange(1, len(wt) + 1)
                    wt["actual_rank"] = wt["constructor_lineage_id"].map(wcc_act_map)
                    wt["actual_points"] = wt["constructor_lineage_id"].map(wcc_pts_map)
                    wt["pos_err"] = (wt["pred_rank"] - wt["actual_rank"]).abs()

                    dt = fc.wdc_table.copy()
                    dt["pred_rank"] = np.arange(1, len(dt) + 1)
                    dt["actual_rank"] = dt["Driver"].map(wdc_act_map)
                    dt["actual_points"] = dt["Driver"].map(wdc_pts_map)
                    dt["pos_err"] = (dt["pred_rank"] - dt["actual_rank"]).abs()

                    tables_2026_r0[mode] = {
                        "wcc": wt[
                            [
                                "pred_rank",
                                "actual_rank",
                                "pos_err",
                                "constructor_lineage_id",
                                "expected_final_points",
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
                                "actual_points",
                                "p_champion",
                                "p_top3",
                            ]
                        ].to_dict(orient="records"),
                    }

        print(f"  [{yr}] Done R0..R{max_rolling_round} across {len(modes)} modes (eb_rw={sigma_rw_yr:.2f})", flush=True)

    res_df = pd.DataFrame(all_rows)
    met_cols = [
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

    r0_eval = (
        res_df[(res_df["round_r"] == 0) & (res_df["year"].isin(EVAL_YEARS))]
        .groupby(["estimand", "mode"], as_index=False)[met_cols]
        .mean()
        .to_dict(orient="records")
    )
    r0_2026 = (
        res_df[(res_df["round_r"] == 0) & (res_df["year"] == 2026)]
        .groupby(["estimand", "mode"], as_index=False)[met_cols]
        .mean()
        .to_dict(orient="records")
    )
    rolling_eval = (
        res_df[res_df["year"].isin(EVAL_YEARS)]
        .groupby(["estimand", "round_r", "mode"], as_index=False)[met_cols]
        .mean()
        .to_dict(orient="records")
    )
    rolling_2026 = (
        res_df[res_df["year"] == 2026]
        .groupby(["estimand", "round_r", "mode"], as_index=False)[met_cols]
        .mean()
        .to_dict(orient="records")
    )

    # 2026 Bahrain testing constructor snapshot
    c26 = con_test[con_test["year"] == 2026].sort_values("test_long_run_pace_pct_delta").copy()
    keep_c26 = [
        c
        for c in (
            "constructor_lineage_id",
            "Team",
            "test_long_run_pace_pct_delta",
            "test_best_lap_pct_delta",
            "test_quali_pace_pct_delta",
            "test_tire_deg_delta",
            "test_consistency_pct_delta",
            "test_speed_trap_delta",
            "test_total_laps",
            "test_laps_z",
            "test_long_run_pace_pct_delta_t1",
            "test_long_run_pace_pct_delta_t2",
            "test_best_lap_pct_delta_t1",
            "test_best_lap_pct_delta_t2",
            "test_total_laps_t1",
            "test_total_laps_t2",
        )
        if c in c26.columns
    ]

    # Attach 2026 actual WCC rank for instant reading
    sdf26 = work[work["year"] == 2026]
    fin26 = build_ytd_ledger(sdf26, upto_round=int(sdf26["round_num"].max()))
    c26_pts = np.array([fin26.wcc_pts[c] for c in fin26.constructors], dtype=np.float64)
    c26_rnks = rank_with_countback(c26_pts, np.stack([fin26.wcc_pos_counts[c] for c in fin26.constructors], axis=0))
    c26["actual_2026_wcc_rank"] = c26["constructor_lineage_id"].map(dict(zip(fin26.constructors, c26_rnks.astype(int))))
    c26["actual_2026_wcc_points"] = c26["constructor_lineage_id"].map(dict(zip(fin26.constructors, c26_pts.astype(float))))

    payload = {
        "meta": {
            "n_sims": int(n_sims),
            "max_rolling_round": int(max_rolling_round),
            "eval_years": list(EVAL_YEARS),
            "stress_years": list(STRESS_YEARS),
            "composite_weights": COMPOSITE_WEIGHTS,
            "ross_2026_benchmark": ROSS_2026_BENCHMARK,
            "elapsed_s": round(time.time() - t_start, 2),
        },
        "raw_testing_correlations": raw_corrs,
        "prior_map_info": prior_map_info,
        "r0_eval_2023_2025": r0_eval,
        "r0_2026": r0_2026,
        "rolling_eval_2023_2025": rolling_eval,
        "rolling_2026": rolling_2026,
        "per_year_r0": res_df[res_df["round_r"] == 0].to_dict(orient="records"),
        "testing_2026_constructor_ranking": c26[keep_c26 + ["actual_2026_wcc_rank", "actual_2026_wcc_points"]].to_dict(
            orient="records"
        ),
        "tables_2026_r0": tables_2026_r0,
    }

    out_path = PATHS.root / "artifacts" / "preseason_testing_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_clean_for_json(payload), indent=2), encoding="utf-8")
    print(f"\nSaved benchmark -> {out_path} ({payload['meta']['elapsed_s']}s)", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal Pre-Testing (R0) vs Post-Testing (R0+) Benchmark")
    parser.add_argument("--n-sims", type=int, default=2000)
    parser.add_argument("--max-round", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_benchmark(n_sims=int(args.n_sims), max_rolling_round=int(args.max_round), seed=int(args.seed))


if __name__ == "__main__":
    main()
