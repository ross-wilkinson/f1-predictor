"""Causal 115-GP (2022-2026) benchmark for BayesianQualiGAMM & HorseshoeSplineAttritionModel.

Compares head-to-head against ``evaluate_models_causal`` baselines across:
  - ``quali``: BayesianQualiGAMM vs pooled_hierarchical_elasticnet, hierarchical_prior_baseline,
    attrition_pure_history, attrition_covariate
  - ``race`` (Pre-Quali): HorseshoeSplineAttritionModel vs pooled_hierarchical_elasticnet,
    hierarchical_prior_baseline, attrition_pure_history, attrition_covariate
  - ``race_post_quali``: HorseshoeSplineAttritionModel vs pooled_hierarchical_elasticnet,
    attrition_pure_history, attrition_covariate, quali_grid_baseline

Measures exact 68% HDI (0.6827) and 90% HDI empirical coverage, mean HDI width,
cohort cold-start coverage (2026 Madring debut circuit, 2026 Cadillac new entrant,
R1 cold starts), proper scoring rules, MCMC convergence diagnostics, and Regularized
Horseshoe shrinkage + nonlinear B-spline posterior mass.
"""

from __future__ import annotations

import os

os.environ["PYTENSOR_FLAGS"] = "cxx="

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from f1_predictor.config import PATHS
from f1_predictor.features.hierarchical import (
    compute_hierarchical_features,
    ensure_round_num_column,
)
from f1_predictor.models.attrition import (
    AttritionRaceForecast,
    resolve_race_timestamps,
    score_race_probabilities,
)
from f1_predictor.models.bayesian_gamm import (
    BayesianQualiGAMM,
    HorseshoeSplineAttritionModel,
)
from f1_predictor.models.evaluation import (
    PROB_METRIC_COLS,
    _resolve_race_masks,
    compute_weekend_ranking_metrics,
    evaluate_models_causal,
)

EVAL_YEARS = (2023, 2024, 2025)
STRESS_YEARS = (2026,)

COMPARISON_MODELS: dict[str, tuple[str, ...]] = {
    "quali": (
        "bayesian_quali_gamm",
        "hierarchical_prior_baseline",
        "pooled_hierarchical_elasticnet",
        "attrition_pure_history",
        "attrition_covariate",
    ),
    "race": (
        "horseshoe_spline_attrition",
        "pooled_hierarchical_elasticnet",
        "hierarchical_prior_baseline",
        "attrition_pure_history",
        "attrition_covariate",
    ),
    "race_post_quali": (
        "horseshoe_spline_attrition",
        "pooled_hierarchical_elasticnet",
        "attrition_pure_history",
        "attrition_covariate",
        "quali_grid_baseline",
    ),
}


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


def _compute_hdi_stats(df: pd.DataFrame, pos_col: str, lo_col: str, hi_col: str) -> dict[str, Any]:
    if len(df) == 0 or lo_col not in df.columns or hi_col not in df.columns or pos_col not in df.columns:
        return {"n_rows": 0, "coverage": None, "mean_width": None, "median_width": None}
    y = pd.to_numeric(df[pos_col], errors="coerce").to_numpy(dtype=np.float64)
    lo = pd.to_numeric(df[lo_col], errors="coerce").to_numpy(dtype=np.float64)
    hi = pd.to_numeric(df[hi_col], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    if not valid.any():
        return {"n_rows": 0, "coverage": None, "mean_width": None, "median_width": None}
    yv, lov, hiv = y[valid], lo[valid], hi[valid]
    covered = (yv >= lov - 1e-9) & (yv <= hiv + 1e-9)
    widths = hiv - lov
    return {
        "n_rows": int(valid.sum()),
        "coverage": float(np.mean(covered)),
        "mean_width": float(np.mean(widths)),
        "median_width": float(np.median(widths)),
    }


def _build_cohort_calibration(
    pred_df: pd.DataFrame,
    pos_col: str,
    lo68_col: str,
    hi68_col: str,
    lo90_col: str | None = None,
    hi90_col: str | None = None,
) -> dict[str, Any]:
    is_eval = pred_df["split"] == "eval"
    is_2026 = pred_df["split"] == "stress_test"
    is_madring = pred_df["circuit_key"].astype(str) == "madring"
    is_cadillac = pred_df["constructor_lineage_id"].astype(str) == "cadillac_2026"
    is_r1 = pd.to_numeric(pred_df["round_num"], errors="coerce") == 1
    pos_vals = pd.to_numeric(pred_df[pos_col], errors="coerce")

    cohorts: dict[str, pd.DataFrame] = {
        "eval_2023_2025": pred_df[is_eval],
        "stress_2026": pred_df[is_2026],
        "all_2023_2026": pred_df,
        "eval_2023_2025_R1": pred_df[is_eval & is_r1],
        "stress_2026_R1": pred_df[is_2026 & is_r1],
        "all_R1_cold_starts": pred_df[is_r1],
        "2026_madring_debut": pred_df[is_2026 & is_madring],
        "2026_cadillac_new_entrant": pred_df[is_2026 & is_cadillac],
        "2026_cadillac_R1": pred_df[is_2026 & is_cadillac & is_r1],
        "eval_top3_actual": pred_df[is_eval & (pos_vals <= 3)],
        "eval_backmarkers_p15plus": pred_df[is_eval & (pos_vals >= 15)],
    }

    out: dict[str, Any] = {}
    for cname, sub in cohorts.items():
        entry = {"hdi68": _compute_hdi_stats(sub, pos_col, lo68_col, hi68_col)}
        if lo90_col and hi90_col and lo90_col in sub.columns and hi90_col in sub.columns:
            entry["hdi90"] = _compute_hdi_stats(sub, pos_col, lo90_col, hi90_col)
        out[cname] = entry
    return out


def _summarize_bayesian_metrics(per_weekend: pd.DataFrame, model_name: str) -> dict[str, Any]:
    cols = [
        "mae",
        "spearman_rho",
        "kendall_tau",
        "mean_pos_error",
        "top3_hits",
        "top10_hits",
        "p1_hit",
    ] + list(PROB_METRIC_COLS)
    if "student_t_lpd" in per_weekend.columns:
        cols.append("student_t_lpd")
    if len(per_weekend) == 0:
        return {"model": model_name, "n_weekends": 0}
    row: dict[str, Any] = {
        "model": model_name,
        "n_weekends": int(per_weekend["spearman_rho"].count()),
    }
    for c in cols:
        if c in per_weekend.columns:
            vals = pd.to_numeric(per_weekend[c], errors="coerce").dropna()
            row[c] = float(vals.mean()) if len(vals) > 0 else None
    return row


def _extract_baseline_rows(summary_df: pd.DataFrame, keep_models: tuple[str, ...]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for mname in keep_models:
        sub = summary_df[summary_df["model"] == mname]
        if len(sub) == 0:
            continue
        rec = sub.iloc[0].to_dict()
        keep_keys = [
            "model",
            "n_weekends",
            "mae",
            "spearman_rho",
            "kendall_tau",
            "mean_pos_error",
            "top3_hits",
            "top10_hits",
            "p1_hit",
        ] + list(PROB_METRIC_COLS)
        rows.append({k: rec.get(k) for k in keep_keys if k in rec})
    return rows


def _run_bayesian_target(
    dataset: pd.DataFrame,
    target_kind: str,
    *,
    draws: int,
    tune: int,
    chains: int,
    target_accept: float,
    predict_n_sims: int,
) -> dict[str, Any]:
    print(f"\n=== Benchmarking target: {target_kind} ===", flush=True)
    t_base = time.time()
    baseline_bundle = evaluate_models_causal(
        dataset,
        target_kind=target_kind,  # type: ignore[arg-type]
        eval_years=EVAL_YEARS,
        stress_test_years=STRESS_YEARS,
    )
    print(f"  Baselines completed in {time.time() - t_base:.1f}s", flush=True)

    target_col = "quali_time_delta" if target_kind == "quali" else "race_position"
    pos_col = "quali_position" if target_kind == "quali" else "race_position"
    bayes_name = "bayesian_quali_gamm" if target_kind == "quali" else "horseshoe_spline_attrition"

    enriched = compute_hierarchical_features(dataset)
    enriched["round_num"] = ensure_round_num_column(enriched)
    if target_kind == "quali":
        keep_mask = pd.to_numeric(enriched[pos_col], errors="coerce").notna()
        df = enriched[keep_mask].copy()
    else:
        is_dns, is_classified = _resolve_race_masks(enriched)
        enriched = enriched.copy()
        enriched["_is_dns"] = is_dns
        enriched["_is_classified"] = is_classified
        pos_valid = pd.to_numeric(enriched[pos_col], errors="coerce").notna()
        df = enriched[pos_valid & (~enriched["_is_dns"])].copy()

    metric_rows: list[dict[str, Any]] = []
    pred_rows: list[pd.DataFrame] = []
    fold_diagnostics: dict[str, Any] = {}

    all_years = [(y, "eval") for y in EVAL_YEARS] + [(y, "stress_test") for y in STRESS_YEARS]
    for test_year, split_label in all_years:
        prior_df = df[df["year"].astype(int) < test_year].copy()
        test_df = df[df["year"].astype(int) == test_year].copy().reset_index(drop=True)
        if len(prior_df) < 15 or len(test_df) == 0:
            continue

        t0 = time.time()
        if target_kind == "quali":
            model = BayesianQualiGAMM(
                draws=draws,
                tune=tune,
                chains=chains,
                cores=1,
                target_accept=target_accept,
                predict_n_sims=predict_n_sims,
                random_state=42 + test_year,
            )
            model.fit(prior_df, target_col=target_col)
        else:
            ref_ts = resolve_race_timestamps(test_df).min()
            model = HorseshoeSplineAttritionModel(
                target_kind=target_kind,  # type: ignore[arg-type]
                draws=draws,
                tune=tune,
                chains=chains,
                cores=1,
                target_accept=target_accept,
                predict_n_sims=predict_n_sims,
                random_state=42 + test_year,
            )
            model.fit(
                prior_df,
                target_col=target_col,
                reference_date=ref_ts,
                reference_year=test_year,
            )
        fit_sec = time.time() - t0
        diag = model.get_diagnostics()
        diag["fit_seconds"] = round(fit_sec, 2)
        h_sum = model.get_feature_summary()
        fold_diagnostics[str(test_year)] = {
            "split": split_label,
            "diagnostics": diag,
            "m_eff_mean": h_sum.get("m_eff_mean"),
            "tau_mean": h_sum.get("tau_mean"),
            "n_design_columns": h_sum.get("n_columns"),
            "top_features": h_sum.get("top_features", [])[:12],
            "spline_features": h_sum.get("spline_features", []),
        }
        print(
            f"  [{target_kind} {test_year}] fit={fit_sec:.1f}s "
            f"rhat_max={diag.get('max_r_hat', float('nan')):.3f} ({diag.get('max_r_hat_var', '')}) "
            f"div={diag.get('n_divergences')} "
            f"m_eff={h_sum.get('m_eff_mean', 0.0):.2f}/{h_sum.get('n_columns', 0)}",
            flush=True,
        )

        # Simulate each weekend in test_year
        p_cols = [
            "expected_rank",
            "p_win",
            "p_top3",
            "p_top10",
            "p_top15",
            "rank_hdi_low",
            "rank_hdi_high",
            "rank_hdi90_low",
            "rank_hdi90_high",
            "rank_p10",
            "rank_p50",
            "rank_p90",
            "theta_hat",
            "theta_se",
        ]
        pred_buf: dict[str, np.ndarray] = {c: np.full(len(test_df), np.nan) for c in p_cols}
        wk_group_cols = ["round_num", "circuit_key"]
        for gkey, idx in test_df.groupby(wk_group_cols, sort=True).groups.items():
            r_num = int(gkey[0])
            ckey = str(gkey[1])
            idx_arr = np.asarray(list(idx), dtype=int)
            sub = test_df.iloc[idx_arr]
            seed = 42 + test_year * 1000 + r_num
            fc = model.simulate_weekend(
                sub, target_year=test_year, n_sims=predict_n_sims, rng=seed
            )
            dp = fc.driver_probs
            for c in p_cols:
                pred_buf[c][idx_arr] = dp[c].to_numpy(dtype=np.float64)

            sub_preds = dp["expected_rank"].to_numpy(dtype=np.float64)
            y_true = sub[target_col].to_numpy(dtype=np.float64) if target_col in sub.columns else np.full(len(sub), np.nan)
            act_pos = sub[pos_col].to_numpy(dtype=np.float64)
            m_all = dict(compute_weekend_ranking_metrics(y_true, sub_preds, act_pos))
            prob_sc = score_race_probabilities(fc, act_pos)
            m_all.update({c: prob_sc.get(c, np.nan) for c in PROB_METRIC_COLS})
            if target_kind == "quali":
                m_all["student_t_lpd"] = model.score_predictive_student_t(
                    sub, target_col=target_col, target_year=test_year, n_sims=1000, rng=seed
                )
            m_all.update(
                {
                    "model": bayes_name,
                    "year": test_year,
                    "round_num": r_num,
                    "circuit_key": ckey,
                    "eval_subset": "quali_all" if target_kind == "quali" else "all_starters",
                    "split": split_label,
                }
            )
            metric_rows.append(m_all)

            if target_kind != "quali" and "_is_classified" in sub.columns:
                cls_mask = sub["_is_classified"].to_numpy(dtype=bool)
                if int(cls_mask.sum()) >= 5:
                    sub_cls = sub.iloc[cls_mask]
                    cls_preds = sub_preds[cls_mask]
                    cls_ranks = (
                        pd.to_numeric(sub_cls[pos_col], errors="coerce")
                        .rank(method="first")
                        .to_numpy(dtype=np.float64)
                    )
                    m_cls = dict(compute_weekend_ranking_metrics(cls_ranks, cls_preds, cls_ranks))
                    fc_cls = AttritionRaceForecast(
                        driver_probs=dp.iloc[cls_mask].reset_index(drop=True),
                        sim_orders=fc.sim_orders,
                        sim_ranks=fc.sim_ranks,
                        theta_draws=fc.theta_draws[:, cls_mask] if fc.theta_draws is not None else None,
                        target_year=fc.target_year,
                        n_sims=fc.n_sims,
                    )
                    prob_cls = score_race_probabilities(fc_cls, cls_ranks)
                    m_cls.update({c: prob_cls.get(c, np.nan) for c in PROB_METRIC_COLS})
                    m_cls.update(
                        {
                            "model": bayes_name,
                            "year": test_year,
                            "round_num": r_num,
                            "circuit_key": ckey,
                            "eval_subset": "classified_finishers",
                            "split": split_label,
                        }
                    )
                    metric_rows.append(m_cls)

        keep_meta = list(
            dict.fromkeys(
                c
                for c in (
                    "year",
                    "round_num",
                    "circuit_key",
                    "Driver",
                    "Team",
                    "constructor_lineage_id",
                    pos_col,
                    target_col,
                )
                if c in test_df.columns
            )
        )
        yp = test_df[keep_meta].copy()
        yp["split"] = split_label
        for c in p_cols:
            yp[c] = pred_buf[c]
        pred_rows.append(yp)

    pw = pd.DataFrame(metric_rows)
    all_preds = pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()
    primary_subset = "quali_all" if target_kind == "quali" else "all_starters"

    eval_row = _summarize_bayesian_metrics(
        pw[(pw["split"] == "eval") & (pw["eval_subset"] == primary_subset)], bayes_name
    )
    stress_row = _summarize_bayesian_metrics(
        pw[(pw["split"] == "stress_test") & (pw["eval_subset"] == primary_subset)], bayes_name
    )

    keep_models = COMPARISON_MODELS[target_kind]
    eval_table = [eval_row] + _extract_baseline_rows(baseline_bundle.summary_table, keep_models)
    stress_table = [stress_row] + _extract_baseline_rows(baseline_bundle.stress_test_2026_summary, keep_models)

    eval_cls_table: list[dict[str, Any]] = []
    stress_cls_table: list[dict[str, Any]] = []
    if target_kind != "quali":
        eval_cls_row = _summarize_bayesian_metrics(
            pw[(pw["split"] == "eval") & (pw["eval_subset"] == "classified_finishers")], bayes_name
        )
        stress_cls_row = _summarize_bayesian_metrics(
            pw[(pw["split"] == "stress_test") & (pw["eval_subset"] == "classified_finishers")], bayes_name
        )
        eval_cls_table = [eval_cls_row] + _extract_baseline_rows(baseline_bundle.classified_summary_table, keep_models)
        stress_cls_table = [stress_cls_row] + _extract_baseline_rows(
            baseline_bundle.classified_stress_2026_summary, keep_models
        )

    # Head-to-head HDI calibration: Bayesian model vs Attrition baselines
    calibration: dict[str, Any] = {
        bayes_name: _build_cohort_calibration(
            all_preds,
            pos_col=pos_col,
            lo68_col="rank_hdi_low",
            hi68_col="rank_hdi_high",
            lo90_col="rank_hdi90_low",
            hi90_col="rank_hdi90_high",
        )
    }
    base_preds = baseline_bundle.predictions
    for amod in ("attrition_pure_history", "attrition_covariate"):
        lo_c = f"{amod}_rank_hdi_low"
        hi_c = f"{amod}_rank_hdi_high"
        if lo_c in base_preds.columns and hi_c in base_preds.columns:
            calibration[amod] = _build_cohort_calibration(
                base_preds,
                pos_col=pos_col,
                lo68_col=lo_c,
                hi68_col=hi_c,
            )

    print(
        f"  [{target_kind} SUMMARY 2023-2025] {bayes_name}: "
        f"rho={eval_row.get('spearman_rho', float('nan')):.4f} "
        f"brier_win={eval_row.get('brier_win', float('nan')):.4f} "
        f"hdi68={calibration[bayes_name]['eval_2023_2025']['hdi68']['coverage']:.3f} "
        f"(width={calibration[bayes_name]['eval_2023_2025']['hdi68']['mean_width']:.2f})",
        flush=True,
    )
    print(
        f"  [{target_kind} SUMMARY 2026]      {bayes_name}: "
        f"rho={stress_row.get('spearman_rho', float('nan')):.4f} "
        f"brier_win={stress_row.get('brier_win', float('nan')):.4f} "
        f"hdi68={calibration[bayes_name]['stress_2026']['hdi68']['coverage']:.3f} "
        f"(width={calibration[bayes_name]['stress_2026']['hdi68']['mean_width']:.2f})",
        flush=True,
    )

    return {
        "target_kind": target_kind,
        "bayesian_model": bayes_name,
        "eval_2023_2025": eval_table,
        "stress_2026": stress_table,
        "eval_2023_2025_classified": eval_cls_table,
        "stress_2026_classified": stress_cls_table,
        "hdi_calibration": calibration,
        "fold_diagnostics": fold_diagnostics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Bayesian GAMM & Horseshoe-Spline Attrition on 115 GPs.")
    parser.add_argument("--draws", type=int, default=600)
    parser.add_argument("--tune", type=int, default=600)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--target-accept", type=float, default=0.95)
    parser.add_argument("--predict-n-sims", type=int, default=2000)
    parser.add_argument(
        "--output",
        type=Path,
        default=PATHS.root / "artifacts" / "bayesian_gamm_benchmark.json",
    )
    args = parser.parse_args()

    dataset_path = PATHS.processed_dir / "f1_weekend_dataset.parquet"
    df = pd.read_parquet(dataset_path)
    n_gps = int(df.groupby(["year", "circuit_key"]).ngroups)
    print(f"Loaded {dataset_path.name}: {len(df)} rows, {n_gps} GPs", flush=True)

    t_start = time.time()
    results: dict[str, Any] = {
        "metadata": {
            "dataset": str(dataset_path),
            "n_rows": int(len(df)),
            "n_gps": n_gps,
            "eval_years": list(EVAL_YEARS),
            "stress_test_years": list(STRESS_YEARS),
            "sampler": "nutpie",
            "draws": args.draws,
            "tune": args.tune,
            "chains": args.chains,
            "target_accept": args.target_accept,
            "predict_n_sims": args.predict_n_sims,
            "pytensor_flags": os.environ.get("PYTENSOR_FLAGS", ""),
        },
        "targets": {},
    }

    for tk in ("quali", "race", "race_post_quali"):
        results["targets"][tk] = _run_bayesian_target(
            df,
            tk,
            draws=args.draws,
            tune=args.tune,
            chains=args.chains,
            target_accept=args.target_accept,
            predict_n_sims=args.predict_n_sims,
        )

    results["metadata"]["total_elapsed_seconds"] = round(time.time() - t_start, 2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_clean_for_json(results), indent=2), encoding="utf-8")
    print(f"\nSaved benchmark report to {args.output} ({results['metadata']['total_elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
