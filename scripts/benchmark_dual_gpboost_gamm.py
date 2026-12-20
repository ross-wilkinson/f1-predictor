"""Strictly causal 115-GP (2022-2026) ablation: Two-Stage GPBoost TreeSHAP -> Bayesian GAMM / Horseshoe-Attrition.

Uses the exact same dataset, folds, dual all_starters & classified_finishers scoring,
MCMC settings (draws=600, tune=600, chains=2, target_accept=0.95, predict_n_sims=2000),
and random seeds as ``scripts/benchmark_bayesian_gamm.py``.

Re-runs standalone ``BayesianQualiGAMM`` / ``HorseshoeSplineAttritionModel`` alongside
``GPBoostGuidedQualiGAMM`` / ``GPBoostGuidedHorseshoeAttrition`` inside the same fold
loop solely to compute exact weekend-level paired Wilcoxon signed-rank tests (since
``artifacts/bayesian_gamm_benchmark.json`` stores aggregates only), and cross-checks
the reproduced standalone aggregates against the saved JSON.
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
from scipy.stats import wilcoxon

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
from f1_predictor.models.dual_gpboost_gamm import (
    GPBoostGuidedHorseshoeAttrition,
    GPBoostGuidedQualiGAMM,
)
from f1_predictor.models.evaluation import (
    PROB_METRIC_COLS,
    _resolve_race_masks,
    compute_weekend_ranking_metrics,
    evaluate_models_causal,
)

EVAL_YEARS = (2023, 2024, 2025)
STRESS_YEARS = (2026,)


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
    lo68_col: str = "rank_hdi_low",
    hi68_col: str = "rank_hdi_high",
    lo90_col: str | None = "rank_hdi90_low",
    hi90_col: str | None = "rank_hdi90_high",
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
        "2026_madring_debut": pred_df[is_2026 & is_madring],
        "2026_cadillac_new_entrant": pred_df[is_2026 & is_cadillac],
        "2026_cadillac_R1": pred_df[is_2026 & is_cadillac & is_r1],
        "eval_backmarkers_p15plus": pred_df[is_eval & (pos_vals >= 15)],
    }

    out: dict[str, Any] = {}
    for cname, sub in cohorts.items():
        entry = {"hdi68": _compute_hdi_stats(sub, pos_col, lo68_col, hi68_col)}
        if lo90_col and hi90_col and lo90_col in sub.columns and hi90_col in sub.columns:
            entry["hdi90"] = _compute_hdi_stats(sub, pos_col, lo90_col, hi90_col)
        out[cname] = entry
    return out


def _summarize_metrics(per_weekend: pd.DataFrame, model_name: str) -> dict[str, Any]:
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


def _extract_baseline_row(summary_df: pd.DataFrame, model_name: str) -> dict[str, Any] | None:
    sub = summary_df[summary_df["model"] == model_name]
    if len(sub) == 0:
        return None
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
    return {k: rec.get(k) for k in keep_keys if k in rec}


def _paired_wilcoxon(
    pw_df: pd.DataFrame,
    model_a: str,
    model_b: str,
    *,
    split: str,
    eval_subset: str,
    metric: str,
) -> dict[str, Any] | None:
    if metric not in pw_df.columns:
        return None
    sub = pw_df[(pw_df["split"] == split) & (pw_df["eval_subset"] == eval_subset)]
    a = sub[sub["model"] == model_a][["year", "round_num", "circuit_key", metric]]
    b = sub[sub["model"] == model_b][["year", "round_num", "circuit_key", metric]]
    m = a.merge(b, on=["year", "round_num", "circuit_key"], suffixes=("_a", "_b")).dropna()
    if len(m) < 3:
        return None
    diffs = (m[f"{metric}_a"] - m[f"{metric}_b"]).to_numpy(dtype=np.float64)
    nonzero = diffs[np.abs(diffs) > 1e-12]
    p_val = float(wilcoxon(nonzero).pvalue) if len(nonzero) >= 3 else 1.0
    stat = float(wilcoxon(nonzero).statistic) if len(nonzero) >= 3 else 0.0
    return {
        "model_a": model_a,
        "model_b": model_b,
        "split": split,
        "eval_subset": eval_subset,
        "metric": metric,
        "n_weekends": int(len(m)),
        "mean_a": float(np.mean(m[f"{metric}_a"])),
        "mean_b": float(np.mean(m[f"{metric}_b"])),
        "mean_delta": float(np.mean(diffs)),
        "median_delta": float(np.median(diffs)),
        "frac_a_gt_b": float(np.mean(diffs > 0.0)),
        "wilcoxon_stat": stat,
        "wilcoxon_p": p_val,
    }


def _score_model_year(
    model: Any,
    model_name: str,
    test_df: pd.DataFrame,
    *,
    test_year: int,
    split_label: str,
    target_kind: str,
    target_col: str,
    pos_col: str,
    predict_n_sims: int,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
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
    metric_rows: list[dict[str, Any]] = []

    wk_group_cols = ["round_num", "circuit_key"]
    for gkey, idx in test_df.groupby(wk_group_cols, sort=True).groups.items():
        r_num = int(gkey[0])
        ckey = str(gkey[1])
        idx_arr = np.asarray(list(idx), dtype=int)
        sub = test_df.iloc[idx_arr]
        seed = 42 + test_year * 1000 + r_num
        fc = model.simulate_weekend(sub, target_year=test_year, n_sims=predict_n_sims, rng=seed)
        dp = fc.driver_probs
        for c in p_cols:
            pred_buf[c][idx_arr] = dp[c].to_numpy(dtype=np.float64)

        sub_preds = dp["expected_rank"].to_numpy(dtype=np.float64)
        y_true = (
            sub[target_col].to_numpy(dtype=np.float64)
            if target_col in sub.columns
            else np.full(len(sub), np.nan)
        )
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
                "model": model_name,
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
                        "model": model_name,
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
    return metric_rows, yp


def _run_target(
    dataset: pd.DataFrame,
    target_kind: str,
    *,
    draws: int,
    tune: int,
    chains: int,
    target_accept: float,
    predict_n_sims: int,
    top_k_interactions: int,
    p0_int: float,
    saved_standalone: dict[str, Any] | None,
) -> dict[str, Any]:
    print(f"\n=== Two-Stage Causal Ablation: {target_kind} ===", flush=True)
    t_base = time.time()
    baseline_bundle = evaluate_models_causal(
        dataset,
        target_kind=target_kind,  # type: ignore[arg-type]
        eval_years=EVAL_YEARS,
        stress_test_years=STRESS_YEARS,
    )
    print(f"  [{target_kind}] Baselines completed in {time.time() - t_base:.1f}s", flush=True)

    target_col = "quali_time_delta" if target_kind == "quali" else "race_position"
    pos_col = "quali_position" if target_kind == "quali" else "race_position"
    standalone_name = "bayesian_quali_gamm" if target_kind == "quali" else "horseshoe_spline_attrition"
    dual_name = "dual_gpboost_gamm"
    primary_subset = "quali_all" if target_kind == "quali" else "all_starters"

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
    dual_preds: list[pd.DataFrame] = []
    standalone_preds: list[pd.DataFrame] = []
    fold_records: dict[str, Any] = {}

    all_years = [(y, "eval") for y in EVAL_YEARS] + [(y, "stress_test") for y in STRESS_YEARS]
    for test_year, split_label in all_years:
        prior_df = df[df["year"].astype(int) < test_year].copy()
        test_df = df[df["year"].astype(int) == test_year].copy().reset_index(drop=True)
        if len(prior_df) < 15 or len(test_df) == 0:
            continue

        # 1) Standalone baseline (re-run with exact same seed for paired Wilcoxon)
        t0 = time.time()
        if target_kind == "quali":
            st_model: Any = BayesianQualiGAMM(
                draws=draws,
                tune=tune,
                chains=chains,
                cores=1,
                target_accept=target_accept,
                predict_n_sims=predict_n_sims,
                random_state=42 + test_year,
            )
            st_model.fit(prior_df, target_col=target_col)
        else:
            ref_ts = resolve_race_timestamps(test_df).min()
            st_model = HorseshoeSplineAttritionModel(
                target_kind=target_kind,  # type: ignore[arg-type]
                draws=draws,
                tune=tune,
                chains=chains,
                cores=1,
                target_accept=target_accept,
                predict_n_sims=predict_n_sims,
                random_state=42 + test_year,
            )
            st_model.fit(prior_df, target_col=target_col, reference_date=ref_ts, reference_year=test_year)
        st_sec = time.time() - t0
        st_rows, st_yp = _score_model_year(
            st_model,
            standalone_name,
            test_df,
            test_year=test_year,
            split_label=split_label,
            target_kind=target_kind,
            target_col=target_col,
            pos_col=pos_col,
            predict_n_sims=predict_n_sims,
        )
        metric_rows.extend(st_rows)
        standalone_preds.append(st_yp)

        # 2) Two-Stage GPBoost TreeSHAP -> Bayesian GAMM / Horseshoe-Attrition
        t1 = time.time()
        if target_kind == "quali":
            du_model: Any = GPBoostGuidedQualiGAMM(
                top_k_interactions=top_k_interactions,
                p0_int=p0_int,
                draws=draws,
                tune=tune,
                chains=chains,
                cores=1,
                target_accept=target_accept,
                predict_n_sims=predict_n_sims,
                random_state=42 + test_year,
            )
            du_model.fit(prior_df, target_col=target_col)
        else:
            ref_ts = resolve_race_timestamps(test_df).min()
            du_model = GPBoostGuidedHorseshoeAttrition(
                target_kind=target_kind,  # type: ignore[arg-type]
                top_k_interactions=top_k_interactions,
                p0_int=p0_int,
                draws=draws,
                tune=tune,
                chains=chains,
                cores=1,
                target_accept=target_accept,
                predict_n_sims=predict_n_sims,
                random_state=42 + test_year,
            )
            du_model.fit(prior_df, target_col=target_col, reference_date=ref_ts, reference_year=test_year)
        du_sec = time.time() - t1
        du_rows, du_yp = _score_model_year(
            du_model,
            dual_name,
            test_df,
            test_year=test_year,
            split_label=split_label,
            target_kind=target_kind,
            target_col=target_col,
            pos_col=pos_col,
            predict_n_sims=predict_n_sims,
        )
        metric_rows.extend(du_rows)
        dual_preds.append(du_yp)

        st_diag = st_model.get_diagnostics()
        st_diag["fit_seconds"] = round(st_sec, 2)
        du_diag = du_model.get_diagnostics()
        du_diag["fit_seconds"] = round(du_sec, 2)
        du_h = du_model.get_feature_summary()
        du_int = du_model.get_interaction_summary()
        fold_records[str(test_year)] = {
            "split": split_label,
            "standalone_diagnostics": st_diag,
            "dual_diagnostics": du_diag,
            "m_eff_main_mean": du_h.get("m_eff_mean"),
            "tau_main_mean": du_h.get("tau_mean"),
            "m_eff_int_mean": du_int.get("m_eff_int_mean"),
            "tau_int_mean": du_int.get("tau_int_mean"),
            "c_int_mean": du_int.get("c_int_mean"),
            "discovered_interactions": du_model.discovered_interactions_,
            "interaction_posterior": du_int.get("interactions", []),
        }
        print(
            f"  [{target_kind} {test_year}] st={st_sec:.1f}s (rhat={st_diag.get('max_r_hat', float('nan')):.3f}) "
            f"| dual={du_sec:.1f}s (rhat={du_diag.get('max_r_hat', float('nan')):.3f} div={du_diag.get('n_divergences')} "
            f"m_eff_main={du_h.get('m_eff_mean', 0.0):.2f} m_eff_int={du_int.get('m_eff_int_mean', 0.0):.2f}/{du_int.get('n_interactions', 0)})",
            flush=True,
        )

    pw_new = pd.DataFrame(metric_rows)
    pw_all = pd.concat([pw_new, baseline_bundle.per_weekend_metrics], ignore_index=True)
    dual_pred_df = pd.concat(dual_preds, ignore_index=True) if dual_preds else pd.DataFrame()
    st_pred_df = pd.concat(standalone_preds, ignore_index=True) if standalone_preds else pd.DataFrame()

    # Build summary tables
    def _table_for(split_lbl: str, subset_lbl: str, base_df: pd.DataFrame) -> list[dict[str, Any]]:
        rows = [
            _summarize_metrics(
                pw_new[(pw_new["split"] == split_lbl) & (pw_new["eval_subset"] == subset_lbl) & (pw_new["model"] == dual_name)],
                dual_name,
            ),
            _summarize_metrics(
                pw_new[(pw_new["split"] == split_lbl) & (pw_new["eval_subset"] == subset_lbl) & (pw_new["model"] == standalone_name)],
                standalone_name,
            ),
        ]
        # Attach saved standalone reference row for explicit auditability
        if saved_standalone is not None:
            key_map = {
                ("eval", primary_subset): "eval_2023_2025",
                ("stress_test", primary_subset): "stress_2026",
                ("eval", "classified_finishers"): "eval_2023_2025_classified",
                ("stress_test", "classified_finishers"): "stress_2026_classified",
            }
            skey = key_map.get((split_lbl, subset_lbl))
            if skey and skey in saved_standalone:
                for rec in saved_standalone[skey]:
                    if rec.get("model") == standalone_name:
                        ref_copy = dict(rec)
                        ref_copy["model"] = f"{standalone_name}_saved_ref"
                        rows.append(ref_copy)
                        break

        base_keep = ["pooled_hierarchical_elasticnet", "hierarchical_prior_baseline", "attrition_pure_history", "attrition_covariate"]
        if target_kind == "race_post_quali":
            base_keep.append("quali_grid_baseline")
        for mname in base_keep:
            br = _extract_baseline_row(base_df, mname)
            if br is not None:
                rows.append(br)
        return rows

    eval_table = _table_for("eval", primary_subset, baseline_bundle.summary_table)
    stress_table = _table_for("stress_test", primary_subset, baseline_bundle.stress_test_2026_summary)
    eval_cls_table = (
        _table_for("eval", "classified_finishers", baseline_bundle.classified_summary_table)
        if target_kind != "quali"
        else []
    )
    stress_cls_table = (
        _table_for("stress_test", "classified_finishers", baseline_bundle.classified_stress_2026_summary)
        if target_kind != "quali"
        else []
    )

    # Paired Wilcoxon signed-rank tests
    wilcoxon_tests: list[dict[str, Any]] = []
    subsets = [primary_subset] + (["classified_finishers"] if target_kind != "quali" else [])
    metrics_vs_st = ["spearman_rho", "order_log_score", "brier_win", "mean_pos_error"]
    if target_kind == "quali":
        metrics_vs_st.append("student_t_lpd")
    for sp_lbl in ("eval", "stress_test"):
        for sub_lbl in subsets:
            for met in metrics_vs_st:
                wt = _paired_wilcoxon(pw_all, dual_name, standalone_name, split=sp_lbl, eval_subset=sub_lbl, metric=met)
                if wt is not None:
                    wilcoxon_tests.append(wt)
            for met in ("spearman_rho", "mean_pos_error"):
                wt = _paired_wilcoxon(
                    pw_all, dual_name, "pooled_hierarchical_elasticnet", split=sp_lbl, eval_subset=sub_lbl, metric=met
                )
                if wt is not None:
                    wilcoxon_tests.append(wt)

    calibration = {
        dual_name: _build_cohort_calibration(dual_pred_df, pos_col=pos_col),
        standalone_name: _build_cohort_calibration(st_pred_df, pos_col=pos_col),
    }

    # Check reproduction fidelity against saved bayesian_gamm_benchmark.json
    repro_check: dict[str, Any] = {}
    if saved_standalone is not None:
        for split_lbl, skey in (("eval", "eval_2023_2025"), ("stress_test", "stress_2026")):
            saved_rows = [r for r in saved_standalone.get(skey, []) if r.get("model") == standalone_name]
            new_row = _summarize_metrics(
                pw_new[(pw_new["split"] == split_lbl) & (pw_new["eval_subset"] == primary_subset) & (pw_new["model"] == standalone_name)],
                standalone_name,
            )
            if saved_rows:
                sr = saved_rows[0]
                repro_check[skey] = {
                    "delta_spearman_rho": (new_row.get("spearman_rho") or 0.0) - (sr.get("spearman_rho") or 0.0),
                    "delta_order_log_score": (new_row.get("order_log_score") or 0.0) - (sr.get("order_log_score") or 0.0),
                    "delta_brier_win": (new_row.get("brier_win") or 0.0) - (sr.get("brier_win") or 0.0),
                }

    du_ev = eval_table[0]
    st_ev = eval_table[1]
    print(
        f"  [{target_kind} DONE 2023-2025] dual rho={du_ev.get('spearman_rho', float('nan')):.4f} "
        f"(st={st_ev.get('spearman_rho', float('nan')):.4f}) "
        f"OLS={du_ev.get('order_log_score', float('nan')):.3f} (st={st_ev.get('order_log_score', float('nan')):.3f})",
        flush=True,
    )

    return {
        "target_kind": target_kind,
        "standalone_model": standalone_name,
        "dual_model": dual_name,
        "eval_2023_2025": eval_table,
        "stress_2026": stress_table,
        "eval_2023_2025_classified": eval_cls_table,
        "stress_2026_classified": stress_cls_table,
        "paired_wilcoxon": wilcoxon_tests,
        "hdi_calibration": calibration,
        "standalone_reproduction_check": repro_check,
        "fold_records": fold_records,
    }


def _merge_partial_reports(input_paths: list[Path], output_path: Path) -> None:
    merged_targets: dict[str, Any] = {}
    meta: dict[str, Any] = {}
    total_sec = 0.0
    for p in input_paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not meta:
            meta = dict(data.get("metadata", {}))
        total_sec += float(data.get("metadata", {}).get("total_elapsed_seconds", 0.0))
        merged_targets.update(data.get("targets", {}))
    ordered_targets = {k: merged_targets[k] for k in ("quali", "race", "race_post_quali") if k in merged_targets}
    for k, v in merged_targets.items():
        if k not in ordered_targets:
            ordered_targets[k] = v
    meta["targets_included"] = list(ordered_targets.keys())
    meta["sum_worker_elapsed_seconds"] = round(total_sec, 2)
    meta["merged_from"] = [str(p) for p in input_paths]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(_clean_for_json({"metadata": meta, "targets": ordered_targets}), indent=2), encoding="utf-8")
    print(f"Merged {len(ordered_targets)} targets into {output_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal 115-GP Two-Stage GPBoost -> Bayesian GAMM / Attrition ablation.")
    parser.add_argument("--targets", type=str, default="quali,race,race_post_quali")
    parser.add_argument("--draws", type=int, default=600)
    parser.add_argument("--tune", type=int, default=600)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--target-accept", type=float, default=0.95)
    parser.add_argument("--predict-n-sims", type=int, default=2000)
    parser.add_argument("--top-k-interactions", type=int, default=6)
    parser.add_argument("--p0-int", type=float, default=1.5)
    parser.add_argument(
        "--saved-standalone-json",
        type=Path,
        default=PATHS.root / "artifacts" / "bayesian_gamm_benchmark.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PATHS.root / "artifacts" / "dual_gpboost_gamm_benchmark.json",
    )
    parser.add_argument("--merge-inputs", type=str, default="")
    args = parser.parse_args()

    if args.merge_inputs.strip():
        in_paths = [Path(s.strip()) for s in args.merge_inputs.split(",") if s.strip()]
        _merge_partial_reports(in_paths, args.output)
        return

    dataset_path = PATHS.processed_dir / "f1_weekend_dataset.parquet"
    df = pd.read_parquet(dataset_path)
    n_gps = int(df.groupby(["year", "circuit_key"]).ngroups)
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    print(f"Loaded {dataset_path.name}: {len(df)} rows, {n_gps} GPs | targets={targets}", flush=True)

    saved_data: dict[str, Any] | None = None
    if args.saved_standalone_json.exists():
        saved_data = json.loads(args.saved_standalone_json.read_text(encoding="utf-8"))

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
            "top_k_interactions": args.top_k_interactions,
            "p0_int": args.p0_int,
            "pytensor_flags": os.environ.get("PYTENSOR_FLAGS", ""),
            "saved_standalone_json": str(args.saved_standalone_json),
        },
        "targets": {},
    }

    for tk in targets:
        saved_tk = saved_data.get("targets", {}).get(tk) if saved_data else None
        results["targets"][tk] = _run_target(
            df,
            tk,
            draws=args.draws,
            tune=args.tune,
            chains=args.chains,
            target_accept=args.target_accept,
            predict_n_sims=args.predict_n_sims,
            top_k_interactions=args.top_k_interactions,
            p0_int=args.p0_int,
            saved_standalone=saved_tk,
        )

    results["metadata"]["total_elapsed_seconds"] = round(time.time() - t_start, 2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_clean_for_json(results), indent=2), encoding="utf-8")
    print(f"\nSaved dual ablation report to {args.output} ({results['metadata']['total_elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
