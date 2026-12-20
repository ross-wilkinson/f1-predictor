"""Full 115-GP (2022-2026) causal benchmark for Stage-1 RE-Debiased Encoders -> Stage-2 Dynamic State-Space Reverse-PL.

Evaluates strictly causally (train_year < test_year + online round-by-round filtering):
1. Single-weekend targets (`quali`, `race`, `race_post_quali`, dual `all_starters` & `classified_finishers`):
   - `dynamic_rpl_pure`: Dynamic State-Space Reverse-PL alone (no Stage-1 features)
   - `dynamic_rpl_linear_s1`: Stage-1 OOF Linear `fixed_only` -> Dynamic Reverse-PL
   - `dynamic_rpl_gpboost_s1`: Stage-1 OOF GPBoost `fixed_only` -> Dynamic Reverse-PL
   - `dynamic_fpl_gpboost_s1`: Forward-PL sanity ablation with Stage-1 GPBoost `fixed_only`
   Head-to-head against `evaluate_models_causal` champions (with exact weekend-level paired
   Wilcoxon signed-rank p-values) plus saved `bayesian_quali_gamm`, `horseshoe_spline_attrition`,
   and `dual_gpboost_gamm` reference summaries. Reports empirical 68% & 90% HDI calibration.

2. Championship Estimands 4 & 5 (`wdc`, `wcc`, rolling EVERY round r=0..R-1 across 2023-2026):
   - `dynamic_rpl_championship`: Dynamic State-Space Reverse-PL Posterior MC (sigma_team_wk=0.0)
   - `dynamic_rpl_championship_wk`: Diagnostic with transient team/driver weekend shocks (0.20 / 0.10)
   Head-to-head against `attrition_hierarchical_correlated`, `attrition_pure_history_iid`,
   and `naive_ytd_pace`.

3. Full PyMC + `nutpie` NUTS verification on key causal checkpoints:
   - End of 2022, 2023, 2024, 2025 + mid-season 2025 R12 & 2026 R12 (pure dynamic Reverse-PL)
   - End of 2025 `race_post_quali` with Stage-1 GPBoost `fixed_only` (to verify `beta_s1` posterior)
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
from f1_predictor.models.attrition import AttritionRaceForecast
from f1_predictor.models.championship import (
    KEY_CHECKPOINTS,
    _score_championship_table,
    build_ytd_ledger,
    evaluate_championship_backtest,
    rank_with_countback,
)
from f1_predictor.models.dynamic_pl import (
    DynamicReversePLModel,
    generate_causal_stage1_scores,
    score_dynamic_race_probabilities,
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


def _paired_wilcoxon(
    pw_df: pd.DataFrame,
    model_a: str,
    model_b: str,
    metric: str,
    *,
    eval_subset: str,
    split: str,
) -> dict[str, Any]:
    sub = pw_df[(pw_df["eval_subset"] == eval_subset) & (pw_df["split"] == split)]
    a = sub[sub["model"] == model_a][["year", "round_num", metric]].rename(columns={metric: "val_a"})
    b = sub[sub["model"] == model_b][["year", "round_num", metric]].rename(columns={metric: "val_b"})
    merged = a.merge(b, on=["year", "round_num"], how="inner")
    va = pd.to_numeric(merged["val_a"], errors="coerce").to_numpy(dtype=np.float64)
    vb = pd.to_numeric(merged["val_b"], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(va) & np.isfinite(vb)
    if int(valid.sum()) < 5:
        return {"n": int(valid.sum()), "mean_a": None, "mean_b": None, "delta": None, "p_value": None}
    diffs = va[valid] - vb[valid]
    if np.allclose(diffs, 0.0):
        pval = 1.0
    else:
        try:
            pval = float(wilcoxon(diffs, zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:
            pval = 1.0
    return {
        "n": int(valid.sum()),
        "mean_a": float(np.mean(va[valid])),
        "mean_b": float(np.mean(vb[valid])),
        "delta": float(np.mean(diffs)),
        "p_value": pval,
    }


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


def _load_saved_reference_rows(target_kind: str, split_key: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    gamm_path = PATHS.root / "artifacts" / "bayesian_gamm_benchmark.json"
    if gamm_path.exists():
        data = json.loads(gamm_path.read_text(encoding="utf-8"))
        tk = data.get("targets", {}).get(target_kind, {})
        bname = tk.get("bayesian_model")
        for r in tk.get(split_key, []):
            if r.get("model") == bname:
                rec = dict(r)
                rec["source"] = "saved_bayesian_gamm_benchmark"
                rows.append(rec)

    dual_path = PATHS.root / "artifacts" / "dual_gpboost_gamm_benchmark.json"
    if dual_path.exists():
        data = json.loads(dual_path.read_text(encoding="utf-8"))
        tk = data.get("targets", {}).get(target_kind, {})
        for r in tk.get(split_key, []):
            m = str(r.get("model", ""))
            if m.startswith("dual_") or m.startswith("gpboost_guided_"):
                rec = dict(r)
                rec["source"] = "saved_dual_gpboost_gamm_benchmark"
                rows.append(rec)
    return rows


def _run_single_weekend_target(
    dataset: pd.DataFrame,
    target_kind: str,
    *,
    predict_n_sims: int,
    eb_every_round: bool,
) -> dict[str, Any]:
    print(f"\n=== Single-Weekend Dynamic PL Target: {target_kind} ===", flush=True)
    t_base = time.time()
    baseline_bundle = evaluate_models_causal(
        dataset,
        target_kind=target_kind,  # type: ignore[arg-type]
        eval_years=EVAL_YEARS,
        stress_test_years=STRESS_YEARS,
    )
    print(f"  Baselines completed in {time.time() - t_base:.1f}s", flush=True)

    pos_col = "quali_position" if target_kind == "quali" else "race_position"
    target_col = "quali_time_delta" if target_kind == "quali" else "race_position"
    primary_subset = "quali_all" if target_kind == "quali" else "all_starters"

    enriched = compute_hierarchical_features(dataset)
    enriched["round_num"] = ensure_round_num_column(enriched).astype(int)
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

    # Dynamic model configurations
    dyn_specs: list[tuple[str, str, str | None]] = [
        ("dynamic_rpl_pure", "reverse_pl", None),
        ("dynamic_rpl_linear_s1", "reverse_pl", "s1_linear"),
        ("dynamic_rpl_gpboost_s1", "reverse_pl", "s1_gpboost"),
        ("dynamic_fpl_gpboost_s1", "forward_pl", "s1_gpboost"),
    ]

    all_years = [(y, "eval") for y in EVAL_YEARS] + [(y, "stress_test") for y in STRESS_YEARS]
    metric_rows: list[dict[str, Any]] = []
    pred_store: dict[str, list[pd.DataFrame]] = {spec[0]: [] for spec in dyn_specs}
    stage1_meta: dict[str, Any] = {}
    stage2_meta: dict[str, Any] = {spec[0]: {} for spec in dyn_specs}

    for test_year, split_label in all_years:
        prior_df = df[df["year"].astype(int) < test_year].copy().reset_index(drop=True)
        test_df = df[df["year"].astype(int) == test_year].copy().reset_index(drop=True)
        if len(prior_df) < 15 or len(test_df) == 0:
            continue

        # 1. Generate strictly causal OOF Stage-1 scores on prior_df and forward scores on test_df
        t_s1 = time.time()
        z_tr_lin, z_te_lin, meta_lin = generate_causal_stage1_scores(
            prior_df,
            test_df,
            target_kind=target_kind,  # type: ignore[arg-type]
            encoder="linear_fixed_only",
            random_state=42 + test_year,
        )
        z_tr_gpb, z_te_gpb, meta_gpb = generate_causal_stage1_scores(
            prior_df,
            test_df,
            target_kind=target_kind,  # type: ignore[arg-type]
            encoder="gpboost_fixed_only",
            random_state=42 + test_year,
        )
        prior_df["s1_linear"] = z_tr_lin
        test_df["s1_linear"] = z_te_lin
        prior_df["s1_gpboost"] = z_tr_gpb
        test_df["s1_gpboost"] = z_te_gpb
        stage1_meta[str(test_year)] = {
            "elapsed_s": round(time.time() - t_s1, 2),
            "linear_fixed_only": meta_lin,
            "gpboost_fixed_only": meta_gpb,
        }
        print(
            f"  [{target_kind} {test_year}] Stage-1 OOF ({stage1_meta[str(test_year)]['elapsed_s']}s): "
            f"lin_corr={meta_lin['corr_with_neg_pos_train_oof']}/{meta_lin['corr_with_neg_pos_test']} "
            f"gpb_corr={meta_gpb['corr_with_neg_pos_train_oof']}/{meta_gpb['corr_with_neg_pos_test']}",
            flush=True,
        )

        # Combine prior_df + test_df once for strict round-by-round slicing: (year < test_year) | ((year == test_year) & (round_num < r))
        uniq_rounds = sorted(int(r) for r in test_df["round_num"].unique())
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
            "theta_hat",
            "theta_se",
        ]

        for model_name, lik, s1_col in dyn_specs:
            t_m = time.time()
            # Optionally tune sigma_rw via exact Laplace LML strictly on prior_df (year < test_year)
            m_seed = DynamicReversePLModel(
                likelihood=lik,  # type: ignore[arg-type]
                backend="laplace",
                eb_sigma_rw=True,
                stage1_col=s1_col,
                predict_n_sims=predict_n_sims,
                random_state=42 + test_year,
            ).fit(prior_df, target_col=pos_col)
            sigma_rw_season = float(m_seed.effective_sigma_rw_)
            beta_list: list[float] = []
            rw_list: list[float] = []

            pred_buf: dict[str, np.ndarray] = {c: np.full(len(test_df), np.nan) for c in p_cols}
            for r_num in uniq_rounds:
                in_yr_past = test_df[test_df["round_num"] < r_num]
                hist_r = pd.concat([prior_df, in_yr_past], ignore_index=True) if len(in_yr_past) > 0 else prior_df
                idx_arr = np.flatnonzero(test_df["round_num"].to_numpy(dtype=int) == r_num)
                sub = test_df.iloc[idx_arr]
                ckey = str(sub["circuit_key"].iloc[0])

                if r_num == uniq_rounds[0] and not eb_every_round:
                    mod = m_seed
                else:
                    mod = DynamicReversePLModel(
                        likelihood=lik,  # type: ignore[arg-type]
                        backend="laplace",
                        sigma_rw=sigma_rw_season,
                        eb_sigma_rw=eb_every_round,
                        stage1_col=s1_col,
                        predict_n_sims=predict_n_sims,
                        random_state=42 + test_year * 1000 + r_num,
                    ).fit(hist_r, target_col=pos_col)

                rw_list.append(float(mod.effective_sigma_rw_))
                if s1_col is not None:
                    beta_list.append(float(mod.beta_s1_hat_))

                seed = 42 + test_year * 1000 + r_num
                fc = mod.simulate_next_race(
                    sub,
                    target_year=test_year,
                    target_round=r_num,
                    n_sims=predict_n_sims,
                    rng=seed,
                )
                dp = fc.driver_probs
                for c in p_cols:
                    pred_buf[c][idx_arr] = dp[c].to_numpy(dtype=np.float64)

                sub_preds = dp["expected_rank"].to_numpy(dtype=np.float64)
                y_true = sub[target_col].to_numpy(dtype=np.float64) if target_col in sub.columns else np.full(len(sub), np.nan)
                act_pos = sub[pos_col].to_numpy(dtype=np.float64)
                m_all = dict(compute_weekend_ranking_metrics(y_true, sub_preds, act_pos))
                prob_sc = score_dynamic_race_probabilities(fc, act_pos, likelihood=lik)  # type: ignore[arg-type]
                m_all.update({c: prob_sc.get(c, np.nan) for c in PROB_METRIC_COLS})
                m_all.update(
                    {
                        "model": model_name,
                        "year": test_year,
                        "round_num": r_num,
                        "circuit_key": ckey,
                        "eval_subset": primary_subset,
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
                        prob_cls = score_dynamic_race_probabilities(fc_cls, cls_ranks, likelihood=lik)  # type: ignore[arg-type]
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

            stage2_meta[model_name][str(test_year)] = {
                "elapsed_s": round(time.time() - t_m, 2),
                "sigma_rw_mean": float(np.mean(rw_list)),
                "sigma_rw_seed_eb": sigma_rw_season,
                "beta_s1_mean": float(np.mean(beta_list)) if beta_list else None,
                "beta_s1_first": beta_list[0] if beta_list else None,
                "beta_s1_last": beta_list[-1] if beta_list else None,
            }

            keep_meta = [
                c
                for c in ("year", "round_num", "circuit_key", "Driver", "Team", "constructor_lineage_id", pos_col)
                if c in test_df.columns
            ]
            yp = test_df[keep_meta].copy()
            yp["split"] = split_label
            for c in p_cols:
                yp[c] = pred_buf[c]
            pred_store[model_name].append(yp)

        print(
            f"  [{target_kind} {test_year}] Dynamic online fits done: "
            + ", ".join(
                f"{m}({stage2_meta[m][str(test_year)]['elapsed_s']}s, rw={stage2_meta[m][str(test_year)]['sigma_rw_mean']:.2f}"
                + (
                    f", b={stage2_meta[m][str(test_year)]['beta_s1_mean']:.2f})"
                    if stage2_meta[m][str(test_year)]["beta_s1_mean"] is not None
                    else ")"
                )
                for m, _, _ in dyn_specs
            ),
            flush=True,
        )

    pw_dyn = pd.DataFrame(metric_rows)
    # Harmonize baseline per_weekend_metrics columns for exact paired Wilcoxon
    base_pw = baseline_bundle.per_weekend_metrics.copy()
    if "split" not in base_pw.columns:
        base_pw["split"] = np.where(base_pw["year"].isin(STRESS_YEARS), "stress_test", "eval")
    if "eval_subset" not in base_pw.columns:
        base_pw["eval_subset"] = primary_subset
    pw_all = pd.concat([pw_dyn, base_pw], ignore_index=True, sort=False)

    base_keep = (
        "pooled_hierarchical_elasticnet",
        "hierarchical_prior_baseline",
        "attrition_pure_history",
        "attrition_covariate",
    ) + (("quali_grid_baseline",) if target_kind == "race_post_quali" else ())

    def _assemble_table(subset_name: str, split_name: str, base_sum: pd.DataFrame, ref_key: str | None) -> list[dict[str, Any]]:
        rows = [
            _summarize_metrics(
                pw_dyn[(pw_dyn["model"] == m) & (pw_dyn["eval_subset"] == subset_name) & (pw_dyn["split"] == split_name)],
                m,
            )
            for m, _, _ in dyn_specs
        ]
        for bm in base_keep:
            br = _extract_baseline_row(base_sum, bm)
            if br is not None:
                rows.append(br)
        if ref_key is not None:
            rows.extend(_load_saved_reference_rows(target_kind, ref_key))
        return rows

    eval_table = _assemble_table(primary_subset, "eval", baseline_bundle.summary_table, "eval_2023_2025")
    stress_table = _assemble_table(primary_subset, "stress_test", baseline_bundle.stress_test_2026_summary, "stress_2026")
    eval_cls_table: list[dict[str, Any]] = []
    stress_cls_table: list[dict[str, Any]] = []
    if target_kind != "quali":
        eval_cls_table = _assemble_table(
            "classified_finishers", "eval", baseline_bundle.classified_summary_table, "eval_2023_2025_classified"
        )
        stress_cls_table = _assemble_table(
            "classified_finishers", "stress_test", baseline_bundle.classified_stress_2026_summary, "stress_2026_classified"
        )

    # Paired Wilcoxon tests
    wilcoxon_tests: dict[str, Any] = {}
    pairs = [
        ("dynamic_rpl_gpboost_s1", "pooled_hierarchical_elasticnet"),
        ("dynamic_rpl_gpboost_s1", "attrition_pure_history"),
        ("dynamic_rpl_gpboost_s1", "attrition_covariate"),
        ("dynamic_rpl_gpboost_s1", "dynamic_rpl_linear_s1"),
        ("dynamic_rpl_gpboost_s1", "dynamic_rpl_pure"),
        ("dynamic_rpl_gpboost_s1", "dynamic_fpl_gpboost_s1"),
        ("dynamic_rpl_linear_s1", "pooled_hierarchical_elasticnet"),
        ("dynamic_rpl_pure", "attrition_pure_history"),
    ]
    for sp in ("eval", "stress_test"):
        wilcoxon_tests[sp] = {}
        for ma, mb in pairs:
            key = f"{ma}_vs_{mb}"
            wilcoxon_tests[sp][key] = {}
            for met in ("spearman_rho", "mean_pos_error", "brier_win", "brier_top3", "order_log_score"):
                if met in pw_all.columns:
                    wilcoxon_tests[sp][key][met] = _paired_wilcoxon(
                        pw_all, ma, mb, met, eval_subset=primary_subset, split=sp
                    )

    # HDI calibration across dynamic models and Attrition baselines
    calibration: dict[str, Any] = {}
    for m, _, _ in dyn_specs:
        pdf = pd.concat(pred_store[m], ignore_index=True) if pred_store[m] else pd.DataFrame()
        calibration[m] = _build_cohort_calibration(pdf, pos_col=pos_col)
    base_preds = baseline_bundle.predictions
    for amod in ("attrition_pure_history", "attrition_covariate"):
        lo_c = f"{amod}_rank_hdi_low"
        hi_c = f"{amod}_rank_hdi_high"
        if lo_c in base_preds.columns and hi_c in base_preds.columns:
            calibration[amod] = _build_cohort_calibration(
                base_preds, pos_col=pos_col, lo68_col=lo_c, hi68_col=hi_c, lo90_col=None, hi90_col=None
            )

    print(f"  [{target_kind} SUMMARY 2023-2025]:", flush=True)
    for r in eval_table[:6]:
        m = r["model"]
        h = calibration.get(m, {}).get("eval_2023_2025", {}).get("hdi68", {})
        h_str = f"hdi68={h['coverage']:.3f}({h['mean_width']:.2f})" if h.get("coverage") is not None else ""
        bw = f"{r['brier_win']:.4f}" if r.get("brier_win") is not None else "   -  "
        ols = f"{r['order_log_score']:.2f}" if r.get("order_log_score") is not None else "  -  "
        print(f"    {m:32s} rho={r['spearman_rho']:.4f} mpe={r['mean_pos_error']:.3f} bwin={bw} ols={ols} {h_str}", flush=True)

    return {
        "target_kind": target_kind,
        "eval_2023_2025": eval_table,
        "stress_2026": stress_table,
        "eval_2023_2025_classified": eval_cls_table,
        "stress_2026_classified": stress_cls_table,
        "paired_wilcoxon": wilcoxon_tests,
        "hdi_calibration": calibration,
        "stage1_meta": stage1_meta,
        "stage2_meta": stage2_meta,
    }


def _run_championship_benchmark(
    dataset: pd.DataFrame,
    *,
    n_sims: int,
    seed: int,
) -> dict[str, Any]:
    print(f"\n=== Championship Estimands 4 & 5 Backtest (n_sims={n_sims}) ===", flush=True)
    t0 = time.time()
    base_bundle = evaluate_championship_backtest(
        dataset,
        eval_years=EVAL_YEARS,
        stress_test_years=STRESS_YEARS,
        n_sims=n_sims,
        seed=seed,
    )
    print(f"  Baseline championship backtest completed in {time.time() - t0:.1f}s", flush=True)

    work = dataset.copy()
    work["_year"] = pd.to_numeric(work["year"], errors="coerce").astype(int)
    work["_round_num"] = ensure_round_num_column(work).astype(int)

    all_years = list(EVAL_YEARS) + list(STRESS_YEARS)
    dyn_rows: list[dict[str, Any]] = []
    dyn_specs = [
        ("dynamic_rpl_championship", 0.0, 0.0),
        ("dynamic_rpl_championship_wk", 0.20, 0.10),
    ]

    t1 = time.time()
    for yr in all_years:
        sdf = work[work["_year"] == yr].copy()
        R_total = int(sdf["_round_num"].max())
        fin = build_ytd_ledger(sdf, upto_round=R_total)
        true_d_names = fin.drivers
        true_d_pts = np.array([fin.wdc_pts[d] for d in true_d_names], dtype=np.float64)
        true_d_ranks = rank_with_countback(true_d_pts, np.stack([fin.wdc_pos_counts[d] for d in true_d_names], axis=0))
        true_c_names = fin.constructors
        true_c_pts = np.array([fin.wcc_pts[c] for c in true_c_names], dtype=np.float64)
        true_c_ranks = rank_with_countback(true_c_pts, np.stack([fin.wcc_pos_counts[c] for c in true_c_names], axis=0))

        prior_years_df = work[work["_year"] < yr]
        regime = "stress_test_2026" if yr in STRESS_YEARS else "eval_2023_2025"

        # Seed Empirical-Bayes sigma_rw strictly on prior_years_df (year < yr)
        m_seed = DynamicReversePLModel(
            likelihood="reverse_pl",
            backend="laplace",
            eb_sigma_rw=True,
            random_state=seed + yr,
        ).fit(prior_years_df, target_col="race_position")
        sigma_rw_yr = float(m_seed.effective_sigma_rw_)

        for r in range(0, R_total):
            in_yr_r = sdf[sdf["_round_num"] <= r]
            train_r = pd.concat([prior_years_df, in_yr_r], ignore_index=True) if r > 0 else prior_years_df
            if r == 0:
                mod = m_seed
            else:
                mod = DynamicReversePLModel(
                    likelihood="reverse_pl",
                    backend="laplace",
                    sigma_rw=sigma_rw_yr,
                    eb_sigma_rw=False,
                    random_state=seed + yr * 100 + r,
                ).fit(train_r, target_col="race_position")

            for m_name, sig_twk, sig_dwk in dyn_specs:
                fc = mod.simulate_championship_dynamic(
                    sdf,
                    upto_round=r,
                    n_sims=n_sims,
                    sigma_team_wk=sig_twk,
                    sigma_drv_wk=sig_dwk,
                    rng=seed + yr * 1000 + r * 10 + (0 if sig_twk == 0.0 else 1),
                )
                wdc_sc = _score_championship_table(
                    fc.wdc_table, true_d_names, true_d_pts, true_d_ranks, id_col="Driver"
                )
                wdc_sc.update(
                    {
                        "estimand": "wdc",
                        "model": m_name,
                        "year": yr,
                        "round_r": r,
                        "n_remaining_rounds": len(fc.remaining_rounds),
                        "regime": regime,
                    }
                )
                dyn_rows.append(wdc_sc)

                wcc_sc = _score_championship_table(
                    fc.wcc_table, true_c_names, true_c_pts, true_c_ranks, id_col="constructor_lineage_id"
                )
                wcc_sc.update(
                    {
                        "estimand": "wcc",
                        "model": m_name,
                        "year": yr,
                        "round_r": r,
                        "n_remaining_rounds": len(fc.remaining_rounds),
                        "regime": regime,
                    }
                )
                dyn_rows.append(wcc_sc)
        print(f"  [Champ {yr}] {R_total} checkpoints complete (eb_sigma_rw={sigma_rw_yr:.2f})", flush=True)

    print(f"  Dynamic championship backtest completed in {time.time() - t1:.1f}s", flush=True)
    per_cp = pd.concat([base_bundle.per_checkpoint_metrics, pd.DataFrame(dyn_rows)], ignore_index=True)

    agg_cols = [
        "brier_champion",
        "logloss_champion",
        "champion_nll",
        "brier_top3",
        "logloss_top3",
        "spearman_rho",
        "kendall_tau",
        "points_mae",
        "pos_error_sum",
        "pos_mae",
    ]

    def _sum_df(sub: pd.DataFrame, gcols: list[str]) -> list[dict[str, Any]]:
        if len(sub) == 0:
            return []
        grp = (
            sub.groupby(gcols, as_index=False, sort=True)[agg_cols]
            .mean()
            .sort_values(gcols[:-1] + ["brier_champion"])
            .reset_index(drop=True)
        )
        return grp.to_dict(orient="records")

    eval_cp = per_cp[per_cp["year"].isin(EVAL_YEARS)]
    stress_cp = per_cp[per_cp["year"].isin(STRESS_YEARS)]

    # Paired Wilcoxon vs attrition_hierarchical_correlated
    champ_wilcoxon: dict[str, Any] = {}
    for sp_name, df_sp in (("eval_2023_2025", eval_cp), ("stress_2026", stress_cp)):
        champ_wilcoxon[sp_name] = {}
        for est in ("wdc", "wcc"):
            sub_e = df_sp[df_sp["estimand"] == est]
            champ_wilcoxon[sp_name][est] = {}
            for ma in ("dynamic_rpl_championship", "dynamic_rpl_championship_wk"):
                for mb in ("attrition_hierarchical_correlated", "attrition_pure_history_iid", "naive_ytd_pace"):
                    a = sub_e[sub_e["model"] == ma][["year", "round_r", "brier_champion", "logloss_champion", "points_mae", "pos_error_sum"]]
                    b = sub_e[sub_e["model"] == mb][["year", "round_r", "brier_champion", "logloss_champion", "points_mae", "pos_error_sum"]]
                    mrg = a.merge(b, on=["year", "round_r"], suffixes=("_a", "_b"))
                    res_p = {}
                    for met in ("brier_champion", "logloss_champion", "points_mae", "pos_error_sum"):
                        diffs = (mrg[f"{met}_a"] - mrg[f"{met}_b"]).to_numpy(dtype=np.float64)
                        diffs = diffs[np.isfinite(diffs)]
                        if len(diffs) < 5 or np.allclose(diffs, 0.0):
                            res_p[met] = {"delta": float(np.mean(diffs)) if len(diffs) else None, "p_value": 1.0}
                        else:
                            res_p[met] = {
                                "delta": float(np.mean(diffs)),
                                "p_value": float(wilcoxon(diffs, zero_method="wilcox", alternative="two-sided").pvalue),
                            }
                    champ_wilcoxon[sp_name][est][f"{ma}_vs_{mb}"] = res_p

    return {
        "summary_eval_2023_2025": _sum_df(eval_cp, ["estimand", "model"]),
        "summary_stress_2026": _sum_df(stress_cp, ["estimand", "model"]),
        "checkpoint_eval_2023_2025": _sum_df(eval_cp[eval_cp["round_r"].isin(KEY_CHECKPOINTS)], ["estimand", "round_r", "model"]),
        "checkpoint_stress_2026": _sum_df(stress_cp[stress_cp["round_r"].isin(KEY_CHECKPOINTS)], ["estimand", "round_r", "model"]),
        "paired_wilcoxon": champ_wilcoxon,
    }


def _run_nutpie_verification(
    dataset: pd.DataFrame,
    *,
    draws: int,
    tune: int,
    chains: int,
    target_accept: float,
) -> dict[str, Any]:
    print(f"\n=== Full PyMC + nutpie Verification (chains={chains}, tune={tune}, draws={draws}) ===", flush=True)
    enriched = compute_hierarchical_features(dataset)
    enriched["round_num"] = ensure_round_num_column(enriched).astype(int)
    is_dns, _ = _resolve_race_masks(enriched)
    df = enriched[pd.to_numeric(enriched["race_position"], errors="coerce").notna() & (~is_dns)].copy()

    checkpoints: list[tuple[str, int, int, str | None]] = [
        ("end_2022", 2022, 99, None),
        ("end_2023", 2023, 99, None),
        ("end_2024", 2024, 99, None),
        ("end_2025", 2025, 99, None),
        ("mid_2025_R12", 2025, 12, None),
        ("mid_2026_R12", 2026, 12, None),
        ("end_2025_post_quali_gpboost_s1", 2025, 99, "gpboost_fixed_only"),
    ]

    results: dict[str, Any] = {}
    for label, max_yr, max_rd, s1_enc in checkpoints:
        sub = df[(df["year"] < max_yr) | ((df["year"] == max_yr) & (df["round_num"] <= max_rd))].copy().reset_index(drop=True)
        s1_col: str | None = None
        if s1_enc is not None:
            # Strictly OOF Stage-1 on sub (split dummy test year 2026 strictly after max_yr=2025)
            dummy_te = df[df["year"] == max_yr + 1].head(22).copy().reset_index(drop=True)
            z_tr, _, _ = generate_causal_stage1_scores(
                sub, dummy_te, target_kind="race_post_quali", encoder=s1_enc, random_state=42  # type: ignore[arg-type]
            )
            sub["s1_gpboost"] = z_tr
            s1_col = "s1_gpboost"

        t0 = time.time()
        nuts = DynamicReversePLModel(
            likelihood="reverse_pl",
            backend="nutpie",
            stage1_col=s1_col,
            draws=draws,
            tune=tune,
            chains=chains,
            cores=1,
            target_accept=target_accept,
            random_state=42 + max_yr,
        ).fit(sub, target_col="race_position")
        nuts_sec = time.time() - t0

        # Compare Laplace at the nutpie posterior mean hyperparameters (and also EB-tuned Laplace)
        lap_matched = DynamicReversePLModel(
            likelihood="reverse_pl",
            backend="laplace",
            sigma_rw=nuts.effective_sigma_rw_,
            sigma_off=nuts.effective_sigma_off_,
            sigma_d=nuts.effective_sigma_d_,
            stage1_col=s1_col,
            random_state=42 + max_yr,
        ).fit(sub, target_col="race_position")

        lap_eb = DynamicReversePLModel(
            likelihood="reverse_pl",
            backend="laplace",
            eb_sigma_rw=True,
            stage1_col=s1_col,
            random_state=42 + max_yr,
        ).fit(sub, target_col="race_position")

        # Compare posterior means & SDs on sufficient state
        n_mean = nuts.suff_mean_
        l_mean = lap_matched.suff_mean_
        n_sd = np.sqrt(np.maximum(np.diag(nuts.suff_cov_), 0.0))
        l_sd = np.sqrt(np.maximum(np.diag(lap_matched.suff_cov_), 0.0))
        corr_mean = float(np.corrcoef(n_mean, l_mean)[0, 1])
        corr_sd = float(np.corrcoef(n_sd, l_sd)[0, 1])
        # Center alpha_last+delta relative means for absolute max diff check
        max_abs_diff = float(np.max(np.abs(n_mean - l_mean)))
        rmse_mean = float(np.sqrt(np.mean((n_mean - l_mean) ** 2)))

        entry = {
            "fit_seconds": round(nuts_sec, 2),
            "n_races": int(nuts.n_train_races_),
            "nutpie_diagnostics": nuts.diagnostics_,
            "laplace_eb_sigma_rw": float(lap_eb.effective_sigma_rw_),
            "laplace_vs_nutpie_corr_mean": corr_mean,
            "laplace_vs_nutpie_corr_sd": corr_sd,
            "laplace_vs_nutpie_rmse_mean": rmse_mean,
            "laplace_vs_nutpie_max_abs_diff": max_abs_diff,
            "laplace_beta_s1_hat": float(lap_matched.beta_s1_hat_) if s1_col else None,
        }
        results[label] = entry
        print(
            f"  [nutpie {label}] {nuts_sec:.1f}s | R-hat={nuts.diagnostics_['max_r_hat']} "
            f"div={nuts.diagnostics_['n_divergences']} ess={nuts.diagnostics_['min_ess_bulk']} | "
            f"rw={nuts.diagnostics_['sigma_rw_mean']:.3f}±{nuts.diagnostics_['sigma_rw_sd']:.3f} (EB={lap_eb.effective_sigma_rw_:.2f}) "
            f"off={nuts.diagnostics_['sigma_off_mean']:.3f} d={nuts.diagnostics_['sigma_d_mean']:.3f} | "
            f"corr(lap,nuts)={corr_mean:.4f} (sd_corr={corr_sd:.4f})"
            + (
                f" | beta_s1={nuts.diagnostics_['beta_s1_mean']:.3f}±{nuts.diagnostics_['beta_s1_sd']:.3f} (lap={lap_matched.beta_s1_hat_:.3f})"
                if s1_col
                else ""
            ),
            flush=True,
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal 115-GP benchmark for Two-Stage Dynamic Reverse-PL.")
    parser.add_argument("--predict-n-sims", type=int, default=2000)
    parser.add_argument("--champ-n-sims", type=int, default=1500)
    parser.add_argument("--eb-every-round", action="store_true")
    parser.add_argument("--nuts-draws", type=int, default=500)
    parser.add_argument("--nuts-tune", type=int, default=500)
    parser.add_argument("--nuts-chains", type=int, default=4)
    parser.add_argument("--nuts-target-accept", type=float, default=0.92)
    parser.add_argument("--skip-nuts", action="store_true")
    parser.add_argument("--skip-champ", action="store_true")
    parser.add_argument("--targets", nargs="+", default=["quali", "race", "race_post_quali"])
    parser.add_argument(
        "--output",
        type=Path,
        default=PATHS.root / "artifacts" / "dynamic_pl_benchmark.json",
    )
    args = parser.parse_args()

    dataset_path = PATHS.processed_dir / "f1_weekend_dataset.parquet"
    df = pd.read_parquet(dataset_path)
    n_gps = int(df.groupby(["year", "circuit_key"]).ngroups)
    print(f"Loaded {dataset_path.name}: {len(df)} rows, {n_gps} GPs", flush=True)

    t_start = time.time()
    out: dict[str, Any] = {
        "metadata": {
            "dataset": str(dataset_path),
            "n_rows": int(len(df)),
            "n_gps": n_gps,
            "eval_years": list(EVAL_YEARS),
            "stress_test_years": list(STRESS_YEARS),
            "predict_n_sims": args.predict_n_sims,
            "champ_n_sims": args.champ_n_sims,
            "eb_every_round": bool(args.eb_every_round),
            "pytensor_flags": os.environ.get("PYTENSOR_FLAGS", ""),
        },
        "targets": {},
    }

    for tk in args.targets:
        out["targets"][tk] = _run_single_weekend_target(
            df,
            tk,
            predict_n_sims=args.predict_n_sims,
            eb_every_round=args.eb_every_round,
        )

    if not args.skip_champ:
        out["championship"] = _run_championship_benchmark(df, n_sims=args.champ_n_sims, seed=42)

    if not args.skip_nuts:
        out["nutpie_verification"] = _run_nutpie_verification(
            df,
            draws=args.nuts_draws,
            tune=args.nuts_tune,
            chains=args.nuts_chains,
            target_accept=args.nuts_target_accept,
        )

    out["metadata"]["total_elapsed_seconds"] = round(time.time() - t_start, 2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_clean_for_json(out), indent=2), encoding="utf-8")
    print(f"\nSaved dynamic PL benchmark to {args.output} ({out['metadata']['total_elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
