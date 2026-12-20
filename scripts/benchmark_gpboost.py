"""Causal 115-GP (2022-2026) benchmark for GPBoost Mixed-Effects GBDT + TreeSHAP audit.

Strictly matches `evaluate_models_causal` protocol (`train_year < test_year`,
`eval_years=(2023, 2024, 2025)`, `stress_test_years=(2026,)`, Rankit targets for race,
`train_on_classified_only=True`, dual `all_starters` + `classified_finishers` scoring,
Q1 non-qualifier retention for `quali`).

Outputs: `artifacts/gpboost_benchmark.json`
"""

from __future__ import annotations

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
from f1_predictor.models.evaluation import (
    _aggregate_summary_table,
    _resolve_race_masks,
    _score_weekend_predictions,
    evaluate_models_causal,
)
from f1_predictor.models.gpboost_model import (
    FoldShapData,
    GPBoostMixedEffectsModel,
    compute_shap_audit,
)
from f1_predictor.models.within_track import TargetKind

DATASET_PATH = PATHS.processed_dir / "f1_weekend_dataset.parquet"
OUTPUT_PATH = PATHS.root / "artifacts" / "gpboost_benchmark.json"

CORE_BASELINES: tuple[str, ...] = (
    "pooled_hierarchical_elasticnet",
    "hierarchical_prior_baseline",
    "global_all_ridge",
    "global_gbr",
    "quali_grid_baseline",
    "fp_pace_baseline",
    "attrition_pure_history",
    "attrition_covariate",
    "team_prior_baseline",
)

GPBOOST_VARIANTS: tuple[tuple[str, bool], ...] = (
    ("gpboost_mixed_effects", True),
    ("gpboost_pure_re", False),
)

METRIC_COLS: tuple[str, ...] = (
    "mae",
    "spearman_rho",
    "kendall_tau",
    "mean_pos_error",
    "top3_hits",
    "top10_hits",
    "p1_hit",
    "n_weekends",
)


def _clean_json(val: Any) -> Any:
    if isinstance(val, dict):
        return {str(k): _clean_json(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_clean_json(v) for v in val]
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else round(f, 6)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    return val


def _summary_df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    if df is None or len(df) == 0:
        return []
    keep = ["model"] + [c for c in METRIC_COLS if c in df.columns]
    for extra in ("brier_win", "brier_top3", "order_log_score", "tier", "label"):
        if extra in df.columns:
            keep.append(extra)
    rows: list[dict[str, Any]] = []
    for _, r in df.sort_values("spearman_rho", ascending=False).iterrows():
        rec: dict[str, Any] = {}
        for c in keep:
            v = r[c]
            if c in ("model", "label"):
                rec[c] = str(v)
            elif c in ("n_weekends", "tier"):
                rec[c] = int(v) if pd.notna(v) else None
            else:
                rec[c] = _clean_json(v)
        rows.append(rec)
    return rows


def _paired_comparison(
    pw_df: pd.DataFrame,
    model_a: str,
    model_b: str,
    *,
    split: str,
    eval_subset: str,
) -> dict[str, Any] | None:
    sub = pw_df[(pw_df["split"] == split) & (pw_df["eval_subset"] == eval_subset)]
    a = sub[sub["model"] == model_a][["year", "round_num", "circuit_key", "spearman_rho", "mean_pos_error"]]
    b = sub[sub["model"] == model_b][["year", "round_num", "circuit_key", "spearman_rho", "mean_pos_error"]]
    m = a.merge(b, on=["year", "round_num", "circuit_key"], suffixes=("_a", "_b")).dropna()
    if len(m) < 3:
        return None
    d_rho = (m["spearman_rho_a"] - m["spearman_rho_b"]).to_numpy(dtype=float)
    d_mpe = (m["mean_pos_error_a"] - m["mean_pos_error_b"]).to_numpy(dtype=float)
    nonzero_rho = d_rho[np.abs(d_rho) > 1e-12]
    p_rho = float(wilcoxon(nonzero_rho).pvalue) if len(nonzero_rho) >= 3 else 1.0
    nonzero_mpe = d_mpe[np.abs(d_mpe) > 1e-12]
    p_mpe = float(wilcoxon(nonzero_mpe).pvalue) if len(nonzero_mpe) >= 3 else 1.0
    return {
        "model_a": model_a,
        "model_b": model_b,
        "split": split,
        "eval_subset": eval_subset,
        "n_weekends": int(len(m)),
        "mean_delta_rho": round(float(np.mean(d_rho)), 4),
        "win_rate_rho": round(float(np.mean(d_rho > 0)), 4),
        "wilcoxon_p_rho": round(p_rho, 6),
        "mean_delta_mpe": round(float(np.mean(d_mpe)), 4),
        "wilcoxon_p_mpe": round(p_mpe, 6),
    }


def _print_table(title: str, df: pd.DataFrame) -> None:
    print(f"\n=== {title} ===")
    if df is None or len(df) == 0:
        print("  (empty)")
        return
    ordered = df.sort_values("spearman_rho", ascending=False)
    print(
        f"  {'Model':<32} {'rho':>7} {'tau':>7} {'MPE':>6} {'MAE':>6} {'Top3':>6} {'Top10':>6} {'P1':>6} {'N':>3}"
    )
    print("  " + "-" * 86)
    for _, r in ordered.iterrows():
        m = str(r["model"])
        if m not in CORE_BASELINES and not m.startswith("gpboost_"):
            continue
        rho = float(r["spearman_rho"]) if pd.notna(r["spearman_rho"]) else float("nan")
        tau = float(r["kendall_tau"]) if pd.notna(r["kendall_tau"]) else float("nan")
        mpe = float(r["mean_pos_error"]) if pd.notna(r["mean_pos_error"]) else float("nan")
        mae = float(r["mae"]) if pd.notna(r["mae"]) else float("nan")
        top3 = float(r["top3_hits"]) * 100.0 if pd.notna(r["top3_hits"]) else float("nan")
        top10 = float(r["top10_hits"]) * 100.0 if pd.notna(r["top10_hits"]) else float("nan")
        p1 = float(r["p1_hit"]) * 100.0 if pd.notna(r["p1_hit"]) else float("nan")
        nw = int(r["n_weekends"]) if pd.notna(r["n_weekends"]) else 0
        print(
            f"  {m:<32} {rho:7.4f} {tau:7.4f} {mpe:6.3f} {mae:6.3f} {top3:5.1f}% {top10:5.1f}% {p1:5.1f}% {nw:3d}"
        )


def _print_shap(label: str, audit: dict[str, Any]) -> None:
    print(f"\n  --- TreeSHAP Audit: {label} (years={audit['years']}, n={audit['n_rows']}, add_err={audit['max_abs_additivity_error']:.2e}) ---")
    print("  Top features (mean |SHAP|, share, corr(x,SHAP), R2_lin_all, NL=1-R2, R2_lin_obs, NL_obs):")
    for row in audit["top_features"][:10]:
        r2a = f"{row['r2_linear']:.3f}" if row["r2_linear"] is not None else "  n/a"
        nla = f"{row['nonlinearity_score']:.3f}" if row["nonlinearity_score"] is not None else "  n/a"
        r2o = f"{row['r2_linear_observed']:.3f}" if row["r2_linear_observed"] is not None else "  n/a"
        nlo = f"{row['nonlinearity_observed']:.3f}" if row["nonlinearity_observed"] is not None else "  n/a"
        corr = f"{row['corr_x_shap']:+.3f}" if row["corr_x_shap"] is not None else "  n/a"
        print(
            f"    {row['feature']:<38} |SHAP|={row['mean_abs_shap']:.4f} ({row['share_of_total_abs_shap']*100:4.1f}%) "
            f"r={corr} R2={r2a} NL={nla} (obs R2={r2o} NL={nlo})"
        )
    print("  Top pairwise interactions (off-diag mean |SHAP_ij|, total 2*|ij|, share, r_prod):")
    for row in audit["top_interactions"][:8]:
        rp = f"{row['corr_prod_interaction']:+.3f}" if row["corr_prod_interaction"] is not None else "  n/a"
        print(
            f"    {row['feature_a']} x {row['feature_b']:<28} "
            f"|ij|={row['mean_abs_interaction']:.5f} (2x={row['mean_abs_interaction_total']:.5f}, "
            f"{row['share_of_total_abs_shap']*100:4.1f}%) r_prod={rp}"
        )


def run_benchmark() -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"Loading dataset from {DATASET_PATH} ...")
    dataset = pd.read_parquet(DATASET_PATH)
    print(
        f"Loaded {len(dataset)} rows across {dataset.groupby(['year', 'round_num']).ngroups} GPs "
        f"({sorted(dataset['year'].unique().tolist())})."
    )

    eval_years = (2023, 2024, 2025)
    stress_test_years = (2026,)
    results: dict[str, Any] = {
        "dataset": {
            "path": str(DATASET_PATH),
            "n_rows": int(len(dataset)),
            "n_gps": int(dataset.groupby(["year", "round_num"]).ngroups),
            "years": [int(y) for y in sorted(dataset["year"].unique())],
            "eval_years": list(eval_years),
            "stress_test_years": list(stress_test_years),
            "n_circuits": int(dataset["circuit_key"].nunique()),
        },
        "protocol": {
            "expanding_window": "train_year < test_year",
            "use_rankit_target_race": True,
            "train_on_classified_only_race": True,
            "quali_clip_seconds_train": 3.5,
            "quali_q1_non_qualifiers_retained": True,
            "gpboost_random_effects": [
                "constructor_lineage_id",
                "constructor_lineage_season (when n_train_years >= 2; dropped for 1-year train folds to avoid collinearity)",
                "driver_id",
            ],
            "gpboost_hyperparam_tuning": "inner chronological CV strictly inside train_df (max_depth in {2,3}, lr=0.03, min_data_in_leaf=25, lambda_l2=10.0, bagging_freq=0, early_stopping=30; use_gp_model_for_validation=True on cross-year inner splits)",
        },
        "targets": {},
    }

    for target_kind in ("quali", "race", "race_post_quali"):
        tk: TargetKind = target_kind
        print(f"\n{'='*90}\nTARGET: {tk.upper()}\n{'='*90}")
        t_start = time.perf_counter()

        # 1. Exact baseline ladder from evaluate_models_causal
        bundle = evaluate_models_causal(
            dataset,
            target_kind=tk,
            eval_years=eval_years,
            stress_test_years=stress_test_years,
            use_rankit_target=True,
            train_on_classified_only=True,
        )

        # 2. Prepare identical filtered DataFrame for GPBoost variants
        target_col = "quali_time_delta" if tk == "quali" else "race_position"
        pos_col = "quali_position" if tk == "quali" else "race_position"
        enriched = compute_hierarchical_features(dataset)
        enriched["round_num"] = ensure_round_num_column(enriched)
        if tk == "quali":
            keep_mask = (
                pd.to_numeric(enriched[pos_col], errors="coerce").notna()
                if pos_col in enriched.columns
                else pd.to_numeric(enriched[target_col], errors="coerce").notna()
            )
            df_t = enriched[keep_mask].copy()
        else:
            is_dns, is_classified = _resolve_race_masks(enriched)
            enriched = enriched.copy()
            enriched["_is_dns"] = is_dns
            enriched["_is_classified"] = is_classified
            pos_valid = pd.to_numeric(enriched[pos_col], errors="coerce").notna()
            df_t = enriched[pos_valid & (~enriched["_is_dns"])].copy()

        gpb_metric_rows: list[dict[str, object]] = []
        fold_diagnostics: dict[str, list[dict[str, Any]]] = {}
        shap_audits: dict[str, dict[str, Any]] = {}
        cadillac_check: dict[str, Any] = {}

        for model_name, include_rolling in GPBOOST_VARIANTS:
            fold_diagnostics[model_name] = []
            shaps_eval: list[FoldShapData] = []
            shaps_2026: list[FoldShapData] = []

            for test_year in sorted(set(eval_years) | set(stress_test_years)):
                split_label = "stress_test" if test_year in stress_test_years else "eval"
                prior_df = df_t[df_t["year"].astype(int) < test_year].copy()
                test_df = df_t[df_t["year"].astype(int) == test_year].copy().reset_index(drop=True)
                if len(prior_df) < 15 or len(test_df) == 0:
                    continue

                train_fit = prior_df
                if tk != "quali" and "_is_classified" in prior_df.columns:
                    cls_train = prior_df[prior_df["_is_classified"]]
                    if len(cls_train) >= 15:
                        train_fit = cls_train

                model = GPBoostMixedEffectsModel(
                    target_kind=tk,
                    include_rolling_priors=include_rolling,
                    target_transform="rankit" if tk != "quali" else "raw",
                    train_on_classified_only=True,
                    quali_clip_seconds=3.5,
                    max_depth_candidates=(2, 3),
                    learning_rate=0.03,
                    min_data_in_leaf=25,
                    lambda_l2=10.0,
                    max_boost_round=400,
                    early_stopping_rounds=30,
                    random_state=42,
                ).fit(train_fit)

                comps = model.predict_components(test_df)
                preds = comps["response_pred"]

                # Verify unseen-team Cadillac 2026 random-effect shrinkage
                if test_year == 2026 and "constructor_lineage_id" in test_df.columns:
                    cad_mask = (test_df["constructor_lineage_id"] == "cadillac_2026").to_numpy()
                    if cad_mask.any():
                        cad_df = test_df.loc[cad_mask, ["Driver", "round_num"]].copy()
                        cad_df["fixed_effect"] = comps["fixed_effect"][cad_mask]
                        cad_df["random_effect_mean"] = comps["random_effect_mean"][cad_mask]
                        cad_drv_summary = (
                            cad_df.groupby("Driver", as_index=False)[["fixed_effect", "random_effect_mean"]]
                            .mean()
                            .to_dict(orient="records")
                        )
                        cadillac_check[model_name] = cad_drv_summary

                # TreeSHAP fold audit
                fd = model.explain_shap_fold(test_df, year=test_year)
                if split_label == "eval":
                    shaps_eval.append(fd)
                else:
                    shaps_2026.append(fd)

                fold_diagnostics[model_name].append(
                    {
                        "test_year": int(test_year),
                        "split": split_label,
                        "selected_params": model.selected_params_,
                        "tuning_history": model.tuning_history_,
                        "variance_components": model.variance_components_,
                        "pred_std_fixed": round(float(np.std(comps["fixed_effect"])), 5),
                        "pred_std_random": round(float(np.std(comps["random_effect_mean"])), 5),
                    }
                )

                wk_group_cols = ["round_num", "circuit_key"]
                for gkey, idx in test_df.groupby(wk_group_cols, sort=True).groups.items():
                    r_num = int(gkey[0]) if isinstance(gkey, tuple) else 0
                    ckey = str(gkey[-1]) if isinstance(gkey, tuple) else str(gkey)
                    sub = test_df.loc[idx]
                    sub_preds = preds[np.asarray(list(idx), dtype=int)]
                    _score_weekend_predictions(
                        metric_rows=gpb_metric_rows,
                        sub=sub,
                        sub_preds=sub_preds,
                        model_name=model_name,
                        test_year=test_year,
                        round_num=r_num,
                        ckey=ckey,
                        target_kind=tk,
                        target_col=target_col,
                        pos_col=pos_col,
                        split_label=split_label,
                        forecast=None,
                    )
                    if model_name == "gpboost_mixed_effects":
                        fix_preds = comps["fixed_response_pred"][np.asarray(list(idx), dtype=int)]
                        _score_weekend_predictions(
                            metric_rows=gpb_metric_rows,
                            sub=sub,
                            sub_preds=fix_preds,
                            model_name="gpboost_mixed_fixed_only",
                            test_year=test_year,
                            round_num=r_num,
                            ckey=ckey,
                            target_kind=tk,
                            target_col=target_col,
                            pos_col=pos_col,
                            split_label=split_label,
                            forecast=None,
                        )

            shap_audits[model_name] = {
                "eval_2023_2025": compute_shap_audit(shaps_eval, top_main=12, top_interactions=10),
                "stress_2026": compute_shap_audit(shaps_2026, top_main=12, top_interactions=10),
            }

        # Combine baseline + GPBoost per-weekend metrics
        gpb_pw = pd.DataFrame(gpb_metric_rows)
        all_pw = pd.concat([bundle.per_weekend_metrics, gpb_pw], ignore_index=True)

        primary_subset = "quali_all" if tk == "quali" else "all_starters"
        eval_summary = _aggregate_summary_table(
            all_pw[(all_pw["split"] == "eval") & (all_pw["eval_subset"] == primary_subset)]
        )
        stress_summary = _aggregate_summary_table(
            all_pw[(all_pw["split"] == "stress_test") & (all_pw["eval_subset"] == primary_subset)]
        )
        cls_summary = (
            _aggregate_summary_table(
                all_pw[(all_pw["split"] == "eval") & (all_pw["eval_subset"] == "classified_finishers")]
            )
            if tk != "quali"
            else pd.DataFrame()
        )
        cls_stress_summary = (
            _aggregate_summary_table(
                all_pw[(all_pw["split"] == "stress_test") & (all_pw["eval_subset"] == "classified_finishers")]
            )
            if tk != "quali"
            else pd.DataFrame()
        )

        # Print exact comparison tables
        _print_table(f"{tk} | 2023-2025 ({primary_subset})", eval_summary)
        if len(cls_summary) > 0:
            _print_table(f"{tk} | 2023-2025 (classified_finishers)", cls_summary)
        _print_table(f"{tk} | 2026 ({primary_subset})", stress_summary)
        if len(cls_stress_summary) > 0:
            _print_table(f"{tk} | 2026 (classified_finishers)", cls_stress_summary)

        by_year_rows: dict[str, dict[str, float | None]] = {}
        prim_pw = all_pw[all_pw["eval_subset"] == primary_subset]
        for mname in ("pooled_hierarchical_elasticnet", "hierarchical_prior_baseline", "global_gbr", "gpboost_mixed_effects", "gpboost_mixed_fixed_only", "gpboost_pure_re"):
            mdf = prim_pw[prim_pw["model"] == mname]
            if len(mdf) == 0:
                continue
            by_year_rows[mname] = {
                str(int(y)): _clean_json(mdf[mdf["year"] == y]["spearman_rho"].mean())
                for y in sorted(mdf["year"].unique())
            }

        print("\n  Per-year Spearman rho (primary subset):")
        for mname, ymap in by_year_rows.items():
            parts = " ".join(f"{y}={v:.4f}" for y, v in ymap.items() if v is not None)
            print(f"    {mname:<32} {parts}")

        # Print fold diagnostics & variance partition
        for mname in ("gpboost_mixed_effects", "gpboost_pure_re"):
            print(f"\n  [{tk} | {mname}] Fold params & GPModel variance partition:")
            for fd_row in fold_diagnostics[mname]:
                sp = fd_row["selected_params"]
                vc = fd_row["variance_components"]
                print(
                    f"    {fd_row['test_year']}: depth={sp['max_depth']} rounds={sp['num_boost_round']} "
                    f"season_re={int(sp.get('include_season_group', 1))} "
                    f"val_rmse={sp['inner_val_rmse']} | "
                    f"RE share={vc['share_total_random_effects']*100:.1f}% "
                    f"(legacy={vc['share_re_constructor_legacy']*100:.1f}%, "
                    f"car_yr={vc['share_re_constructor_season']*100:.1f}%, "
                    f"drv={vc['share_re_driver']*100:.1f}%) | "
                    f"std(fix)={fd_row['pred_std_fixed']:.3f} std(re)={fd_row['pred_std_random']:.3f}"
                )

        # Print TreeSHAP summary for primary GPBoost model
        _print_shap(f"{tk} gpboost_mixed_effects (2023-2025)", shap_audits["gpboost_mixed_effects"]["eval_2023_2025"])
        _print_shap(f"{tk} gpboost_mixed_effects (2026)", shap_audits["gpboost_mixed_effects"]["stress_2026"])

        # Paired statistical tests
        paired: list[dict[str, Any]] = []
        pairs_to_test = [
            ("gpboost_mixed_effects", "pooled_hierarchical_elasticnet"),
            ("gpboost_mixed_fixed_only", "pooled_hierarchical_elasticnet"),
            ("gpboost_mixed_fixed_only", "gpboost_mixed_effects"),
            ("gpboost_mixed_effects", "gpboost_pure_re"),
            ("gpboost_pure_re", "global_gbr"),
            ("gpboost_mixed_effects", "global_gbr"),
        ]
        subsets = [primary_subset] + (["classified_finishers"] if tk != "quali" else [])
        for ma, mb in pairs_to_test:
            for sp_lbl in ("eval", "stress_test"):
                for sub_lbl in subsets:
                    pc = _paired_comparison(all_pw, ma, mb, split=sp_lbl, eval_subset=sub_lbl)
                    if pc is not None:
                        paired.append(pc)

        results["targets"][tk] = {
            "elapsed_seconds": round(time.perf_counter() - t_start, 2),
            "summary_2023_2025_primary": _summary_df_to_records(eval_summary),
            "summary_2026_primary": _summary_df_to_records(stress_summary),
            "summary_2023_2025_classified": _summary_df_to_records(cls_summary),
            "summary_2026_classified": _summary_df_to_records(cls_stress_summary),
            "by_year_primary_rho": by_year_rows,
            "paired_tests": paired,
            "fold_diagnostics": fold_diagnostics,
            "cadillac_2026_check": cadillac_check,
            "shap_audits": shap_audits,
        }

    results["total_elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(_clean_json(results), indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark & TreeSHAP audit to {OUTPUT_PATH} ({results['total_elapsed_seconds']}s).")
    return results


if __name__ == "__main__":
    run_benchmark()
