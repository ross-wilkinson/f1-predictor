"""Unit tests for BayesianQualiGAMM and HorseshoeSplineAttritionModel."""

from __future__ import annotations

import os

os.environ["PYTENSOR_FLAGS"] = "cxx="

import numpy as np
import pandas as pd
import pytensor.tensor as pt
import pytest

from f1_predictor.models.attrition import (
    _reverse_pl_batch_nll_and_grad,
    reverse_pl_loglik_single,
    score_race_probabilities,
)
from f1_predictor.models.bayesian_gamm import (
    BayesianQualiGAMM,
    HorseshoeSplineAttritionModel,
    OrthogonalBSplineBasis,
    reverse_pl_loglik_batch_pytensor,
)


def _make_synthetic_f1_dataset(
    *,
    n_years: int = 2,
    rounds_per_year: int = 5,
    n_teams: int = 8,
    seed: int = 7,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    team_true = {f"team_{t}": float(rng.normal(0.0, 0.7)) for t in range(n_teams)}
    drv_true = {
        f"D{t}_{slot}": float(rng.normal(0.0, 0.15))
        for t in range(n_teams)
        for slot in range(2)
    }

    for yr in range(2023, 2023 + n_years):
        cs_shock = {f"team_{t}": float(rng.normal(0.0, 0.2)) for t in range(n_teams)}
        for r in range(1, rounds_per_year + 1):
            race_date = pd.Timestamp(f"{yr}-03-01") + pd.Timedelta(days=(r - 1) * 14)
            wk_rows: list[dict[str, object]] = []
            for t in range(n_teams):
                lin = f"team_{t}"
                for slot in range(2):
                    drv = f"D{t}_{slot}"
                    skill = team_true[lin] + cs_shock[lin] + drv_true[drv]
                    # Strong nonlinear signal feature for Quali delta (lower = faster)
                    q_pace = -0.8 * skill + float(rng.normal(0.0, 0.25))
                    # Deliberate mild curvature so spline + linear both see true relationship
                    q_delta = 0.75 * q_pace + 0.12 * np.tanh(q_pace) - 0.15 * skill + float(rng.normal(0.0, 0.18))
                    # Strong race grid correlation (lower = better)
                    wk_rows.append(
                        {
                            "year": yr,
                            "round_num": r,
                            "race_date": race_date,
                            "circuit_key": f"track_{r % 3}",
                            "Driver": drv,
                            "Team": f"Team {t}",
                            "constructor_lineage_id": lin,
                            "quali_pace_delta": q_pace,
                            "long_run_pace_delta": -0.5 * skill + float(rng.normal(0.0, 0.3)),
                            "tire_deg_slope_delta": float(rng.normal(0.0, 1.0)),
                            "noise_1": float(rng.normal(0.0, 1.0)),
                            "noise_2": float(rng.normal(0.0, 1.0)),
                            "noise_3": float(rng.normal(0.0, 1.0)),
                            "noise_4": float(rng.normal(0.0, 1.0)),
                            "quali_time_delta": q_delta,
                            "_skill": skill,
                        }
                    )
            wk_df = pd.DataFrame(wk_rows)
            wk_df["quali_position"] = wk_df["quali_time_delta"].rank(method="first").astype(int)
            wk_df["grid_position"] = wk_df["quali_position"].astype(float)
            # Exponential survival race outcome driven by skill + grid position
            theta_race = 1.1 * wk_df["_skill"].to_numpy() - 0.22 * (wk_df["grid_position"].to_numpy() - 8.5)
            surv = rng.exponential(scale=np.exp(np.clip(theta_race, -10, 10)))
            order = np.argsort(-surv)
            ranks = np.empty(len(wk_df), dtype=int)
            ranks[order] = np.arange(1, len(wk_df) + 1)
            wk_df["race_position"] = ranks
            wk_df["race_classified"] = True
            wk_df = wk_df.drop(columns=["_skill"])
            rows.extend(wk_df.to_dict(orient="records"))

    return pd.DataFrame(rows)


def test_orth_bspline_basis_orthogonality_and_clipping() -> None:
    rng = np.random.default_rng(123)
    n = 120
    x = rng.normal(0.0, 1.0, size=n)
    x_with_nan = x.copy()
    x_with_nan[[0, 5, 17]] = np.nan
    df_tr = pd.DataFrame(
        {
            "Driver": [f"D{i % 20}" for i in range(n)],
            "Team": [f"T{i % 10}" for i in range(n)],
            "year": 2023,
            "round_num": np.repeat(np.arange(1, 7), 20),
            "quali_time_delta": x_with_nan,
            "lin_feat": rng.normal(2.0, 0.5, size=n),
        }
    )
    basis = OrthogonalBSplineBasis(
        spline_features=["quali_time_delta"],
        linear_features=["lin_feat"],
        spline_df=4,
        quali_delta_clip=3.5,
    )
    X_tr = basis.fit_transform(df_tr)
    assert X_tr.shape == (n, 5)  # 1 lin + 3 nl + 1 lin_feat
    assert np.all(np.isfinite(X_tr))
    assert basis.col_names_ == [
        "quali_time_delta__lin",
        "quali_time_delta__sp1",
        "quali_time_delta__sp2",
        "quali_time_delta__sp3",
        "lin_feat",
    ]
    # Nonlinear columns must be nearly orthogonal to the clipped linear basis on train.
    x_lin = X_tr[:, 0]
    for j in (1, 2, 3):
        corr = float(np.corrcoef(x_lin, X_tr[:, j])[0, 1])
        assert abs(corr) < 0.08, f"Expected near-orthogonal spline col {j}, got corr={corr}"

    # Extreme out-of-range outlier (+43s) must stay finite and bounded without raising ValueError.
    df_te = df_tr.iloc[:3].copy()
    df_te.loc[df_te.index[0], "quali_time_delta"] = 43.085
    df_te.loc[df_te.index[1], "quali_time_delta"] = -7.867
    df_te.loc[df_te.index[2], "quali_time_delta"] = np.nan
    X_te = basis.transform(df_te)
    assert X_te.shape == (3, 5)
    assert np.all(np.isfinite(X_te))
    assert np.max(np.abs(X_te)) <= 5.0 + 1e-9


def test_reverse_pl_loglik_matches_attrition_reference() -> None:
    rng = np.random.default_rng(99)
    race_sizes = [20, 18, 22, 19]
    weights = np.array([1.0, 0.72, 0.20, 0.55], dtype=np.float64)
    n_races = len(race_sizes)
    n_max = max(race_sizes)

    thetas_by_race = [rng.normal(0.0, 1.4, size=sz) for sz in race_sizes]
    ref_ll = float(
        sum(w * reverse_pl_loglik_single(th) for w, th in zip(weights, thetas_by_race))
    )

    # Also cross-check against _reverse_pl_batch_nll_and_grad from attrition.py
    eta_np = np.full((n_races, n_max), -np.inf, dtype=np.float64)
    mask_np = np.zeros((n_races, n_max), dtype=bool)
    r_idx, p_idx, th_flat = [], [], []
    for r_i, th in enumerate(thetas_by_race):
        sz = len(th)
        mask_np[r_i, :sz] = True
        eta_np[r_i, :sz] = -th
        r_idx.append(np.full(sz, r_i, dtype=np.int64))
        p_idx.append(np.arange(sz, dtype=np.int64))
        th_flat.append(th)
    ref_nll, _ = _reverse_pl_batch_nll_and_grad(eta_np, mask_np, weights)
    assert abs(ref_ll - (-ref_nll)) < 1e-10

    theta_t = pt.as_tensor_variable(np.concatenate(th_flat))
    ll_expr = reverse_pl_loglik_batch_pytensor(
        theta_flat=theta_t,
        race_idx=np.concatenate(r_idx),
        pos_idx=np.concatenate(p_idx),
        valid_mask=mask_np,
        race_weights=weights,
        upper_ones=np.triu(np.ones((n_max, n_max), dtype=np.float64)),
    )
    pyt_ll = float(ll_expr.eval())
    assert abs(pyt_ll - ref_ll) < 1e-6, f"Mismatch: pytensor={pyt_ll} vs ref={ref_ll}"


def test_bayesian_quali_gamm_synthetic_probs_and_shrinkage() -> None:
    df = _make_synthetic_f1_dataset(n_years=2, rounds_per_year=5, n_teams=8, seed=11)
    train_df = df[(df["year"] == 2023) | ((df["year"] == 2024) & (df["round_num"] <= 3))].copy()
    test_wk = df[(df["year"] == 2024) & (df["round_num"] == 4)].copy().reset_index(drop=True)
    # Include a Q1 non-qualifier (NaN target) and a brand-new entrant team in prediction
    test_wk.loc[test_wk.index[-1], "quali_time_delta"] = np.nan
    test_wk.loc[test_wk.index[-1], "constructor_lineage_id"] = "cadillac_2026"
    test_wk.loc[test_wk.index[-1], "Driver"] = "NEW_ROOKIE"
    test_wk.loc[test_wk.index[-1], "Team"] = "Cadillac"

    model = BayesianQualiGAMM(
        spline_features=["quali_pace_delta"],
        linear_features=["noise_1", "noise_2", "noise_3", "noise_4"],
        spline_df=4,
        draws=100,
        tune=100,
        chains=2,
        cores=1,
        predict_n_sims=1000,
        random_state=42,
    ).fit(train_df)

    fc = model.simulate_weekend(test_wk, target_year=2024, n_sims=1000, rng=99)
    dp = fc.driver_probs
    assert len(dp) == len(test_wk) == 16
    assert abs(float(dp["p_win"].sum()) - 1.0) < 1e-6
    assert abs(float(dp["p_top3"].sum()) - 3.0) < 1e-6
    assert abs(float(dp["p_top10"].sum()) - 10.0) < 1e-6
    assert abs(float(dp["p_top15"].sum()) - 15.0) < 1e-6
    assert (dp["rank_hdi_low"] >= 1).all()
    assert (dp["rank_hdi_high"] <= len(test_wk)).all()
    assert (dp["rank_hdi_low"] <= dp["rank_hdi_high"]).all()
    assert np.all(np.isfinite(dp["expected_rank"]))

    # New entrant + unseen rookie should carry strictly higher predictive SD than incumbents.
    new_sd = float(dp.loc[dp["Driver"] == "NEW_ROOKIE", "pred_quali_delta_sd"].iloc[0])
    inc_sd = float(dp.loc[dp["Driver"] != "NEW_ROOKIE", "pred_quali_delta_sd"].median())
    assert new_sd > inc_sd, f"Expected unseen entrant SD ({new_sd}) > incumbent median ({inc_sd})"

    # Horseshoe should shrink pure-noise weights far below the strong quali_pace_delta linear weight.
    fs = {row["column"]: abs(row["mean"]) for row in model.get_feature_summary()["all_features"]}
    sig_mag = fs["quali_pace_delta__lin"]
    noise_mean = float(np.mean([fs[f"noise_{k}"] for k in range(1, 5)]))
    assert sig_mag > 0.35, f"Signal coef unexpectedly small: {sig_mag}"
    assert noise_mean < 0.25 * sig_mag, f"Horseshoe failed to shrink noise: {noise_mean} vs {sig_mag}"

    # Student-t predictive score should be finite even with NaN Q1 non-qualifier present.
    lpd = model.score_predictive_student_t(test_wk, target_year=2024, n_sims=500, rng=7)
    assert np.isfinite(lpd)


def test_horseshoe_spline_attrition_synthetic_fit_and_calibration() -> None:
    df = _make_synthetic_f1_dataset(n_years=2, rounds_per_year=5, n_teams=8, seed=21)
    train_df = df[(df["year"] == 2023) | ((df["year"] == 2024) & (df["round_num"] <= 3))].copy()
    test_wk = df[(df["year"] == 2024) & (df["round_num"] == 4)].copy().reset_index(drop=True)

    model = HorseshoeSplineAttritionModel(
        target_kind="race_post_quali",
        spline_features=["grid_position"],
        linear_features=["noise_1", "noise_2", "noise_3", "noise_4"],
        spline_df=4,
        draws=100,
        tune=100,
        chains=2,
        cores=1,
        predict_n_sims=1000,
        random_state=42,
    ).fit(train_df, reference_date=test_wk["race_date"].iloc[0], reference_year=2024)

    fc = model.simulate_weekend(test_wk, target_year=2024, n_sims=1000, rng=55)
    dp = fc.driver_probs
    assert len(dp) == 16
    assert abs(float(dp["p_win"].sum()) - 1.0) < 1e-6
    assert abs(float(dp["p_top3"].sum()) - 3.0) < 1e-6
    assert abs(float(dp["p_top10"].sum()) - 10.0) < 1e-6
    assert abs(float(dp["p_top15"].sum()) - 15.0) < 1e-6
    assert (dp["rank_hdi_low"] >= 1).all()
    assert (dp["rank_hdi_high"] <= 16).all()
    assert (dp["rank_hdi_low"] <= dp["rank_hdi_high"]).all()

    sc = score_race_probabilities(fc, test_wk["race_position"].to_numpy(dtype=float))
    for k in ("brier_win", "brier_top3", "brier_top10", "log_loss_win", "order_log_score"):
        assert np.isfinite(sc[k]), f"Metric {k} not finite: {sc[k]}"

    # Lower grid_position = better => negative slope on grid_position__lin, much larger than noise.
    fs = {row["column"]: row["mean"] for row in model.get_feature_summary()["all_features"]}
    assert fs["grid_position__lin"] < -0.25, f"Expected negative grid slope, got {fs['grid_position__lin']}"
    noise_mean = float(np.mean([abs(fs[f"noise_{k}"]) for k in range(1, 5)]))
    assert noise_mean < 0.45 * abs(fs["grid_position__lin"]), (
        f"Noise not shrunk enough: {noise_mean} vs {fs['grid_position__lin']}"
    )
