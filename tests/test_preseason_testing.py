"""Unit tests for 2022-2026 Bahrain Pre-Season Testing pipeline & causal R0+ benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from f1_predictor.models.dynamic_pl import DynamicReversePLModel
from scripts.benchmark_preseason_testing import (
    _fit_laplace_with_r1_testing_prior,
    _resolve_r1_driver_testing_observations,
    build_constructor_testing_matrix,
    build_driver_testing_matrix,
    fit_causal_driver_testing_map,
    fit_causal_testing_prior_map,
    simulate_championship_r0_post_testing,
)
from scripts.build_preseason_testing import (
    assign_testing_teams_and_lineages,
    extract_testing_day_features,
    sanitize_testing_compounds,
)


def _make_synthetic_laps(compounds: list[str], driver: str = "VER", team: str = "Red Bull Racing") -> pd.DataFrame:
    n = len(compounds)
    return pd.DataFrame(
        {
            "Driver": [driver] * n,
            "DriverNumber": ["1"] * n,
            "Team": [team] * n,
            "LapNumber": np.arange(1, n + 1, dtype=float),
            "Stint": [1.0] * n,
            "Compound": compounds,
            "TyreLife": np.arange(1, n + 1, dtype=float),
            "LapStartSeconds": np.arange(n, dtype=float) * 95.0,
            "LapTimeSeconds": 92.0 + 0.03 * np.arange(n, dtype=float),
            "Sector1Seconds": [29.0] * n,
            "Sector2Seconds": [40.0] * n,
            "Sector3Seconds": [23.0] * n,
            "SpeedST": [325.0] * n,
            "SpeedFL": [300.0] * n,
            "IsPitIn": [False] * n,
            "IsPitOut": [False] * n,
            "IsPitLap": [False] * n,
            "TrackStatus": ["1"] * n,
            "IsAccurate": [True] * n,
            "Deleted": [False] * n,
            "Source": ["openf1"] * n,
        }
    )


def test_sanitize_testing_compounds_handles_unknown_and_wet() -> None:
    laps = _make_synthetic_laps(
        ["TEST_UNKNOWN", "UNKNOWN", "", "MEDIUM", "HARD", "SOFT", "INTERMEDIATE", "WET"]
    )
    dry, counts = sanitize_testing_compounds(laps)
    assert counts["TEST_UNKNOWN"] == 1
    assert counts["INTERMEDIATE"] == 1
    assert counts["WET"] == 1
    assert len(dry) == 6
    assert set(dry["Compound"].unique()) == {"UNKNOWN", "MEDIUM", "HARD", "SOFT"}


def test_extract_testing_day_retains_unknown_prototype_teams() -> None:
    # One team runs exclusively TEST_UNKNOWN / UNKNOWN compounds; another runs MEDIUM/HARD.
    t1 = _make_synthetic_laps(["TEST_UNKNOWN"] * 8, driver="VER", team="")
    t2 = _make_synthetic_laps(["UNKNOWN"] * 8, driver="ALO", team="Aston Martin")
    t3 = _make_synthetic_laps(["MEDIUM"] * 8, driver="LEC", team="Ferrari")
    t3["DriverNumber"] = "16"
    t2["DriverNumber"] = "14"
    t3["LapTimeSeconds"] = t3["LapTimeSeconds"] + 0.5
    raw = pd.concat([t1, t2, t3], ignore_index=True)

    roster = {(2022, "VER"): "Red Bull Racing"}
    day_df, meta = extract_testing_day_features(
        raw,
        year=2022,
        test_id=2,
        day_num=1,
        day_weight=0.20,
        source="fastf1",
        roster_lookup=roster,
    )
    assert len(day_df) == 3
    assert set(day_df["constructor_lineage_id"].unique()) == {"red_bull", "aston_silverstone", "ferrari"}
    assert meta["n_unknown_compound_laps"] == 16
    assert meta["unresolved_drivers"] == []
    assert day_df["long_run_pace_delta"].notna().all()


def test_assign_testing_teams_2026_lineages() -> None:
    df = pd.DataFrame(
        {
            "Driver": ["BOT", "PER", "HUL", "BOR"],
            "Team": ["Cadillac", "Cadillac F1 Team", "Audi", "Sauber"],
        }
    )
    out = assign_testing_teams_and_lineages(df, 2026, {})
    assert out["constructor_lineage_id"].tolist() == [
        "cadillac_2026",
        "cadillac_2026",
        "sauber_hinwil",
        "sauber_hinwil",
    ]


def test_build_constructor_testing_matrix_zero_nan_leaks() -> None:
    raw = pd.DataFrame(
        {
            "year": [2025, 2025, 2025, 2025],
            "constructor_lineage_id": ["red_bull", "ferrari", "mclaren", "haas"],
            "test_long_run_pace_pct_delta": [-0.8, np.nan, -0.3, 1.1],
            "test_best_lap_pct_delta": [-0.5, 0.2, -0.1, np.nan],
            "test_total_laps": [400.0, 350.0, np.nan, 250.0],
            "test_speed_trap_delta": [2.0, -1.0, np.nan, 0.5],
            "test_tire_deg_delta": [np.nan, -0.01, 0.02, 0.01],
        }
    )
    mat = build_constructor_testing_matrix(raw, 2025)
    num_cols = ["z_lr", "z_bl", "z_lp", "z_sp", "z_deg", "z_comp"]
    assert len(mat) == 4
    assert np.isfinite(mat[num_cols].to_numpy(dtype=np.float64)).all()
    assert mat["has_long_run"].tolist() == [True, False, True, True]
    assert np.isclose(mat["z_comp"].mean(), 0.0, atol=1e-9)
    assert np.isclose(mat["z_comp"].std(ddof=0), 1.0, atol=1e-9)


def _make_synthetic_season_dataset() -> pd.DataFrame:
    teams = [
        ("red_bull", "Red Bull Racing", "VER", "PER", 1.2),
        ("ferrari", "Ferrari", "LEC", "SAI", 0.5),
        ("mclaren", "McLaren", "NOR", "PIA", -0.2),
        ("mercedes", "Mercedes", "HAM", "RUS", -0.8),
        ("haas", "Haas F1 Team", "MAG", "HUL", -1.4),
    ]
    rows = []
    rng = np.random.default_rng(7)
    for yr in (2022, 2023):
        for r in range(1, 5):
            scores = []
            for lin, tm, d1, d2, base in teams:
                sh = 0.0 if yr == 2022 else (0.5 if lin == "mclaren" else -0.2)
                scores.append((d1, tm, lin, base + sh + rng.normal(0.0, 0.25)))
                scores.append((d2, tm, lin, base + sh - 0.15 + rng.normal(0.0, 0.25)))
            scores.sort(key=lambda t: -t[3])
            for pos, (drv, tm, lin, _) in enumerate(scores, start=1):
                rows.append(
                    {
                        "year": yr,
                        "round_num": r,
                        "circuit_key": f"track_{r}",
                        "weekend_format": "standard",
                        "Driver": drv,
                        "Team": tm,
                        "constructor_lineage_id": lin,
                        "race_position": float(pos),
                        "quali_position": float(pos),
                        "race_points": float([25, 18, 15, 12, 10, 8, 6, 4, 2, 1][pos - 1]),
                        "race_status": "Finished",
                    }
                )
    return pd.DataFrame(rows)


def test_causal_prior_map_ignores_future_test_year() -> None:
    ds = _make_synthetic_season_dataset()
    con_test = pd.DataFrame(
        {
            "year": [2022] * 5 + [2023] * 5,
            "level": ["constructor"] * 10,
            "constructor_lineage_id": ["red_bull", "ferrari", "mclaren", "mercedes", "haas"] * 2,
            "test_long_run_pace_pct_delta": [-1.2, -0.5, 0.1, 0.6, 1.4, -5.0, 5.0, -5.0, 5.0, -5.0],
            "test_best_lap_pct_delta": [-1.0, -0.3, 0.2, 0.4, 1.1, 9.0, -9.0, 9.0, -9.0, 9.0],
            "test_total_laps": [400, 380, 350, 340, 300, 10, 900, 10, 900, 10],
            "test_speed_trap_delta": [3.0, 1.0, 0.0, -1.0, -2.0, 50.0, -50.0, 50.0, -50.0, 50.0],
            "test_tire_deg_delta": [-0.02, -0.01, 0.0, 0.01, 0.03, 1.0, -1.0, 1.0, -1.0, 1.0],
        }
    )

    pm_a = fit_causal_testing_prior_map(ds, con_test, 2023, seed=42)

    # Corrupt 2023 testing features and 2023 race outcomes wildly -> 2023 prior map MUST be identical
    ds_corrupt = ds.copy()
    ds_corrupt.loc[ds_corrupt["year"] == 2023, "race_position"] = 11.0 - ds_corrupt.loc[
        ds_corrupt["year"] == 2023, "race_position"
    ]
    ct_corrupt = con_test.copy()
    ct_corrupt.loc[ct_corrupt["year"] == 2023, "test_long_run_pace_pct_delta"] *= -10.0
    pm_b = fit_causal_testing_prior_map(ds_corrupt, ct_corrupt, 2023, seed=42)

    assert pm_a["train_years"] == [2022]
    assert pm_b["train_years"] == [2022]
    assert pm_a["ridge_coef"] == pm_b["ridge_coef"]
    assert np.isclose(pm_a["lr_slope"], pm_b["lr_slope"])
    assert np.isclose(pm_a["alpha_sd"], pm_b["alpha_sd"])


def test_r0_post_testing_and_laplace_match_base_model_when_empty() -> None:
    ds = _make_synthetic_season_dataset()
    prior = ds[ds["year"] == 2022].copy()
    s23 = ds[ds["year"] == 2023].copy()

    m_base = DynamicReversePLModel(
        likelihood="reverse_pl", backend="laplace", sigma_rw=0.14, eb_sigma_rw=False, random_state=42
    ).fit(prior, target_col="race_position")

    # Empty testing prior -> exact match with Laplace fit on 2022 + 2023 R1..R2
    tr_r2 = pd.concat([prior, s23[s23["round_num"] <= 2]], ignore_index=True)
    m_ref = DynamicReversePLModel(
        likelihood="reverse_pl", backend="laplace", sigma_rw=0.14, eb_sigma_rw=False, random_state=42
    ).fit(tr_r2, target_col="race_position")
    _, sm_empty, _ = _fit_laplace_with_r1_testing_prior(
        tr_r2, 2023, sigma_rw=0.14, y_test={}, tau_test={}, random_state=42
    )
    assert np.allclose(sm_empty, m_ref.suff_mean_, atol=1e-6)

    # Strong positive testing observation for haas MUST lift haas relative to empty testing
    _, sm_boost, _ = _fit_laplace_with_r1_testing_prior(
        tr_r2, 2023, sigma_rw=0.14, y_test={"haas": 2.5}, tau_test={"haas": 0.4}, random_state=42
    )
    haas_i = m_ref.c_to_idx_["haas"]
    assert sm_boost[haas_i] > sm_empty[haas_i] + 0.15

    # R0 simulation responds coherently to strong testing prior
    fc_zero = simulate_championship_r0_post_testing(m_base, s23, y_test={}, tau_test={}, n_sims=600, seed=9)
    fc_boost = simulate_championship_r0_post_testing(
        m_base, s23, y_test={"haas": 3.0}, tau_test={"haas": 0.3}, n_sims=600, seed=9
    )
    h_pts_0 = float(fc_zero.wcc_table.set_index("constructor_lineage_id").loc["haas", "expected_final_points"])
    h_pts_b = float(fc_boost.wcc_table.set_index("constructor_lineage_id").loc["haas", "expected_final_points"])
    assert h_pts_b > h_pts_0 + 25.0


def test_driver_within_team_testing_update_causal_and_car_invariant() -> None:
    ds = _make_synthetic_season_dataset()
    drv_test = pd.DataFrame(
        {
            "year": [2022] * 10 + [2023] * 10,
            "level": ["driver"] * 20,
            "constructor_lineage_id": [
                "red_bull", "red_bull",
                "ferrari", "ferrari",
                "mclaren", "mclaren",
                "mercedes", "mercedes",
                "haas", "haas",
            ] * 2,
            "Driver": [
                "VER", "PER", "LEC", "SAI", "NOR", "PIA", "HAM", "RUS", "MAG", "HUL",
            ] * 2,
            "test_long_run_pace_pct_delta": [
                -1.2, -0.6, -0.5, -0.1, 0.0, 0.4, 0.3, 0.9, 1.0, 1.5,
                -1.0, -0.4, -0.5, -0.2, 0.1, 0.5, 0.2, 0.8, 1.1, 1.7,
            ],
            "test_best_lap_pct_delta": [
                -1.0, -0.5, -0.4, -0.1, 0.0, 0.3, 0.2, 0.7, 0.9, 1.4,
                -0.9, -0.3, -0.4, -0.1, 0.0, 0.4, 0.2, 0.6, 1.0, 1.5,
            ],
        }
    )

    # 1. Car speed cancels out identically between same-team teammates
    dm_a = build_driver_testing_matrix(drv_test, 2023)
    drv_shifted = drv_test.copy()
    mask_merc = (drv_shifted["year"] == 2023) & (drv_shifted["constructor_lineage_id"] == "mercedes")
    drv_shifted.loc[mask_merc, "test_long_run_pace_pct_delta"] += 5.0
    dm_b = build_driver_testing_matrix(drv_shifted, 2023)
    assert np.allclose(dm_a["drv_within_team_lr"], dm_b["drv_within_team_lr"], atol=1e-12)
    assert np.isclose(
        dm_a.loc[dm_a["constructor_lineage_id"] == "mercedes", "drv_within_team_lr"].sum(),
        0.0,
        atol=1e-12,
    )

    # 2. Strictly zero leakage from test_year (2023) into fit_causal_driver_testing_map
    pm_a = fit_causal_driver_testing_map(ds, drv_test, 2023, seed=42)
    ds_corrupt = ds.copy()
    ds_corrupt.loc[ds_corrupt["year"] == 2023, "race_position"] = (
        11.0 - ds_corrupt.loc[ds_corrupt["year"] == 2023, "race_position"]
    )
    dt_corrupt = drv_test.copy()
    dt_corrupt.loc[dt_corrupt["year"] == 2023, "test_long_run_pace_pct_delta"] *= -20.0
    pm_b = fit_causal_driver_testing_map(ds_corrupt, dt_corrupt, 2023, seed=42)
    assert pm_a["train_years"] == [2022]
    assert pm_b["train_years"] == [2022]
    assert np.isclose(pm_a["drv_lr_slope"], pm_b["drv_lr_slope"])
    assert np.isclose(pm_a["drv_lr_tau"], pm_b["drv_lr_tau"])
    assert pm_a["drv_lr_tau"] >= 0.35

    # 3. Faster-than-teammate driver shifts upward in Laplace theta AND R0+ expected_final_points
    prior = ds[ds["year"] == 2022].copy()
    s23 = ds[ds["year"] == 2023].copy()
    tr_r2 = pd.concat([prior, s23[s23["round_num"] <= 2]], ignore_index=True)
    m_base = DynamicReversePLModel(
        likelihood="reverse_pl", backend="laplace", sigma_rw=0.14, eb_sigma_rw=False, random_state=42
    ).fit(prior, target_col="race_position")
    m_ref = DynamicReversePLModel(
        likelihood="reverse_pl", backend="laplace", sigma_rw=0.14, eb_sigma_rw=False, random_state=42
    ).fit(tr_r2, target_col="race_position")

    _, sm_none, _ = _fit_laplace_with_r1_testing_prior(
        tr_r2, 2023, sigma_rw=0.14, y_test={}, tau_test={}, random_state=42
    )
    _, sm_drv, _ = _fit_laplace_with_r1_testing_prior(
        tr_r2,
        2023,
        sigma_rw=0.14,
        y_test={},
        tau_test={},
        drv_diff_test={("HUL", "MAG"): 1.8},
        drv_diff_tau={("HUL", "MAG"): 0.35},
        random_state=42,
    )
    n_c = len(m_ref.c_vocab_)
    i_hul = n_c + m_ref.d_to_idx_["HUL"]
    i_mag = n_c + m_ref.d_to_idx_["MAG"]
    assert (sm_drv[i_hul] - sm_drv[i_mag]) > (sm_none[i_hul] - sm_none[i_mag]) + 0.5
    assert sm_drv[i_hul] > sm_none[i_hul]
    assert sm_drv[i_mag] < sm_none[i_mag]

    fc_zero = simulate_championship_r0_post_testing(m_base, s23, y_test={}, tau_test={}, n_sims=800, seed=11)
    fc_drv = simulate_championship_r0_post_testing(
        m_base,
        s23,
        y_test={},
        tau_test={},
        drv_diff_test={("HUL", "MAG"): 1.8},
        drv_diff_tau={("HUL", "MAG"): 0.35},
        n_sims=800,
        seed=11,
    )
    t0 = fc_zero.wdc_table.set_index("Driver")
    td = fc_drv.wdc_table.set_index("Driver")
    assert float(td.loc["HUL", "expected_final_points"]) > float(t0.loc["HUL", "expected_final_points"]) + 5.0
    assert float(td.loc["MAG", "expected_final_points"]) < float(t0.loc["MAG", "expected_final_points"]) - 2.0

    # 4. _resolve_r1_driver_testing_observations emits canonical sorted teammate pairs
    d_y, d_t = _resolve_r1_driver_testing_observations(
        dm_a, {"n_train_pairs": 10, "drv_lr_slope": 0.35, "drv_lr_tau": 0.55}
    )
    assert ("HAM", "RUS") in d_y
    assert d_y[("HAM", "RUS")] > 0.0  # HAM (-0.2 vs -0.8) faster than RUS
    assert np.isclose(d_t[("HAM", "RUS")], 0.55)
