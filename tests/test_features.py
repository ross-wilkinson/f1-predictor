"""Unit tests for corner segmentation, stint filtering, and cross-era normalization."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from f1_predictor.config import CornerConfig, StintConfig
from f1_predictor.features.corners import (
    classify_corner_speed,
    extract_corner_and_speed_features,
)
from f1_predictor.features.normalize import (
    aggregate_session_features,
    normalize_session_deltas,
)
from f1_predictor.features.stints import (
    _detrend_track_evolution,
    detect_rookie_fp1_drivers,
    extract_stint_features,
)


def _make_lap_telemetry(
    corner_speeds: dict[float, float],
    straight_speed: float = 320.0,
    track_len: float = 5000.0,
) -> pd.DataFrame:
    """Create synthetic ~10Hz telemetry with smooth dips around each corner apex."""
    dist = np.linspace(0.0, track_len, 500)
    speed = np.full_like(dist, straight_speed)
    throttle = np.full_like(dist, 100.0)
    brake = np.zeros_like(dist)

    for apex_d, apex_v in corner_speeds.items():
        delta = np.abs(dist - apex_d)
        in_zone = delta <= 80.0
        dip = apex_v + (straight_speed - apex_v) * (delta[in_zone] / 80.0)
        speed[in_zone] = np.minimum(speed[in_zone], dip)
        throttle[delta <= 40.0] = 20.0
        brake[(dist >= apex_d - 70.0) & (dist <= apex_d - 10.0)] = 1.0

    return pd.DataFrame({"Distance": dist, "Speed": speed, "Throttle": throttle, "Brake": brake})


def test_classify_corner_speed_thresholds():
    assert classify_corner_speed(85.0) == "slow"
    assert classify_corner_speed(129.9) == "slow"
    assert classify_corner_speed(130.0) == "medium"
    assert classify_corner_speed(210.0) == "medium"
    assert classify_corner_speed(210.1) == "fast"
    assert classify_corner_speed(275.0) == "fast"


def test_corner_regime_segmentation_and_deltas():
    corners_df = pd.DataFrame(
        {
            "CornerId": ["1", "2", "3", "4"],
            "Number": [1, 2, 3, 4],
            "Letter": ["", "", "", ""],
            "Distance": [800.0, 1800.0, 3000.0, 4200.0],
            "Angle": [90.0, 60.0, 35.0, 110.0],
            "X": [0.0, 1.0, 2.0, 3.0],
            "Y": [0.0, 1.0, 2.0, 3.0],
        }
    )
    driver_tel = {
        "VER": [_make_lap_telemetry({800: 100, 1800: 170, 3000: 252, 4200: 114}, straight_speed=325)],
        "LEC": [_make_lap_telemetry({800: 95, 1800: 165, 3000: 245, 4200: 110}, straight_speed=320)],
        "NOR": [_make_lap_telemetry({800: 90, 1800: 160, 3000: 238, 4200: 106}, straight_speed=315)],
    }

    res = extract_corner_and_speed_features(corners_df, driver_tel, track_length_m=5000.0)
    regimes = dict(zip(res.corner_catalog["CornerId"], res.corner_catalog["regime"]))
    assert regimes == {"1": "slow", "2": "medium", "3": "fast", "4": "slow"}

    assert res.track_fingerprint["pct_slow_corners"] == pytest.approx(0.5)
    assert res.track_fingerprint["pct_medium_corners"] == pytest.approx(0.25)
    assert res.track_fingerprint["pct_fast_corners"] == pytest.approx(0.25)
    assert res.track_fingerprint["corners_per_km"] == pytest.approx(0.8)

    df = res.driver_features.set_index("Driver")
    assert df.loc["VER", "slow_corner_delta"] > 3.5
    assert df.loc["LEC", "slow_corner_delta"] == pytest.approx(0.0, abs=0.5)
    assert df.loc["NOR", "fast_corner_delta"] < -5.0
    assert df.loc["VER", "top_speed_kmh"] > df.loc["NOR", "top_speed_kmh"]


def test_distance_weighted_straight_fraction_matches_distance_not_sample_count():
    # 1000m slow zone sampled densely every 5m (200 samples), 4000m straight sampled every 80m (50 samples)
    d_slow = np.linspace(0.0, 1000.0, 201)
    d_str = np.linspace(1080.0, 5000.0, 50)
    dist = np.concatenate([d_slow, d_str])
    speed = np.concatenate([np.full(len(d_slow), 100.0), np.full(len(d_str), 310.0)])
    throttle = np.concatenate([np.full(len(d_slow), 30.0), np.full(len(d_str), 100.0)])
    tel = pd.DataFrame({"Distance": dist, "Speed": speed, "Throttle": throttle})

    corners_df = pd.DataFrame(
        {
            "CornerId": ["1"],
            "Number": [1],
            "Letter": [""],
            "Distance": [500.0],
            "Angle": [90.0],
            "X": [0.0],
            "Y": [0.0],
        }
    )
    res = extract_corner_and_speed_features(corners_df, {"VER": [tel]}, track_length_m=5000.0)
    # Sample-count share would be ~50/251 = 0.20, whereas true distance share is ~4000/5000 = 0.80
    assert res.track_fingerprint["straight_fraction"] == pytest.approx(0.80, abs=0.03)


def test_era_quantile_and_lateral_g_corner_classification():
    corners_df = pd.DataFrame(
        {
            "CornerId": ["1", "2", "3"],
            "Number": [1, 2, 3],
            "Letter": ["", "", ""],
            "Distance": [800.0, 2200.0, 3800.0],
            "Angle": [180.0, 90.0, 60.0],
            "X": [0.0, 1.0, 2.0],
            "Y": [0.0, 1.0, 2.0],
        }
    )
    # 1. era_quantile: same 135 km/h & 215 km/h corners shift regime when straight v_p95 shifts 300 -> 350 km/h
    cfg_era = CornerConfig(regime_mode="era_quantile")
    res_300 = extract_corner_and_speed_features(
        corners_df,
        {"VER": [_make_lap_telemetry({800: 135.0, 2200: 215.0, 3800: 260.0}, straight_speed=300.0)]},
        track_length_m=5000.0,
        cfg=cfg_era,
    )
    reg_300 = dict(zip(res_300.corner_catalog["CornerId"], res_300.corner_catalog["regime"]))
    assert reg_300["1"] == "medium"  # 135 >= 0.42 * 300 (126)
    assert reg_300["2"] == "fast"    # 215 > 0.68 * 300 (204)

    res_350 = extract_corner_and_speed_features(
        corners_df,
        {"VER": [_make_lap_telemetry({800: 135.0, 2200: 215.0, 3800: 260.0}, straight_speed=350.0)]},
        track_length_m=5000.0,
        cfg=cfg_era,
    )
    reg_350 = dict(zip(res_350.corner_catalog["CornerId"], res_350.corner_catalog["regime"]))
    assert reg_350["1"] == "slow"    # 135 < 0.42 * 350 (147)
    assert reg_350["2"] == "medium"  # 215 <= 0.68 * 350 (238)

    # 2. lateral_g: integrate arc-length curvature kappa(d) -> FastF1 decimeter coordinates (10x scale)
    dist = np.arange(0.0, 5005.0, 5.0)
    kappa = np.zeros_like(dist)
    kappa[np.abs(dist - 800.0) <= 50.0] = 1.0 / 35.0   # R = 35m hairpin -> at 75 km/h (~1.26g < 2.5g slow)
    kappa[np.abs(dist - 2200.0) <= 60.0] = 1.0 / 70.0  # R = 70m medium -> at 165 km/h (~3.06g medium)
    kappa[np.abs(dist - 3800.0) <= 75.0] = 1.0 / 125.0 # R = 125m sweeper -> at 265 km/h (~4.42g > 4.0g fast)
    theta = np.cumsum(kappa * 5.0)
    x_dm = 10.0 * np.cumsum(np.cos(theta) * 5.0)
    y_dm = 10.0 * np.cumsum(np.sin(theta) * 5.0)

    speed_lat = np.full_like(dist, 320.0)
    throttle_lat = np.full_like(dist, 100.0)
    brake_lat = np.zeros_like(dist)
    for apex_d, apex_v in ((800.0, 75.0), (2200.0, 165.0), (3800.0, 265.0)):
        delta = np.abs(dist - apex_d)
        in_z = delta <= 80.0
        speed_lat[in_z] = np.minimum(speed_lat[in_z], apex_v + (320.0 - apex_v) * (delta[in_z] / 80.0))
        throttle_lat[delta <= 40.0] = 20.0
        brake_lat[(dist >= apex_d - 70.0) & (dist <= apex_d - 10.0)] = 1.0
    tel_lat = pd.DataFrame(
        {
            "Distance": dist,
            "Speed": speed_lat,
            "Throttle": throttle_lat,
            "Brake": brake_lat,
            "X": x_dm,
            "Y": y_dm,
        }
    )
    cfg_lat = CornerConfig(regime_mode="lateral_g")
    res_lat = extract_corner_and_speed_features(corners_df, {"VER": [tel_lat]}, track_length_m=5000.0, cfg=cfg_lat)
    cat_lat = res_lat.corner_catalog.set_index("CornerId")
    assert cat_lat.loc["1", "regime"] == "slow"
    assert cat_lat.loc["2", "regime"] == "medium"
    assert cat_lat.loc["3", "regime"] == "fast"
    assert cat_lat.loc["1", "apex_lateral_g"] < 2.5
    assert 2.5 <= cat_lat.loc["2", "apex_lateral_g"] <= 4.0
    assert cat_lat.loc["3", "apex_lateral_g"] > 4.0


def test_stint_filtering_quali_vs_long_run_and_deg():
    rows = []
    # Driver A: Stint 1 = 2-lap SOFT quali sim (~78.0s); Stint 2 = 6-lap MEDIUM long run with +0.15s/lap raw slope
    for lap_i, lt in [(2, 78.2), (3, 78.0)]:
        rows.append(
            {
                "Driver": "VER",
                "Team": "Red Bull",
                "LapNumber": lap_i,
                "Stint": 1,
                "Compound": "SOFT",
                "LapTimeSeconds": lt,
                "Sector1Seconds": lt * 0.30,
                "Sector2Seconds": lt * 0.40,
                "Sector3Seconds": lt * 0.30,
                "SpeedST": 325.0,
                "IsPitLap": False,
                "Deleted": False,
                "TrackStatus": "1",
            }
        )
    # Pit out lap must be excluded
    rows.append(
        {
            "Driver": "VER",
            "Team": "Red Bull",
            "LapNumber": 1,
            "Stint": 1,
            "Compound": "SOFT",
            "LapTimeSeconds": 98.0,
            "Sector1Seconds": 40.0,
            "Sector2Seconds": 30.0,
            "Sector3Seconds": 28.0,
            "SpeedST": 280.0,
            "IsPitLap": True,
            "Deleted": False,
            "TrackStatus": "1",
        }
    )
    for k in range(6):
        lt = 82.0 + 0.15 * k
        rows.append(
            {
                "Driver": "VER",
                "Team": "Red Bull",
                "LapNumber": 10 + k,
                "Stint": 2,
                "Compound": "MEDIUM",
                "LapTimeSeconds": lt,
                "Sector1Seconds": lt * 0.30,
                "Sector2Seconds": lt * 0.40,
                "Sector3Seconds": lt * 0.30,
                "SpeedST": 318.0,
                "IsPitLap": False,
                "Deleted": False,
                "TrackStatus": "1",
            }
        )
    rows.append(
        {
            "Driver": "LEC",
            "Team": "Ferrari",
            "LapNumber": 2,
            "Stint": 1,
            "Compound": "SOFT",
            "LapTimeSeconds": 78.6,
            "Sector1Seconds": 23.5,
            "Sector2Seconds": 31.5,
            "Sector3Seconds": 23.6,
            "SpeedST": 322.0,
            "IsPitLap": False,
            "Deleted": False,
            "TrackStatus": "1",
        }
    )
    for k in range(6):
        lt = 82.8 + 0.05 * k
        rows.append(
            {
                "Driver": "LEC",
                "Team": "Ferrari",
                "LapNumber": 10 + k,
                "Stint": 2,
                "Compound": "MEDIUM",
                "LapTimeSeconds": lt,
                "Sector1Seconds": lt * 0.30,
                "Sector2Seconds": lt * 0.40,
                "Sector3Seconds": lt * 0.30,
                "SpeedST": 317.0,
                "IsPitLap": False,
                "Deleted": False,
                "TrackStatus": "1",
            }
        )

    stints = extract_stint_features(pd.DataFrame(rows), year=2024).set_index("Driver")
    assert stints.loc["VER", "quali_pace"] == pytest.approx(78.0)
    assert stints.loc["LEC", "quali_pace"] == pytest.approx(78.6)
    assert stints.loc["VER", "ideal_lap_gap"] >= -1e-9
    assert stints.loc["VER", "long_run_laps"] == 6.0
    # Fuel-burn (+0.059 s/lap) + Empirical-Bayes shrinkage keeps VER > LEC around their shrunk means
    assert 0.159 < stints.loc["VER", "tire_deg_slope"] < 0.209
    assert 0.109 < stints.loc["LEC", "tire_deg_slope"] < 0.159
    assert stints.loc["VER", "tire_deg_slope"] > stints.loc["LEC", "tire_deg_slope"]


def test_fuel_burn_correction_recovers_zero_deg_and_2026_rate():
    def _build_zero_deg_laps(burn_rate: float) -> pd.DataFrame:
        rows = []
        for drv, base in (("VER", 82.0), ("LEC", 82.4), ("NOR", 82.6)):
            for k in range(12):
                lt = base - burn_rate * k
                rows.append(
                    {
                        "Driver": drv,
                        "Team": drv,
                        "LapNumber": k + 1,
                        "Stint": 1,
                        "Compound": "MEDIUM",
                        "LapTimeSeconds": lt,
                        "Sector1Seconds": lt * 0.3,
                        "Sector2Seconds": lt * 0.4,
                        "Sector3Seconds": lt * 0.3,
                        "IsPitLap": False,
                        "Deleted": False,
                        "TrackStatus": "1",
                    }
                )
        return pd.DataFrame(rows)

    st_2024 = extract_stint_features(_build_zero_deg_laps(0.059), year=2024).set_index("Driver")
    assert st_2024.loc["VER", "tire_deg_slope"] == pytest.approx(0.0, abs=1e-4)
    assert st_2024.loc["LEC", "tire_deg_slope"] == pytest.approx(0.0, abs=1e-4)

    st_2026 = extract_stint_features(_build_zero_deg_laps(0.045), year=2026).set_index("Driver")
    assert st_2026.loc["VER", "tire_deg_slope"] == pytest.approx(0.0, abs=1e-4)


def test_sprint_lap1_exclusion_push_cool_push_guard_and_rookie_fp1():
    rows = []
    # VER Sprint Race: Lap 1 standing start (88.0) must be excluded; laps 2..11 steady with 1 traffic spike
    rows.append(
        {
            "Driver": "VER",
            "Team": "RBR",
            "LapNumber": 1,
            "Stint": 1,
            "Compound": "MEDIUM",
            "LapTimeSeconds": 88.0,
            "IsPitLap": False,
            "Deleted": False,
            "TrackStatus": "1",
        }
    )
    for k in range(2, 11):
        # 85.0s spike is within 1.07*p25 (85.6s) so it enters the stint, then gets trimmed by > 1.03*med
        lt = 85.0 if k == 5 else 82.0 - 0.059 * (k - 2)
        rows.append(
            {
                "Driver": "VER",
                "Team": "RBR",
                "LapNumber": k,
                "Stint": 1,
                "Compound": "MEDIUM",
                "LapTimeSeconds": lt,
                "IsPitLap": False,
                "Deleted": False,
                "TrackStatus": "1",
            }
        )
    # LEC alternating push-cool-push (+12% spikes) -> must be rejected as steady long run!
    for k, lt in enumerate([80.0, 90.0, 80.1, 90.2, 80.0, 90.1, 80.2, 90.0], start=2):
        rows.append(
            {
                "Driver": "LEC",
                "Team": "FER",
                "LapNumber": k,
                "Stint": 1,
                "Compound": "MEDIUM",
                "LapTimeSeconds": lt,
                "IsPitLap": False,
                "Deleted": False,
                "TrackStatus": "1",
            }
        )
    # NOR mild oscillating push-cool-push (+3.1% steps inside 1.03*med) -> rejected by step guard!
    for k, lt in enumerate([80.0, 82.5, 80.0, 82.5, 80.0, 82.5], start=2):
        rows.append(
            {
                "Driver": "NOR",
                "Team": "MCL",
                "LapNumber": k,
                "Stint": 1,
                "Compound": "MEDIUM",
                "LapTimeSeconds": lt,
                "IsPitLap": False,
                "Deleted": False,
                "TrackStatus": "1",
            }
        )

    st = extract_stint_features(pd.DataFrame(rows), year=2024, is_sprint_race=True).set_index("Driver")
    # VER has 9 laps (2..10), 1 spike trimmed -> 8 steady laps, detrended_mad near 0
    assert st.loc["VER", "long_run_laps"] == 8.0
    assert st.loc["VER", "long_run_consistency"] == pytest.approx(0.0, abs=1e-4)
    # LEC and NOR push-cool-push stints rejected
    assert st.loc["LEC", "long_run_laps"] == 0.0
    assert pd.isna(st.loc["LEC", "long_run_pace"])
    assert st.loc["NOR", "long_run_laps"] == 0.0
    assert pd.isna(st.loc["NOR", "long_run_pace"])

    # Rookie FP1 detection
    fp1_df = pd.DataFrame({"Driver": ["VER", "ANT", "LEC"], "Team": ["RBR", "MER", "FER"]})
    assert detect_rookie_fp1_drivers(fp1_df, {"VER", "LEC", "RUS"}) == {"ANT"}
    assert detect_rookie_fp1_drivers(fp1_df, set()) == set()


def test_within_session_track_evolution_detrending_and_rain_reset_guard():
    # 30 clean laps across 1800s with -2.0s track evolution (82.0s at t=0 -> 80.0s at t=1800)
    rows = []
    for i in range(30):
        t = i * (1800.0 / 29.0)
        drv = ["VER", "LEC", "NOR"][i % 3]
        base_offset = {"VER": 0.0, "LEC": 0.3, "NOR": 0.6}[drv]
        lt = base_offset + 82.0 - 2.0 * (t / 1800.0)
        rows.append(
            {
                "Driver": drv,
                "Team": drv,
                "LapNumber": (i // 3) + 1,
                "Stint": 1,
                "Compound": "SOFT",
                "LapStartSeconds": t,
                "LapTimeSeconds": lt,
                "Sector1Seconds": lt * 0.30,
                "Sector2Seconds": lt * 0.40,
                "Sector3Seconds": lt * 0.30,
                "IsPitLap": False,
                "Deleted": False,
                "TrackStatus": "1",
            }
        )
    dry_df = pd.DataFrame(rows)
    det = _detrend_track_evolution(dry_df)
    # Early VER lap at t=0 (originally 82.0s) must be brought down close to end-of-session 80.0s
    assert det.loc[0, "LapTimeSeconds"] < 80.5
    assert det.loc[27, "LapTimeSeconds"] == pytest.approx(dry_df.loc[27, "LapTimeSeconds"], abs=0.1)
    # Proportional sector scaling preserves S1 + S2 + S3 == LapTimeSeconds
    s_sum = det["Sector1Seconds"] + det["Sector2Seconds"] + det["Sector3Seconds"]
    assert np.allclose(s_sum, det["LapTimeSeconds"], atol=1e-6)

    # Rain reset: rolling 5-min median jumps +6% halfway through -> detrending must skip!
    rain_df = dry_df.copy()
    late_mask = rain_df["LapStartSeconds"] >= 900.0
    rain_df.loc[late_mask, "LapTimeSeconds"] = rain_df.loc[late_mask, "LapTimeSeconds"] * 1.065
    det_rain = _detrend_track_evolution(rain_df)
    assert np.allclose(det_rain["LapTimeSeconds"], rain_df["LapTimeSeconds"])


def test_compound_offset_and_empirical_bayes_5lap_vs_20lap_shrinkage():
    rows = []
    # Compound offsets: VER, LEC, NOR, PIA all run SOFT (80.0) & MEDIUM (80.6); ALB runs ONLY MEDIUM (80.6)
    for drv, off in (("VER", 0.0), ("LEC", 0.2), ("NOR", 0.4), ("PIA", 0.5)):
        rows.append(
            {
                "Driver": drv,
                "Team": drv,
                "LapNumber": 2,
                "Stint": 1,
                "Compound": "SOFT",
                "LapTimeSeconds": 80.0 + off,
                "Sector1Seconds": (80.0 + off) * 0.3,
                "Sector2Seconds": (80.0 + off) * 0.4,
                "Sector3Seconds": (80.0 + off) * 0.3,
                "IsPitLap": False,
                "Deleted": False,
                "TrackStatus": "1",
            }
        )
        rows.append(
            {
                "Driver": drv,
                "Team": drv,
                "LapNumber": 5,
                "Stint": 2,
                "Compound": "MEDIUM",
                "LapTimeSeconds": 80.6 + off,
                "Sector1Seconds": (80.6 + off) * 0.3,
                "Sector2Seconds": (80.6 + off) * 0.4,
                "Sector3Seconds": (80.6 + off) * 0.3,
                "IsPitLap": False,
                "Deleted": False,
                "TrackStatus": "1",
            }
        )
    # ALB only ran MEDIUM at 80.6s (same true pace as VER!)
    rows.append(
        {
            "Driver": "ALB",
            "Team": "WIL",
            "LapNumber": 2,
            "Stint": 1,
            "Compound": "MEDIUM",
            "LapTimeSeconds": 80.6,
            "Sector1Seconds": 80.6 * 0.3,
            "Sector2Seconds": 80.6 * 0.4,
            "Sector3Seconds": 80.6 * 0.3,
            "IsPitLap": False,
            "Deleted": False,
            "TrackStatus": "1",
        }
    )

    # Long runs for EB 5-lap vs 20-lap shrinkage (year=2024 -> +0.059 fuel burn correction)
    # 4 baseline drivers with 20-lap stints at 0.04 s/lap true deg (raw slope = 0.04 - 0.059 = -0.019)
    for drv in ("VER", "LEC", "NOR", "PIA"):
        for k in range(20):
            lt = 83.0 + (0.04 - 0.059) * k
            rows.append(
                {
                    "Driver": drv,
                    "Team": drv,
                    "LapNumber": 10 + k,
                    "Stint": 3,
                    "Compound": "MEDIUM",
                    "LapTimeSeconds": lt,
                    "IsPitLap": False,
                    "Deleted": False,
                    "TrackStatus": "1",
                }
            )
    # HAM: noisy 5-lap stint at +0.20 s/lap true deg
    for k in range(5):
        lt = 83.2 + (0.20 - 0.059) * k
        rows.append(
            {
                "Driver": "HAM",
                "Team": "MER",
                "LapNumber": 10 + k,
                "Stint": 3,
                "Compound": "MEDIUM",
                "LapTimeSeconds": lt,
                "IsPitLap": False,
                "Deleted": False,
                "TrackStatus": "1",
            }
        )
    # RUS: solid 20-lap stint at +0.20 s/lap true deg
    for k in range(20):
        lt = 83.2 + (0.20 - 0.059) * k
        rows.append(
            {
                "Driver": "RUS",
                "Team": "MER",
                "LapNumber": 10 + k,
                "Stint": 3,
                "Compound": "HARD",
                "LapTimeSeconds": lt,
                "IsPitLap": False,
                "Deleted": False,
                "TrackStatus": "1",
            }
        )

    st = extract_stint_features(pd.DataFrame(rows), year=2024).set_index("Driver")
    # ALB's MEDIUM-only 80.6s is adjusted down toward VER's SOFT 80.0s!
    assert st.loc["ALB", "best_lap"] < 80.15
    assert st.loc["ALB", "quali_pace"] < 80.15
    assert st.loc["ALB", "ideal_lap_gap"] == pytest.approx(0.0, abs=1e-6)

    # RUS's HARD long run (raw median = 84.54s) is adjusted faster onto modal MEDIUM-equivalent
    rus_raw_med = float(np.median([83.2 + (0.20 - 0.059) * k for k in range(20)]))
    assert st.loc["RUS", "long_run_pace"] < rus_raw_med - 0.15

    # Empirical-Bayes shrinkage: with realistic between-driver spread (20-lap baseline 0.04..0.08),
    # 5-lap HAM (+0.20) shrinks strongly toward grid mean while 20-lap RUS retains almost full signal
    assert st.loc["RUS", "tire_deg_slope"] > 0.19
    assert st.loc["RUS", "tire_deg_slope"] > st.loc["HAM", "tire_deg_slope"] + 0.03

    # Pure 5-lap outlier against tight 20-lap grid (0.03..0.05) shrinks >75% toward ~0.04
    tight_rows = [r for r in rows if r["Driver"] != "RUS"]
    st_tight = extract_stint_features(pd.DataFrame(tight_rows), year=2024).set_index("Driver")
    assert st_tight.loc["HAM", "tire_deg_slope"] < 0.08
    assert abs(st_tight.loc["VER", "tire_deg_slope"] - 0.04) < 0.01


def test_cross_era_normalization_pct_and_subsample_centering_bias_fix():
    # 1. Cross-era / cross-track-length invariance (% of session median best_lap): 65s vs 105s
    s_short = pd.DataFrame(
        {
            "Driver": ["VER", "HAM", "LEC"],
            "Team": ["RBR", "MER", "FER"],
            "quali_pace": [65.0 * 0.99, 65.0, 65.0 * 1.01],
            "best_lap": [65.0 * 0.99, 65.0, 65.0 * 1.01],
            "speed_trap_kmh": [330.0, 326.0, 324.0],
            "slow_corner_delta": [2.0, 0.0, -2.0],
            "n_clean_laps": [15, 16, 14],
            "long_run_laps": [0, 0, 0],
        }
    )
    s_long = pd.DataFrame(
        {
            "Driver": ["VER", "HAM", "LEC"],
            "Team": ["RBR", "MER", "FER"],
            "quali_pace": [105.0 * 0.99, 105.0, 105.0 * 1.01],
            "best_lap": [105.0 * 0.99, 105.0, 105.0 * 1.01],
            "speed_trap_kmh": [320.0, 316.0, 314.0],
            "slow_corner_delta": [2.0, 0.0, -2.0],
            "n_clean_laps": [20, 21, 19],
            "long_run_laps": [8, 8, 8],
        }
    )
    n1 = normalize_session_deltas(s_short).set_index("Driver")
    n2 = normalize_session_deltas(s_long).set_index("Driver")
    assert n1.loc["VER", "quali_pace_delta"] == pytest.approx(-1.0)
    assert n2.loc["VER", "quali_pace_delta"] == pytest.approx(-1.0)
    assert n1.loc["VER", "speed_trap_delta"] == pytest.approx(4.0)
    assert n2.loc["VER", "speed_trap_delta"] == pytest.approx(4.0)

    agg = aggregate_session_features(
        {"FP1": n1.reset_index(), "FP2": n2.reset_index()},
        {"FP3": 0.55, "FP2": 0.30, "FP1": 0.15},
    ).set_index("Driver")
    assert agg.loc["VER", "quali_pace_delta"] == pytest.approx(-1.0)
    assert agg.loc["VER", "sessions_used"] == "FP1,FP2"

    # 2. Subsample median-centering bias fix (<85% drivers with long_run_pace)
    # 10-car grid with median best_lap = 80.0s; only top 3 fastest cars (-1.25%, -1.0%, -0.75%) ran long runs!
    best_laps = [79.0, 79.2, 79.4, 79.7, 79.9, 80.1, 80.3, 80.5, 80.8, 81.0]  # median = 80.0
    lr_paces = [83.0, 83.2, 83.4] + [np.nan] * 7
    sparse_df = pd.DataFrame(
        {
            "Driver": [f"D{i}" for i in range(10)],
            "Team": [f"T{i // 2}" for i in range(10)],
            "best_lap": best_laps,
            "quali_pace": best_laps,
            "long_run_pace": lr_paces,
        }
    )
    norm_sp = normalize_session_deltas(sparse_df).set_index("Driver")
    # D1 (79.2s = -1.0% vs 80.0s) must stay anchored at -1.0%, NOT centered to 0.0%!
    assert norm_sp.loc["D0", "long_run_pace_delta"] == pytest.approx(-1.25)
    assert norm_sp.loc["D1", "long_run_pace_delta"] == pytest.approx(-1.00)
    assert norm_sp.loc["D2", "long_run_pace_delta"] == pytest.approx(-0.75)

    agg_sp = aggregate_session_features({"FP2": norm_sp.reset_index()}).set_index("Driver")
    assert agg_sp.loc["D1", "long_run_pace_delta"] == pytest.approx(-1.00)

    # 3. Night-circuit weights (FP2=0.50 > FP3=0.35) & <=2023 Sprint pre-quali (FP1=1.0)
    s_fp1 = pd.DataFrame({"Driver": ["VER", "LEC"], "quali_pace_delta": [-1.0, 1.0]})
    s_fp2 = pd.DataFrame({"Driver": ["VER", "LEC"], "quali_pace_delta": [0.0, 0.0]})
    s_fp3 = pd.DataFrame({"Driver": ["VER", "LEC"], "quali_pace_delta": [1.0, -1.0]})
    night_agg = aggregate_session_features(
        {"FP1": s_fp1, "FP2": s_fp2, "FP3": s_fp3},
        circuit_key="singapore",
        year=2024,
        is_sprint=False,
    ).set_index("Driver")
    # Night weights: 0.15*(-1) + 0.50*(0) + 0.35*(+1) = +0.20 (vs day weights: 0.15*(-1) + 0.55*(+1) = +0.40)
    assert night_agg.loc["VER", "quali_pace_delta"] == pytest.approx(0.20)

    sp23_agg = aggregate_session_features(
        {"FP1": s_fp1, "SQ": s_fp3, "S": s_fp3},
        circuit_key="baku",
        year=2023,
        is_sprint=True,
        stage="pre_quali",
    ).set_index("Driver")
    assert sp23_agg.loc["VER", "sessions_used"] == "FP1"
    assert sp23_agg.loc["VER", "quali_pace_delta"] == pytest.approx(-1.0)


def test_bounded_corner_windows_prevent_chicane_overlap_and_capture_shifted_apex():
    corners_df = pd.DataFrame(
        {
            "CornerId": ["1", "2", "3"],
            "Number": [1, 2, 3],
            "Letter": ["", "", ""],
            "Distance": [900.0, 955.0, 2200.0],
            "Angle": [90.0, -90.0, 45.0],
            "X": [0.0, 1.0, 2.0],
            "Y": [0.0, 1.0, 2.0],
        }
    )
    driver_tel = {
        "VER": [_make_lap_telemetry({900: 85, 955: 105, 2155: 192}, straight_speed=320)],
        "LEC": [_make_lap_telemetry({900: 82, 955: 102, 2245: 188}, straight_speed=320)],
    }
    res = extract_corner_and_speed_features(corners_df, driver_tel, track_length_m=5000.0)
    cat = res.corner_catalog.sort_values("Distance").reset_index(drop=True)
    assert float(cat.loc[0, "exit_distance_m"]) <= float(cat.loc[1, "entry_distance_m"])
    df = res.driver_features.set_index("Driver")
    assert df.loc["VER", "medium_corner_speed_kmh"] < 200.0
    assert df.loc["LEC", "medium_corner_speed_kmh"] < 200.0
    assert df.loc["VER", "medium_corner_delta"] > df.loc["LEC", "medium_corner_delta"]


def test_dataset_causal_ffill_never_leaks_future_fingerprints(tmp_path, monkeypatch):
    from f1_predictor.data.fastf1_loader import WeekendFormat, WeekendInfo
    from f1_predictor.features import dataset as ds_mod

    out_pq = tmp_path / "ds.parquet"
    # Pre-seed 2022 Monza with NaN fingerprint, 2022 Bahrain with valid fingerprint,
    # 2023 Bahrain with NaN, 2024 Monza with valid fingerprint
    seed = pd.DataFrame(
        [
            {"year": 2022, "round_number": 1, "circuit_key": "bahrain", "Driver": "VER", "pct_slow_corners": 0.45},
            {"year": 2022, "round_number": 16, "circuit_key": "monza", "Driver": "VER", "pct_slow_corners": np.nan},
            {"year": 2023, "round_number": 1, "circuit_key": "bahrain", "Driver": "VER", "pct_slow_corners": np.nan},
            {"year": 2024, "round_number": 16, "circuit_key": "monza", "Driver": "VER", "pct_slow_corners": 0.22},
        ]
    )
    seed.to_parquet(out_pq, index=False)

    class DummyLoader:
        def get_weekend_info(self, year, event):
            return WeekendInfo(
                year=year,
                round_number=1 if event == "Bahrain" else 16,
                event_name=f"{event} GP",
                country=event,
                location=event,
                circuit_key=event.lower(),
                weekend_format=WeekendFormat.STANDARD,
                sessions={},
            )

    res = ds_mod.build_multi_weekend_dataset(
        DummyLoader(),
        [(2022, "Bahrain"), (2022, "Monza"), (2023, "Bahrain"), (2024, "Monza")],
        output_path=out_pq,
        use_cache_file=True,
    ).set_index(["year", "circuit_key"])

    # Past -> future forward-fill works (2022 Bahrain -> 2023 Bahrain)
    assert res.loc[(2023, "bahrain"), "pct_slow_corners"] == pytest.approx(0.45)
    # Future -> past backfill MUST NEVER happen (2024 Monza must NOT leak into 2022 Monza)
    assert pd.isna(res.loc[(2022, "monza"), "pct_slow_corners"])


def test_openf1_2023_sprint_conflict7_and_coalesced_team_and_dnf_order():
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "build_full_openf1_dataset.py"
    spec = importlib.util.spec_from_file_location("build_full_openf1_dataset", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class MockOpenF1:
        def get_sessions(self, year: int) -> pd.DataFrame:
            return pd.DataFrame(
                [
                    {"session_key": 101, "meeting_key": 50, "session_name": "Practice 1", "date_start": "2023-04-28T09:30:00Z", "circuit_short_name": "Baku", "country_name": "Azerbaijan"},
                    {"session_key": 102, "meeting_key": 50, "session_name": "Qualifying", "date_start": "2023-04-28T13:00:00Z", "circuit_short_name": "Baku", "country_name": "Azerbaijan"},
                    {"session_key": 103, "meeting_key": 50, "session_name": "Sprint Shootout", "date_start": "2023-04-29T08:30:00Z", "circuit_short_name": "Baku", "country_name": "Azerbaijan"},
                    {"session_key": 104, "meeting_key": 50, "session_name": "Sprint", "date_start": "2023-04-29T13:30:00Z", "circuit_short_name": "Baku", "country_name": "Azerbaijan"},
                    {"session_key": 105, "meeting_key": 50, "session_name": "Race", "date_start": "2023-04-30T11:00:00Z", "circuit_short_name": "Baku", "country_name": "Azerbaijan"},
                ]
            )

        def get_drivers(self, sk: int) -> pd.DataFrame:
            return pd.DataFrame(
                [
                    {"driver_number": 1, "name_acronym": "VER", "team_name": "Red Bull Racing"},
                    {"driver_number": 16, "name_acronym": "LEC", "team_name": "Ferrari"},
                    {"driver_number": 2, "name_acronym": "SAR", "team_name": "Williams"},
                ]
            )

        def get_laps(self, sk: int) -> pd.DataFrame:
            if sk == 101:
                return pd.DataFrame()  # Dead FP1 on 2023 Sprint weekend
            rows = []
            for dn, base in ((1, 102.0), (16, 102.5), (2, 103.5)):
                for lap in range(2, 8):
                    rows.append(
                        {
                            "driver_number": dn,
                            "lap_number": lap,
                            "lap_duration": base + 0.02 * lap,
                            "duration_sector_1": 34.0,
                            "duration_sector_2": 34.0,
                            "duration_sector_3": base - 68.0,
                            "st_speed": 330.0,
                            "is_pit_out_lap": False,
                        }
                    )
            return pd.DataFrame(rows)

        def get_stints(self, sk: int) -> pd.DataFrame:
            return pd.DataFrame(
                [
                    {"driver_number": dn, "stint_number": 1, "compound": "SOFT", "lap_start": 1, "lap_end": 8}
                    for dn in (1, 16, 2)
                ]
            )

        def _get(self, ep: str, params=None):
            sk = (params or {}).get("session_key")
            if ep == "session_result" and sk == 102:
                # SAR missed Q result, but is in R and drivers
                return [
                    {"driver_number": 1, "position": 1, "duration": [101.0, 100.5, 100.0]},
                    {"driver_number": 16, "position": 2, "duration": [101.5, 101.0, 100.4]},
                ]
            if ep == "session_result" and sk == 104:
                return [
                    {"driver_number": 1, "position": 1, "points": 8.0},
                    {"driver_number": 16, "position": 2, "points": 7.0},
                ]
            if ep == "session_result" and sk == 105:
                return [
                    {"driver_number": 1, "position": 1, "points": 25.0, "number_of_laps": 51, "dnf": False, "dns": False, "dsq": False},
                    # Two unclassified DNFs out of API order (driver 2 did MORE laps than driver 16 -> must finish ahead!)
                    {"driver_number": 16, "position": None, "points": 0.0, "number_of_laps": 15, "dnf": True, "dns": False, "dsq": False},
                    {"driver_number": 2, "position": None, "points": 0.0, "number_of_laps": 40, "dnf": True, "dns": False, "dsq": False},
                ]
            return []

        def _cache_path(self, ep, params=None, raw_query=None):
            return Path("__nonexistent_cache__")

        def fetch_starting_grid(self, *args, **kwargs):
            return pd.DataFrame(
                [
                    {"driver_number": 1, "grid_position": 2, "lap_duration": 100.0},
                    {"driver_number": 16, "grid_position": 1, "lap_duration": 100.4},
                ]
            )

    out = mod.build_openf1_season(MockOpenF1(), 2023).set_index("Driver")
    # Conflict #7: dead FP1 on 2023 Sprint MUST NOT fall back to SQ/S for pre-Quali features!
    assert out["quali_pace_delta"].isna().all()
    assert out["best_lap_delta"].isna().all()
    # Pre-race long runs from Sprint ARE still populated
    assert out["long_run_pace_delta"].notna().all()
    # SAR (missing from Q result) still has coalesced Team = "Williams" and quali_no_time_flag = True
    assert out.loc["SAR", "Team"] == "Williams"
    assert bool(out.loc["SAR", "quali_no_time_flag"]) is True
    # SAR started from pit lane (missing from non-empty starting_grid)
    assert bool(out.loc["SAR", "pit_lane_start_flag"]) is True
    assert out.loc["SAR", "grid_position"] == pytest.approx(3.0)
    # VER qualified P1 -> grid P2 => grid_penalty_delta = +1.0
    assert out.loc["VER", "grid_penalty_delta"] == pytest.approx(1.0)
    # DNF order by descending number_of_laps: SAR (40 laps) = P2 ahead of LEC (15 laps) = P3
    assert out.loc["SAR", "race_position"] == pytest.approx(2.0)
    assert out.loc["LEC", "race_position"] == pytest.approx(3.0)
    assert out.loc["VER", "sprint_points"] == pytest.approx(8.0)
    assert out.loc["VER", "race_date"] == "2023-04-30"


def test_build_weekend_features_filters_rookie_fp1_and_protects_2022_sprint_quali():
    from f1_predictor.data.fastf1_loader import WeekendFormat, WeekendInfo
    from f1_predictor.features import dataset as ds_mod

    def _laps(entries: list[tuple[str, str, float, int, str]]):
        rows = []
        for drv, team, base_t, n_laps, comp in entries:
            for lap in range(2, 2 + n_laps):
                lt = base_t + 0.01 * lap
                rows.append(
                    {
                        "Driver": drv,
                        "Team": team,
                        "LapNumber": lap,
                        "Stint": 1,
                        "Compound": comp,
                        "LapTimeSeconds": lt,
                        "Sector1Seconds": lt * 0.30,
                        "Sector2Seconds": lt * 0.40,
                        "Sector3Seconds": lt * 0.30,
                        "SpeedST": 325.0,
                        "IsPitLap": False,
                        "Deleted": False,
                        "TrackStatus": "1",
                    }
                )
        return pd.DataFrame(rows)

    corners_df = pd.DataFrame(
        {
            "CornerId": ["1", "2"],
            "Number": [1, 2],
            "Letter": ["", ""],
            "Distance": [800.0, 2500.0],
            "Angle": [90.0, 45.0],
            "X": [0.0, 1.0],
            "Y": [0.0, 1.0],
        }
    )
    tel_map = {
        "VER": [_make_lap_telemetry({800: 100.0, 2500: 230.0}, straight_speed=325.0)],
        "LEC": [_make_lap_telemetry({800: 95.0, 2500: 225.0}, straight_speed=320.0)],
    }

    class MockLoader:
        def get_weekend_info(self, year: int, event):
            return WeekendInfo(
                year=2022,
                round_number=11,
                event_name="Austrian Grand Prix",
                country="Austria",
                location="Spielberg",
                circuit_key="austria",
                weekend_format=WeekendFormat.SPRINT,
                sessions={
                    "FP1": pd.Timestamp("2022-07-08 11:30:00"),
                    "Q": pd.Timestamp("2022-07-08 15:00:00"),
                    "FP2": pd.Timestamp("2022-07-09 10:30:00"),
                    "S": pd.Timestamp("2022-07-09 14:30:00"),
                    "R": pd.Timestamp("2022-07-10 13:00:00"),
                },
            )

        def load_session(self, year: int, event, code: str, telemetry: bool = True):
            class Sess:
                pass

            s = Sess()
            s.code = code
            if code == "S":
                s.results = pd.DataFrame(
                    [
                        {"Abbreviation": "VER", "Position": 1.0, "Points": 8.0, "Status": "Finished"},
                        {"Abbreviation": "LEC", "Position": 2.0, "Points": 7.0, "Status": "Finished"},
                    ]
                )
            return s

        def extract_normalized_laps(self, sess):
            if sess.code == "FP1":
                # Rookie GIO runs FP1 only; VER & LEC run FP1
                return _laps(
                    [
                        ("VER", "Red Bull", 66.0, 2, "SOFT"),
                        ("LEC", "Ferrari", 66.4, 2, "SOFT"),
                        ("GIO", "Haas", 69.0, 2, "SOFT"),
                    ]
                )
            if sess.code == "FP2":
                # Post-Q FP2 has reversed quali speed to verify it does NOT leak into quali_pace_delta
                return _laps(
                    [
                        ("VER", "Red Bull", 68.0, 6, "MEDIUM"),
                        ("LEC", "Ferrari", 66.0, 6, "MEDIUM"),
                    ]
                )
            # Sprint race S: VER faster long run than LEC
            return _laps(
                [
                    ("VER", "Red Bull", 68.0, 7, "MEDIUM"),
                    ("LEC", "Ferrari", 68.8, 7, "MEDIUM"),
                ]
            )

        def extract_circuit_corners(self, sess):
            return corners_df.copy(), 4318.0

        def extract_driver_representative_telemetry(self, sess, top_n_laps: int = 2):
            return tel_map

        def extract_qualifying_targets(self, sess):
            return pd.DataFrame(
                [
                    {"Driver": "VER", "Team": "Red Bull", "quali_position": 1.0, "quali_best_time": 65.0, "quali_time_delta": -0.2, "quali_pct_delta": -0.3, "quali_no_time_flag": False},
                    {"Driver": "LEC", "Team": "Ferrari", "quali_position": 2.0, "quali_best_time": 65.4, "quali_time_delta": 0.2, "quali_pct_delta": 0.3, "quali_no_time_flag": False},
                ]
            )

        def extract_race_targets(self, sess, quali_targets=None):
            return pd.DataFrame(
                [
                    {"Driver": "VER", "Team": "Red Bull", "race_position": 2.0, "grid_position": 1.0, "pit_lane_start_flag": False, "grid_penalty_delta": 0.0, "race_points": 18.0, "race_status": "Finished", "race_classified": True, "race_date": "2022-07-10"},
                    {"Driver": "LEC", "Team": "Ferrari", "race_position": 1.0, "grid_position": 2.0, "pit_lane_start_flag": False, "grid_penalty_delta": 0.0, "race_points": 25.0, "race_status": "Finished", "race_classified": True, "race_date": "2022-07-10"},
                ]
            )

    df, info, _ = ds_mod.build_weekend_features(MockLoader(), 2022, "Austria", include_targets=True)
    df_idx = df.set_index("Driver")
    # FP1-only rookie GIO filtered out
    assert "GIO" not in df_idx.index
    # 2022 Sprint quali_pace_delta comes strictly from FP1 (VER faster -> negative, LEC slower -> positive)
    assert df_idx.loc["VER", "quali_pace_delta"] < 0.0
    assert df_idx.loc["LEC", "quali_pace_delta"] > 0.0
    # Race Sprint targets & metadata preserved cleanly
    assert df_idx.loc["VER", "sprint_points"] == pytest.approx(8.0)
    assert df_idx.loc["LEC", "sprint_points"] == pytest.approx(7.0)
    assert df_idx.loc["VER", "race_date"] == "2022-07-10"
    assert "ideal_lap_gap_delta" in df_idx.columns
    assert "grid_penalty_delta" in df_idx.columns
