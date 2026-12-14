"""Unit tests for corner segmentation, stint filtering, and cross-era normalization."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from f1_predictor.features.corners import (
    classify_corner_speed,
    extract_corner_and_speed_features,
)
from f1_predictor.features.normalize import (
    aggregate_session_features,
    normalize_session_deltas,
)
from f1_predictor.features.stints import extract_stint_features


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
        # Smooth V-shaped dip within ±80m of apex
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
    # Corners: T1 slow (~95), T2 medium (~165), T3 fast (~245), T4 slow (~110)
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
    # VER is +5/+4 -> +4.5 km/h above median LEC in slow corners, +7 in fast corners
    assert df.loc["VER", "slow_corner_delta"] > 3.5
    assert df.loc["LEC", "slow_corner_delta"] == pytest.approx(0.0, abs=0.5)
    assert df.loc["NOR", "fast_corner_delta"] < -5.0
    assert df.loc["VER", "top_speed_kmh"] > df.loc["NOR", "top_speed_kmh"]


def test_stint_filtering_quali_vs_long_run_and_deg():
    rows = []
    # Driver A: Stint 1 = 2-lap SOFT quali sim (~78.0s); Stint 2 = 6-lap MEDIUM long run with +0.15s/lap deg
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
    # Add pit out lap that must be excluded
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
    # Driver B: slower quali (78.6s) and slower long run (82.8s) with lower deg (0.05s/lap)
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

    stints = extract_stint_features(pd.DataFrame(rows)).set_index("Driver")
    assert stints.loc["VER", "quali_pace"] == pytest.approx(78.0)
    assert stints.loc["LEC", "quali_pace"] == pytest.approx(78.6)
    assert stints.loc["VER", "long_run_laps"] == 6.0
    assert stints.loc["VER", "tire_deg_slope"] == pytest.approx(0.15, abs=1e-4)
    assert stints.loc["LEC", "tire_deg_slope"] == pytest.approx(0.05, abs=1e-4)


def test_cross_era_normalization_and_missing_session_aggregation():
    # Simulate 2019 (faster cars, 75s) vs 2022 (slower cars, 80s) -> deltas must be identical!
    s1 = pd.DataFrame(
        {
            "Driver": ["VER", "HAM", "LEC"],
            "Team": ["RBR", "MER", "FER"],
            "quali_pace": [75.0, 75.3, 75.6],
            "best_lap": [75.0, 75.3, 75.6],
            "speed_trap_kmh": [330.0, 326.0, 324.0],
            "slow_corner_delta": [2.0, 0.0, -2.0],
            "n_clean_laps": [15, 16, 14],
            "long_run_laps": [0, 0, 0],
        }
    )
    s2 = pd.DataFrame(
        {
            "Driver": ["VER", "HAM", "LEC"],
            "Team": ["RBR", "MER", "FER"],
            "quali_pace": [80.0, 80.3, 80.6],
            "best_lap": [80.0, 80.3, 80.6],
            "speed_trap_kmh": [320.0, 316.0, 314.0],
            "slow_corner_delta": [2.0, 0.0, -2.0],
            "n_clean_laps": [20, 21, 19],
            "long_run_laps": [8, 8, 8],
        }
    )
    n1 = normalize_session_deltas(s1).set_index("Driver")
    n2 = normalize_session_deltas(s2).set_index("Driver")
    assert n1.loc["VER", "quali_pace_delta"] == pytest.approx(-0.3)
    assert n2.loc["VER", "quali_pace_delta"] == pytest.approx(-0.3)
    assert n1.loc["VER", "speed_trap_delta"] == pytest.approx(4.0)
    assert n2.loc["VER", "speed_trap_delta"] == pytest.approx(4.0)

    # Aggregate when FP3 is missing (FP1 + FP2 fallback)
    agg = aggregate_session_features(
        {"FP1": n1.reset_index(), "FP2": n2.reset_index()},
        {"FP3": 0.55, "FP2": 0.30, "FP1": 0.15},
    ).set_index("Driver")
    assert agg.loc["VER", "quali_pace_delta"] == pytest.approx(-0.3)
    assert agg.loc["VER", "sessions_used"] == "FP1,FP2"


def test_bounded_corner_windows_prevent_chicane_overlap_and_capture_shifted_apex():
    # Two tight chicane corners 55m apart (would overlap with fixed ±50m!) + a wide sweeper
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
    # Driver A takes an early apex at T3 (2155m, 192 km/h); Driver B takes a late apex (2245m, 188 km/h)
    driver_tel = {
        "VER": [_make_lap_telemetry({900: 85, 955: 105, 2155: 192}, straight_speed=320)],
        "LEC": [_make_lap_telemetry({900: 82, 955: 102, 2245: 188}, straight_speed=320)],
    }
    res = extract_corner_and_speed_features(corners_df, driver_tel, track_length_m=5000.0)
    cat = res.corner_catalog.sort_values("Distance").reset_index(drop=True)
    # Tight chicane corners must NOT overlap
    assert float(cat.loc[0, "exit_distance_m"]) <= float(cat.loc[1, "entry_distance_m"])
    # Both VER (early apex) and LEC (late apex) must have their true T3 minimum captured (<200 km/h)
    df = res.driver_features.set_index("Driver")
    assert df.loc["VER", "medium_corner_speed_kmh"] < 200.0
    assert df.loc["LEC", "medium_corner_speed_kmh"] < 200.0
    assert df.loc["VER", "medium_corner_delta"] > df.loc["LEC", "medium_corner_delta"]
