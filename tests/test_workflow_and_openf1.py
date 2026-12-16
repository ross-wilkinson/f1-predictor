"""Tests for Standard/Sprint weekend workflow orchestration and OpenF1 fallback client."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pandas as pd
import pytest

from f1_predictor.data.fastf1_loader import (
    FastF1Loader,
    SessionUnavailableError,
    WeekendFormat,
    WeekendInfo,
)
from f1_predictor.data.openf1_client import OpenF1Client
from f1_predictor.workflow import RaceWeekendWorkflow


def _standard_weekend() -> WeekendInfo:
    return WeekendInfo(
        year=2024,
        round_number=16,
        event_name="Italian Grand Prix",
        country="Italy",
        location="Monza",
        circuit_key="monza",
        weekend_format=WeekendFormat.STANDARD,
        sessions={
            "FP1": pd.Timestamp("2024-08-30 11:30:00", tz="UTC"),
            "FP2": pd.Timestamp("2024-08-30 15:00:00", tz="UTC"),
            "FP3": pd.Timestamp("2024-08-31 10:30:00", tz="UTC"),
            "Q": pd.Timestamp("2024-08-31 14:00:00", tz="UTC"),
            "R": pd.Timestamp("2024-09-01 13:00:00", tz="UTC"),
        },
    )


def _sprint_weekend() -> WeekendInfo:
    return WeekendInfo(
        year=2024,
        round_number=11,
        event_name="Austrian Grand Prix",
        country="Austria",
        location="Spielberg",
        circuit_key="austria",
        weekend_format=WeekendFormat.SPRINT,
        sessions={
            "FP1": pd.Timestamp("2024-06-28 10:30:00", tz="UTC"),
            "SQ": pd.Timestamp("2024-06-28 14:30:00", tz="UTC"),
            "S": pd.Timestamp("2024-06-29 10:00:00", tz="UTC"),
            "Q": pd.Timestamp("2024-06-29 14:00:00", tz="UTC"),
            "R": pd.Timestamp("2024-06-30 13:00:00", tz="UTC"),
        },
    )


def test_execution_plan_standard_and_sprint_auto_stages():
    # Before Sprint finishes -> auto selects early Sprint stage (FP1 only)
    early_wf = RaceWeekendWorkflow(
        loader=MagicMock(),
        now_fn=lambda: datetime(2024, 6, 28, 12, 30, tzinfo=timezone.utc),
    )
    stage, primary, fallback = early_wf.determine_execution_plan(_sprint_weekend(), stage="auto")
    assert stage == "sprint"
    assert primary == ["FP1"]

    # After Sprint + 35min window -> auto selects GP stage (FP1 + SQ + S)
    late_wf = RaceWeekendWorkflow(
        loader=MagicMock(),
        now_fn=lambda: datetime(2024, 6, 29, 11, 30, tzinfo=timezone.utc),
    )
    stage, primary, fallback = late_wf.determine_execution_plan(_sprint_weekend(), stage="auto")
    assert stage == "gp"
    assert primary == ["FP1", "SQ", "S"]
    assert fallback == ["FP1", "SQ"]

    # Standard weekend always targets FP1-FP3 with FP1+FP2 fallback
    stage, primary, fallback = late_wf.determine_execution_plan(_standard_weekend(), stage="auto")
    assert stage == "gp"
    assert primary == ["FP1", "FP2", "FP3"]
    assert fallback == ["FP1", "FP2"]


def test_polling_falls_back_to_fp1_fp2_when_fp3_times_out(monkeypatch):
    mock_loader = MagicMock()
    mock_loader.get_weekend_info.return_value = _standard_weekend()
    mock_loader.load_session.side_effect = SessionUnavailableError("FP3 not published yet")

    wf = RaceWeekendWorkflow(loader=mock_loader, sleep_fn=lambda _: None)

    captured_sessions: list[str] = []

    def fake_build_weekend_features(loader, year, event, **kwargs):
        captured_sessions.extend(kwargs["practice_sessions"])
        df = pd.DataFrame(
            {
                "Driver": ["VER", "LEC"],
                "Team": ["RBR", "FER"],
                "sessions_used": ["FP1,FP2", "FP1,FP2"],
                "circuit_key": ["monza", "monza"],
            }
        )
        return df, _standard_weekend(), pd.DataFrame()

    monkeypatch.setattr("f1_predictor.workflow.build_weekend_features", fake_build_weekend_features)

    mock_q = MagicMock()
    mock_q.predict_ranking.return_value = pd.DataFrame({"Driver": ["VER", "LEC"], "pred_quali_pos": [1, 2]})
    mock_r = MagicMock()
    mock_r.predict_ranking.return_value = pd.DataFrame({"Driver": ["VER", "LEC"], "pred_race_pos": [1, 2]})

    bundle = wf.run_weekend_prediction(
        2024,
        "Monza",
        mock_q,
        mock_r,
        poll=True,
        max_wait_minutes=0,
        poll_interval_seconds=1,
    )
    assert bundle.used_fallback is True
    assert captured_sessions == ["FP1", "FP2"]
    assert bundle.sessions_used == ["FP1", "FP2"]


def test_openf1_client_normalizes_laps_and_stints(monkeypatch):
    client = OpenF1Client()

    def fake_get(endpoint, params=None):
        if endpoint == "sessions":
            return [
                {
                    "session_key": 9501,
                    "session_name": "Practice 3",
                    "circuit_short_name": "Monza",
                    "country_name": "Italy",
                    "location": "Monza",
                }
            ]
        if endpoint == "drivers":
            return [{"driver_number": 1, "name_acronym": "VER", "team_name": "Red Bull Racing"}]
        if endpoint == "stints":
            return [{"driver_number": 1, "stint_number": 1, "compound": "SOFT", "lap_start": 1, "lap_end": 3}]
        if endpoint == "laps":
            return [
                {
                    "driver_number": 1,
                    "lap_number": 2,
                    "lap_duration": 80.123,
                    "duration_sector_1": 27.1,
                    "duration_sector_2": 27.5,
                    "duration_sector_3": 25.523,
                    "st_speed": 344.0,
                    "i2_speed": 330.0,
                    "is_pit_out_lap": False,
                }
            ]
        return []

    monkeypatch.setattr(client, "_get", fake_get)
    df = client.fetch_normalized_laps(2024, "Monza", "FP3")
    assert len(df) == 1
    assert df.loc[0, "Driver"] == "VER"
    assert df.loc[0, "Compound"] == "SOFT"
    assert df.loc[0, "SpeedST"] == pytest.approx(344.0)
    assert df.loc[0, "Source"] == "openf1"


def test_openf1_disk_cache_avoids_duplicate_http_calls(tmp_path, monkeypatch):
    client = OpenF1Client(cache_dir=tmp_path, use_cache=True, min_interval=0.0)
    calls = {"n": 0}

    class FakeResp:
        status_code = 200
        headers: dict[str, str] = {}

        def raise_for_status(self):
            return None

        def json(self):
            return [{"session_key": 9999, "session_name": "Practice 1"}]

    def fake_session_get(url, params=None, timeout=None):
        calls["n"] += 1
        return FakeResp()

    monkeypatch.setattr(client._session, "get", fake_session_get)
    first = client._get("sessions", {"year": 2024})
    second = client._get("sessions", {"year": 2024})
    assert first == second
    assert calls["n"] == 1


def _load_corner_speed_script_module():
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "cache_openf1_corner_speeds.py"
    spec = importlib.util.spec_from_file_location("cache_openf1_corner_speeds", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_corner_speed_2023_sprint_never_leaks_post_quali_sq_and_enforces_timestamp_guard(monkeypatch):
    mod = _load_corner_speed_script_module()

    fp1_sk, q_sk, sq_sk, ss_sk, fp2_sk = 9001, 9002, 9003, 9004, 9005
    sessions_2023 = pd.DataFrame(
        [
            {"session_key": fp1_sk, "session_name": "Practice 1", "date_start": "2023-04-28T09:30:00+00:00"},
            {"session_key": q_sk, "session_name": "Qualifying", "date_start": "2023-04-28T13:00:00+00:00"},
            {"session_key": sq_sk, "session_name": "Sprint Qualifying", "date_start": "2023-04-29T08:30:00+00:00"},
            {"session_key": ss_sk, "session_name": "Sprint Shootout", "date_start": "2023-04-29T08:30:00+00:00"},
        ]
    )

    drivers_df = pd.DataFrame(
        [
            {"driver_number": 1, "name_acronym": "VER"},
            {"driver_number": 11, "name_acronym": "PER"},
            {"driver_number": 16, "name_acronym": "LEC"},
            {"driver_number": 55, "name_acronym": "SAI"},
        ]
    )
    valid_laps_df = pd.DataFrame(
        [
            {
                "driver_number": dn,
                "lap_number": 3,
                "lap_duration": 101.0 + i * 0.2,
                "date_start": "2023-04-29T08:40:00+00:00",
                "is_pit_out_lap": False,
            }
            for i, dn in enumerate((1, 11, 16, 55))
        ]
    )

    requested_lap_sks: list[int] = []

    class FakeClient:
        def get_laps(self, sk: int) -> pd.DataFrame:
            requested_lap_sks.append(sk)
            if sk == fp1_sk:
                return pd.DataFrame()  # Simulate dead/missing FP1 telemetry
            return valid_laps_df.copy()

        def get_drivers(self, sk: int) -> pd.DataFrame:
            return drivers_df.copy()

    def fake_best_clean(client, session_chain, track_len, stats):
        scode, sk, cands = session_chain[0]
        meta = cands[0]
        parsed = {
            "t_grid": [0.0, 50.0, 100.0],
            "dist_vdt": [0.0, 500.0, 5000.0],
            "spd_grid": [250.0, 110.0, 260.0],
            "bad_grid": [False, False, False],
            "valid_thr": [100.0, 20.0, 100.0],
        }
        import numpy as np

        parsed_np = {k: np.asarray(v) for k, v in parsed.items()}
        return scode, {"location": []}, meta, parsed_np

    monkeypatch.setattr(mod, "_load_best_clean_driver_lap", fake_best_clean)

    client = FakeClient()
    geom = {
        "trackLengthM": 5000.0,
        "corners": [{"id": "1", "entryDistance": 400.0, "exitDistance": 600.0, "regime": "slow"}],
    }
    stats = {"api_calls": 0, "cache_hits": 0, "quali_cache_hits": 0, "quali_cached": 0}

    # 1) 2023 Sprint weekend: dead FP1 MUST NOT fall back to post-Quali SQ / Sprint Shootout
    out_2023 = mod.process_weekend(client, 2023, "baku", sessions_2023, None, geom, stats)
    assert out_2023.empty
    assert sq_sk not in requested_lap_sks
    assert ss_sk not in requested_lap_sks

    # Direct helper check with 2023-style timestamps also blocks SQ even if year arg is omitted
    assert (
        mod._select_weekend_driver_sessions(
            client,
            sessions_2023,
            None,
            session_order=[("SQ", "Sprint Qualifying"), ("SQ", "Sprint Shootout")],
        )
        == {}
    )

    # 2) Strict timestamp guard blocks any session whose date_start >= Qualifying.date_start (e.g. post-Q FP2)
    sessions_post_q_fp2 = pd.DataFrame(
        [
            {"session_key": fp1_sk, "session_name": "Practice 1", "date_start": "2024-05-03T10:00:00+00:00"},
            {"session_key": q_sk, "session_name": "Qualifying", "date_start": "2024-05-03T15:00:00+00:00"},
            {"session_key": fp2_sk, "session_name": "Practice 2", "date_start": "2024-05-04T10:00:00+00:00"},
        ]
    )
    chains_fp = mod._select_weekend_driver_sessions(client, sessions_post_q_fp2, None, year=2024)
    assert chains_fp == {}
    assert fp2_sk not in requested_lap_sks

    # 3) 2024+ Sprint weekend where SQ.date_start < Qualifying.date_start IS allowed as fallback
    sessions_2024 = pd.DataFrame(
        [
            {"session_key": fp1_sk, "session_name": "Practice 1", "date_start": "2024-04-19T03:30:00+00:00"},
            {"session_key": sq_sk, "session_name": "Sprint Qualifying", "date_start": "2024-04-19T07:30:00+00:00"},
            {"session_key": q_sk, "session_name": "Qualifying", "date_start": "2024-04-20T07:00:00+00:00"},
        ]
    )
    out_2024 = mod.process_weekend(client, 2024, "shanghai", sessions_2024, None, geom, stats)
    assert len(out_2024) == 4
    assert set(out_2024["fp_source_session"]) == {"SQ"}


def test_openf1_fetch_starting_grid_fallbacks_and_sprint_guard(monkeypatch):
    client = OpenF1Client(use_cache=False, min_interval=0.0)

    # Case 1: race_session_key returns empty -> falls back to quali_session_key
    calls_1: list[tuple[str, dict | None]] = []

    def fake_get_quali_fallback(endpoint, params=None):
        calls_1.append((endpoint, params))
        if endpoint == "starting_grid" and params == {"session_key": 9472}:
            return []
        if endpoint == "starting_grid" and params == {"session_key": 9468}:
            return [
                {"driver_number": 16, "position": 2, "lap_duration": 89.4},
                {"driver_number": 1, "position": 1, "lap_duration": 89.1},
            ]
        return []

    monkeypatch.setattr(client, "_get", fake_get_quali_fallback)
    df1 = client.fetch_starting_grid(
        2024,
        "Bahrain",
        race_session_key=9472,
        quali_session_key=9468,
        meeting_key=1229,
    )
    assert [c[1] for c in calls_1] == [{"session_key": 9472}, {"session_key": 9468}]
    assert df1["driver_number"].tolist() == [1, 16]
    assert df1["grid_position"].tolist() == [1, 2]
    assert df1["lap_duration"].tolist() == pytest.approx([89.1, 89.4])

    # Case 2: race & quali session_key queries return empty -> meeting_key fallback filters out Sprint grid
    def fake_get_meeting_fallback(endpoint, params=None):
        if endpoint == "starting_grid" and params in ({"session_key": 9500}, {"session_key": 9498}):
            return []
        if endpoint == "starting_grid" and params == {"meeting_key": 1240}:
            return [
                # Sprint grid row (must be ignored!)
                {"session_key": 9495, "driver_number": 81, "position": 1, "lap_duration": 81.0},
                # Main Qualifying grid row (must be kept!)
                {"session_key": 9498, "driver_number": 4, "grid_position": 1, "lap_duration": 80.5},
                {"session_key": 9498, "driver_number": 1, "position": 2, "lap_duration": 80.7},
            ]
        return []

    monkeypatch.setattr(client, "_get", fake_get_meeting_fallback)
    df2 = client.fetch_starting_grid(
        2024,
        "Austria",
        race_session_key=9500,
        quali_session_key=9498,
        meeting_key=1240,
    )
    assert df2["driver_number"].tolist() == [4, 1]
    assert df2["grid_position"].tolist() == [1, 2]
    assert 81 not in df2["driver_number"].tolist()


def test_normalize_openf1_laps_tyrelife_lapstart_and_pitin():
    drivers_df = pd.DataFrame(
        [
            {"driver_number": 1, "name_acronym": "VER", "team_name": "Red Bull Racing"},
            {"driver_number": 16, "name_acronym": "LEC", "team_name": "Ferrari"},
        ]
    )
    stints_df = pd.DataFrame(
        [
            {
                "driver_number": 1,
                "stint_number": 1,
                "compound": "MEDIUM",
                "lap_start": 1,
                "lap_end": 3,
                "tyre_age_at_start": 0,
            },
            {
                "driver_number": 1,
                "stint_number": 2,
                "compound": "HARD",
                "lap_start": 4,
                "lap_end": 5,
                "tyre_age_at_start": 2,
            },
            {
                "driver_number": 16,
                "stint_number": 1,
                "compound": "SOFT",
                "lap_start": 1,
                "lap_end": 2,
                "tyre_age_at_start": 1,
            },
        ]
    )
    laps_df = pd.DataFrame(
        [
            {
                "driver_number": 1,
                "lap_number": 1,
                "date_start": "2024-09-01T13:00:00+00:00",
                "lap_duration": 84.0,
                "duration_sector_1": 28.0,
                "duration_sector_2": 28.0,
                "duration_sector_3": 28.0,
                "st_speed": 330.0,
                "is_pit_out_lap": False,
            },
            {
                "driver_number": 1,
                "lap_number": 2,
                "date_start": "2024-09-01T13:01:24+00:00",
                "lap_duration": 83.5,
                "duration_sector_1": 27.8,
                "duration_sector_2": 27.9,
                "duration_sector_3": 27.8,
                "st_speed": 332.0,
                "is_pit_out_lap": False,
            },
            {
                # End of stint 1 (lap_end=3 < max_driver_lap=5) -> IsPitIn=True
                "driver_number": 1,
                "lap_number": 3,
                "date_start": "2024-09-01T13:02:47.500000+00:00",
                "lap_duration": 88.0,
                "duration_sector_1": 28.0,
                "duration_sector_2": 28.0,
                "duration_sector_3": 32.0,
                "st_speed": 328.0,
                "is_pit_out_lap": False,
            },
            {
                "driver_number": 1,
                "lap_number": 4,
                "date_start": "2024-09-01T13:04:15.500000+00:00",
                "lap_duration": 100.0,
                "duration_sector_1": 44.0,
                "duration_sector_2": 28.0,
                "duration_sector_3": 28.0,
                "st_speed": 320.0,
                "is_pit_out_lap": True,
            },
            {
                # Final stint lap (lap_end=5 == max_driver_lap=5) with normal S3 -> IsPitIn=False
                "driver_number": 1,
                "lap_number": 5,
                "date_start": "2024-09-01T13:05:55.500000+00:00",
                "lap_duration": 83.0,
                "duration_sector_1": 27.5,
                "duration_sector_2": 27.8,
                "duration_sector_3": 27.7,
                "st_speed": 335.0,
                "is_pit_out_lap": False,
            },
            {
                # LEC lap 2 has S3=34.0 > 1.15 * median_s3 -> IsPitIn=True via S3 heuristic
                "driver_number": 16,
                "lap_number": 2,
                "date_start": "2024-09-01T13:01:30+00:00",
                "lap_duration": 90.0,
                "duration_sector_1": 28.0,
                "duration_sector_2": 28.0,
                "duration_sector_3": 34.0,
                "st_speed": 325.0,
                "is_pit_out_lap": False,
            },
        ]
    )

    out = OpenF1Client.normalize_openf1_laps(laps_df, stints_df, drivers_df)
    assert out["Driver"].tolist() == ["VER", "VER", "VER", "VER", "VER", "LEC"]
    assert out["TyreLife"].tolist() == pytest.approx([0.0, 1.0, 2.0, 2.0, 3.0, 2.0])
    assert out["LapStartSeconds"].tolist() == pytest.approx([0.0, 84.0, 167.5, 255.5, 355.5, 90.0])
    assert out["IsPitOut"].tolist() == [False, False, False, True, False, False]
    assert out["IsPitIn"].tolist() == [False, False, True, False, False, True]
    assert out["IsPitLap"].tolist() == [False, False, True, True, False, True]
    assert out["IsAccurate"].tolist() == [True, True, False, False, True, False]
    assert (out["TrackStatus"] == "1").all()
    assert (~out["Deleted"]).all()


def test_fastf1_loader_schema_enrichments():
    # 1. extract_normalized_laps exposes LapStartSeconds
    class FakeLapSession:
        laps = pd.DataFrame(
            {
                "Driver": ["VER", "LEC"],
                "DriverNumber": ["1", "16"],
                "Team": ["Red Bull Racing", "Ferrari"],
                "LapNumber": [1, 1],
                "Stint": [1, 1],
                "Compound": ["SOFT", "SOFT"],
                "TyreLife": [1, 1],
                "LapStartTime": pd.to_timedelta(["0 days 00:15:10", "0 days 00:15:12.5"]),
                "LapTime": pd.to_timedelta(["0 days 00:01:20", "0 days 00:01:20.5"]),
                "Sector1Time": pd.to_timedelta(["0 days 00:00:26", "0 days 00:00:26.2"]),
                "Sector2Time": pd.to_timedelta(["0 days 00:00:27", "0 days 00:00:27.1"]),
                "Sector3Time": pd.to_timedelta(["0 days 00:00:27", "0 days 00:00:27.2"]),
                "SpeedST": [330.0, 329.0],
                "SpeedFL": [315.0, 314.0],
                "PitInTime": [pd.NaT, pd.NaT],
                "PitOutTime": [pd.NaT, pd.NaT],
                "TrackStatus": ["1", "1"],
                "IsAccurate": [True, True],
                "Deleted": [False, False],
            }
        )

    laps_out = FastF1Loader.extract_normalized_laps(FakeLapSession())
    assert laps_out["LapStartSeconds"].tolist() == pytest.approx([910.0, 912.5])

    # 2. extract_qualifying_targets retains Q1 non-qualifiers with quali_no_time_flag=True
    class FakeQualiSession:
        results = pd.DataFrame(
            [
                {
                    "Abbreviation": "VER",
                    "TeamName": "Red Bull Racing",
                    "Position": 1,
                    "Q1": pd.Timedelta(seconds=80.0),
                    "Q2": pd.Timedelta(seconds=79.5),
                    "Q3": pd.Timedelta(seconds=79.0),
                },
                {
                    "Abbreviation": "SAR",
                    "TeamName": "Williams",
                    "Position": 20,
                    "Q1": pd.NaT,
                    "Q2": pd.NaT,
                    "Q3": pd.NaT,
                },
            ]
        )
        laps = pd.DataFrame(columns=["Driver", "LapTime"])

    q_out = FastF1Loader.extract_qualifying_targets(FakeQualiSession())
    assert len(q_out) == 2
    assert q_out["Driver"].tolist() == ["VER", "SAR"]
    assert q_out["quali_position"].tolist() == [1, 20]
    assert q_out["quali_no_time_flag"].tolist() == [False, True]

    # 3. extract_race_targets computes pit_lane_start_flag, grid_penalty_delta, race_date
    class FakeRaceSession:
        date = pd.Timestamp("2024-09-01 13:00:00", tz="UTC")
        results = pd.DataFrame(
            [
                {
                    "Abbreviation": "VER",
                    "TeamName": "Red Bull Racing",
                    "Position": 1,
                    "GridPosition": 2,
                    "Points": 25,
                    "Status": "Finished",
                },
                {
                    "Abbreviation": "PER",
                    "TeamName": "Red Bull Racing",
                    "Position": 10,
                    "GridPosition": 0,
                    "Points": 1,
                    "Status": "Finished",
                },
                {
                    "Abbreviation": "ALB",
                    "TeamName": "Williams",
                    "Position": float("nan"),
                    "GridPosition": 0,
                    "Points": 0,
                    "Status": "Did not start",
                },
            ]
        )
        laps = pd.DataFrame(
            {
                "Driver": ["VER", "PER"],
                "LapTime": pd.to_timedelta([82.0, 83.0], unit="s"),
                "PitInTime": [pd.NaT, pd.NaT],
                "PitOutTime": [pd.NaT, pd.NaT],
            }
        )

    quali_ref = pd.DataFrame({"Driver": ["VER", "PER", "ALB"], "quali_position": [1, 8, 15]})
    r_out = FastF1Loader.extract_race_targets(FakeRaceSession(), quali_targets=quali_ref)
    assert r_out["pit_lane_start_flag"].tolist() == [False, True, False]
    assert r_out.loc[0, "grid_position"] == pytest.approx(2.0)
    assert r_out.loc[1, "grid_position"] == pytest.approx(3.0)  # max_grid_pos(2) + 1.0
    assert pd.isna(r_out.loc[2, "grid_position"])  # DNS driver did not start
    assert r_out.loc[0, "grid_penalty_delta"] == pytest.approx(1.0)
    assert r_out.loc[1, "grid_penalty_delta"] == pytest.approx(-5.0)
    assert (r_out["race_date"] == "2024-09-01").all()
