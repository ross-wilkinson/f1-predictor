"""Tests for Standard/Sprint weekend workflow orchestration and OpenF1 fallback client."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pandas as pd
import pytest

from f1_predictor.data.fastf1_loader import (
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
