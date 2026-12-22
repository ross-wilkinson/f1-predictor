"""Fast offline unit tests for scripts/update_2027_season.py."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import update_2027_season as runner


def _synthetic_f1_data() -> dict:
    def _wdc(driver: str, team: str, lin: str, pts: float, p_champ: float, rank: float) -> dict:
        return {
            "driver": driver,
            "team": team,
            "lineageId": lin,
            "ytdPoints": pts,
            "expectedFinalPoints": pts + 100.0,
            "pointsP25": pts + 70.0,
            "pointsP50": pts + 100.0,
            "pointsP75": pts + 130.0,
            "pChampion": p_champ,
            "pTop3": min(1.0, p_champ + 0.25),
            "expectedFinalRank": rank,
        }

    def _wcc(lin: str, team: str, pts: float, p_champ: float, rank: float) -> dict:
        return {
            "lineageId": lin,
            "team": team,
            "ytdPoints": pts,
            "expectedFinalPoints": pts + 200.0,
            "pointsP25": pts + 150.0,
            "pointsP50": pts + 200.0,
            "pointsP75": pts + 250.0,
            "pChampion": p_champ,
            "pTop3": min(1.0, p_champ + 0.30),
            "expectedFinalRank": rank,
        }

    return {
        "championship": {
            "seasons": {
                "2027": {
                    "year": 2027,
                    "totalRounds": 24,
                    "sprintRounds": [4, 11],
                    "checkpoints": [
                        {
                            "round": 0,
                            "afterEvent": "Pre-Season (Round 0)",
                            "wdc": [_wdc("VER", "Red Bull Racing", "red_bull", 0.0, 0.32, 2.5)],
                            "wcc": [_wcc("red_bull", "Red Bull Racing", 0.0, 0.35, 2.1)],
                        },
                        {
                            "round": 1,
                            "afterEvent": "Australian Grand Prix",
                            "wdc": [_wdc("RUS", "Mercedes", "mercedes", 25.0, 0.38, 2.0)],
                            "wcc": [_wcc("mercedes", "Mercedes", 40.0, 0.44, 1.8)],
                        },
                    ],
                    "postTestingCheckpoints": [
                        {
                            "round": 0,
                            "afterEvent": "Pre-Season (Round 0)",
                            "wdc": [_wdc("RUS", "Mercedes", "mercedes", 0.0, 0.41, 1.9)],
                            "wcc": [_wcc("mercedes", "Mercedes", 0.0, 0.48, 1.6)],
                        },
                        {
                            "round": 2,
                            "afterEvent": "Chinese Grand Prix",
                            "wdc": [_wdc("LEC", "Ferrari", "ferrari", 43.0, 0.45, 1.7)],
                            "wcc": [_wcc("ferrari", "Ferrari", 72.0, 0.50, 1.5)],
                        },
                    ],
                }
            }
        }
    }


@pytest.mark.parametrize("mode", ["testing", "weekend", "full"])
def test_dry_run_exits_zero_without_network_or_writes(
    mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    snap_dir = tmp_path / "forecasts_2027"

    def _forbid_subprocess(*args, **kwargs):
        raise AssertionError(f"subprocess.run must not be called in --dry-run (got {args}, {kwargs})")

    monkeypatch.setattr(subprocess, "run", _forbid_subprocess)

    exit_code = runner.main(["--year", "2027", "--mode", mode, "--dry-run", "--snapshot-dir", str(snap_dir)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert not snap_dir.exists()
    assert f"mode={mode}" in captured.out
    assert "DRY RUN" in captured.out
    assert "export_web_data.py" in captured.out
    assert "2027" in captured.out
    assert "2026" in captured.out


def test_dry_run_skip_export_omits_export_and_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    snap_dir = tmp_path / "forecasts_2027"

    def _forbid_subprocess(*args, **kwargs):
        raise AssertionError("subprocess.run must not be called in --dry-run")

    monkeypatch.setattr(subprocess, "run", _forbid_subprocess)

    exit_code = runner.main(
        ["--year", "2027", "--mode", "weekend", "--dry-run", "--skip-export", "--snapshot-dir", str(snap_dir)]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert not snap_dir.exists()
    assert "export_web_data.py" not in captured.out
    assert "skipped (--skip-export)" in captured.out


def test_pipeline_steps_reference_existing_scripts_and_preserve_history() -> None:
    steps = runner.build_pipeline_steps(2027, "full")
    assert [s.name for s in steps] == ["fetch_preseason_testing", "fetch_openf1_weekends", "export_web_data"]
    for step in steps:
        assert step.script_path.exists(), f"Missing script: {step.script_path}"

    test_argv = steps[0].argv
    assert "--years" in test_argv
    for yr in ("2022", "2023", "2024", "2025", "2026", "2027"):
        assert yr in test_argv

    wk_argv = steps[1].argv
    assert "--years" in wk_argv
    for yr in ("2023", "2024", "2025", "2026", "2027"):
        assert yr in wk_argv


def test_snapshot_manifest_builder_and_immutable_writer(tmp_path: Path) -> None:
    f1_path = tmp_path / "f1Data.json"
    drv_path = tmp_path / "driver_career_starts_pre_2022.json"
    snap_dir = tmp_path / "forecasts_2027"

    f1_bytes = json.dumps(_synthetic_f1_data()).encode("utf-8")
    drv_bytes = json.dumps({"drivers": {"VER": {"starts_pre_2022": 141}}}).encode("utf-8")
    f1_path.write_bytes(f1_bytes)
    drv_path.write_bytes(drv_bytes)

    fixed_ts = datetime(2027, 2, 26, 17, 30, 45, tzinfo=timezone.utc)
    manifest = runner.build_snapshot_manifest(
        year=2027,
        mode="testing",
        f1_data_path=f1_path,
        driver_starts_path=drv_path,
        commands_executed=[["python", "scripts/build_preseason_testing.py", "--years", "2022", "2027"]],
        git_sha="deadbeef1234567890",
        git_dirty=False,
        now_utc=fixed_ts,
    )
    out_path = runner.write_snapshot_manifest(manifest, snap_dir, year=2027, mode="testing", now_utc=fixed_ts)

    assert out_path.exists()
    assert re.fullmatch(r"2027_testing_\d{8}T\d{6}Z\.json", out_path.name)

    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["generated_at_utc"] == "2027-02-26T17:30:45Z"
    assert loaded["git_sha"] == "deadbeef1234567890"
    assert loaded["git_dirty"] is False
    assert loaded["frozen_tag"] == "v1.0-pre-2027"
    assert loaded["f1_data_sha256"] == hashlib.sha256(f1_bytes).hexdigest()
    assert loaded["driver_starts_sha256"] == hashlib.sha256(drv_bytes).hexdigest()
    assert loaded["protected_historical_years"] == [2022, 2023, 2024, 2025, 2026]

    summary = loaded["forecast_summary"]
    assert summary["present"] is True
    assert summary["total_rounds"] == 24
    assert summary["sprint_rounds"] == [4, 11]
    assert summary["r0_pre_testing"]["wdc_top10"][0]["driver"] == "VER"
    assert summary["r0_post_testing"]["wdc_top10"][0]["driver"] == "RUS"
    assert summary["r0_post_testing"]["wcc_all"][0]["lineageId"] == "mercedes"
    assert summary["latest_round"]["round"] == 2
    assert summary["latest_round"]["after_event"] == "Chinese Grand Prix"
    assert summary["latest_round"]["wdc_top10"][0]["driver"] == "LEC"

    # Exclusive create ensures snapshots are immutable.
    with pytest.raises(FileExistsError):
        runner.write_snapshot_manifest(manifest, snap_dir, year=2027, mode="testing", now_utc=fixed_ts)


def test_extract_forecast_summary_missing_year_graceful() -> None:
    summary = runner.extract_forecast_summary({"championship": {"seasons": {"2026": {}}}}, 2027)
    assert summary["present"] is False
    assert summary["available_years"] == ["2026"]
    assert summary["r0_pre_testing"] is None
    assert summary["r0_post_testing"] is None
    assert summary["latest_round"] is None
