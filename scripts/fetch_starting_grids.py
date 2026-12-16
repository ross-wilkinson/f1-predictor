"""Fetch and cache OpenF1 starting_grid payloads for all 2023-2026 Grand Prix races."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from f1_predictor.config import PATHS
from f1_predictor.data.openf1_client import OpenF1Client, OpenF1Error

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_cached_sessions(cache_dir: Path, years: list[int]) -> dict[int, dict[int, dict[str, Any]]]:
    """Load cached OpenF1 sessions JSON files deduplicated by session_key per year."""
    target_years = set(years)
    by_year: dict[int, dict[int, dict[str, Any]]] = {y: {} for y in years}
    for path in sorted(cache_dir.glob("sessions_*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Skipping unreadable session cache %s: %s", path.name, exc)
            continue
        if not isinstance(payload, list):
            continue
        for item in payload:
            if not isinstance(item, dict):
                continue
            yr = item.get("year")
            sk = item.get("session_key")
            if yr is None or sk is None:
                continue
            yr_int = int(yr)
            if yr_int in target_years:
                by_year[yr_int][int(sk)] = item
    return by_year


def main() -> None:
    years = [2023, 2024, 2025, 2026]
    cache_dir = PATHS.root / "data" / "openf1_cache"
    client = OpenF1Client(min_interval=0.75, cache_dir=cache_dir, use_cache=True)

    sessions_by_year = load_cached_sessions(cache_dir, years)

    total_races = 0
    total_valid = 0
    missing: list[str] = []

    for year in years:
        sess_map = sessions_by_year.get(year, {})
        sessions = list(sess_map.values())

        quali_by_meeting: dict[int, int] = {}
        for s in sessions:
            if (
                str(s.get("session_name", "")).strip().lower() == "qualifying"
                and not bool(s.get("is_cancelled", False))
                and s.get("meeting_key") is not None
            ):
                quali_by_meeting[int(s["meeting_key"])] = int(s["session_key"])

        races = [
            s
            for s in sessions
            if str(s.get("session_name", "")).strip().lower() == "race"
            and not bool(s.get("is_cancelled", False))
        ]
        races.sort(key=lambda s: (str(s.get("date_start", "")), int(s["session_key"])))

        year_valid = 0
        for race in races:
            total_races += 1
            race_sk = int(race["session_key"])
            meeting_key = int(race["meeting_key"]) if race.get("meeting_key") is not None else None
            quali_sk = quali_by_meeting.get(meeting_key) if meeting_key is not None else None
            event_label = str(race.get("circuit_short_name") or race.get("location") or race_sk)

            try:
                grid_df = client.fetch_starting_grid(
                    year,
                    event_label,
                    race_session_key=race_sk,
                    quali_session_key=quali_sk,
                    meeting_key=meeting_key,
                )
            except OpenF1Error as exc:
                logger.warning("Failed starting_grid for %s %s (race_sk=%s): %s", year, event_label, race_sk, exc)
                missing.append(f"{year} {event_label} (race_sk={race_sk}, error={exc})")
                continue

            if len(grid_df) > 0 and grid_df["grid_position"].notna().any():
                total_valid += 1
                year_valid += 1
                logger.info(
                    "Cached starting_grid: %s %-18s drivers=%d (race_sk=%s, quali_sk=%s)",
                    year,
                    event_label,
                    len(grid_df),
                    race_sk,
                    quali_sk,
                )
            else:
                missing.append(
                    f"{year} {event_label} (race_sk={race_sk}, quali_sk={quali_sk}, meeting_key={meeting_key})"
                )
                logger.warning(
                    "Empty starting_grid: %s %s (race_sk=%s, quali_sk=%s, meeting_key=%s)",
                    year,
                    event_label,
                    race_sk,
                    quali_sk,
                    meeting_key,
                )

        print(f"Year {year}: {year_valid}/{len(races)} races with valid starting grid")

    print(f"\nSummary: {total_valid}/{total_races} races with valid starting grid data")
    if missing:
        print("Missing/empty sessions:")
        for item in missing:
            print(f"  - {item}")


if __name__ == "__main__":
    main()
