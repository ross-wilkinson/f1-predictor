"""Fetch and verify exact pre-2022 F1 Grand Prix race starts for all 2022-2026 drivers.

Queries the Jolpica/Ergast F1 API (https://api.jolpi.ca/ergast/f1/) with polite pacing
and local caching under ``data/cache/jolpica_pre2022/``. Counts actual F1 Grand Prix
race starts strictly before the 2022 season (``season < 2022``), excluding DNS/DNQ/DNPQ/Withdrew
entries while logging any excluded entries for auditability.

Outputs: ``data/reference/driver_career_starts_pre_2022.json``
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from f1_predictor.config import PATHS  # noqa: E402

JOLPICA_BASE = "https://api.jolpi.ca/ergast/f1"

# Authoritative mapping from 3-letter broadcast/dataset code -> Jolpica Ergast driverId
# (verified against 2020-2026 Ergast driver tables + OpenF1 driver metadata).
CODE_TO_JOLPICA_ID: dict[str, dict[str, str]] = {
    "ALB": {"driverId": "albon", "full_name": "Alexander Albon"},
    "ALO": {"driverId": "alonso", "full_name": "Fernando Alonso"},
    "ANT": {"driverId": "antonelli", "full_name": "Kimi Antonelli"},
    "BEA": {"driverId": "bearman", "full_name": "Oliver Bearman"},
    "BOR": {"driverId": "bortoleto", "full_name": "Gabriel Bortoleto"},
    "BOT": {"driverId": "bottas", "full_name": "Valtteri Bottas"},
    "CAM": {"driverId": "rafael_camara", "full_name": "Rafael Camara"},
    "COL": {"driverId": "colapinto", "full_name": "Franco Colapinto"},
    "DEV": {"driverId": "de_vries", "full_name": "Nyck de Vries"},
    "DOO": {"driverId": "doohan", "full_name": "Jack Doohan"},
    "DRU": {"driverId": "drugovich", "full_name": "Felipe Drugovich"},
    "FIT": {"driverId": "pietro_fittipaldi", "full_name": "Pietro Fittipaldi"},
    "GAS": {"driverId": "gasly", "full_name": "Pierre Gasly"},
    "HAD": {"driverId": "hadjar", "full_name": "Isack Hadjar"},
    "HAM": {"driverId": "hamilton", "full_name": "Lewis Hamilton"},
    "HIR": {"driverId": "ryo_hirakawa", "full_name": "Ryo Hirakawa"},
    "HUL": {"driverId": "hulkenberg", "full_name": "Nico Hulkenberg"},
    "LAT": {"driverId": "latifi", "full_name": "Nicholas Latifi"},
    "LAW": {"driverId": "lawson", "full_name": "Liam Lawson"},
    "LEC": {"driverId": "leclerc", "full_name": "Charles Leclerc"},
    "LIN": {"driverId": "arvid_lindblad", "full_name": "Arvid Lindblad"},
    "MAG": {"driverId": "kevin_magnussen", "full_name": "Kevin Magnussen"},
    "MSC": {"driverId": "mick_schumacher", "full_name": "Mick Schumacher"},
    "NOR": {"driverId": "norris", "full_name": "Lando Norris"},
    "OCO": {"driverId": "ocon", "full_name": "Esteban Ocon"},
    "PER": {"driverId": "perez", "full_name": "Sergio Perez"},
    "PIA": {"driverId": "piastri", "full_name": "Oscar Piastri"},
    "RIC": {"driverId": "ricciardo", "full_name": "Daniel Ricciardo"},
    "RUS": {"driverId": "russell", "full_name": "George Russell"},
    "SAI": {"driverId": "sainz", "full_name": "Carlos Sainz"},
    "SAR": {"driverId": "sargeant", "full_name": "Logan Sargeant"},
    "STR": {"driverId": "stroll", "full_name": "Lance Stroll"},
    "TSU": {"driverId": "tsunoda", "full_name": "Yuki Tsunoda"},
    "VER": {"driverId": "max_verstappen", "full_name": "Max Verstappen"},
    "VET": {"driverId": "vettel", "full_name": "Sebastian Vettel"},
    "ZHO": {"driverId": "zhou", "full_name": "Guanyu Zhou"},
}

NON_START_STATUSES = {
    "Did not start",
    "Did not qualify",
    "Did not prequalify",
    "Withdrew",
}


def _fetch_json_cached(url: str, cache_path: Path, *, min_delay: float = 1.3) -> dict[str, Any]:
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(6):
        time.sleep(min_delay)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "f1-track-predictor/1.0"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            cache_path.write_text(json.dumps(data), encoding="utf-8")
            return data
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                retry_after = exc.headers.get("Retry-After")
                wait_s = float(retry_after) if retry_after and retry_after.isdigit() else (8.0 * (attempt + 1))
                print(f"  [429] Rate limited on {url}; sleeping {wait_s:.1f}s...", flush=True)
                time.sleep(wait_s)
                continue
            if exc.code == 404:
                empty = {"MRData": {"total": "0", "RaceTable": {"Races": []}, "SeasonTable": {"Seasons": []}}}
                cache_path.write_text(json.dumps(empty), encoding="utf-8")
                return empty
            raise
    raise RuntimeError(f"Failed to fetch {url} after retries")


def fetch_driver_pre2022_record(
    code: str,
    driver_id: str,
    full_name: str,
    cache_dir: Path,
    *,
    in_race_dataset: bool,
    dataset_first_year: int | None = None,
) -> dict[str, Any]:
    seasons_url = f"{JOLPICA_BASE}/drivers/{driver_id}/seasons.json?limit=100"
    seasons_data = _fetch_json_cached(seasons_url, cache_dir / f"{driver_id}_seasons.json")
    all_seasons = sorted(
        int(s["season"]) for s in seasons_data.get("MRData", {}).get("SeasonTable", {}).get("Seasons", [])
    )
    pre_seasons = [y for y in all_seasons if y < 2022]

    if not pre_seasons:
        return {
            "driver_code": code,
            "driver_id": driver_id,
            "full_name": full_name,
            "starts_pre_2022": 0,
            "entries_pre_2022": 0,
            "seasons_pre_2022": [],
            "n_seasons_pre_2022": 0,
            "seasons_started_pre_2022": [],
            "debut_year": dataset_first_year,
            "non_start_entries_pre_2022": [],
            "in_race_dataset": in_race_dataset,
            "source": "jolpica_ergast_api",
        }

    pre_races: list[dict[str, Any]] = []
    offset = 0
    limit = 100
    while True:
        res_url = f"{JOLPICA_BASE}/drivers/{driver_id}/results.json?limit={limit}&offset={offset}"
        res_data = _fetch_json_cached(res_url, cache_dir / f"{driver_id}_results_{offset}.json")
        mr = res_data.get("MRData", {})
        total = int(mr.get("total", 0))
        batch = mr.get("RaceTable", {}).get("Races", [])
        if not batch:
            break
        for r in batch:
            if int(r["season"]) < 2022:
                pre_races.append(r)
        # Results are chronological; once last item on page is >= 2022 we can stop
        if int(batch[-1]["season"]) >= 2022:
            break
        offset += limit
        if offset >= total:
            break

    starts = 0
    non_starts: list[dict[str, Any]] = []
    seasons_started: set[int] = set()
    seasons_entered: set[int] = set()

    for r in pre_races:
        yr = int(r["season"])
        seasons_entered.add(yr)
        res = r["Results"][0]
        pt = str(res.get("positionText", ""))
        st = str(res.get("status", ""))
        grid = str(res.get("grid", ""))
        laps = int(res.get("laps", 0) or 0)
        # Only entries with 0 laps completed and DNS/DNQ/Withdrew status are non-starts;
        # entries like NOR (2019 Mexico, laps=48) or MAG (2020 Turkey, laps=55) did start.
        is_non_start = (pt in {"W", "F"} or st in NON_START_STATUSES) and laps == 0
        if is_non_start:
            non_starts.append(
                {
                    "season": yr,
                    "round": int(r["round"]),
                    "race_name": r.get("raceName", ""),
                    "position_text": pt,
                    "status": st,
                    "grid": grid,
                    "laps": laps,
                }
            )
        else:
            starts += 1
            seasons_started.add(yr)

    debut_year = min(seasons_started) if seasons_started else (min(seasons_entered) if seasons_entered else dataset_first_year)

    return {
        "driver_code": code,
        "driver_id": driver_id,
        "full_name": full_name,
        "starts_pre_2022": int(starts),
        "entries_pre_2022": int(len(pre_races)),
        "seasons_pre_2022": sorted(seasons_entered),
        "n_seasons_pre_2022": int(len(seasons_entered)),
        "seasons_started_pre_2022": sorted(seasons_started),
        "debut_year": debut_year,
        "non_start_entries_pre_2022": non_starts,
        "in_race_dataset": in_race_dataset,
        "source": "jolpica_ergast_api",
    }


def main() -> None:
    ds = pd.read_parquet(PATHS.processed_dir / "f1_weekend_dataset.parquet")
    race_drivers = set(ds["Driver"].dropna().astype(str).unique())
    first_year_by_driver = {
        str(d): int(y) for d, y in ds.groupby("Driver")["year"].min().items()
    }

    tp = pd.read_parquet(PATHS.processed_dir / "preseason_testing_features.parquet")
    test_drivers = set(tp[tp["level"] == "driver"]["Driver"].dropna().astype(str).unique())
    all_codes = sorted(race_drivers | test_drivers)

    missing = [c for c in all_codes if c not in CODE_TO_JOLPICA_ID]
    if missing:
        raise KeyError(f"Unmapped driver codes in dataset: {missing}")

    cache_dir = PATHS.cache_dir / "jolpica_pre2022"
    records: list[dict[str, Any]] = []

    for code in all_codes:
        meta = CODE_TO_JOLPICA_ID[code]
        rec = fetch_driver_pre2022_record(
            code,
            meta["driverId"],
            meta["full_name"],
            cache_dir,
            in_race_dataset=(code in race_drivers),
            dataset_first_year=first_year_by_driver.get(code),
        )
        records.append(rec)
        print(
            f"{code:4s} | {rec['full_name']:20s} | debut={str(rec['debut_year']):4s} | "
            f"starts_pre_2022={rec['starts_pre_2022']:3d} | entries={rec['entries_pre_2022']:3d} | "
            f"seasons={rec['n_seasons_pre_2022']:2d} | non_starts={len(rec['non_start_entries_pre_2022'])}",
            flush=True,
        )

    out_path = PATHS.root / "data" / "reference" / "driver_career_starts_pre_2022.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "description": "Exact F1 Grand Prix race starts and seasons entered strictly prior to 2022 (year < 2022).",
            "source": "Jolpica/Ergast F1 API (https://api.jolpi.ca/ergast/f1/)",
            "definition": "Race starts count Grand Prix entries with year < 2022 excluding DNS/DNQ/DNPQ/Withdrew.",
            "n_total_drivers": len(records),
            "n_race_dataset_drivers": int(len(race_drivers)),
        },
        "drivers": {r["driver_code"]: r for r in records},
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
