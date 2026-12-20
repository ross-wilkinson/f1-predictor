"""Generate Leclerc 2022 Bahrain Pole Lap Telemetry Theatre with Web Audio F1 V6-Hybrid Synth & Local Video Sync."""

from __future__ import annotations

import base64
import json
import math
import struct
import zlib
from html import escape as _html_escape
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus as _quote_plus

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from f1_predictor.config import PATHS
from f1_predictor.data import FastF1Loader
from f1_predictor.data.openf1_client import OpenF1Client
from f1_predictor.telemetry.exporter import (
    CIRCUIT_CATALOG,
    COMPOUND_ORDER,
    DRIVER_NAMES_FALLBACK,
    KNOWN_YOUTUBE_IDS,
    SESSION_LABELS,
    SESSION_ORDER,
    _build_core_payload,
    _format_lap_time,
    _manifest_entry,
    _resolve_team_color,
    build_lap_payload_from_fastf1,
    build_openf1_telemetry_df,
)

G_ACCEL = 9.80665
DEFAULT_YOUTUBE_ID = "jSIAT0UYotQ"
POLE_YOUTUBE_LINKS_PATH = PATHS.root / "src" / "f1_predictor" / "telemetry" / "pole_youtube_links.json"


def _load_pole_youtube_links() -> dict[str, dict[str, Any]]:
    if not POLE_YOUTUBE_LINKS_PATH.exists():
        return {}
    try:
        raw = json.loads(POLE_YOUTUBE_LINKS_PATH.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _build_pole_youtube_search_url(year: int, event_name: str, driver_full: str) -> str:
    last_name = driver_full.strip().split()[-1] if driver_full.strip() else ""
    query = f"Formula 1 {year} {event_name} Pole Lap {last_name}".strip()
    return f"https://www.youtube.com/results?search_query={_quote_plus(query)}"


def _resolve_pole_youtube_entry(
    year: int,
    track: str,
    event_name: str,
    driver_full: str,
    links_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    key = f"{year}_{track}"
    rec = links_map.get(key)
    if rec and rec.get("direct") and rec.get("url"):
        drv_name = str(rec.get("driverName") or driver_full or "").strip()
        return {
            "url": str(rec["url"]),
            "direct": True,
            "videoId": str(rec.get("videoId") or ""),
            "title": str(rec.get("title") or ""),
            "driverName": drv_name,
        }
    return {
        "url": _build_pole_youtube_search_url(year, event_name, driver_full),
        "direct": False,
        "videoId": "",
        "title": "",
        "driverName": str(driver_full or "").strip(),
    }


def _apply_pole_youtube_meta(
    payload: dict[str, Any],
    links_map: dict[str, dict[str, Any]],
    weekend_map: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    meta = payload.get("meta") or {}
    yr = int(meta.get("year") or 0)
    trk = str(meta.get("track") or "")
    wk_key = f"{yr}_{trk}"
    rec = (weekend_map or {}).get(wk_key) or _resolve_pole_youtube_entry(
        year=yr,
        track=trk,
        event_name=str(meta.get("eventName") or f"{trk} Grand Prix"),
        driver_full=str(meta.get("driverFull") or meta.get("driver") or ""),
        links_map=links_map,
    )
    meta["poleYoutubeUrl"] = str(rec["url"])
    meta["poleYoutubeDirect"] = bool(rec["direct"])
    meta["poleDriverName"] = str(rec.get("driverName") or meta.get("driverFull") or meta.get("driver") or "")
    meta["poleYoutubeTitle"] = str(rec.get("title") or "")
    if rec["direct"] and rec.get("videoId") and not meta.get("youtubeId"):
        meta["youtubeId"] = str(rec["videoId"])
    payload["meta"] = meta
    return rec


def _safe_float(v: Any, digits: int = 2) -> float | None:
    if v is None:
        return None
    f = float(v)
    return None if not math.isfinite(f) else round(f, digits)


def _encode_rgba_png_data_uri(rgba: np.ndarray) -> str:
    """Encode an HxWx4 uint8 RGBA numpy array into a compact inline PNG data URI (stdlib only)."""
    h, w, _ = rgba.shape
    raw_rows = b"".join(b"\x00" + rgba[row].tobytes() for row in range(h))

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=9))
        + _chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def _build_g_heatmap_data_uri(
    ax_g: np.ndarray,
    ay_g: np.ndarray,
    g_limit: float = 5.5,
    size: int = 160,
) -> str:
    """Generate a smooth 2-D KDE residence-time 'track heat signature' in driver reaction-force space."""
    # Reaction force frame: x = latFelt (-ay, L=-, R=+), y = longFelt (-ax, BRK=+ UP, ACC=- DOWN)
    lat_felt = -ay_g
    long_felt = -ax_g
    mag = np.hypot(lat_felt, long_felt)
    # Gently down-weight near-zero straight-line dwell so high-G braking & cornering signature shines
    weights = np.where(mag < 0.45, 0.42, 1.0 + 0.35 * np.minimum(mag, 5.0))

    hist, _, _ = np.histogram2d(
        -long_felt,  # image row 0 = top (+5.5g BRK), row size-1 = bottom (-5.5g ACC)
        lat_felt,    # image col 0 = left (-5.5g L), col size-1 = right (+5.5g R)
        bins=size,
        range=[[-g_limit, g_limit], [-g_limit, g_limit]],
        weights=weights,
    )
    kde = gaussian_filter(hist, sigma=3.8)
    max_v = float(kde.max())
    norm = np.power(np.clip(kde / max_v, 0.0, 1.0), 0.38) if max_v > 0 else np.zeros_like(kde)

    # Restrained dark-thermal palette: transparent -> deep obsidian indigo -> muted plum -> ember coral -> warm gold
    stops = np.array([0.0, 0.14, 0.38, 0.66, 0.88, 1.0])
    r_ch = np.interp(norm, stops, [0, 32, 92, 196, 242, 255])
    g_ch = np.interp(norm, stops, [0, 44, 52, 82, 152, 224])
    b_ch = np.interp(norm, stops, [0, 96, 138, 92, 86, 168])
    a_ch = np.interp(norm, stops, [0, 52, 110, 156, 188, 210])

    # Circular smooth radial feather inside the radar perimeter
    yy, xx = np.ogrid[:size, :size]
    rad = np.hypot((xx - (size - 1) / 2.0) / (size / 2.0), (yy - (size - 1) / 2.0) / (size / 2.0))
    mask = np.clip((1.0 - rad) / 0.04, 0.0, 1.0)
    rgba = np.stack([r_ch, g_ch, b_ch, a_ch * mask], axis=-1).astype(np.uint8)
    return _encode_rgba_png_data_uri(rgba)


_TELEMETRY_CIRCUIT_META: dict[str, dict[str, Any]] = {
    "bahrain": {"track": "Bahrain", "event_name": "Bahrain Grand Prix", "circuit_full": "Bahrain International Circuit", "length_km": 5.412, "drs_zones": 3},
    "jeddah": {"track": "Jeddah", "event_name": "Saudi Arabian Grand Prix", "circuit_full": "Jeddah Corniche Circuit", "length_km": 6.174, "drs_zones": 3},
    "melbourne": {"track": "Melbourne", "event_name": "Australian Grand Prix", "circuit_full": "Albert Park Circuit", "length_km": 5.278, "drs_zones": 4},
    "shanghai": {"track": "Shanghai", "event_name": "Chinese Grand Prix", "circuit_full": "Shanghai International Circuit", "length_km": 5.451, "drs_zones": 2},
    "suzuka": {"track": "Suzuka", "event_name": "Japanese Grand Prix", "circuit_full": "Suzuka International Racing Course", "length_km": 5.807, "drs_zones": 1},
    "baku": {"track": "Baku", "event_name": "Azerbaijan Grand Prix", "circuit_full": "Baku City Circuit", "length_km": 6.003, "drs_zones": 2},
    "miami": {"track": "Miami", "event_name": "Miami Grand Prix", "circuit_full": "Miami International Autodrome", "length_km": 5.412, "drs_zones": 3},
    "imola": {"track": "Imola", "event_name": "Emilia Romagna Grand Prix", "circuit_full": "Autodromo Enzo e Dino Ferrari", "length_km": 4.909, "drs_zones": 1},
    "monaco": {"track": "Monaco", "event_name": "Monaco Grand Prix", "circuit_full": "Circuit de Monaco", "length_km": 3.337, "drs_zones": 1},
    "catalunya": {"track": "Barcelona", "event_name": "Spanish Grand Prix", "circuit_full": "Circuit de Barcelona-Catalunya", "length_km": 4.657, "drs_zones": 2},
    "montreal": {"track": "Montreal", "event_name": "Canadian Grand Prix", "circuit_full": "Circuit Gilles Villeneuve", "length_km": 4.361, "drs_zones": 3},
    "austria": {"track": "Austria", "event_name": "Austrian Grand Prix", "circuit_full": "Red Bull Ring", "length_km": 4.318, "drs_zones": 3},
    "silverstone": {"track": "Silverstone", "event_name": "British Grand Prix", "circuit_full": "Silverstone Circuit", "length_km": 5.891, "drs_zones": 2},
    "hungaroring": {"track": "Budapest", "event_name": "Hungarian Grand Prix", "circuit_full": "Hungaroring", "length_km": 4.381, "drs_zones": 2},
    "spa_francorchamps": {"track": "Spa", "event_name": "Belgian Grand Prix", "circuit_full": "Circuit de Spa-Francorchamps", "length_km": 7.004, "drs_zones": 2},
    "zandvoort": {"track": "Zandvoort", "event_name": "Dutch Grand Prix", "circuit_full": "Circuit Zandvoort", "length_km": 4.259, "drs_zones": 2},
    "monza": {"track": "Monza", "event_name": "Italian Grand Prix", "circuit_full": "Autodromo Nazionale Monza", "length_km": 5.793, "drs_zones": 2},
    "madring": {"track": "Madrid", "event_name": "Madrid Grand Prix", "circuit_full": "Circuito de Madring", "length_km": 5.474, "drs_zones": 2},
    "singapore": {"track": "Singapore", "event_name": "Singapore Grand Prix", "circuit_full": "Marina Bay Street Circuit", "length_km": 4.940, "drs_zones": 4},
    "austin": {"track": "Austin", "event_name": "United States Grand Prix", "circuit_full": "Circuit of the Americas", "length_km": 5.513, "drs_zones": 2},
    "mexico_city": {"track": "Mexico City", "event_name": "Mexico City Grand Prix", "circuit_full": "Autódromo Hermanos Rodríguez", "length_km": 4.304, "drs_zones": 3},
    "interlagos": {"track": "Interlagos", "event_name": "São Paulo Grand Prix", "circuit_full": "Autódromo José Carlos Pace", "length_km": 4.309, "drs_zones": 2},
    "las_vegas": {"track": "Las Vegas", "event_name": "Las Vegas Grand Prix", "circuit_full": "Las Vegas Strip Circuit", "length_km": 6.201, "drs_zones": 2},
    "lusail": {"track": "Lusail", "event_name": "Qatar Grand Prix", "circuit_full": "Lusail International Circuit", "length_km": 5.419, "drs_zones": 1},
    "yas_marina_circuit": {"track": "Abu Dhabi", "event_name": "Abu Dhabi Grand Prix", "circuit_full": "Yas Marina Circuit", "length_km": 5.281, "drs_zones": 2},
    "paul_ricard": {"track": "Paul Ricard", "event_name": "French Grand Prix", "circuit_full": "Circuit Paul Ricard", "length_km": 5.842, "drs_zones": 2},
    "kuala_lumpur": {"track": "Sepang", "event_name": "Malaysian Grand Prix", "circuit_full": "Sepang International Circuit", "length_km": 5.543, "drs_zones": 2},
}


def _load_circuit_corners_for_telemetry(
    ckey: str,
    fastf1_loader: FastF1Loader,
    corner_cache: dict[str, tuple[pd.DataFrame, float]],
) -> tuple[pd.DataFrame, float] | None:
    """Resolve corners DataFrame + track length (m) for any 2022-2026 circuit without network calls."""
    if ckey in corner_cache:
        return corner_cache[ckey]

    fastf1_map = {
        "bahrain": ("Bahrain", "Q"),
        "monaco": ("Monaco", "FP3"),
        "silverstone": ("Silverstone", "FP3"),
        "austria": ("Austria", "FP1"),
        "monza": ("Monza", "FP3"),
    }
    if ckey in fastf1_map:
        tkey, scode = fastf1_map[ckey]
        cat = CIRCUIT_CATALOG[tkey]
        sess = fastf1_loader.load_session(2022, cat["fastf1_event"], scode, telemetry=True)
        corners_df, track_len = fastf1_loader.extract_circuit_corners(sess)
        corner_cache[ckey] = (corners_df, float(track_len))
        return corner_cache[ckey]

    cmap_path = PATHS.root / "data" / "openf1_cache" / f"circuit_map_v1_{ckey}.json"
    if not cmap_path.exists():
        return None
    cmap = json.loads(cmap_path.read_text(encoding="utf-8"))
    corners_raw = cmap.get("corners") or []
    corners_df = pd.DataFrame(
        [
            {
                "CornerId": str(c.get("id", i + 1)),
                "Number": int(c.get("number", i + 1)),
                "Distance": float(c["distance"]),
            }
            for i, c in enumerate(corners_raw)
            if c.get("distance") is not None
        ]
    )
    track_len = float(cmap.get("trackLengthM") or 5000.0)
    corner_cache[ckey] = (corners_df, track_len)
    return corner_cache[ckey]


def _build_cached_quali_lap_payload(
    *,
    raw_lap: dict[str, Any],
    laps_df: pd.DataFrame,
    drivers_df: pd.DataFrame,
    stint_lookup: dict[tuple[int, int], str],
    corners_df: pd.DataFrame,
    track_len: float,
    cmeta: dict[str, Any],
) -> dict[str, Any]:
    """Convert a cached 2023-2026 OpenF1 quali_laps JSON into a Telemetry Theatre lap payload."""
    year = int(raw_lap["year"])
    dnum = int(raw_lap["driver_number"])
    lnum = int(raw_lap["lap_number"])
    lap_time_s = float(raw_lap["lap_duration"])
    compound = stint_lookup.get((dnum, lnum), "SOFT").upper()
    if compound in ("", "NAN", "NONE", "UNKNOWN"):
        compound = "SOFT"

    d_hit = drivers_df[drivers_df["driver_number"] == dnum] if len(drivers_df) > 0 else pd.DataFrame()
    if len(d_hit) > 0:
        drow = d_hit.iloc[0]
        drv_code = str(drow.get("name_acronym") or raw_lap.get("driver") or dnum)
        driver_full = str(drow.get("full_name", "")).title() or DRIVER_NAMES_FALLBACK.get(drv_code, drv_code)
        team_name = str(drow.get("team_name", ""))
        team_color = _resolve_team_color(team_name, drow.get("team_colour"))
    else:
        drv_code = str(raw_lap.get("driver") or dnum)
        driver_full = DRIVER_NAMES_FALLBACK.get(drv_code, drv_code)
        team_name = ""
        team_color = "#e8002d"

    t0 = pd.to_datetime(raw_lap["date_start"], utc=True, format="ISO8601", errors="coerce")
    tel = build_openf1_telemetry_df(
        cd_rows=raw_lap["car_data"],
        loc_rows=raw_lap["location"],
        t0=t0,
        lap_time_s=lap_time_s,
        track_len=track_len,
    )

    drv_acronym_map = {
        int(r["driver_number"]): str(r.get("name_acronym", r["driver_number"]))
        for _, r in drivers_df.iterrows()
        if pd.notna(r.get("driver_number"))
    }
    valid_sec = laps_df.dropna(
        subset=["lap_duration", "duration_sector_1", "duration_sector_2", "duration_sector_3", "date_start"]
    ).copy()
    valid_sec["lap_duration"] = pd.to_numeric(valid_sec["lap_duration"], errors="coerce")
    valid_sec = valid_sec[(valid_sec["lap_duration"] >= 50.0) & (valid_sec["lap_duration"] <= 170.0)]
    if "is_pit_out_lap" in valid_sec.columns:
        valid_sec = valid_sec[~valid_sec["is_pit_out_lap"].fillna(False).astype(bool)]

    lap_match = valid_sec[(valid_sec["driver_number"] == dnum) & (valid_sec["lap_number"] == lnum)]
    lap_row = lap_match.iloc[0] if len(lap_match) > 0 else pd.Series(dtype=object)

    valid_sec["ts_start"] = pd.to_datetime(valid_sec["date_start"], utc=True, format="ISO8601", errors="coerce")
    prior = valid_sec[valid_sec["ts_start"] < t0] if len(valid_sec) > 0 else valid_sec
    if len(prior) > 0:
        ob_row = prior.loc[prior["lap_duration"].idxmin()]
    elif len(valid_sec) > 0:
        ob_row = valid_sec.loc[valid_sec["lap_duration"].idxmin()]
    else:
        ob_row = lap_row
    prior_drv = prior[prior["driver_number"] == dnum] if len(prior) > 0 else prior
    pb_row = prior_drv.loc[prior_drv["lap_duration"].idxmin()] if len(prior_drv) > 0 else lap_row
    drv_all = valid_sec[valid_sec["driver_number"] == dnum] if len(valid_sec) > 0 else valid_sec
    ob_drv = (
        drv_acronym_map.get(int(ob_row["driver_number"]), "BEST")
        if len(ob_row) > 0 and pd.notna(ob_row.get("driver_number"))
        else "BEST"
    )

    sector_specs: list[dict[str, Any]] = []
    cum_t = 0.0
    for sec_num in (1, 2, 3):
        col = f"duration_sector_{sec_num}"
        val = lap_row.get(col) if len(lap_row) > 0 else None
        if val is None or pd.isna(val):
            continue
        dur_s = float(val)
        t_start_s = cum_t
        t_end_s = min(lap_time_s, cum_t + dur_s) if sec_num < 3 else lap_time_s
        cum_t = t_end_s

        sess_best = float(valid_sec[col].min()) if len(valid_sec) > 0 else dur_s
        drv_best = float(drv_all[col].min()) if len(drv_all) > 0 else dur_s
        ob_sec = float(ob_row[col]) if len(ob_row) > 0 and pd.notna(ob_row.get(col)) else sess_best
        pb_sec = float(pb_row[col]) if len(pb_row) > 0 and pd.notna(pb_row.get(col)) else drv_best
        status = "purple" if dur_s <= sess_best + 1e-4 else ("green" if dur_s <= drv_best + 1e-4 else "yellow")
        sector_specs.append(
            {
                "num": sec_num,
                "tStart": t_start_s,
                "tEnd": t_end_s,
                "duration": dur_s,
                "deltaOverallBest": dur_s - ob_sec,
                "deltaPersonalBest": dur_s - pb_sec,
                "overallBestDriver": ob_drv,
                "status": status,
            }
        )

    track_disp = str(cmeta["track"])
    track_slug = track_disp.lower().replace(" ", "_")
    lap_id = f"{year}_{track_slug}_Q_{drv_code}_{compound}"
    meta_in = {
        "lapId": lap_id,
        "year": year,
        "track": track_disp,
        "eventName": cmeta["event_name"],
        "circuit": track_disp,
        "circuitFull": cmeta["circuit_full"],
        "circuitLengthKm": cmeta["length_km"],
        "drsZones": cmeta["drs_zones"],
        "session": "Q",
        "sessionLabel": SESSION_LABELS.get("Q", "Qualifying"),
        "driver": drv_code,
        "driverFull": driver_full,
        "team": team_name,
        "teamColor": team_color,
        "lapTime": _format_lap_time(lap_time_s),
        "lapDurationSec": round(lap_time_s, 3),
        "compound": compound,
        "youtubeId": KNOWN_YOUTUBE_IDS.get((year, track_disp, "Q", drv_code), ""),
        "dataSource": "OpenF1",
    }
    return _build_core_payload(
        tel_df=tel,
        corners_df=corners_df,
        track_len=track_len,
        meta_in=meta_in,
        sector_specs=sector_specs,
    )


def _load_round_lookup() -> dict[tuple[int, str], int]:
    """Resolve (year, track_display_name) -> championship round number."""
    ckey_to_track = {k: str(v["track"]) for k, v in _TELEMETRY_CIRCUIT_META.items()}
    lookup: dict[tuple[int, str], int] = {}
    parquet_path = PATHS.root / "data" / "processed" / "f1_weekend_dataset.parquet"
    if parquet_path.exists():
        try:
            df = pd.read_parquet(parquet_path, columns=["year", "circuit_key", "round_num"])
            for _, row in df[["year", "circuit_key", "round_num"]].drop_duplicates().iterrows():
                tname = ckey_to_track.get(str(row["circuit_key"]))
                if tname:
                    lookup[(int(row["year"]), tname)] = int(row["round_num"])
        except Exception:
            pass
    f1data_path = PATHS.root / "web" / "src" / "data" / "f1Data.json"
    if f1data_path.exists():
        try:
            fdata = json.loads(f1data_path.read_text(encoding="utf-8"))
            by_yr_idx: dict[int, int] = {}
            for w in fdata.get("weekends") or []:
                yr = int(w.get("year") or 0)
                tname = ckey_to_track.get(str(w.get("circuitKey") or ""))
                by_yr_idx[yr] = by_yr_idx.get(yr, 0) + 1
                rnum = int(w.get("roundNum") or w.get("calendarRound") or by_yr_idx[yr])
                if tname and (yr, tname) not in lookup:
                    lookup[(yr, tname)] = rnum
        except Exception:
            pass
    return lookup


def extend_telemetry_catalog_from_quali_cache() -> dict[str, Any]:
    """Ingest cached 2023-2026 Qualifying laps from `data/openf1_cache/quali_laps/` into `web/public/telemetry/`."""
    out_root = PATHS.root / "web" / "public" / "telemetry"
    laps_dir = out_root / "laps"
    laps_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_root / "index.json"

    existing_laps: list[dict[str, Any]] = []
    if index_path.exists():
        try:
            idx_old = json.loads(index_path.read_text(encoding="utf-8"))
            existing_laps = [
                entry
                for entry in (idx_old.get("laps") or [])
                if int(entry.get("year", 0)) == 2022 and str(entry.get("session", "")) == "Q"
            ]
        except Exception:
            existing_laps = []

    manifest_by_id: dict[str, dict[str, Any]] = {}
    seen_2022_yt: dict[tuple[int, str], set[str]] = {}
    for entry in sorted(existing_laps, key=lambda x: float(x.get("lapDurationSec") or 999.0)):
        lid = str(entry.get("lapId") or "")
        if not lid or not (out_root / str(entry.get("path") or "")).exists():
            continue
        yt = (int(entry["year"]), str(entry["track"]))
        drv = str(entry.get("driver") or "")
        drv_set = seen_2022_yt.setdefault(yt, set())
        if drv in drv_set or len(drv_set) >= 10:
            continue
        drv_set.add(drv)
        manifest_by_id[lid] = entry

    quali_dir = PATHS.root / "data" / "openf1_cache" / "quali_laps"
    if quali_dir.exists():
        loader = FastF1Loader(PATHS.cache_dir)
        client = OpenF1Client(min_interval=0.55)
        corner_cache: dict[str, tuple[pd.DataFrame, float]] = {}
        session_cache: dict[int, tuple[pd.DataFrame, pd.DataFrame, dict[tuple[int, int], str]]] = {}

        grouped_quali: dict[tuple[int, str], list[dict[str, Any]]] = {}
        for qpath in sorted(quali_dir.glob("sk*_drv*.json")):
            try:
                raw_lap = json.loads(qpath.read_text(encoding="utf-8"))
            except Exception:
                continue
            if raw_lap.get("unavailable"):
                continue
            yr = int(raw_lap.get("year") or 0)
            if yr < 2023:
                continue
            if len(raw_lap.get("car_data") or []) < 40 or len(raw_lap.get("location") or []) < 40:
                continue
            ckey = str(raw_lap.get("circuit_key") or "")
            grouped_quali.setdefault((yr, ckey), []).append(raw_lap)

        for (yr, ckey), raw_group in sorted(grouped_quali.items()):
            raw_group_sorted = sorted(
                raw_group,
                key=lambda r: (
                    int(r["quali_position"]) if r.get("quali_position") is not None else 999,
                    float(r["lap_duration"]) if r.get("lap_duration") is not None else 999.0,
                ),
            )
            seen_drvs: set[str] = set()
            selected_group: list[dict[str, Any]] = []
            for raw_lap in raw_group_sorted:
                drv_key = str(raw_lap.get("driver") or raw_lap.get("driver_number") or "")
                if drv_key in seen_drvs:
                    continue
                seen_drvs.add(drv_key)
                selected_group.append(raw_lap)
                if len(selected_group) >= 10:
                    break

            for raw_lap in selected_group:
                cmeta = _TELEMETRY_CIRCUIT_META.get(ckey)
                if cmeta is None:
                    short = ckey.replace("_", " ").title()
                    cmeta = {
                        "track": short,
                        "event_name": f"{short} Grand Prix",
                        "circuit_full": f"{short} Circuit",
                        "length_km": 5.0,
                        "drs_zones": 2,
                    }

                corners_res = _load_circuit_corners_for_telemetry(ckey, loader, corner_cache)
                if corners_res is None:
                    continue
                corners_df, track_len = corners_res

                sk = int(raw_lap["session_key"])
                if sk not in session_cache:
                    laps_cpath = client._cache_path("laps", {"session_key": sk}, None)
                    drv_cpath = client._cache_path("drivers", {"session_key": sk}, None)
                    if not laps_cpath.exists() or not drv_cpath.exists():
                        continue
                    laps_df = client.get_laps(sk)
                    drivers_df = client.get_drivers(sk)
                    stint_lookup: dict[tuple[int, int], str] = {}
                    stint_cpath = client._cache_path("stints", {"session_key": sk}, None)
                    if stint_cpath.exists():
                        try:
                            stints_df = client.get_stints(sk)
                            for _, srow in stints_df.iterrows():
                                dn = srow.get("driver_number")
                                ls = srow.get("lap_start")
                                le = srow.get("lap_end")
                                cp = str(srow.get("compound", "SOFT")).upper()
                                if pd.notna(dn) and pd.notna(ls) and pd.notna(le):
                                    for li in range(int(ls), int(le) + 1):
                                        stint_lookup[(int(dn), li)] = cp
                        except Exception:
                            pass
                    session_cache[sk] = (laps_df, drivers_df, stint_lookup)

                laps_df, drivers_df, stint_lookup = session_cache[sk]
                payload = _build_cached_quali_lap_payload(
                    raw_lap=raw_lap,
                    laps_df=laps_df,
                    drivers_df=drivers_df,
                    stint_lookup=stint_lookup,
                    corners_df=corners_df,
                    track_len=track_len,
                    cmeta=cmeta,
                )
                lid = payload["meta"]["lapId"]
                rel = f"laps/{lid}.json"
                # Deduplicate against any legacy entry for the same (year, track, session, driver)
                new_key = (
                    int(payload["meta"]["year"]),
                    str(payload["meta"]["track"]),
                    str(payload["meta"]["session"]),
                    str(payload["meta"]["driver"]),
                )
                stale_lids = [
                    k
                    for k, v in manifest_by_id.items()
                    if k != lid
                    and (
                        int(v.get("year", 0)),
                        str(v.get("track", "")),
                        str(v.get("session", "")),
                        str(v.get("driver", "")),
                    )
                    == new_key
                ]
                for old_lid in stale_lids:
                    manifest_by_id.pop(old_lid, None)
                    old_file = laps_dir / f"{old_lid}.json"
                    if old_file.exists():
                        old_file.unlink()
                (laps_dir / f"{lid}.json").write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
                manifest_by_id[lid] = _manifest_entry(payload, rel)

    # Prune any stale non-Q, >P10, or unreferenced lap JSON files so web/public/telemetry/laps/ matches catalog 1:1
    valid_lids = set(manifest_by_id.keys())
    for lap_file in laps_dir.glob("*.json"):
        if lap_file.stem not in valid_lids:
            lap_file.unlink()

    round_lookup = _load_round_lookup()
    track_order = {v["track"]: idx for idx, v in enumerate(_TELEMETRY_CIRCUIT_META.values())}
    for entry in manifest_by_id.values():
        yr = int(entry["year"])
        trk = str(entry["track"])
        entry["roundNum"] = int(round_lookup.get((yr, trk), track_order.get(trk, 99) + 1))

    manifest_laps = sorted(
        manifest_by_id.values(),
        key=lambda x: (
            int(x["year"]),
            int(x["roundNum"]),
            SESSION_ORDER.get(str(x["session"]), 99),
            float(x["lapDurationSec"]),
            str(x.get("driver", "")),
            COMPOUND_ORDER.get(str(x["compound"]), 99),
        ),
    )

    # Tag the fastest Qualifying lap (P1 Pole) per (year, track)
    pole_lap_by_yt: dict[tuple[int, str], str] = {}
    pole_entry_by_yt: dict[tuple[int, str], dict[str, Any]] = {}
    for x in manifest_laps:
        if x.get("session") == "Q":
            yt = (int(x["year"]), str(x["track"]))
            if yt not in pole_lap_by_yt:
                pole_lap_by_yt[yt] = str(x["lapId"])
                pole_entry_by_yt[yt] = x
    for x in manifest_laps:
        yt = (int(x["year"]), str(x["track"]))
        x["isPole"] = bool(x.get("session") == "Q" and pole_lap_by_yt.get(yt) == x.get("lapId"))

    # Resolve verified @Formula1 Pole Lap YouTube links (or clean search fallback) per (year, track)
    pole_links_map = _load_pole_youtube_links()
    pole_youtube_by_weekend: dict[str, dict[str, Any]] = {}
    for (yr, trk), p_entry in sorted(pole_entry_by_yt.items()):
        wk_key = f"{yr}_{trk}"
        pole_youtube_by_weekend[wk_key] = _resolve_pole_youtube_entry(
            year=yr,
            track=trk,
            event_name=str(p_entry.get("eventName") or f"{trk} Grand Prix"),
            driver_full=str(p_entry.get("driverFull") or p_entry.get("driver") or ""),
            links_map=pole_links_map,
        )

    # Scan every exported lap JSON to lock a catalog-wide global G-force scale (never shrinks per track)
    max_lap_g_limit = 6.0
    for entry in manifest_laps:
        lpath = out_root / str(entry.get("path") or "")
        if not lpath.exists():
            continue
        try:
            lmeta = json.loads(lpath.read_text(encoding="utf-8")).get("meta") or {}
            lap_g = float(lmeta.get("gLimit") or 6.0)
            if math.isfinite(lap_g) and lap_g > max_lap_g_limit:
                max_lap_g_limit = lap_g
        except Exception:
            pass
    global_g_limit = round(max(8.0, math.ceil(max_lap_g_limit * 2.0) / 2.0), 1)

    # Default to latest year -> latest calendar round -> Qualifying Pole lap (e.g. 2026 R23 Abu Dhabi Q Pole)
    default_lap_id = "2022_bahrain_Q_LEC_SOFT"
    if manifest_laps:
        latest_yr = max(int(x["year"]) for x in manifest_laps)
        yr_laps = [x for x in manifest_laps if int(x["year"]) == latest_yr]
        latest_rnd = max(int(x.get("roundNum", 0)) for x in yr_laps)
        rnd_laps = [x for x in yr_laps if int(x.get("roundNum", 0)) == latest_rnd]
        q_laps = [x for x in rnd_laps if x.get("session") == "Q"] or rnd_laps
        q_laps.sort(key=lambda x: (SESSION_ORDER.get(str(x["session"]), 99), float(x["lapDurationSec"])))
        default_lap_id = str(q_laps[0]["lapId"])

    latest_yr_for_tracks = max((int(x["year"]) for x in manifest_laps), default=2026)
    latest_track_order = {
        str(x["track"]): int(x.get("roundNum", 99))
        for x in manifest_laps
        if int(x["year"]) == latest_yr_for_tracks
    }
    all_present_tracks = list(dict.fromkeys([str(x["track"]) for x in manifest_laps]))
    tracks_ordered = sorted(
        all_present_tracks,
        key=lambda t: (latest_track_order.get(t, 100 + track_order.get(t, 99)), track_order.get(t, 99)),
    )
    index_payload = {
        "defaultLapId": default_lap_id,
        "globalGLimit": global_g_limit,
        "lapCount": len(manifest_laps),
        "years": sorted({int(x["year"]) for x in manifest_laps}, reverse=True),
        "tracks": tracks_ordered,
        "poleYoutubeByWeekend": pole_youtube_by_weekend,
        "laps": manifest_laps,
    }
    index_path.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    print(
        f"Telemetry catalog updated: {len(manifest_laps)} laps across "
        f"{len(index_payload['years'])} years {index_payload['years']} & "
        f"{len(index_payload['tracks'])} circuits (default={default_lap_id}, globalGLimit={global_g_limit}) -> {index_path}"
    )
    return index_payload


def build_overlay_html(
    year: int = 2022,
    event: str = "Bahrain",
    session_code: str = "Q",
    driver: str = "LEC",
    youtube_id: str = DEFAULT_YOUTUBE_ID,
    output_path: Path | None = None,
) -> Path:
    index_payload = extend_telemetry_catalog_from_quali_cache()
    global_g_limit = float(index_payload.get("globalGLimit") or 9.0)
    default_json = PATHS.root / "web" / "public" / "telemetry" / "laps" / f"{year}_{event.lower()}_{session_code}_{driver}_SOFT.json"
    if default_json.exists():
        payload = json.loads(default_json.read_text(encoding="utf-8"))
    else:
        loader = FastF1Loader(PATHS.cache_dir)
        track_key = event if event in CIRCUIT_CATALOG else "Bahrain"
        cat = CIRCUIT_CATALOG[track_key]
        sess = loader.load_session(year, cat["fastf1_event"], session_code, telemetry=True)
        corners_df, track_len = loader.extract_circuit_corners(sess)
        lap = sess.laps.pick_drivers(driver).pick_fastest()
        payload = build_lap_payload_from_fastf1(
            sess=sess,
            corners_df=corners_df,
            track_len=track_len,
            year=year,
            track_key=track_key,
            session_code=session_code,
            lap=lap,
        )
    if youtube_id and not payload["meta"].get("youtubeId"):
        payload["meta"]["youtubeId"] = youtube_id

    pole_links_map = _load_pole_youtube_links()
    pole_yt_by_weekend = index_payload.get("poleYoutubeByWeekend") or {}
    _apply_pole_youtube_meta(payload, pole_links_map, pole_yt_by_weekend)

    html = _render_theatre_html(payload, global_g_limit=global_g_limit)
    out = output_path or (PATHS.root / "artifacts" / "leclerc_bahrain_overlay.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")

    pub = PATHS.root / "web" / "public" / "leclerc_bahrain_overlay.html"
    pub.parent.mkdir(parents=True, exist_ok=True)
    pub.write_text(html, encoding="utf-8")

    default_lap_id = str(index_payload.get("defaultLapId") or "")
    theatre_json = PATHS.root / "web" / "public" / "telemetry" / "laps" / f"{default_lap_id}.json"
    theatre_payload = json.loads(theatre_json.read_text(encoding="utf-8")) if theatre_json.exists() else payload
    _apply_pole_youtube_meta(theatre_payload, pole_links_map, pole_yt_by_weekend)
    theatre_html = _render_theatre_html(theatre_payload, global_g_limit=global_g_limit)
    pub_theatre = PATHS.root / "web" / "public" / "telemetry-theatre.html"
    pub_theatre.write_text(theatre_html, encoding="utf-8")
    print(f"Generated {out}, {pub} & {pub_theatre} ({out.stat().st_size / 1024:.1f} KB)")
    return out


def _render_theatre_html(payload: dict[str, Any], global_g_limit: float = 9.0) -> str:
    data_json = json.dumps(payload)
    meta = payload["meta"]
    g_lim_num = float(global_g_limit or 9.0)
    g_lim_str = str(int(g_lim_num)) if g_lim_num.is_integer() else f"{g_lim_num:.1f}"
    init_pole_direct = bool(meta.get("poleYoutubeDirect"))
    init_pole_drv = str(meta.get("poleDriverName") or meta.get("driverFull") or meta.get("driver") or "")
    init_pole_last = init_pole_drv.strip().split()[-1] if init_pole_drv.strip() else init_pole_drv
    init_pole_track = str(meta.get("track") or meta.get("eventName") or "")
    init_pole_url = str(meta.get("poleYoutubeUrl") or "")
    if not init_pole_url:
        if meta.get("youtubeId"):
            init_pole_url = f"https://www.youtube.com/watch?v={meta['youtubeId']}"
            init_pole_direct = True
        else:
            init_pole_url = _build_pole_youtube_search_url(
                int(meta.get("year") or 0),
                str(meta.get("eventName") or f"{init_pole_track} Grand Prix"),
                init_pole_drv,
            )
            init_pole_direct = False
    init_pole_label = "Pole Lap on YouTube ↗" if init_pole_direct else "Find Pole Lap on YouTube ↗"
    init_pole_tooltip = (
        f"Watch {init_pole_drv}'s {meta.get('year')} {init_pole_track} Pole Lap on YouTube"
        if init_pole_direct
        else f"Search YouTube for {meta.get('year')} {init_pole_track} Pole Lap ({init_pole_last})"
    )
    init_pole_url_esc = _html_escape(init_pole_url, quote=True)
    init_pole_tooltip_esc = _html_escape(init_pole_tooltip, quote=True)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <link
    rel="icon"
    type="image/svg+xml"
    href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='8' fill='%231D1D1F'/%3E%3Ccircle cx='16' cy='16' r='8' fill='%23E8002D'/%3E%3C/svg%3E"
  />
  <title>{meta['driver']} · {meta['year']} {meta['eventName']} Pole Lap Telemetry</title>
  <style>
    :root {{
      --canvas: #050507;
      --shell: #0d0d10;
      --surface: #131317;
      --elevated: #1c1c22;
      --hairline: rgba(255, 255, 255, 0.09);
      --border-outer: rgba(255, 255, 255, 0.14);
      --ink: #f5f5f7;
      --muted: #8e8e93;
      --muted-2: #636366;
      --blue: #2997ff;
      --apple-blue: #0071e3;
      --ferrari: #e8002d;
      --red: #ff453a;
      --amber: #ffb340;
      --green: #30d158;
      --purple: #bf5af2;
      --yellow: #ffd60a;
    }}
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      padding: 0;
      min-height: 100%;
      background: var(--canvas);
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Inter", system-ui, sans-serif;
      -webkit-font-smoothing: antialiased;
      overflow-x: hidden;
    }}
    .tabular {{ font-variant-numeric: tabular-nums; }}

    /* Fluid Full-Window Cohesive Outer Rectangle (Scales cleanly from laptops to 27" QHD & 4K monitors) */
    .app-shell {{
      width: calc(100vw - 24px);
      height: calc(100vh - 24px);
      min-height: 700px;
      margin: 12px auto;
      background: var(--shell);
      border: 1px solid var(--border-outer);
      border-radius: 20px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
      box-shadow: 0 24px 72px rgba(0, 0, 0, 0.72), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    }}
    body.embedded .app-shell {{
      width: 100vw;
      height: 100vh;
      min-height: 0;
      margin: 0;
      border-radius: 0;
      border: 0;
      box-shadow: none;
    }}
    body.embedded #btn-main-app {{
      display: none;
    }}
    .selector-card.loading {{
      opacity: 0.72;
      transition: opacity 120ms ease;
    }}
    .sel-lbl-row {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
    }}
    .compare-toggle {{
      appearance: none;
      border: 1px solid rgba(255, 255, 255, 0.14);
      background: rgba(255, 255, 255, 0.045);
      color: var(--muted);
      font-family: inherit;
      font-size: 9px;
      font-weight: 800;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      padding: 1px 7px;
      border-radius: 999px;
      cursor: pointer;
      transition: all 130ms ease;
    }}
    .compare-toggle:hover {{
      color: var(--ink);
      border-color: rgba(255, 255, 255, 0.28);
      background: rgba(255, 255, 255, 0.09);
    }}
    .compare-toggle.active {{
      background: rgba(41, 151, 255, 0.18);
      border-color: rgba(41, 151, 255, 0.65);
      color: #64d2ff;
    }}
    .compare-drawer {{
      display: none;
      flex-direction: column;
      gap: 3px;
      padding-top: 6px;
      margin-top: 2px;
      border-top: 1px solid rgba(255, 255, 255, 0.07);
    }}
    .compare-drawer.open {{
      display: flex;
    }}
    .ghost-delta-pill {{
      display: none;
      align-items: center;
      gap: 4px;
      font-size: 11px;
      font-weight: 800;
      padding: 2px 7px;
      border-radius: 999px;
      border: 1px solid rgba(255, 255, 255, 0.14);
      background: rgba(255, 255, 255, 0.05);
      color: var(--ink);
      margin-left: 4px;
    }}
    .ghost-delta-pill.show {{ display: inline-flex; }}
    .ghost-delta-pill.ahead {{
      background: rgba(48, 209, 88, 0.16);
      border-color: rgba(48, 209, 88, 0.45);
      color: var(--green);
    }}
    .ghost-delta-pill.behind {{
      background: rgba(255, 69, 58, 0.16);
      border-color: rgba(255, 69, 58, 0.45);
      color: var(--red);
    }}
    .g-mode-pills {{
      display: none;
      align-items: center;
      gap: 2px;
      padding: 2px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.04);
      border: 1px solid var(--hairline);
    }}
    .g-mode-pills.show {{ display: inline-flex; }}
    .g-mode-btn {{
      appearance: none;
      border: 0;
      background: transparent;
      color: var(--muted);
      font-family: inherit;
      font-size: 9px;
      font-weight: 800;
      padding: 2px 6px;
      border-radius: 999px;
      cursor: pointer;
    }}
    .g-mode-btn.active {{
      background: rgba(255, 255, 255, 0.14);
      color: var(--ink);
    }}
    .ghost-legend-item {{
      display: none;
      align-items: center;
      gap: 5px;
    }}
    .ghost-legend-item.show {{ display: inline-flex; }}
    .dash-swatch {{
      display: inline-block;
      width: 12px;
      height: 0;
      border-top: 2px dashed #64d2ff;
    }}
    @media (max-width: 1023px) {{
      .app-shell {{
        width: calc(100% - 16px);
        height: auto;
        min-height: 0;
        margin: 8px auto;
        border-radius: 16px;
      }}
      body.embedded .app-shell {{
        width: 100%;
        height: auto;
        margin: 0;
        border-radius: 0;
      }}
    }}

    /* Slim Unified Window Titlebar */
    .topbar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 8px 18px;
      background: rgba(19, 19, 23, 0.92);
      border-bottom: 1px solid var(--hairline);
      flex-shrink: 0;
    }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 9px;
      font-size: 13px;
      font-weight: 700;
      letter-spacing: -0.01em;
      color: var(--ink);
    }}
    .brand-sub {{
      font-size: 11.5px;
      font-weight: 500;
      color: var(--muted);
    }}

    /* Session & Driver Selector Module at Top of Left Side Panel (Year, Track, Session, Driver, Tyre) */
    .selector-card {{
      display: flex;
      flex-direction: column;
      gap: 8px;
      padding: 11px 14px 12px;
      background: rgba(255, 255, 255, 0.02);
      border-bottom: 1px solid var(--hairline);
      flex-shrink: 0;
    }}
    .sel-row-event {{
      display: grid;
      grid-template-columns: 74px minmax(0, 1fr) 104px;
      gap: 7px;
    }}
    .sel-row-driver {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) 108px;
      gap: 7px;
    }}
    .sel-field {{
      display: flex;
      flex-direction: column;
      gap: 3px;
      min-width: 0;
    }}
    .sel-lbl {{
      font-size: 8.5px;
      font-weight: 700;
      letter-spacing: 0.11em;
      text-transform: uppercase;
      color: var(--muted-2);
      padding-left: 2px;
    }}
    .sel-wrap {{
      position: relative;
      display: flex;
      align-items: center;
      height: 30px;
      border-radius: 8px;
      background: rgba(255, 255, 255, 0.045);
      border: 1px solid var(--hairline);
      transition: border-color 140ms ease, background 140ms ease;
    }}
    .sel-wrap:hover {{
      border-color: rgba(255, 255, 255, 0.22);
      background: rgba(255, 255, 255, 0.07);
    }}
    .sel-wrap:focus-within {{
      border-color: var(--apple-blue);
    }}
    .sel-wrap select {{
      appearance: none;
      -webkit-appearance: none;
      width: 100%;
      height: 100%;
      background: transparent;
      border: 0;
      outline: 0;
      color: var(--ink);
      font-family: inherit;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: -0.01em;
      padding: 0 22px 0 9px;
      cursor: pointer;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
    .sel-wrap select option {{
      background: #16161b;
      color: #f5f5f7;
    }}
    .sel-wrap select optgroup {{
      background: #16161b;
      color: #8e8e93;
      font-style: normal;
      font-weight: 700;
    }}
    .sel-wrap.has-lead select {{
      padding-left: 24px;
    }}
    .sel-wrap.has-bar select {{
      padding-left: 14px;
    }}
    .sel-lead-bar {{
      position: absolute;
      left: 6px;
      width: 3.5px;
      height: 16px;
      border-radius: 99px;
      background: var(--ferrari);
      box-shadow: 0 0 8px rgba(232, 0, 45, 0.55);
      pointer-events: none;
    }}
    .sel-tyre-ring {{
      position: absolute;
      left: 7px;
      width: 13px;
      height: 13px;
      border-radius: 999px;
      border: 1.8px solid #ff453a;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-size: 8px;
      font-weight: 900;
      color: #ff453a;
      line-height: 1;
      pointer-events: none;
    }}
    .sel-chev {{
      position: absolute;
      right: 7px;
      width: 10px;
      height: 10px;
      color: var(--muted);
      pointer-events: none;
    }}

    /* Floating Frosted Tooltips (Trace Hover Crosshair + Map Turn Hover) */
    .float-tip {{
      position: absolute;
      pointer-events: none;
      opacity: 0;
      transform: translateY(3px);
      transition: opacity 90ms ease, transform 90ms ease;
      background: rgba(16, 16, 21, 0.94);
      border: 1px solid rgba(255, 255, 255, 0.18);
      backdrop-filter: blur(14px);
      -webkit-backdrop-filter: blur(14px);
      border-radius: 10px;
      padding: 6px 10px;
      font-size: 11px;
      font-weight: 600;
      color: var(--ink);
      white-space: nowrap;
      box-shadow: 0 10px 28px rgba(0, 0, 0, 0.65);
      z-index: 20;
    }}
    .float-tip.show {{
      opacity: 1;
      transform: translateY(0);
    }}
    .float-tip .tip-sub {{
      font-size: 10px;
      color: var(--muted);
      margin-top: 2px;
    }}
    .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
    .btn {{
      border: 1px solid var(--hairline);
      background: var(--elevated);
      color: var(--ink);
      font-size: 12px;
      font-weight: 600;
      padding: 6px 12px;
      border-radius: 999px;
      cursor: pointer;
      transition: border-color 140ms ease, background 140ms ease, transform 80ms ease;
    }}
    .btn:hover {{ border-color: rgba(255, 255, 255, 0.22); background: #26262e; }}
    .btn:active {{ transform: scale(0.98); }}
    .btn.primary {{ background: var(--apple-blue); border-color: var(--apple-blue); color: #fff; }}
    .btn.primary:hover {{ background: #0077ed; border-color: #0077ed; }}
    .btn.sound-on {{
      background: rgba(255, 255, 255, 0.12);
      border-color: rgba(255, 255, 255, 0.28);
      color: var(--ink);
    }}
    .btn.sound-on:hover {{ background: rgba(255, 255, 255, 0.18); }}

    /* Equal-Height Two-Column Split Inside Single Rectangle (scales smoothly with viewport width) */
    .workspace {{
      flex: 1;
      min-height: 0;
      display: grid;
      grid-template-columns: clamp(360px, 27vw, 560px) minmax(0, 1fr);
    }}
    .sel-lbl-row {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
    }}
    .compare-toggle {{
      appearance: none;
      border: 1px solid rgba(255, 255, 255, 0.14);
      background: rgba(255, 255, 255, 0.045);
      color: var(--muted);
      font-family: inherit;
      font-size: 9px;
      font-weight: 800;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      padding: 1px 7px;
      border-radius: 999px;
      cursor: pointer;
      transition: all 130ms ease;
    }}
    .compare-toggle:hover {{
      color: var(--ink);
      border-color: rgba(255, 255, 255, 0.28);
      background: rgba(255, 255, 255, 0.09);
    }}
    .compare-toggle.active {{
      background: rgba(41, 151, 255, 0.18);
      border-color: rgba(41, 151, 255, 0.65);
      color: #64d2ff;
    }}
    .compare-drawer {{
      display: none;
      flex-direction: column;
      gap: 3px;
      padding-top: 6px;
      margin-top: 2px;
      border-top: 1px solid rgba(255, 255, 255, 0.07);
    }}
    .compare-drawer.open {{
      display: flex;
    }}
    .ghost-delta-pill {{
      display: none;
      align-items: center;
      gap: 4px;
      font-size: 11px;
      font-weight: 800;
      padding: 2px 7px;
      border-radius: 999px;
      border: 1px solid rgba(255, 255, 255, 0.14);
      background: rgba(255, 255, 255, 0.05);
      color: var(--ink);
      margin-left: 4px;
    }}
    .ghost-delta-pill.show {{ display: inline-flex; }}
    .ghost-delta-pill.ahead {{
      background: rgba(48, 209, 88, 0.16);
      border-color: rgba(48, 209, 88, 0.45);
      color: var(--green);
    }}
    .ghost-delta-pill.behind {{
      background: rgba(255, 69, 58, 0.16);
      border-color: rgba(255, 69, 58, 0.45);
      color: var(--red);
    }}
    .g-mode-pills {{
      display: none;
      align-items: center;
      gap: 2px;
      padding: 2px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.04);
      border: 1px solid var(--hairline);
    }}
    .g-mode-pills.show {{ display: inline-flex; }}
    .g-mode-btn {{
      appearance: none;
      border: 0;
      background: transparent;
      color: var(--muted);
      font-family: inherit;
      font-size: 9px;
      font-weight: 800;
      padding: 2px 6px;
      border-radius: 999px;
      cursor: pointer;
    }}
    .g-mode-btn.active {{
      background: rgba(255, 255, 255, 0.14);
      color: var(--ink);
    }}
    .ghost-legend-item {{
      display: none;
      align-items: center;
      gap: 5px;
    }}
    .ghost-legend-item.show {{ display: inline-flex; }}
    .dash-swatch {{
      display: inline-block;
      width: 12px;
      height: 0;
      border-top: 2px dashed #64d2ff;
    }}
    @media (max-width: 1023px) {{
      .workspace {{ grid-template-columns: 1fr; }}
    }}

    /* LEFT SIDE PANEL — Equal Height to Main Panel */
    .side-panel {{
      height: 100%;
      background: #0f0f13;
      border-right: 1px solid var(--hairline);
      display: flex;
      flex-direction: column;
      min-height: 0;
    }}
    .sel-lbl-row {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
    }}
    .compare-toggle {{
      appearance: none;
      border: 1px solid rgba(255, 255, 255, 0.14);
      background: rgba(255, 255, 255, 0.045);
      color: var(--muted);
      font-family: inherit;
      font-size: 9px;
      font-weight: 800;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      padding: 1px 7px;
      border-radius: 999px;
      cursor: pointer;
      transition: all 130ms ease;
    }}
    .compare-toggle:hover {{
      color: var(--ink);
      border-color: rgba(255, 255, 255, 0.28);
      background: rgba(255, 255, 255, 0.09);
    }}
    .compare-toggle.active {{
      background: rgba(41, 151, 255, 0.18);
      border-color: rgba(41, 151, 255, 0.65);
      color: #64d2ff;
    }}
    .compare-drawer {{
      display: none;
      flex-direction: column;
      gap: 3px;
      padding-top: 6px;
      margin-top: 2px;
      border-top: 1px solid rgba(255, 255, 255, 0.07);
    }}
    .compare-drawer.open {{
      display: flex;
    }}
    .ghost-delta-pill {{
      display: none;
      align-items: center;
      gap: 4px;
      font-size: 11px;
      font-weight: 800;
      padding: 2px 7px;
      border-radius: 999px;
      border: 1px solid rgba(255, 255, 255, 0.14);
      background: rgba(255, 255, 255, 0.05);
      color: var(--ink);
      margin-left: 4px;
    }}
    .ghost-delta-pill.show {{ display: inline-flex; }}
    .ghost-delta-pill.ahead {{
      background: rgba(48, 209, 88, 0.16);
      border-color: rgba(48, 209, 88, 0.45);
      color: var(--green);
    }}
    .ghost-delta-pill.behind {{
      background: rgba(255, 69, 58, 0.16);
      border-color: rgba(255, 69, 58, 0.45);
      color: var(--red);
    }}
    .g-mode-pills {{
      display: none;
      align-items: center;
      gap: 2px;
      padding: 2px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.04);
      border: 1px solid var(--hairline);
    }}
    .g-mode-pills.show {{ display: inline-flex; }}
    .g-mode-btn {{
      appearance: none;
      border: 0;
      background: transparent;
      color: var(--muted);
      font-family: inherit;
      font-size: 9px;
      font-weight: 800;
      padding: 2px 6px;
      border-radius: 999px;
      cursor: pointer;
    }}
    .g-mode-btn.active {{
      background: rgba(255, 255, 255, 0.14);
      color: var(--ink);
    }}
    .ghost-legend-item {{
      display: none;
      align-items: center;
      gap: 5px;
    }}
    .ghost-legend-item.show {{ display: inline-flex; }}
    .dash-swatch {{
      display: inline-block;
      width: 12px;
      height: 0;
      border-top: 2px dashed #64d2ff;
    }}
    @media (max-width: 1023px) {{
      .side-panel {{ border-right: 0; border-top: 1px solid var(--hairline); order: 2; height: auto; }}
    }}

    .cluster {{
      padding: 13px 18px;
      display: flex;
      flex-direction: column;
      justify-content: center;
      min-height: 0;
    }}
    .cluster-speed {{
      flex: 0.80;
      padding: 10px 16px 12px;
      border-bottom: 1px solid var(--hairline);
    }}
    .cluster-gforce {{
      flex: 1.20;
      justify-content: center;
      gap: 10px;
      padding: 12px 14px;
    }}

    /* 15 Steering-Wheel RPM Shift LEDs */
    .leds {{
      display: grid;
      grid-template-columns: repeat(15, 1fr);
      gap: 4px;
      margin-bottom: 8px;
      padding: 6px 8px;
      border-radius: 999px;
      background: rgba(0, 0, 0, 0.38);
      border: 1px solid rgba(255, 255, 255, 0.05);
    }}
    .led {{
      height: 6px;
      border-radius: 999px;
      background: #23232a;
      transition: background 30ms linear, box-shadow 30ms linear;
    }}
    .led.g {{ background: #30d158; box-shadow: 0 0 8px rgba(48, 209, 88, 0.8); }}
    .led.r {{ background: #ff453a; box-shadow: 0 0 9px rgba(255, 69, 58, 0.85); }}
    .led.b {{ background: #2997ff; box-shadow: 0 0 11px rgba(41, 151, 255, 0.95); }}

    /* Circular Speed / RPM / Throttle / Brake Instrument (scales fluidly with window height) */
    .gauge-svg {{
      width: 100%;
      max-width: min(480px, 37vh);
      height: auto;
      display: block;
      margin: 0 auto;
      overflow: visible;
    }}

    /* Minimal Bare 1-8 Gear Ladder (No Redundant Labels) */
    .gear-ladder {{
      display: grid;
      grid-template-columns: repeat(8, 1fr);
      gap: 5px;
      padding: 4px;
      margin-top: 8px;
      border-radius: 12px;
      background: rgba(0, 0, 0, 0.36);
      border: 1px solid var(--hairline);
    }}
    .gear-cell {{
      height: 32px;
      border-radius: 8px;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 13px;
      font-weight: 700;
      color: var(--muted-2);
      transition: background 55ms ease, color 55ms ease, box-shadow 55ms ease;
    }}
    .gear-cell.active {{
      background: #f5f5f7;
      color: #09090b;
      font-size: 15px;
      font-weight: 800;
      box-shadow: 0 0 12px rgba(255, 255, 255, 0.25);
    }}

    /* 2-D 360° G-Force Radar Cluster (Fills Panel Cleanly) */
    .g-head {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      margin-bottom: 0;
      padding: 0 2px;
      flex-shrink: 0;
    }}
    .section-eyebrow {{
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 0.13em;
      text-transform: uppercase;
      color: var(--muted);
    }}
    .g-vec-summary {{
      display: flex;
      align-items: center;
      gap: 7px;
    }}
    .g-mag-val {{
      font-size: 20px;
      font-weight: 800;
      letter-spacing: -0.03em;
      line-height: 1;
      color: var(--ink);
    }}
    .g-deg-pill {{
      font-size: 11px;
      font-weight: 700;
      color: var(--muted);
      background: rgba(255, 255, 255, 0.05);
      border: 1px solid var(--hairline);
      border-radius: 999px;
      padding: 2px 8px;
    }}
    .g-radar-svg {{
      width: 100%;
      max-width: min(520px, 46vh);
      flex: 0 0 auto;
      height: auto;
      display: block;
      margin: 0 auto;
      overflow: visible;
    }}

    /* RIGHT MAIN PANEL — Equal Height to Side Panel */
    .main-panel {{
      height: 100%;
      display: flex;
      flex-direction: column;
      min-width: 0;
      min-height: 0;
      background: radial-gradient(circle at 75% 12%, rgba(232, 0, 45, 0.07), transparent 44%);
    }}

    /* Top: Circuit Map Stage */
    .map-stage {{
      position: relative;
      flex: 1;
      min-height: 290px;
      background: #08080b;
      overflow: hidden;
    }}
    .map-stage svg {{
      width: 100%;
      height: 100%;
      display: block;
    }}

    .stage-overlay-tl {{
      position: absolute;
      top: 14px;
      left: 18px;
      pointer-events: none;
      display: flex;
      flex-direction: column;
      gap: 2px;
    }}
    .stage-eyebrow {{ font-size: 10px; font-weight: 700; letter-spacing: 0.14em; text-transform: uppercase; color: var(--muted); }}
    .stage-heading {{ font-size: 17px; font-weight: 800; letter-spacing: -0.02em; }}
    .stage-sub {{ font-size: 12px; color: var(--muted); max-width: 440px; }}

    /* Unified Lap & Sector Timing Area (Top-Right of Circuit Stage) */
    .timing-cluster {{
      position: absolute;
      top: 14px;
      right: 18px;
      display: flex;
      flex-direction: column;
      align-items: flex-end;
      gap: 7px;
      z-index: 10;
    }}
    .lap-clock-box {{
      display: flex;
      align-items: baseline;
      gap: 7px;
      padding: 5px 12px;
      border-radius: 10px;
      background: rgba(16, 16, 21, 0.88);
      border: 1px solid var(--hairline);
      backdrop-filter: blur(12px);
    }}
    .lap-clock-now {{
      font-size: 18px;
      font-weight: 800;
      letter-spacing: -0.02em;
      color: var(--ink);
    }}
    .lap-clock-ref {{
      font-size: 11.5px;
      font-weight: 600;
      color: var(--muted);
    }}
    .lap-clock-sep {{
      width: 1px;
      height: 12px;
      background: var(--hairline);
      margin: 0 3px;
    }}
    .lap-dist-wrap {{
      font-size: 10.5px;
      font-weight: 500;
      color: var(--muted-2);
    }}
    .lap-dist-now {{
      font-size: 10.5px;
      font-weight: 600;
      color: var(--muted);
    }}

    .sector-row {{
      display: flex;
      align-items: flex-start;
      gap: 6px;
    }}
    .sector-col {{
      display: flex;
      flex-direction: column;
      align-items: stretch;
      gap: 4px;
      min-width: 82px;
    }}
    .sec-pebble {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      padding: 5px 9px;
      border-radius: 9px;
      background: rgba(16, 16, 21, 0.88);
      border: 1px solid var(--hairline);
      backdrop-filter: blur(10px);
      font-size: 11.5px;
      font-weight: 700;
      color: var(--muted);
      cursor: pointer;
      transition: border-color 140ms ease, background 140ms ease, color 140ms ease;
    }}
    .sec-pebble:hover {{ border-color: rgba(255, 255, 255, 0.24); }}
    .sec-tag {{ font-size: 9.5px; font-weight: 800; letter-spacing: 0.08em; opacity: 0.78; }}
    .sec-pebble.active {{
      border-color: rgba(245, 245, 247, 0.45);
      color: var(--ink);
      background: rgba(34, 34, 42, 0.92);
    }}
    .sec-pebble.done-green {{
      border-color: rgba(48, 209, 88, 0.65);
      background: rgba(48, 209, 88, 0.16);
      color: #5ee07c;
    }}
    .sec-pebble.done-purple {{
      border-color: rgba(191, 90, 242, 0.72);
      background: rgba(191, 90, 242, 0.2);
      color: #e2a4ff;
    }}
    .sec-pebble.done-yellow {{
      border-color: rgba(255, 214, 10, 0.62);
      background: rgba(255, 214, 10, 0.14);
      color: #ffd60a;
    }}

    /* Permanent Matching-Shape Sector Delta Pebbles Directly Underneath Each Sector Pebble */
    .delta-pebble {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 4px;
      padding: 3.5px 9px;
      border-radius: 9px;
      background: rgba(16, 16, 21, 0.78);
      border: 1px solid var(--hairline);
      backdrop-filter: blur(10px);
      font-size: 10px;
      font-weight: 700;
      color: var(--muted-2);
      transition: border-color 180ms ease, color 180ms ease, background 180ms ease;
    }}
    .delta-pebble .dl-lbl {{
      font-size: 8.5px;
      font-weight: 800;
      letter-spacing: 0.06em;
      color: var(--muted-2);
    }}
    .delta-pebble.show {{
      background: rgba(16, 16, 21, 0.88);
    }}
    .delta-pebble.show .dl-lbl {{
      color: var(--muted);
    }}
    .delta-pebble.show.faster {{
      border-color: rgba(48, 209, 88, 0.48);
      color: #5ee07c;
    }}
    .delta-pebble.show.slower {{
      border-color: rgba(255, 179, 64, 0.44);
      color: #ffb340;
    }}
    .delta-pebble.pb-pebble {{
      background: rgba(16, 16, 21, 0.65);
    }}

    .stage-legend {{
      position: absolute;
      bottom: 10px;
      left: 18px;
      right: 18px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 8px;
      font-size: 10.5px;
      color: var(--muted);
      pointer-events: none;
    }}
    .dot {{ display: inline-block; width: 7.5px; height: 7.5px; border-radius: 999px; margin-right: 5px; vertical-align: middle; }}

    /* Middle: Clean Full-Width Time-Series Traces (Speed, Pedals, Resultant |g|) */
    .traces-section {{
      position: relative;
      background: var(--surface);
      border-top: 1px solid var(--hairline);
      padding: 10px 18px 10px;
      display: flex;
      flex-direction: column;
      gap: 6px;
      flex-shrink: 0;
    }}
    .traces-header {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }}
    .traces-legend {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 12px;
      font-size: 10.5px;
      color: var(--muted);
    }}
    svg.trace {{
      width: 100%;
      max-height: 31vh;
      height: auto;
      display: block;
      cursor: pointer;
      user-select: none;
    }}

    /* Bottom of Main Panel: Integrated Playback Transport Bar */
    .transport-bar {{
      background: rgba(18, 18, 22, 0.96);
      border-top: 1px solid var(--hairline);
      padding: 10px 18px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
      flex-shrink: 0;
    }}
    .group {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }}
    .scrubber-wrap {{
      flex: 1;
      min-width: 160px;
      display: flex;
      align-items: center;
    }}
    .scrubber {{
      width: 100%;
      accent-color: var(--apple-blue);
      cursor: pointer;
      margin: 0;
    }}

    @media (max-width: 640px) {{
      .topbar {{ padding: 10px 12px; }}
      .map-stage {{ min-height: 290px; aspect-ratio: 16 / 12.5; }}
      .map-stage svg {{ padding: 54px 4px 28px; }}
      .stage-overlay-tl {{ top: 10px; left: 12px; max-width: calc(100% - 145px); }}
      .stage-eyebrow {{ font-size: 9px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
      .stage-heading {{ font-size: 13px; }}
      .stage-sub {{ display: none; }}
      .timing-cluster {{ top: 10px; right: 12px; gap: 4px; }}
      .lap-clock-box {{ padding: 3px 8px; }}
      .lap-clock-now {{ font-size: 13.5px; }}
      .lap-clock-ref, .lap-clock-sep, .lap-dist-wrap {{ display: none; }}
      .sector-row {{ display: none; }}
      .stage-legend {{ font-size: 9.5px; left: 12px; right: 12px; bottom: 8px; }}
      .stage-legend > span:last-child {{ display: none; }}
      .traces-section {{ padding: 10px 12px; }}
      .transport-bar {{ padding: 10px 12px; }}
      .cluster {{ padding: 14px 12px; }}
    }}
  </style>
</head>
<body>
  <div class="app-shell">
    <header class="topbar">
      <div class="brand">
        <span>F1 Telemetry</span>
        <span class="brand-sub" id="brand-source">{meta.get('dataSource', 'FastF1')}</span>
      </div>
      <div class="controls">
        <a class="btn" id="yt-pole-link" href="{init_pole_url_esc}" title="{init_pole_tooltip_esc}" target="_blank" rel="noopener noreferrer" style="text-decoration:none">
          {init_pole_label}
        </a>
        <a class="btn" id="btn-main-app" href="./" style="text-decoration:none">← Main App</a>
      </div>
    </header>

    <main class="workspace">
      <!-- LEFT SIDE PANEL (Equal vertical height to main panel) -->
      <aside class="side-panel" aria-label="Session selector and car telemetry">
        <!-- Structured 5-Dropdown Selector Header: Year, Track, Session, Driver, Tyre -->
        <div class="selector-card">
          <div class="sel-row-event">
            <label class="sel-field">
              <span class="sel-lbl">Year</span>
              <span class="sel-wrap">
                <select id="sel-year" class="tabular" aria-label="Season year">
                  <option value="{meta['year']}" selected>{meta['year']}</option>
                </select>
                <svg class="sel-chev" viewBox="0 0 12 12" fill="none"><path d="M3 4.5L6 7.5L9 4.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
              </span>
            </label>
            <label class="sel-field">
              <span class="sel-lbl">Track</span>
              <span class="sel-wrap">
                <select id="sel-track" aria-label="Circuit">
                  <option value="{meta.get('track', meta['eventName'])}" selected>{meta.get('track', meta['eventName'].replace(' Grand Prix', ''))}</option>
                </select>
                <svg class="sel-chev" viewBox="0 0 12 12" fill="none"><path d="M3 4.5L6 7.5L9 4.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
              </span>
            </label>
            <label class="sel-field">
              <span class="sel-lbl">Session</span>
              <span class="sel-wrap">
                <select id="sel-session" aria-label="Session">
                  <option value="{meta['session']}" selected>{meta.get('sessionLabel', 'Qualifying')}</option>
                </select>
                <svg class="sel-chev" viewBox="0 0 12 12" fill="none"><path d="M3 4.5L6 7.5L9 4.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
              </span>
            </label>
          </div>

          <div class="sel-row-driver">
            <div class="sel-field">
              <span class="sel-lbl-row">
                <label class="sel-lbl" id="lbl-driver" for="sel-driver">Driver</label>
                <button type="button" id="btn-compare" class="compare-toggle" aria-pressed="false" title="Toggle Head-to-Head Ghost Battle">+ Compare</button>
              </span>
              <span class="sel-wrap has-bar">
                <span class="sel-lead-bar" id="sel-lead-bar"></span>
                <select id="sel-driver" aria-label="Driver">
                  <option value="{meta['driver']}" selected>{meta['driver']} · {meta.get('driverFull', 'Charles Leclerc')} ({meta['team']})</option>
                </select>
                <svg class="sel-chev" viewBox="0 0 12 12" fill="none"><path d="M3 4.5L6 7.5L9 4.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
              </span>
            </div>
            <label class="sel-field">
              <span class="sel-lbl">Tyre</span>
              <span class="sel-wrap has-lead">
                <span class="sel-tyre-ring" id="sel-tyre-ring">{meta['compound'][:1]}</span>
                <select id="sel-tyre" aria-label="Tyre compound">
                  <option value="{meta['compound']}" selected>{meta['compound']}</option>
                </select>
                <svg class="sel-chev" viewBox="0 0 12 12" fill="none"><path d="M3 4.5L6 7.5L9 4.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
              </span>
            </label>
          </div>

          <!-- Collapsed-by-default Head-to-Head Ghost Selector -->
          <div class="compare-drawer" id="compare-drawer">
            <label class="sel-field">
              <span class="sel-lbl-row">
                <span class="sel-lbl" id="lbl-ghost">Driver B (Compare Ghost)</span>
                <span class="sel-lbl tabular" id="ghost-lap-diff" style="color:#8e8e93;text-transform:none"></span>
              </span>
              <span class="sel-wrap has-bar">
                <span class="sel-lead-bar" id="ghost-lead-bar" style="background:#3671c6"></span>
                <select id="sel-ghost" aria-label="Comparison ghost lap"></select>
                <svg class="sel-chev" viewBox="0 0 12 12" fill="none"><path d="M3 4.5L6 7.5L9 4.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
              </span>
            </label>
          </div>
        </div>

        <!-- Top Cluster: Shift LEDs + Circular Speed/RPM/Pedals Gauge + Bare 1-8 Gear Ladder -->
        <section class="cluster cluster-speed">
          <div class="leds" id="rpm-leds" aria-label="RPM shift lights"></div>

          <svg id="speed-gauge" class="gauge-svg" viewBox="0 0 348 214" role="img" aria-label="Speedometer with circular throttle and brake arcs, RPM, and DRS">
            <defs>
              <filter id="glowGreen" x="-25%" y="-25%" width="150%" height="150%">
                <feGaussianBlur stdDeviation="3.2" result="blur" />
                <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
              </filter>
              <filter id="glowRed" x="-25%" y="-25%" width="150%" height="150%">
                <feGaussianBlur stdDeviation="3.6" result="blur" />
                <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
              </filter>
            </defs>

            <!-- Hero Circular Throttle (Left) & Brake (Right) Arcs — zero redundant outer RPM ring -->
            <path id="gauge-thr-bg" fill="none" stroke="#1c241e" stroke-width="13" stroke-linecap="round" />
            <path id="gauge-thr-fill" fill="none" stroke="#30d158" stroke-width="13" stroke-linecap="round" filter="url(#glowGreen)" />

            <path id="gauge-brk-bg" fill="none" stroke="#281c1d" stroke-width="13" stroke-linecap="round" />
            <path id="gauge-brk-fill" fill="none" stroke="#ff453a" stroke-width="13" stroke-linecap="round" filter="url(#glowRed)" />

            <!-- Inner dial plate -->
            <circle cx="174" cy="134" r="88" fill="rgba(0,0,0,0.34)" stroke="rgba(255,255,255,0.06)" stroke-width="1" />

            <!-- Center Digital Speedometer, Shift-Coordinated RPM & Real DRS Pill -->
            <text id="hud-speed" x="174" y="130" text-anchor="middle" fill="#f5f5f7" font-size="56" font-weight="800" letter-spacing="-2.2" class="tabular">0</text>
            <text x="174" y="150" text-anchor="middle" fill="#8e8e93" font-size="10.5" font-weight="700" letter-spacing="2.4">KM/H</text>
            <text id="hud-rpm-txt" x="174" y="171" text-anchor="middle" fill="#30d158" font-size="12" font-weight="700" class="tabular">0 RPM</text>
            <rect id="hud-drs-bg" x="155" y="180" width="38" height="16" rx="8" fill="rgba(255,255,255,0.04)" stroke="rgba(255,255,255,0.12)" stroke-width="1" />
            <text id="hud-drs-txt" x="174" y="191.5" text-anchor="middle" fill="#636366" font-size="8.5" font-weight="800" letter-spacing="1.0">DRS</text>

            <!-- Integrated Circular Pedal Labels -->
            <text id="hud-thr-lbl" x="92" y="208" text-anchor="middle" fill="#30d158" font-size="10" font-weight="800" letter-spacing="0.8" class="tabular">THR 0%</text>
            <text id="hud-brk-lbl" x="256" y="208" text-anchor="middle" fill="#636366" font-size="10" font-weight="800" letter-spacing="0.8">BRK</text>
          </svg>

          <!-- Bare 1-8 Gear Ladder (No words) -->
          <div class="gear-ladder" id="gear-ladder" aria-label="Gear 1 through 8"></div>
        </section>

        <!-- Bottom Cluster: Maximized 2-D 360° Reaction G-Force Radar + Slim Axis-Aligned Marginal Bars -->
        <section class="cluster cluster-gforce">
          <div class="g-head">
            <span class="section-eyebrow">G-Force (Reaction)</span>
            <div class="g-mode-pills" id="g-mode-pills" role="group" aria-label="G-force heatmap comparison view">
              <button type="button" class="g-mode-btn" data-gmode="a">A</button>
              <button type="button" class="g-mode-btn active" data-gmode="both">A+B</button>
              <button type="button" class="g-mode-btn" data-gmode="b">B</button>
            </div>
            <div class="g-vec-summary tabular">
              <span class="g-mag-val" id="hud-gmag">0.00 g</span>
              <span class="g-deg-pill" id="hud-gdeg">0°</span>
            </div>
          </div>

          <svg id="g-radar" class="g-radar-svg" viewBox="0 0 348 296" role="img" aria-label="360-degree reaction G-force radar plot with axis-aligned longitudinal and lateral bars">
            <defs>
              <filter id="glowGVec" x="-40%" y="-40%" width="180%" height="180%">
                <feGaussianBlur stdDeviation="2.8" result="blur" />
                <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
              </filter>
              <clipPath id="radarClip">
                <circle cx="204" cy="134" r="119.2" />
              </clipPath>
            </defs>

            <!-- SLIM AXIS-ALIGNED VERTICAL LONGITUDINAL BAR (left, y=14..254, 0g at exact y=134 aligned with radar) -->
            <rect x="26" y="14" width="6" height="240" rx="3" fill="rgba(0,0,0,0.55)" stroke="rgba(255,255,255,0.12)" stroke-width="0.9" />
            <rect id="g-vert-up" x="26" y="134" width="6" height="0" rx="2" fill="#d1d1d6" />
            <rect id="g-vert-dn" x="26" y="134" width="6" height="0" rx="2" fill="#d1d1d6" />
            <line x1="24" y1="134" x2="34" y2="134" stroke="rgba(245,245,247,0.9)" stroke-width="1.5" />
            <line x1="36" y1="134" x2="64" y2="134" stroke="rgba(255,255,255,0.14)" stroke-width="1" stroke-dasharray="2 3" />
            <text id="g-vert-lbl-top" x="21" y="19" text-anchor="end" fill="#636366" font-size="8" font-weight="700" class="tabular">{g_lim_str}</text>
            <text x="21" y="137" text-anchor="end" fill="#f5f5f7" font-size="8.5" font-weight="800">0</text>
            <text id="g-vert-lbl-bot" x="21" y="256" text-anchor="end" fill="#636366" font-size="8" font-weight="700" class="tabular">{g_lim_str}</text>

            <!-- MAXIMIZED HERO 360° RADAR CIRCLE (cx=204, cy=134, R=120 -> y=14..254, x=84..324) -->
            <circle cx="204" cy="134" r="120" fill="rgba(0,0,0,0.48)" stroke="rgba(255,255,255,0.16)" stroke-width="1.2" />
            <!-- Track 2-D G-Force Heat Signature (KDE residence-time heatmap) -->
            <image id="g-heatmap-img" x="84" y="14" width="240" height="240" clip-path="url(#radarClip)" opacity="0.84" preserveAspectRatio="none" />
            <image id="g-heatmap-img-b" x="84" y="14" width="240" height="240" clip-path="url(#radarClip)" opacity="0" preserveAspectRatio="none" style="filter:hue-rotate(155deg) saturate(1.25)" />
            <line x1="84" y1="134" x2="324" y2="134" stroke="rgba(255,255,255,0.16)" stroke-width="1" />
            <line x1="204" y1="14" x2="204" y2="254" stroke="rgba(255,255,255,0.16)" stroke-width="1" />
            <g id="g-radar-rings"></g>

            <!-- Neutral Cardinal Reaction-Force Labels -->
            <text x="204" y="9" text-anchor="middle" fill="#8e8e93" font-size="8.5" font-weight="800" letter-spacing="1.2">BRK</text>
            <text x="204" y="265" text-anchor="middle" fill="#8e8e93" font-size="8.5" font-weight="800" letter-spacing="1.2">ACC</text>
            <text x="73" y="137" text-anchor="middle" fill="#8e8e93" font-size="9" font-weight="800">L</text>
            <text x="335" y="137" text-anchor="middle" fill="#8e8e93" font-size="9" font-weight="800">R</text>

            <!-- Full-lap friction envelope scatter -->
            <g id="g-envelope"></g>
            <!-- 0.5s trajectory comet trail -->
            <polyline id="g-trail" points="" fill="none" stroke="rgba(245,245,247,0.58)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" />
            <!-- Live 360° vector line & luminous neutral white dot -->
            <line id="g-vec-line-b" x1="204" y1="134" x2="204" y2="134" stroke="#64d2ff" stroke-width="1.8" stroke-dasharray="3 2" stroke-linecap="round" opacity="0" />
            <circle id="g-vec-dot-b" cx="204" cy="134" r="4.0" fill="none" stroke="#64d2ff" stroke-width="2" opacity="0" />
            <line id="g-vec-line" x1="204" y1="134" x2="204" y2="134" stroke="#f5f5f7" stroke-width="2.4" stroke-linecap="round" />
            <circle cx="204" cy="134" r="2.6" fill="rgba(245,245,247,0.78)" />
            <circle id="g-vec-glow" cx="204" cy="134" r="9.5" fill="#ffffff" opacity="0.28" filter="url(#glowGVec)" />
            <circle id="g-vec-dot" cx="204" cy="134" r="4.8" fill="#ffffff" stroke="#0d0d10" stroke-width="1.5" />

            <!-- SLIM AXIS-ALIGNED HORIZONTAL LATERAL BAR (bottom, x=84..324, 0g at exact x=204 aligned with radar) -->
            <rect x="84" y="271" width="240" height="6" rx="3" fill="rgba(0,0,0,0.55)" stroke="rgba(255,255,255,0.12)" stroke-width="0.9" />
            <rect id="g-horiz-neg" x="204" y="271" width="0" height="6" rx="2" fill="#d1d1d6" />
            <rect id="g-horiz-pos" x="204" y="271" width="0" height="6" rx="2" fill="#d1d1d6" />
            <line x1="204" y1="269" x2="204" y2="279" stroke="rgba(245,245,247,0.9)" stroke-width="1.5" />
            <text id="g-horiz-lbl-l" x="84" y="290" text-anchor="start" fill="#636366" font-size="8" font-weight="700" class="tabular">{g_lim_str} L</text>
            <text x="204" y="290" text-anchor="middle" fill="#f5f5f7" font-size="8.5" font-weight="800">0</text>
            <text id="g-horiz-lbl-r" x="324" y="290" text-anchor="end" fill="#636366" font-size="8" font-weight="700" class="tabular">{g_lim_str} R</text>

            <!-- Compact Live Long / Lat Readouts Tucked in Lower-Left Corner with Unambiguous LON/LAT Prefixes -->
            <text x="8" y="274" text-anchor="start" fill="#636366" font-size="7.5" font-weight="800" letter-spacing="0.5">LON</text>
            <text id="hud-ax-val" x="29" y="274" text-anchor="start" fill="#f5f5f7" font-size="9" font-weight="800" class="tabular">0.00g</text>
            <text x="8" y="289" text-anchor="start" fill="#636366" font-size="7.5" font-weight="800" letter-spacing="0.5">LAT</text>
            <text id="hud-ay-val" x="29" y="289" text-anchor="start" fill="#8e8e93" font-size="9" font-weight="700" class="tabular">0.00g</text>
          </svg>
        </section>
      </aside>

      <!-- RIGHT MAIN PANEL (Equal vertical height to side panel) -->
      <section class="main-panel">
        <!-- Top: Circuit Map + Unified Lap & Sector Timing Area -->
        <div class="map-stage">
          <svg id="stage-map" viewBox="0 0 920 490" role="img" aria-label="Bahrain International Circuit live telemetry replay"></svg>

          <div class="stage-overlay-tl">
            <span class="stage-eyebrow" id="stage-eyebrow">{meta.get('circuitLengthKm', 5.412):.3f} km · {meta.get('numTurns', 15)} Turns · {meta.get('drsZones', 3)} DRS Zones</span>
            <span class="stage-heading" id="stage-heading">{meta.get('circuitFull', 'Bahrain International Circuit')}</span>
          </div>

          <div id="map-tooltip" class="float-tip tabular"></div>

          <!-- ONE Unified Lap Clock + Distance + Sector Pebbles + Matching Delta Pebbles -->
          <div class="timing-cluster tabular" aria-label="Lap, distance, and FIA sector timing">
            <div class="lap-clock-box">
              <span class="lap-clock-now" id="lap-clock-now">0:00.00</span>
              <span class="lap-clock-ref" id="lap-clock-ref">/ {meta['lapTime']}</span>
              <span class="ghost-delta-pill tabular" id="ghost-delta-pill">vs — 0.000s</span>
              <span class="lap-clock-sep"></span>
              <span class="lap-dist-wrap"><span class="lap-dist-now" id="lap-dist-now">0</span> / <span id="lap-dist-total">{meta['trackLengthM']:,.0f}</span> m</span>
            </div>
            <div class="sector-row" id="sector-row"></div>
          </div>

          <div class="stage-legend">
            <div>
              <span style="margin-right:12px"><span class="dot" style="background:#ff453a"></span>Slow &lt;130</span>
              <span style="margin-right:12px"><span class="dot" style="background:#ffb340"></span>Med 130–210</span>
              <span style="margin-right:12px"><span class="dot" style="background:#30d158"></span>Fast &gt;210</span>
              <span><span class="dot" style="background:#2997ff"></span>Straight &gt;275 km/h</span>
            </div>
            <span>Click any turn or sector marker to jump</span>
          </div>
        </div>

        <!-- Middle: Clean Full-Width Time-Series Traces (Resultant 2-D |g| Vector Magnitude) -->
        <section class="traces-section" aria-label="Telemetry time-series traces">
          <div class="traces-header">
            <span class="section-eyebrow">Time-Series Telemetry (Click to Seek)</span>
            <div class="traces-legend">
              <span><span class="dot" style="background:linear-gradient(90deg,#ff453a,#ffb340,#30d158,#2997ff)"></span>Speed (zone-colored)</span>
              <span class="ghost-legend-item" id="ghost-legend-item"><span class="dash-swatch" id="ghost-legend-swatch"></span><span id="ghost-legend-lbl">Ghost</span></span>
              <span><span class="dot" style="background:#30d158"></span>Throttle / Accel</span>
              <span><span class="dot" style="background:#ff453a"></span>Brake</span>
              <span><span class="dot" style="background:#bf5af2"></span>Lateral G</span>
              <span><span class="dot" style="background:#f5f5f7"></span>Total G</span>
            </div>
          </div>

          <svg id="trace-stack" class="trace" viewBox="0 0 960 222" role="img" aria-label="Speed, throttle, brake, and resultant 2D G-force traces"></svg>
          <div id="trace-tooltip" class="float-tip tabular"></div>
        </section>

        <!-- Bottom of Main Panel: Integrated Play Controls & Scrubber -->
        <div class="transport-bar">
          <div class="group">
            <button type="button" class="btn primary" id="play-btn">▶ Play</button>
            <button type="button" class="btn" id="reset-btn">↺ Reset</button>
            <button type="button" class="btn sound-on" id="audio-toggle" title="Ferrari {meta.get('year', 2022)} Hybrid Audio Profile (Click or press M to mute/unmute)">🔊 Sound: ON</button>
          </div>
          <div class="scrubber-wrap">
            <input type="range" id="scrubber" class="scrubber" min="0" max="{meta['lapDurationSec']}" step="0.05" value="0" aria-label="Lap timeline scrubber" />
          </div>
          <div class="group">
            <button type="button" class="btn rate-btn" data-rate="0.25">0.25×</button>
            <button type="button" class="btn rate-btn" data-rate="0.5">0.5×</button>
            <button type="button" class="btn rate-btn primary" data-rate="1">1×</button>
          </div>
        </div>
      </section>
    </main>
  </div>

  <script>
    const URL_PARAMS = new URLSearchParams(window.location.search);
    if (URL_PARAMS.get("embed") === "1") {{
      document.body.classList.add("embedded");
    }}

    const INITIAL_DATA = {data_json};
    let DATA = INITIAL_DATA;
    let samples = DATA.samples;
    let corners = DATA.corners;
    let sectors = DATA.sectors || [];
    let LAP_DUR = DATA.meta.lapDurationSec;
    let GEAR_RATIOS = DATA.meta.gearRatios || {{ "1": 108, "2": 87.86, "3": 76.96, "4": 64.26, "5": 54.02, "6": 46.16, "7": 40.32, "8": 35.63 }};

    let playing = false;
    let rafId = null;
    let lapTime = 0;
    let playbackRate = 1.0;
    let audioEnabled = true;
    let lastGear = 0;
    let lastLapTime = 0;
    let lastRaf = performance.now();

    const mix = {{ master: 0.65, exhaust: 0.92, grit: 0.78, wind: 0.30 }};

    // =========================================================================
    // WEB AUDIO API: PER-YEAR FERRARI V6 TURBO-HYBRID SYNTH (2022–2026)
    // Parameterized from artifacts/ferrari_2023_2026_fft_profiles.json.
    // INVARIANT: 2022 evaluates to exact F1V6Synth v4 mathematical values.
    // Adds 4 physical imperfections on top of the measured FFT order & formant curve:
    //   1. Cycle-to-cycle combustion micro-jitter (low-passed random FM breaks "crystal oscillator" sheen)
    //   2. MGU-K harvest / exhaust flutter AM (chewy 0.5x sub-crank & ragged overrun modulation)
    //   3. Physical tailpipe & carbon-tub comb resonance (2.4ms feedback delay standing wave)
    //   4. Intermittent off-throttle cylinder-cut crackle & wastegate micro-pops
    // =========================================================================
    const FERRARI_ERA_PRESETS = Object.freeze({{
      2022: Object.freeze({{
        year: 2022,
        isBaseline: true,
        eraLabel: "Ferrari 2022 Hybrid Audio Profile",
        character: "066/7 v4 Baseline",
        mix: Object.freeze({{ master: 0.65, exhaust: 0.92, grit: 0.78, wind: 0.30 }}),
        orderMult: Object.freeze({{ o05: 1.0, o10: 1.0, o15: 1.0, o20: 1.0, o25: 1.0, o30: 1.0, o45: 1.0, o90: 1.0 }}),
        eq: Object.freeze({{ bass: 5.5, grunt: 5.0, chest: 3.5, scoop: -9.5, presence: 4.0 }}),
        exhaustLpInitHz: 3800.0,
        exhaustLpMaxHz: 4100.0,
        airShelf7500GainDb: 0.0,
        shaperDrive: 3.1,
        shaperAsymmetry: 0.13,
        elecLevelScale: 1.0,
        turboFreqBaseHz: 2100.0,
        turboFreqSpanHz: 1900.0,
        mgukFreqBaseHz: 1150.0,
        mgukFreqSpanHz: 1650.0,
        mgukBrkOffsetHz: 320.0,
        turboFilterQ: 4.2,
        mgukResonanceGain: 0.0,
        mgukResFreqsHz: Object.freeze([2282.5, 3822.1]),
        brakingSubHarmonicDb: 0.0,
        blipSpacingMs: 170.0,
        blipDurMs: 115.0,
        blipAttackFrac: 0.22,
        blipPunchGain: 1.0,
        blipPitchBump: 0.055,
        upshiftPopMs: 16.0,
        rpmMaxClamp: 12900.0,
        physRpmMax: 12650.0,
      }}),
      2023: Object.freeze({{
        year: 2023,
        isBaseline: false,
        eraLabel: "Ferrari 2023 Hybrid Audio Profile",
        character: "Warm / Dark Mid-Bark",
        mix: Object.freeze({{ master: 0.65, exhaust: 0.886, grit: 0.736, wind: 0.30 }}),
        orderMult: Object.freeze({{ o05: 1.155, o10: 1.954, o15: 0.822, o20: 0.651, o25: 0.715, o30: 1.0, o45: 1.24, o90: 1.749 }}),
        eq: Object.freeze({{ bass: 6.2, grunt: 3.71, chest: 2.46, scoop: -4.56, presence: 3.73 }}),
        exhaustLpInitHz: 3265.0,
        exhaustLpMaxHz: 3565.0,
        airShelf7500GainDb: 0.0,
        shaperDrive: 3.21,
        shaperAsymmetry: 0.13,
        elecLevelScale: 0.729,
        turboFreqBaseHz: 1751.0,
        turboFreqSpanHz: 1900.0,
        mgukFreqBaseHz: 1105.0,
        mgukFreqSpanHz: 1650.0,
        mgukBrkOffsetHz: 320.0,
        turboFilterQ: 4.2,
        mgukResonanceGain: 0.0,
        mgukResFreqsHz: Object.freeze([2282.5, 3822.1]),
        brakingSubHarmonicDb: 0.0,
        blipSpacingMs: 160.0,
        blipDurMs: 115.0,
        blipAttackFrac: 0.22,
        blipPunchGain: 1.0,
        blipPitchBump: 0.0552,
        upshiftPopMs: 16.0,
        rpmMaxClamp: 12900.0,
        physRpmMax: 12650.0,
      }}),
      2024: Object.freeze({{
        year: 2024,
        isBaseline: false,
        eraLabel: "Ferrari 2024 Hybrid Audio Profile",
        character: "Bright Exhaust Harmonics / Fast Shifts",
        mix: Object.freeze({{ master: 0.65, exhaust: 0.876, grit: 0.951, wind: 0.30 }}),
        orderMult: Object.freeze({{ o05: 0.965, o10: 1.736, o15: 0.869, o20: 1.507, o25: 0.941, o30: 1.0, o45: 1.928, o90: 2.25 }}),
        eq: Object.freeze({{ bass: 3.27, grunt: 3.31, chest: 2.14, scoop: -5.96, presence: 5.56 }}),
        exhaustLpInitHz: 4018.0,
        exhaustLpMaxHz: 4318.0,
        airShelf7500GainDb: 0.0,
        shaperDrive: 3.8,
        shaperAsymmetry: 0.13,
        elecLevelScale: 0.788,
        turboFreqBaseHz: 2010.0,
        turboFreqSpanHz: 1900.0,
        mgukFreqBaseHz: 1580.0,
        mgukFreqSpanHz: 1650.0,
        mgukBrkOffsetHz: 320.0,
        turboFilterQ: 4.2,
        mgukResonanceGain: 0.0,
        mgukResFreqsHz: Object.freeze([2282.5, 3822.1]),
        brakingSubHarmonicDb: 0.0,
        blipSpacingMs: 155.0,
        blipDurMs: 115.0,
        blipAttackFrac: 0.19,
        blipPunchGain: 1.08,
        blipPitchBump: 0.0556,
        upshiftPopMs: 16.0,
        rpmMaxClamp: 12900.0,
        physRpmMax: 12650.0,
      }}),
      2025: Object.freeze({{
        year: 2025,
        isBaseline: false,
        eraLabel: "Ferrari 2025 Hybrid Audio Profile",
        character: "Heavy Sub-Bass Grunt / Punchy Blips",
        mix: Object.freeze({{ master: 0.65, exhaust: 0.886, grit: 0.828, wind: 0.30 }}),
        orderMult: Object.freeze({{ o05: 1.56, o10: 1.849, o15: 1.284, o20: 1.02, o25: 1.032, o30: 1.0, o45: 1.053, o90: 1.504 }}),
        eq: Object.freeze({{ bass: 7.63, grunt: 3.7, chest: 2.46, scoop: -5.76, presence: 4.51 }}),
        exhaustLpInitHz: 3540.0,
        exhaustLpMaxHz: 3840.0,
        airShelf7500GainDb: 0.0,
        shaperDrive: 3.44,
        shaperAsymmetry: 0.13,
        elecLevelScale: 0.765,
        turboFreqBaseHz: 1867.0,
        turboFreqSpanHz: 1900.0,
        mgukFreqBaseHz: 1538.0,
        mgukFreqSpanHz: 1650.0,
        mgukBrkOffsetHz: 320.0,
        turboFilterQ: 4.2,
        mgukResonanceGain: 0.0,
        mgukResFreqsHz: Object.freeze([2282.5, 3822.1]),
        brakingSubHarmonicDb: 0.0,
        blipSpacingMs: 160.0,
        blipDurMs: 115.0,
        blipAttackFrac: 0.17,
        blipPunchGain: 1.18,
        blipPitchBump: 0.0557,
        upshiftPopMs: 16.0,
        rpmMaxClamp: 12900.0,
        physRpmMax: 12650.0,
      }}),
      2026: Object.freeze({{
        year: 2026,
        isBaseline: false,
        eraLabel: "Ferrari 2026 Hybrid Audio Profile",
        character: "50/50 350 kW MGU-K Hybrid (No MGU-H)",
        mix: Object.freeze({{ master: 0.65, exhaust: 0.888, grit: 0.857, wind: 0.30 }}),
        orderMult: Object.freeze({{ o05: 0.963, o10: 1.459, o15: 0.993, o20: 1.164, o25: 1.216, o30: 1.0, o45: 1.163, o90: 1.573 }}),
        eq: Object.freeze({{ bass: 5.91, grunt: 3.75, chest: 2.5, scoop: -5.92, presence: 4.53 }}),
        exhaustLpInitHz: 3809.0,
        exhaustLpMaxHz: 4109.0,
        airShelf7500GainDb: -3.15,
        shaperDrive: 3.45,
        shaperAsymmetry: 0.13,
        elecLevelScale: 1.021,
        turboFreqBaseHz: 1958.0,
        turboFreqSpanHz: 1900.0,
        mgukFreqBaseHz: 1156.0,
        mgukFreqSpanHz: 1650.0,
        mgukBrkOffsetHz: 320.0,
        turboFilterQ: 4.2,
        mgukResonanceGain: 0.016,
        mgukResFreqsHz: Object.freeze([2282.5, 3822.1]),
        brakingSubHarmonicDb: 3.84,
        blipSpacingMs: 170.0,
        blipDurMs: 115.0,
        blipAttackFrac: 0.22,
        blipPunchGain: 1.0,
        blipPitchBump: 0.0552,
        upshiftPopMs: 16.0,
        rpmMaxClamp: 13600.0,
        physRpmMax: 13200.0,
      }}),
    }});

    class F1V6Synth {{
      constructor() {{
        this.ctx = null;
        this.running = false;
        this.blipQueue = [];
        this.upshiftPopUntil = 0;
        this.presets = FERRARI_ERA_PRESETS;
        this.activeEraYear = 2022;
        this.activePreset = FERRARI_ERA_PRESETS[2022];
        this._shaperCurves = new Map();
      }}

      static resolveEraYear(year) {{
        const y = Math.round(Number(year));
        if (!Number.isFinite(y)) return 2022;
        if (FERRARI_ERA_PRESETS[y]) return y;
        if (y < 2022) return 2022;
        if (y > 2026) return 2026;
        return 2022;
      }}

      _getShaperCurve(preset) {{
        const key = preset.year;
        if (this._shaperCurves.has(key)) return this._shaperCurves.get(key);
        const curve = new Float32Array(2048);
        const d = preset.shaperDrive;
        const a = preset.shaperAsymmetry;
        for (let i = 0; i < 2048; i++) {{
          const x = (i * 2) / 2048 - 1;
          curve[i] = Math.tanh(d * (x + a)) - Math.tanh(d * a);
        }}
        this._shaperCurves.set(key, curve);
        return curve;
      }}

      getEraLabel() {{
        return this.activePreset.eraLabel;
      }}

      setEraYear(year) {{
        const resolved = F1V6Synth.resolveEraYear(year);
        const p = FERRARI_ERA_PRESETS[resolved];
        this.activeEraYear = resolved;
        this.activePreset = p;
        if (!this.ctx || !this.running) return this.activeEraYear;

        const now = this.ctx.currentTime;
        const tau = 0.025;
        this.shaper.curve = this._getShaperCurve(p);
        this.eqBass.gain.setTargetAtTime(p.eq.bass, now, tau);
        this.eqGrunt.gain.setTargetAtTime(p.eq.grunt, now, tau);
        this.eqChest.gain.setTargetAtTime(p.eq.chest, now, tau);
        this.eqScoop.gain.setTargetAtTime(p.eq.scoop, now, tau);
        this.eqPresence.gain.setTargetAtTime(p.eq.presence, now, tau);
        this.exhaustLP.frequency.setTargetAtTime(p.exhaustLpInitHz, now, tau);
        this.airShelf.gain.setTargetAtTime(p.airShelf7500GainDb, now, tau);
        this.turboFilter.Q.setTargetAtTime(p.turboFilterQ, now, tau);
        this.o05.g.gain.setTargetAtTime(0.18 * p.orderMult.o05, now, tau);
        this.o10.g.gain.setTargetAtTime(0.16 * p.orderMult.o10, now, tau);
        this.o25.g.gain.setTargetAtTime(0.26 * p.orderMult.o25, now, tau);
        if (p.mgukResonanceGain <= 0) {{
          this.mgukResGain.gain.setTargetAtTime(0.0, now, 0.015);
        }}
        return this.activeEraYear;
      }}

      init() {{
        if (this.ctx) return;
        const p = this.activePreset;
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        const ctx = new AudioCtx();
        this.ctx = ctx;

        // Master compressor + output gain
        this.compressor = ctx.createDynamicsCompressor();
        this.compressor.threshold.value = -11;
        this.compressor.knee.value = 14;
        this.compressor.ratio.value = 6.5;
        this.compressor.attack.value = 0.002;
        this.compressor.release.value = 0.055;

        this.masterGain = ctx.createGain();
        this.masterGain.gain.value = 0.0001;
        this.masterGain.connect(this.compressor);
        this.compressor.connect(ctx.destination);

        // Asymmetric manifold saturation (stronger nonlinear bite for raw metallic grain)
        this.shaper = ctx.createWaveShaper();
        this.shaper.curve = this._getShaperCurve(p);
        this.shaper.oversample = "2x";

        // Per-year Ferrari Formant EQ Curve (2022 = exact 066/7 v4 baseline)
        this.eqBass = ctx.createBiquadFilter();
        this.eqBass.type = "lowshelf";
        this.eqBass.frequency.value = 135;
        this.eqBass.gain.value = p.eq.bass;

        this.eqGrunt = ctx.createBiquadFilter();
        this.eqGrunt.type = "peaking";
        this.eqGrunt.frequency.value = 265;
        this.eqGrunt.Q.value = 1.1;
        this.eqGrunt.gain.value = p.eq.grunt;

        this.eqChest = ctx.createBiquadFilter();
        this.eqChest.type = "peaking";
        this.eqChest.frequency.value = 410;
        this.eqChest.Q.value = 1.4;
        this.eqChest.gain.value = p.eq.chest;

        this.eqScoop = ctx.createBiquadFilter();
        this.eqScoop.type = "peaking";
        this.eqScoop.frequency.value = 1000;
        this.eqScoop.Q.value = 0.9;
        this.eqScoop.gain.value = p.eq.scoop;

        this.eqPresence = ctx.createBiquadFilter();
        this.eqPresence.type = "peaking";
        this.eqPresence.frequency.value = 2700;
        this.eqPresence.Q.value = 1.2;
        this.eqPresence.gain.value = p.eq.presence;

        this.exhaustLP = ctx.createBiquadFilter();
        this.exhaustLP.type = "lowpass";
        this.exhaustLP.frequency.value = p.exhaustLpInitHz;
        this.exhaustLP.Q.value = 0.85;

        // Ultra-high >7.5 kHz turbo-hiss air shelf (0.0 dB transparent unity on 2022–2025; -3.15 dB on 2026 no-MGU-H)
        this.airShelf = ctx.createBiquadFilter();
        this.airShelf.type = "highshelf";
        this.airShelf.frequency.value = 7500;
        this.airShelf.gain.value = p.airShelf7500GainDb;

        this.exhaustGain = ctx.createGain();
        this.exhaustGain.gain.value = 0.5;

        // AM flutter stage: real exhaust & MGU-K torque ripple modulates engine body continuously!
        this.amStage = ctx.createGain();
        this.amStage.gain.value = 0.82;

        // Short metallic exhaust tailpipe / carbon-tub comb resonator (2.4ms feedback bounce)
        this.pipeDelay = ctx.createDelay(0.02);
        this.pipeDelay.delayTime.value = 0.0024;
        this.pipeDamp = ctx.createBiquadFilter();
        this.pipeDamp.type = "lowpass";
        this.pipeDamp.frequency.value = 1750;
        this.pipeFb = ctx.createGain();
        this.pipeFb.gain.value = 0.26;
        this.pipeWet = ctx.createGain();
        this.pipeWet.gain.value = 0.24;

        this.preDrive = ctx.createGain();
        this.preDrive.gain.value = 0.78;

        const makeOrder = (type, gainVal, detuneCents) => {{
          const osc = ctx.createOscillator();
          osc.type = type;
          osc.detune.value = detuneCents;
          const g = ctx.createGain();
          g.gain.value = gainVal;
          osc.connect(g).connect(this.preDrive);
          return {{ osc, g }};
        }};

        this.o05 = makeOrder("sine",     0.18 * p.orderMult.o05,  0);
        this.o10 = makeOrder("triangle", 0.16 * p.orderMult.o10, -3);
        this.o15 = makeOrder("triangle", 0.62 * p.orderMult.o15,  6);
        this.o20 = makeOrder("triangle", 0.95 * p.orderMult.o20, -5);
        this.o25 = makeOrder("sine",     0.26 * p.orderMult.o25,  4);
        this.o30 = makeOrder("sawtooth", 0.58 * p.orderMult.o30,  2);
        this.o45 = makeOrder("triangle", 0.34 * p.orderMult.o45, -7);
        this.o90 = makeOrder("sine",     0.16 * p.orderMult.o90,  8);

        // Cross-order FM texture
        this.fm20 = ctx.createGain();
        this.fm20.gain.value = 18;
        this.o05.osc.connect(this.fm20).connect(this.o20.osc.frequency);

        this.fm30 = ctx.createGain();
        this.fm30.gain.value = 28;
        this.o15.osc.connect(this.fm30).connect(this.o30.osc.frequency);

        // Buffers: (1) pink/brown broadband noise, (2) sparse stochastic cylinder-cut crackle impulses
        const bufSize = ctx.sampleRate * 2;
        const noiseBuf = ctx.createBuffer(1, bufSize, ctx.sampleRate);
        const crackleBuf = ctx.createBuffer(1, bufSize, ctx.sampleRate);
        const out = noiseBuf.getChannelData(0);
        const crk = crackleBuf.getChannelData(0);
        let b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        for (let i = 0; i < bufSize; i++) {{
          const w = Math.random() * 2 - 1;
          b0 = 0.99765 * b0 + w * 0.099046;
          b1 = 0.96300 * b1 + w * 0.2965164;
          b2 = 0.57000 * b2 + w * 1.0526913;
          b3 = 0.992 * b3 + w * 0.05;
          out[i] = (b0 + b1 + b2 + b3 + w * 0.14) * 0.24;
          // Sparse micro-combustion pops & ragged exhaust crackles (~1.5% impulse density)
          const r = Math.random();
          crk[i] = r < 0.008 ? (Math.random() * 2 - 1) * 1.4 : (r < 0.03 ? (Math.random() * 2 - 1) * 0.35 : 0.0);
        }}

        // Imperfection 1: Cycle-to-cycle combustion micro-jitter (low-passed random noise -> osc frequencies!)
        this.jitterSrc = ctx.createBufferSource();
        this.jitterSrc.buffer = noiseBuf;
        this.jitterSrc.loop = true;
        this.jitterLP = ctx.createBiquadFilter();
        this.jitterLP.type = "lowpass";
        this.jitterLP.frequency.value = 48;
        this.jitterDepth20 = ctx.createGain();
        this.jitterDepth20.gain.value = 14;
        this.jitterDepth30 = ctx.createGain();
        this.jitterDepth30.gain.value = 24;
        this.jitterDepth45 = ctx.createGain();
        this.jitterDepth45.gain.value = 34;
        this.jitterSrc.connect(this.jitterLP);
        this.jitterLP.connect(this.jitterDepth20).connect(this.o20.osc.frequency);
        this.jitterLP.connect(this.jitterDepth30).connect(this.o30.osc.frequency);
        this.jitterLP.connect(this.jitterDepth45).connect(this.o45.osc.frequency);

        // Imperfection 2: MGU-K / Exhaust Flutter AM (sub-crank pulse + random flutter modulating amStage.gain!)
        this.flutterOsc = ctx.createOscillator();
        this.flutterOsc.type = "triangle";
        this.flutterOsc.frequency.value = 42;
        this.flutterGain = ctx.createGain();
        this.flutterGain.gain.value = 0.14;
        this.flutterOsc.connect(this.flutterGain).connect(this.amStage.gain);

        this.flutterNoiseGain = ctx.createGain();
        this.flutterNoiseGain.gain.value = 0.18;
        this.jitterLP.connect(this.flutterNoiseGain).connect(this.amStage.gain);

        // Imperfection 3: Off-throttle cylinder-cut crackle & wastegate chatter fed into manifold shaper
        this.crackleSrc = ctx.createBufferSource();
        this.crackleSrc.buffer = crackleBuf;
        this.crackleSrc.loop = true;
        this.crackleBP = ctx.createBiquadFilter();
        this.crackleBP.type = "bandpass";
        this.crackleBP.frequency.value = 950;
        this.crackleBP.Q.value = 0.9;
        this.crackleGain = ctx.createGain();
        this.crackleGain.gain.value = 0.18;
        this.crackleSrc.connect(this.crackleBP).connect(this.crackleGain).connect(this.preDrive);

        // Sub-chassis / exhaust bass rumble (63-155 Hz)
        this.chassisSrc = ctx.createBufferSource();
        this.chassisSrc.buffer = noiseBuf;
        this.chassisSrc.loop = true;
        this.chassisLP = ctx.createBiquadFilter();
        this.chassisLP.type = "lowpass";
        this.chassisLP.frequency.value = 155;
        this.chassisGain = ctx.createGain();
        this.chassisGain.gain.value = 0.44;
        this.chassisSrc.connect(this.chassisLP).connect(this.chassisGain).connect(this.masterGain);

        // Broadband exhaust combustion turbulence
        this.combSrc = ctx.createBufferSource();
        this.combSrc.buffer = noiseBuf;
        this.combSrc.loop = true;
        this.combBP = ctx.createBiquadFilter();
        this.combBP.type = "bandpass";
        this.combBP.frequency.value = 480;
        this.combBP.Q.value = 0.7;
        this.combGain = ctx.createGain();
        this.combGain.gain.value = 0.34;
        this.combSrc.connect(this.combBP).connect(this.combGain).connect(this.preDrive);

        // Wire main exhaust path + parallel 2.4ms metallic pipe comb resonator
        this.preDrive
          .connect(this.amStage)
          .connect(this.shaper)
          .connect(this.eqBass)
          .connect(this.eqGrunt)
          .connect(this.eqChest)
          .connect(this.eqScoop)
          .connect(this.eqPresence)
          .connect(this.exhaustLP)
          .connect(this.airShelf);

        // Dry path
        this.airShelf.connect(this.exhaustGain).connect(this.masterGain);
        // Resonant exhaust-pipe / carbon-tub comb path
        this.airShelf.connect(this.pipeDelay);
        this.pipeDelay.connect(this.pipeDamp);
        this.pipeDamp.connect(this.pipeFb).connect(this.pipeDelay);
        this.pipeDamp.connect(this.pipeWet).connect(this.exhaustGain);

        // Subtle MGU-H Turbo & MGU-K Electrical Whine (two subtle slightly detuned tones!)
        this.oscTurbo = ctx.createOscillator();
        this.oscTurbo.type = "sine";
        this.oscMguk = ctx.createOscillator();
        this.oscMguk.type = "triangle";
        this.turboFilter = ctx.createBiquadFilter();
        this.turboFilter.type = "bandpass";
        this.turboFilter.frequency.value = 2600;
        this.turboFilter.Q.value = p.turboFilterQ;
        this.turboGain = ctx.createGain();
        this.turboGain.gain.value = 0.0;
        this.oscTurbo.connect(this.turboFilter);
        this.oscMguk.connect(this.turboFilter);
        this.turboFilter.connect(this.turboGain).connect(this.masterGain);

        // 2026 350 kW MGU-K narrowband tonal resonators (2.28 kHz & 3.82 kHz; strictly 0.0 gain for 2022–2025)
        this.oscMgukRes1 = ctx.createOscillator();
        this.oscMgukRes1.type = "sine";
        this.oscMgukRes1.frequency.value = p.mgukResFreqsHz[0];
        this.oscMgukRes2 = ctx.createOscillator();
        this.oscMgukRes2.type = "sine";
        this.oscMgukRes2.frequency.value = p.mgukResFreqsHz[1];
        this.mgukResMix1 = ctx.createGain();
        this.mgukResMix1.gain.value = 0.55;
        this.mgukResMix2 = ctx.createGain();
        this.mgukResMix2.gain.value = 0.45;
        this.mgukResGain = ctx.createGain();
        this.mgukResGain.gain.value = 0.0;
        this.oscMgukRes1.connect(this.mgukResMix1).connect(this.mgukResGain);
        this.oscMgukRes2.connect(this.mgukResMix2).connect(this.mgukResGain);
        this.mgukResGain.connect(this.masterGain);

        // Cockpit aero wind rush ∝ v²
        this.windSrc = ctx.createBufferSource();
        this.windSrc.buffer = noiseBuf;
        this.windSrc.loop = true;
        this.windBP = ctx.createBiquadFilter();
        this.windBP.type = "bandpass";
        this.windBP.frequency.value = 950;
        this.windBP.Q.value = 0.6;
        this.windGain = ctx.createGain();
        this.windGain.gain.value = 0.0;
        this.windSrc.connect(this.windBP).connect(this.windGain).connect(this.masterGain);

        const now = ctx.currentTime;
        [this.o05, this.o10, this.o15, this.o20, this.o25, this.o30, this.o45, this.o90].forEach((o) => o.osc.start(now));
        this.flutterOsc.start(now);
        this.oscTurbo.start(now);
        this.oscMguk.start(now);
        this.oscMgukRes1.start(now);
        this.oscMgukRes2.start(now);
        this.jitterSrc.start(now);
        this.crackleSrc.start(now);
        this.chassisSrc.start(now);
        this.combSrc.start(now);
        this.windSrc.start(now);
        this.running = true;
      }}

      triggerUpshift() {{
        if (!this.ctx) return;
        const p = this.activePreset;
        const popSec = p.upshiftPopMs / 1000.0;
        const now = this.ctx.currentTime;
        this.upshiftPopUntil = now + popSec;
        this.exhaustGain.gain.cancelScheduledValues(now);
        this.exhaustGain.gain.setValueAtTime(p.mix.exhaust * 0.42, now);
        this.exhaustGain.gain.linearRampToValueAtTime(p.mix.exhaust * 0.80, now + popSec);
      }}

      triggerDownshifts(count) {{
        if (!this.ctx) return;
        const p = this.activePreset;
        const spacingSec = p.blipSpacingMs / 1000.0;
        const durSec = p.blipDurMs / 1000.0;
        const now = this.ctx.currentTime;
        const n = Math.max(1, Math.min(2, count));
        for (let k = 0; k < n; k++) {{
          this.blipQueue.push({{ start: now + k * spacingSec, dur: durSec }});
        }}
      }}

      update(sample, isActive, rate, isGearStep) {{
        if (!this.ctx || !this.running) return;
        const p = this.activePreset;
        const pm = p.mix;
        const now = this.ctx.currentTime;
        if (this.ctx.state === "suspended" && isActive) {{
          this.ctx.resume().catch(() => {{}});
        }}

        const targetMaster = isActive && audioEnabled ? pm.master * 0.62 : 0.0001;
        this.masterGain.gain.setTargetAtTime(targetMaster, now, 0.02);
        if (!isActive || !audioEnabled) return;

        const atk = p.blipAttackFrac;
        this.blipQueue = this.blipQueue.filter((b) => now < b.start + b.dur);
        let blipEnv = 0.0;
        for (const b of this.blipQueue) {{
          if (now >= b.start && now <= b.start + b.dur) {{
            const u = (now - b.start) / b.dur;
            const env = u < atk
              ? Math.sin((u / atk) * (Math.PI / 2))
              : Math.cos(((u - atk) / (1.0 - atk)) * (Math.PI / 2));
            blipEnv = Math.max(blipEnv, env * env);
          }}
        }}
        const blipTransient = blipEnv * p.blipPunchGain;

        const rpm = Math.max(4800, Math.min(p.rpmMaxClamp, sample.rpm || 7500));
        const pitchScale = rate < 0.99 ? 0.72 + 0.28 * rate : 1.0;
        const blipPitch = 1.0 + p.blipPitchBump * blipEnv;
        const fc = (rpm / 60.0) * pitchScale * blipPitch;

        const tau = isGearStep ? (sample.brk ? 0.014 : 0.005) : 0.012;
        this.o05.osc.frequency.setTargetAtTime(fc * 0.5, now, tau);
        this.o10.osc.frequency.setTargetAtTime(fc * 1.0, now, tau);
        this.o15.osc.frequency.setTargetAtTime(fc * 1.5, now, tau);
        this.o20.osc.frequency.setTargetAtTime(fc * 2.0, now, tau);
        this.o25.osc.frequency.setTargetAtTime(fc * 2.5, now, tau);
        this.o30.osc.frequency.setTargetAtTime(fc * 3.0, now, tau);
        this.o45.osc.frequency.setTargetAtTime(fc * 4.5, now, tau);
        this.o90.osc.frequency.setTargetAtTime(fc * 9.0, now, tau);

        const thr = Math.max(0, Math.min(1, sample.thr / 100.0));
        const effThr = Math.max(thr, 0.55 * blipEnv);
        const overrunBlend = Math.max(0, Math.min(1, (0.20 - effThr) / 0.20));
        const gAmt = pm.grit;

        // Smooth morph between measured Full-Throttle & Braking-Overrun FFT order ratios
        const om = p.orderMult;
        const brkHarvest = sample.brk ? 1.0 : overrunBlend * 0.7;
        const subBoost = p.brakingSubHarmonicDb > 0
          ? 1.0 + (Math.pow(10, p.brakingSubHarmonicDb / 20) - 1.0) * brkHarvest
          : 1.0;

        const g05 = 0.18 * om.o05 * subBoost;
        const g10 = 0.16 * om.o10;
        const g15 = (0.62 + 0.16 * overrunBlend) * om.o15 * subBoost;
        const g20 = (0.95 + 0.33 * overrunBlend) * om.o20;
        const g25 = 0.26 * om.o25;
        const g30 = ((0.42 + 0.26 * effThr) * (1 - 0.58 * overrunBlend) + 0.14 * blipTransient) * om.o30;
        const g45 = ((0.18 + 0.22 * effThr) * (1 - 0.55 * overrunBlend) + 0.10 * blipTransient) * om.o45;
        const g90 = ((0.08 + 0.12 * effThr) * (1 - 0.60 * overrunBlend)) * om.o90;

        this.o05.g.gain.setTargetAtTime(g05, now, 0.018);
        this.o10.g.gain.setTargetAtTime(g10, now, 0.018);
        this.o15.g.gain.setTargetAtTime(g15, now, 0.018);
        this.o20.g.gain.setTargetAtTime(g20, now, 0.018);
        this.o25.g.gain.setTargetAtTime(g25, now, 0.018);
        this.o30.g.gain.setTargetAtTime(g30, now, 0.016);
        this.o45.g.gain.setTargetAtTime(g45, now, 0.016);
        this.o90.g.gain.setTargetAtTime(g90, now, 0.020);

        // Scale the 4 mechanical imperfection layers dynamically with RPM, load & MGU-K harvest!
        // 1) Combustion micro-jitter intensifies at lower RPM corner exits & under braking overrun
        const lowRpmGrit = rpm < 9800 ? 1.35 : 0.95;
        this.jitterDepth20.gain.setTargetAtTime(gAmt * 15 * lowRpmGrit, now, 0.03);
        this.jitterDepth30.gain.setTargetAtTime(gAmt * 26 * lowRpmGrit, now, 0.03);
        this.jitterDepth45.gain.setTargetAtTime(gAmt * 38 * lowRpmGrit, now, 0.03);

        // 2) Sub-crank exhaust / MGU-K harvest flutter (~0.33x crank = ragged cylinder-cut & harvest ripple!)
        this.flutterOsc.frequency.setTargetAtTime(Math.max(22, fc * 0.33), now, 0.02);
        this.flutterGain.gain.setTargetAtTime(gAmt * (0.11 + 0.17 * overrunBlend + 0.06 * (1 - thr)), now, 0.02);
        this.flutterNoiseGain.gain.setTargetAtTime(gAmt * (0.14 + 0.16 * overrunBlend), now, 0.02);

        // 3) Exhaust crackle / cylinder-cut pops peak on off-throttle overrun, braking & rev-match blips!
        this.crackleBP.frequency.setTargetAtTime(750 + fc * 3.5, now, 0.02);
        const crackleLvl = gAmt * (0.09 + 0.28 * overrunBlend + 0.22 * blipTransient + 0.07 * (sample.brk ? 1 : 0));
        this.crackleGain.gain.setTargetAtTime(crackleLvl, now, 0.016);

        // 4) Metallic tailpipe/carbon-tub comb resonance
        this.pipeWet.gain.setTargetAtTime(gAmt * 0.28, now, 0.03);
        this.pipeFb.gain.setTargetAtTime(0.14 + gAmt * 0.18, now, 0.03);

        const lpBase = p.exhaustLpMaxHz - 2400;
        const lpFreq = lpBase + Math.pow(effThr, 0.7) * 2400 + 600 * blipTransient;
        this.exhaustLP.frequency.setTargetAtTime(lpFreq, now, 0.018);

        this.combBP.frequency.setTargetAtTime(340 + fc * 2.4, now, 0.02);
        this.combGain.gain.setTargetAtTime((0.22 + 0.16 * effThr + 0.14 * blipTransient + 0.10 * overrunBlend) * (0.5 + 0.65 * gAmt), now, 0.018);

        if (now >= this.upshiftPopUntil) {{
          const loadGain = 0.52 + 0.34 * Math.pow(effThr, 0.7) + 0.16 * blipTransient;
          this.exhaustGain.gain.setTargetAtTime(pm.exhaust * loadGain * 0.78, now, 0.016);
        }}

        const vNorm = Math.max(0, Math.min(1.1, sample.spd / 320.0));
        this.chassisGain.gain.setTargetAtTime(pm.exhaust * (0.26 + 0.34 * vNorm + 0.14 * thr), now, 0.03);

        // Subtle MGU-H turbo + MGU-K harvest/deploy electrical whine (shifts character under braking harvest!)
        const turboFreq = (p.turboFreqBaseHz + (rpm / 12500) * p.turboFreqSpanHz) * pitchScale;
        const mgukFreq = (p.mgukFreqBaseHz + (rpm / 12500) * p.mgukFreqSpanHz + (sample.brk ? p.mgukBrkOffsetHz : 0)) * pitchScale;
        this.oscTurbo.frequency.setTargetAtTime(turboFreq, now, 0.03);
        this.oscMguk.frequency.setTargetAtTime(mgukFreq, now, 0.025);
        this.turboFilter.frequency.setTargetAtTime(sample.brk ? mgukFreq : turboFreq, now, 0.03);
        const elecLvl = pm.wind * 0.45 * p.elecLevelScale * (0.04 + 0.09 * thr + 0.08 * overrunBlend);
        this.turboGain.gain.setTargetAtTime(elecLvl, now, 0.03);

        // 2026 narrowband tonal MGU-K emphasis around 2.28 kHz & 3.82 kHz (strictly 0.0 for 2022–2025)
        if (p.mgukResonanceGain > 0) {{
          const resScale = (0.84 + 0.16 * (rpm / 12000)) * pitchScale;
          this.oscMgukRes1.frequency.setTargetAtTime(p.mgukResFreqsHz[0] * resScale, now, 0.025);
          this.oscMgukRes2.frequency.setTargetAtTime(p.mgukResFreqsHz[1] * resScale, now, 0.025);
          const resDrive = 0.25 + 0.75 * Math.max(thr, sample.brk ? 1.0 : overrunBlend);
          this.mgukResGain.gain.setTargetAtTime(p.mgukResonanceGain * resDrive, now, 0.025);
        }} else {{
          this.mgukResGain.gain.setTargetAtTime(0.0, now, 0.025);
        }}

        // Cockpit aero wind rush ∝ v²
        this.windBP.frequency.setTargetAtTime(550 + vNorm * 1350, now, 0.04);
        this.windGain.gain.setTargetAtTime(pm.wind * (vNorm * vNorm) * 0.34, now, 0.04);
      }}
    }}

    const synth = new F1V6Synth();

    // =========================================================================
    // TELEMETRY INTERPOLATION (GEAR-LOCKED RPM FOR INSTANT CRISP SHIFTS!)
    // =========================================================================
    const svgNS = "http://www.w3.org/2000/svg";
    function el(tag, attrs, parent) {{
      const n = document.createElementNS(svgNS, tag);
      for (const [k, v] of Object.entries(attrs || {{}})) n.setAttribute(k, String(v));
      if (parent) parent.appendChild(n);
      return n;
    }}

    function sampleAt(t) {{
      const tc = Math.max(0, Math.min(LAP_DUR, t));
      let lo = 0, hi = samples.length - 1;
      while (lo < hi - 1) {{
        const mid = (lo + hi) >> 1;
        if (samples[mid].t <= tc) lo = mid; else hi = mid;
      }}
      const a = samples[lo], b = samples[hi];
      const span = Math.max(b.t - a.t, 1e-4);
      const f = Math.max(0, Math.min(1, (tc - a.t) / span));
      const spd = a.spd + (b.spd - a.spd) * f;
      const gear = f < 0.5 ? a.gear : b.gear;

      // Key physics fix: when gear changes between sample a and b, do NOT linearly smear RPM across 270ms!
      // Instead derive crisp gear-locked RPM directly from continuous Speed * Ferrari gear ratio!
      let rpm;
      const ratio = GEAR_RATIOS[String(gear)];
      if (ratio && spd > 35) {{
        const physRpmMax = (synth && synth.activePreset && synth.activePreset.physRpmMax) || 12650;
        const physRpm = Math.max(5000, Math.min(physRpmMax, spd * ratio));
        if (a.gear === b.gear) {{
          // Blend smoothly with raw RPM within the same gear (keeps subtle wheelspin/slip nuance)
          const interpRpm = a.rpm + (b.rpm - a.rpm) * f;
          rpm = 0.65 * physRpm + 0.35 * interpRpm;
        }} else {{
          // Exact instantaneous step-change at gear shift!
          rpm = physRpm;
        }}
      }} else {{
        rpm = a.rpm + (b.rpm - a.rpm) * f;
      }}

      const ax = a.ax + (b.ax - a.ax) * f;
      const ay = (a.ay || 0) + ((b.ay || 0) - (a.ay || 0)) * f;
      const gmag = Math.hypot(ax, ay);
      const gdeg = (Math.atan2(ay, ax) * (180 / Math.PI) + 360) % 360;

      return {{
        idx: lo,
        t: tc,
        d: a.d + (b.d - a.d) * f,
        spd,
        thr: a.thr + (b.thr - a.thr) * f,
        brk: f < 0.5 ? a.brk : b.brk,
        drs: f < 0.5 ? (a.drs || 0) : (b.drs || 0),
        gear,
        rpm,
        ax,
        ay,
        gmag,
        gdeg,
        x: a.x + (b.x - a.x) * f,
        y: a.y + (b.y - a.y) * f,
      }};
    }}

    function fmtClock(sec) {{
      const s = Math.max(0, sec);
      const m = Math.floor(s / 60);
      const rem = (s - m * 60).toFixed(2).padStart(5, "0");
      return `${{m}}:${{rem}}`;
    }}

    // Build 15 steering-wheel RPM LEDs (coordinated 3-zone shift colors)
    const ledsWrap = document.getElementById("rpm-leds");
    const ledEls = [];
    for (let i = 0; i < 15; i++) {{
      const d = document.createElement("div");
      d.className = "led";
      ledsWrap.appendChild(d);
      ledEls.push(d);
    }}

    // Shift-coordinated RPM color: exact match to 5 Green -> 5 Red -> 5 Blue shift LEDs
    function shiftColorForRpm(rpm) {{
      if (rpm >= 11233) return "#2997ff"; // Blue shift zone (LEDs 11-15)
      if (rpm >= 10367) return "#ff453a"; // Red rev zone (LEDs 6-10)
      return "#30d158";                   // Green power band (LEDs 1-5)
    }}

    // Build bare 1-8 Sequential Gear Ladder
    const gearLadderWrap = document.getElementById("gear-ladder");
    const gearCells = [];
    for (let g = 1; g <= 8; g++) {{
      const cell = document.createElement("div");
      cell.className = "gear-cell tabular";
      cell.textContent = String(g);
      gearLadderWrap.appendChild(cell);
      gearCells.push(cell);
    }}

    // Build Circular 240° Throttle & Brake Gauge Geometry (promoted to hero outer arc)
    const GAUGE_CX = 174, GAUGE_CY = 134;
    const GAUGE_R_PED = 108;
    function polarToXY(cx, cy, r, deg) {{
      const rad = (deg * Math.PI) / 180;
      return {{ x: cx + r * Math.cos(rad), y: cy + r * Math.sin(rad) }};
    }}
    function describeArc(cx, cy, r, startDeg, endDeg, sweepFlag) {{
      const s = polarToXY(cx, cy, r, startDeg);
      const e = polarToXY(cx, cy, r, endDeg);
      const span = Math.abs(endDeg - startDeg);
      const largeArc = span > 180 ? 1 : 0;
      return `M ${{s.x.toFixed(2)}} ${{s.y.toFixed(2)}} A ${{r}} ${{r}} 0 ${{largeArc}} ${{sweepFlag}} ${{e.x.toFixed(2)}} ${{e.y.toFixed(2)}}`;
    }}

    const thrArcD = describeArc(GAUGE_CX, GAUGE_CY, GAUGE_R_PED, 150, 263, 1);
    const pedArcLen = GAUGE_R_PED * ((113 * Math.PI) / 180);
    const gaugeThrBg = document.getElementById("gauge-thr-bg");
    const gaugeThrFill = document.getElementById("gauge-thr-fill");
    gaugeThrBg.setAttribute("d", thrArcD);
    gaugeThrFill.setAttribute("d", thrArcD);
    gaugeThrFill.setAttribute("stroke-dasharray", pedArcLen.toFixed(2));
    gaugeThrFill.setAttribute("stroke-dashoffset", pedArcLen.toFixed(2));

    const brkArcD = describeArc(GAUGE_CX, GAUGE_CY, GAUGE_R_PED, 390, 277, 0);
    const gaugeBrkBg = document.getElementById("gauge-brk-bg");
    const gaugeBrkFill = document.getElementById("gauge-brk-fill");
    gaugeBrkBg.setAttribute("d", brkArcD);
    gaugeBrkFill.setAttribute("d", brkArcD);
    gaugeBrkFill.setAttribute("stroke-dasharray", pedArcLen.toFixed(2));
    gaugeBrkFill.setAttribute("stroke-dashoffset", pedArcLen.toFixed(2));

    // 2-D 360° Driver Reaction G-Force Radar Geometry + Fixed Catalog-Wide Global G Scale
    // Inertial felt-force frame: longFelt = -ax (UP = Braking/thrown forward), latFelt = -ay (LEFT = thrown left in right turn)
    const DEFAULT_GLOBAL_G_LIMIT = {g_lim_num:.1f};
    let GLOBAL_G_LIMIT = DEFAULT_GLOBAL_G_LIMIT;
    let G_LIMIT = GLOBAL_G_LIMIT;
    const GR_CX = 204, GR_CY = 134, GR_R = 120;
    const fmtGScale = (v) => (Number.isInteger(v) ? String(v) : v.toFixed(1));
    const gToRadar = (axVal, ayVal) => {{
      const longFelt = -axVal;
      const latFelt = -ayVal;
      const mag = Math.hypot(longFelt, latFelt);
      const sc = mag > G_LIMIT ? G_LIMIT / mag : 1.0;
      return {{
        cx: GR_CX + ((latFelt * sc) / G_LIMIT) * GR_R,
        cy: GR_CY - ((longFelt * sc) / G_LIMIT) * GR_R,
      }};
    }};
    const gHeatImg = document.getElementById("g-heatmap-img");
    const gHeatImgB = document.getElementById("g-heatmap-img-b");
    const gRadarRingsEl = document.getElementById("g-radar-rings");
    const gVertLblTopEl = document.getElementById("g-vert-lbl-top");
    const gVertLblBotEl = document.getElementById("g-vert-lbl-bot");
    const gHorizLblLEl = document.getElementById("g-horiz-lbl-l");
    const gHorizLblREl = document.getElementById("g-horiz-lbl-r");
    const gEnvGroup = document.getElementById("g-envelope");
    const gModePills = document.getElementById("g-mode-pills");
    const gVecLineB = document.getElementById("g-vec-line-b");
    const gVecDotB = document.getElementById("g-vec-dot-b");
    const lblDriverEl = document.getElementById("lbl-driver");

    function updateDynamicGScale(metaA, metaB, hasGhost) {{
      const metaMaxG = Math.max(
        Number(metaA && metaA.gLimit) || 0,
        hasGhost && metaB ? (Number(metaB.gLimit) || 0) : 0
      );
      G_LIMIT = Math.max(GLOBAL_G_LIMIT, metaMaxG);
      const gStr = fmtGScale(G_LIMIT);
      if (gVertLblTopEl) gVertLblTopEl.textContent = gStr;
      if (gVertLblBotEl) gVertLblBotEl.textContent = gStr;
      if (gHorizLblLEl) gHorizLblLEl.textContent = `${{gStr}} L`;
      if (gHorizLblREl) gHorizLblREl.textContent = `${{gStr}} R`;

      const scaleHeatmapEl = (imgEl, lapMeta) => {{
        if (!imgEl || !lapMeta) return;
        const imgLim = Number(lapMeta.gLimit) || 6.0;
        const rImg = GR_R * (imgLim / G_LIMIT);
        imgEl.setAttribute("x", (GR_CX - rImg).toFixed(1));
        imgEl.setAttribute("y", (GR_CY - rImg).toFixed(1));
        imgEl.setAttribute("width", (2 * rImg).toFixed(1));
        imgEl.setAttribute("height", (2 * rImg).toFixed(1));
      }};
      scaleHeatmapEl(gHeatImg, metaA);
      if (hasGhost && metaB) scaleHeatmapEl(gHeatImgB, metaB);

      if (gRadarRingsEl) {{
        gRadarRingsEl.innerHTML = "";
        let lastEven = 0;
        for (let gTick = 2; gTick <= G_LIMIT - 0.35; gTick += 2) {{
          const r = GR_R * (gTick / G_LIMIT);
          el("circle", {{
            cx: GR_CX,
            cy: GR_CY,
            r: r.toFixed(1),
            fill: "none",
            stroke: "rgba(255,255,255,0.12)",
            "stroke-width": 1,
            "stroke-dasharray": "2 3",
          }}, gRadarRingsEl);
          el("text", {{
            x: GR_CX + 4,
            y: (GR_CY - r + 10).toFixed(1),
            fill: "rgba(255,255,255,0.38)",
            "font-size": 8,
            "font-weight": 700,
          }}, gRadarRingsEl).textContent = `${{gTick}}g`;
          lastEven = gTick;
        }}
        if (G_LIMIT - lastEven >= 0.7) {{
          el("text", {{
            x: GR_CX + 4,
            y: (GR_CY - GR_R + 11).toFixed(1),
            fill: "rgba(255,255,255,0.44)",
            "font-size": 8,
            "font-weight": 700,
          }}, gRadarRingsEl).textContent = `${{gStr}}g`;
        }}
      }}
    }}

    // Stage, Sector & Trace Containers
    const stageSvg = document.getElementById("stage-map");
    const mapStageEl = document.querySelector(".map-stage");
    const mapTooltip = document.getElementById("map-tooltip");
    const sectorRow = document.getElementById("sector-row");
    const traceSvg = document.getElementById("trace-stack");
    const tracesSectionEl = document.querySelector(".traces-section");
    const traceTooltip = document.getElementById("trace-tooltip");
    const selectorCardEl = document.querySelector(".selector-card");
    const brandSourceEl = document.getElementById("brand-source");
    const btnYoutubeEl = document.getElementById("yt-pole-link");
    const selLeadBarEl = document.getElementById("sel-lead-bar");
    const selTyreRingEl = document.getElementById("sel-tyre-ring");
    const stageEyebrowEl = document.getElementById("stage-eyebrow");
    const stageHeadingEl = document.getElementById("stage-heading");
    const lapClockRefEl = document.getElementById("lap-clock-ref");
    const lapDistTotalEl = document.getElementById("lap-dist-total");
    const btnCompareEl = document.getElementById("btn-compare");
    const compareDrawerEl = document.getElementById("compare-drawer");
    const selGhostEl = document.getElementById("sel-ghost");
    const ghostLeadBarEl = document.getElementById("ghost-lead-bar");
    const ghostLapDiffEl = document.getElementById("ghost-lap-diff");
    const ghostDeltaPillEl = document.getElementById("ghost-delta-pill");
    const ghostLegendItemEl = document.getElementById("ghost-legend-item");
    const ghostLegendSwatchEl = document.getElementById("ghost-legend-swatch");
    const ghostLegendLblEl = document.getElementById("ghost-legend-lbl");

    const speedColor = (s) => s < 130 ? "#ff453a" : s <= 210 ? "#ffb340" : s <= 275 ? "#30d158" : "#2997ff";
    const FIA_HEX = {{ green: "#30d158", purple: "#bf5af2", yellow: "#ffd60a" }};
    const TYRE_STYLE = {{
      SOFT: {{ letter: "S", color: "#ff453a" }},
      MEDIUM: {{ letter: "M", color: "#ffd60a" }},
      HARD: {{ letter: "H", color: "#f5f5f7" }},
      INTERMEDIATE: {{ letter: "I", color: "#30d158" }},
      WET: {{ letter: "W", color: "#2997ff" }},
    }};
    const fmtDelta = (d) => `${{d > 0 ? "+" : ""}}${{d.toFixed(3)}}`;

    let trailPath, carPulse, carGlow, carCore;
    let ghostTrailPath = null, ghostGlow = null, ghostCore = null;
    let cornerNodes = {{}}, sectorNodes = {{}}, secEls = {{}};
    let playheadLine, hoverLine, phDotSpd, phDotSpdGhost = null, phDotThr, phDotGmag, phDotDelta = null;

    // Head-to-Head Ghost Comparison State (collapsed by default -> 100% identical Solo UX)
    let compareEnabled = false;
    let GHOST_DATA = null;
    let ghostColor = "#64d2ff";
    let ghostHeatMode = "both"; // "a" | "both" | "b"
    let ghostAligned = [];      // aligned to Driver A samples: {{ t, dt, spdB }}
    let DELTA_MAX = 0.5;

    const TW = 960, TP = {{ l: 80, r: 14 }};
    let SPD_MAX = 340;
    const tx = (t) => TP.l + (t / Math.max(LAP_DUR, 1)) * (TW - TP.l - TP.r);
    const sy = (v) => 76 - (Math.max(0, Math.min(SPD_MAX, v)) / SPD_MAX) * 60;
    const py = (v) => 132 - (Math.max(0, Math.min(100, v)) / 100) * 40;
    const gy = (v) => 204 - (Math.max(0, Math.min(G_LIMIT, v)) / G_LIMIT) * 56; // 148 (5.5g) .. 204 (0g)
    // Delta panel (only rendered when Compare is ON): y=225 (+DELTA_MAX slower) .. 247 (0.00s) .. 269 (-DELTA_MAX faster)
    const dy = (dtVal) => 247 - (Math.max(-DELTA_MAX, Math.min(DELTA_MAX, dtVal)) / DELTA_MAX) * 22;

    function resolveGhostColor(metaA, metaB) {{
      const colA = (metaA.teamColor || "#e8002d").toLowerCase();
      const colB = (metaB.teamColor || "#3671c6").toLowerCase();
      if (colA === colB) return "#64d2ff"; // Distinct cyan when comparing teammates (e.g. LEC vs SAI)
      return colB;
    }}

    function sampleGhostAtTime(t) {{
      if (!GHOST_DATA || !GHOST_DATA.samples || !GHOST_DATA.samples.length) return null;
      const gs = GHOST_DATA.samples;
      const durB = Number(GHOST_DATA.meta.lapDurationSec) || gs[gs.length - 1].t;
      const tc = Math.max(0, Math.min(durB, t));
      let lo = 0, hi = gs.length - 1;
      while (lo < hi - 1) {{
        const mid = (lo + hi) >> 1;
        if (gs[mid].t <= tc) lo = mid; else hi = mid;
      }}
      const a = gs[lo], b = gs[hi];
      const f = Math.max(0, Math.min(1, (tc - a.t) / Math.max(b.t - a.t, 1e-4)));
      return {{
        idx: lo,
        t: tc,
        x: a.x + (b.x - a.x) * f,
        y: a.y + (b.y - a.y) * f,
        spd: a.spd + (b.spd - a.spd) * f,
        ax: a.ax + (b.ax - a.ax) * f,
        ay: (a.ay || 0) + ((b.ay || 0) - (a.ay || 0)) * f,
      }};
    }}

    function computeGhostAlignment() {{
      ghostAligned = [];
      DELTA_MAX = 0.5;
      if (!compareEnabled || !GHOST_DATA || !GHOST_DATA.samples || !GHOST_DATA.samples.length || !samples.length) {{
        return;
      }}
      const gs = GHOST_DATA.samples;
      const distAtTime = (arr, tTarget) => {{
        let lo = 0, hi = arr.length - 1;
        while (lo < hi - 1) {{
          const mid = (lo + hi) >> 1;
          if (arr[mid].t <= tTarget) lo = mid; else hi = mid;
        }}
        const a = arr[lo], b = arr[hi];
        const f = Math.max(0, Math.min(1, (tTarget - a.t) / Math.max(b.t - a.t, 1e-4)));
        return (a.d || 0) + ((b.d || 0) - (a.d || 0)) * f;
      }};

      // Normalize distance mapping piecewise at exact FIA timing lines (S/F -> S1 -> S2 -> S/F)
      // when both laps have valid strictly-increasing sector distances, falling back smoothly to [0, 1] normalized lap distance.
      const d0A = Number(samples[0].d || 0);
      const dEndA = Number(samples[samples.length - 1].d || 1);
      const d0B = Number(gs[0].d || 0);
      const dEndB = Number(gs[gs.length - 1].d || 1);
      let anchorsA = [d0A];
      let anchorsB = [d0B];
      const secA = (DATA.sectors || []).filter((s) => s.num === 1 || s.num === 2).sort((x, y) => x.num - y.num);
      const secB = (GHOST_DATA.sectors || []).filter((s) => s.num === 1 || s.num === 2).sort((x, y) => x.num - y.num);
      if (secA.length === 2 && secB.length === 2) {{
        const aS1 = distAtTime(samples, secA[0].tEnd);
        const aS2 = distAtTime(samples, secA[1].tEnd);
        const bS1 = distAtTime(gs, secB[0].tEnd);
        const bS2 = distAtTime(gs, secB[1].tEnd);
        if (aS1 > d0A + 50 && aS2 > aS1 + 50 && dEndA > aS2 + 50 && bS1 > d0B + 50 && bS2 > bS1 + 50 && dEndB > bS2 + 50) {{
          anchorsA.push(aS1, aS2);
          anchorsB.push(bS1, bS2);
        }}
      }}
      anchorsA.push(dEndA);
      anchorsB.push(dEndB);

      const mapDistAToB = (dA) => {{
        for (let k = 0; k < anchorsA.length - 1; k++) {{
          const a0 = anchorsA[k], a1 = anchorsA[k + 1];
          if (dA <= a1 || k === anchorsA.length - 2) {{
            const frac = Math.max(0, Math.min(1, (dA - a0) / Math.max(a1 - a0, 1e-3)));
            return anchorsB[k] + frac * (anchorsB[k + 1] - anchorsB[k]);
          }}
        }}
        return anchorsB[anchorsB.length - 1];
      }};

      const lookupGhostAtDist = (targetDB) => {{
        const clamped = Math.max(d0B, Math.min(dEndB, targetDB));
        let lo = 0, hi = gs.length - 1;
        while (lo < hi - 1) {{
          const mid = (lo + hi) >> 1;
          if ((gs[mid].d || 0) <= clamped) lo = mid; else hi = mid;
        }}
        const g0 = gs[lo], g1 = gs[hi];
        const spanD = Math.max((g1.d || 0) - (g0.d || 0), 1e-4);
        const f = Math.max(0, Math.min(1, (clamped - (g0.d || 0)) / spanD));
        return {{
          tB: g0.t + (g1.t - g0.t) * f,
          spdB: g0.spd + (g1.spd - g0.spd) * f,
        }};
      }};

      let maxAbs = 0.25;
      for (let i = 0; i < samples.length; i++) {{
        const sA = samples[i];
        const targetDB = mapDistAToB(sA.d || 0);
        const {{ tB, spdB }} = lookupGhostAtDist(targetDB);
        const dt = sA.t - tB; // negative = Driver A is faster / ahead!
        if (Math.abs(dt) > maxAbs) maxAbs = Math.abs(dt);
        ghostAligned.push({{ t: sA.t, dt, spdB }});
      }}
      DELTA_MAX = Math.min(5.0, Math.max(0.25, Math.ceil(maxAbs * 4) / 4));
    }}

    function deltaAtTime(t) {{
      if (!ghostAligned.length) return null;
      let lo = 0, hi = ghostAligned.length - 1;
      while (lo < hi - 1) {{
        const mid = (lo + hi) >> 1;
        if (ghostAligned[mid].t <= t) lo = mid; else hi = mid;
      }}
      const a = ghostAligned[lo], b = ghostAligned[hi];
      const f = Math.max(0, Math.min(1, (t - a.t) / Math.max(b.t - a.t, 1e-4)));
      return {{
        dt: a.dt + (b.dt - a.dt) * f,
        spdB: a.spdB + (b.spdB - a.spdB) * f,
      }};
    }}

    function applyGhostHeatmapMode() {{
      const hasGhost = Boolean(compareEnabled && GHOST_DATA && GHOST_DATA.meta && GHOST_DATA.meta.gHeatmapUri);
      if (gModePills) gModePills.classList.toggle("show", hasGhost);
      if (!hasGhost) {{
        if (gHeatImg) gHeatImg.setAttribute("opacity", "0.84");
        if (gHeatImgB) gHeatImgB.setAttribute("opacity", "0");
        if (gVecLineB) gVecLineB.setAttribute("opacity", "0");
        if (gVecDotB) gVecDotB.setAttribute("opacity", "0");
        return;
      }}
      if (gHeatImgB) gHeatImgB.setAttribute("href", GHOST_DATA.meta.gHeatmapUri);
      if (ghostHeatMode === "a") {{
        if (gHeatImg) gHeatImg.setAttribute("opacity", "0.84");
        if (gHeatImgB) gHeatImgB.setAttribute("opacity", "0");
        if (gVecLineB) gVecLineB.setAttribute("opacity", "0");
        if (gVecDotB) gVecDotB.setAttribute("opacity", "0");
      }} else if (ghostHeatMode === "b") {{
        if (gHeatImg) gHeatImg.setAttribute("opacity", "0");
        if (gHeatImgB) {{ gHeatImgB.setAttribute("opacity", "0.86"); gHeatImgB.style.filter = "none"; }}
        if (gVecLineB) {{ gVecLineB.setAttribute("opacity", "0.9"); gVecLineB.setAttribute("stroke", ghostColor); }}
        if (gVecDotB) {{ gVecDotB.setAttribute("opacity", "1"); gVecDotB.setAttribute("stroke", ghostColor); }}
      }} else {{
        if (gHeatImg) gHeatImg.setAttribute("opacity", "0.68");
        if (gHeatImgB) {{ gHeatImgB.setAttribute("opacity", "0.52"); gHeatImgB.style.filter = "hue-rotate(155deg) saturate(1.25)"; }}
        if (gVecLineB) {{ gVecLineB.setAttribute("opacity", "0.75"); gVecLineB.setAttribute("stroke", ghostColor); }}
        if (gVecDotB) {{ gVecDotB.setAttribute("opacity", "0.95"); gVecDotB.setAttribute("stroke", ghostColor); }}
      }}
    }}

    if (gModePills) {{
      gModePills.querySelectorAll(".g-mode-btn").forEach((btn) => {{
        btn.addEventListener("click", () => {{
          ghostHeatMode = btn.dataset.gmode || "both";
          gModePills.querySelectorAll(".g-mode-btn").forEach((b) => b.classList.toggle("active", b === btn));
          applyGhostHeatmapMode();
        }});
      }});
    }}

    // Bind static trace SVG mouse/click listeners once (always reads live LAP_DUR & sampleAt)
    traceSvg.addEventListener("mousemove", (e) => {{
      if (!hoverLine) return;
      const r = traceSvg.getBoundingClientRect();
      const sx = ((e.clientX - r.left) / r.width) * TW;
      if (sx < TP.l || sx > TW - TP.r) {{
        hoverLine.setAttribute("opacity", "0");
        traceTooltip.classList.remove("show");
        return;
      }}
      const frac = Math.max(0, Math.min(1, (sx - TP.l) / (TW - TP.l - TP.r)));
      const hs = sampleAt(frac * LAP_DUR);
      const hx = tx(hs.t);
      hoverLine.setAttribute("x1", hx);
      hoverLine.setAttribute("x2", hx);
      hoverLine.setAttribute("opacity", "1");

      const secRect = tracesSectionEl.getBoundingClientRect();
      const pedStr = hs.brk ? '<span style="color:#ff453a">BRK</span>' : `<span style="color:#30d158">${{Math.round(hs.thr)}}%</span>`;
      const drsStr = hs.drs ? ' · <span style="color:#30d158">DRS</span>' : "";
      let ghostLineHtml = "";
      if (compareEnabled && GHOST_DATA) {{
        const gd = deltaAtTime(hs.t);
        if (gd) {{
          const dtCol = gd.dt <= 0 ? "#30d158" : "#ff453a";
          const dtSign = gd.dt > 0 ? "+" : "";
          ghostLineHtml = `<div class="tip-sub">vs ${{GHOST_DATA.meta.driver}}: <strong style="color:${{dtCol}}">${{dtSign}}${{gd.dt.toFixed(3)}}s</strong> (${{Math.round(gd.spdB)}} km/h)</div>`;
        }}
      }}
      traceTooltip.innerHTML =
        `<div>${{fmtClock(hs.t)}} · <strong>${{Math.round(hs.spd)}} km/h</strong> · G${{hs.gear}}${{drsStr}}</div>` +
        `<div class="tip-sub">Pedal: ${{pedStr}} · Total G: <strong>${{hs.gmag.toFixed(2)}}g</strong></div>` +
        ghostLineHtml;
      const relX = e.clientX - secRect.left;
      const flipLeft = relX > secRect.width - 240;
      traceTooltip.style.left = `${{flipLeft ? Math.max(10, relX - 215) : relX + 14}}px`;
      traceTooltip.style.top = "30px";
      traceTooltip.classList.add("show");
    }});
    traceSvg.addEventListener("mouseleave", () => {{
      if (hoverLine) hoverLine.setAttribute("opacity", "0");
      traceTooltip.classList.remove("show");
    }});
    traceSvg.addEventListener("click", (e) => {{
      const r = traceSvg.getBoundingClientRect();
      const sx = ((e.clientX - r.left) / r.width) * TW;
      const frac = Math.max(0, Math.min(1, (sx - TP.l) / (TW - TP.l - TP.r)));
      seekTo(frac * LAP_DUR);
    }});

    function mountLapPayload(payload, keepPlayback = false) {{
      DATA = payload;
      samples = DATA.samples || [];
      corners = DATA.corners || [];
      sectors = DATA.sectors || [];
      LAP_DUR = Number(DATA.meta.lapDurationSec) || (samples.length ? samples[samples.length - 1].t : 90);
      GEAR_RATIOS = DATA.meta.gearRatios || {{ "1": 108, "2": 87.86, "3": 76.96, "4": 64.26, "5": 54.02, "6": 46.16, "7": 40.32, "8": 35.63 }};

      const m = DATA.meta;
      synth.setEraYear(m.year);
      if (audioBtn) {{
        const profileTip = synth.getEraLabel();
        audioBtn.title = `${{profileTip}} (Click or press M to mute/unmute)`;
        audioBtn.setAttribute("aria-label", `${{audioEnabled ? "Mute" : "Unmute"}} audio — ${{profileTip}}`);
      }}
      const teamCol = m.teamColor || "#e8002d";
      const tyreSty = TYRE_STYLE[String(m.compound || "SOFT").toUpperCase()] || TYRE_STYLE.SOFT;

      document.title = `${{m.driver}} · ${{m.year}} ${{m.track || m.eventName}} (${{m.sessionLabel || m.session}}) Telemetry`;
      if (brandSourceEl) brandSourceEl.textContent = m.dataSource || "FastF1";
      if (btnYoutubeEl) {{
        const wkKey = `${{m.year}}_${{m.track || ""}}`;
        const wkRec = (typeof POLE_YT_BY_WEEKEND === "object" && POLE_YT_BY_WEEKEND && POLE_YT_BY_WEEKEND[wkKey]) || null;
        let ytUrl = "";
        let ytDirect = false;
        let ytDriver = String(m.poleDriverName || m.driverFull || m.driver || "").trim();
        const ytTrack = String(m.track || m.eventName || "").trim();
        const ytEvent = String(m.eventName || `${{ytTrack}} Grand Prix`).trim();
        if (wkRec && wkRec.url) {{
          ytUrl = String(wkRec.url);
          ytDirect = Boolean(wkRec.direct);
          if (wkRec.driverName) ytDriver = String(wkRec.driverName).trim();
        }} else if (m.poleYoutubeUrl) {{
          ytUrl = String(m.poleYoutubeUrl);
          ytDirect = Boolean(m.poleYoutubeDirect);
        }} else if (m.youtubeId) {{
          ytUrl = `https://www.youtube.com/watch?v=${{m.youtubeId}}`;
          ytDirect = true;
        }} else {{
          const lastFallback = ytDriver ? ytDriver.split(/\s+/).pop() : "";
          const q = encodeURIComponent(`Formula 1 ${{m.year}} ${{ytEvent}} Pole Lap ${{lastFallback}}`.trim()).replace(/%20/g, "+");
          ytUrl = `https://www.youtube.com/results?search_query=${{q}}`;
          ytDirect = false;
        }}
        const ytLast = ytDriver ? ytDriver.split(/\s+/).pop() : ytDriver;
        btnYoutubeEl.href = ytUrl;
        btnYoutubeEl.textContent = ytDirect ? "Pole Lap on YouTube ↗" : "Find Pole Lap on YouTube ↗";
        btnYoutubeEl.title = ytDirect
          ? `Watch ${{ytDriver}}'s ${{m.year}} ${{ytTrack}} Pole Lap on YouTube`
          : `Search YouTube for ${{m.year}} ${{ytTrack}} Pole Lap (${{ytLast}})`;
        btnYoutubeEl.style.display = "";
      }}
      if (selLeadBarEl) {{
        selLeadBarEl.style.background = teamCol;
        selLeadBarEl.style.boxShadow = `0 0 8px ${{teamCol}}88`;
      }}
      if (selTyreRingEl) {{
        selTyreRingEl.textContent = tyreSty.letter;
        selTyreRingEl.style.borderColor = tyreSty.color;
        selTyreRingEl.style.color = tyreSty.color;
      }}
      if (stageEyebrowEl) {{
        const lenKm = typeof m.circuitLengthKm === "number" ? m.circuitLengthKm.toFixed(3) : (m.trackLengthM / 1000).toFixed(3);
        const nTurns = m.numTurns || corners.length;
        const nDrs = m.drsZones ?? 2;
        stageEyebrowEl.textContent = `${{lenKm}} km · ${{nTurns}} Turns · ${{nDrs}} DRS Zone${{nDrs === 1 ? "" : "s"}}`;
      }}
      if (stageHeadingEl) {{
        stageHeadingEl.textContent = m.circuitFull || m.eventName || m.circuit;
      }}
      if (lapClockRefEl) lapClockRefEl.textContent = `/ ${{m.lapTime}}`;
      if (lapDistTotalEl) lapDistTotalEl.textContent = Math.round(m.trackLengthM || 0).toLocaleString();
      scrubber.max = String(LAP_DUR);

      if (traceTooltip) traceTooltip.classList.remove("show");
      if (mapTooltip) mapTooltip.classList.remove("show");

      const hasGhost = Boolean(compareEnabled && GHOST_DATA && GHOST_DATA.samples && GHOST_DATA.samples.length);
      if (lblDriverEl) lblDriverEl.textContent = compareEnabled ? "Driver A (Baseline)" : "Driver";
      if (hasGhost) {{
        ghostColor = resolveGhostColor(m, GHOST_DATA.meta);
        if (ghostLeadBarEl) {{
          ghostLeadBarEl.style.background = ghostColor;
          ghostLeadBarEl.style.boxShadow = `0 0 8px ${{ghostColor}}88`;
        }}
        if (ghostLapDiffEl) {{
          const diffTotal = Number(m.lapDurationSec) - Number(GHOST_DATA.meta.lapDurationSec);
          ghostLapDiffEl.textContent = `Lap Δ ${{diffTotal > 0 ? "+" : ""}}${{diffTotal.toFixed(3)}}s`;
          ghostLapDiffEl.style.color = diffTotal <= 0 ? "#30d158" : "#ff453a";
        }}
        if (ghostLegendItemEl) ghostLegendItemEl.classList.add("show");
        if (ghostLegendSwatchEl) ghostLegendSwatchEl.style.borderTopColor = ghostColor;
        if (ghostLegendLblEl) ghostLegendLblEl.textContent = `${{GHOST_DATA.meta.driver}} (${{GHOST_DATA.meta.year}} ${{GHOST_DATA.meta.session}})`;
      }} else {{
        if (ghostLapDiffEl) ghostLapDiffEl.textContent = "";
        if (ghostDeltaPillEl) ghostDeltaPillEl.className = "ghost-delta-pill tabular";
        if (ghostLegendItemEl) ghostLegendItemEl.classList.remove("show");
      }}

      // 1. Update dynamic G scale across active lap(s), then rebuild Heatmap, Rings & Envelope Scatter
      updateDynamicGScale(m, hasGhost ? GHOST_DATA.meta : null, hasGhost);
      if (gHeatImg && m.gHeatmapUri) {{
        gHeatImg.setAttribute("href", m.gHeatmapUri);
      }}
      gEnvGroup.innerHTML = "";
      for (let i = 0; i < samples.length; i += 4) {{
        const s = samples[i];
        const pt = gToRadar(s.ax, s.ay || 0);
        el("circle", {{ cx: pt.cx.toFixed(1), cy: pt.cy.toFixed(1), r: 0.9, fill: "rgba(255,255,255,0.10)" }}, gEnvGroup);
      }}
      computeGhostAlignment();
      applyGhostHeatmapMode();

      // 2. Rebuild Circuit Stage SVG
      stageSvg.innerHTML = "";
      stageSvg.setAttribute("aria-label", `${{m.circuitFull || m.eventName}} live telemetry replay`);
      cornerNodes = {{}};
      sectorNodes = {{}};

      const allPts = samples.map((p) => `${{p.x}},${{p.y}}`).join(" ");
      el("polyline", {{ points: allPts, fill: "none", stroke: "#1f1f24", "stroke-width": 16, "stroke-linecap": "round", "stroke-linejoin": "round" }}, stageSvg);
      for (let i = 0; i < samples.length - 1; i++) {{
        const p = samples[i], q = samples[i + 1];
        el("line", {{ x1: p.x, y1: p.y, x2: q.x, y2: q.y, stroke: speedColor(p.spd), "stroke-width": 5.5, opacity: 0.45, "stroke-linecap": "round" }}, stageSvg);
      }}
      trailPath = el("polyline", {{ points: "", fill: "none", stroke: "#ffffff", "stroke-width": 4.2, "stroke-linecap": "round", "stroke-linejoin": "round", opacity: 0.92 }}, stageSvg);

      // FIA Sector Timing Beams + S1/S2 Clickable Map Markers
      sectors.forEach((sec) => {{
        const col = FIA_HEX[sec.status] || "#ffffff";
        const g = el("g", {{ style: "cursor:pointer" }}, stageSvg);
        g.addEventListener("click", () => seekTo(sec.num < 3 ? Math.max(0, sec.tEnd - 1.6) : Math.max(0, LAP_DUR - 1.5)));
        const beamGlow = el("line", {{
          x1: sec.bx1, y1: sec.by1, x2: sec.bx2, y2: sec.by2,
          stroke: col, "stroke-width": 7, "stroke-linecap": "round", opacity: 0.0,
        }}, g);
        const beam = el("line", {{
          x1: sec.bx1, y1: sec.by1, x2: sec.bx2, y2: sec.by2,
          stroke: "#f5f5f7", "stroke-width": 2.4, "stroke-linecap": "round", opacity: 0.9,
        }}, g);
        if (sec.num < 3) {{
          el("line", {{
            x1: sec.bx2, y1: sec.by2, x2: sec.lx, y2: sec.ly,
            stroke: "rgba(255,255,255,0.28)", "stroke-width": 1, "stroke-dasharray": "2 2",
          }}, g);
          el("rect", {{
            x: sec.lx - 15, y: sec.ly - 10, width: 30, height: 20, rx: 10,
            fill: "#111115", stroke: "rgba(245,245,247,0.7)", "stroke-width": 1.4,
          }}, g);
          const pillTxt = el("text", {{
            x: sec.lx, y: sec.ly + 3.5, "text-anchor": "middle",
            "font-size": 9.5, "font-weight": 800, fill: "#f5f5f7",
          }}, g);
          pillTxt.textContent = sec.label;
        }}
        sectorNodes[sec.num] = {{ beam, beamGlow, col }};
      }});

      if (samples.length > 0) {{
        const s0 = samples[0];
        el("circle", {{ cx: s0.x, cy: s0.y, r: 7, fill: "#09090b", stroke: "#ffffff", "stroke-width": 2.5 }}, stageSvg);
        const sfGroup = el("g", {{ style: "cursor:pointer" }}, stageSvg);
        sfGroup.addEventListener("click", () => seekTo(Math.max(0, LAP_DUR - 1.5)));
        const sec3 = sectors.find((s) => s.num === 3);
        let sfCx, sfCy, sfLx1, sfLy1, sfLx2, sfLy2;
        if (m.track === "Bahrain" || !sec3) {{
          sfCx = s0.x - 50;
          sfCy = s0.y;
          sfLx1 = s0.x - 14; sfLy1 = s0.y;
          sfLx2 = s0.x - 24; sfLy2 = s0.y;
        }} else {{
          sfCx = Math.max(40, Math.min(880, sec3.lx));
          sfCy = Math.max(72, Math.min(442, sec3.ly));
          sfLx1 = sec3.bx2; sfLy1 = sec3.by2;
          sfLx2 = sfCx; sfLy2 = sfCy;
        }}
        el("line", {{ x1: sfLx1, y1: sfLy1, x2: sfLx2, y2: sfLy2, stroke: "rgba(255,255,255,0.28)", "stroke-width": 1, "stroke-dasharray": "2 2" }}, sfGroup);
        el("rect", {{ x: sfCx - 26, y: sfCy - 10, width: 52, height: 20, rx: 10, fill: "#111115", stroke: "rgba(245,245,247,0.7)", "stroke-width": 1.4 }}, sfGroup);
        const sfLbl = el("text", {{ x: sfCx, y: sfCy + 3.5, "text-anchor": "middle", "font-size": 9.5, "font-weight": 800, fill: "#f5f5f7" }}, sfGroup);
        sfLbl.textContent = "S/F · S3";
      }}

      const regColor = {{ slow: "#ff453a", medium: "#ffb340", fast: "#30d158" }};
      corners.forEach((c) => {{
        const cxPos = c.bx ?? c.x;
        const cyPos = c.by ?? c.y;
        const g = el("g", {{ style: "cursor:pointer" }}, stageSvg);
        g.addEventListener("click", () => seekTo(Math.max(0, c.tTrigger - 0.8)));
        g.addEventListener("mouseenter", (e) => {{
          const r = mapStageEl.getBoundingClientRect();
          const latTxt = c.peakLatG !== null ? `${{Math.abs(c.peakLatG).toFixed(2)}}g ${{c.peakLatG >= 0 ? 'L' : 'R'}} felt` : "";
          const brkTxt = c.brakeDecelG !== null ? `${{Math.abs(c.brakeDecelG).toFixed(2)}}g brk` : c.entryTrigger;
          mapTooltip.innerHTML =
            `<div>Turn ${{c.id}} · Min <strong>${{c.minSpeedKmh}} km/h</strong></div>` +
            `<div class="tip-sub">Entry ${{c.entrySpeedKmh}} km/h · ${{brkTxt}}${{latTxt ? " · " + latTxt : ""}}</div>`;
          const px = Math.min(r.width - 210, Math.max(12, e.clientX - r.left + 14));
          const pyPos = Math.max(12, e.clientY - r.top - 48);
          mapTooltip.style.left = `${{px}}px`;
          mapTooltip.style.top = `${{pyPos}}px`;
          mapTooltip.classList.add("show");
        }});
        g.addEventListener("mouseleave", () => mapTooltip.classList.remove("show"));
        const ring = el("circle", {{ cx: cxPos, cy: cyPos, r: 16, fill: regColor[c.regime], opacity: 0 }}, g);
        const dot = el("circle", {{ cx: cxPos, cy: cyPos, r: 10, fill: "#161618", stroke: regColor[c.regime], "stroke-width": 2 }}, g);
        const txt = el("text", {{ x: cxPos, y: cyPos + 3.5, "text-anchor": "middle", "font-size": 9.5, "font-weight": 800, fill: "#f5f5f7" }}, g);
        txt.textContent = c.id;
        cornerNodes[c.id] = {{ ring, dot }};
      }});

      const startX = samples.length ? samples[0].x : 0;
      const startY = samples.length ? samples[0].y : 0;
      ghostTrailPath = null; ghostGlow = null; ghostCore = null;
      if (hasGhost) {{
        const g0 = GHOST_DATA.samples[0];
        ghostTrailPath = el("polyline", {{ points: "", fill: "none", stroke: ghostColor, "stroke-width": 3.0, "stroke-dasharray": "5 3", "stroke-linecap": "round", "stroke-linejoin": "round", opacity: 0.78 }}, stageSvg);
        ghostGlow = el("circle", {{ cx: g0.x, cy: g0.y, r: 12, fill: ghostColor, opacity: 0.36 }}, stageSvg);
        ghostCore = el("circle", {{ cx: g0.x, cy: g0.y, r: 6.2, fill: "#0d0d10", stroke: ghostColor, "stroke-width": 3.0 }}, stageSvg);
      }}
      carPulse = el("circle", {{ cx: startX, cy: startY, r: 22, fill: teamCol, opacity: 0.22 }}, stageSvg);
      carGlow = el("circle", {{ cx: startX, cy: startY, r: 12, fill: teamCol, opacity: 0.50 }}, stageSvg);
      carCore = el("circle", {{ cx: startX, cy: startY, r: 7, fill: teamCol, stroke: "#ffffff", "stroke-width": 2.5 }}, stageSvg);

      // 3. Rebuild Unified Sector Pebbles + Matching OB & PB Delta Pebbles
      sectorRow.innerHTML = "";
      secEls = {{}};
      sectors.forEach((sec) => {{
        const colDiv = document.createElement("div");
        colDiv.className = "sector-col";

        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sec-pebble";
        btn.title = `Jump to end of Sector ${{sec.num}} (${{sec.duration.toFixed(3)}}s)`;
        btn.innerHTML = `<span class="sec-tag">${{sec.label}}</span><span class="sec-val">--.---</span>`;
        btn.addEventListener("click", () => seekTo(sec.num < 3 ? Math.max(0, sec.tEnd - 1.5) : Math.max(0, LAP_DUR - 1.5)));

        const obPeb = document.createElement("div");
        const obFast = sec.deltaOverallBest <= 0;
        obPeb.className = `delta-pebble ${{obFast ? "faster" : "slower"}}`;
        obPeb.title = `Delta vs prior overall best lap (${{sec.overallBestDriver}})`;
        obPeb.innerHTML = `<span class="dl-lbl">${{sec.overallBestDriver}}</span><span class="dl-val">-.---</span>`;

        const pbPeb = document.createElement("div");
        const pbFast = sec.deltaPersonalBest <= 0;
        pbPeb.className = `delta-pebble pb-pebble ${{pbFast ? "faster" : "slower"}}`;
        pbPeb.title = "Delta vs personal best lap";
        pbPeb.innerHTML = `<span class="dl-lbl">PB</span><span class="dl-val">-.---</span>`;

        colDiv.appendChild(btn);
        colDiv.appendChild(obPeb);
        colDiv.appendChild(pbPeb);
        sectorRow.appendChild(colDiv);
        secEls[sec.num] = {{
          btn,
          val: btn.querySelector(".sec-val"),
          obPeb,
          obVal: obPeb.querySelector(".dl-val"),
          pbPeb,
          pbVal: pbPeb.querySelector(".dl-val"),
        }};
      }});

      // 4. Rebuild Full-Width Time-Series Traces (expands cleanly from 222 -> 286 when H2H Delta panel is active)
      traceSvg.innerHTML = "";
      phDotSpdGhost = null;
      phDotDelta = null;
      const showDeltaPanel = hasGhost && ghostAligned.length > 1;
      const traceBottomY = showDeltaPanel ? 272 : 206;
      const timeLblY = showDeltaPanel ? 283 : 219;
      traceSvg.setAttribute("viewBox", showDeltaPanel ? "0 0 960 286" : "0 0 960 222");

      if (samples.length > 0) {{
        const peakSpdA = Math.max(...samples.map((s) => s.spd || 0));
        const peakSpdB = showDeltaPanel ? Math.max(...ghostAligned.map((g) => g.spdB || 0)) : 0;
        const peakSpd = Math.max(peakSpdA, peakSpdB);
        SPD_MAX = peakSpd > 335 ? Math.ceil((peakSpd + 12) / 10) * 10 : 340;
        const p130 = (130 / SPD_MAX) * 100;
        const p210 = (210 / SPD_MAX) * 100;
        const p275 = (275 / SPD_MAX) * 100;

        const tDefs = el("defs", {{}}, traceSvg);
        const spdGrad = el("linearGradient", {{ id: "spdTraceGrad", gradientUnits: "userSpaceOnUse", x1: 0, y1: 76, x2: 0, y2: 16 }}, tDefs);
        [
          ["0%", "#ff453a"], [`${{(p130 - 0.15).toFixed(2)}}%`, "#ff453a"],
          [`${{(p130 + 0.15).toFixed(2)}}%`, "#ffb340"], [`${{(p210 - 0.15).toFixed(2)}}%`, "#ffb340"],
          [`${{(p210 + 0.15).toFixed(2)}}%`, "#30d158"], [`${{(p275 - 0.15).toFixed(2)}}%`, "#30d158"],
          [`${{(p275 + 0.15).toFixed(2)}}%`, "#2997ff"], ["100%", "#2997ff"],
        ].forEach(([off, col]) => el("stop", {{ offset: off, "stop-color": col }}, spdGrad));

        // Adaptive vertical 15s time gridlines matching exact lap length
        for (let ts = 0; ts <= Math.floor(LAP_DUR); ts += 15) {{
          const gx = tx(ts);
          el("line", {{ x1: gx, y1: 14, x2: gx, y2: traceBottomY, stroke: "rgba(255,255,255,0.05)", "stroke-width": 1 }}, traceSvg);
          el("text", {{ x: gx, y: timeLblY, "text-anchor": "middle", "font-size": 9.5, "font-weight": 600, fill: "#8e8e93" }}, traceSvg).textContent = ts + "s";
        }}

        // Sector 1 & 2 neutral white dashed boundaries in the open band between PEDAL and TOTAL G
        sectors.filter((sec) => sec.num < 3).forEach((sec) => {{
          const sx = tx(sec.tEnd);
          el("line", {{ x1: sx, y1: 14, x2: sx, y2: traceBottomY, stroke: "rgba(245,245,247,0.42)", "stroke-width": 1.1, "stroke-dasharray": "4 3" }}, traceSvg);
          el("text", {{ x: sx + 4, y: 143, "font-size": 8.5, "font-weight": 800, fill: "#f5f5f7", opacity: 0.9 }}, traceSvg).textContent = sec.label;
        }});

        // PANEL 1: SPEED (y: 16..76)
        el("text", {{ x: 4, y: 49, "font-size": 9.5, fill: "#f5f5f7", "font-weight": 800, "letter-spacing": "0.06em" }}, traceSvg).textContent = "KM/H";
        [275, 210, 130].forEach((spdRef) => {{
          const ry = sy(spdRef);
          el("line", {{ x1: TP.l, y1: ry, x2: TW - TP.r, y2: ry, stroke: "rgba(255,255,255,0.06)", "stroke-dasharray": "3 4" }}, traceSvg);
          el("text", {{ x: TP.l - 8, y: ry + 3, "text-anchor": "end", "font-size": 8.5, fill: "#8e8e93" }}, traceSvg).textContent = spdRef;
        }});
        el("text", {{ x: TP.l - 8, y: 78, "text-anchor": "end", "font-size": 8.5, fill: "#8e8e93" }}, traceSvg).textContent = "0";
        el("line", {{ x1: TP.l, y1: 76, x2: TW - TP.r, y2: 76, stroke: "rgba(255,255,255,0.12)" }}, traceSvg);

        // Braking zone bands aligned 1:1 with Brake ON corners (skip overlapping label text on tight chicanes)
        let lastBrkLblX = -999;
        corners.forEach((c) => {{
          const isBrakeCorner = c.entryTrigger === "Brake ON" && !(m.track === "Bahrain" && c.id === "9");
          if (c.isHeavyBraking || isBrakeCorner) {{
            const bx = tx(c.tTrigger);
            const bw = Math.max(5, tx(c.tMin) - bx);
            el("rect", {{ x: bx, y: 16, width: bw, height: 60, fill: "rgba(255,69,58,0.12)", rx: 2 }}, traceSvg);
            const lblX = bx + bw / 2;
            if (lblX - lastBrkLblX >= 19) {{
              el("text", {{ x: lblX, y: 12, "text-anchor": "middle", "font-size": 8.5, "font-weight": 700, fill: "#8e8e93" }}, traceSvg).textContent = "T" + c.id;
              lastBrkLblX = lblX;
            }}
          }}
        }});

        const spdPts = samples.map((s) => `${{tx(s.t).toFixed(1)}},${{sy(s.spd).toFixed(1)}}`).join(" ");
        const spdArea = `${{tx(samples[0].t).toFixed(1)}},76 ${{spdPts}} ${{tx(samples[samples.length - 1].t).toFixed(1)}},76`;
        el("polygon", {{ points: spdArea, fill: "rgba(255,255,255,0.05)" }}, traceSvg);
        el("polyline", {{ points: spdPts, fill: "none", stroke: "url(#spdTraceGrad)", "stroke-width": 2.0, "stroke-linejoin": "round" }}, traceSvg);
        if (showDeltaPanel) {{
          const ghostSpdPts = ghostAligned.map((g) => `${{tx(g.t).toFixed(1)}},${{sy(g.spdB).toFixed(1)}}`).join(" ");
          el("polyline", {{ points: ghostSpdPts, fill: "none", stroke: ghostColor, "stroke-width": 1.45, "stroke-dasharray": "4 3", opacity: 0.88, "stroke-linejoin": "round" }}, traceSvg);
        }}

        // PANEL 2: PEDALS (y: 92..132)
        el("text", {{ x: 4, y: 115, "font-size": 9.5, fill: "#f5f5f7", "font-weight": 800, "letter-spacing": "0.06em" }}, traceSvg).textContent = "PEDAL";
        el("text", {{ x: TP.l - 8, y: 95, "text-anchor": "end", "font-size": 8.5, fill: "#8e8e93" }}, traceSvg).textContent = "100";
        el("text", {{ x: TP.l - 8, y: 134, "text-anchor": "end", "font-size": 8.5, fill: "#8e8e93" }}, traceSvg).textContent = "0";
        el("line", {{ x1: TP.l, y1: 92, x2: TW - TP.r, y2: 92, stroke: "rgba(255,255,255,0.06)", "stroke-dasharray": "3 4" }}, traceSvg);
        el("line", {{ x1: TP.l, y1: 132, x2: TW - TP.r, y2: 132, stroke: "rgba(255,255,255,0.12)" }}, traceSvg);

        const thrPts = samples.map((s) => `${{tx(s.t).toFixed(1)}},${{py(s.thr).toFixed(1)}}`).join(" ");
        const thrArea = `${{tx(samples[0].t).toFixed(1)}},132 ${{thrPts}} ${{tx(samples[samples.length - 1].t).toFixed(1)}},132`;
        el("polygon", {{ points: thrArea, fill: "rgba(48,209,88,0.10)" }}, traceSvg);
        el("polyline", {{ points: thrPts, fill: "none", stroke: "#30d158", "stroke-width": 1.65 }}, traceSvg);

        const brkPts = samples.map((s) => `${{tx(s.t).toFixed(1)}},${{py(s.brk * 100).toFixed(1)}}`).join(" ");
        const brkArea = `${{tx(samples[0].t).toFixed(1)}},132 ${{brkPts}} ${{tx(samples[samples.length - 1].t).toFixed(1)}},132`;
        el("polygon", {{ points: brkArea, fill: "rgba(255,69,58,0.18)" }}, traceSvg);
        el("polyline", {{ points: brkPts, fill: "none", stroke: "#ff453a", "stroke-width": 1.55 }}, traceSvg);

        // PANEL 3: TOTAL G (y: 148..204, locked to catalog-wide global G_LIMIT)
        el("text", {{ x: 4, y: 179, "font-size": 9.5, fill: "#f5f5f7", "font-weight": 800, "letter-spacing": "0.06em" }}, traceSvg).textContent = "TOTAL G";
        let lastGLabelY = 204;
        for (let gRef = 2; gRef <= G_LIMIT + 1e-6; gRef += 2) {{
          const yRef = gy(gRef);
          el("line", {{ x1: TP.l, y1: yRef, x2: TW - TP.r, y2: yRef, stroke: "rgba(255,255,255,0.07)", "stroke-dasharray": "3 4" }}, traceSvg);
          el("text", {{ x: TP.l - 8, y: yRef + 3, "text-anchor": "end", "font-size": 8.5, fill: "#8e8e93" }}, traceSvg).textContent = gRef + "g";
          lastGLabelY = yRef;
        }}
        if (Math.abs(148 - lastGLabelY) >= 4) {{
          el("line", {{ x1: TP.l, y1: 148, x2: TW - TP.r, y2: 148, stroke: "rgba(255,255,255,0.05)", "stroke-dasharray": "3 4" }}, traceSvg);
          if (Math.abs(148 - lastGLabelY) >= 9) {{
            el("text", {{ x: TP.l - 8, y: 151, "text-anchor": "end", "font-size": 8.5, fill: "#8e8e93" }}, traceSvg).textContent = `${{fmtGScale(G_LIMIT)}}g`;
          }}
        }}
        el("text", {{ x: TP.l - 8, y: 206, "text-anchor": "end", "font-size": 8.5, fill: "#8e8e93" }}, traceSvg).textContent = "0g";
        el("line", {{ x1: TP.l, y1: 204, x2: TW - TP.r, y2: 204, stroke: "rgba(255,255,255,0.14)" }}, traceSvg);

        const gDecomp = samples.map((s) => {{
          const ax2 = s.ax * s.ax;
          const ay2 = (s.ay || 0) * (s.ay || 0);
          const tot2 = ax2 + ay2;
          const gmag = Math.sqrt(tot2);
          const fLong = tot2 > 1e-6 ? ax2 / tot2 : 0;
          const hLong = gmag * fLong;
          return {{ x: tx(s.t), yTot: gy(gmag), yLong: gy(hLong), isBrk: s.ax < 0 }};
        }});

        let runStart = 0;
        for (let i = 1; i <= gDecomp.length; i++) {{
          if (i === gDecomp.length || gDecomp[i].isBrk !== gDecomp[runStart].isBrk) {{
            const seg = gDecomp.slice(runStart, Math.min(gDecomp.length, i + 1));
            if (seg.length >= 2) {{
              const topPts = seg.map((p) => `${{p.x.toFixed(1)}},${{p.yLong.toFixed(1)}}`).join(" ");
              const polyPts = `${{seg[0].x.toFixed(1)}},204 ${{topPts}} ${{seg[seg.length - 1].x.toFixed(1)}},204`;
              el("polygon", {{
                points: polyPts,
                fill: gDecomp[runStart].isBrk ? "rgba(255,69,58,0.44)" : "rgba(48,209,88,0.34)",
              }}, traceSvg);
            }}
            runStart = i;
          }}
        }}

        const latTop = gDecomp.map((p) => `${{p.x.toFixed(1)}},${{p.yTot.toFixed(1)}}`).join(" ");
        const latBot = [...gDecomp].reverse().map((p) => `${{p.x.toFixed(1)}},${{p.yLong.toFixed(1)}}`).join(" ");
        el("polygon", {{ points: `${{latTop}} ${{latBot}}`, fill: "rgba(191,90,242,0.40)" }}, traceSvg);

        const gmagPts = gDecomp.map((p) => `${{p.x.toFixed(1)}},${{p.yTot.toFixed(1)}}`).join(" ");
        el("polyline", {{ points: gmagPts, fill: "none", stroke: "#f5f5f7", "stroke-width": 1.65, "stroke-linejoin": "round" }}, traceSvg);

        // PANEL 4 (Compare Mode Only): Distance-Aligned ±Delta (s) Curve (y: 225..269, 0.00s centered at y=247)
        if (showDeltaPanel) {{
          el("text", {{ x: 4, y: 250, "font-size": 9.5, fill: "#f5f5f7", "font-weight": 800, "letter-spacing": "0.06em" }}, traceSvg).textContent = "DELTA";
          el("line", {{ x1: TP.l, y1: 225, x2: TW - TP.r, y2: 225, stroke: "rgba(255,255,255,0.05)", "stroke-dasharray": "3 4" }}, traceSvg);
          el("line", {{ x1: TP.l, y1: 247, x2: TW - TP.r, y2: 247, stroke: "rgba(245,245,247,0.32)", "stroke-width": 1 }}, traceSvg);
          el("line", {{ x1: TP.l, y1: 269, x2: TW - TP.r, y2: 269, stroke: "rgba(255,255,255,0.05)", "stroke-dasharray": "3 4" }}, traceSvg);
          el("text", {{ x: TP.l - 8, y: 228, "text-anchor": "end", "font-size": 8, fill: "#ff453a" }}, traceSvg).textContent = `+${{DELTA_MAX.toFixed(2)}}s`;
          el("text", {{ x: TP.l - 8, y: 250, "text-anchor": "end", "font-size": 8, fill: "#8e8e93" }}, traceSvg).textContent = "0.0s";
          el("text", {{ x: TP.l - 8, y: 271, "text-anchor": "end", "font-size": 8, fill: "#30d158" }}, traceSvg).textContent = `-${{DELTA_MAX.toFixed(2)}}s`;

          // Green area below 0 (Driver A faster / dt < 0), Red area above 0 (Ghost B faster / dt > 0)
          let dStart = 0;
          for (let i = 1; i <= ghostAligned.length; i++) {{
            const curAhead = i < ghostAligned.length ? ghostAligned[i].dt <= 0 : null;
            const prevAhead = ghostAligned[dStart].dt <= 0;
            if (i === ghostAligned.length || curAhead !== prevAhead) {{
              const seg = ghostAligned.slice(dStart, Math.min(ghostAligned.length, i + 1));
              if (seg.length >= 2) {{
                const pts = seg.map((p) => `${{tx(p.t).toFixed(1)}},${{dy(p.dt).toFixed(1)}}`).join(" ");
                const poly = `${{tx(seg[0].t).toFixed(1)}},247 ${{pts}} ${{tx(seg[seg.length - 1].t).toFixed(1)}},247`;
                el("polygon", {{ points: poly, fill: prevAhead ? "rgba(48,209,88,0.30)" : "rgba(255,69,58,0.32)" }}, traceSvg);
              }}
              dStart = i;
            }}
          }}
          const dtLinePts = ghostAligned.map((p) => `${{tx(p.t).toFixed(1)}},${{dy(p.dt).toFixed(1)}}`).join(" ");
          el("polyline", {{ points: dtLinePts, fill: "none", stroke: "#f5f5f7", "stroke-width": 1.55, "stroke-linejoin": "round" }}, traceSvg);
        }}

        hoverLine = el("line", {{ x1: TP.l, y1: 14, x2: TP.l, y2: traceBottomY, stroke: "rgba(255,255,255,0.38)", "stroke-width": 1.1, "stroke-dasharray": "3 3", opacity: 0 }}, traceSvg);
        playheadLine = el("line", {{ x1: TP.l, y1: 12, x2: TP.l, y2: traceBottomY, stroke: "#ffffff", "stroke-width": 1.6, opacity: 0.88 }}, traceSvg);
        if (showDeltaPanel) {{
          phDotSpdGhost = el("circle", {{ cx: TP.l, cy: sy(ghostAligned[0].spdB), r: 3.2, fill: "#0d0d10", stroke: ghostColor, "stroke-width": 1.8 }}, traceSvg);
          phDotDelta = el("circle", {{ cx: TP.l, cy: dy(ghostAligned[0].dt), r: 3.6, fill: "#ffffff", stroke: "#0d0d10", "stroke-width": 1.4 }}, traceSvg);
        }}
        phDotSpd = el("circle", {{ cx: TP.l, cy: sy(samples[0].spd), r: 3.8, fill: speedColor(samples[0].spd), stroke: "#ffffff", "stroke-width": 1.4 }}, traceSvg);
        phDotThr = el("circle", {{ cx: TP.l, cy: py(samples[0].thr), r: 3.4, fill: "#30d158", stroke: "#ffffff", "stroke-width": 1.2 }}, traceSvg);
        phDotGmag = el("circle", {{ cx: TP.l, cy: gy(samples[0].gmag || 0), r: 3.8, fill: "#ffffff", stroke: "#0d0d10", "stroke-width": 1.5 }}, traceSvg);
      }}

      if (!keepPlayback) {{
        stopPlayback(false);
      }}
      lapTime = 0;
      lastGear = 0;
      lastLapTime = 0;
      lapWrappedFinishUntil = 0;
      if (samples.length) renderFrame(0);
      syncPlayButtonLabel();

      if (window.parent && window.parent !== window) {{
        window.parent.postMessage({{ type: "f1-lap-changed", lapId: m.lapId || "", meta: m }}, "*");
        requestAnimationFrame(reportEmbeddedHeight);
      }}
    }}

    function reportEmbeddedHeight() {{
      if (window.parent && window.parent !== window) {{
        const shell = document.querySelector(".app-shell");
        const h = shell ? Math.ceil(shell.scrollHeight) : document.documentElement.scrollHeight;
        window.parent.postMessage({{ type: "f1-telemetry-height", height: h }}, "*");
      }}
    }}
    if (window.parent && window.parent !== window) {{
      const shellEl = document.querySelector(".app-shell");
      if (shellEl && typeof ResizeObserver !== "undefined") {{
        new ResizeObserver(reportEmbeddedHeight).observe(shellEl);
      }}
      window.addEventListener("resize", reportEmbeddedHeight);
    }}

    // =========================================================================
    // 5-DROPDOWN CASCADING TELEMETRY LIBRARY CONTROLLER
    // =========================================================================
    const selYear = document.getElementById("sel-year");
    const selTrack = document.getElementById("sel-track");
    const selSession = document.getElementById("sel-session");
    const selDriver = document.getElementById("sel-driver");
    const selTyre = document.getElementById("sel-tyre");
    const lapCache = new Map();
    if (INITIAL_DATA.meta && INITIAL_DATA.meta.lapId) {{
      lapCache.set(INITIAL_DATA.meta.lapId, INITIAL_DATA);
    }}
    let INDEX_LAPS = [];
    let POLE_YT_BY_WEEKEND = {{}};
    let currentLapId = (INITIAL_DATA.meta && INITIAL_DATA.meta.lapId) || "2022_bahrain_Q_LEC_SOFT";

    function compareLapFastest(a, b) {{
      const durA = (Number.isFinite(Number(a.lapDurationSec)) && Number(a.lapDurationSec) > 0) ? Number(a.lapDurationSec) : 999;
      const durB = (Number.isFinite(Number(b.lapDurationSec)) && Number(b.lapDurationSec) > 0) ? Number(b.lapDurationSec) : 999;
      if (durA !== durB) return durA - durB;
      const drvCmp = String(a.driver || "").localeCompare(String(b.driver || ""));
      if (drvCmp !== 0) return drvCmp;
      return String(a.lapId || "").localeCompare(String(b.lapId || ""));
    }}

    function setSelectOptions(selEl, options, selectedVal) {{
      selEl.innerHTML = "";
      options.forEach((opt) => {{
        const o = document.createElement("option");
        o.value = String(opt.value);
        o.textContent = opt.label;
        if (String(opt.value) === String(selectedVal)) o.selected = true;
        selEl.appendChild(o);
      }});
    }}

    function setGroupedSelectOptions(selEl, groups, selectedVal) {{
      selEl.innerHTML = "";
      groups.forEach((grp) => {{
        const og = document.createElement("optgroup");
        og.label = grp.label;
        grp.options.forEach((opt) => {{
          const o = document.createElement("option");
          o.value = String(opt.value);
          o.textContent = opt.label;
          if (String(opt.value) === String(selectedVal)) o.selected = true;
          og.appendChild(o);
        }});
        selEl.appendChild(og);
      }});
    }}

    function resolveCascadingSelection(pref) {{
      if (!INDEX_LAPS.length) return null;
      const years = [...new Set(INDEX_LAPS.map((l) => Number(l.year)))].sort((a, b) => b - a);
      const year = years.includes(Number(pref.year)) ? Number(pref.year) : years[0];
      const byYear = INDEX_LAPS.filter((l) => Number(l.year) === year);

      // Preserve championship calendar roundNum order within each season
      const trackRoundMap = new Map();
      byYear.forEach((l) => {{
        const rn = Number.isFinite(Number(l.roundNum)) ? Number(l.roundNum) : 999;
        if (!trackRoundMap.has(l.track) || rn < trackRoundMap.get(l.track)) {{
          trackRoundMap.set(l.track, rn);
        }}
      }});
      const tracks = [...trackRoundMap.keys()].sort((a, b) => trackRoundMap.get(a) - trackRoundMap.get(b));
      const track = tracks.includes(pref.track) ? pref.track : tracks[tracks.length - 1];
      const byTrack = byYear.filter((l) => l.track === track);

      const sessions = [...new Set(byTrack.map((l) => l.session))];
      const session = (pref.session && sessions.includes(pref.session))
        ? pref.session
        : (sessions.includes("Q") ? "Q" : sessions[0]);
      // Sort session laps by fastest lapDurationSec ascending (deterministic tiebreak on driver code) so drivers[0] is always Pole
      const bySession = byTrack
        .filter((l) => l.session === session)
        .sort(compareLapFastest);

      // Unique drivers in fastest-lap order (index 0 = Pole / fastest driver)
      const seenDrv = new Set();
      const drivers = [];
      bySession.forEach((l) => {{
        if (!seenDrv.has(l.driver)) {{
          seenDrv.add(l.driver);
          drivers.push(l);
        }}
      }});
      const driver = (pref.driver && seenDrv.has(pref.driver)) ? pref.driver : drivers[0].driver;
      const byDriver = bySession.filter((l) => l.driver === driver);

      const tyres = [...new Set(byDriver.map((l) => l.compound))];
      const compound = (pref.compound && tyres.includes(pref.compound)) ? pref.compound : tyres[0];
      const match = byDriver.find((l) => l.compound === compound) || byDriver[0];

      setSelectOptions(selYear, years.map((y) => ({{ value: y, label: String(y) }})), year);
      setSelectOptions(selTrack, tracks.map((t) => ({{ value: t, label: t }})), track);
      setSelectOptions(
        selSession,
        sessions.map((sc) => {{
          const hit = byTrack.find((l) => l.session === sc);
          return {{ value: sc, label: (hit && hit.sessionLabel) || sc }};
        }}),
        session
      );
      setSelectOptions(
        selDriver,
        drivers.map((d) => ({{ value: d.driver, label: d.team ? `${{d.driver}} · ${{d.driverFull}} (${{d.team}})` : `${{d.driver}} · ${{d.driverFull}}` }})),
        driver
      );
      setSelectOptions(selTyre, tyres.map((c) => ({{ value: c, label: c }})), compound);
      return match;
    }}

    async function fetchLapPayload(entry) {{
      if (lapCache.has(entry.lapId)) return lapCache.get(entry.lapId);
      const resp = await fetch(`./telemetry/${{entry.path}}`);
      if (!resp.ok) throw new Error(`HTTP ${{resp.status}}`);
      const payload = await resp.json();
      lapCache.set(entry.lapId, payload);
      return payload;
    }}

    let activeRequestSeq = 0;

    function syncUrlParams() {{
      if (URL_PARAMS.get("embed")) return;
      try {{
        const u = new URL(window.location.href);
        if (currentLapId) u.searchParams.set("lap", currentLapId);
        if (compareEnabled && GHOST_DATA && GHOST_DATA.meta) u.searchParams.set("compare", GHOST_DATA.meta.lapId);
        else u.searchParams.delete("compare");
        window.history.replaceState({{}}, "", u.toString());
      }} catch (_) {{}}
    }}

    async function refreshGhostOptions(preferredGhostId = null, prevBaselineEntry = null) {{
      if (!INDEX_LAPS.length || !selGhostEl) return;
      const curTrack = (DATA.meta && DATA.meta.track) || selTrack.value;
      const sameTrack = INDEX_LAPS.filter((l) => l.track === curTrack && l.lapId !== currentLapId);
      if (!sameTrack.length) {{
        GHOST_DATA = null;
        selGhostEl.innerHTML = "";
        return;
      }}
      // Prefer same year & session P2 rival as smart default (never picking same driver over P2)
      const curYr = Number(DATA.meta && DATA.meta.year);
      const curSess = String((DATA.meta && DATA.meta.session) || "Q");
      const curDrv = String((DATA.meta && DATA.meta.driver) || "");
      const smartDefaultSorted = [...sameTrack].sort((a, b) => {{
        const scoreA = (Number(a.year) === curYr ? 0 : 2) + (a.session === curSess ? 0 : 1) + (a.driver === curDrv ? 0.5 : 0);
        const scoreB = (Number(b.year) === curYr ? 0 : 2) + (b.session === curSess ? 0 : 1) + (b.driver === curDrv ? 0.5 : 0);
        return scoreA - scoreB || compareLapFastest(a, b);
      }});
      // Display options grouped by year descending (2026 → 2022), strictly fastest → slowest within each year
      const sorted = [...sameTrack].sort((a, b) => {{
        const dy = Number(b.year) - Number(a.year);
        if (dy !== 0) return dy;
        return compareLapFastest(a, b);
      }});
      const curGhostId = GHOST_DATA && GHOST_DATA.meta && GHOST_DATA.meta.lapId;
      const yearOrTrackChanged = Boolean(
        prevBaselineEntry && (prevBaselineEntry.year !== curYr || prevBaselineEntry.track !== curTrack)
      );
      let picked = null;
      if (preferredGhostId) {{
        picked = sorted.find((l) => l.lapId === preferredGhostId) || null;
      }}
      // If user switched Driver A onto the current Driver B lap (within same year & track), swap Driver B cleanly
      if (!picked && !yearOrTrackChanged && curGhostId && curGhostId === currentLapId && prevBaselineEntry && prevBaselineEntry.lapId) {{
        picked = sorted.find((l) => l.lapId === prevBaselineEntry.lapId) || null;
      }}
      if (!picked && !yearOrTrackChanged && curGhostId) {{
        picked = sorted.find((l) => l.lapId === curGhostId) || null;
      }}
      if (!picked) {{
        picked = smartDefaultSorted[0];
      }}
      const ghostYears = [...new Set(sorted.map((l) => Number(l.year)))].sort((a, b) => b - a);
      const ghostGroups = ghostYears.map((yr) => ({{
        label: String(yr),
        options: sorted
          .filter((l) => Number(l.year) === yr)
          .map((l) => ({{
            value: l.lapId,
            label: `${{l.year}} ${{l.session}} · ${{l.driver}} (${{l.lapTime}} · ${{l.compound.slice(0, 1)}})`,
          }})),
      }}));
      setGroupedSelectOptions(selGhostEl, ghostGroups, picked.lapId);
      if (compareEnabled) {{
        try {{
          const ghostPayload = await fetchLapPayload(picked);
          if (picked.lapId !== selGhostEl.value && INDEX_LAPS.some((l) => l.lapId === selGhostEl.value)) {{
            return;
          }}
          GHOST_DATA = ghostPayload;
        }} catch (err) {{
          console.error("Failed to load ghost lap:", picked.lapId, err);
          GHOST_DATA = null;
        }}
      }}
    }}

    async function selectLapEntry(entry) {{
      if (!entry) return;
      const reqSeq = ++activeRequestSeq;
      const prevBaselineEntry = {{
        lapId: currentLapId,
        year: Number(DATA.meta && DATA.meta.year),
        track: (DATA.meta && DATA.meta.track) || selTrack.value,
      }};
      currentLapId = entry.lapId;
      if (selectorCardEl) selectorCardEl.classList.add("loading");
      try {{
        const payload = await fetchLapPayload(entry);
        if (reqSeq !== activeRequestSeq || currentLapId !== entry.lapId) return;
        DATA = payload;
        if (compareEnabled) {{
          await refreshGhostOptions(null, prevBaselineEntry);
          if (reqSeq !== activeRequestSeq || currentLapId !== entry.lapId) return;
        }}
        mountLapPayload(payload, false);
        syncUrlParams();
      }} catch (err) {{
        console.error("Failed to load lap telemetry:", entry.lapId, err);
      }} finally {{
        if (reqSeq === activeRequestSeq && selectorCardEl) selectorCardEl.classList.remove("loading");
      }}
    }}

    if (btnCompareEl) {{
      btnCompareEl.addEventListener("click", async () => {{
        const reqSeq = ++activeRequestSeq;
        compareEnabled = !compareEnabled;
        btnCompareEl.classList.toggle("active", compareEnabled);
        btnCompareEl.setAttribute("aria-pressed", String(compareEnabled));
        btnCompareEl.textContent = compareEnabled ? "× Compare" : "+ Compare";
        if (compareDrawerEl) compareDrawerEl.classList.toggle("open", compareEnabled);
        if (compareEnabled) {{
          if (selectorCardEl) selectorCardEl.classList.add("loading");
          await refreshGhostOptions();
          if (reqSeq !== activeRequestSeq) return;
          if (selectorCardEl) selectorCardEl.classList.remove("loading");
        }} else {{
          GHOST_DATA = null;
        }}
        mountLapPayload(DATA, false);
        syncUrlParams();
      }});
    }}

    if (selGhostEl) {{
      selGhostEl.addEventListener("change", async () => {{
        const reqSeq = ++activeRequestSeq;
        const hit = INDEX_LAPS.find((l) => l.lapId === selGhostEl.value);
        if (!hit) return;
        if (selectorCardEl) selectorCardEl.classList.add("loading");
        try {{
          const ghostPayload = await fetchLapPayload(hit);
          if (reqSeq !== activeRequestSeq) return;
          GHOST_DATA = ghostPayload;
          mountLapPayload(DATA, false);
          syncUrlParams();
        }} catch (err) {{
          console.error("Failed to switch ghost lap:", hit.lapId, err);
        }} finally {{
          if (reqSeq === activeRequestSeq && selectorCardEl) selectorCardEl.classList.remove("loading");
        }}
      }});
    }}

    function onDropdownChange(changedKey) {{
      const pref = {{
        year: Number(selYear.value),
        track: selTrack.value,
        session: selSession.value,
        driver: selDriver.value,
        compound: selTyre.value,
      }};
      // Switching Track or Year always resets Driver A to the Pole / fastest Q lap (and Compound)
      if (changedKey === "year" || changedKey === "track") {{
        pref.session = "Q";
        pref.driver = null;
        pref.compound = null;
      }} else if (changedKey === "session") {{
        pref.driver = null;
        pref.compound = null;
      }} else if (changedKey === "driver") {{
        pref.compound = null;
      }}
      const match = resolveCascadingSelection(pref);
      if (match) selectLapEntry(match);
    }}

    selYear.addEventListener("change", () => onDropdownChange("year"));
    selTrack.addEventListener("change", () => onDropdownChange("track"));
    selSession.addEventListener("change", () => onDropdownChange("session"));
    selDriver.addEventListener("change", () => onDropdownChange("driver"));
    selTyre.addEventListener("change", () => onDropdownChange("tyre"));

    function pickDefaultLatestLap(laps) {{
      if (!laps || !laps.length) return null;
      const maxYear = Math.max(...laps.map((l) => Number(l.year) || 0));
      const byYear = laps.filter((l) => Number(l.year) === maxYear);
      const maxRound = Math.max(...byYear.map((l) => Number(l.roundNum) || 0));
      const byRound = byYear.filter((l) => (Number(l.roundNum) || 0) === maxRound);
      const qPool = byRound.filter((l) => l.session === "Q");
      const pool = qPool.length ? qPool : byRound;
      return [...pool].sort(compareLapFastest)[0] || laps[0];
    }}

    async function initTelemetryIndex() {{
      try {{
        const resp = await fetch("./telemetry/index.json");
        if (!resp.ok) return;
        const idx = await resp.json();
        if (!idx || !Array.isArray(idx.laps) || !idx.laps.length) return;
        INDEX_LAPS = idx.laps;
        POLE_YT_BY_WEEKEND = (idx.poleYoutubeByWeekend && typeof idx.poleYoutubeByWeekend === "object") ? idx.poleYoutubeByWeekend : {{}};
        if (Number.isFinite(Number(idx.globalGLimit)) && Number(idx.globalGLimit) > 0) {{
          GLOBAL_G_LIMIT = Number(idx.globalGLimit);
        }}
        const requestedId = URL_PARAMS.get("lap");
        const requestedYear = URL_PARAMS.get("year");
        const requestedTrack = URL_PARAMS.get("track");
        const requestedDriver = URL_PARAMS.get("driver");
        const requestedSession = URL_PARAMS.get("session");
        let target = requestedId ? INDEX_LAPS.find((l) => l.lapId === requestedId) : null;
        if (!target && (requestedYear || requestedTrack || requestedDriver || requestedSession)) {{
          let pool = INDEX_LAPS;
          if (requestedYear) {{
            const yrNum = Number(requestedYear);
            const yrHits = pool.filter((l) => Number(l.year) === yrNum);
            if (yrHits.length) pool = yrHits;
          }}
          if (requestedTrack) {{
            const tkNorm = requestedTrack.trim().toLowerCase();
            const tkHits = pool.filter((l) => {{
              const t = String(l.track || "").toLowerCase();
              const cf = String(l.circuitFull || "").toLowerCase();
              const ev = String(l.eventName || "").toLowerCase();
              return t === tkNorm || cf.includes(tkNorm) || ev.includes(tkNorm);
            }});
            if (tkHits.length) pool = tkHits;
          }}
          if (requestedSession) {{
            const sNorm = requestedSession.trim().toUpperCase();
            const sHits = pool.filter((l) => String(l.session || "").toUpperCase() === sNorm);
            if (sHits.length) pool = sHits;
          }}
          if (requestedDriver) {{
            const dNorm = requestedDriver.trim().toUpperCase();
            const dHits = pool.filter((l) => String(l.driver || "").toUpperCase() === dNorm);
            if (dHits.length) pool = dHits;
          }}
          const bestYr = Math.max(...pool.map((l) => Number(l.year) || 0));
          const yrPool = pool.filter((l) => Number(l.year) === bestYr);
          const bestRnd = Math.max(...yrPool.map((l) => Number(l.roundNum) || 0));
          const rndPool = yrPool.filter((l) => (Number(l.roundNum) || 0) === bestRnd);
          const qPool = !requestedSession ? rndPool.filter((l) => l.session === "Q") : [];
          const finalPool = qPool.length ? qPool : rndPool;
          target = [...finalPool].sort(compareLapFastest)[0] || pool[0];
        }}
        if (!target) {{
          target = pickDefaultLatestLap(INDEX_LAPS) || INDEX_LAPS.find((l) => l.lapId === idx.defaultLapId) || INDEX_LAPS[0];
        }}
        const resolved = resolveCascadingSelection(target);
        if (resolved && resolved.lapId !== (DATA.meta && DATA.meta.lapId)) {{
          await selectLapEntry(resolved);
        }} else {{
          mountLapPayload(DATA, false);
        }}
        const reqCompare = URL_PARAMS.get("compare");
        if (reqCompare && btnCompareEl) {{
          compareEnabled = true;
          btnCompareEl.classList.add("active");
          btnCompareEl.setAttribute("aria-pressed", "true");
          btnCompareEl.textContent = "× Compare";
          if (compareDrawerEl) compareDrawerEl.classList.add("open");
          await refreshGhostOptions(reqCompare);
          mountLapPayload(DATA, false);
        }}
      }} catch (_) {{
        // Offline file:// fallback keeps embedded INITIAL_DATA seamlessly
      }}
    }}

    // DOM refs
    const lapClockNow = document.getElementById("lap-clock-now");
    const lapDistNow = document.getElementById("lap-dist-now");
    const hudSpeed = document.getElementById("hud-speed");
    const hudRpmTxt = document.getElementById("hud-rpm-txt");
    const hudDrsBg = document.getElementById("hud-drs-bg");
    const hudDrsTxt = document.getElementById("hud-drs-txt");
    const hudThrLbl = document.getElementById("hud-thr-lbl");
    const hudBrkLbl = document.getElementById("hud-brk-lbl");
    const hudGmag = document.getElementById("hud-gmag");
    const hudGdeg = document.getElementById("hud-gdeg");
    const hudAxVal = document.getElementById("hud-ax-val");
    const hudAyVal = document.getElementById("hud-ay-val");
    const gVertUp = document.getElementById("g-vert-up");
    const gVertDn = document.getElementById("g-vert-dn");
    const gHorizNeg = document.getElementById("g-horiz-neg");
    const gHorizPos = document.getElementById("g-horiz-pos");
    const gTrail = document.getElementById("g-trail");
    const gVecLine = document.getElementById("g-vec-line");
    const gVecGlow = document.getElementById("g-vec-glow");
    const gVecDot = document.getElementById("g-vec-dot");
    const scrubber = document.getElementById("scrubber");
    const playBtn = document.getElementById("play-btn");
    const audioBtn = document.getElementById("audio-toggle");
    let lapWrappedFinishUntil = 0;

    function renderFrame(t) {{
      const s = sampleAt(t);

      // Gear shift acoustic triggers (ignore huge jumps from manual scrubbing)
      const isContinuousPlay = Math.abs(t - lastLapTime) < 0.5;
      const isGearStep = lastGear > 0 && s.gear !== lastGear && isContinuousPlay;
      if (isGearStep && playing) {{
        const dg = s.gear - lastGear;
        if (dg > 0) synth.triggerUpshift();
        else synth.triggerDownshifts(Math.abs(dg));
      }}
      lastGear = s.gear;
      lastLapTime = t;

      // Coordinated Shift LEDs + Digital RPM Color
      const litCount = Math.max(0, Math.min(15, Math.round(((s.rpm - 9500) / 2600) * 15)));
      for (let i = 0; i < 15; i++) {{
        ledEls[i].className = i < litCount ? (i < 5 ? "led g" : i < 10 ? "led r" : "led b") : "led";
      }}
      const rpmCol = shiftColorForRpm(s.rpm);

      // Circular Throttle & Brake Arcs (sole pedal indicators)
      const thrFrac = Math.max(0, Math.min(1, s.thr / 100));
      gaugeThrFill.setAttribute("stroke-dashoffset", (pedArcLen * (1 - thrFrac)).toFixed(2));
      gaugeBrkFill.setAttribute("stroke-dashoffset", s.brk ? "0" : pedArcLen.toFixed(2));

      hudSpeed.textContent = Math.round(s.spd);
      hudRpmTxt.textContent = `${{Math.round(s.rpm).toLocaleString()}} RPM`;
      hudRpmTxt.setAttribute("fill", rpmCol);
      const drsOn = Boolean(s.drs);
      hudDrsBg.setAttribute("fill", drsOn ? "rgba(48,209,88,0.20)" : "rgba(255,255,255,0.04)");
      hudDrsBg.setAttribute("stroke", drsOn ? "rgba(48,209,88,0.75)" : "rgba(255,255,255,0.12)");
      hudDrsTxt.setAttribute("fill", drsOn ? "#30d158" : "#636366");
      hudThrLbl.textContent = `THR ${{Math.round(s.thr)}}%`;
      hudBrkLbl.textContent = s.brk ? "BRK ON" : "BRK";
      hudBrkLbl.setAttribute("fill", s.brk ? "#ff453a" : "#636366");

      // Bare 1-8 Gear Ladder
      for (let i = 0; i < 8; i++) {{
        gearCells[i].className = (i + 1 === s.gear) ? "gear-cell tabular active" : "gear-cell tabular";
      }}

      // Update 2-D 360° Driver Reaction G-Force Radar + Axis-Aligned Bars (Inertial Felt Force)
      // longFelt = -ax (+ = thrown forward under braking / UP), latFelt = -ay (- = thrown left in right turn / LEFT)
      const longFelt = -s.ax;
      const latFelt = -s.ay;
      const feltDeg = (Math.atan2(latFelt, longFelt) * (180 / Math.PI) + 360) % 360;
      hudGmag.textContent = `${{s.gmag.toFixed(2)}} g`;
      hudGdeg.textContent = s.gmag >= 0.25 ? `${{Math.round(feltDeg)}}°` : "0°";

      const gPt = gToRadar(s.ax, s.ay);
      gVecLine.setAttribute("x2", gPt.cx.toFixed(1));
      gVecLine.setAttribute("y2", gPt.cy.toFixed(1));
      gVecGlow.setAttribute("cx", gPt.cx.toFixed(1));
      gVecGlow.setAttribute("cy", gPt.cy.toFixed(1));
      gVecDot.setAttribute("cx", gPt.cx.toFixed(1));
      gVecDot.setAttribute("cy", gPt.cy.toFixed(1));

      const gTrailStart = Math.max(0, s.idx - 12);
      const gTrailPts = samples.slice(gTrailStart, s.idx + 1).map((p) => {{
        const pt = gToRadar(p.ax, p.ay || 0);
        return `${{pt.cx.toFixed(1)}},${{pt.cy.toFixed(1)}}`;
      }});
      gTrailPts.push(`${{gPt.cx.toFixed(1)}},${{gPt.cy.toFixed(1)}}`);
      gTrail.setAttribute("points", gTrailPts.join(" "));

      // Axis-aligned vertical Longitudinal bar (y=122 center, half-span=104): UP = Braking, DOWN = Accel
      const longTag = Math.abs(longFelt) >= 0.15 ? (longFelt > 0 ? " BRK" : " ACC") : "";
      hudAxVal.textContent = `${{Math.abs(longFelt).toFixed(2)}}g${{longTag}}`;
      if (longFelt >= 0) {{
        const h = Math.min(GR_R, (longFelt / G_LIMIT) * GR_R);
        gVertUp.setAttribute("y", (GR_CY - h).toFixed(1));
        gVertUp.setAttribute("height", h.toFixed(1));
        gVertDn.setAttribute("height", "0");
      }} else {{
        const h = Math.min(GR_R, (Math.abs(longFelt) / G_LIMIT) * GR_R);
        gVertDn.setAttribute("y", GR_CY.toFixed(1));
        gVertDn.setAttribute("height", h.toFixed(1));
        gVertUp.setAttribute("height", "0");
      }}

      // Axis-aligned horizontal Lateral bar (x=212 center, half-span=104): LEFT = thrown L, RIGHT = thrown R
      const feltLatDir = latFelt >= 0 ? "R" : "L";
      hudAyVal.textContent = Math.abs(latFelt) >= 0.1 ? `${{Math.abs(latFelt).toFixed(2)}}g ${{feltLatDir}}` : "0.00g";
      if (latFelt >= 0) {{
        const w = Math.min(GR_R, (latFelt / G_LIMIT) * GR_R);
        gHorizPos.setAttribute("x", GR_CX.toFixed(1));
        gHorizPos.setAttribute("width", w.toFixed(1));
        gHorizNeg.setAttribute("width", "0");
      }} else {{
        const w = Math.min(GR_R, (Math.abs(latFelt) / G_LIMIT) * GR_R);
        gHorizNeg.setAttribute("x", (GR_CX - w).toFixed(1));
        gHorizNeg.setAttribute("width", w.toFixed(1));
        gHorizPos.setAttribute("width", "0");
      }}

      // Unified Lap Clock + Distance + Sector Pebbles + Matching OB & PB Delta Pebbles Underneath
      lapClockNow.textContent = fmtClock(s.t);
      lapDistNow.textContent = `${{Math.round(s.d).toLocaleString()}}`;
      const nowPerf = performance.now();
      sectors.forEach((sec) => {{
        const elSet = secEls[sec.num];
        const node = sectorNodes[sec.num];
        const completed = sec.num < 3 ? (s.t >= sec.tEnd) : (s.t >= LAP_DUR - 0.15 || nowPerf < lapWrappedFinishUntil);
        const inSec = s.t >= sec.tStart && !completed;
        if (elSet) {{
          if (completed) {{
            elSet.btn.className = `sec-pebble done-${{sec.status}}`;
            elSet.val.textContent = sec.duration.toFixed(3);
            elSet.obPeb.classList.add("show");
            elSet.pbPeb.classList.add("show");
            elSet.obVal.textContent = fmtDelta(sec.deltaOverallBest);
            elSet.pbVal.textContent = fmtDelta(sec.deltaPersonalBest);
          }} else if (inSec) {{
            elSet.btn.className = "sec-pebble active";
            elSet.val.textContent = Math.max(0, s.t - sec.tStart).toFixed(2);
            elSet.obPeb.classList.remove("show");
            elSet.pbPeb.classList.remove("show");
            elSet.obVal.textContent = "-.---";
            elSet.pbVal.textContent = "-.---";
          }} else {{
            elSet.btn.className = "sec-pebble";
            elSet.val.textContent = "--.---";
            elSet.obPeb.classList.remove("show");
            elSet.pbPeb.classList.remove("show");
            elSet.obVal.textContent = "-.---";
            elSet.pbVal.textContent = "-.---";
          }}
        }}
        if (node) {{
          const nearCross = Math.abs(s.t - sec.tEnd) < 1.35 || (sec.num === 3 && nowPerf < lapWrappedFinishUntil);
          node.beamGlow.setAttribute("opacity", nearCross ? "0.75" : completed ? "0.28" : "0.0");
          node.beam.setAttribute("stroke", (nearCross || completed) ? node.col : "#f5f5f7");
        }}
      }});

      // Stage animated car + comet trail (plus animated Ghost B car in H2H Compare mode)
      carCore.setAttribute("cx", s.x); carCore.setAttribute("cy", s.y);
      carGlow.setAttribute("cx", s.x); carGlow.setAttribute("cy", s.y);
      carPulse.setAttribute("cx", s.x); carPulse.setAttribute("cy", s.y);
      const trailStart = Math.max(0, s.idx - 16);
      const tPts = samples.slice(trailStart, s.idx + 1).map((p) => `${{p.x}},${{p.y}}`);
      tPts.push(`${{s.x.toFixed(1)}},${{s.y.toFixed(1)}}`);
      trailPath.setAttribute("points", tPts.join(" "));

      if (compareEnabled && GHOST_DATA && ghostCore) {{
        const gs = sampleGhostAtTime(s.t);
        if (gs) {{
          ghostCore.setAttribute("cx", gs.x); ghostCore.setAttribute("cy", gs.y);
          ghostGlow.setAttribute("cx", gs.x); ghostGlow.setAttribute("cy", gs.y);
          const gArr = GHOST_DATA.samples;
          const gStart = Math.max(0, gs.idx - 14);
          const gtPts = gArr.slice(gStart, gs.idx + 1).map((p) => `${{p.x}},${{p.y}}`);
          gtPts.push(`${{gs.x.toFixed(1)}},${{gs.y.toFixed(1)}}`);
          ghostTrailPath.setAttribute("points", gtPts.join(" "));
          if (gVecLineB && gVecDotB && ghostHeatMode !== "a") {{
            const gpB = gToRadar(gs.ax, gs.ay || 0);
            gVecLineB.setAttribute("x2", gpB.cx.toFixed(1));
            gVecLineB.setAttribute("y2", gpB.cy.toFixed(1));
            gVecDotB.setAttribute("cx", gpB.cx.toFixed(1));
            gVecDotB.setAttribute("cy", gpB.cy.toFixed(1));
          }}
        }}
        const gd = deltaAtTime(s.t);
        if (gd && ghostDeltaPillEl) {{
          const ahead = gd.dt <= 0;
          ghostDeltaPillEl.className = `ghost-delta-pill tabular show ${{ahead ? "ahead" : "behind"}}`;
          ghostDeltaPillEl.textContent = `vs ${{GHOST_DATA.meta.driver}} ${{gd.dt > 0 ? "+" : ""}}${{gd.dt.toFixed(3)}}s`;
        }}
      }}

      // Active corner ring highlight on circuit map
      const activeC = corners.find((c) => s.t >= c.tStart && s.t <= c.tEnd);
      Object.entries(cornerNodes).forEach(([cid, nodes]) => {{
        const on = activeC && activeC.id === cid;
        nodes.ring.setAttribute("opacity", on ? "0.35" : "0");
        nodes.dot.setAttribute("r", on ? "12" : "10");
      }});

      // Playhead + Live Dots on Traces (Speed dot matches speed-zone color)
      const px = tx(s.t);
      playheadLine.setAttribute("x1", px); playheadLine.setAttribute("x2", px);
      phDotSpd.setAttribute("cx", px); phDotSpd.setAttribute("cy", sy(s.spd)); phDotSpd.setAttribute("fill", speedColor(s.spd));
      phDotThr.setAttribute("cx", px); phDotThr.setAttribute("cy", py(s.thr));
      phDotGmag.setAttribute("cx", px); phDotGmag.setAttribute("cy", gy(s.gmag));
      if (compareEnabled && phDotSpdGhost && phDotDelta) {{
        const gd = deltaAtTime(s.t);
        if (gd) {{
          phDotSpdGhost.setAttribute("cx", px); phDotSpdGhost.setAttribute("cy", sy(gd.spdB));
          phDotDelta.setAttribute("cx", px); phDotDelta.setAttribute("cy", dy(gd.dt));
          phDotDelta.setAttribute("fill", gd.dt <= 0 ? "#30d158" : "#ff453a");
        }}
      }}
      scrubber.value = s.t.toFixed(2);

      // Drive real-time V6 audio synth quietly under Sound ON/OFF toggle
      synth.update(s, playing && audioEnabled, playbackRate, isGearStep);
    }}

    function stopAudio() {{
      if (samples.length) synth.update(sampleAt(lapTime), false, playbackRate);
    }}

    function syncPlayButtonLabel() {{
      if (playing) {{
        playBtn.textContent = "❚❚ Pause";
      }} else if (lapTime >= LAP_DUR - 0.02) {{
        playBtn.textContent = "↻ Replay";
      }} else {{
        playBtn.textContent = "▶ Play";
      }}
    }}

    function stopPlayback(shouldRenderFinish = false) {{
      playing = false;
      if (rafId !== null) {{
        cancelAnimationFrame(rafId);
        rafId = null;
      }}
      if (shouldRenderFinish && samples.length) {{
        renderFrame(LAP_DUR);
      }}
      stopAudio();
      syncPlayButtonLabel();
    }}

    function togglePlay() {{
      synth.init();
      if (playing) {{
        stopPlayback(false);
        return;
      }}
      if (lapTime >= LAP_DUR - 0.02) {{
        lapTime = 0;
        lastGear = 0;
        lastLapTime = 0;
        lapWrappedFinishUntil = 0;
        if (samples.length) renderFrame(0);
      }}
      playing = true;
      syncPlayButtonLabel();
      lastRaf = performance.now();
      if (rafId === null) {{
        rafId = requestAnimationFrame(tick);
      }}
    }}

    function seekTo(t) {{
      const clamped = Math.max(0, Math.min(LAP_DUR, t));
      lapTime = clamped;
      if (playing && clamped >= LAP_DUR) {{
        stopPlayback(true);
        return;
      }}
      renderFrame(clamped);
      syncPlayButtonLabel();
    }}

    playBtn.addEventListener("click", togglePlay);
    document.getElementById("reset-btn").addEventListener("click", () => {{
      lapWrappedFinishUntil = 0;
      seekTo(0);
    }});
    audioBtn.addEventListener("click", () => {{
      synth.init();
      audioEnabled = !audioEnabled;
      audioBtn.textContent = audioEnabled ? "🔊 Sound: ON" : "🔇 Sound: OFF";
      audioBtn.className = audioEnabled ? "btn sound-on" : "btn";
      const profileTip = synth.getEraLabel();
      audioBtn.title = `${{profileTip}} (Click or press M to mute/unmute)`;
      audioBtn.setAttribute("aria-label", `${{audioEnabled ? "Mute" : "Unmute"}} audio — ${{profileTip}}`);
      if (!audioEnabled) stopAudio();
    }});
    scrubber.addEventListener("input", () => seekTo(parseFloat(scrubber.value) || 0));

    document.querySelectorAll(".rate-btn").forEach((b) => {{
      b.addEventListener("click", () => {{
        playbackRate = parseFloat(b.dataset.rate) || 1;
        document.querySelectorAll(".rate-btn").forEach((x) => x.classList.remove("primary"));
        b.classList.add("primary");
      }});
    }});

    // Pro Keyboard Scrubbing: Space (Play/Pause), Left/Right (±0.25s, Shift ±1s), M (Mute), R (Reset), 1/2/3 (Sectors)
    window.addEventListener("keydown", (e) => {{
      if (e.target.tagName === "INPUT" || e.target.tagName === "BUTTON" || e.target.tagName === "SELECT") return;
      if (e.code === "Space") {{
        e.preventDefault();
        togglePlay();
      }} else if (e.code === "ArrowRight") {{
        e.preventDefault();
        seekTo(lapTime + (e.shiftKey ? 1.0 : 0.25));
      }} else if (e.code === "ArrowLeft") {{
        e.preventDefault();
        seekTo(lapTime - (e.shiftKey ? 1.0 : 0.25));
      }} else if (e.key === "m" || e.key === "M") {{
        audioBtn.click();
      }} else if (e.key === "r" || e.key === "R") {{
        lapWrappedFinishUntil = 0;
        seekTo(0);
      }} else if (e.key === "1" || e.key === "2" || e.key === "3") {{
        const sec = sectors.find((x) => x.num === Number(e.key));
        if (sec) seekTo(sec.num < 3 ? Math.max(0, sec.tEnd - 1.5) : Math.max(0, LAP_DUR - 1.5));
      }}
    }});

    function tick(now) {{
      if (!playing) {{
        rafId = null;
        return;
      }}
      const dt = Math.min(0.1, Math.max(0, (now - lastRaf) / 1000));
      lastRaf = now;
      lapTime += dt * playbackRate;
      if (lapTime >= LAP_DUR) {{
        lapTime = LAP_DUR;
        lapWrappedFinishUntil = 0;
        stopPlayback(true);
        return;
      }}
      renderFrame(lapTime);
      rafId = requestAnimationFrame(tick);
    }}
    mountLapPayload(INITIAL_DATA, false);
    initTelemetryIndex();
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    build_overlay_html()
