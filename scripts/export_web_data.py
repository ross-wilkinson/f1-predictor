"""Merge 2022 FastF1 + 2023-2026 OpenF1 datasets, extract ALL circuit maps/corners, run LOYO Complexity Ladder, and export web/src/data/f1Data.json."""

from __future__ import annotations

import json
import logging
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from f1_predictor.config import PATHS
from f1_predictor.data import FastF1Loader
from f1_predictor.data.openf1_client import OpenF1Client, OpenF1Error
from f1_predictor.features.corners import classify_corner_speed, extract_corner_and_speed_features
from f1_predictor.features.hierarchical import (
    DEFAULT_2022_CALENDAR_ROUNDS,
    DEFAULT_2022_ROUND_NUMS,
    compute_hierarchical_features,
)
from f1_predictor.models import (
    PooledInteractionModel,
    WithinTrackModel,
    compute_order_effect,
    evaluate_models_loyo,
    extract_seat_swap_check,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _slug_circuit(name: str) -> str:
    """Normalize circuit_short_name into canonical circuit_key slug (matches build_full_openf1_dataset)."""
    s = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")
    aliases = {
        "sakhir": "bahrain",
        "monte_carlo": "monaco",
        "spielberg": "austria",
        "red_bull_ring": "austria",
        "silverstone": "silverstone",
        "monza": "monza",
    }
    return aliases.get(s, s)


# Canonical metadata for all 2022-2026 F1 circuits:
#   slug -> {short_name, gp_name (disambiguated), circuit_name, location, country, length_km}
CIRCUIT_INFO_META: dict[str, dict[str, Any]] = {
    "bahrain": {
        "short_name": "Bahrain",
        "gp_name": "Bahrain Grand Prix",
        "circuit_name": "Bahrain International Circuit",
        "location": "Sakhir, Bahrain",
        "country": "Bahrain",
        "length_km": 5.412,
    },
    "jeddah": {
        "short_name": "Jeddah",
        "gp_name": "Saudi Arabian Grand Prix",
        "circuit_name": "Jeddah Corniche Circuit",
        "location": "Jeddah, Saudi Arabia",
        "country": "Saudi Arabia",
        "length_km": 6.174,
    },
    "melbourne": {
        "short_name": "Melbourne",
        "gp_name": "Australian Grand Prix",
        "circuit_name": "Albert Park Circuit",
        "location": "Melbourne, Australia",
        "country": "Australia",
        "length_km": 5.278,
    },
    "shanghai": {
        "short_name": "Shanghai",
        "gp_name": "Chinese Grand Prix",
        "circuit_name": "Shanghai International Circuit",
        "location": "Shanghai, China",
        "country": "China",
        "length_km": 5.451,
    },
    "suzuka": {
        "short_name": "Suzuka",
        "gp_name": "Japanese Grand Prix",
        "circuit_name": "Suzuka International Racing Course",
        "location": "Suzuka, Japan",
        "country": "Japan",
        "length_km": 5.807,
    },
    "baku": {
        "short_name": "Baku",
        "gp_name": "Azerbaijan Grand Prix",
        "circuit_name": "Baku City Circuit",
        "location": "Baku, Azerbaijan",
        "country": "Azerbaijan",
        "length_km": 6.003,
    },
    "miami": {
        "short_name": "Miami",
        "gp_name": "Miami Grand Prix",
        "circuit_name": "Miami International Autodrome",
        "location": "Miami, USA",
        "country": "United States",
        "length_km": 5.412,
    },
    "imola": {
        "short_name": "Imola",
        "gp_name": "Emilia Romagna GP (Imola)",
        "circuit_name": "Autodromo Enzo e Dino Ferrari",
        "location": "Imola, Italy",
        "country": "Italy",
        "length_km": 4.909,
    },
    "monaco": {
        "short_name": "Monaco",
        "gp_name": "Monaco Grand Prix",
        "circuit_name": "Circuit de Monaco",
        "location": "Monte Carlo, Monaco",
        "country": "Monaco",
        "length_km": 3.337,
    },
    "catalunya": {
        "short_name": "Barcelona",
        "gp_name": "Spanish GP (Barcelona)",
        "circuit_name": "Circuit de Barcelona-Catalunya",
        "location": "Montmeló, Spain",
        "country": "Spain",
        "length_km": 4.657,
    },
    "barcelona": {
        "short_name": "Barcelona",
        "gp_name": "Spanish GP (Barcelona)",
        "circuit_name": "Circuit de Barcelona-Catalunya",
        "location": "Montmeló, Spain",
        "country": "Spain",
        "length_km": 4.657,
    },
    "montreal": {
        "short_name": "Montreal",
        "gp_name": "Canadian Grand Prix",
        "circuit_name": "Circuit Gilles Villeneuve",
        "location": "Montréal, Canada",
        "country": "Canada",
        "length_km": 4.361,
    },
    "austria": {
        "short_name": "Austria",
        "gp_name": "Austrian Grand Prix",
        "circuit_name": "Red Bull Ring",
        "location": "Spielberg, Austria",
        "country": "Austria",
        "length_km": 4.318,
    },
    "silverstone": {
        "short_name": "Silverstone",
        "gp_name": "British Grand Prix",
        "circuit_name": "Silverstone Circuit",
        "location": "Silverstone, UK",
        "country": "United Kingdom",
        "length_km": 5.891,
    },
    "hungaroring": {
        "short_name": "Budapest",
        "gp_name": "Hungarian Grand Prix",
        "circuit_name": "Hungaroring",
        "location": "Mogyoród, Hungary",
        "country": "Hungary",
        "length_km": 4.381,
    },
    "spa_francorchamps": {
        "short_name": "Spa",
        "gp_name": "Belgian Grand Prix",
        "circuit_name": "Circuit de Spa-Francorchamps",
        "location": "Stavelot, Belgium",
        "country": "Belgium",
        "length_km": 7.004,
    },
    "zandvoort": {
        "short_name": "Zandvoort",
        "gp_name": "Dutch Grand Prix",
        "circuit_name": "Circuit Zandvoort",
        "location": "Zandvoort, Netherlands",
        "country": "Netherlands",
        "length_km": 4.259,
    },
    "monza": {
        "short_name": "Monza",
        "gp_name": "Italian GP (Monza)",
        "circuit_name": "Autodromo Nazionale Monza",
        "location": "Monza, Italy",
        "country": "Italy",
        "length_km": 5.793,
    },
    "madring": {
        "short_name": "Madrid",
        "gp_name": "Madrid Grand Prix",
        "circuit_name": "Circuito de Madring",
        "location": "Madrid, Spain",
        "country": "Spain",
        "length_km": 5.474,
    },
    "madrid": {
        "short_name": "Madrid",
        "gp_name": "Madrid Grand Prix",
        "circuit_name": "Circuito de Madring",
        "location": "Madrid, Spain",
        "country": "Spain",
        "length_km": 5.474,
    },
    "singapore": {
        "short_name": "Singapore",
        "gp_name": "Singapore Grand Prix",
        "circuit_name": "Marina Bay Street Circuit",
        "location": "Singapore",
        "country": "Singapore",
        "length_km": 4.940,
    },
    "austin": {
        "short_name": "Austin",
        "gp_name": "United States GP (Austin)",
        "circuit_name": "Circuit of the Americas",
        "location": "Austin, USA",
        "country": "United States",
        "length_km": 5.513,
    },
    "mexico_city": {
        "short_name": "Mexico City",
        "gp_name": "Mexico City Grand Prix",
        "circuit_name": "Autódromo Hermanos Rodríguez",
        "location": "Mexico City, Mexico",
        "country": "Mexico",
        "length_km": 4.304,
    },
    "interlagos": {
        "short_name": "Interlagos",
        "gp_name": "São Paulo Grand Prix",
        "circuit_name": "Autódromo José Carlos Pace",
        "location": "São Paulo, Brazil",
        "country": "Brazil",
        "length_km": 4.309,
    },
    "las_vegas": {
        "short_name": "Las Vegas",
        "gp_name": "Las Vegas Grand Prix",
        "circuit_name": "Las Vegas Strip Circuit",
        "location": "Las Vegas, USA",
        "country": "United States",
        "length_km": 6.201,
    },
    "lusail": {
        "short_name": "Lusail",
        "gp_name": "Qatar Grand Prix",
        "circuit_name": "Lusail International Circuit",
        "location": "Lusail, Qatar",
        "country": "Qatar",
        "length_km": 5.419,
    },
    "yas_marina": {
        "short_name": "Abu Dhabi",
        "gp_name": "Abu Dhabi Grand Prix",
        "circuit_name": "Yas Marina Circuit",
        "location": "Abu Dhabi, UAE",
        "country": "United Arab Emirates",
        "length_km": 5.281,
    },
    "yas_marina_circuit": {
        "short_name": "Abu Dhabi",
        "gp_name": "Abu Dhabi Grand Prix",
        "circuit_name": "Yas Marina Circuit",
        "location": "Abu Dhabi, UAE",
        "country": "United Arab Emirates",
        "length_km": 5.281,
    },
    "kuala_lumpur": {
        "short_name": "Sepang",
        "gp_name": "Malaysian GP (Sepang)",
        "circuit_name": "Sepang International Circuit",
        "location": "Kuala Lumpur, Malaysia",
        "country": "Malaysia",
        "length_km": 5.543,
    },
}


def _resolve_circuit_meta(
    ckey: str,
    *,
    fallback_short: str | None = None,
    fallback_circuit: str | None = None,
    fallback_loc: str | None = None,
    fallback_country: str | None = None,
) -> dict[str, Any]:
    if ckey in CIRCUIT_INFO_META:
        return CIRCUIT_INFO_META[ckey]
    default_short = fallback_short or ckey.replace("_", " ").title()
    default_country = fallback_country or ""
    default_loc = fallback_loc or (f"{default_short}, {default_country}".strip(", ") or default_short)
    return {
        "short_name": default_short,
        "gp_name": f"{default_short} Grand Prix",
        "circuit_name": fallback_circuit or f"{default_short} Circuit",
        "location": default_loc,
        "country": default_country,
        "length_km": None,
    }


def _clean_val(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (np.floating, float)):
        return None if not math.isfinite(float(v)) else round(float(v), 4)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if pd.isna(v):
        return None
    return str(v)


def _compute_4regime_distance(car_d: np.ndarray, car_s: np.ndarray) -> dict[str, float]:
    """Compute 4-regime distance shares rounded to 4 decimals with exact sum == 1.0."""
    valid_ds = np.isfinite(car_d) & np.isfinite(car_s)
    car_d, car_s = car_d[valid_ds], car_s[valid_ds]
    if len(car_d) == 0:
        return {
            "pct_slow_distance": 0.0,
            "pct_medium_distance": 0.0,
            "pct_fast_distance": 0.0,
            "pct_straight_distance": 1.0,
        }
    dd = np.diff(car_d, prepend=car_d[0]) if len(car_d) > 1 else np.ones_like(car_d)
    dd = np.clip(dd, 0.0, 250.0)
    tot_d = float(dd.sum())
    if tot_d <= 0.0:
        return {
            "pct_slow_distance": 0.0,
            "pct_medium_distance": 0.0,
            "pct_fast_distance": 0.0,
            "pct_straight_distance": 1.0,
        }
    raw = [
        float(dd[car_s < 130.0].sum()) / tot_d,
        float(dd[(car_s >= 130.0) & (car_s <= 210.0)].sum()) / tot_d,
        float(dd[(car_s > 210.0) & (car_s <= 275.0)].sum()) / tot_d,
        float(dd[car_s > 275.0].sum()) / tot_d,
    ]
    # Largest-remainder allocation in 1e-4 units guarantees sum == 1.0000 exactly
    scaled = [v * 10000.0 for v in raw]
    floors = [int(math.floor(x)) for x in scaled]
    rem = 10000 - sum(floors)
    order = sorted(range(4), key=lambda i: scaled[i] - floors[i], reverse=True)
    for i in range(max(0, rem)):
        floors[order[i % 4]] += 1
    return {
        "pct_slow_distance": round(floors[0] / 10000.0, 4),
        "pct_medium_distance": round(floors[1] / 10000.0, 4),
        "pct_fast_distance": round(floors[2] / 10000.0, 4),
        "pct_straight_distance": round(floors[3] / 10000.0, 4),
    }


def _extract_fastf1_core_maps(loader: FastF1Loader) -> dict[str, dict[str, Any]]:
    """Extract real normalized XY track outline, speed trace, and classified corners from cached 2022 FastF1."""
    circuit_events = [
        ("bahrain", 2022, "Bahrain", "Bahrain International Circuit", "Sakhir, Bahrain"),
        ("monaco", 2022, "Monaco", "Circuit de Monaco", "Monte Carlo, Monaco"),
        ("austria", 2022, "Austria", "Red Bull Ring", "Spielberg, Austria"),
        ("silverstone", 2022, "Silverstone", "Silverstone Circuit", "Silverstone, UK"),
        ("monza", 2022, "Monza", "Autodromo Nazionale Monza", "Monza, Italy"),
    ]
    maps: dict[str, dict[str, Any]] = {}

    for ckey, year, ev, full_name, city in circuit_events:
        sess = loader.load_session(year, ev, "FP3" if ckey != "austria" else "FP1", telemetry=True)
        corners_df, track_len = loader.extract_circuit_corners(sess)
        drv_tel = loader.extract_driver_representative_telemetry(sess, top_n_laps=1)
        corner_res = extract_corner_and_speed_features(corners_df, drv_tel, track_len)
        cat = corner_res.corner_catalog

        fastest = sess.laps.pick_fastest()
        car = fastest.get_car_data().add_distance()
        tel = fastest.get_telemetry().dropna(subset=["X", "Y", "Distance", "Speed"]).reset_index(drop=True)

        step_xy = max(1, len(tel) // 220)
        sub_xy = tel.iloc[::step_xy].copy()
        xs = sub_xy["X"].to_numpy(dtype=float)
        ys = sub_xy["Y"].to_numpy(dtype=float)
        c_xs = cat["X"].dropna().to_numpy(dtype=float) if "X" in cat.columns else xs
        c_ys = cat["Y"].dropna().to_numpy(dtype=float) if "Y" in cat.columns else ys
        min_x, max_x = float(min(xs.min(), c_xs.min())), float(max(xs.max(), c_xs.max()))
        min_y, max_y = float(min(ys.min(), c_ys.min())), float(max(ys.max(), c_ys.max()))

        span_x, span_y = max(max_x - min_x, 1.0), max(max_y - min_y, 1.0)
        pad = 38.0
        w, h = 600.0 - 2 * pad, 380.0 - 2 * pad
        scale = min(w / span_x, h / span_y)
        off_x = pad + (w - span_x * scale) / 2.0
        off_y = pad + (h - span_y * scale) / 2.0

        def to_svg(x_val: float, y_val: float) -> tuple[float, float]:
            return round(off_x + (x_val - min_x) * scale, 1), round(380.0 - (off_y + (y_val - min_y) * scale), 1)

        track_points = [
            {
                "x": to_svg(float(row["X"]), float(row["Y"]))[0],
                "y": to_svg(float(row["X"]), float(row["Y"]))[1],
                "d": round(float(row["Distance"]), 1),
                "speed": round(float(row["Speed"]), 1),
                "throttle": round(float(row.get("Throttle", 0.0)), 0),
                "brake": 1 if bool(row.get("Brake", False)) else 0,
            }
            for _, row in sub_xy.iterrows()
        ]

        step_tr = max(1, len(car) // 140)
        trace_points = [
            {
                "distance": int(round(float(row["Distance"]))),
                "speed": round(float(row["Speed"]), 1),
                "throttle": int(round(float(row.get("Throttle", 0.0)))),
                "brake": 100 if bool(row.get("Brake", False)) else 0,
            }
            for _, row in car.iloc[::step_tr].iterrows()
        ]

        dist_shares = _compute_4regime_distance(
            pd.to_numeric(car["Distance"], errors="coerce").to_numpy(dtype=float),
            pd.to_numeric(car["Speed"], errors="coerce").to_numpy(dtype=float),
        )

        corners_list = []
        for _, crow in cat.iterrows():
            sx, sy = (
                to_svg(float(crow["X"]), float(crow["Y"]))
                if pd.notna(crow.get("X")) and pd.notna(crow.get("Y"))
                else (300.0, 190.0)
            )
            med_spd = float(crow["median_apex_speed_kmh"]) if pd.notna(crow.get("median_apex_speed_kmh")) else 150.0
            regime = str(crow["regime"]) if pd.notna(crow.get("regime")) else classify_corner_speed(med_spd)
            corners_list.append(
                {
                    "id": str(crow["CornerId"]),
                    "number": int(crow["Number"]),
                    "distance": round(float(crow["Distance"]), 1),
                    "entryDistance": round(float(crow.get("entry_distance_m", float(crow["Distance"]) - 50.0)), 1),
                    "exitDistance": round(float(crow.get("exit_distance_m", float(crow["Distance"]) + 50.0)), 1),
                    "medianApexSpeed": round(med_spd, 1),
                    "regime": regime,
                    "x": sx,
                    "y": sy,
                }
            )

        fp_clean = {k: _clean_val(v) for k, v in corner_res.track_fingerprint.items()}
        fp_clean.update(dist_shares)
        cmeta = _resolve_circuit_meta(
            ckey,
            fallback_short=ckey.title(),
            fallback_circuit=full_name,
            fallback_loc=city,
        )
        maps[ckey] = {
            "circuitKey": ckey,
            "name": cmeta["circuit_name"],
            "shortName": cmeta["short_name"],
            "gpName": cmeta["gp_name"],
            "location": cmeta["location"],
            "country": cmeta["country"],
            "trackLengthM": round(float(track_len), 0),
            "fastestLapDriver": str(fastest["Driver"]),
            "fingerprint": fp_clean,
            "outline": track_points,
            "speedTrace": trace_points,
            "corners": corners_list,
        }
    return maps


def _is_valid_circuit_map(cmap: Any) -> bool:
    if not isinstance(cmap, dict):
        return False
    outline = cmap.get("outline") or []
    trace = cmap.get("speedTrace") or []
    corners = cmap.get("corners") or []
    fp = cmap.get("fingerprint") or {}
    if len(outline) < 20 or len(trace) < 20 or len(corners) < 1:
        return False
    dist_sum = sum(
        float(fp.get(k) or 0.0)
        for k in (
            "pct_slow_distance",
            "pct_medium_distance",
            "pct_fast_distance",
            "pct_straight_distance",
        )
    )
    if abs(dist_sum - 1.0) > 0.002:
        return False
    return True


def _refresh_circuit_meta(cmap: dict[str, Any], ckey: str) -> dict[str, Any]:
    cmeta = _resolve_circuit_meta(
        ckey,
        fallback_short=cmap.get("shortName"),
        fallback_circuit=cmap.get("name"),
        fallback_loc=cmap.get("location"),
        fallback_country=cmap.get("country"),
    )
    cmap["circuitKey"] = ckey
    cmap["name"] = cmeta["circuit_name"]
    cmap["shortName"] = cmeta["short_name"]
    cmap["gpName"] = cmeta["gp_name"]
    cmap["location"] = cmeta["location"]
    cmap["country"] = cmeta["country"]
    return cmap


def _extract_openf1_circuit_map(
    client: OpenF1Client,
    ckey: str,
    sessions_all: pd.DataFrame,
    completed_pairs: set[tuple[int, str]] | None = None,
) -> dict[str, Any] | None:
    """Extract real 2D track outline, detected corners, speed trace & 100% 4-regime distance bar from 1 OpenF1 lap."""
    cache_file = client.cache_dir / f"circuit_map_v1_{ckey}.json"
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if _is_valid_circuit_map(cached):
                return _refresh_circuit_meta(cached, ckey)
        except Exception:
            pass

    cand = sessions_all[sessions_all["circuit_key"] == ckey].copy()
    if len(cand) == 0:
        return None
    if "is_cancelled" in cand.columns:
        cand = cand[~cand["is_cancelled"].fillna(False).astype(bool)]
    if completed_pairs:
        matched_completed = cand[
            cand.apply(lambda r: (int(r["year"]), str(r["circuit_key"])) in completed_pairs, axis=1)
        ]
        if len(matched_completed) > 0:
            cand = matched_completed

    session_priority = {
        "Qualifying": 0,
        "Sprint Qualifying": 1,
        "Sprint Shootout": 2,
        "Practice 3": 3,
        "Practice 2": 4,
        "Practice 1": 5,
        "Race": 6,
    }
    cand = cand[cand["session_name"].isin(session_priority)].copy()
    if len(cand) == 0:
        return None
    cand["sess_prio"] = cand["session_name"].map(session_priority)
    cand = cand.sort_values(["sess_prio", "year"], ascending=[True, False])

    for _, srow in cand.iterrows():
        sk = int(srow["session_key"])
        try:
            laps_df = client.get_laps(sk)
            drivers_df = client.get_drivers(sk)
        except OpenF1Error:
            continue
        if len(laps_df) == 0:
            continue
        laps_df = laps_df.copy()
        laps_df["lap_duration"] = pd.to_numeric(laps_df.get("lap_duration"), errors="coerce")
        if "is_pit_out_lap" in laps_df.columns:
            laps_df = laps_df[~laps_df["is_pit_out_lap"].fillna(False).astype(bool)]
        valid = laps_df.dropna(subset=["lap_duration", "date_start", "driver_number"])
        valid = valid[(valid["lap_duration"] >= 50.0) & (valid["lap_duration"] <= 170.0)]
        if len(valid) == 0:
            continue

        # Try top 5 fastest clean laps until we get valid car_data + location
        for _, best in valid.sort_values("lap_duration").head(5).iterrows():
            dn = int(best["driver_number"])
            dur = float(best["lap_duration"])
            t0 = pd.to_datetime(best["date_start"], utc=True, errors="coerce")
            if pd.isna(t0):
                continue
            t1 = t0 + pd.Timedelta(seconds=dur)
            fmt = "%Y-%m-%dT%H:%M:%S.%fZ"
            q = (
                f"session_key={sk}&driver_number={dn}"
                f"&date>={(t0 - pd.Timedelta(seconds=0.3)).strftime(fmt)}"
                f"&date<={(t1 + pd.Timedelta(seconds=0.3)).strftime(fmt)}"
            )
            cd_rows = None
            loc_rows = None
            for attempt in range(3):
                try:
                    cd_rows = client._get("car_data", raw_query=q)
                    loc_rows = client._get("location", raw_query=q)
                    break
                except OpenF1Error as exc:
                    if attempt < 2:
                        wait = 12.0 * (attempt + 1)
                        logger.warning("Retrying OpenF1 map query for %s after pause (%.0fs): %s", ckey, wait, exc)
                        time.sleep(wait)
                    else:
                        cd_rows, loc_rows = None, None
            if not cd_rows or not loc_rows or len(cd_rows) < 60 or len(loc_rows) < 60:
                continue

            cd = pd.DataFrame(cd_rows)
            cd["ts"] = pd.to_datetime(cd["date"], utc=True, errors="coerce")
            cd["Speed"] = pd.to_numeric(cd["speed"], errors="coerce")
            cd["Throttle"] = pd.to_numeric(cd.get("throttle", 0), errors="coerce").fillna(0.0)
            cd["Brake"] = (pd.to_numeric(cd.get("brake", 0), errors="coerce").fillna(0.0) > 0).astype(int)
            cd = cd.dropna(subset=["ts", "Speed"]).sort_values("ts").reset_index(drop=True)
            cd["t_sec"] = (cd["ts"] - t0).dt.total_seconds()
            cd = cd[(cd["t_sec"] >= -0.1) & (cd["t_sec"] <= dur + 0.1)].drop_duplicates(subset=["t_sec"]).reset_index(drop=True)
            if len(cd) < 60 or float(cd["Speed"].max()) < 150.0:
                continue

            loc = pd.DataFrame(loc_rows)
            loc["ts"] = pd.to_datetime(loc["date"], utc=True, errors="coerce")
            loc["x"] = pd.to_numeric(loc["x"], errors="coerce")
            loc["y"] = pd.to_numeric(loc["y"], errors="coerce")
            loc = loc.dropna(subset=["ts", "x", "y"]).sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)
            loc["t_sec"] = (loc["ts"] - t0).dt.total_seconds()
            if len(loc) < 60 or float(loc["t_sec"].min()) > 5.0 or float(loc["t_sec"].max()) < dur - 5.0:
                continue

            t_cd = cd["t_sec"].to_numpy(dtype=float)
            spd = cd["Speed"].to_numpy(dtype=float)
            dt = np.diff(t_cd, prepend=t_cd[0])
            dist = np.cumsum((spd / 3.6) * np.clip(dt, 0.0, 1.5))
            track_len = float(dist[-1])
            if track_len < 2500.0 or track_len > 8000.0:
                continue

            xs_all = np.interp(t_cd, loc["t_sec"].to_numpy(dtype=float), loc["x"].to_numpy(dtype=float))
            ys_all = np.interp(t_cd, loc["t_sec"].to_numpy(dtype=float), loc["y"].to_numpy(dtype=float))

            min_x, max_x = float(xs_all.min()), float(xs_all.max())
            min_y, max_y = float(ys_all.min()), float(ys_all.max())
            if (max_x - min_x) < 100.0 and (max_y - min_y) < 100.0:
                continue
            span_x, span_y = max(max_x - min_x, 1.0), max(max_y - min_y, 1.0)
            pad = 38.0
            w, h = 600.0 - 2 * pad, 380.0 - 2 * pad
            scale = min(w / span_x, h / span_y)
            off_x = pad + (w - span_x * scale) / 2.0
            off_y = pad + (h - span_y * scale) / 2.0

            def to_svg(xv: float, yv: float) -> tuple[float, float]:
                return round(off_x + (xv - min_x) * scale, 1), round(380.0 - (off_y + (yv - min_y) * scale), 1)

            step_xy = max(1, len(cd) // 180)
            xy_indices = list(range(0, len(cd), step_xy))
            if xy_indices[-1] != len(cd) - 1:
                xy_indices.append(len(cd) - 1)
            track_points = []
            for i_pt in xy_indices:
                sx, sy = to_svg(float(xs_all[i_pt]), float(ys_all[i_pt]))
                track_points.append(
                    {
                        "x": sx,
                        "y": sy,
                        "d": round(float(dist[i_pt]), 1),
                        "speed": round(float(spd[i_pt]), 1),
                        "throttle": int(round(float(cd["Throttle"].iloc[i_pt]))),
                        "brake": int(cd["Brake"].iloc[i_pt]),
                    }
                )

            step_tr = max(1, len(cd) // 140)
            tr_indices = list(range(0, len(cd), step_tr))
            if tr_indices[-1] != len(cd) - 1:
                tr_indices.append(len(cd) - 1)
            trace_points = [
                {
                    "distance": int(round(float(dist[i_pt]))),
                    "speed": round(float(spd[i_pt]), 1),
                    "throttle": int(round(float(cd["Throttle"].iloc[i_pt]))),
                    "brake": 100 if int(cd["Brake"].iloc[i_pt]) else 0,
                }
                for i_pt in tr_indices
            ]

            dist_shares = _compute_4regime_distance(dist, spd)

            # Data-driven corner detection on 10m uniform distance grid via local speed minima
            d_grid = np.arange(0.0, track_len, 10.0)
            spd_grid = np.interp(d_grid, dist, spd)
            spd_smooth = gaussian_filter1d(spd_grid, sigma=1.6)
            peaks, _ = find_peaks(-spd_smooth, prominence=18.0, distance=11)
            if len(peaks) == 0:
                peaks, _ = find_peaks(-spd_smooth, prominence=10.0, distance=8)
            corners_list: list[dict[str, Any]] = []
            peak_dists = [float(d_grid[p]) for p in peaks]
            for idx_c, p_idx in enumerate(peaks):
                d_apex = float(d_grid[p_idx])
                v_apex = float(spd_grid[p_idx])
                prev_mid = (peak_dists[idx_c - 1] + d_apex) / 2.0 if idx_c > 0 else 0.0
                next_mid = (d_apex + peak_dists[idx_c + 1]) / 2.0 if idx_c + 1 < len(peak_dists) else track_len
                ent_d = max(prev_mid, d_apex - 115.0)
                ext_d = min(next_mid, d_apex + 95.0)
                raw_i = int(np.argmin(np.abs(dist - d_apex)))
                sx, sy = to_svg(float(xs_all[raw_i]), float(ys_all[raw_i]))
                corners_list.append(
                    {
                        "id": str(idx_c + 1),
                        "number": idx_c + 1,
                        "distance": round(d_apex, 1),
                        "entryDistance": round(ent_d, 1),
                        "exitDistance": round(ext_d, 1),
                        "medianApexSpeed": round(v_apex, 1),
                        "regime": classify_corner_speed(v_apex),
                        "x": sx,
                        "y": sy,
                    }
                )

            n_c = max(len(corners_list), 1)
            n_slow = sum(1 for c in corners_list if c["regime"] == "slow")
            n_med = sum(1 for c in corners_list if c["regime"] == "medium")
            n_fast = sum(1 for c in corners_list if c["regime"] == "fast")
            mean_apex = float(np.mean([c["medianApexSpeed"] for c in corners_list])) if corners_list else 160.0

            d_hit = drivers_df[drivers_df["driver_number"] == dn] if len(drivers_df) > 0 else pd.DataFrame()
            drv_code = str(d_hit.iloc[0].get("name_acronym", dn)) if len(d_hit) > 0 else str(dn)

            cmeta = _resolve_circuit_meta(
                ckey,
                fallback_short=str(srow.get("circuit_short_name") or "").strip() or None,
                fallback_loc=f"{srow.get('location', '')}, {srow.get('country_name', '')}".strip(", ") or None,
                fallback_country=str(srow.get("country_name") or "").strip() or None,
            )

            fp = {
                "pct_slow_corners": round(n_slow / n_c, 4),
                "pct_medium_corners": round(n_med / n_c, 4),
                "pct_fast_corners": round(n_fast / n_c, 4),
                "straight_fraction": dist_shares["pct_straight_distance"],
                "corners_per_km": round(len(corners_list) / (track_len / 1000.0), 4),
                "n_corners": len(corners_list),
                "mean_apex_speed_kmh": round(mean_apex, 1),
                **dist_shares,
            }
            cmap = {
                "circuitKey": ckey,
                "name": cmeta["circuit_name"],
                "shortName": cmeta["short_name"],
                "gpName": cmeta["gp_name"],
                "location": cmeta["location"],
                "country": cmeta["country"],
                "trackLengthM": round(track_len, 0),
                "fastestLapDriver": drv_code,
                "fingerprint": fp,
                "outline": track_points,
                "speedTrace": trace_points,
                "corners": corners_list,
            }
            if _is_valid_circuit_map(cmap):
                try:
                    cache_file.parent.mkdir(parents=True, exist_ok=True)
                    tmp_file = cache_file.with_suffix(".tmp")
                    tmp_file.write_text(json.dumps(cmap, separators=(",", ":")), encoding="utf-8")
                    tmp_file.replace(cache_file)
                except Exception as exc:
                    logger.warning("Could not write circuit map cache %s: %s", cache_file, exc)
                logger.info(
                    "  [OpenF1 Map] %-18s %4.0fm %2d corners | %2.0f%%S %2.0f%%M %2.0f%%F %2.0f%%St",
                    ckey,
                    track_len,
                    len(corners_list),
                    dist_shares["pct_slow_distance"] * 100,
                    dist_shares["pct_medium_distance"] * 100,
                    dist_shares["pct_fast_distance"] * 100,
                    dist_shares["pct_straight_distance"] * 100,
                )
                return cmap
    return None


def _merge_datasets() -> pd.DataFrame:
    """Merge 2022 FastF1 (with corner speeds) + full 2023-2026 OpenF1 dataset + optional corner speed parquet."""
    base_path = PATHS.processed_dir / "f1_weekend_dataset.parquet"
    openf1_path = PATHS.processed_dir / "f1_openf1_2023_2026.parquet"
    corner_speeds_path = PATHS.processed_dir / "openf1_driver_corner_speeds.parquet"
    base_df = pd.read_parquet(base_path) if base_path.exists() else pd.DataFrame()

    corner_cols = [
        "slow_corner_delta",
        "medium_corner_delta",
        "fast_corner_delta",
        "top_speed_delta",
        "full_throttle_pct_delta",
    ]

    if openf1_path.exists():
        of1_df = pd.read_parquet(openf1_path)
    else:
        of1_df = pd.DataFrame()

    if len(of1_df) > 0 and len(base_df) > 0:
        # Preserve existing 2022 rows in full, plus carry over any 2023+ corner-speed columns onto matching OpenF1 rows
        keep_2022 = base_df[base_df["year"] == 2022].copy()
        avail_cc = [c for c in corner_cols if c in base_df.columns]
        if avail_cc:
            carry = (
                base_df[base_df["year"] >= 2023][["year", "circuit_key", "Driver"] + avail_cc]
                .dropna(subset=avail_cc, how="all")
                .drop_duplicates(subset=["year", "circuit_key", "Driver"])
            )
            of1_df = of1_df.drop(columns=[c for c in avail_cc if c in of1_df.columns], errors="ignore")
            of1_df = of1_df.merge(carry, on=["year", "circuit_key", "Driver"], how="left")
        merged = pd.concat([keep_2022, of1_df], ignore_index=True, sort=False)
    elif len(of1_df) > 0:
        merged = of1_df.copy()
    else:
        merged = base_df.copy()

    merged = merged.drop_duplicates(subset=["year", "circuit_key", "Driver"], keep="last").reset_index(drop=True)

    # Automatically merge OpenF1 driver corner speeds when cached, filling ONLY nulls without overwriting FastF1 values
    if corner_speeds_path.exists() and len(merged) > 0:
        cs_df = pd.read_parquet(corner_speeds_path)
        avail_cs = [c for c in corner_cols if c in cs_df.columns]
        req_keys = {"year", "circuit_key", "Driver"}
        if avail_cs and req_keys.issubset(cs_df.columns):
            cs_clean = cs_df[["year", "circuit_key", "Driver"] + avail_cs].copy()
            cs_clean["year"] = pd.to_numeric(cs_clean["year"], errors="coerce").astype("Int64")
            cs_clean["circuit_key"] = cs_clean["circuit_key"].astype(str)
            cs_clean["Driver"] = cs_clean["Driver"].astype(str)
            cs_clean = cs_clean.dropna(subset=["year"]).drop_duplicates(subset=["year", "circuit_key", "Driver"])
            cs_clean["year"] = cs_clean["year"].astype(int)

            merged["year"] = pd.to_numeric(merged["year"], errors="coerce").astype(int)
            merged["circuit_key"] = merged["circuit_key"].astype(str)
            merged["Driver"] = merged["Driver"].astype(str)

            rename_cs = {c: f"{c}__of1cs" for c in avail_cs}
            merged = merged.merge(
                cs_clean.rename(columns=rename_cs),
                on=["year", "circuit_key", "Driver"],
                how="left",
            )
            for col in avail_cs:
                src_col = f"{col}__of1cs"
                if col in merged.columns:
                    merged[col] = merged[col].combine_first(merged[src_col])
                else:
                    merged[col] = merged[src_col]
            merged = merged.drop(columns=list(rename_cs.values()))

    return merged


def _load_cached_sessions_by_year(client: OpenF1Client, years: list[int]) -> dict[int, pd.DataFrame]:
    """Load OpenF1 session tables from disk cache (or client) keyed by year."""
    out: dict[int, pd.DataFrame] = {}
    for yr in years:
        try:
            sdf = client.get_sessions(yr)
            if len(sdf) > 0:
                out[yr] = sdf
        except OpenF1Error as exc:
            logger.warning("Could not load sessions via client for %d: %s", yr, exc)

    missing = [yr for yr in years if yr not in out]
    if missing:
        for p in sorted(client.cache_dir.glob("sessions_*.json")):
            try:
                rows = json.loads(p.read_text(encoding="utf-8"))
                if not isinstance(rows, list) or not rows:
                    continue
                sdf = pd.DataFrame(rows)
                if "year" in sdf.columns and "session_name" in sdf.columns:
                    yr_val = int(pd.to_numeric(sdf["year"], errors="coerce").dropna().iloc[0])
                    if yr_val in missing and "Race" in set(sdf["session_name"].astype(str)):
                        out[yr_val] = sdf
            except Exception:
                continue
    return out


def _assign_chronological_rounds(df: pd.DataFrame, client: OpenF1Client) -> pd.DataFrame:
    """Assign exact chronological `round_num` (1..N within year) and `calendar_round`."""
    out = df.copy()
    years_2023_plus = sorted(int(y) for y in out["year"].dropna().unique() if int(y) >= 2023)
    sessions_by_year = _load_cached_sessions_by_year(client, years_2023_plus)

    round_num_map: dict[tuple[int, str], int] = {
        (2022, ckey): rnum for ckey, rnum in DEFAULT_2022_ROUND_NUMS.items()
    }
    cal_round_map: dict[tuple[int, str], int] = {
        (2022, ckey): cr for ckey, cr in DEFAULT_2022_CALENDAR_ROUNDS.items()
    }

    for yr in years_2023_plus:
        ds_keys = set(out[out["year"].astype(int) == yr]["circuit_key"].astype(str).unique())
        sdf = sessions_by_year.get(yr, pd.DataFrame())
        ordered_keys: list[str] = []
        cal_map_yr: dict[str, int] = {}
        if len(sdf) > 0 and "session_name" in sdf.columns and "date_start" in sdf.columns:
            work = sdf.copy()
            if "is_cancelled" in work.columns:
                work = work[~work["is_cancelled"].fillna(False).astype(bool)]
            races = work[work["session_name"].astype(str) == "Race"].copy()
            races["ckey"] = races.apply(
                lambda r: _slug_circuit(str(r.get("circuit_short_name") or r.get("location") or "")),
                axis=1,
            )
            races["dt"] = pd.to_datetime(races["date_start"], utc=True, errors="coerce")
            races = races.dropna(subset=["dt"]).sort_values("dt").drop_duplicates("ckey")
            for idx_cal, (_, rrow) in enumerate(races.iterrows(), start=1):
                ck = str(rrow["ckey"])
                cal_map_yr[ck] = idx_cal
                if ck in ds_keys:
                    ordered_keys.append(ck)

        # Append any unmatched dataset keys deterministically after official calendar entries
        for ck in sorted(ds_keys - set(ordered_keys)):
            ordered_keys.append(ck)

        for idx_rn, ck in enumerate(ordered_keys, start=1):
            round_num_map[(yr, ck)] = idx_rn
            cal_round_map[(yr, ck)] = cal_map_yr.get(ck, idx_rn)

    rnums: list[int] = []
    crounds: list[int] = []
    for yr, ck in zip(out["year"].astype(int), out["circuit_key"].astype(str)):
        rnums.append(round_num_map.get((yr, ck), 1))
        crounds.append(cal_round_map.get((yr, ck), 1))

    out["round_num"] = rnums
    out["calendar_round"] = crounds
    out["round_number"] = crounds
    return out


def export_all() -> Path:
    df = _merge_datasets()
    loader = FastF1Loader(PATHS.cache_dir)
    client = OpenF1Client(min_interval=0.65, max_retries=8)

    print(f"1/4 Extracting real circuit SVG track maps for all {df['circuit_key'].nunique()} circuits...")
    circuits = _extract_fastf1_core_maps(loader)

    missing_keys = sorted(set(df["circuit_key"].astype(str).unique()) - set(circuits.keys()))
    if missing_keys:
        completed_pairs = {
            (int(yr), str(ck))
            for yr, ck in df[["year", "circuit_key"]].drop_duplicates().itertuples(index=False)
        }
        s_frames = []
        for yr in sorted(int(y) for y in df["year"].unique() if int(y) >= 2023):
            try:
                sdf = client.get_sessions(yr)
                if len(sdf) > 0:
                    sdf = sdf.copy()
                    sdf["year"] = yr
                    sdf["circuit_key"] = sdf.apply(
                        lambda r: _slug_circuit(str(r.get("circuit_short_name") or r.get("location") or "")),
                        axis=1,
                    )
                    s_frames.append(sdf)
            except OpenF1Error as exc:
                logger.warning("Failed to fetch sessions for %d: %s", yr, exc)
        sessions_all = pd.concat(s_frames, ignore_index=True) if s_frames else pd.DataFrame()
        for ckey in missing_keys:
            cmap = _extract_openf1_circuit_map(client, ckey, sessions_all, completed_pairs=completed_pairs)
            if cmap is not None:
                circuits[ckey] = cmap

    unmapped = sorted(set(df["circuit_key"].astype(str).unique()) - set(circuits.keys()))
    if unmapped:
        raise RuntimeError(f"Failed to extract valid 2D track map & corner geometry for circuits: {unmapped}")

    for ckey, cinfo in circuits.items():
        if not _is_valid_circuit_map(cinfo):
            raise RuntimeError(f"Circuit map validation failed for '{ckey}'")

    # Stamp real circuit fingerprint columns onto every row of the merged dataset so PooledInteractionModel has 100% coverage!
    fp_cols = ["pct_slow_corners", "pct_medium_corners", "pct_fast_corners", "straight_fraction", "corners_per_km"]
    for col in fp_cols:
        fp_map = {ck: cm["fingerprint"].get(col) for ck, cm in circuits.items()}
        mapped = df["circuit_key"].map(fp_map)
        if col in df.columns:
            df[col] = df[col].combine_first(mapped)
        else:
            df[col] = mapped

    # Assign exact chronological round_num + calendar_round and compute causal hierarchical rolling priors
    df = _assign_chronological_rounds(df, client)
    df = compute_hierarchical_features(df)

    # Save enriched merged dataset back to f1_weekend_dataset.parquet
    df.to_parquet(PATHS.processed_dir / "f1_weekend_dataset.parquet", index=False)
    print(f"    Saved merged dataset: {len(df)} rows across {df.groupby(['year', 'circuit_key']).ngroups} weekends & {len(circuits)} mapped circuits")

    print("2/4 Running 12-model LOYO Complexity Ladder + Within-Season Order-Effect Analysis...")
    q_bt = evaluate_models_loyo(df, target_kind="quali", min_circuit_samples=25)
    r_bt = evaluate_models_loyo(df, target_kind="race", min_circuit_samples=25)
    rpq_bt = evaluate_models_loyo(df, target_kind="race_post_quali", min_circuit_samples=25)

    for tag, bt in (("QUALI", q_bt), ("RACE", r_bt), ("RACE_POST_QUALI", rpq_bt)):
        print(f"\n=== {tag} COMPLEXITY LADDER ({df.groupby(['year', 'circuit_key']).ngroups} WEEKENDS) ===")
        cols = ["tier", "model", "spearman_rho", "kendall_tau", "mean_pos_error", "top3_hits", "p1_hit"]
        print(bt.summary_table[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    oe_q = compute_order_effect(df, target_kind="quali")
    oe_r = compute_order_effect(df, target_kind="race")
    oe_rpq = compute_order_effect(df, target_kind="race_post_quali")
    seat_swap = extract_seat_swap_check(df, q_bt, r_bt, rpq_bt)

    print("\n3/4 Fitting final Within-Track & Pooled Interaction models for weight inspection...")
    wt_q_en = WithinTrackModel(target_kind="quali", regularizer="elasticnet", min_circuit_samples=25).fit(df)
    wt_q_ri = WithinTrackModel(target_kind="quali", regularizer="ridge", min_circuit_samples=25).fit(df)
    wt_r_ri = WithinTrackModel(target_kind="race", regularizer="ridge", min_circuit_samples=25).fit(df)
    wt_rpq_ri = WithinTrackModel(target_kind="race_post_quali", regularizer="ridge", min_circuit_samples=25).fit(df)
    pi_q_ri = PooledInteractionModel(target_kind="quali", regularizer="ridge").fit(df)
    pi_q_en = PooledInteractionModel(target_kind="quali", regularizer="elasticnet").fit(df)
    pi_r_ri = PooledInteractionModel(target_kind="race", regularizer="ridge").fit(df)
    pi_rpq_ri = PooledInteractionModel(target_kind="race_post_quali", regularizer="ridge").fit(df)

    q_pred_cols = [c for c in q_bt.oof_predictions.columns if c.startswith("pred_")]
    r_pred_cols = [c for c in r_bt.oof_predictions.columns if c.startswith("pred_")]
    rpq_pred_cols = [c for c in rpq_bt.oof_predictions.columns if c.startswith("pred_")]

    q_oof = q_bt.oof_predictions[["year", "circuit_key", "Driver"] + q_pred_cols].rename(
        columns={c: f"quali_{c}" for c in q_pred_cols}
    )
    r_oof = r_bt.oof_predictions[["year", "circuit_key", "Driver"] + r_pred_cols].rename(
        columns={c: f"race_{c}" for c in r_pred_cols}
    )
    rpq_oof = rpq_bt.oof_predictions[["year", "circuit_key", "Driver"] + rpq_pred_cols].rename(
        columns={c: f"racepq_{c}" for c in rpq_pred_cols}
    )
    merged = (
        df.merge(q_oof, on=["year", "circuit_key", "Driver"], how="left")
        .merge(r_oof, on=["year", "circuit_key", "Driver"], how="left")
        .merge(rpq_oof, on=["year", "circuit_key", "Driver"], how="left")
    )

    weekends = []
    seen_year_events: set[tuple[int, str]] = set()
    for (year, round_num, ckey), grp in merged.groupby(["year", "round_num", "circuit_key"], sort=True):
        drivers = []
        for _, row in grp.iterrows():
            drivers.append(
                {
                    "driver": str(row["Driver"]),
                    "team": str(row.get("Team", "")),
                    "qualiPaceDelta": _clean_val(row.get("quali_pace_delta")),
                    "bestLapDelta": _clean_val(row.get("best_lap_delta")),
                    "theoreticalBestDelta": _clean_val(row.get("theoretical_best_delta")),
                    "s1Delta": _clean_val(row.get("s1_delta")),
                    "s2Delta": _clean_val(row.get("s2_delta")),
                    "s3Delta": _clean_val(row.get("s3_delta")),
                    "slowCornerDelta": _clean_val(row.get("slow_corner_delta")),
                    "mediumCornerDelta": _clean_val(row.get("medium_corner_delta")),
                    "fastCornerDelta": _clean_val(row.get("fast_corner_delta")),
                    "speedTrapDelta": _clean_val(row.get("speed_trap_delta")),
                    "topSpeedDelta": _clean_val(row.get("top_speed_delta")),
                    "fullThrottleDelta": _clean_val(row.get("full_throttle_pct_delta")),
                    "longRunPaceDelta": _clean_val(row.get("long_run_pace_delta")),
                    "tireDegSlopeDelta": _clean_val(row.get("tire_deg_slope_delta")),
                    "longRunConsistencyDelta": _clean_val(row.get("long_run_consistency_delta")),
                    "sprintQualiPos": _clean_val(row.get("sprint_quali_pos")),
                    "sprintRacePos": _clean_val(row.get("sprint_race_pos")),
                    "sprintQualiPaceDelta": _clean_val(row.get("sprint_quali_pace_delta")),
                    "totalFpLaps": _clean_val(row.get("total_fp_laps")),
                    "totalLongRunLaps": _clean_val(row.get("total_long_run_laps")),
                    "actualQualiTimeDelta": _clean_val(row.get("quali_time_delta")),
                    "actualQualiPos": _clean_val(row.get("quali_position")),
                    "actualRacePos": _clean_val(row.get("race_position")),
                    "raceStatus": _clean_val(row.get("race_status")),
                    "qualiPreds": {
                        "team_prior_baseline": _clean_val(row.get("quali_pred_team_prior_baseline")),
                        "hierarchical_prior_baseline": _clean_val(row.get("quali_pred_hierarchical_prior_baseline")),
                        "fp_pace_baseline": _clean_val(row.get("quali_pred_fp_pace_baseline")),
                        "global_pace_ridge": _clean_val(row.get("quali_pred_global_pace_ridge")),
                        "global_all_ridge": _clean_val(row.get("quali_pred_global_all_ridge")),
                        "within_track_elasticnet": _clean_val(row.get("quali_pred_within_track_elasticnet")),
                        "within_track_ridge": _clean_val(row.get("quali_pred_within_track_ridge")),
                        "pooled_interaction_elasticnet": _clean_val(row.get("quali_pred_pooled_interaction_elasticnet")),
                        "pooled_hierarchical_elasticnet": _clean_val(row.get("quali_pred_pooled_hierarchical_elasticnet")),
                        "pooled_interaction_ridge": _clean_val(row.get("quali_pred_pooled_interaction_ridge")),
                        "global_gbr": _clean_val(row.get("quali_pred_global_gbr")),
                    },
                    "racePreds": {
                        "team_prior_baseline": _clean_val(row.get("race_pred_team_prior_baseline")),
                        "hierarchical_prior_baseline": _clean_val(row.get("race_pred_hierarchical_prior_baseline")),
                        "fp_pace_baseline": _clean_val(row.get("race_pred_fp_pace_baseline")),
                        "global_pace_ridge": _clean_val(row.get("race_pred_global_pace_ridge")),
                        "global_all_ridge": _clean_val(row.get("race_pred_global_all_ridge")),
                        "within_track_elasticnet": _clean_val(row.get("race_pred_within_track_elasticnet")),
                        "within_track_ridge": _clean_val(row.get("race_pred_within_track_ridge")),
                        "pooled_interaction_elasticnet": _clean_val(row.get("race_pred_pooled_interaction_elasticnet")),
                        "pooled_hierarchical_elasticnet": _clean_val(row.get("race_pred_pooled_hierarchical_elasticnet")),
                        "pooled_interaction_ridge": _clean_val(row.get("race_pred_pooled_interaction_ridge")),
                        "global_gbr": _clean_val(row.get("race_pred_global_gbr")),
                    },
                    "racePostQualiPreds": {
                        "team_prior_baseline": _clean_val(row.get("racepq_pred_team_prior_baseline")),
                        "hierarchical_prior_baseline": _clean_val(row.get("racepq_pred_hierarchical_prior_baseline")),
                        "quali_grid_baseline": _clean_val(row.get("racepq_pred_quali_grid_baseline")),
                        "global_pace_ridge": _clean_val(row.get("racepq_pred_global_pace_ridge")),
                        "global_all_ridge": _clean_val(row.get("racepq_pred_global_all_ridge")),
                        "within_track_elasticnet": _clean_val(row.get("racepq_pred_within_track_elasticnet")),
                        "within_track_ridge": _clean_val(row.get("racepq_pred_within_track_ridge")),
                        "pooled_interaction_elasticnet": _clean_val(row.get("racepq_pred_pooled_interaction_elasticnet")),
                        "pooled_hierarchical_elasticnet": _clean_val(row.get("racepq_pred_pooled_hierarchical_elasticnet")),
                        "pooled_interaction_ridge": _clean_val(row.get("racepq_pred_pooled_interaction_ridge")),
                        "global_gbr": _clean_val(row.get("racepq_pred_global_gbr")),
                    },
                }
            )
        ckey_str = str(ckey)
        year_int = int(year)
        cmeta = _resolve_circuit_meta(
            ckey_str,
            fallback_short=ckey_str.replace("_", " ").title(),
        )
        raw_ev = str(grp["event_name"].iloc[0]) if "event_name" in grp.columns else ""
        ev_label = cmeta["gp_name"] if ckey_str in CIRCUIT_INFO_META else (raw_ev or cmeta["gp_name"])
        if (year_int, ev_label) in seen_year_events:
            ev_label = f"{ev_label} ({cmeta['short_name']})"
        seen_year_events.add((year_int, ev_label))
        cal_round = int(grp["calendar_round"].iloc[0]) if "calendar_round" in grp.columns else int(round_num)
        weekends.append(
            {
                "id": f"{year_int}-{ckey_str}",
                "year": year_int,
                "roundNum": int(round_num),
                "calendarRound": cal_round,
                "circuitKey": ckey_str,
                "eventName": ev_label,
                "weekendFormat": str(grp["weekend_format"].iloc[0]),
                "sessionsUsed": str(grp["sessions_used"].iloc[0]).split(",")
                if pd.notna(grp["sessions_used"].iloc[0])
                else [],
                "drivers": drivers,
            }
        )

    def df_to_weight_records(wdf: pd.DataFrame) -> list[dict[str, Any]]:
        out = []
        for feat, row in wdf.iterrows():
            rec: dict[str, Any] = {"feature": str(feat)}
            for col in wdf.columns:
                rec[str(col)] = _clean_val(row[col])
            out.append(rec)
        return out

    pooled_eff_by_circuit: dict[str, dict[str, float | None]] = {}
    for ckey, cinfo in circuits.items():
        fp = {k: float(v) for k, v in cinfo["fingerprint"].items() if v is not None}
        eff = pi_q_ri.effective_circuit_weights(fp)
        pooled_eff_by_circuit[ckey] = {str(k): _clean_val(v) for k, v in eff.items()}

    payload = {
        "meta": {
            "totalRows": int(len(df)),
            "totalWeekends": int(len(weekends)),
            "years": sorted(int(y) for y in df["year"].unique()),
            "circuits": sorted(str(c) for c in circuits.keys()),
        },
        "circuits": circuits,
        "weekends": weekends,
        "backtest": {
            "qualiSummary": [
                {k: _clean_val(v) for k, v in row.items()}
                for row in q_bt.summary_table.to_dict(orient="records")
            ],
            "raceSummary": [
                {k: _clean_val(v) for k, v in row.items()}
                for row in r_bt.summary_table.to_dict(orient="records")
            ],
            "racePostQualiSummary": [
                {k: _clean_val(v) for k, v in row.items()}
                for row in rpq_bt.summary_table.to_dict(orient="records")
            ],
            "qualiPerWeekend": [
                {k: _clean_val(v) for k, v in row.items()}
                for row in q_bt.per_weekend_metrics.to_dict(orient="records")
            ],
            "racePerWeekend": [
                {k: _clean_val(v) for k, v in row.items()}
                for row in r_bt.per_weekend_metrics.to_dict(orient="records")
            ],
            "racePostQualiPerWeekend": [
                {k: _clean_val(v) for k, v in row.items()}
                for row in rpq_bt.per_weekend_metrics.to_dict(orient="records")
            ],
        },
        "orderEffect": {
            "quali": oe_q,
            "race": oe_r,
            "race_post_quali": oe_rpq,
        },
        "seatSwapCheck": seat_swap,
        "weights": {
            "withinTrackQualiRidge": df_to_weight_records(wt_q_ri.get_all_circuit_weights()),
            "withinTrackQualiElasticNet": df_to_weight_records(wt_q_en.get_all_circuit_weights()),
            "withinTrackRaceRidge": df_to_weight_records(wt_r_ri.get_all_circuit_weights()),
            "withinTrackRacePostQualiRidge": df_to_weight_records(wt_rpq_ri.get_all_circuit_weights()),
            "pooledQualiRidge": [
                {"feature": str(k), "coef": _clean_val(v)}
                for k, v in pi_q_ri.get_coefficients().items()
            ],
            "pooledQualiElasticNet": [
                {"feature": str(k), "coef": _clean_val(v)}
                for k, v in pi_q_en.get_coefficients().items()
            ],
            "pooledRaceRidge": [
                {"feature": str(k), "coef": _clean_val(v)}
                for k, v in pi_r_ri.get_coefficients().items()
            ],
            "pooledRacePostQualiRidge": [
                {"feature": str(k), "coef": _clean_val(v)}
                for k, v in pi_rpq_ri.get_coefficients().items()
            ],
            "pooledEffectiveByCircuit": pooled_eff_by_circuit,
        },
    }

    out_path = PATHS.root / "web" / "src" / "data" / "f1Data.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"4/4 Exported {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return out_path


if __name__ == "__main__":
    export_all()
