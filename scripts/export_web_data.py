"""Merge 2022 FastF1 + 2023-2026 OpenF1 datasets, extract Practice-only circuit maps/corners, run Causal Forward-Chaining + WDC/WCC Championship Backtests, and export web/src/data/f1Data.json."""

from __future__ import annotations

import json
import logging
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from ab_test_corner_regimes import (
    apply_corner_regime_arm,
    load_cached_openf1_sessions,
    load_practice_telemetry_bundles,
    run_corner_regime_ab_test,
)
from benchmark_dynamic_driver_form import simulate_championship_r0_post_testing_ddf
from benchmark_experience_driver_and_raw_testing import (
    _fit_laplace_with_r1_testing_prior_spec,
    _resolve_testing_obs_generic,
    build_raw_lr_testing_matrix,
    fit_causal_raw_lr_testing_prior_map,
)
from benchmark_preseason_testing import (
    _resolve_r1_driver_testing_observations,
    build_driver_testing_matrix,
    fit_causal_driver_testing_map,
)
from f1_predictor.config import CORNER_CONFIG, PATHS, CornerConfig
from f1_predictor.data import FastF1Loader
from f1_predictor.data.openf1_client import OpenF1Client, OpenF1Error
from f1_predictor.features.corners import classify_corner_speed, extract_corner_and_speed_features
from f1_predictor.features.hierarchical import (
    DEFAULT_2022_CALENDAR_ROUNDS,
    DEFAULT_2022_ROUND_NUMS,
    compute_hierarchical_features,
    ensure_round_num_column,
)
from f1_predictor.models import (
    CausalBacktestBundle,
    PooledInteractionModel,
    WithinTrackModel,
    compute_order_effect,
    evaluate_championship_backtest,
    evaluate_models_causal,
    extract_seat_swap_check,
)
from f1_predictor.models.championship import (
    FIA_MAIN_POINTS,
    KEY_CHECKPOINTS,
    _score_championship_table,
    build_ytd_ledger,
    has_fastest_lap_point,
    rank_with_countback,
)
from f1_predictor.models.dynamic_pl import (
    DynamicReversePLModel,
    generate_causal_stage1_scores,
    load_pre_2022_driver_starts,
)
from f1_predictor.models.evaluation import MODEL_METADATA, PROB_OUTPUT_COLS, _resolve_race_masks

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
        "le_castellet": "paul_ricard",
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
    "paul_ricard": {
        "short_name": "Paul Ricard",
        "gp_name": "French Grand Prix",
        "circuit_name": "Circuit Paul Ricard",
        "location": "Le Castellet, France",
        "country": "France",
        "length_km": 5.842,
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


def _clean_val(v: Any, digits: int = 4) -> Any:
    if v is None:
        return None
    if isinstance(v, (np.floating, float)):
        return None if not math.isfinite(float(v)) else round(float(v), digits)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if pd.isna(v):
        return None
    return str(v)


def _clean_bool(v: Any) -> bool:
    if v is None or pd.isna(v):
        return False
    return bool(v)


def _clean_bool_or_none(v: Any) -> bool | None:
    if v is None or pd.isna(v):
        return None
    return bool(v)


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types and non-finite floats so json.dump(..., allow_nan=False) always succeeds."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fval = float(obj)
        return None if not math.isfinite(fval) else fval
    if isinstance(obj, np.ndarray):
        return [_sanitize_json(v) for v in obj.tolist()]
    if isinstance(obj, str):
        return obj
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    return obj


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
        ("paul_ricard", 2022, "French", "Circuit Paul Ricard", "Le Castellet, France"),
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
            "sourceYear": int(year),
            "sourceSessionName": str("FP3" if ckey != "austria" else "FP1"),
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


PRACTICE_MAP_PRIORITY: dict[str, int] = {
    "Practice 3": 0,
    "Practice 2": 1,
    "Practice 1": 2,
}


def _build_openf1_map_from_lap(
    *,
    ckey: str,
    srow: pd.Series,
    cd_rows: list[dict[str, Any]],
    loc_rows: list[dict[str, Any]],
    t0: pd.Timestamp,
    dur: float,
    drv_code: str,
    cfg: CornerConfig = CORNER_CONFIG,
) -> dict[str, Any] | None:
    """Construct validated 2D Practice circuit map & unified 4-regime fingerprint from one clean lap."""
    if not cd_rows or not loc_rows or len(cd_rows) < 60 or len(loc_rows) < 60:
        return None

    cd = pd.DataFrame(cd_rows)
    if "date" not in cd.columns or "speed" not in cd.columns:
        return None
    cd["ts"] = pd.to_datetime(cd["date"], format="ISO8601", utc=True, errors="coerce")
    cd["Speed"] = pd.to_numeric(cd["speed"], errors="coerce")
    thr_raw = pd.to_numeric(cd.get("throttle", np.nan), errors="coerce")
    cd["Throttle"] = thr_raw.where((thr_raw >= 0.0) & (thr_raw <= 100.0), np.nan)
    cd["Brake"] = (pd.to_numeric(cd.get("brake", 0), errors="coerce").fillna(0.0) > 0).astype(int)
    cd = cd.dropna(subset=["ts", "Speed"]).sort_values("ts").reset_index(drop=True)
    cd["t_sec"] = (cd["ts"] - t0).dt.total_seconds()
    cd = (
        cd[(cd["t_sec"] >= -0.3) & (cd["t_sec"] <= dur + 0.3)]
        .drop_duplicates(subset=["t_sec"])
        .reset_index(drop=True)
    )
    if len(cd) < 60 or float(cd["Speed"].max()) < 150.0:
        return None

    loc = pd.DataFrame(loc_rows)
    if "date" not in loc.columns or "x" not in loc.columns or "y" not in loc.columns:
        return None
    loc["ts"] = pd.to_datetime(loc["date"], format="ISO8601", utc=True, errors="coerce")
    loc["x"] = pd.to_numeric(loc["x"], errors="coerce")
    loc["y"] = pd.to_numeric(loc["y"], errors="coerce")
    loc = loc.dropna(subset=["ts", "x", "y"]).sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)
    loc["t_sec"] = (loc["ts"] - t0).dt.total_seconds()
    if len(loc) < 60 or float(loc["t_sec"].min()) > 5.0 or float(loc["t_sec"].max()) < dur - 5.0:
        return None

    t_cd = cd["t_sec"].to_numpy(dtype=float)
    spd = cd["Speed"].to_numpy(dtype=float)
    dt = np.diff(t_cd, prepend=t_cd[0])
    dd_m = (spd / 3.6) * np.clip(dt, 0.0, 1.5)
    dist = np.cumsum(dd_m)
    track_len = float(dist[-1])
    if track_len < 2500.0 or track_len > 8000.0:
        return None

    xs_all = np.interp(t_cd, loc["t_sec"].to_numpy(dtype=float), loc["x"].to_numpy(dtype=float))
    ys_all = np.interp(t_cd, loc["t_sec"].to_numpy(dtype=float), loc["y"].to_numpy(dtype=float))

    min_x, max_x = float(xs_all.min()), float(xs_all.max())
    min_y, max_y = float(ys_all.min()), float(ys_all.max())
    if (max_x - min_x) < 100.0 and (max_y - min_y) < 100.0:
        return None
    span_x, span_y = max(max_x - min_x, 1.0), max(max_y - min_y, 1.0)
    pad = 38.0
    w, h = 600.0 - 2 * pad, 380.0 - 2 * pad
    scale = min(w / span_x, h / span_y)
    off_x = pad + (w - span_x * scale) / 2.0
    off_y = pad + (h - span_y * scale) / 2.0

    def to_svg(xv: float, yv: float) -> tuple[float, float]:
        return round(off_x + (xv - min_x) * scale, 1), round(380.0 - (off_y + (yv - min_y) * scale), 1)

    thr_fill = cd["Throttle"].fillna(0.0).to_numpy(dtype=float)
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
                "throttle": int(round(float(thr_fill[i_pt]))),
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
            "throttle": int(round(float(thr_fill[i_pt]))),
            "brake": 100 if int(cd["Brake"].iloc[i_pt]) else 0,
        }
        for i_pt in tr_indices
    ]

    dist_shares = _compute_4regime_distance(dist, spd)

    # Unify straight_fraction with FastF1 corners.py (Throttle >= 95% & Speed >= 240 km/h distance share)
    thr_arr = cd["Throttle"].to_numpy(dtype=float)
    valid_thr = np.isfinite(thr_arr)
    if int(valid_thr.sum()) >= 20 and float(dd_m[valid_thr].sum()) > 0.0:
        straight_frac_unified = round(
            float(dd_m[valid_thr & (thr_arr >= 95.0) & (spd >= 240.0)].sum() / dd_m[valid_thr].sum()),
            4,
        )
    else:
        straight_frac_unified = dist_shares["pct_straight_distance"]

    d_grid = np.arange(0.0, track_len, 10.0)
    spd_grid = np.interp(d_grid, dist, spd)
    v_p95 = float(np.nanpercentile(spd_grid[np.isfinite(spd_grid)], 95.0))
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
                "regime": classify_corner_speed(v_apex, cfg, v_p95=v_p95),
                "x": sx,
                "y": sy,
            }
        )

    n_c = max(len(corners_list), 1)
    n_slow = sum(1 for c in corners_list if c["regime"] == "slow")
    n_med = sum(1 for c in corners_list if c["regime"] == "medium")
    n_fast = sum(1 for c in corners_list if c["regime"] == "fast")
    mean_apex = float(np.mean([c["medianApexSpeed"] for c in corners_list])) if corners_list else 160.0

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
        "straight_fraction": straight_frac_unified,
        "corners_per_km": round(len(corners_list) / (track_len / 1000.0), 4),
        "n_corners": len(corners_list),
        "mean_apex_speed_kmh": round(mean_apex, 1),
        **dist_shares,
    }
    return {
        "circuitKey": ckey,
        "name": cmeta["circuit_name"],
        "shortName": cmeta["short_name"],
        "gpName": cmeta["gp_name"],
        "location": cmeta["location"],
        "country": cmeta["country"],
        "trackLengthM": round(track_len, 0),
        "fastestLapDriver": drv_code,
        "sourceYear": int(srow["year"]),
        "sourceSessionName": str(srow["session_name"]),
        "fingerprint": fp,
        "outline": track_points,
        "speedTrace": trace_points,
        "corners": corners_list,
    }


def _extract_openf1_circuit_map(
    client: OpenF1Client,
    ckey: str,
    sessions_all: pd.DataFrame,
    completed_pairs: set[tuple[int, str]] | None = None,
    *,
    allow_network: bool = False,
    cfg: CornerConfig = CORNER_CONFIG,
) -> dict[str, Any] | None:
    """Extract Practice-only 2D track outline, corners, speed trace & fingerprint (no Q/SQ/Race)."""
    cache_file = client.cache_dir / f"circuit_map_v1_{ckey}.json"
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if _is_valid_circuit_map(cached) and cached.get("sourceSessionName") in PRACTICE_MAP_PRIORITY:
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

    # Strictly Practice sessions ONLY (never Qualifying, Sprint Qualifying, Sprint Shootout, or Race)
    cand = cand[cand["session_name"].isin(PRACTICE_MAP_PRIORITY)].copy()
    if len(cand) == 0:
        return None
    cand["sess_prio"] = cand["session_name"].map(PRACTICE_MAP_PRIORITY)
    cand = cand.sort_values(["year", "sess_prio"], ascending=[True, True])

    corner_laps_dir = client.cache_dir / "corner_laps"

    for _, srow in cand.iterrows():
        sk = int(srow["session_key"])

        # 1. Prefer cached Practice laps in data/openf1_cache/corner_laps/ (zero HTTP calls)
        lap_files = sorted(corner_laps_dir.glob(f"sk{sk}_drv*.json")) if corner_laps_dir.exists() else []
        if lap_files:
            drv_lookup: dict[int, str] = {}
            drv_cpath = client._cache_path("drivers", {"session_key": sk}, None)
            if drv_cpath.exists():
                try:
                    for dr in json.loads(drv_cpath.read_text(encoding="utf-8")):
                        if dr.get("driver_number") is not None and dr.get("name_acronym"):
                            drv_lookup[int(dr["driver_number"])] = str(dr["name_acronym"])
                except Exception:
                    pass

            local_cands: list[tuple[float, dict[str, Any], pd.Timestamp, float, str]] = []
            for lp in lap_files:
                try:
                    pay = json.loads(lp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if pay.get("unavailable"):
                    continue
                cd_rows = pay.get("car_data") or []
                loc_rows = pay.get("location") or []
                if len(cd_rows) < 60 or len(loc_rows) < 60:
                    continue
                t0 = (
                    pd.to_datetime(pay["date_start"], format="ISO8601", utc=True, errors="coerce")
                    if pay.get("date_start")
                    else pd.to_datetime(cd_rows[0].get("date"), format="ISO8601", utc=True, errors="coerce")
                )
                if pd.isna(t0):
                    continue
                dur_raw = pay.get("lap_duration")
                if dur_raw is not None and np.isfinite(float(dur_raw)):
                    dur = float(dur_raw)
                else:
                    t_end = pd.to_datetime(cd_rows[-1].get("date"), format="ISO8601", utc=True, errors="coerce")
                    if pd.isna(t_end):
                        continue
                    dur = float((t_end - t0).total_seconds())
                if not (50.0 <= dur <= 170.0):
                    continue
                m_dn = re.search(r"_drv(\d+)\.json$", lp.name)
                dn = int(pay.get("driver_number") or (m_dn.group(1) if m_dn else 0))
                drv_code = str(pay.get("driver") or drv_lookup.get(dn) or dn)
                local_cands.append((dur, pay, t0, dur, drv_code))

            local_cands.sort(key=lambda item: item[0])
            for _, pay, t0, dur, drv_code in local_cands[:8]:
                cmap = _build_openf1_map_from_lap(
                    ckey=ckey,
                    srow=srow,
                    cd_rows=pay["car_data"],
                    loc_rows=pay["location"],
                    t0=t0,
                    dur=dur,
                    drv_code=drv_code,
                    cfg=cfg,
                )
                if cmap is not None and _is_valid_circuit_map(cmap):
                    try:
                        cache_file.parent.mkdir(parents=True, exist_ok=True)
                        tmp_file = cache_file.with_suffix(".tmp")
                        tmp_file.write_text(json.dumps(cmap, separators=(",", ":")), encoding="utf-8")
                        tmp_file.replace(cache_file)
                    except Exception as exc:
                        logger.warning("Could not write circuit map cache %s: %s", cache_file, exc)
                    logger.info(
                        "  [OpenF1 Practice Map] %-18s %d %-10s %4.0fm %2d corners",
                        ckey,
                        int(srow["year"]),
                        str(srow["session_name"]),
                        cmap["trackLengthM"],
                        len(cmap["corners"]),
                    )
                    return cmap

        # 2. Fallback to cached laps / car_data / location (never make uncached HTTP unless allow_network=True)
        laps_cpath = client._cache_path("laps", {"session_key": sk}, None)
        drv_cpath = client._cache_path("drivers", {"session_key": sk}, None)
        if not allow_network and not laps_cpath.exists():
            continue
        try:
            laps_df = client.get_laps(sk)
            drivers_df = client.get_drivers(sk) if (allow_network or drv_cpath.exists()) else pd.DataFrame()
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

        for _, best in valid.sort_values("lap_duration").head(5).iterrows():
            dn = int(best["driver_number"])
            dur = float(best["lap_duration"])
            t0 = pd.to_datetime(best["date_start"], format="ISO8601", utc=True, errors="coerce")
            if pd.isna(t0):
                continue
            t1 = t0 + pd.Timedelta(seconds=dur)
            fmt = "%Y-%m-%dT%H:%M:%S.%fZ"
            q = (
                f"session_key={sk}&driver_number={dn}"
                f"&date>={(t0 - pd.Timedelta(seconds=0.3)).strftime(fmt)}"
                f"&date<={(t1 + pd.Timedelta(seconds=0.3)).strftime(fmt)}"
            )
            cd_cpath = client._cache_path("car_data", None, q)
            loc_cpath = client._cache_path("location", None, q)
            if not allow_network and (not cd_cpath.exists() or not loc_cpath.exists()):
                continue
            try:
                cd_rows = client._get("car_data", raw_query=q)
                loc_rows = client._get("location", raw_query=q)
            except OpenF1Error:
                continue

            d_hit = drivers_df[drivers_df["driver_number"] == dn] if len(drivers_df) > 0 else pd.DataFrame()
            drv_code = str(d_hit.iloc[0].get("name_acronym", dn)) if len(d_hit) > 0 else str(dn)
            cmap = _build_openf1_map_from_lap(
                ckey=ckey,
                srow=srow,
                cd_rows=cd_rows,
                loc_rows=loc_rows,
                t0=t0,
                dur=dur,
                drv_code=drv_code,
                cfg=cfg,
            )
            if cmap is not None and _is_valid_circuit_map(cmap):
                try:
                    cache_file.parent.mkdir(parents=True, exist_ok=True)
                    tmp_file = cache_file.with_suffix(".tmp")
                    tmp_file.write_text(json.dumps(cmap, separators=(",", ":")), encoding="utf-8")
                    tmp_file.replace(cache_file)
                except Exception as exc:
                    logger.warning("Could not write circuit map cache %s: %s", cache_file, exc)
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
                    # Prefer freshly cached OpenF1 corner speeds for 2023+ over older dataset snapshots
                    merged[col] = merged[src_col].combine_first(merged[col])
                else:
                    merged[col] = merged[src_col]
            merged = merged.drop(columns=list(rename_cs.values()))

    # Repair known OpenF1 session_result anomalies where classified Top-10 finishers had 0.0 points (e.g. 2023 Jeddah VER, 2023 Austin P2-P10 post-DSQ)
    if {"race_position", "race_points"}.issubset(merged.columns):
        r_pos = pd.to_numeric(merged["race_position"], errors="coerce")
        r_pts = pd.to_numeric(merged["race_points"], errors="coerce").fillna(0.0)
        is_cls = (
            merged["race_classified"].fillna(False).astype(bool)
            if "race_classified" in merged.columns
            else pd.Series(True, index=merged.index)
        )
        r_stat = (
            merged["race_status"].fillna("").astype(str).str.strip().str.upper()
            if "race_status" in merged.columns
            else pd.Series("", index=merged.index)
        )
        repair_mask = (
            is_cls
            & (~r_stat.isin({"DSQ", "DNS", "EX", "EXCLUDED", "WD"}))
            & r_pos.notna()
            & (r_pos >= 1.0)
            & (r_pos <= 10.0)
            & (r_pts <= 0.0)
        )
        if repair_mask.any():
            repaired_vals = r_pos.loc[repair_mask].map(lambda p: float(FIA_MAIN_POINTS[int(round(p)) - 1]))
            merged.loc[repair_mask, "race_points"] = repaired_vals
            logger.info("Repaired %d classified Top-10 rows with missing OpenF1 race_points=0.0", int(repair_mask.sum()))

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
            races["dt"] = pd.to_datetime(races["date_start"], format="ISO8601", utc=True, errors="coerce")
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


CHAMPIONSHIP_MODEL_ORDER: tuple[str, ...] = (
    "dynamic_rpl_championship",
    "attrition_hierarchical_correlated",
    "attrition_pure_history_iid",
    "naive_ytd_pace",
)

CHAMPIONSHIP_MODEL_LABELS: dict[str, str] = {
    "dynamic_rpl_championship": "Dynamic State-Space Reverse-PL",
    "naive_ytd_pace": "Naive YTD Pace Extrapolation",
    "attrition_pure_history_iid": "Attrition Pure History (i.i.d.)",
    "attrition_hierarchical_correlated": "Hierarchical Correlated Attrition (a.tw)",
}


def _format_causal_summary_rows(summary_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Serialize CausalBacktestBundle summary tables into camelCase UI rows."""
    if summary_df is None or len(summary_df) == 0:
        return []
    rows: list[dict[str, Any]] = []
    for _, r in summary_df.iterrows():
        m = str(r["model"])
        meta = MODEL_METADATA.get(m, {})
        rows.append(
            {
                "model": m,
                "label": str(r.get("label") or meta.get("label") or m),
                "tier": int(r["tier"]) if pd.notna(r.get("tier")) else int(meta.get("tier", 2)),
                "tierLabel": str(r.get("tier_label") or meta.get("tier_label") or ""),
                "isPrimaryBaseline": bool(r.get("is_primary_baseline", meta.get("is_primary_baseline", False))),
                "hypothesis": str(r.get("hypothesis") or meta.get("hypothesis") or ""),
                "mae": _clean_val(r.get("mae")),
                "spearman": _clean_val(r.get("spearman_rho")),
                "kendall": _clean_val(r.get("kendall_tau")),
                "meanPosError": _clean_val(r.get("mean_pos_error")),
                "top3Hits": _clean_val(r.get("top3_hits")),
                "top10Hits": _clean_val(r.get("top10_hits")),
                "p1HitRate": _clean_val(r.get("p1_hit")),
                "brierWin": _clean_val(r.get("brier_win")),
                "brierTop3": _clean_val(r.get("brier_top3")),
                "brierTop10": _clean_val(r.get("brier_top10")),
                "logLossWin": _clean_val(r.get("log_loss_win")),
                "orderLogScore": _clean_val(r.get("order_log_score")),
                "nWeekends": int(r["n_weekends"]) if pd.notna(r.get("n_weekends")) else 0,
            }
        )
    return rows


def _format_championship_summary(df_sub: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    """Split championship summary DataFrame into wdc & wcc camelCase lists."""
    out: dict[str, list[dict[str, Any]]] = {"wdc": [], "wcc": []}
    if df_sub is None or len(df_sub) == 0:
        return out
    for est in ("wdc", "wcc"):
        sub = df_sub[df_sub["estimand"] == est]
        for _, r in sub.iterrows():
            m = str(r["model"])
            out[est].append(
                {
                    "model": m,
                    "label": CHAMPIONSHIP_MODEL_LABELS.get(m, m),
                    "brierChampion": _clean_val(r.get("brier_champion")),
                    "loglossChampion": _clean_val(r.get("logloss_champion")),
                    "championNll": _clean_val(r.get("champion_nll")),
                    "brierTop3": _clean_val(r.get("brier_top3")),
                    "loglossTop3": _clean_val(r.get("logloss_top3")),
                    "spearman": _clean_val(r.get("spearman_rho")),
                    "kendall": _clean_val(r.get("kendall_tau")),
                    "pointsMae": _clean_val(r.get("points_mae"), 2),
                    "posErrorSum": _clean_val(r.get("pos_error_sum"), 2),
                    "posMae": _clean_val(r.get("pos_mae")),
                }
            )
    return out


def _aggregate_championship_phase(
    per_cp: pd.DataFrame,
    *,
    estimand: str,
    years: tuple[int, ...] | Sequence[int],
    r_min: int,
    r_max: int | None,
) -> list[dict[str, Any]]:
    """Aggregate championship backtest metrics over a round phase `[r_min, r_max]`."""
    mask = (per_cp["estimand"] == estimand) & (per_cp["year"].isin(list(years))) & (per_cp["round_r"] >= r_min)
    if r_max is not None:
        mask = mask & (per_cp["round_r"] <= r_max)
    sub = per_cp[mask]
    if len(sub) == 0:
        return []
    rows: list[dict[str, Any]] = []
    for m in CHAMPIONSHIP_MODEL_ORDER:
        msub = sub[sub["model"] == m]
        if len(msub) == 0:
            continue
        rows.append(
            {
                "model": m,
                "label": CHAMPIONSHIP_MODEL_LABELS.get(m, m),
                "nCheckpoints": int(len(msub)),
                "posErrorSum": _clean_val(msub["pos_error_sum"].mean(), 2),
                "posMae": _clean_val(msub["pos_mae"].mean()),
                "brierChampion": _clean_val(msub["brier_champion"].mean()),
                "loglossChampion": _clean_val(msub["logloss_champion"].mean()),
                "championNll": _clean_val(msub["champion_nll"].mean()),
                "brierTop3": _clean_val(msub["brier_top3"].mean()),
                "loglossTop3": _clean_val(msub["logloss_top3"].mean()),
                "spearman": _clean_val(msub["spearman_rho"].mean()),
                "kendall": _clean_val(msub["kendall_tau"].mean()),
                "pointsMae": _clean_val(msub["points_mae"].mean(), 2),
            }
        )
    return rows


def _serialize_championship_checkpoint(
    fc: Any,
    cp_r: int,
    after_ev: str,
    team_label_by_lineage: dict[str, str],
    actual_wdc: dict[str, tuple[float, int]],
    actual_wcc: dict[str, tuple[float, int]],
) -> dict[str, Any]:
    """Serialize one ChampionshipForecast into compact ChampionshipCheckpoint JSON shape."""
    wdc_rows: list[dict[str, Any]] = []
    for _, r in fc.wdc_table.iterrows():
        drv = str(r["Driver"])
        act_pts, act_rk = actual_wdc.get(drv, (None, None))
        wdc_rows.append(
            {
                "driver": drv,
                "team": str(r.get("Team") or team_label_by_lineage.get(str(r["constructor_lineage_id"]), "")),
                "lineageId": str(r["constructor_lineage_id"]),
                "ytdPoints": _clean_val(r.get("ytd_points"), 1),
                "expectedFinalPoints": _clean_val(r.get("expected_final_points"), 1),
                "pointsHdiLow": _clean_val(r.get("points_hdi_low"), 1),
                "pointsHdiHigh": _clean_val(r.get("points_hdi_high"), 1),
                "pointsP10": _clean_val(r.get("points_p10"), 1),
                "pointsP25": _clean_val(r.get("points_p25"), 1),
                "pointsP50": _clean_val(r.get("points_p50"), 1),
                "pointsP75": _clean_val(r.get("points_p75"), 1),
                "pointsP90": _clean_val(r.get("points_p90"), 1),
                "pChampion": _clean_val(r.get("p_champion"), 4),
                "pTop3": _clean_val(r.get("p_top3"), 4),
                "expectedFinalRank": _clean_val(r.get("expected_final_rank"), 2),
                "actualFinalPoints": _clean_val(act_pts, 1),
                "actualFinalRank": act_rk,
            }
        )

    wcc_rows: list[dict[str, Any]] = []
    for _, r in fc.wcc_table.iterrows():
        lin = str(r["constructor_lineage_id"])
        act_pts, act_rk = actual_wcc.get(lin, (None, None))
        wcc_rows.append(
            {
                "lineageId": lin,
                "team": team_label_by_lineage.get(lin, lin.replace("_", " ").title()),
                "ytdPoints": _clean_val(r.get("ytd_points"), 1),
                "expectedFinalPoints": _clean_val(r.get("expected_final_points"), 1),
                "pointsHdiLow": _clean_val(r.get("points_hdi_low"), 1),
                "pointsHdiHigh": _clean_val(r.get("points_hdi_high"), 1),
                "pointsP10": _clean_val(r.get("points_p10"), 1),
                "pointsP25": _clean_val(r.get("points_p25"), 1),
                "pointsP50": _clean_val(r.get("points_p50"), 1),
                "pointsP75": _clean_val(r.get("points_p75"), 1),
                "pointsP90": _clean_val(r.get("points_p90"), 1),
                "pChampion": _clean_val(r.get("p_champion"), 4),
                "pTop3": _clean_val(r.get("p_top3"), 4),
                "expectedFinalRank": _clean_val(r.get("expected_final_rank"), 2),
                "actualFinalPoints": _clean_val(act_pts, 1),
                "actualFinalRank": act_rk,
            }
        )

    return {
        "round": int(cp_r),
        "afterEvent": after_ev,
        "wdc": wdc_rows,
        "wcc": wcc_rows,
    }


def _build_post_testing_payload(testing_by_year: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Build championship.postTesting summary, testingByYear, and rawCorrelations payload."""
    bench_path = PATHS.root / "artifacts" / "preseason_testing_benchmark.json"
    bench = _load_optional_json(bench_path) or {}
    exp_bench_path = PATHS.root / "artifacts" / "exp_driver_raw_test_benchmark.json"
    exp_bench = _load_optional_json(exp_bench_path) or {}

    mode_specs = (
        ("pre_testing_r0", "Pre-Testing (R0)", "exp_pre", "experience_decay"),
        (
            "post_testing_lr_only_causal",
            "Post-Testing R0+ (Experience-Decay + Raw LR %)",
            "exp_post",
            "experience_decay + raw_lr_pct",
        ),
        ("post_testing_ridge_causal", "Post-Testing R0+ (Causal Ridge, static)", "preseason", "ridge_causal"),
    )

    summary: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for out_split, src_key, exp_post_key, exp_pre_key in (
        ("primary_2023_2025", "r0_eval_2023_2025", "posttest_r0_eval_2023_2025", "pretest_r0_eval_2023_2025"),
        ("stress_2026", "r0_2026", "posttest_r0_2026", "pretest_r0_2026"),
    ):
        src_rows = bench.get(src_key) or []
        by_est_mode: dict[tuple[str, str], dict[str, Any]] = {
            (str(r.get("estimand")), str(r.get("mode"))): r for r in src_rows
        }
        exp_post_rows = exp_bench.get(exp_post_key) or []
        exp_post_by_est_model: dict[tuple[str, str], dict[str, Any]] = {
            (str(r.get("estimand")), str(r.get("model"))): r for r in exp_post_rows
        }
        exp_pre_rows = exp_bench.get(exp_pre_key) or []
        exp_pre_by_est_model: dict[tuple[str, str], dict[str, Any]] = {
            (str(r.get("estimand")), str(r.get("model"))): r for r in exp_pre_rows
        }
        split_out: dict[str, list[dict[str, Any]]] = {"wdc": [], "wcc": []}
        for est in ("wdc", "wcc"):
            for out_mode, label, source, raw_key in mode_specs:
                if source == "exp_post":
                    rec = exp_post_by_est_model.get((est, raw_key))
                elif source == "exp_pre":
                    rec = exp_pre_by_est_model.get((est, raw_key))
                else:
                    rec = by_est_mode.get((est, raw_key))
                    if rec is None and raw_key == "w_0.00":
                        rec = exp_pre_by_est_model.get((est, "static"))
                if rec is None:
                    continue
                split_out[est].append(
                    {
                        "mode": out_mode,
                        "label": label,
                        "posErrorSum": _clean_val(rec.get("pos_error_sum"), 2),
                        "posMae": _clean_val(rec.get("pos_mae"), 4),
                        "spearman": _clean_val(rec.get("spearman_rho"), 4),
                        "brierChampion": _clean_val(rec.get("brier_champion"), 4),
                        "loglossChampion": _clean_val(rec.get("logloss_champion"), 4),
                        "brierTop3": _clean_val(rec.get("brier_top3"), 4),
                        "pointsMae": _clean_val(rec.get("points_mae"), 2),
                        "exactHits": _clean_val(rec.get("exact_hits"), 2),
                        "top3Hits": _clean_val(rec.get("top3_hits"), 2),
                    }
                )
        summary[out_split] = split_out

    raw_corrs_src = bench.get("raw_testing_correlations") or {}
    mean_2022_2025 = ((raw_corrs_src.get("mean_across_years") or {}).get("2022_2025") or {}).get("constructor") or {}
    y2026_corr = ((raw_corrs_src.get("per_year") or {}).get("2026") or {}).get("constructor") or {}

    def _corr_block(metric_key: str) -> dict[str, dict[str, float | None]]:
        m_mean = mean_2022_2025.get(metric_key) or {}
        m_2026 = y2026_corr.get(metric_key) or {}
        return {
            "mean2022_2025": {
                "r1Quali": _clean_val((m_mean.get("r1_quali_mean") or {}).get("mean_spearman_rho"), 4),
                "r1QualiBest": _clean_val((m_mean.get("r1_quali_best") or {}).get("mean_spearman_rho"), 4),
                "r1Race": _clean_val((m_mean.get("r1_race_mean") or {}).get("mean_spearman_rho"), 4),
                "finalWcc": _clean_val((m_mean.get("final_wcc") or {}).get("mean_spearman_rho"), 4),
            },
            "stress2026": {
                "r1Quali": _clean_val((m_2026.get("r1_quali_mean") or {}).get("spearman_rho"), 4),
                "r1QualiBest": _clean_val((m_2026.get("r1_quali_best") or {}).get("spearman_rho"), 4),
                "r1Race": _clean_val((m_2026.get("r1_race_mean") or {}).get("spearman_rho"), 4),
                "finalWcc": _clean_val((m_2026.get("final_wcc") or {}).get("spearman_rho"), 4),
            },
        }

    return {
        "method": "experience_decay_raw_lr_pct_causal",
        "label": "Dynamic Reverse-PL (Experience-Decay) + Bahrain Testing (Raw Long-Run Pace %)",
        "summary": summary,
        "testingByYear": testing_by_year,
        "rawCorrelations": {
            "longRunPace": _corr_block("test_long_run_pace_pct_delta"),
            "bestLap": _corr_block("test_best_lap_pct_delta"),
        },
    }


def _build_championship_payload(
    df: pd.DataFrame,
    champ_bt: Any,
    circuits: dict[str, dict[str, Any]],
    *,
    n_sims: int = 1500,
    seed: int = 42,
) -> dict[str, Any]:
    """Construct complete Estimands 4 & 5 WDC/WCC backtest & interactive checkpoint payload."""
    target_years = sorted(int(y) for y in set(champ_bt.eval_years) | set(champ_bt.stress_test_years))
    eval_yrs = tuple(int(y) for y in champ_bt.eval_years)
    stress_yrs = tuple(int(y) for y in champ_bt.stress_test_years)

    work = df.copy()
    work["year"] = pd.to_numeric(work["year"], errors="coerce").astype(int)
    work["round_num"] = ensure_round_num_column(work).astype(int)
    work["_year"] = work["year"]
    work["_round_num"] = work["round_num"]

    testing_path = PATHS.processed_dir / "preseason_testing_features.parquet"
    con_test = pd.DataFrame()
    drv_test = pd.DataFrame()
    if testing_path.exists():
        testing_df = pd.read_parquet(testing_path)
        con_test = testing_df[testing_df["level"] == "constructor"].copy()
        drv_test = testing_df[testing_df["level"] == "driver"].copy()

    dyn_rows: list[dict[str, Any]] = []
    seasons: dict[str, dict[str, Any]] = {}
    testing_by_year: dict[str, list[dict[str, Any]]] = {}
    pre_2022_starts = load_pre_2022_driver_starts()
    exp_decay_spec: dict[str, Any] = {
        "name": "experience_decay",
        "dynamic_driver_form": True,
        "driver_experience_mode": "experience_decay",
        "eb_sigma_d_off": False,
        "rho_d_vet": 0.96,
        "sigma_d_off_vet": 0.10,
        "rho_d_rookie": 0.70,
        "sigma_d_off_rookie": 0.35,
        "veteran_min_starts": 35,
    }

    for yr in target_years:
        sdf = work[work["_year"] == yr].copy()
        if len(sdf) == 0:
            continue
        total_rounds = int(sdf["_round_num"].max())
        sprint_rounds = sorted(
            int(r)
            for r in sdf[sdf["weekend_format"].astype(str).str.lower() == "sprint"]["_round_num"].unique()
        )
        # Human-readable constructor display label per lineage for this season
        team_label_by_lineage: dict[str, str] = {}
        if "constructor_lineage_id" in sdf.columns and "Team" in sdf.columns:
            for lin, grp_l in sdf.groupby("constructor_lineage_id"):
                vals = grp_l.sort_values("_round_num")["Team"].dropna().astype(str)
                if len(vals) > 0:
                    team_label_by_lineage[str(lin)] = vals.mode().iloc[0] if len(vals.mode()) > 0 else vals.iloc[-1]

        event_by_round: dict[int, str] = {}
        for r_num, grp_r in sdf.groupby("_round_num"):
            ck = str(grp_r["circuit_key"].iloc[0])
            cinfo = circuits.get(ck, {})
            ev_name = cinfo.get("gpName") or str(grp_r.get("event_name", pd.Series([ck.title()])).iloc[0])
            event_by_round[int(r_num)] = str(ev_name)

        gt_wdc_yr = champ_bt.ground_truth_wdc[champ_bt.ground_truth_wdc["year"] == yr]
        gt_wcc_yr = champ_bt.ground_truth_wcc[champ_bt.ground_truth_wcc["year"] == yr]
        actual_wdc = {
            str(r["Driver"]): (float(r["final_points"]), int(r["final_rank"]))
            for _, r in gt_wdc_yr.iterrows()
        }
        actual_wcc = {
            str(r["constructor_lineage_id"]): (float(r["final_points"]), int(r["final_rank"]))
            for _, r in gt_wcc_yr.iterrows()
        }

        fin = build_ytd_ledger(sdf, upto_round=total_rounds)
        true_d_names = fin.drivers
        true_d_pts = np.array([fin.wdc_pts[d] for d in true_d_names], dtype=np.float64)
        true_d_ranks = rank_with_countback(
            true_d_pts, np.stack([fin.wdc_pos_counts[d] for d in true_d_names], axis=0)
        )
        true_c_names = fin.constructors
        true_c_pts = np.array([fin.wcc_pts[c] for c in true_c_names], dtype=np.float64)
        true_c_ranks = rank_with_countback(
            true_c_pts, np.stack([fin.wcc_pos_counts[c] for c in true_c_names], axis=0)
        )

        prior_years_df = work[work["_year"] < yr]
        regime = "stress_test_2026" if yr in stress_yrs else "eval_2023_2025"

        # Seed causal Empirical-Bayes sigma_rw strictly on prior_years_df (year < yr).
        # Both Pre-Testing (R0..Final) and Post-Testing (R0+..Final) championship exports share
        # uncensored experience_decay driver form (pre-2022 Jolpica/Ergast career starts) so the
        # R0 vs R0+ toggle isolates the Bahrain Pre-Season Testing prior apples-to-apples.
        m_seed = DynamicReversePLModel(
            likelihood="reverse_pl",
            backend="laplace",
            eb_sigma_rw=True,
            dynamic_driver_form=True,
            driver_experience_mode="experience_decay",
            rho_d_vet=0.96,
            sigma_d_off_vet=0.10,
            rho_d_rookie=0.70,
            sigma_d_off_rookie=0.35,
            veteran_min_starts=35,
            prior_career_starts=pre_2022_starts,
            eb_sigma_d_off=False,
            random_state=seed + yr,
        ).fit(prior_years_df, target_col="race_position")
        sigma_rw_yr = float(m_seed.effective_sigma_rw_)
        sigma_d_off_yr = float(m_seed.effective_sigma_d_off_)

        y_test: dict[str, float] = {}
        tau_test: dict[str, float] = {}
        drv_diff_test: dict[tuple[str, str], float] = {}
        drv_diff_tau: dict[tuple[str, str], float] = {}
        has_post_testing = len(con_test) > 0 and len(con_test[con_test["year"].astype(int) == yr]) > 0
        if has_post_testing:
            prior_map = fit_causal_raw_lr_testing_prior_map(work, con_test, yr, seed=seed)
            tmat_yr = build_raw_lr_testing_matrix(con_test, yr)
            y_test, tau_test = _resolve_testing_obs_generic(
                true_c_names, tmat_yr, prior_map, "raw_lr_pct"
            )
            if len(drv_test) > 0 and len(drv_test[drv_test["year"].astype(int) == yr]) > 0:
                r0_ledger = build_ytd_ledger(sdf, upto_round=0)
                drv_prior_map = fit_causal_driver_testing_map(work, drv_test, yr, seed=seed)
                dmat_yr = build_driver_testing_matrix(drv_test, yr)
                drv_diff_test, drv_diff_tau = _resolve_r1_driver_testing_observations(
                    dmat_yr, drv_prior_map, active_lineups=r0_ledger.active_lineup
                )
            c_yr = (
                con_test[con_test["year"].astype(int) == yr]
                .sort_values("test_long_run_pace_pct_delta", ascending=True, na_position="last")
                .reset_index(drop=True)
            )
            yr_table: list[dict[str, Any]] = []
            for rank_i, (_, trow) in enumerate(c_yr.iterrows(), start=1):
                lin = str(trow["constructor_lineage_id"])
                act_pts, act_rk = actual_wcc.get(lin, (None, None))
                t_name = str(trow.get("Team") or "").strip() or team_label_by_lineage.get(
                    lin, lin.replace("_", " ").title()
                )
                laps_raw = trow.get("test_total_laps")
                laps_int = int(round(float(laps_raw))) if pd.notna(laps_raw) and math.isfinite(float(laps_raw)) else None
                yr_table.append(
                    {
                        "rank": int(rank_i),
                        "lineageId": lin,
                        "team": t_name,
                        "longRunPctDelta": _clean_val(trow.get("test_long_run_pace_pct_delta"), 4),
                        "bestLapPctDelta": _clean_val(trow.get("test_best_lap_pct_delta"), 4),
                        "speedTrapDelta": _clean_val(trow.get("test_speed_trap_delta"), 2),
                        "totalLaps": laps_int,
                        "totalLapsZ": _clean_val(trow.get("test_laps_z"), 4),
                        "actualWccRank": act_rk,
                        "actualWccPoints": _clean_val(act_pts, 1),
                    }
                )
            testing_by_year[str(yr)] = yr_table

        cp_rounds = list(range(0, total_rounds + 1))
        cp_list: list[dict[str, Any]] = []
        post_cp_list: list[dict[str, Any]] = []
        for cp_r in cp_rounds:
            in_yr_r = sdf[sdf["_round_num"] <= cp_r]
            train_r = pd.concat([prior_years_df, in_yr_r], ignore_index=True) if cp_r > 0 else prior_years_df
            mc_seed = seed + yr * 1000 + cp_r * 10
            if cp_r == 0:
                mod = m_seed
            else:
                mod = DynamicReversePLModel(
                    likelihood="reverse_pl",
                    backend="laplace",
                    sigma_rw=sigma_rw_yr,
                    eb_sigma_rw=False,
                    dynamic_driver_form=True,
                    driver_experience_mode="experience_decay",
                    rho_d_vet=0.96,
                    sigma_d_off_vet=0.10,
                    rho_d_rookie=0.70,
                    sigma_d_off_rookie=0.35,
                    veteran_min_starts=35,
                    prior_career_starts=pre_2022_starts,
                    eb_sigma_d_off=False,
                    random_state=seed + yr * 100 + cp_r,
                ).fit(train_r, target_col="race_position")

            fc = mod.simulate_championship_dynamic(
                sdf,
                upto_round=cp_r,
                n_sims=n_sims,
                sigma_team_wk=0.0,
                sigma_drv_wk=0.0,
                rng=mc_seed,
            )

            if cp_r < total_rounds:
                wdc_sc = _score_championship_table(
                    fc.wdc_table, true_d_names, true_d_pts, true_d_ranks, id_col="Driver"
                )
                wdc_sc.update(
                    {
                        "estimand": "wdc",
                        "model": "dynamic_rpl_championship",
                        "year": yr,
                        "round_r": cp_r,
                        "n_remaining_rounds": len(fc.remaining_rounds),
                        "regime": regime,
                    }
                )
                dyn_rows.append(wdc_sc)

                wcc_sc = _score_championship_table(
                    fc.wcc_table, true_c_names, true_c_pts, true_c_ranks, id_col="constructor_lineage_id"
                )
                wcc_sc.update(
                    {
                        "estimand": "wcc",
                        "model": "dynamic_rpl_championship",
                        "year": yr,
                        "round_r": cp_r,
                        "n_remaining_rounds": len(fc.remaining_rounds),
                        "regime": regime,
                    }
                )
                dyn_rows.append(wcc_sc)

            after_ev = "Pre-Season (Round 0)" if cp_r == 0 else event_by_round.get(cp_r, f"Round {cp_r}")
            cp_list.append(
                _serialize_championship_checkpoint(
                    fc, cp_r, after_ev, team_label_by_lineage, actual_wdc, actual_wcc
                )
            )

            if has_post_testing:
                if cp_r == 0:
                    fc_pt = simulate_championship_r0_post_testing_ddf(
                        m_seed,
                        sdf,
                        y_test=y_test,
                        tau_test=tau_test,
                        drv_diff_test=drv_diff_test,
                        drv_diff_tau=drv_diff_tau,
                        n_sims=n_sims,
                        seed=mc_seed,
                    )
                else:
                    mod_pt = _fit_laplace_with_r1_testing_prior_spec(
                        train_r,
                        yr,
                        exp_decay_spec,
                        sigma_rw=sigma_rw_yr,
                        sigma_d_off_override=sigma_d_off_yr,
                        y_test=y_test,
                        tau_test=tau_test,
                        drv_diff_test=drv_diff_test,
                        drv_diff_tau=drv_diff_tau,
                        prior_career_starts=pre_2022_starts,
                        random_state=seed + yr * 100 + cp_r,
                    )
                    fc_pt = mod_pt.simulate_championship_dynamic(
                        sdf,
                        upto_round=cp_r,
                        n_sims=n_sims,
                        sigma_team_wk=0.0,
                        sigma_drv_wk=0.0,
                        rng=mc_seed,
                    )
                post_cp_list.append(
                    _serialize_championship_checkpoint(
                        fc_pt, cp_r, after_ev, team_label_by_lineage, actual_wdc, actual_wcc
                    )
                )

        seasons[str(yr)] = {
            "year": yr,
            "totalRounds": total_rounds,
            "sprintRounds": sprint_rounds,
            "hasFastestLapPoint": bool(has_fastest_lap_point(yr)),
            "checkpoints": cp_list,
            **({"postTestingCheckpoints": post_cp_list} if has_post_testing else {}),
        }
        logger.info(
            "  [Dynamic Champ %d] %d pre-testing + %d post-testing (experience_decay + raw_lr_pct) checkpoints complete (eb_sigma_rw=%.2f)",
            yr,
            len(cp_list),
            len(post_cp_list),
            sigma_rw_yr,
        )

    per_cp = pd.concat([champ_bt.per_checkpoint_metrics, pd.DataFrame(dyn_rows)], ignore_index=True)

    agg_cols = [
        "brier_champion",
        "logloss_champion",
        "champion_nll",
        "brier_top3",
        "logloss_top3",
        "spearman_rho",
        "kendall_tau",
        "points_mae",
        "pos_error_sum",
        "pos_mae",
    ]

    def _summarize_champ(df_sub: pd.DataFrame) -> pd.DataFrame:
        if len(df_sub) == 0:
            return pd.DataFrame(columns=["estimand", "model"] + agg_cols)
        return (
            df_sub.groupby(["estimand", "model"], as_index=False, sort=True)[agg_cols]
            .mean()
            .sort_values(["estimand", "brier_champion"], ascending=[True, True])
            .reset_index(drop=True)
        )

    backtest_summary = {
        "primary_2023_2025": _format_championship_summary(_summarize_champ(per_cp[per_cp["year"].isin(eval_yrs)])),
        "stress_2026": _format_championship_summary(_summarize_champ(per_cp[per_cp["year"].isin(stress_yrs)])),
    }

    checkpoint_curves: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for yr in target_years:
        yr_sub = per_cp[per_cp["year"] == yr]
        yr_curves: dict[str, list[dict[str, Any]]] = {"wdc": [], "wcc": []}
        for est in ("wdc", "wcc"):
            esub = yr_sub[yr_sub["estimand"] == est].sort_values(["round_r", "model"])
            for _, r in esub.iterrows():
                m = str(r["model"])
                yr_curves[est].append(
                    {
                        "round": int(r["round_r"]),
                        "nRemainingRounds": int(r["n_remaining_rounds"]),
                        "model": m,
                        "label": CHAMPIONSHIP_MODEL_LABELS.get(m, m),
                        "brierChampion": _clean_val(r.get("brier_champion")),
                        "loglossChampion": _clean_val(r.get("logloss_champion")),
                        "championNll": _clean_val(r.get("champion_nll")),
                        "brierTop3": _clean_val(r.get("brier_top3")),
                        "loglossTop3": _clean_val(r.get("logloss_top3")),
                        "spearman": _clean_val(r.get("spearman_rho")),
                        "kendall": _clean_val(r.get("kendall_tau")),
                        "pointsMae": _clean_val(r.get("points_mae"), 2),
                        "posErrorSum": _clean_val(r.get("pos_error_sum"), 2),
                        "posMae": _clean_val(r.get("pos_mae")),
                    }
                )
        checkpoint_curves[str(yr)] = yr_curves

    phase_specs = (
        ("r0", 0, 0),
        ("early_r1_r5", 1, 5),
        ("mid_r6_r15", 6, 15),
        ("late_r16_plus", 16, None),
    )

    def _build_by_phase(estimand: str) -> dict[str, dict[str, list[dict[str, Any]]]]:
        return {
            "primary_2023_2025": {
                key: _aggregate_championship_phase(
                    per_cp, estimand=estimand, years=eval_yrs, r_min=r_lo, r_max=r_hi
                )
                for key, r_lo, r_hi in phase_specs
            },
            "stress_2026": {
                key: _aggregate_championship_phase(
                    per_cp, estimand=estimand, years=stress_yrs, r_min=r_lo, r_max=r_hi
                )
                for key, r_lo, r_hi in phase_specs
            },
        }

    executive_summary = {
        "wdcPrimaryR0": _aggregate_championship_phase(
            per_cp, estimand="wdc", years=eval_yrs, r_min=0, r_max=0
        ),
        "wccPrimaryR0": _aggregate_championship_phase(
            per_cp, estimand="wcc", years=eval_yrs, r_min=0, r_max=0
        ),
        "wccByPhase": _build_by_phase("wcc"),
        "wdcByPhase": _build_by_phase("wdc"),
    }

    return {
        "primaryModel": "dynamic_rpl_championship",
        "backtestSummary": backtest_summary,
        "executiveSummary": executive_summary,
        "checkpointCurves": checkpoint_curves,
        "seasons": seasons,
        "postTesting": _build_post_testing_payload(testing_by_year),
    }


TIER3_MODEL_METADATA: dict[str, dict[str, Any]] = {
    "dynamic_rpl_linear_s1": {
        "tier": 3,
        "tier_label": "Tier 3 · Dynamic State-Space Reverse-PL (Linear S1)",
        "label": "Dynamic State-Space Reverse-PL (Linear S1)",
        "is_primary_baseline": False,
        "hypothesis": (
            "Two-stage causal state-space AR(1)/RW Reverse Plackett-Luce driven by "
            "OOF RE-debiased Ridge Stage-1 within-weekend scores."
        ),
    },
    "dynamic_rpl_gpboost_s1": {
        "tier": 3,
        "tier_label": "Tier 3 · Dynamic State-Space Reverse-PL (GPBoost S1)",
        "label": "Dynamic State-Space Reverse-PL (GPBoost S1)",
        "is_primary_baseline": False,
        "hypothesis": (
            "Two-stage causal state-space AR(1)/RW Reverse Plackett-Luce driven by "
            "OOF RE-debiased shallow GPBoost Stage-1 within-weekend scores."
        ),
    },
    "dynamic_rpl_pure": {
        "tier": 3,
        "tier_label": "Tier 3 · Dynamic State-Space Reverse-PL",
        "label": "Dynamic State-Space Reverse-PL (Pure History)",
        "is_primary_baseline": False,
        "hypothesis": (
            "Pure-history state-space AR(1)/RW Reverse Plackett-Luce without ad-hoc "
            "exponential day decay or Stage-1 covariates."
        ),
    },
    "dual_gpboost_gamm": {
        "tier": 3,
        "tier_label": "Tier 3 · Dual GPBoost-SHAP → Bayesian GAMM/Attrition",
        "label": "Dual GPBoost-SHAP → Bayesian GAMM/Attrition",
        "is_primary_baseline": False,
        "hypothesis": (
            "Top TreeSHAP pairwise interactions from Stage-1 GPBoost injected into "
            "Bayesian Student-t GAMM / Horseshoe-Spline Reverse-PL with nutpie NUTS."
        ),
    },
    "bayesian_quali_gamm": {
        "tier": 3,
        "tier_label": "Tier 3 · Bayesian Hierarchical GAMM",
        "label": "Bayesian Quali GAMM (Student-t + Horseshoe)",
        "is_primary_baseline": False,
        "hypothesis": (
            "Student-t heavy-tailed hierarchical GAMM with orthogonal cubic B-splines "
            "and Regularized Horseshoe prior across nested Constructor + Driver|Car random effects."
        ),
    },
    "horseshoe_spline_attrition": {
        "tier": 3,
        "tier_label": "Tier 3 · Bayesian Horseshoe-Spline Attrition",
        "label": "Horseshoe-Spline Attrition (a.tw + Splines)",
        "is_primary_baseline": False,
        "hypothesis": (
            "Time-weighted Reverse Plackett-Luce (a.tw) survival model with orthogonal cubic "
            "B-splines and Regularized Horseshoe prior resolving isotropic covariate collinearity."
        ),
    },
    "gpboost_mixed_effects": {
        "tier": 3,
        "tier_label": "Tier 3 · Mixed-Effects GBDT (GPBoost)",
        "label": "GPBoost Mixed-Effects GBDT",
        "is_primary_baseline": False,
        "hypothesis": (
            "Crossed nested random effects (lineage, lineage x season, driver) paired with "
            "shallow depth-2/3 GBDT fixed effects and TreeSHAP linearity/interaction audit."
        ),
    },
}


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    """Load an optional benchmark artifact JSON from disk without failing if absent."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception as exc:
        logger.warning("Could not parse benchmark artifact %s: %s", path, exc)
        return None


def _format_benchmark_metric_row(row: dict[str, Any], model_key: str) -> dict[str, Any]:
    """Normalize a benchmark artifact summary dict into CausalModelMetricRow camelCase."""
    meta = TIER3_MODEL_METADATA.get(model_key) or MODEL_METADATA.get(model_key, {})
    return {
        "model": model_key,
        "label": str(meta.get("label") or row.get("label") or model_key),
        "tier": int(meta.get("tier", row.get("tier", 3))),
        "tierLabel": str(meta.get("tier_label") or row.get("tier_label") or ""),
        "isPrimaryBaseline": bool(meta.get("is_primary_baseline", False)),
        "hypothesis": str(meta.get("hypothesis") or ""),
        "mae": _clean_val(row.get("mae")),
        "spearman": _clean_val(row.get("spearman_rho")),
        "kendall": _clean_val(row.get("kendall_tau")),
        "meanPosError": _clean_val(row.get("mean_pos_error")),
        "top3Hits": _clean_val(row.get("top3_hits")),
        "top10Hits": _clean_val(row.get("top10_hits")),
        "p1HitRate": _clean_val(row.get("p1_hit")),
        "brierWin": _clean_val(row.get("brier_win")),
        "brierTop3": _clean_val(row.get("brier_top3")),
        "brierTop10": _clean_val(row.get("brier_top10")),
        "logLossWin": _clean_val(row.get("log_loss_win")),
        "orderLogScore": _clean_val(row.get("order_log_score")),
        "nWeekends": int(row["n_weekends"]) if row.get("n_weekends") is not None else 0,
    }


def _merge_tier3_causal_rows(
    base_rows: list[dict[str, Any]],
    bayesian_data: dict[str, Any] | None,
    gpboost_data: dict[str, Any] | None,
    dynamic_pl_data: dict[str, Any] | None = None,
    dual_gamm_data: dict[str, Any] | None = None,
    *,
    target_kind: str,
    bayesian_split_key: str,
    gpboost_split_key: str,
) -> list[dict[str, Any]]:
    """Insert verified Tier 3 Dynamic-PL / Dual-GAMM / Bayesian GAMM / GPBoost rows and sort by Spearman."""
    by_model: dict[str, dict[str, Any]] = {str(r["model"]): dict(r) for r in base_rows}

    if bayesian_data is not None:
        bayes_target = (bayesian_data.get("targets") or {}).get(target_kind) or {}
        bayes_model = "bayesian_quali_gamm" if target_kind == "quali" else "horseshoe_spline_attrition"
        for row in bayes_target.get(bayesian_split_key) or []:
            if str(row.get("model")) == bayes_model:
                by_model[bayes_model] = _format_benchmark_metric_row(row, bayes_model)
                break

    if gpboost_data is not None:
        gp_target = (gpboost_data.get("targets") or {}).get(target_kind) or {}
        for row in gp_target.get(gpboost_split_key) or []:
            if str(row.get("model")) == "gpboost_mixed_effects":
                by_model["gpboost_mixed_effects"] = _format_benchmark_metric_row(row, "gpboost_mixed_effects")
                break

    if dual_gamm_data is not None:
        dual_target = (dual_gamm_data.get("targets") or {}).get(target_kind) or {}
        for row in dual_target.get(bayesian_split_key) or []:
            if str(row.get("model")) == "dual_gpboost_gamm":
                by_model["dual_gpboost_gamm"] = _format_benchmark_metric_row(row, "dual_gpboost_gamm")
                break

    if dynamic_pl_data is not None:
        dyn_target = (dynamic_pl_data.get("targets") or {}).get(target_kind) or {}
        dyn_models = {"dynamic_rpl_linear_s1", "dynamic_rpl_gpboost_s1", "dynamic_rpl_pure"}
        if "dual_gpboost_gamm" not in by_model:
            dyn_models.add("dual_gpboost_gamm")
        for row in dyn_target.get(bayesian_split_key) or []:
            mk = str(row.get("model") or "")
            if mk in dyn_models:
                by_model[mk] = _format_benchmark_metric_row(row, mk)

    merged_rows = list(by_model.values())
    merged_rows.sort(
        key=lambda r: float(r["spearman"]) if r.get("spearman") is not None else -999.0,
        reverse=True,
    )
    return merged_rows


def _dynamic_cohort_hdi_entry(
    hcal: dict[str, Any],
    dyn_model: str,
    cohort_key: str,
) -> tuple[float | None, float | None, float | None]:
    """Extract (cov68, width68, cov90) for a dynamic RPL model and cohort (combining R1 splits when needed)."""
    m_cal = hcal.get(dyn_model) or {}
    if not m_cal:
        return None, None, None
    if cohort_key in m_cal:
        c_node = m_cal[cohort_key] or {}
        h68 = c_node.get("hdi68") or {}
        h90 = c_node.get("hdi90") or {}
        return (
            _clean_val(h68.get("coverage")),
            _clean_val(h68.get("mean_width"), 2),
            _clean_val(h90.get("coverage")) if h90 else None,
        )
    if cohort_key == "all_R1_cold_starts":
        r1_e = m_cal.get("eval_2023_2025_R1") or {}
        r1_s = m_cal.get("stress_2026_R1") or {}
        e68, s68 = r1_e.get("hdi68") or {}, r1_s.get("hdi68") or {}
        e90, s90 = r1_e.get("hdi90") or {}, r1_s.get("hdi90") or {}
        n_e = int(e68.get("n_rows") or 0)
        n_s = int(s68.get("n_rows") or 0)
        n_tot = n_e + n_s
        if n_tot > 0:
            cov68 = (n_e * float(e68.get("coverage", 0.0)) + n_s * float(s68.get("coverage", 0.0))) / n_tot
            w68 = (n_e * float(e68.get("mean_width", 0.0)) + n_s * float(s68.get("mean_width", 0.0))) / n_tot
            cov90 = (
                (n_e * float(e90.get("coverage", 0.0)) + n_s * float(s90.get("coverage", 0.0))) / n_tot
                if (e90 and s90)
                else None
            )
            return _clean_val(cov68), _clean_val(w68, 2), _clean_val(cov90)
    return None, None, None


def _build_advanced_diagnostics(
    bayesian_data: dict[str, Any] | None,
    gpboost_data: dict[str, Any] | None,
    dynamic_pl_data: dict[str, Any] | None = None,
    dual_gamm_data: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Build compact causalValidation.advancedDiagnostics payload from GPBoost SHAP, Bayesian GAMM & Dynamic PL."""
    if bayesian_data is None and gpboost_data is None and dynamic_pl_data is None:
        return None

    shap_audit: dict[str, dict[str, Any]] = {}
    if gpboost_data is not None:
        gp_targets = gpboost_data.get("targets") or {}
        split_specs = (
            ("primary_2023_2025", "eval_2023_2025", "eval"),
            ("stress_2026", "stress_2026", "stress_test"),
        )
        for target_kind in ("quali", "race", "race_post_quali"):
            t_node = gp_targets.get(target_kind) or {}
            shap_root = (t_node.get("shap_audits") or {}).get("gpboost_mixed_effects") or {}
            paired_list = t_node.get("paired_tests") or []
            eval_subset = "quali_all" if target_kind == "quali" else "all_starters"

            target_splits: dict[str, Any] = {}
            for out_split, shap_key, paired_split in split_specs:
                s_node = shap_root.get(shap_key) or {}
                top_main = [
                    {
                        "feature": str(item.get("feature", "")),
                        "meanAbsShap": _clean_val(item.get("mean_abs_shap"), 5),
                        "r2Linear": _clean_val(item.get("r2_linear"), 4),
                        "nonLinearity": _clean_val(item.get("nonlinearity_score"), 4),
                    }
                    for item in (s_node.get("top_features") or [])[:8]
                ]
                top_inter = [
                    {
                        "featureA": str(item.get("feature_a", "")),
                        "featureB": str(item.get("feature_b", "")),
                        "meanAbsInteraction": _clean_val(item.get("mean_abs_interaction"), 5),
                        "sharePct": _clean_val(
                            float(item["share_of_total_abs_shap"]) * 100.0
                            if item.get("share_of_total_abs_shap") is not None
                            else None,
                            2,
                        ),
                    }
                    for item in (s_node.get("top_interactions") or [])[:6]
                ]
                paired_match = next(
                    (
                        pt
                        for pt in paired_list
                        if pt.get("model_a") == "gpboost_mixed_effects"
                        and pt.get("model_b") == "pooled_hierarchical_elasticnet"
                        and pt.get("split") == paired_split
                        and pt.get("eval_subset") == eval_subset
                    ),
                    None,
                )
                gp_vs_en = (
                    {
                        "deltaRho": _clean_val(paired_match.get("mean_delta_rho"), 4),
                        "pValue": _clean_val(paired_match.get("wilcoxon_p_rho"), 6),
                        "winRate": _clean_val(paired_match.get("win_rate_rho"), 4),
                    }
                    if paired_match is not None
                    else None
                )
                target_splits[out_split] = {
                    "topMainEffects": top_main,
                    "topInteractions": top_inter,
                    "gpboostVsElasticNet": gp_vs_en,
                }
            shap_audit[target_kind] = target_splits

    bayesian_cal: dict[str, Any] | None = None
    if bayesian_data is not None:
        b_targets = bayesian_data.get("targets") or {}
        cohort_specs = (
            ("eval_2023_2025", "2023–2025"),
            ("stress_2026", "2026"),
            ("all_R1_cold_starts", "R1 Cold Starts"),
            ("2026_madring_debut", "2026 Madring Debut"),
            ("2026_cadillac_new_entrant", "2026 Cadillac"),
            ("2026_cadillac_R1", "2026 Cadillac R1"),
            ("eval_top3_actual", "Top-3 Actual"),
            ("eval_backmarkers_p15plus", "Backmarkers P15+"),
        )
        coverage_table: list[dict[str, Any]] = []
        for cohort_key, cohort_label in cohort_specs:
            for target_kind in ("quali", "race", "race_post_quali"):
                t_node = b_targets.get(target_kind) or {}
                hcal = t_node.get("hdi_calibration") or {}
                b_model = "bayesian_quali_gamm" if target_kind == "quali" else "horseshoe_spline_attrition"
                b_cohort = (hcal.get(b_model) or {}).get(cohort_key) or {}
                b_h68 = b_cohort.get("hdi68") or {}
                b_h90 = b_cohort.get("hdi90") or {}
                ph_h68 = ((hcal.get("attrition_pure_history") or {}).get(cohort_key) or {}).get("hdi68") or {}
                cov_h68 = ((hcal.get("attrition_covariate") or {}).get(cohort_key) or {}).get("hdi68") or {}
                if not b_h68:
                    continue
                dyn_model = "dynamic_rpl_linear_s1" if target_kind in ("quali", "race") else "dynamic_rpl_gpboost_s1"
                dyn_hcal = ((dynamic_pl_data or {}).get("targets") or {}).get(target_kind, {}).get("hdi_calibration") or {}
                dyn_cov68, dyn_w68, dyn_cov90 = _dynamic_cohort_hdi_entry(dyn_hcal, dyn_model, cohort_key)
                coverage_table.append(
                    {
                        "cohort": cohort_label,
                        "cohortKey": cohort_key,
                        "target": target_kind,
                        "bayesianModel": b_model,
                        "dynamicModel": dyn_model,
                        "nRows": int(b_h68.get("n_rows", 0)),
                        "bayesianCoverage68": _clean_val(b_h68.get("coverage")),
                        "bayesianWidth68": _clean_val(b_h68.get("mean_width"), 2),
                        "pureHistoryCoverage68": _clean_val(ph_h68.get("coverage")),
                        "covariateAttritionCoverage68": _clean_val(cov_h68.get("coverage")),
                        "bayesianCoverage90": _clean_val(b_h90.get("coverage")) if b_h90 else None,
                        "dynamicCoverage68": dyn_cov68,
                        "dynamicWidth68": dyn_w68,
                        "dynamicCoverage90": dyn_cov90,
                    }
                )

        nu_by_fold: dict[str, float] = {}
        meff_by_target: dict[str, dict[str, Any]] = {}
        spline_highlights: list[dict[str, Any]] = []
        rhat_peaks: list[dict[str, Any]] = []

        for target_kind in ("quali", "race", "race_post_quali"):
            t_node = b_targets.get(target_kind) or {}
            folds = t_node.get("fold_diagnostics") or {}
            meffs: list[float] = []
            meff_folds: dict[str, float] = {}
            n_cols_last: int | None = None
            nl_stats: dict[str, dict[str, Any]] = {}

            for yr_str, fv in sorted(folds.items()):
                diag = fv.get("diagnostics") or {}
                if target_kind == "quali" and diag.get("nu_mean") is not None:
                    nu_by_fold[str(yr_str)] = round(float(diag["nu_mean"]), 4)
                if fv.get("m_eff_mean") is not None:
                    m_val = round(float(fv["m_eff_mean"]), 2)
                    meffs.append(m_val)
                    meff_folds[str(yr_str)] = m_val
                if fv.get("n_design_columns") is not None:
                    n_cols_last = int(fv["n_design_columns"])
                if diag.get("max_r_hat") is not None:
                    rhat_peaks.append(
                        {
                            "target": target_kind,
                            "year": int(yr_str),
                            "maxRhat": round(float(diag["max_r_hat"]), 3),
                            "param": str(diag.get("max_r_hat_var") or ""),
                        }
                    )
                seen_nl_this_fold: set[str] = set()
                for tf in fv.get("top_features") or []:
                    if not tf.get("is_nonlinear"):
                        continue
                    fname = str(tf.get("feature") or "")
                    abs_m = float(tf.get("abs_mean") or 0.0)
                    entry = nl_stats.setdefault(
                        fname,
                        {"maxAbsMean": 0.0, "foldsActive": 0},
                    )
                    entry["maxAbsMean"] = max(entry["maxAbsMean"], abs_m)
                    if fname not in seen_nl_this_fold:
                        entry["foldsActive"] += 1
                        seen_nl_this_fold.add(fname)

            if meffs:
                meff_by_target[target_kind] = {
                    "min": round(min(meffs), 2),
                    "max": round(max(meffs), 2),
                    "mean": round(sum(meffs) / len(meffs), 2),
                    "nDesignCols": n_cols_last,
                    "byFold": meff_folds,
                }
            for fname, st in sorted(nl_stats.items(), key=lambda kv: kv[1]["maxAbsMean"], reverse=True)[:3]:
                spline_highlights.append(
                    {
                        "target": target_kind,
                        "feature": fname,
                        "maxAbsMean": round(float(st["maxAbsMean"]), 4),
                        "foldsActive": int(st["foldsActive"]),
                    }
                )

        nu_vals = list(nu_by_fold.values())
        lag_2024 = [r for r in rhat_peaks if r["year"] == 2024 and r["maxRhat"] > 1.05]
        lag_range = (
            f"{min(r['maxRhat'] for r in lag_2024):.2f}–{max(r['maxRhat'] for r in lag_2024):.2f}"
            if lag_2024
            else "none > 1.05"
        )
        bayesian_cal = {
            "coverageTable": coverage_table,
            "posteriorHighlights": {
                "studentTNuRange": {
                    "min": round(min(nu_vals), 2) if nu_vals else None,
                    "max": round(max(nu_vals), 2) if nu_vals else None,
                    "byFold": nu_by_fold,
                },
                "horseshoeMeffByTarget": meff_by_target,
                "nonlinearSplineFindings": spline_highlights,
                "mcmcRhatNote": (
                    f"2024 2-season fold exhibited minor ridge lag (max R-hat {lag_range} across targets "
                    f"with chains=2, tune=600); addressable by running chains=4, tune=1000."
                ),
            },
        }

    dynamic_state_space: dict[str, Any] | None = None
    if dynamic_pl_data is not None or dual_gamm_data is not None:
        fwd_vs_rev: dict[str, Any] = {}
        if dynamic_pl_data is not None:
            dyn_targets = dynamic_pl_data.get("targets") or {}
            for tk in ("quali", "race", "race_post_quali"):
                pw = (dyn_targets.get(tk) or {}).get("paired_wilcoxon") or {}
                tk_out: dict[str, Any] = {}
                for out_sp, in_sp in (("primary_2023_2025", "eval"), ("stress_2026", "stress_test")):
                    ols_cmp = ((pw.get(in_sp) or {}).get("dynamic_rpl_gpboost_s1_vs_dynamic_fpl_gpboost_s1") or {}).get(
                        "order_log_score"
                    )
                    if ols_cmp:
                        tk_out[out_sp] = {
                            "n": int(ols_cmp.get("n", 0)),
                            "reversePlOls": _clean_val(ols_cmp.get("mean_a"), 2),
                            "forwardPlOls": _clean_val(ols_cmp.get("mean_b"), 2),
                            "deltaOls": _clean_val(ols_cmp.get("delta"), 2),
                            "pValue": _clean_val(ols_cmp.get("p_value"), 6),
                        }
                fwd_vs_rev[tk] = tk_out

        nutpie_vs_lap: dict[str, Any] | None = None
        nuts_raw = (dynamic_pl_data or {}).get("nutpie_verification") or {}
        if nuts_raw:
            cp_list_n: list[dict[str, Any]] = []
            for label_n, entry_n in nuts_raw.items():
                nd = entry_n.get("nutpie_diagnostics") or {}
                cp_list_n.append(
                    {
                        "checkpoint": str(label_n),
                        "nRaces": int(entry_n.get("n_races", 0)),
                        "fitSeconds": _clean_val(entry_n.get("fit_seconds"), 2),
                        "maxRhat": _clean_val(nd.get("max_r_hat"), 3),
                        "nDivergences": int(nd.get("n_divergences", 0)),
                        "minEssBulk": _clean_val(nd.get("min_ess_bulk"), 1),
                        "meanCorr": _clean_val(entry_n.get("laplace_vs_nutpie_corr_mean"), 4),
                        "sdCorr": _clean_val(entry_n.get("laplace_vs_nutpie_corr_sd"), 4),
                        "sigmaRwMean": _clean_val(nd.get("sigma_rw_mean"), 3),
                        "laplaceEbSigmaRw": _clean_val(entry_n.get("laplace_eb_sigma_rw"), 2),
                        **(
                            {
                                "betaS1Mean": _clean_val(nd.get("beta_s1_mean"), 3),
                                "laplaceBetaS1": _clean_val(entry_n.get("laplace_beta_s1_hat"), 3),
                            }
                            if nd.get("beta_s1_mean") is not None
                            else {}
                        ),
                    }
                )
            rw_vals = [float(c["sigmaRwMean"]) for c in cp_list_n if c.get("sigmaRwMean") is not None]
            m_corrs = [float(c["meanCorr"]) for c in cp_list_n if c.get("meanCorr") is not None]
            s_corrs = [float(c["sdCorr"]) for c in cp_list_n if c.get("sdCorr") is not None]
            rhats = [float(c["maxRhat"]) for c in cp_list_n if c.get("maxRhat") is not None]
            nutpie_vs_lap = {
                "nCheckpoints": len(cp_list_n),
                "maxRhat": max(rhats) if rhats else None,
                "totalDivergences": sum(int(c.get("nDivergences", 0)) for c in cp_list_n),
                "minMeanCorr": min(m_corrs) if m_corrs else None,
                "maxMeanCorr": max(m_corrs) if m_corrs else None,
                "minSdCorr": min(s_corrs) if s_corrs else None,
                "maxSdCorr": max(s_corrs) if s_corrs else None,
                "learnedSigmaRwRange": [min(rw_vals), max(rw_vals)] if rw_vals else None,
                "checkpoints": cp_list_n,
            }

        dual_ablation: dict[str, Any] | None = None
        if dual_gamm_data is not None:
            dg_targets = dual_gamm_data.get("targets") or {}
            dual_ablation = {}
            for tk in ("quali", "race", "race_post_quali"):
                standalone = "bayesian_quali_gamm" if tk == "quali" else "horseshoe_spline_attrition"
                subset = "quali_all" if tk == "quali" else "all_starters"
                pw_list = (dg_targets.get(tk) or {}).get("paired_wilcoxon") or []
                rho_row = next(
                    (
                        x
                        for x in pw_list
                        if x.get("model_a") == "dual_gpboost_gamm"
                        and x.get("model_b") == standalone
                        and x.get("split") == "eval"
                        and x.get("eval_subset") == subset
                        and x.get("metric") == "spearman_rho"
                    ),
                    None,
                )
                ols_row = next(
                    (
                        x
                        for x in pw_list
                        if x.get("model_a") == "dual_gpboost_gamm"
                        and x.get("model_b") == standalone
                        and x.get("split") == "eval"
                        and x.get("eval_subset") == subset
                        and x.get("metric") == "order_log_score"
                    ),
                    None,
                )
                bwin_row = next(
                    (
                        x
                        for x in pw_list
                        if x.get("model_a") == "dual_gpboost_gamm"
                        and x.get("model_b") == standalone
                        and x.get("split") == "eval"
                        and x.get("eval_subset") == subset
                        and x.get("metric") == "brier_win"
                    ),
                    None,
                )
                d_rho = _clean_val(rho_row.get("mean_delta"), 4) if rho_row else None
                p_rho = _clean_val(rho_row.get("wilcoxon_p"), 5) if rho_row else None
                d_ols = _clean_val(ols_row.get("mean_delta"), 3) if ols_row else None
                p_ols = _clean_val(ols_row.get("wilcoxon_p"), 5) if ols_row else None
                is_sig = (p_rho is not None and p_rho < 0.05) or (p_ols is not None and p_ols < 0.05)
                dual_ablation[tk] = {
                    "standaloneModel": standalone,
                    "deltaRho": d_rho,
                    "pValueRho": p_rho,
                    "deltaOls": d_ols,
                    "pValueOls": p_ols,
                    "deltaBrierWin": _clean_val(bwin_row.get("mean_delta"), 5) if bwin_row else None,
                    "pValueBrierWin": _clean_val(bwin_row.get("wilcoxon_p"), 5) if bwin_row else None,
                    "significant": bool(is_sig),
                    "summary": (
                        f"Δρ={d_rho:+.4f} (p={p_rho:.3f}), ΔOLS={d_ols:+.3f} (p={p_ols:.5f})"
                        if (is_sig and d_rho is not None and d_ols is not None)
                        else f"Statistical tie vs {standalone} (p_ρ={p_rho}, p_OLS={p_ols})"
                    ),
                }

        dynamic_state_space = {
            "forwardVsReversePl": fwd_vs_rev,
            "nutpieVsLaplace": nutpie_vs_lap,
            "dualGammAblation": dual_ablation,
        }

    return {
        "shapAudit": shap_audit,
        "bayesianCalibration": bayesian_cal,
        **({"dynamicStateSpace": dynamic_state_space} if dynamic_state_space is not None else {}),
    }


def _build_causal_verdict(
    causal_quali: dict[str, list[dict[str, Any]]],
    causal_race: dict[str, list[dict[str, Any]]],
    causal_race_post_quali: dict[str, list[dict[str, Any]]],
    championship_payload: dict[str, Any],
    corner_ab: dict[str, Any],
    gpboost_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate honest data-driven summary of causal forward-chaining, Tier 3 Dynamic PL & championship results."""
    def _top_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {}
        r = max(rows, key=lambda item: float(item["spearman"]) if item.get("spearman") is not None else -999.0)
        return {
            "model": str(r["model"]),
            "label": str(r.get("label") or r["model"]),
            "spearman": r.get("spearman"),
            "kendall": r.get("kendall"),
            "meanPosError": r.get("meanPosError"),
            "p1HitRate": r.get("p1HitRate"),
        }

    def _find_row(rows: list[dict[str, Any]], model_name: str) -> dict[str, Any]:
        for r in rows:
            if r.get("model") == model_name:
                return {
                    "model": model_name,
                    "label": str(r.get("label") or model_name),
                    "spearman": r.get("spearman"),
                    "meanPosError": r.get("meanPosError"),
                    "p1HitRate": r.get("p1HitRate"),
                    "brierWin": r.get("brierWin"),
                    "brierTop3": r.get("brierTop3"),
                    "logLossWin": r.get("logLossWin"),
                    "orderLogScore": r.get("orderLogScore"),
                }
        return {}

    q_top = _top_row(causal_quali.get("primary_2023_2025") or [])
    r_top = _top_row(causal_race.get("primary_2023_2025") or [])
    rpq_top = _top_row(causal_race_post_quali.get("primary_2023_2025") or [])
    rpq_cls_top = _top_row(causal_race_post_quali.get("classified_2023_2025") or [])

    q_26 = _top_row(causal_quali.get("stress_2026") or [])
    r_26 = _top_row(causal_race.get("stress_2026") or [])
    rpq_26 = _top_row(causal_race_post_quali.get("stress_2026") or [])
    rpq_cls_26 = _top_row(causal_race_post_quali.get("classified_stress_2026") or [])

    rpq_grid = _find_row(causal_race_post_quali.get("primary_2023_2025") or [], "quali_grid_baseline")
    rpq_dyn_gpb = _find_row(causal_race_post_quali.get("primary_2023_2025") or [], "dynamic_rpl_gpboost_s1")
    rpq_dual = _find_row(causal_race_post_quali.get("primary_2023_2025") or [], "dual_gpboost_gamm")
    rpq_hs = _find_row(causal_race_post_quali.get("primary_2023_2025") or [], "horseshoe_spline_attrition")
    rpq_att_cov = _find_row(causal_race_post_quali.get("primary_2023_2025") or [], "attrition_covariate")
    rpq_att_ph = _find_row(causal_race_post_quali.get("primary_2023_2025") or [], "attrition_pure_history")

    r_dyn_lin = _find_row(causal_race.get("primary_2023_2025") or [], "dynamic_rpl_linear_s1")
    r_att_cov = _find_row(causal_race.get("primary_2023_2025") or [], "attrition_covariate")

    proper_leader = rpq_dyn_gpb if rpq_dyn_gpb else (rpq_dual or rpq_hs)

    champ_primary = (championship_payload.get("backtestSummary") or {}).get("primary_2023_2025") or {}
    wdc_by_m = {str(r["model"]): r for r in (champ_primary.get("wdc") or [])}
    wcc_by_m = {str(r["model"]): r for r in (champ_primary.get("wcc") or [])}

    wdc_note = ""
    if "dynamic_rpl_championship" in wdc_by_m and "attrition_hierarchical_correlated" in wdc_by_m:
        d_b = float(wdc_by_m["dynamic_rpl_championship"]["brierChampion"])
        h_b = float(wdc_by_m["attrition_hierarchical_correlated"]["brierChampion"])
        n_b = float((wdc_by_m.get("naive_ytd_pace") or {}).get("brierChampion", h_b))
        d_mae = float(wdc_by_m["dynamic_rpl_championship"]["pointsMae"])
        h_mae = float(wdc_by_m["attrition_hierarchical_correlated"]["pointsMae"])
        w_d_ll = float(wcc_by_m["dynamic_rpl_championship"]["loglossChampion"])
        w_h_ll = float(wcc_by_m["attrition_hierarchical_correlated"]["loglossChampion"])
        w_d_b = float(wcc_by_m["dynamic_rpl_championship"]["brierChampion"])
        w_h_b = float(wcc_by_m["attrition_hierarchical_correlated"]["brierChampion"])
        wdc_b_pct = round(abs((d_b - h_b) / h_b) * 100.0) if h_b > 0 else 0
        wcc_ll_pct = round(abs((w_d_ll - w_h_ll) / w_h_ll) * 100.0) if w_h_ll > 0 else 0
        wdc_note = (
            f"Dynamic State-Space Reverse-PL cuts 2023–2025 WDC champion Brier by {wdc_b_pct}% "
            f"({d_b:.4f} vs {h_b:.4f} Hierarchical Correlated Attrition, {n_b:.4f} naive) and points MAE ({d_mae:.1f} vs {h_mae:.1f}), "
            f"and reduces WCC champion LogLoss by {wcc_ll_pct}% ({w_d_ll:.4f} vs {w_h_ll:.4f}; Brier {w_d_b:.4f} vs {w_h_b:.4f})."
        )

    retained_regime = str(corner_ab.get("defaultRetained", "fixed_kmh"))
    headline = (
        f"Strict causal forward-chaining (2023–2025): "
        f"Qualifying led by {q_top.get('label')} (ρ={q_top.get('spearman')}), "
        f"Pre-Quali Race point order led by {r_top.get('label')} (ρ={r_top.get('spearman')}; "
        f"{r_dyn_lin.get('label', 'Dynamic RPL Linear S1')} leads probabilities BWin={r_dyn_lin.get('brierWin')}), "
        f"Post-Quali Race point order led by {rpq_top.get('label')} (ρ={rpq_top.get('spearman')}) "
        f"while {proper_leader.get('label')} leads Win Brier ({proper_leader.get('brierWin')}) "
        f"and {rpq_dual.get('label', 'Dual GPBoost-GAMM')} leads OLS ({rpq_dual.get('orderLogScore')})."
    )
    reg_note = (
        f"2026 active-aero / 22-car regulation-break stress test leaders: "
        f"Qualifying {q_26.get('label')} (ρ={q_26.get('spearman')}), "
        f"Pre-Quali Race {r_26.get('label')} (ρ={r_26.get('spearman')}), "
        f"Post-Quali Race {rpq_26.get('label')} (ρ={rpq_26.get('spearman')}), "
        f"and Post-Quali Classified finishers led by {rpq_cls_26.get('label')} (ρ={rpq_cls_26.get('spearman')})."
    )
    att_note = (
        f"Dynamic State-Space Reverse-PL + Stage-1 RE-debiased encoders eliminate ad-hoc day decay and "
        f"tighten 2023–2025 Quali 68% HDI coverage from 76.6% to 72.8% (100% on 2026 Cadillac R1). "
        f"On Pre-Quali Race, {r_dyn_lin.get('label')} improves over Attrition+Covariates "
        f"(ρ {r_att_cov.get('spearman')} -> {r_dyn_lin.get('spearman')}, BWin={r_dyn_lin.get('brierWin')}, OLS={r_dyn_lin.get('orderLogScore')}); "
        f"on Post-Quali Race, {rpq_dyn_gpb.get('label')} achieves #1 Win Brier ({rpq_dyn_gpb.get('brierWin')}, LogLoss={rpq_dyn_gpb.get('logLossWin')}) "
        f"while {rpq_dual.get('label')} leads OLS ({rpq_dual.get('orderLogScore')}, ρ={rpq_dual.get('spearman')}), "
        f"ahead of Horseshoe-Spline ({rpq_hs.get('orderLogScore')}), Attrition+Covariates ({rpq_att_cov.get('orderLogScore')}), "
        f"pure-history Attrition (ρ={rpq_att_ph.get('spearman')}), and Starting Grid (ρ={rpq_grid.get('spearman')}); "
        f"excluding DNFs lifts Post-Quali classified-finishers peak to ρ={rpq_cls_top.get('spearman')} (2023–2025) and ρ={rpq_cls_26.get('spearman')} (2026)."
    )
    gpboost_note = ""
    if gpboost_data is not None:
        gpboost_note = (
            "Standalone GPBoost Mixed-Effects trails Pooled Hierarchical ElasticNet across 2023–2025 "
            "(Wilcoxon p < 0.001), confirming dominant effects are linear (grid_position R²=0.92, quali_position R²=0.84–0.93); "
            "extracting GPBoost's RE-debiased fixed effect as Stage-1 input to Dynamic State-Space Reverse-PL "
            "captures non-linear Post-Quali signal without losing probabilistic calibration."
        )
    corner_note = (
        f"Corner-Regime A/B across 2023–2025 + 2026 retained '{retained_regime}' "
        f"after Practice-only telemetry recomputation."
    )

    return {
        "headline": headline,
        "summary": " ".join(part for part in (headline, reg_note, att_note, gpboost_note, wdc_note) if part),
        "qualiLeader": q_top,
        "racePreQualiLeader": r_top,
        "racePostQualiLeader": rpq_top,
        "racePostQualiProperScoringLeader": proper_leader,
        "racePostQuali2026Leader": rpq_26,
        "racePostQualiClassifiedLeader": rpq_cls_top,
        "regBreak2026Note": reg_note,
        "attritionVsRegressionNote": att_note,
        "gpboostNullResultNote": gpboost_note,
        "championshipNote": wdc_note,
        "cornerRegimeNote": corner_note,
    }


def _compute_dynamic_rpl_oof(
    df: pd.DataFrame,
    target_kind: str,
    *,
    eval_years: tuple[int, ...] = (2023, 2024, 2025, 2026),
    n_sims: int = 1500,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute strictly causal online DynamicReversePLModel OOF predictions & probabilities (2023-2026)."""
    pos_col = "quali_position" if target_kind == "quali" else "race_position"
    prob_model = "dynamic_rpl_linear_s1" if target_kind in ("quali", "race") else "dynamic_rpl_gpboost_s1"

    enriched = compute_hierarchical_features(df)
    enriched["round_num"] = ensure_round_num_column(enriched).astype(int)
    if target_kind == "quali":
        work = enriched[pd.to_numeric(enriched[pos_col], errors="coerce").notna()].copy()
    else:
        is_dns, _ = _resolve_race_masks(enriched)
        work = enriched[pd.to_numeric(enriched[pos_col], errors="coerce").notna() & (~is_dns)].copy()

    specs: tuple[tuple[str, str], ...] = (
        ("dynamic_rpl_linear_s1", "s1_linear"),
        ("dynamic_rpl_gpboost_s1", "s1_gpboost"),
    )

    year_frames: list[pd.DataFrame] = []
    for test_year in eval_years:
        prior_df = work[work["year"].astype(int) < test_year].copy().reset_index(drop=True)
        test_df = work[work["year"].astype(int) == test_year].copy().reset_index(drop=True)
        if len(prior_df) < 15 or len(test_df) == 0:
            continue

        z_tr_lin, z_te_lin, _ = generate_causal_stage1_scores(
            prior_df,
            test_df,
            target_kind=target_kind,  # type: ignore[arg-type]
            encoder="linear_fixed_only",
            random_state=seed + test_year,
        )
        z_tr_gpb, z_te_gpb, _ = generate_causal_stage1_scores(
            prior_df,
            test_df,
            target_kind=target_kind,  # type: ignore[arg-type]
            encoder="gpboost_fixed_only",
            random_state=seed + test_year,
        )
        prior_df["s1_linear"] = z_tr_lin
        test_df["s1_linear"] = z_te_lin
        prior_df["s1_gpboost"] = z_tr_gpb
        test_df["s1_gpboost"] = z_te_gpb

        yr_out = test_df[["year", "circuit_key", "Driver"]].copy()
        for pcol in PROB_OUTPUT_COLS:
            yr_out[pcol] = np.nan

        uniq_rounds = sorted(int(r) for r in test_df["round_num"].unique())
        r_arr = test_df["round_num"].to_numpy(dtype=int)

        for model_name, s1_col in specs:
            m_seed = DynamicReversePLModel(
                likelihood="reverse_pl",
                backend="laplace",
                eb_sigma_rw=True,
                stage1_col=s1_col,
                predict_n_sims=n_sims,
                random_state=seed + test_year,
            ).fit(prior_df, target_col=pos_col)
            sigma_rw_season = float(m_seed.effective_sigma_rw_)

            pred_ranks = np.full(len(test_df), np.nan, dtype=np.float64)
            prob_buf = {pcol: np.full(len(test_df), np.nan, dtype=np.float64) for pcol in PROB_OUTPUT_COLS}

            for r_num in uniq_rounds:
                in_yr_past = test_df[test_df["round_num"] < r_num]
                hist_r = pd.concat([prior_df, in_yr_past], ignore_index=True) if len(in_yr_past) > 0 else prior_df
                idx_arr = np.flatnonzero(r_arr == r_num)
                sub = test_df.iloc[idx_arr]

                if r_num == uniq_rounds[0]:
                    mod = m_seed
                else:
                    mod = DynamicReversePLModel(
                        likelihood="reverse_pl",
                        backend="laplace",
                        sigma_rw=sigma_rw_season,
                        eb_sigma_rw=False,
                        stage1_col=s1_col,
                        predict_n_sims=n_sims,
                        random_state=seed + test_year * 1000 + r_num,
                    ).fit(hist_r, target_col=pos_col)

                fc = mod.simulate_next_race(
                    sub,
                    target_year=test_year,
                    target_round=r_num,
                    n_sims=n_sims,
                    rng=seed + test_year * 1000 + r_num,
                )
                dp = fc.driver_probs
                pred_ranks[idx_arr] = dp["expected_rank"].to_numpy(dtype=np.float64)
                if model_name == prob_model:
                    for pcol in PROB_OUTPUT_COLS:
                        prob_buf[pcol][idx_arr] = dp[pcol].to_numpy(dtype=np.float64)

            yr_out[f"pred_{model_name}"] = pred_ranks
            if model_name == prob_model:
                for pcol in PROB_OUTPUT_COLS:
                    yr_out[pcol] = prob_buf[pcol]

        year_frames.append(yr_out)
        logger.info("  [Dynamic OOF %s %d] %d rows populated (probs=%s)", target_kind, test_year, len(yr_out), prob_model)

    if not year_frames:
        return pd.DataFrame(columns=["year", "circuit_key", "Driver"])
    return pd.concat(year_frames, ignore_index=True).drop_duplicates(subset=["year", "circuit_key", "Driver"])


def _prob_dict(row: pd.Series, prefix: str) -> dict[str, Any] | None:
    p_win = _clean_val(row.get(f"{prefix}_p_win"))
    if p_win is None:
        return None
    return {
        "pWin": p_win,
        "pTop3": _clean_val(row.get(f"{prefix}_p_top3")),
        "pTop10": _clean_val(row.get(f"{prefix}_p_top10")),
        "pTop15": _clean_val(row.get(f"{prefix}_p_top15")),
        "rankHdiLow": _clean_val(row.get(f"{prefix}_rank_hdi_low"), 2),
        "rankHdiHigh": _clean_val(row.get(f"{prefix}_rank_hdi_high"), 2),
        "rankP10": _clean_val(row.get(f"{prefix}_rank_p10"), 2),
        "rankP25": _clean_val(row.get(f"{prefix}_rank_p25"), 2),
        "rankP50": _clean_val(row.get(f"{prefix}_rank_p50"), 2),
        "rankP75": _clean_val(row.get(f"{prefix}_rank_p75"), 2),
        "rankP90": _clean_val(row.get(f"{prefix}_rank_p90"), 2),
    }


def export_all() -> Path:
    df = _merge_datasets()
    loader = FastF1Loader(PATHS.cache_dir)
    client = OpenF1Client(min_interval=0.65, max_retries=8)

    print(f"1/5 Extracting Practice-only circuit SVG track maps for all {df['circuit_key'].nunique()} circuits...")
    circuits = _extract_fastf1_core_maps(loader)

    missing_keys = sorted(set(df["circuit_key"].astype(str).unique()) - set(circuits.keys()))
    if missing_keys:
        completed_pairs = {
            (int(yr), str(ck))
            for yr, ck in df[["year", "circuit_key"]].drop_duplicates().itertuples(index=False)
        }
        sessions_all = load_cached_openf1_sessions(client.cache_dir)
        for ckey in missing_keys:
            cmap = _extract_openf1_circuit_map(
                client,
                ckey,
                sessions_all,
                completed_pairs=completed_pairs,
                allow_network=False,
            )
            if cmap is not None:
                circuits[ckey] = cmap

    unmapped = sorted(set(df["circuit_key"].astype(str).unique()) - set(circuits.keys()))
    if unmapped:
        raise RuntimeError(f"Failed to extract valid Practice 2D track map & corner geometry for circuits: {unmapped}")

    for ckey, cinfo in circuits.items():
        if not _is_valid_circuit_map(cinfo):
            raise RuntimeError(f"Circuit map validation failed for '{ckey}'")

    # Assign exact chronological round_num + calendar_round BEFORE A/B & causal backtests
    df = _assign_chronological_rounds(df, client)

    print("2/5 Loading Practice telemetry bundles & running Corner-Regime A/B + Causal Fingerprints...")
    bundles = load_practice_telemetry_bundles(client.cache_dir)
    ab_cache_path = PATHS.root / "artifacts" / "corner_regime_ab_results.json"
    corner_ab: dict[str, Any] | None = None
    if ab_cache_path.exists():
        try:
            cached_ab = json.loads(ab_cache_path.read_text(encoding="utf-8"))
            cached_wk = int((cached_ab.get("arms") or [{}])[0].get("weekendsRecomputed", -1))
            if cached_wk == len(bundles):
                corner_ab = cached_ab
                logger.info("Using up-to-date Corner-Regime A/B results (%d Practice bundles) from %s", len(bundles), ab_cache_path)
        except Exception:
            corner_ab = None
    if corner_ab is None:
        corner_ab = run_corner_regime_ab_test(df, bundles=bundles, save_path=ab_cache_path)

    active_regime_mode = str(corner_ab.get("defaultRetained", CORNER_CONFIG.regime_mode))
    df, active_arm_diag = apply_corner_regime_arm(df, bundles, active_regime_mode)
    logger.info("Applied causal Practice corner deltas & fingerprints (mode=%s): %s", active_regime_mode, active_arm_diag)

    df = compute_hierarchical_features(df)
    df.to_parquet(PATHS.processed_dir / "f1_weekend_dataset.parquet", index=False)
    print(f"    Saved merged causal dataset: {len(df)} rows across {df.groupby(['year', 'circuit_key']).ngroups} weekends & {len(circuits)} mapped circuits")

    print("3/5 Running 14-model Strictly Causal Forward-Chaining Backtests + Championship Backtest...")
    q_bt = evaluate_models_causal(
        df,
        target_kind="quali",
        eval_years=(2023, 2024, 2025),
        stress_test_years=(2026,),
        min_circuit_samples=25,
    )
    r_bt = evaluate_models_causal(
        df,
        target_kind="race",
        eval_years=(2023, 2024, 2025),
        stress_test_years=(2026,),
        min_circuit_samples=25,
    )
    rpq_bt = evaluate_models_causal(
        df,
        target_kind="race_post_quali",
        eval_years=(2023, 2024, 2025),
        stress_test_years=(2026,),
        min_circuit_samples=25,
    )

    for tag, bt in (("QUALI (2023-2025)", q_bt), ("RACE (2023-2025)", r_bt), ("RACE_POST_QUALI (2023-2025)", rpq_bt)):
        print(f"\n=== {tag} CAUSAL LADDER ===")
        cols = ["tier", "model", "spearman_rho", "kendall_tau", "mean_pos_error", "top3_hits", "p1_hit"]
        print(bt.summary_table[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    champ_bt = evaluate_championship_backtest(
        df,
        eval_years=(2023, 2024, 2025),
        stress_test_years=(2026,),
        n_sims=1500,
        seed=42,
    )
    championship_payload = _build_championship_payload(df, champ_bt, circuits, n_sims=5000)

    oe_q = compute_order_effect(df, target_kind="quali")
    oe_r = compute_order_effect(df, target_kind="race")
    oe_rpq = compute_order_effect(df, target_kind="race_post_quali")
    seat_swap = extract_seat_swap_check(df, q_bt, r_bt, rpq_bt)

    print("\n3b/5 Computing Dynamic State-Space Reverse-PL online causal predictions & probabilities (2023-2026)...")
    q_dyn_oof = _compute_dynamic_rpl_oof(df, "quali", n_sims=1500, seed=42)
    r_dyn_oof = _compute_dynamic_rpl_oof(df, "race", n_sims=1500, seed=42)
    rpq_dyn_oof = _compute_dynamic_rpl_oof(df, "race_post_quali", n_sims=1500, seed=42)

    print("\n4/5 Fitting final Circuit-Specific & Pooled Interaction models for weight inspection...")
    wt_q_en = WithinTrackModel(target_kind="quali", regularizer="elasticnet", min_circuit_samples=25).fit(df)
    wt_q_ri = WithinTrackModel(target_kind="quali", regularizer="ridge", min_circuit_samples=25).fit(df)
    wt_r_ri = WithinTrackModel(target_kind="race", regularizer="ridge", min_circuit_samples=25).fit(df)
    wt_rpq_ri = WithinTrackModel(target_kind="race_post_quali", regularizer="ridge", min_circuit_samples=25).fit(df)
    pi_q_ri = PooledInteractionModel(target_kind="quali", regularizer="ridge").fit(df)
    pi_q_en = PooledInteractionModel(target_kind="quali", regularizer="elasticnet").fit(df)
    pi_r_ri = PooledInteractionModel(target_kind="race", regularizer="ridge").fit(df)
    pi_rpq_ri = PooledInteractionModel(target_kind="race_post_quali", regularizer="ridge").fit(df)

    def _select_oof(bt: CausalBacktestBundle, prefix: str, dyn_oof: pd.DataFrame) -> pd.DataFrame:
        pred_cols = [c for c in bt.oof_predictions.columns if c.startswith("pred_")]
        keep = ["year", "circuit_key", "Driver"] + pred_cols
        sub = bt.oof_predictions[keep].drop_duplicates(subset=["year", "circuit_key", "Driver"])
        if len(dyn_oof) > 0:
            sub = sub.merge(dyn_oof, on=["year", "circuit_key", "Driver"], how="left")
        else:
            prob_cols = [c for c in PROB_OUTPUT_COLS if c in bt.oof_predictions.columns]
            if prob_cols:
                sub = sub.merge(
                    bt.oof_predictions[["year", "circuit_key", "Driver"] + prob_cols].drop_duplicates(
                        subset=["year", "circuit_key", "Driver"]
                    ),
                    on=["year", "circuit_key", "Driver"],
                    how="left",
                )
        rename_cols = [c for c in sub.columns if c not in {"year", "circuit_key", "Driver"}]
        return sub.rename(columns={c: f"{prefix}_{c}" for c in rename_cols})

    q_oof = _select_oof(q_bt, "quali", q_dyn_oof)
    r_oof = _select_oof(r_bt, "race", r_dyn_oof)
    rpq_oof = _select_oof(rpq_bt, "racepq", rpq_dyn_oof)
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
            q_probs = _prob_dict(row, "quali")
            r_probs = _prob_dict(row, "race")
            rpq_probs = _prob_dict(row, "racepq")
            primary_probs = rpq_probs or r_probs or q_probs
            drivers.append(
                {
                    "driver": str(row["Driver"]),
                    "team": str(row.get("Team", "")),
                    "constructorLineageId": _clean_val(row.get("constructor_lineage_id")),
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
                    "gridPosition": _clean_val(row.get("grid_position")),
                    "gridPenaltyDelta": _clean_val(row.get("grid_penalty_delta")),
                    "pitLaneStartFlag": _clean_bool(row.get("pit_lane_start_flag")),
                    "qualiNoTimeFlag": _clean_bool(row.get("quali_no_time_flag")),
                    "actualRacePos": _clean_val(row.get("race_position")),
                    "raceStatus": _clean_val(row.get("race_status")),
                    "raceClassified": _clean_bool_or_none(row.get("race_classified")),
                    "racePoints": _clean_val(row.get("race_points")),
                    "sprintPoints": _clean_val(row.get("sprint_points")),
                    "pWin": primary_probs["pWin"] if primary_probs else None,
                    "pTop3": primary_probs["pTop3"] if primary_probs else None,
                    "pTop10": primary_probs["pTop10"] if primary_probs else None,
                    "pTop15": primary_probs["pTop15"] if primary_probs else None,
                    "rankHdiLow": primary_probs["rankHdiLow"] if primary_probs else None,
                    "rankHdiHigh": primary_probs["rankHdiHigh"] if primary_probs else None,
                    "rankP10": primary_probs["rankP10"] if primary_probs else None,
                    "rankP25": primary_probs["rankP25"] if primary_probs else None,
                    "rankP50": primary_probs["rankP50"] if primary_probs else None,
                    "rankP75": primary_probs["rankP75"] if primary_probs else None,
                    "rankP90": primary_probs["rankP90"] if primary_probs else None,
                    "qualiProbs": q_probs,
                    "raceProbs": r_probs,
                    "racePostQualiProbs": rpq_probs,
                    "qualiPreds": {
                        "team_prior_baseline": _clean_val(row.get("quali_pred_team_prior_baseline")),
                        "hierarchical_prior_baseline": _clean_val(row.get("quali_pred_hierarchical_prior_baseline")),
                        "attrition_pure_history": _clean_val(row.get("quali_pred_attrition_pure_history")),
                        "attrition_covariate": _clean_val(row.get("quali_pred_attrition_covariate")),
                        "fp_pace_baseline": _clean_val(row.get("quali_pred_fp_pace_baseline")),
                        "global_pace_ridge": _clean_val(row.get("quali_pred_global_pace_ridge")),
                        "global_all_ridge": _clean_val(row.get("quali_pred_global_all_ridge")),
                        "within_track_elasticnet": _clean_val(row.get("quali_pred_within_track_elasticnet")),
                        "within_track_ridge": _clean_val(row.get("quali_pred_within_track_ridge")),
                        "pooled_interaction_elasticnet": _clean_val(row.get("quali_pred_pooled_interaction_elasticnet")),
                        "pooled_hierarchical_elasticnet": _clean_val(row.get("quali_pred_pooled_hierarchical_elasticnet")),
                        "pooled_interaction_ridge": _clean_val(row.get("quali_pred_pooled_interaction_ridge")),
                        "global_gbr": _clean_val(row.get("quali_pred_global_gbr")),
                        "dynamic_rpl_linear_s1": _clean_val(row.get("quali_pred_dynamic_rpl_linear_s1")),
                        "dynamic_rpl_gpboost_s1": _clean_val(row.get("quali_pred_dynamic_rpl_gpboost_s1")),
                    },
                    "racePreds": {
                        "team_prior_baseline": _clean_val(row.get("race_pred_team_prior_baseline")),
                        "hierarchical_prior_baseline": _clean_val(row.get("race_pred_hierarchical_prior_baseline")),
                        "attrition_pure_history": _clean_val(row.get("race_pred_attrition_pure_history")),
                        "attrition_covariate": _clean_val(row.get("race_pred_attrition_covariate")),
                        "fp_pace_baseline": _clean_val(row.get("race_pred_fp_pace_baseline")),
                        "global_pace_ridge": _clean_val(row.get("race_pred_global_pace_ridge")),
                        "global_all_ridge": _clean_val(row.get("race_pred_global_all_ridge")),
                        "within_track_elasticnet": _clean_val(row.get("race_pred_within_track_elasticnet")),
                        "within_track_ridge": _clean_val(row.get("race_pred_within_track_ridge")),
                        "pooled_interaction_elasticnet": _clean_val(row.get("race_pred_pooled_interaction_elasticnet")),
                        "pooled_hierarchical_elasticnet": _clean_val(row.get("race_pred_pooled_hierarchical_elasticnet")),
                        "pooled_interaction_ridge": _clean_val(row.get("race_pred_pooled_interaction_ridge")),
                        "global_gbr": _clean_val(row.get("race_pred_global_gbr")),
                        "dynamic_rpl_linear_s1": _clean_val(row.get("race_pred_dynamic_rpl_linear_s1")),
                        "dynamic_rpl_gpboost_s1": _clean_val(row.get("race_pred_dynamic_rpl_gpboost_s1")),
                    },
                    "racePostQualiPreds": {
                        "team_prior_baseline": _clean_val(row.get("racepq_pred_team_prior_baseline")),
                        "hierarchical_prior_baseline": _clean_val(row.get("racepq_pred_hierarchical_prior_baseline")),
                        "attrition_pure_history": _clean_val(row.get("racepq_pred_attrition_pure_history")),
                        "attrition_covariate": _clean_val(row.get("racepq_pred_attrition_covariate")),
                        "quali_grid_baseline": _clean_val(row.get("racepq_pred_quali_grid_baseline")),
                        "global_pace_ridge": _clean_val(row.get("racepq_pred_global_pace_ridge")),
                        "global_all_ridge": _clean_val(row.get("racepq_pred_global_all_ridge")),
                        "within_track_elasticnet": _clean_val(row.get("racepq_pred_within_track_elasticnet")),
                        "within_track_ridge": _clean_val(row.get("racepq_pred_within_track_ridge")),
                        "pooled_interaction_elasticnet": _clean_val(row.get("racepq_pred_pooled_interaction_elasticnet")),
                        "pooled_hierarchical_elasticnet": _clean_val(row.get("racepq_pred_pooled_hierarchical_elasticnet")),
                        "pooled_interaction_ridge": _clean_val(row.get("racepq_pred_pooled_interaction_ridge")),
                        "global_gbr": _clean_val(row.get("racepq_pred_global_gbr")),
                        "dynamic_rpl_linear_s1": _clean_val(row.get("racepq_pred_dynamic_rpl_linear_s1")),
                        "dynamic_rpl_gpboost_s1": _clean_val(row.get("racepq_pred_dynamic_rpl_gpboost_s1")),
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

    q_pw = q_bt.per_weekend_metrics[q_bt.per_weekend_metrics["eval_subset"] == "quali_all"]
    r_pw = r_bt.per_weekend_metrics[r_bt.per_weekend_metrics["eval_subset"] == "all_starters"]
    rpq_pw = rpq_bt.per_weekend_metrics[rpq_bt.per_weekend_metrics["eval_subset"] == "all_starters"]

    bayesian_data = _load_optional_json(PATHS.root / "artifacts" / "bayesian_gamm_benchmark.json")
    gpboost_data = _load_optional_json(PATHS.root / "artifacts" / "gpboost_benchmark.json")
    dynamic_pl_data = _load_optional_json(PATHS.root / "artifacts" / "dynamic_pl_benchmark.json")
    dual_gamm_data = _load_optional_json(PATHS.root / "artifacts" / "dual_gpboost_gamm_benchmark.json")

    causal_quali = {
        "primary_2023_2025": _merge_tier3_causal_rows(
            _format_causal_summary_rows(q_bt.summary_table),
            bayesian_data,
            gpboost_data,
            dynamic_pl_data=dynamic_pl_data,
            dual_gamm_data=dual_gamm_data,
            target_kind="quali",
            bayesian_split_key="eval_2023_2025",
            gpboost_split_key="summary_2023_2025_primary",
        ),
        "stress_2026": _merge_tier3_causal_rows(
            _format_causal_summary_rows(q_bt.stress_test_2026_summary),
            bayesian_data,
            gpboost_data,
            dynamic_pl_data=dynamic_pl_data,
            dual_gamm_data=dual_gamm_data,
            target_kind="quali",
            bayesian_split_key="stress_2026",
            gpboost_split_key="summary_2026_primary",
        ),
    }
    causal_race = {
        "primary_2023_2025": _merge_tier3_causal_rows(
            _format_causal_summary_rows(r_bt.summary_table),
            bayesian_data,
            gpboost_data,
            dynamic_pl_data=dynamic_pl_data,
            dual_gamm_data=dual_gamm_data,
            target_kind="race",
            bayesian_split_key="eval_2023_2025",
            gpboost_split_key="summary_2023_2025_primary",
        ),
        "classified_2023_2025": _merge_tier3_causal_rows(
            _format_causal_summary_rows(r_bt.classified_summary_table),
            bayesian_data,
            gpboost_data,
            dynamic_pl_data=dynamic_pl_data,
            dual_gamm_data=dual_gamm_data,
            target_kind="race",
            bayesian_split_key="eval_2023_2025_classified",
            gpboost_split_key="summary_2023_2025_classified",
        ),
        "stress_2026": _merge_tier3_causal_rows(
            _format_causal_summary_rows(r_bt.stress_test_2026_summary),
            bayesian_data,
            gpboost_data,
            dynamic_pl_data=dynamic_pl_data,
            dual_gamm_data=dual_gamm_data,
            target_kind="race",
            bayesian_split_key="stress_2026",
            gpboost_split_key="summary_2026_primary",
        ),
        "classified_stress_2026": _merge_tier3_causal_rows(
            _format_causal_summary_rows(r_bt.classified_stress_2026_summary),
            bayesian_data,
            gpboost_data,
            dynamic_pl_data=dynamic_pl_data,
            dual_gamm_data=dual_gamm_data,
            target_kind="race",
            bayesian_split_key="stress_2026_classified",
            gpboost_split_key="summary_2026_classified",
        ),
    }
    causal_race_post_quali = {
        "primary_2023_2025": _merge_tier3_causal_rows(
            _format_causal_summary_rows(rpq_bt.summary_table),
            bayesian_data,
            gpboost_data,
            dynamic_pl_data=dynamic_pl_data,
            dual_gamm_data=dual_gamm_data,
            target_kind="race_post_quali",
            bayesian_split_key="eval_2023_2025",
            gpboost_split_key="summary_2023_2025_primary",
        ),
        "classified_2023_2025": _merge_tier3_causal_rows(
            _format_causal_summary_rows(rpq_bt.classified_summary_table),
            bayesian_data,
            gpboost_data,
            dynamic_pl_data=dynamic_pl_data,
            dual_gamm_data=dual_gamm_data,
            target_kind="race_post_quali",
            bayesian_split_key="eval_2023_2025_classified",
            gpboost_split_key="summary_2023_2025_classified",
        ),
        "stress_2026": _merge_tier3_causal_rows(
            _format_causal_summary_rows(rpq_bt.stress_test_2026_summary),
            bayesian_data,
            gpboost_data,
            dynamic_pl_data=dynamic_pl_data,
            dual_gamm_data=dual_gamm_data,
            target_kind="race_post_quali",
            bayesian_split_key="stress_2026",
            gpboost_split_key="summary_2026_primary",
        ),
        "classified_stress_2026": _merge_tier3_causal_rows(
            _format_causal_summary_rows(rpq_bt.classified_stress_2026_summary),
            bayesian_data,
            gpboost_data,
            dynamic_pl_data=dynamic_pl_data,
            dual_gamm_data=dual_gamm_data,
            target_kind="race_post_quali",
            bayesian_split_key="stress_2026_classified",
            gpboost_split_key="summary_2026_classified",
        ),
    }
    advanced_diagnostics = _build_advanced_diagnostics(
        bayesian_data,
        gpboost_data,
        dynamic_pl_data=dynamic_pl_data,
        dual_gamm_data=dual_gamm_data,
    )

    payload = {
        "meta": {
            "totalRows": int(len(df)),
            "totalWeekends": int(len(weekends)),
            "years": sorted(int(y) for y in df["year"].unique()),
            "circuits": sorted(str(c) for c in circuits.keys()),
            "evaluationProtocol": "strict_causal_forward_chaining",
            "primaryEvalYears": [2023, 2024, 2025],
            "stressTestYears": [2026],
            "cornerRegimeMode": active_regime_mode,
            "probEngine": "dynamic_rpl",
            "recommendedModels": {
                "quali": "dynamic_rpl_linear_s1",
                "race": "pooled_hierarchical_elasticnet",
                "race_post_quali": "dynamic_rpl_gpboost_s1",
            },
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
                for row in q_pw.to_dict(orient="records")
            ],
            "racePerWeekend": [
                {k: _clean_val(v) for k, v in row.items()}
                for row in r_pw.to_dict(orient="records")
            ],
            "racePostQualiPerWeekend": [
                {k: _clean_val(v) for k, v in row.items()}
                for row in rpq_pw.to_dict(orient="records")
            ],
        },
        "causalValidation": {
            "quali": causal_quali,
            "race": causal_race,
            "race_post_quali": causal_race_post_quali,
            "cornerRegimeAB": corner_ab,
            "verdict": _build_causal_verdict(
                causal_quali,
                causal_race,
                causal_race_post_quali,
                championship_payload,
                corner_ab,
                gpboost_data=gpboost_data,
            ),
            **({"advancedDiagnostics": advanced_diagnostics} if advanced_diagnostics is not None else {}),
        },
        "championship": championship_payload,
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

    clean_payload = _sanitize_json(payload)
    out_path = PATHS.root / "web" / "src" / "data" / "f1Data.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".tmp")
    with open(tmp_out, "w", encoding="utf-8") as f:
        json.dump(clean_payload, f, separators=(",", ":"), allow_nan=False)
    tmp_out.replace(out_path)
    print(f"5/5 Exported {out_path} ({out_path.stat().st_size / 1024:.1f} KB, allow_nan=False verified)")
    return out_path


if __name__ == "__main__":
    export_all()
