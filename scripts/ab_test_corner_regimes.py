"""Empirical A/B test of CornerConfig.regime_mode ('fixed_kmh' vs 'era_quantile' vs 'lateral_g').

Reads cached 2022 FastF1 Practice sessions and cached OpenF1 Practice telemetry laps
(`data/openf1_cache/corner_laps/*.json`, strictly excluding Qualifying/SQ/Race), runs
`extract_corner_and_speed_features` across all 3 `CornerConfig.regime_mode` arms,
builds strictly causal Practice-only `TRACK_LAYOUT_FEATURES` (never leaking future-year
or Qualifying telemetry onto earlier seasons), and evaluates all arms under
`evaluate_models_causal` (`2023-2025` primary + `2026` stress test) across `quali`,
`race`, and `race_post_quali`.
"""

from __future__ import annotations

import json
import logging
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from f1_predictor.config import PATHS, CornerConfig, canonicalize_circuit_key
from f1_predictor.data import FastF1Loader
from f1_predictor.features.corners import classify_corner_speed, extract_corner_and_speed_features
from f1_predictor.features.hierarchical import compute_hierarchical_features
from f1_predictor.models.evaluation import evaluate_models_causal

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

PRACTICE_SESSION_PRIORITY: dict[str, int] = {
    "Practice 3": 0,
    "Practice 2": 1,
    "Practice 1": 2,
}

FASTF1_2022_EVENTS: tuple[tuple[str, int, str, str], ...] = (
    ("bahrain", 2022, "Bahrain", "FP3"),
    ("jeddah", 2022, "Saudi Arabian", "FP3"),
    ("melbourne", 2022, "Australian", "FP3"),
    ("imola", 2022, "Emilia Romagna", "FP1"),
    ("miami", 2022, "Miami", "FP3"),
    ("catalunya", 2022, "Spanish", "FP3"),
    ("monaco", 2022, "Monaco", "FP3"),
    ("baku", 2022, "Azerbaijan", "FP3"),
    ("montreal", 2022, "Canadian", "FP2"),
    ("silverstone", 2022, "Silverstone", "FP3"),
    ("austria", 2022, "Austria", "FP1"),
    ("paul_ricard", 2022, "French", "FP3"),
    ("hungaroring", 2022, "Hungarian", "FP2"),
    ("spa_francorchamps", 2022, "Belgian", "FP3"),
    ("zandvoort", 2022, "Dutch", "FP3"),
    ("monza", 2022, "Monza", "FP3"),
    ("singapore", 2022, "Singapore", "FP2"),
    ("suzuka", 2022, "Japanese", "FP3"),
    ("austin", 2022, "United States", "FP3"),
    ("mexico_city", 2022, "Mexico City", "FP3"),
    ("interlagos", 2022, "São Paulo", "FP1"),
    ("yas_marina_circuit", 2022, "Abu Dhabi", "FP3"),
)

REGIME_ARMS: tuple[str, ...] = ("fixed_kmh", "era_quantile", "lateral_g")
AB_TARGET_MODELS: tuple[str, ...] = (
    "pooled_hierarchical_elasticnet",
    "pooled_interaction_elasticnet",
    "pooled_interaction_ridge",
    "within_track_elasticnet",
    "within_track_ridge",
)

FP_COLS: tuple[str, ...] = (
    "pct_slow_corners",
    "pct_medium_corners",
    "pct_fast_corners",
    "straight_fraction",
    "corners_per_km",
    "n_corners",
    "mean_apex_speed_kmh",
)

DRIVER_CORNER_COLS: tuple[str, ...] = (
    "slow_corner_delta",
    "medium_corner_delta",
    "fast_corner_delta",
    "top_speed_delta",
    "full_throttle_pct_delta",
)


def _clean_float(val: Any, digits: int = 4) -> float | None:
    if val is None:
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fval):
        return None
    return round(fval, digits)


def load_cached_openf1_sessions(cache_dir: Path) -> pd.DataFrame:
    """Load all cached OpenF1 sessions_*.json files from disk without network calls."""
    frames: list[pd.DataFrame] = []
    seen_years: set[int] = set()
    for p in sorted(cache_dir.glob("sessions_*.json")):
        try:
            rows = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(rows, list) or not rows:
            continue
        sdf = pd.DataFrame(rows)
        if "session_key" not in sdf.columns or "session_name" not in sdf.columns:
            continue
        # Only use full-year session tables (contain multiple races)
        if len(sdf) < 20:
            continue
        yr_vals = pd.to_numeric(sdf.get("year"), errors="coerce").dropna()
        if len(yr_vals) == 0:
            continue
        yr = int(yr_vals.iloc[0])
        if yr in seen_years:
            continue
        seen_years.add(yr)
        sdf = sdf.copy()
        sdf["year"] = yr
        sdf["circuit_key"] = sdf.apply(
            lambda r: canonicalize_circuit_key(
                str(r.get("circuit_short_name") or r.get("location") or ""),
                str(r.get("country_name") or ""),
            ),
            axis=1,
        )
        frames.append(sdf)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["session_key"])


def _detect_frozen_mask(cd: pd.DataFrame) -> tuple[np.ndarray, int]:
    """Detect sustained telemetry packet freezes or 104 CAN sentinel runs."""
    thr = pd.to_numeric(cd.get("throttle", np.nan), errors="coerce").to_numpy(dtype=float)
    brk = pd.to_numeric(cd.get("brake", np.nan), errors="coerce").to_numpy(dtype=float)
    spd = pd.to_numeric(cd.get("speed", np.nan), errors="coerce").to_numpy(dtype=float)
    rpm = pd.to_numeric(cd.get("rpm", np.nan), errors="coerce").to_numpy(dtype=float)
    gear = pd.to_numeric(cd.get("n_gear", np.nan), errors="coerce").to_numpy(dtype=float)
    t_sec = cd["t_sec"].to_numpy(dtype=float)

    n = len(cd)
    sentinel_bad = (thr == 104.0) | (thr > 100.0) | (thr < 0.0) | (brk == 104.0)
    max_sentinel_run = 0
    s_start = 0
    for i in range(n + 1):
        if i == n or not sentinel_bad[i]:
            if i - s_start > max_sentinel_run:
                max_sentinel_run = i - s_start
            s_start = i

    frozen_run = np.zeros(n, dtype=bool)
    max_severe_run = 0
    run_start = 0
    for i in range(1, n + 1):
        same = (
            i < n
            and np.isfinite(spd[i])
            and spd[i] == spd[i - 1]
            and rpm[i] == rpm[i - 1]
            and gear[i] == gear[i - 1]
        )
        if not same:
            run_len = i - run_start
            dt_span = float(t_sec[i - 1] - t_sec[run_start]) if i - 1 > run_start else 0.0
            if run_len >= 10 or dt_span >= 2.0:
                frozen_run[run_start:i] = True
                if run_len > max_severe_run:
                    max_severe_run = run_len
            run_start = i

    severe_score = max(max_severe_run, max_sentinel_run if max_sentinel_run >= 5 else 0)
    return (sentinel_bad | frozen_run), severe_score


def _parse_openf1_lap_payload(
    payload: dict[str, Any],
    *,
    track_len_hint: float | None = None,
) -> dict[str, Any] | None:
    """Parse one cached OpenF1 lap JSON into standardized telemetry arrays."""
    cd_rows = payload.get("car_data") or []
    loc_rows = payload.get("location") or []
    if len(cd_rows) < 60:
        return None

    cd = pd.DataFrame(cd_rows)
    if "date" not in cd.columns or "speed" not in cd.columns:
        return None
    cd["ts"] = pd.to_datetime(cd["date"], format="ISO8601", utc=True, errors="coerce")
    cd["Speed"] = pd.to_numeric(cd["speed"], errors="coerce")
    cd["Throttle"] = pd.to_numeric(cd.get("throttle", np.nan), errors="coerce")
    cd = cd.dropna(subset=["ts", "Speed"]).sort_values("ts").reset_index(drop=True)
    if len(cd) < 60 or float(cd["Speed"].max()) < 150.0:
        return None

    t0_raw = payload.get("date_start")
    t0 = pd.to_datetime(t0_raw, format="ISO8601", utc=True, errors="coerce") if t0_raw else cd["ts"].iloc[0]
    if pd.isna(t0):
        t0 = cd["ts"].iloc[0]

    dur_raw = payload.get("lap_duration")
    dur = float(dur_raw) if dur_raw is not None and np.isfinite(float(dur_raw)) else float(
        (cd["ts"].iloc[-1] - t0).total_seconds()
    )
    if not (50.0 <= dur <= 170.0):
        return None

    cd["t_sec"] = (cd["ts"] - t0).dt.total_seconds()
    cd = (
        cd[(cd["t_sec"] >= -0.6) & (cd["t_sec"] <= dur + 0.6)]
        .drop_duplicates(subset=["t_sec"])
        .reset_index(drop=True)
    )
    if len(cd) < 60:
        return None

    t_raw = cd["t_sec"].to_numpy(dtype=float)
    if t_raw[0] > 2.5 or t_raw[-1] < dur - 2.5:
        return None

    bad_mask, max_frozen = _detect_frozen_mask(cd)
    spd_raw = cd["Speed"].to_numpy(dtype=float)
    thr_raw = cd["Throttle"].to_numpy(dtype=float)

    interior = (t_raw > 0.0) & (t_raw < dur)
    t_grid = np.concatenate([[0.0], t_raw[interior], [dur]])
    spd_grid = np.interp(t_grid, t_raw, spd_raw)

    dt = np.diff(t_grid)
    v_avg = 0.5 * (spd_grid[:-1] + spd_grid[1:]) / 3.6
    dist_raw = np.concatenate([[0.0], np.cumsum(v_avg * np.clip(dt, 0.0, 2.0))])
    raw_len = float(dist_raw[-1])
    if not np.isfinite(raw_len) or raw_len < 2500.0 or raw_len > 8000.0:
        return None

    target_len = float(track_len_hint) if (track_len_hint and 2500.0 <= track_len_hint <= 8000.0) else raw_len
    if abs(raw_len - target_len) > 0.30 * target_len:
        return None
    dist_vdt = dist_raw * (target_len / raw_len)

    bad_grid = np.interp(t_grid, t_raw, bad_mask.astype(float)) > 0.5
    thr_clean_raw = np.where((~bad_mask) & (thr_raw >= 0.0) & (thr_raw <= 100.0), thr_raw, np.nan)
    # Nearest-neighbor fill for interior grid on clean throttle samples
    valid_thr_idx = np.isfinite(thr_clean_raw)
    if int(valid_thr_idx.sum()) >= 20:
        thr_grid = np.interp(t_grid, t_raw[valid_thr_idx], thr_clean_raw[valid_thr_idx])
        thr_grid = np.where(bad_grid, np.nan, thr_grid)
    else:
        thr_grid = np.full_like(t_grid, np.nan)

    lx_grid = np.full_like(t_grid, np.nan)
    ly_grid = np.full_like(t_grid, np.nan)
    has_loc = False
    if loc_rows and len(loc_rows) >= 60:
        loc = pd.DataFrame(loc_rows)
        if {"date", "x", "y"}.issubset(loc.columns):
            loc["ts"] = pd.to_datetime(loc["date"], format="ISO8601", utc=True, errors="coerce")
            loc["x"] = pd.to_numeric(loc["x"], errors="coerce")
            loc["y"] = pd.to_numeric(loc["y"], errors="coerce")
            loc = loc.dropna(subset=["ts", "x", "y"]).sort_values("ts").reset_index(drop=True)
            if len(loc) >= 60:
                loc["t_sec"] = (loc["ts"] - t0).dt.total_seconds()
                loc = loc.drop_duplicates(subset=["t_sec"]).reset_index(drop=True)
                t_loc = loc["t_sec"].to_numpy(dtype=float)
                if t_loc[0] <= 3.5 and t_loc[-1] >= dur - 3.5:
                    lx_grid = np.interp(t_grid, t_loc, loc["x"].to_numpy(dtype=float))
                    ly_grid = np.interp(t_grid, t_loc, loc["y"].to_numpy(dtype=float))
                    if max(float(np.ptp(lx_grid)), float(np.ptp(ly_grid))) >= 100.0:
                        has_loc = True

    return {
        "t_grid": t_grid,
        "dist_vdt": dist_vdt,
        "spd_grid": spd_grid,
        "thr_grid": thr_grid,
        "bad_grid": bad_grid,
        "lx_grid": lx_grid,
        "ly_grid": ly_grid,
        "has_loc": has_loc,
        "track_len_raw": raw_len,
        "dur": dur,
        "has_severe_freeze": max_frozen >= 5,
    }


def _build_outline_grid_from_lap(parsed: dict[str, Any], track_len: float) -> dict[str, np.ndarray] | None:
    """Build normalized 2D outline grid from one clean Practice lap for distance alignment."""
    if not parsed["has_loc"]:
        return None
    d_raw = parsed["dist_vdt"] * (track_len / max(float(parsed["dist_vdt"][-1]), 1.0))
    lx = parsed["lx_grid"]
    ly = parsed["ly_grid"]
    d_dense = np.arange(0.0, track_len, 2.0)
    if len(d_dense) < 50:
        return None
    ox_d = np.interp(d_dense, d_raw, lx)
    oy_d = np.interp(d_dense, d_raw, ly)
    cx = 0.5 * (float(ox_d.min()) + float(ox_d.max()))
    cy = 0.5 * (float(oy_d.min()) + float(oy_d.max()))
    scale = max(float(np.ptp(ox_d)), float(np.ptp(oy_d)), 1.0)
    return {
        "d": d_dense,
        "oxn": (ox_d - cx) / scale,
        "oyn": (oy_d - cy) / scale,
        "track_len": np.array([track_len], dtype=float),
    }


def _align_distance_to_outline(
    parsed: dict[str, Any],
    outline_grid: dict[str, np.ndarray] | None,
) -> np.ndarray:
    """Project (X, Y) onto circuit outline within +/-450m circular window around v*dt."""
    dist_vdt = parsed["dist_vdt"]
    if outline_grid is None or not parsed["has_loc"]:
        return dist_vdt

    lx = parsed["lx_grid"]
    ly = parsed["ly_grid"]
    span_x = float(np.ptp(lx))
    span_y = float(np.ptp(ly))
    if span_x < 50.0 and span_y < 50.0:
        return dist_vdt

    cx_l = 0.5 * (float(lx.min()) + float(lx.max()))
    cy_l = 0.5 * (float(ly.min()) + float(ly.max()))
    scale_l = max(span_x, span_y, 1.0)
    lxn = (lx - cx_l) / scale_l
    lyn = (ly - cy_l) / scale_l

    d_dense = outline_grid["d"]
    oxn = outline_grid["oxn"]
    oyn = outline_grid["oyn"]
    track_len = float(outline_grid["track_len"][0])

    prior_idx = np.clip(np.searchsorted(d_dense, dist_vdt), 0, len(d_dense) - 1)
    if float(np.mean(np.hypot(oxn[prior_idx] - lxn, oyn[prior_idx] - lyn))) > 0.05:
        return dist_vdt

    d_proj = np.empty_like(dist_vdt)
    for i, dp in enumerate(dist_vdt):
        diff_d = np.abs(((d_dense - dp + 0.5 * track_len) % track_len) - 0.5 * track_len)
        idxs = np.where(diff_d <= 450.0)[0]
        if len(idxs) == 0:
            d_proj[i] = dp
            continue
        dist2 = (oxn[idxs] - lxn[i]) ** 2 + (oyn[idxs] - lyn[i]) ** 2
        best = float(d_dense[idxs[int(np.argmin(dist2))]])
        if dp < 300.0 and best > track_len - 300.0:
            best -= track_len
        elif dp > track_len - 300.0 and best < 300.0:
            best += track_len
        d_proj[i] = best

    d_proj = np.maximum.accumulate(d_proj)
    return np.clip(d_proj, 0.0, track_len)


def _detect_corners_from_practice_lap(dist: np.ndarray, spd: np.ndarray, track_len: float) -> pd.DataFrame:
    """Detect corner apex Distance markers on a 10m grid using speed local minima."""
    d_grid = np.arange(0.0, track_len, 10.0)
    spd_grid = np.interp(d_grid, dist, spd)
    spd_smooth = gaussian_filter1d(spd_grid, sigma=1.6)
    peaks, _ = find_peaks(-spd_smooth, prominence=18.0, distance=11)
    if len(peaks) == 0:
        peaks, _ = find_peaks(-spd_smooth, prominence=10.0, distance=8)
    return pd.DataFrame(
        {
            "CornerId": [str(i + 1) for i in range(len(peaks))],
            "Number": np.arange(1, len(peaks) + 1, dtype=int),
            "Distance": [round(float(d_grid[p]), 1) for p in peaks],
        }
    )


def load_practice_telemetry_bundles(
    cache_dir: Path | None = None,
) -> dict[tuple[int, str], dict[str, Any]]:
    """Load 2022 FastF1 + cached OpenF1 Practice telemetry bundles (strictly no Q/SQ/R)."""
    openf1_cache = cache_dir or (PATHS.root / "data" / "openf1_cache")
    bundles: dict[tuple[int, str], dict[str, Any]] = {}

    # 1. Load 2022 FastF1 Practice bundles with X/Y coordinates for lateral-G
    loader = FastF1Loader(PATHS.cache_dir)
    fastf1_corners_by_circuit: dict[str, tuple[pd.DataFrame, float]] = {}
    for ckey, yr, ev_name, scode in FASTF1_2022_EVENTS:
        sess = loader.load_session(yr, ev_name, scode, telemetry=True)
        corners_df, track_len = loader.extract_circuit_corners(sess)
        fastf1_corners_by_circuit[ckey] = (corners_df, track_len)

        drv_tel: dict[str, list[pd.DataFrame]] = {}
        laps = sess.laps
        for drv in laps["Driver"].dropna().unique():
            drv_str = str(drv)
            dlaps = laps.pick_drivers(drv_str)
            valid = dlaps[
                dlaps["LapTime"].notna() & dlaps["PitInTime"].isna() & dlaps["PitOutTime"].isna()
            ]
            if len(valid) == 0:
                continue
            if "Deleted" in valid.columns:
                non_del = valid[~valid["Deleted"].astype("boolean").fillna(False).to_numpy(dtype=bool)]
                if len(non_del) > 0:
                    valid = non_del
            valid = valid.sort_values("LapTime").head(2)
            tel_list: list[pd.DataFrame] = []
            for _, lap in valid.iterrows():
                try:
                    tel = lap.get_telemetry()
                    if tel is None or len(tel) < 20:
                        tel = lap.get_car_data().add_distance()
                    keep = [c for c in ("Distance", "Speed", "Throttle", "X", "Y") if c in tel.columns]
                    tdf = tel[keep].copy()
                    for c in keep:
                        tdf[c] = pd.to_numeric(tdf[c], errors="coerce")
                    tdf = tdf.dropna(subset=["Distance", "Speed"])
                    if len(tdf) >= 20:
                        tel_list.append(tdf)
                except Exception:
                    continue
            if tel_list:
                drv_tel[drv_str] = tel_list

        bundles[(yr, ckey)] = {
            "year": yr,
            "circuit_key": ckey,
            "source_session": scode,
            "corners_df": corners_df,
            "track_len": float(track_len),
            "driver_telemetry": drv_tel,
        }

    # 2. Index cached OpenF1 Practice laps strictly by (year, circuit_key, session_name)
    sessions_all = load_cached_openf1_sessions(openf1_cache)
    if len(sessions_all) == 0:
        return bundles

    if "is_cancelled" in sessions_all.columns:
        sessions_all = sessions_all[~sessions_all["is_cancelled"].fillna(False).astype(bool)]

    sess_lookup: dict[int, dict[str, Any]] = {}
    for _, srow in sessions_all.iterrows():
        sname = str(srow.get("session_name", ""))
        if sname not in PRACTICE_SESSION_PRIORITY:
            continue
        sk = int(srow["session_key"])
        sess_lookup[sk] = {
            "year": int(srow["year"]),
            "circuit_key": str(srow["circuit_key"]),
            "session_name": sname,
            "prio": PRACTICE_SESSION_PRIORITY[sname],
        }

    # Load driver_number -> acronym map from cached drivers_*.json where available
    drv_acronym_by_sk: dict[int, dict[int, str]] = {}
    for p in sorted(openf1_cache.glob("drivers_*.json")):
        try:
            rows = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(rows, list) and rows and isinstance(rows[0], dict) and "session_key" in rows[0]:
            sk_d = int(rows[0]["session_key"])
            dmap: dict[int, str] = {}
            for r in rows:
                dn = r.get("driver_number")
                acr = r.get("name_acronym")
                if dn is not None and acr:
                    dmap[int(dn)] = str(acr)
            if dmap:
                drv_acronym_by_sk[sk_d] = dmap

    corner_laps_dir = openf1_cache / "corner_laps"
    # (year, circuit_key) -> {sk: list[(drv_code, raw_payload)]}
    grouped_laps: dict[tuple[int, str], dict[int, list[tuple[str, dict[str, Any]]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    if corner_laps_dir.exists():
        for p in sorted(corner_laps_dir.glob("sk*_drv*.json")):
            m = re.match(r"sk(\d+)_drv(\d+)\.json$", p.name)
            if not m:
                continue
            sk = int(m.group(1))
            dn = int(m.group(2))
            if sk not in sess_lookup:
                continue
            try:
                payload = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if payload.get("unavailable") or not payload.get("car_data"):
                continue
            smeta = sess_lookup[sk]
            drv_code = str(payload.get("driver") or drv_acronym_by_sk.get(sk, {}).get(dn) or dn)
            grouped_laps[(smeta["year"], smeta["circuit_key"])][sk].append((drv_code, payload))

    # Build earliest-year Practice geometry (corners_df, track_len, outline_grid) per OpenF1 circuit
    circuit_base_geom: dict[str, tuple[pd.DataFrame, float, dict[str, np.ndarray] | None]] = {}
    for ck, (cdf, tlen) in fastf1_corners_by_circuit.items():
        # Find earliest OpenF1 Practice lap for outline alignment if needed
        outline_g = None
        for (yr, ckey_g), sk_dict in sorted(grouped_laps.items()):
            if ckey_g != ck:
                continue
            for sk in sorted(sk_dict, key=lambda s: sess_lookup[s]["prio"]):
                for _, pay in sk_dict[sk]:
                    parsed = _parse_openf1_lap_payload(pay, track_len_hint=tlen)
                    if parsed and parsed["has_loc"] and not parsed["has_severe_freeze"]:
                        outline_g = _build_outline_grid_from_lap(parsed, tlen)
                        if outline_g is not None:
                            break
                if outline_g is not None:
                    break
            if outline_g is not None:
                break
        circuit_base_geom[ck] = (cdf, tlen, outline_g)

    for (yr, ck), sk_dict in sorted(grouped_laps.items()):
        if ck in circuit_base_geom:
            continue
        # Pick earliest year's highest-priority clean Practice lap for corners & outline
        best_parsed: dict[str, Any] | None = None
        best_dur = 1e9
        for sk in sorted(sk_dict, key=lambda s: sess_lookup[s]["prio"]):
            for _, pay in sk_dict[sk]:
                parsed = _parse_openf1_lap_payload(pay)
                if parsed and parsed["has_loc"] and not parsed["has_severe_freeze"]:
                    if parsed["dur"] < best_dur:
                        best_dur = parsed["dur"]
                        best_parsed = parsed
            if best_parsed is not None:
                break
        if best_parsed is None:
            for sk in sorted(sk_dict, key=lambda s: sess_lookup[s]["prio"]):
                for _, pay in sk_dict[sk]:
                    parsed = _parse_openf1_lap_payload(pay)
                    if parsed and parsed["dur"] < best_dur:
                        best_dur = parsed["dur"]
                        best_parsed = parsed
        if best_parsed is None:
            continue
        tlen = float(best_parsed["track_len_raw"])
        cdf = _detect_corners_from_practice_lap(best_parsed["dist_vdt"], best_parsed["spd_grid"], tlen)
        outline_g = _build_outline_grid_from_lap(best_parsed, tlen)
        circuit_base_geom[ck] = (cdf, tlen, outline_g)

    # Convert every (year, circuit_key) OpenF1 Practice weekend into driver_telemetry bundle
    for (yr, ck), sk_dict in sorted(grouped_laps.items()):
        if ck not in circuit_base_geom:
            continue
        cdf, tlen, outline_g = circuit_base_geom[ck]

        # Rank sessions: dry sessions first, then FP3 -> FP2 -> FP1
        sess_stats: list[tuple[int, float, int]] = []
        parsed_by_sk: dict[int, list[tuple[str, dict[str, Any]]]] = {}
        for sk, items in sk_dict.items():
            p_list: list[tuple[str, dict[str, Any]]] = []
            durs: list[float] = []
            for drv_code, pay in items:
                parsed = _parse_openf1_lap_payload(pay, track_len_hint=tlen)
                if parsed is not None:
                    p_list.append((drv_code, parsed))
                    durs.append(parsed["dur"])
            if p_list:
                parsed_by_sk[sk] = p_list
                p10 = float(np.percentile(durs, 10))
                sess_stats.append((sk, p10, len(p_list)))
        if not sess_stats:
            continue
        dry_ref = min(
            (s[1] for s in sess_stats if s[2] >= 5),
            default=min(s[1] for s in sess_stats),
        )
        ordered_sk = [
            s[0]
            for s in sorted(
                sess_stats,
                key=lambda s: (0 if s[1] <= dry_ref * 1.06 else 1, sess_lookup[s[0]]["prio"]),
            )
        ]

        drv_tel: dict[str, list[pd.DataFrame]] = {}
        drv_clean_picked: set[str] = set()
        for sk in ordered_sk:
            for drv_code, parsed in parsed_by_sk[sk]:
                if drv_code in drv_clean_picked:
                    continue
                if drv_code in drv_tel and parsed["has_severe_freeze"]:
                    continue
                dist_al = _align_distance_to_outline(parsed, outline_g)
                spd_arr = np.where(parsed["bad_grid"], np.nan, parsed["spd_grid"])
                if int(np.isfinite(spd_arr).sum()) < 20:
                    spd_arr = parsed["spd_grid"]
                tdf = pd.DataFrame(
                    {
                        "Distance": dist_al,
                        "Speed": spd_arr,
                        "Throttle": parsed["thr_grid"],
                        "X": parsed["lx_grid"],
                        "Y": parsed["ly_grid"],
                    }
                ).dropna(subset=["Distance", "Speed"])
                if len(tdf) >= 20:
                    drv_tel[drv_code] = [tdf]
                    if not parsed["has_severe_freeze"]:
                        drv_clean_picked.add(drv_code)

        if len(drv_tel) >= 3:
            primary_sk = ordered_sk[0]
            bundles[(yr, ck)] = {
                "year": yr,
                "circuit_key": ck,
                "source_session": sess_lookup[primary_sk]["session_name"],
                "corners_df": cdf,
                "track_len": float(tlen),
                "driver_telemetry": drv_tel,
            }

    return bundles


def apply_corner_regime_arm(
    base_df: pd.DataFrame,
    bundles: dict[tuple[int, str], dict[str, Any]],
    regime_mode: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Recompute driver corner deltas + causal Practice fingerprints under `regime_mode`."""
    cfg = CornerConfig(regime_mode=regime_mode)
    work = base_df.copy()

    # Clear old fingerprint columns so no stale Qualifying/future-year values ever survive
    for col in FP_COLS:
        work[col] = np.nan

    fp_by_year_circuit: dict[tuple[int, str], dict[str, float]] = {}
    drv_rows: list[dict[str, Any]] = []
    regime_counts: dict[str, int] = {"slow": 0, "medium": 0, "fast": 0}
    lat_g_vals: list[float] = []

    for (yr, ck), b in sorted(bundles.items()):
        res = extract_corner_and_speed_features(
            b["corners_df"],
            b["driver_telemetry"],
            b["track_len"],
            cfg=cfg,
        )
        fp = dict(res.track_fingerprint)
        fp_by_year_circuit[(yr, ck)] = fp

        cat = res.corner_catalog
        if len(cat) > 0 and "regime" in cat.columns:
            vc = cat["regime"].dropna().astype(str).value_counts().to_dict()
            for r_k in ("slow", "medium", "fast"):
                regime_counts[r_k] += int(vc.get(r_k, 0))
            if "apex_lateral_g" in cat.columns:
                lg = pd.to_numeric(cat["apex_lateral_g"], errors="coerce").dropna().tolist()
                lat_g_vals.extend(float(x) for x in lg if np.isfinite(x))

        dfeat = res.driver_features.copy()
        if len(dfeat) == 0:
            continue

        # Weekend-median center top_speed & full_throttle_pct and ensure zero-median corner deltas
        if "top_speed_kmh" in dfeat.columns and dfeat["top_speed_kmh"].notna().sum() >= 3:
            dfeat["top_speed_delta"] = dfeat["top_speed_kmh"] - float(dfeat["top_speed_kmh"].median())
        else:
            dfeat["top_speed_delta"] = np.nan

        if "full_throttle_pct" in dfeat.columns and dfeat["full_throttle_pct"].notna().sum() >= 3:
            dfeat["full_throttle_pct_delta"] = dfeat["full_throttle_pct"] - float(
                dfeat["full_throttle_pct"].median()
            )
        else:
            dfeat["full_throttle_pct_delta"] = np.nan

        for dcol in ("slow_corner_delta", "medium_corner_delta", "fast_corner_delta"):
            if dcol in dfeat.columns and dfeat[dcol].notna().sum() >= 3:
                dfeat[dcol] = dfeat[dcol] - float(dfeat[dcol].median())
            else:
                dfeat[dcol] = np.nan

        for _, r in dfeat.iterrows():
            drv_rows.append(
                {
                    "year": int(yr),
                    "circuit_key": str(ck),
                    "Driver": str(r["Driver"]),
                    "slow_corner_delta": r.get("slow_corner_delta", np.nan),
                    "medium_corner_delta": r.get("medium_corner_delta", np.nan),
                    "fast_corner_delta": r.get("fast_corner_delta", np.nan),
                    "top_speed_delta": r.get("top_speed_delta", np.nan),
                    "full_throttle_pct_delta": r.get("full_throttle_pct_delta", np.nan),
                }
            )

    # Update driver corner deltas on matched (year, circuit_key, Driver) rows
    if drv_rows:
        upd_df = pd.DataFrame(drv_rows).drop_duplicates(subset=["year", "circuit_key", "Driver"])
        rename_map = {c: f"{c}__ab" for c in DRIVER_CORNER_COLS}
        work = work.merge(
            upd_df.rename(columns=rename_map),
            on=["year", "circuit_key", "Driver"],
            how="left",
        )
        for c in DRIVER_CORNER_COLS:
            ab_col = f"{c}__ab"
            if c in work.columns:
                work[c] = work[ab_col].combine_first(work[c])
            else:
                work[c] = work[ab_col]
        work = work.drop(columns=list(rename_map.values()))

    # Stamp strictly causal Practice fingerprints (max source_year <= row_year per circuit)
    fp_by_circuit: dict[str, list[tuple[int, dict[str, float]]]] = defaultdict(list)
    for (yr_fp, ck_fp), fp_dict in sorted(fp_by_year_circuit.items()):
        fp_by_circuit[ck_fp].append((yr_fp, fp_dict))

    for (row_yr, row_ck), idx in work.groupby(["year", "circuit_key"], sort=False).groups.items():
        cands = [fp for fp_yr, fp in fp_by_circuit.get(str(row_ck), []) if fp_yr <= int(row_yr)]
        if not cands:
            continue
        chosen = cands[-1]
        for col in FP_COLS:
            val = chosen.get(col)
            if val is not None and np.isfinite(float(val)):
                work.loc[idx, col] = float(val)

    total_c = max(sum(regime_counts.values()), 1)
    arm_diag = {
        "regimeMode": regime_mode,
        "weekendsRecomputed": len(bundles),
        "totalCornersClassified": sum(regime_counts.values()),
        "pctSlow": round(regime_counts["slow"] / total_c, 4),
        "pctMedium": round(regime_counts["medium"] / total_c, 4),
        "pctFast": round(regime_counts["fast"] / total_c, 4),
        "medianApexLateralG": _clean_float(np.median(lat_g_vals), 2) if lat_g_vals else None,
    }
    return work, arm_diag


def _extract_model_row_metrics(summary_df: pd.DataFrame, model_name: str) -> dict[str, Any] | None:
    if len(summary_df) == 0 or model_name not in set(summary_df["model"]):
        return None
    r = summary_df[summary_df["model"] == model_name].iloc[0]
    return {
        "spearman": _clean_float(r.get("spearman_rho"), 4),
        "kendall": _clean_float(r.get("kendall_tau"), 4),
        "meanPosError": _clean_float(r.get("mean_pos_error"), 3),
        "top3Hits": _clean_float(r.get("top3_hits"), 4),
        "p1HitRate": _clean_float(r.get("p1_hit"), 4),
        "nWeekends": int(r["n_weekends"]) if pd.notna(r.get("n_weekends")) else 0,
    }


def run_corner_regime_ab_test(
    dataset: pd.DataFrame | None = None,
    *,
    bundles: dict[tuple[int, str], dict[str, Any]] | None = None,
    save_path: Path | None = None,
) -> dict[str, Any]:
    """Run 3-arm CornerConfig.regime_mode A/B test under strictly causal evaluation."""
    t0 = time.perf_counter()
    if dataset is None:
        ds_path = PATHS.processed_dir / "f1_weekend_dataset.parquet"
        dataset = pd.read_parquet(ds_path)
    if bundles is None:
        bundles = load_practice_telemetry_bundles()

    arm_diags: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    arm_summaries: dict[str, dict[str, Any]] = {}

    for arm in REGIME_ARMS:
        logger.info("=== Corner Regime Arm: %s (%d Practice bundles) ===", arm, len(bundles))
        arm_df, diag = apply_corner_regime_arm(dataset, bundles, arm)
        arm_df = compute_hierarchical_features(arm_df)
        arm_diags.append(diag)
        arm_summaries[arm] = {}

        for target_kind in ("quali", "race", "race_post_quali"):
            bt = evaluate_models_causal(
                arm_df,
                target_kind=target_kind,
                eval_years=(2023, 2024, 2025),
                stress_test_years=(2026,),
                min_circuit_samples=25,
            )
            primary_subset = "quali_all" if target_kind == "quali" else "all_starters"
            pw_2025 = bt.per_weekend_metrics[
                (bt.per_weekend_metrics["year"] == 2025)
                & (bt.per_weekend_metrics["eval_subset"] == primary_subset)
            ]

            arm_summaries[arm][target_kind] = {}
            for mname in AB_TARGET_MODELS:
                m_prim = _extract_model_row_metrics(bt.summary_table, mname)
                m_2026 = _extract_model_row_metrics(bt.stress_test_2026_summary, mname)

                sub_2025 = pw_2025[pw_2025["model"] == mname]
                m_2025 = (
                    {
                        "spearman": _clean_float(sub_2025["spearman_rho"].mean(), 4),
                        "kendall": _clean_float(sub_2025["kendall_tau"].mean(), 4),
                        "meanPosError": _clean_float(sub_2025["mean_pos_error"].mean(), 3),
                        "top3Hits": _clean_float(sub_2025["top3_hits"].mean(), 4),
                        "p1HitRate": _clean_float(sub_2025["p1_hit"].mean(), 4),
                        "nWeekends": int(sub_2025["spearman_rho"].notna().sum()),
                    }
                    if len(sub_2025) > 0
                    else None
                )
                arm_summaries[arm][target_kind][mname] = {
                    "primary_2023_2025": m_prim,
                    "year_2025": m_2025,
                    "stress_2026": m_2026,
                }
                if m_prim is not None:
                    comparison_rows.append(
                        {
                            "regimeMode": arm,
                            "target": target_kind,
                            "model": mname,
                            "primary2023_2025_spearman": m_prim["spearman"],
                            "primary2023_2025_kendall": m_prim["kendall"],
                            "primary2023_2025_mpe": m_prim["meanPosError"],
                            "year2025_spearman": m_2025["spearman"] if m_2025 else None,
                            "year2025_kendall": m_2025["kendall"] if m_2025 else None,
                            "year2025_mpe": m_2025["meanPosError"] if m_2025 else None,
                            "stress2026_spearman": m_2026["spearman"] if m_2026 else None,
                            "stress2026_kendall": m_2026["kendall"] if m_2026 else None,
                            "stress2026_mpe": m_2026["meanPosError"] if m_2026 else None,
                        }
                    )

    # Determine empirical recommendation across primary_2023_2025 & stress_2026
    def _arm_score(arm_name: str, split_key: str) -> tuple[float, float]:
        rhos, mpes = [], []
        for tk in ("quali", "race", "race_post_quali"):
            for mname in ("pooled_interaction_elasticnet", "pooled_hierarchical_elasticnet", "within_track_elasticnet"):
                rec = arm_summaries[arm_name][tk][mname].get(split_key)
                if rec and rec["spearman"] is not None and rec["meanPosError"] is not None:
                    rhos.append(rec["spearman"])
                    mpes.append(rec["meanPosError"])
        return float(np.mean(rhos)), float(np.mean(mpes))

    base_rho, base_mpe = _arm_score("fixed_kmh", "primary_2023_2025")
    base_26_rho, base_26_mpe = _arm_score("fixed_kmh", "stress_2026")
    winner = "fixed_kmh"
    best_gain = 0.0
    for cand_arm in ("era_quantile", "lateral_g"):
        c_rho, c_mpe = _arm_score(cand_arm, "primary_2023_2025")
        c26_rho, c26_mpe = _arm_score(cand_arm, "stress_2026")
        gain = (c_rho - base_rho) + 0.5 * (c26_rho - base_26_rho)
        if c_rho > base_rho + 0.003 and c_mpe <= base_mpe + 0.01 and c26_mpe <= base_26_mpe + 0.05:
            if gain > best_gain:
                best_gain = gain
                winner = cand_arm

    summary_by_arm = []
    for diag in arm_diags:
        an = diag["regimeMode"]
        p_rho, p_mpe = _arm_score(an, "primary_2023_2025")
        y25_rho, y25_mpe = _arm_score(an, "year_2025")
        s26_rho, s26_mpe = _arm_score(an, "stress_2026")
        summary_by_arm.append(
            {
                **diag,
                "meanPrimarySpearman": round(p_rho, 4),
                "meanPrimaryMpe": round(p_mpe, 3),
                "mean2025Spearman": round(y25_rho, 4),
                "mean2025Mpe": round(y25_mpe, 3),
                "mean2026Spearman": round(s26_rho, 4),
                "mean2026Mpe": round(s26_mpe, 3),
            }
        )

    result = {
        "defaultRetained": winner,
        "elapsedSec": round(time.perf_counter() - t0, 1),
        "arms": summary_by_arm,
        "rows": comparison_rows,
        "byArm": arm_summaries,
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        logger.info("Saved Corner-Regime A/B results -> %s", save_path)

    return result


def main() -> None:
    out_json = PATHS.root / "artifacts" / "corner_regime_ab_results.json"
    res = run_corner_regime_ab_test(save_path=out_json)

    print("\n=== CORNER REGIME CLASSIFICATION SUMMARY ===")
    print(pd.DataFrame(res["arms"]).to_string(index=False))

    print("\n=== CAUSAL MODEL COMPARISON ACROSS REGIME ARMS (2023-2025 PRIMARY + 2025 + 2026 STRESS TEST) ===")
    tbl = pd.DataFrame(res["rows"])
    print(tbl.to_string(index=False))
    print(f"\nSelected / Retained Regime Mode: {res['defaultRetained']} (elapsed={res['elapsedSec']}s)")


if __name__ == "__main__":
    main()
