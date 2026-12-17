"""Unified FastF1 & OpenF1 25 Hz telemetry physics & JSON library exporter.

Produces compact, self-contained lap JSON payloads matching the Interactive F1
Telemetry Theatre schema (scale-invariant lateral G, de-aliased 25 Hz sequential
gear shifts, official FIA sector times & prior OB/PB deltas, 160x160 2-D KDE
reaction G-force track heat signatures, and collision-free circuit SVG layouts).
"""

from __future__ import annotations

import base64
import json
import logging
import math
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from f1_predictor.config import PATHS
from f1_predictor.data import FastF1Loader
from f1_predictor.data.openf1_client import OpenF1Client, OpenF1Error
from f1_predictor.features.corners import classify_corner_speed, compute_corner_bounds

logger = logging.getLogger(__name__)

G_ACCEL = 9.80665

SESSION_LABELS: dict[str, str] = {
    "Q": "Qualifying",
    "SQ": "Sprint Quali",
    "S": "Sprint",
    "FP3": "Practice 3",
    "FP2": "Practice 2",
    "FP1": "Practice 1",
    "R": "Race",
}

SESSION_ORDER: dict[str, int] = {
    "Q": 0,
    "S": 1,
    "SQ": 2,
    "FP3": 3,
    "FP2": 4,
    "FP1": 5,
    "R": 6,
}

COMPOUND_ORDER: dict[str, int] = {
    "SOFT": 0,
    "MEDIUM": 1,
    "HARD": 2,
    "INTERMEDIATE": 3,
    "WET": 4,
}

CIRCUIT_CATALOG: dict[str, dict[str, Any]] = {
    "Bahrain": {
        "track": "Bahrain",
        "fastf1_event": "Bahrain",
        "openf1_query": "Bahrain",
        "event_name": "Bahrain Grand Prix",
        "circuit_full": "Bahrain International Circuit",
        "length_km": 5.412,
        "drs_zones": 3,
    },
    "Monaco": {
        "track": "Monaco",
        "fastf1_event": "Monaco",
        "openf1_query": "Monaco",
        "event_name": "Monaco Grand Prix",
        "circuit_full": "Circuit de Monaco",
        "length_km": 3.337,
        "drs_zones": 1,
    },
    "Silverstone": {
        "track": "Silverstone",
        "fastf1_event": "British",
        "openf1_query": "Silverstone",
        "event_name": "British Grand Prix",
        "circuit_full": "Silverstone Circuit",
        "length_km": 5.891,
        "drs_zones": 2,
    },
    "Austria": {
        "track": "Austria",
        "fastf1_event": "Austrian",
        "openf1_query": "Spielberg",
        "event_name": "Austrian Grand Prix",
        "circuit_full": "Red Bull Ring",
        "length_km": 4.318,
        "drs_zones": 3,
    },
    "Monza": {
        "track": "Monza",
        "fastf1_event": "Italian",
        "openf1_query": "Monza",
        "event_name": "Italian Grand Prix",
        "circuit_full": "Autodromo Nazionale Monza",
        "length_km": 5.793,
        "drs_zones": 2,
    },
}

TEAM_COLORS: dict[str, str] = {
    "Ferrari": "#e8002d",
    "Red Bull Racing": "#3671c6",
    "Mercedes": "#27f4d2",
    "McLaren": "#ff8000",
    "Alpine": "#2293d1",
    "Aston Martin": "#358c75",
    "Alfa Romeo": "#c92d4b",
    "Kick Sauber": "#52e252",
    "Haas F1 Team": "#b6babd",
    "AlphaTauri": "#5e8faa",
    "RB": "#6692ff",
    "Williams": "#37bedd",
}

DRIVER_NAMES_FALLBACK: dict[str, str] = {
    "LEC": "Charles Leclerc",
    "VER": "Max Verstappen",
    "SAI": "Carlos Sainz",
    "PER": "Sergio Perez",
    "HAM": "Lewis Hamilton",
    "RUS": "George Russell",
    "NOR": "Lando Norris",
    "PIA": "Oscar Piastri",
    "ALO": "Fernando Alonso",
    "STR": "Lance Stroll",
    "OCO": "Esteban Ocon",
    "GAS": "Pierre Gasly",
    "BOT": "Valtteri Bottas",
    "MAG": "Kevin Magnussen",
    "RIC": "Daniel Ricciardo",
    "TSU": "Yuki Tsunoda",
    "ALB": "Alexander Albon",
    "HUL": "Nico Hulkenberg",
    "ZHO": "Guanyu Zhou",
    "MSC": "Mick Schumacher",
    "VET": "Sebastian Vettel",
}

KNOWN_YOUTUBE_IDS: dict[tuple[int, str, str, str], str] = {
    (2022, "Bahrain", "Q", "LEC"): "jSIAT0UYotQ",
}


def _safe_float(v: Any, digits: int = 2) -> float | None:
    if v is None:
        return None
    f = float(v)
    return None if not math.isfinite(f) else round(f, digits)


def _format_lap_time(sec: float) -> str:
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins}:{rem:06.3f}"


def _resolve_team_color(team: str, raw_hex: str | None = None) -> str:
    if raw_hex:
        cleaned = str(raw_hex).strip().lstrip("#")
        if len(cleaned) == 6 and all(c in "0123456789abcdefABCDEF" for c in cleaned):
            return f"#{cleaned.lower()}"
    for key, col in TEAM_COLORS.items():
        if key.lower() in team.lower():
            return col
    return "#e8002d"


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
    lat_felt = -ay_g
    long_felt = -ax_g
    mag = np.hypot(lat_felt, long_felt)
    weights = np.where(mag < 0.45, 0.42, 1.0 + 0.35 * np.minimum(mag, 5.0))

    hist, _, _ = np.histogram2d(
        -long_felt,
        lat_felt,
        bins=size,
        range=[[-g_limit, g_limit], [-g_limit, g_limit]],
        weights=weights,
    )
    kde = gaussian_filter(hist, sigma=3.8)
    max_v = float(kde.max())
    norm = np.power(np.clip(kde / max_v, 0.0, 1.0), 0.38) if max_v > 0 else np.zeros_like(kde)

    stops = np.array([0.0, 0.14, 0.38, 0.66, 0.88, 1.0])
    r_ch = np.interp(norm, stops, [0, 32, 92, 196, 242, 255])
    g_ch = np.interp(norm, stops, [0, 44, 52, 82, 152, 224])
    b_ch = np.interp(norm, stops, [0, 96, 138, 92, 86, 168])
    a_ch = np.interp(norm, stops, [0, 52, 110, 156, 188, 210])

    yy, xx = np.ogrid[:size, :size]
    rad = np.hypot((xx - (size - 1) / 2.0) / (size / 2.0), (yy - (size - 1) / 2.0) / (size / 2.0))
    mask = np.clip((1.0 - rad) / 0.04, 0.0, 1.0)
    rgba = np.stack([r_ch, g_ch, b_ch, a_ch * mask], axis=-1).astype(np.uint8)
    return _encode_rgba_png_data_uri(rgba)


def _repel_corner_badges(corners_list: list[dict[str, Any]], min_dist: float = 21.5) -> None:
    """Gently separate overlapping corner badge positions on dense circuits (Monaco, Silverstone)."""
    n = len(corners_list)
    if n < 2:
        return
    bx = [float(c["x"]) for c in corners_list]
    by = [float(c["y"]) for c in corners_list]
    ox = list(bx)
    oy = list(by)
    for _ in range(24):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                dx = bx[j] - bx[i]
                dy = by[j] - by[i]
                dist = math.hypot(dx, dy)
                if dist < min_dist:
                    if dist < 1e-3:
                        dx, dy, dist = 1.0, 0.0, 1.0
                    push = (min_dist - dist) * 0.42
                    ux, uy = dx / dist, dy / dist
                    bx[i] -= ux * push
                    by[i] -= uy * push
                    bx[j] += ux * push
                    by[j] += uy * push
                    moved = True
        # Gentle tether back to true apex so badges stay close to their turn
        for i in range(n):
            bx[i] = bx[i] * 0.94 + ox[i] * 0.06
            by[i] = by[i] * 0.94 + oy[i] * 0.06
            bx[i] = max(24.0, min(896.0, bx[i]))
            by[i] = max(68.0, min(444.0, by[i]))
        if not moved:
            break
    for i, c in enumerate(corners_list):
        c["bx"] = round(bx[i], 1)
        c["by"] = round(by[i], 1)


def _build_core_payload(
    *,
    tel_df: pd.DataFrame,
    corners_df: pd.DataFrame,
    track_len: float,
    meta_in: dict[str, Any],
    sector_specs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Unified 25 Hz physics engine shared by FastF1 and OpenF1 lap extractions."""
    tel = tel_df.dropna(subset=["Distance", "Speed", "t_sec", "X", "Y"]).reset_index(drop=True)
    if len(tel) < 40:
        raise ValueError("Insufficient telemetry samples for lap")

    xs = tel["X"].to_numpy(dtype=float)
    ys = tel["Y"].to_numpy(dtype=float)
    c_xs = corners_df["X"].dropna().to_numpy(dtype=float) if "X" in corners_df.columns and len(corners_df) > 0 else xs
    c_ys = corners_df["Y"].dropna().to_numpy(dtype=float) if "Y" in corners_df.columns and len(corners_df) > 0 else ys

    min_x, max_x = float(min(xs.min(), c_xs.min())), float(max(xs.max(), c_xs.max()))
    min_y, max_y = float(min(ys.min(), c_ys.min())), float(max(ys.max(), c_ys.max()))
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)

    # Keep generous safe margins so wide circuits never collide with top-left title, top-right timing, or bottom legend
    mw, mh = 920.0, 490.0
    is_bahrain = meta_in.get("track") == "Bahrain"
    if is_bahrain:
        pad_l, pad_r, pad_t, pad_b = 44.0, 44.0, 44.0, 44.0
    else:
        pad_l, pad_r, pad_t, pad_b = 64.0, 64.0, 72.0, 50.0
    avail_w = mw - pad_l - pad_r
    avail_h = mh - pad_t - pad_b
    scale = min(avail_w / span_x, avail_h / span_y)
    off_x = pad_l + (avail_w - span_x * scale) / 2.0
    off_y = pad_b + (avail_h - span_y * scale) / 2.0

    def to_svg(xv: float, yv: float) -> tuple[float, float]:
        sx = off_x + (xv - min_x) * scale
        sy = mh - (off_y + (yv - min_y) * scale)
        return round(sx, 1), round(sy, 1)

    t_arr = tel["t_sec"].to_numpy(dtype=float)
    d_arr = tel["Distance"].to_numpy(dtype=float)
    spd_arr = tel["Speed"].to_numpy(dtype=float)
    v_mps = spd_arr / 3.6
    thr_arr = tel["Throttle"].to_numpy(dtype=float)
    brk_arr = tel["BrakeNum"].to_numpy(dtype=int)
    drs_arr = tel["DRSNum"].to_numpy(dtype=int)
    gear_raw = tel["nGear"].to_numpy(dtype=int)
    rpm_raw = tel["RPM"].to_numpy(dtype=float)

    # 25 Hz uniform grid
    lap_time_s = float(meta_in["lapDurationSec"])
    t_end_grid = max(float(t_arr[-1]), lap_time_s) if abs(float(t_arr[-1]) - lap_time_s) < 1.2 else float(t_arr[-1])
    dt_grid = 0.04
    t_grid = np.arange(0.0, t_end_grid, dt_grid)
    if t_grid[-1] < t_end_grid - 0.01:
        t_grid = np.append(t_grid, t_end_grid)

    spd_g = np.interp(t_grid, t_arr, spd_arr)
    v_mps_g = spd_g / 3.6
    d_g = np.interp(t_grid, t_arr, d_arr)
    thr_g = np.interp(t_grid, t_arr, thr_arr)
    brk_g = (np.interp(t_grid, t_arr, brk_arr.astype(float)) >= 0.5).astype(int)
    drs_g = (np.interp(t_grid, t_arr, drs_arr.astype(float)) >= 0.5).astype(int)
    rpm_raw_g = np.interp(t_grid, t_arr, rpm_raw)

    # Strictly causal longitudinal G on the 25 Hz grid (zero look-ahead bleed before Brake ON!).
    # Uses a 3-step (0.12s) backward finite difference + light causal EMA (alpha=0.45) so braking G
    # rises ONLY after speed genuinely begins dropping in lockstep with Pedal / Brake ON.
    ax_raw_25 = np.zeros_like(v_mps_g)
    lag_k = 3
    if len(v_mps_g) > lag_k:
        ax_raw_25[lag_k:] = (v_mps_g[lag_k:] - v_mps_g[:-lag_k]) / (lag_k * dt_grid) / G_ACCEL
        ax_raw_25[1:lag_k] = (v_mps_g[1:lag_k] - v_mps_g[0]) / (np.arange(1, lag_k) * dt_grid) / G_ACCEL
    ax_raw_25 = np.clip(np.nan_to_num(ax_raw_25, nan=0.0), -6.5, 2.8)
    ax_g = np.empty_like(ax_raw_25)
    alpha_ema = 0.45
    ax_g[0] = ax_raw_25[0]
    for idx_a in range(1, len(ax_raw_25)):
        ax_g[idx_a] = alpha_ema * ax_raw_25[idx_a] + (1.0 - alpha_ema) * ax_g[idx_a - 1]

    # Scale-invariant lateral G via CubicSpline + Gaussian smoothing
    pos_mask = np.concatenate([[True], (np.diff(xs) != 0) | (np.diff(ys) != 0)]) & np.concatenate(
        [[True], np.diff(t_arr) > 1e-4]
    )
    if int(pos_mask.sum()) >= 10:
        t_pos = t_arr[pos_mask]
        t_spline = np.clip(t_grid, float(t_pos[0]), float(t_pos[-1]))
        x_g = CubicSpline(t_pos, xs[pos_mask])(t_spline)
        y_g = CubicSpline(t_pos, ys[pos_mask])(t_spline)
        xs_s = gaussian_filter1d(x_g, sigma=6.0)
        ys_s = gaussian_filter1d(y_g, sigma=6.0)
        dx_dt = np.gradient(xs_s, t_grid)
        dy_dt = np.gradient(ys_s, t_grid)
        psi_unwrapped = np.unwrap(np.arctan2(dy_dt, dx_dt))
        dpsi_dt = gaussian_filter1d(np.gradient(psi_unwrapped, t_grid), sigma=3.6)
        ay_g = np.clip(-(v_mps_g * dpsi_dt) / G_ACCEL, -8.0, 8.0)
    else:
        x_g = np.interp(t_grid, t_arr, xs)
        y_g = np.interp(t_grid, t_arr, ys)
        ay_g = np.zeros_like(t_grid)

    g_mag_g = np.hypot(ax_g, ay_g)
    g_deg_g = (np.degrees(np.arctan2(ay_g, ax_g)) + 360.0) % 360.0

    # Non-overlapping bounded corner analysis
    drv_code = str(meta_in["driver"])
    drv_tel = {drv_code: [tel[["Distance", "Speed", "Throttle", "Brake"]]]}
    bounded = compute_corner_bounds(corners_df, drv_tel, track_len)

    corners_list: list[dict[str, Any]] = []
    for _, crow in bounded.iterrows():
        cid = str(crow["CornerId"])
        ent_m = float(crow["entry_distance_m"])
        ext_m = float(crow["exit_distance_m"])
        in_zone = (d_arr >= ent_m) & (d_arr <= ext_m)
        if not np.any(in_zone):
            continue
        z_idx = np.where(in_zone)[0]
        min_idx = int(z_idx[int(np.argmin(spd_arr[z_idx]))])
        d_min = float(d_arr[min_idx])
        t_min = float(t_arr[min_idx])
        v_min_kmh = float(spd_arr[min_idx])
        v_min_mps = v_min_kmh / 3.6

        app_idx = np.where((d_arr >= ent_m) & (d_arr <= d_min))[0]
        brk_idx = app_idx[brk_arr[app_idx] == 1]
        if len(brk_idx) >= 2:
            trigger = "Brake ON"
            trig_i = int(brk_idx[0])
        else:
            lift_idx = app_idx[thr_arr[app_idx] < 95.0]
            if len(lift_idx) >= 1:
                trigger = "Throttle Lift"
                trig_i = int(lift_idx[0])
            else:
                trigger = "Speed Dip"
                trig_i = int(app_idx[0]) if len(app_idx) > 0 else min_idx

        d_trig = float(d_arr[trig_i])
        t_trig = float(t_arr[trig_i])
        v_ent_kmh = float(spd_arr[trig_i])
        dd_brk = d_min - d_trig
        a_brake_g = (
            ((v_min_mps**2 - (v_ent_kmh / 3.6) ** 2) / (2.0 * dd_brk) / G_ACCEL)
            if dd_brk >= 12.0 and (v_ent_kmh - v_min_kmh) >= 25.0
            else None
        )

        ex_idx = np.where((d_arr >= d_min) & (d_arr <= min(ext_m, d_min + 150.0)))[0]
        if len(ex_idx) > 2:
            re_brk = np.where(brk_arr[ex_idx[1:]] == 1)[0]
            if len(re_brk) > 0:
                ex_idx = ex_idx[: int(re_brk[0]) + 1]
        if len(ex_idx) >= 2:
            end_i = int(ex_idx[-1])
            d_ex = float(d_arr[end_i])
            t_ex = float(t_arr[end_i])
            v_ex_kmh = float(spd_arr[end_i])
            dd_ex = d_ex - d_min
            a_exit_g = (
                (((v_ex_kmh / 3.6) ** 2 - v_min_mps**2) / (2.0 * dd_ex) / G_ACCEL)
                if dd_ex >= 15.0 and v_ex_kmh > v_min_kmh + 10.0
                else None
            )
        else:
            t_ex = float(t_arr[z_idx[-1]])
            a_exit_g = None

        t_c_start = float(t_arr[z_idx[0]])
        t_c_end = float(t_arr[z_idx[-1]])
        gz_mask = (t_grid >= t_c_start) & (t_grid <= t_c_end)
        if np.any(gz_mask):
            ay_zone = ay_g[gz_mask]
            peak_lat_g = float(ay_zone[int(np.argmax(np.abs(ay_zone)))])
        else:
            peak_lat_g = None

        sx, sy = (
            to_svg(float(crow["X"]), float(crow["Y"]))
            if pd.notna(crow.get("X"))
            else to_svg(float(xs[min_idx]), float(ys[min_idx]))
        )
        corners_list.append(
            {
                "id": cid,
                "tStart": round(t_c_start, 2),
                "tTrigger": round(t_trig, 2),
                "tMin": round(t_min, 2),
                "tEnd": round(t_c_end, 2),
                "tExitEval": round(t_ex, 2),
                "entryTrigger": trigger,
                "entrySpeedKmh": round(v_ent_kmh, 1),
                "minSpeedKmh": round(v_min_kmh, 1),
                "regime": classify_corner_speed(v_min_kmh),
                "brakeDecelG": _safe_float(a_brake_g, 2),
                "exitAccelG": _safe_float(a_exit_g, 2),
                "peakLatG": _safe_float(peak_lat_g, 2),
                "x": sx,
                "y": sy,
                "bx": sx,
                "by": sy,
                "isHeavyBraking": bool(trigger == "Brake ON" and (v_ent_kmh - v_min_kmh) >= 80.0),
            }
        )

    _repel_corner_badges(corners_list)

    # Calibrate real car gear ratios (RPM per km/h) from this lap
    valid_gr = tel[(tel["Speed"] > 30) & (tel["nGear"] > 0) & (tel["RPM"] > 3000)].copy()
    valid_gr["ratio"] = valid_gr["RPM"] / valid_gr["Speed"]
    gear_ratios: dict[int, float] = {}
    for g_val, grp in valid_gr.groupby("nGear"):
        gear_ratios[int(g_val)] = round(float(grp["ratio"].median()), 3)
    default_ratios = {1: 108.0, 2: 87.86, 3: 76.96, 4: 64.26, 5: 54.02, 6: 46.16, 7: 40.32, 8: 35.63}
    for g_k, d_v in default_ratios.items():
        if g_k not in gear_ratios:
            if g_k == 1 and 2 in gear_ratios:
                gear_ratios[1] = round(gear_ratios[2] * 1.24, 3)
            else:
                gear_ratios[g_k] = d_v

    # De-alias 3.7 Hz gear stream into smooth 25 Hz sequential gear sequence
    raw_idx = np.clip(np.searchsorted(t_arr, t_grid, side="right") - 1, 0, len(t_arr) - 1)
    gear_g = gear_raw[raw_idx].copy()

    i = 1
    while i < len(gear_g):
        if gear_g[i] < gear_g[i - 1]:
            g_start = int(gear_g[i - 1])
            j = i
            g_min = int(gear_g[i])
            t_min_reached = j
            while j < len(gear_g) - 1 and (t_grid[j] - t_grid[i]) < 3.0:
                if gear_g[j + 1] < g_min:
                    g_min = int(gear_g[j + 1])
                    t_min_reached = j + 1
                elif gear_g[j + 1] > g_min:
                    break
                j += 1

            n_drops = g_start - g_min
            if n_drops >= 2:
                k_start = i - 1
                while k_start > 0 and (t_grid[i - 1] - t_grid[k_start]) < 1.1:
                    if brk_g[k_start] == 0 and brk_g[k_start + 1] == 1:
                        break
                    k_start -= 1
                win_start = min(i, k_start + 5)
                win_end = max(t_min_reached, win_start + n_drops * 4)
                win_end = min(win_end, len(gear_g) - 1)

                target_engage_rpm = 10650.0
                shift_indices: list[int] = []
                for step_k, g_target in enumerate(range(g_start - 1, g_min - 1, -1)):
                    v_thresh = target_engage_rpm / gear_ratios.get(g_target, 55.0)
                    seg_spd = spd_g[win_start : win_end + 1]
                    below = np.where(seg_spd <= v_thresh)[0]
                    if len(below) > 0:
                        cand = win_start + int(below[0])
                    else:
                        frac = (step_k + 1) / (n_drops + 0.3)
                        cand = int(round(win_start + frac * (win_end - win_start)))
                    shift_indices.append(cand)

                t_first = shift_indices[0]
                t_last = max(shift_indices[-1], t_first + n_drops * 4)
                t_last = min(t_last, win_end)
                even_pts = np.linspace(t_first, t_last, n_drops)
                blended = [int(round(0.65 * s_i + 0.35 * e_i)) for s_i, e_i in zip(shift_indices, even_pts)]
                for idx_s in range(1, len(blended)):
                    if blended[idx_s] < blended[idx_s - 1] + 4:
                        blended[idx_s] = blended[idx_s - 1] + 4
                blended = [min(b, len(gear_g) - 1) for b in blended]

                gear_g[win_start : blended[0]] = g_start
                for idx_s, g_target in enumerate(range(g_start - 1, g_min - 1, -1)):
                    s_lo = blended[idx_s]
                    s_hi = blended[idx_s + 1] if idx_s + 1 < len(blended) else (win_end + 1)
                    if s_lo < s_hi:
                        gear_g[s_lo:s_hi] = g_target
                i = win_end + 1
                continue
        i += 1

    samples: list[dict[str, Any]] = []
    for k in range(len(t_grid)):
        sx, sy = to_svg(float(x_g[k]), float(y_g[k]))
        g_cur = max(1, min(8, int(gear_g[k])))
        spd_cur = float(spd_g[k])
        ratio = gear_ratios.get(g_cur)
        if ratio and spd_cur > 35.0:
            rpm_cur = float(np.clip(spd_cur * ratio, 5200.0, 12650.0))
        else:
            rpm_cur = float(rpm_raw_g[k])
        samples.append(
            {
                "t": round(float(t_grid[k]), 3),
                "d": round(float(d_g[k]), 1),
                "spd": round(spd_cur, 1),
                "thr": round(float(thr_g[k]), 0),
                "brk": int(brk_g[k]),
                "drs": int(drs_g[k]),
                "gear": g_cur,
                "rpm": int(round(rpm_cur)),
                "ax": round(float(ax_g[k]), 2),
                "ay": round(float(ay_g[k]), 2),
                "gmag": round(float(g_mag_g[k]), 2),
                "gdeg": round(float(g_deg_g[k]), 1),
                "x": sx,
                "y": sy,
            }
        )

    # Sector geometry & outward badge placement (collision-safe on all circuits)
    centroid_x = float(np.mean([s["x"] for s in samples]))
    centroid_y = float(np.mean([s["y"] for s in samples]))
    sectors_list: list[dict[str, Any]] = []
    for spec in sector_specs:
        sec_num = int(spec["num"])
        t_end_s = float(spec["tEnd"])
        if sec_num < 3:
            cross_x = float(np.interp(t_end_s, t_grid, x_g))
            cross_y = float(np.interp(t_end_s, t_grid, y_g))
            ahead_t = min(float(t_grid[-1]), t_end_s + 0.24)
            ahead_x = float(np.interp(ahead_t, t_grid, x_g))
            ahead_y = float(np.interp(ahead_t, t_grid, y_g))
        else:
            cross_x, cross_y = float(x_g[0]), float(y_g[0])
            ahead_x, ahead_y = float(x_g[min(6, len(x_g) - 1)]), float(y_g[min(6, len(y_g) - 1)])

        sx0, sy0 = to_svg(cross_x, cross_y)
        sx1, sy1 = to_svg(ahead_x, ahead_y)
        vx, vy = sx1 - sx0, sy1 - sy0
        vlen = max(math.hypot(vx, vy), 1e-4)
        nx, ny = -vy / vlen, vx / vlen
        if (nx * (sx0 - centroid_x) + ny * (sy0 - centroid_y)) < 0:
            nx, ny = -nx, -ny

        beam_half = 14.0
        lbl_dist = 42.0 if sec_num == 3 else 34.0
        lx = sx0 + nx * lbl_dist
        ly = sy0 + ny * lbl_dist

        # Avoid top-right timing box (x > 610, y < 120) or top-left header (x < 330, y < 74)
        in_tr = lx > 600 and ly < 126
        in_tl = lx < 335 and ly < 78
        if in_tr or in_tl:
            lx = sx0 - nx * lbl_dist
            ly = sy0 - ny * lbl_dist

        lx = round(max(44.0, min(876.0, lx)), 1)
        ly = round(max(70.0, min(444.0, ly)), 1)

        sectors_list.append(
            {
                "num": sec_num,
                "label": f"S{sec_num}",
                "tStart": round(float(spec["tStart"]), 3),
                "tEnd": round(t_end_s, 3),
                "duration": round(float(spec["duration"]), 3),
                "deltaOverallBest": round(float(spec["deltaOverallBest"]), 3),
                "deltaPersonalBest": round(float(spec["deltaPersonalBest"]), 3),
                "overallBestDriver": str(spec["overallBestDriver"]),
                "status": str(spec["status"]),
                "x": sx0,
                "y": sy0,
                "bx1": round(sx0 - nx * beam_half, 1),
                "by1": round(sy0 - ny * beam_half, 1),
                "bx2": round(sx0 + nx * beam_half, 1),
                "by2": round(sy0 + ny * beam_half, 1),
                "lx": lx,
                "ly": ly,
            }
        )

    peak_g = max(
        float(np.max(g_mag_g)) if len(g_mag_g) else 0.0,
        float(np.max(np.abs(ax_g))) if len(ax_g) else 0.0,
        float(np.max(np.abs(ay_g))) if len(ay_g) else 0.0,
    )
    g_limit = max(6.0, round(math.ceil(peak_g * 2.0) / 2.0, 1))
    g_heatmap_uri = _build_g_heatmap_data_uri(ax_g, ay_g, g_limit=g_limit, size=160)

    meta_out = {
        **meta_in,
        "numTurns": len(corners_list),
        "trackLengthM": round(float(d_arr[-1]), 1),
        "gearRatios": {str(k): v for k, v in sorted(gear_ratios.items())},
        "gLimit": g_limit,
        "gHeatmapUri": g_heatmap_uri,
    }
    return {
        "meta": meta_out,
        "samples": samples,
        "corners": corners_list,
        "sectors": sectors_list,
    }


def build_lap_payload_from_fastf1(
    *,
    sess: Any,
    corners_df: pd.DataFrame,
    track_len: float,
    year: int,
    track_key: str,
    session_code: str,
    lap: pd.Series,
) -> dict[str, Any]:
    """Build a telemetry theatre payload from a single FastF1 lap Series."""
    cat = CIRCUIT_CATALOG[track_key]
    drv_code = str(lap["Driver"])
    team_name = str(lap.get("Team", ""))
    compound = str(lap.get("Compound", "SOFT")).upper()
    if compound in ("", "NAN", "NONE", "UNKNOWN"):
        compound = "SOFT"
    lap_time_s = float(pd.to_timedelta(lap["LapTime"]).total_seconds())

    driver_full = DRIVER_NAMES_FALLBACK.get(drv_code, drv_code)
    team_color_raw = None
    try:
        res = sess.results
        if res is not None and len(res) > 0 and "Abbreviation" in res.columns:
            hit = res[res["Abbreviation"] == drv_code]
            if len(hit) > 0:
                fn = str(hit.iloc[0].get("FullName", "")).strip()
                if fn and fn.lower() != "nan":
                    driver_full = fn
                tc = hit.iloc[0].get("TeamColor")
                if pd.notna(tc):
                    team_color_raw = str(tc)
    except Exception:
        pass

    tel = lap.get_telemetry().copy()
    tel["t_sec"] = pd.to_timedelta(tel["Time"]).dt.total_seconds()
    tel["t_sec"] = tel["t_sec"] - float(tel["t_sec"].iloc[0])
    tel["Speed"] = pd.to_numeric(tel["Speed"], errors="coerce")
    tel["Distance"] = pd.to_numeric(tel["Distance"], errors="coerce")
    tel["Throttle"] = pd.to_numeric(tel["Throttle"], errors="coerce").fillna(0.0)
    tel["BrakeNum"] = tel["Brake"].astype("boolean").fillna(False).astype(int)
    tel["DRSNum"] = (pd.to_numeric(tel.get("DRS", 0), errors="coerce").fillna(0) >= 10).astype(int)
    tel["nGear"] = pd.to_numeric(tel.get("nGear", 0), errors="coerce").fillna(0).astype(int)
    tel["RPM"] = pd.to_numeric(tel.get("RPM", 0), errors="coerce").fillna(0.0)
    tel["X"] = pd.to_numeric(tel["X"], errors="coerce")
    tel["Y"] = pd.to_numeric(tel["Y"], errors="coerce")

    # Official FIA sector splits + prior overall best & prior personal best deltas
    valid_sec_laps = sess.laps.dropna(subset=["LapTime", "Sector1Time", "Sector2Time", "Sector3Time"])
    prior_laps = valid_sec_laps[valid_sec_laps["Time"] < lap["Time"]] if len(valid_sec_laps) > 0 else valid_sec_laps
    if len(prior_laps) > 0:
        overall_best_lap = prior_laps.loc[prior_laps["LapTime"].idxmin()]
    elif len(valid_sec_laps) > 0:
        overall_best_lap = valid_sec_laps.loc[valid_sec_laps["LapTime"].idxmin()]
    else:
        overall_best_lap = lap

    prior_drv_laps = prior_laps.pick_drivers(drv_code) if len(prior_laps) > 0 else prior_laps
    pb_lap = prior_drv_laps.loc[prior_drv_laps["LapTime"].idxmin()] if len(prior_drv_laps) > 0 else lap
    overall_best_driver = str(overall_best_lap.get("Driver", "BEST"))
    drv_sec_laps = valid_sec_laps.pick_drivers(drv_code) if len(valid_sec_laps) > 0 else valid_sec_laps

    sector_specs: list[dict[str, Any]] = []
    cum_t = 0.0
    for sec_num in (1, 2, 3):
        col = f"Sector{sec_num}Time"
        raw_val = lap.get(col)
        if pd.isna(raw_val):
            continue
        dur_s = float(pd.to_timedelta(raw_val).total_seconds())
        t_start_s = cum_t
        t_end_s = min(lap_time_s, cum_t + dur_s) if sec_num < 3 else lap_time_s
        cum_t = t_end_s

        sess_best = (
            float(pd.to_timedelta(valid_sec_laps[col]).dt.total_seconds().min())
            if len(valid_sec_laps) > 0
            else dur_s
        )
        drv_best = (
            float(pd.to_timedelta(drv_sec_laps[col]).dt.total_seconds().min())
            if len(drv_sec_laps) > 0
            else dur_s
        )
        ob_sec = float(pd.to_timedelta(overall_best_lap[col]).total_seconds()) if pd.notna(overall_best_lap.get(col)) else sess_best
        pb_sec = float(pd.to_timedelta(pb_lap[col]).total_seconds()) if pd.notna(pb_lap.get(col)) else drv_best
        status = "purple" if dur_s <= sess_best + 1e-4 else ("green" if dur_s <= drv_best + 1e-4 else "yellow")
        sector_specs.append(
            {
                "num": sec_num,
                "tStart": t_start_s,
                "tEnd": t_end_s,
                "duration": dur_s,
                "deltaOverallBest": dur_s - ob_sec,
                "deltaPersonalBest": dur_s - pb_sec,
                "overallBestDriver": overall_best_driver,
                "status": status,
            }
        )

    lap_id = f"{year}_{track_key.lower()}_{session_code}_{drv_code}_{compound}"
    meta_in = {
        "lapId": lap_id,
        "year": year,
        "track": track_key,
        "eventName": cat["event_name"],
        "circuit": cat["track"],
        "circuitFull": cat["circuit_full"],
        "circuitLengthKm": cat["length_km"],
        "drsZones": cat["drs_zones"],
        "session": session_code,
        "sessionLabel": SESSION_LABELS.get(session_code, session_code),
        "driver": drv_code,
        "driverFull": driver_full,
        "team": team_name,
        "teamColor": _resolve_team_color(team_name, team_color_raw),
        "lapTime": _format_lap_time(lap_time_s),
        "lapDurationSec": round(lap_time_s, 3),
        "compound": compound,
        "youtubeId": KNOWN_YOUTUBE_IDS.get((year, track_key, session_code, drv_code), ""),
        "dataSource": "FastF1",
    }
    return _build_core_payload(
        tel_df=tel,
        corners_df=corners_df,
        track_len=track_len,
        meta_in=meta_in,
        sector_specs=sector_specs,
    )


def build_openf1_telemetry_df(
    cd_rows: list[dict[str, Any]],
    loc_rows: list[dict[str, Any]],
    t0: pd.Timestamp,
    lap_time_s: float,
    track_len: float,
) -> pd.DataFrame:
    """Assemble and repair OpenF1 car_data + location into a clean lap telemetry DataFrame.

    Reconstructs dropped/frozen OpenF1 car_data frames (e.g. sentinel throttle/brake=104
    or stuck telemetry packets) from continuous 3-D location velocity so neither speed nor
    cumulative distance flat-lines toward the end of a lap.
    """
    cd = pd.DataFrame(cd_rows)
    cd["ts"] = pd.to_datetime(cd["date"], utc=True, format="ISO8601", errors="coerce")
    cd = cd.dropna(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    cd["t_sec"] = (cd["ts"] - t0).dt.total_seconds()
    cd = cd[(cd["t_sec"] >= -0.35) & (cd["t_sec"] <= lap_time_s + 0.35)].reset_index(drop=True)
    if len(cd) < 40:
        raise OpenF1Error("Too few in-lap car_data points")
    cd = cd.drop_duplicates(subset=["t_sec"]).reset_index(drop=True)

    loc = pd.DataFrame(loc_rows)
    loc["ts"] = pd.to_datetime(loc["date"], utc=True, format="ISO8601", errors="coerce")
    loc["x"] = pd.to_numeric(loc["x"], errors="coerce")
    loc["y"] = pd.to_numeric(loc["y"], errors="coerce")
    loc["z"] = pd.to_numeric(loc.get("z", 0.0), errors="coerce").fillna(0.0)
    loc = loc.dropna(subset=["ts", "x", "y"]).sort_values("ts").reset_index(drop=True)
    loc["t_sec"] = (loc["ts"] - t0).dt.total_seconds()
    loc = loc[(loc["t_sec"] >= -1.0) & (loc["t_sec"] <= lap_time_s + 1.0)].drop_duplicates(subset=["t_sec"]).reset_index(drop=True)

    t_loc = loc["t_sec"].to_numpy(dtype=float)
    x_loc = loc["x"].to_numpy(dtype=float)
    y_loc = loc["y"].to_numpy(dtype=float)
    z_loc = loc["z"].to_numpy(dtype=float)

    t_cd_raw = cd["t_sec"].to_numpy(dtype=float)
    spd_raw = pd.to_numeric(cd["speed"], errors="coerce").to_numpy(dtype=float)
    thr_raw = pd.to_numeric(cd.get("throttle", 0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    brk_raw = pd.to_numeric(cd.get("brake", 0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    drs_raw = pd.to_numeric(cd.get("drs", 0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    gear_raw = pd.to_numeric(cd.get("n_gear", 1), errors="coerce").fillna(1).to_numpy(dtype=int)
    rpm_raw = pd.to_numeric(cd.get("rpm", 0), errors="coerce").fillna(0.0).to_numpy(dtype=float)

    # Derive continuous GPS/location speed curve for repairing dropped OpenF1 car_data packets
    if len(t_loc) >= 5:
        dt_loc = np.diff(t_loc)
        ds_loc = np.sqrt(np.diff(x_loc) ** 2 + np.diff(y_loc) ** 2 + np.diff(z_loc) ** 2)
        valid_step = dt_loc >= 0.04
        t_mid = 0.5 * (t_loc[:-1] + t_loc[1:])
        v_raw_loc = np.where(valid_step, ds_loc / np.maximum(dt_loc, 1e-3), np.nan)
        v_raw_loc = pd.Series(v_raw_loc).interpolate().bfill().ffill().to_numpy(dtype=float)
        clean_cd = (thr_raw <= 100.0) & (brk_raw <= 100.0) & np.isfinite(spd_raw) & (spd_raw > 50.0)
        scale_kmh = 0.36
        if int(clean_cd.sum()) >= 20:
            v_loc_at_clean = np.interp(t_cd_raw[clean_cd], t_mid, v_raw_loc)
            ratios = spd_raw[clean_cd] / np.maximum(v_loc_at_clean, 1e-3)
            med_ratio = float(np.nanmedian(ratios))
            if 0.30 <= med_ratio <= 0.44:
                scale_kmh = med_ratio
        v_loc_kmh = gaussian_filter1d(np.clip(v_raw_loc * scale_kmh, 35.0, 365.0), sigma=1.6)
        v_loc_on_cd = np.interp(t_cd_raw, t_mid, v_loc_kmh)
    else:
        t_mid = t_cd_raw
        v_loc_kmh = np.nan_to_num(spd_raw, nan=200.0)
        v_loc_on_cd = v_loc_kmh.copy()

    # Flag sentinel error packets (throttle/brake > 100) and frozen sensor runs diverging from GPS
    bad_mask = (thr_raw > 100.0) | (brk_raw > 100.0) | ~np.isfinite(spd_raw)
    n_cd = len(t_cd_raw)
    run_start = 0
    while run_start < n_cd:
        run_end = run_start + 1
        while (
            run_end < n_cd
            and spd_raw[run_end] == spd_raw[run_start]
            and rpm_raw[run_end] == rpm_raw[run_start]
            and thr_raw[run_end] == thr_raw[run_start]
            and brk_raw[run_end] == brk_raw[run_start]
        ):
            run_end += 1
        if run_end - run_start >= 8:
            if float(np.nanmedian(np.abs(v_loc_on_cd[run_start:run_end] - spd_raw[run_start:run_end]))) > 12.0:
                bad_mask[run_start:run_end] = True
        run_start = run_end

    spd = spd_raw.copy()
    thr = np.clip(thr_raw, 0.0, 100.0)
    brk = np.where(brk_raw > 0.0, 1.0, 0.0)
    gear = gear_raw.copy()
    rpm = rpm_raw.copy()

    if np.any(bad_mask):
        spd[bad_mask] = v_loc_on_cd[bad_mask]
        spd = pd.Series(spd).interpolate().bfill().ffill().to_numpy(dtype=float)
        dv_dt = np.gradient(spd / 3.6, t_cd_raw) if n_cd >= 3 else np.zeros(n_cd)

        # Estimate gear ratios from valid samples for plausible RPM/gear reconstruction
        default_ratios = {1: 108.0, 2: 87.86, 3: 76.96, 4: 64.26, 5: 54.02, 6: 46.16, 7: 40.32, 8: 35.63}
        valid_gr = (~bad_mask) & (spd > 40.0) & (gear > 0) & (gear <= 8) & (rpm > 3000.0)
        est_ratios = dict(default_ratios)
        if np.any(valid_gr):
            for gk in range(1, 9):
                m_gk = valid_gr & (gear == gk)
                if int(m_gk.sum()) >= 3:
                    est_ratios[gk] = float(np.median(rpm[m_gk] / spd[m_gk]))

        for idx_b in np.where(bad_mask)[0]:
            is_brk = dv_dt[idx_b] < (-1.1 * G_ACCEL)
            brk[idx_b] = 1.0 if is_brk else 0.0
            thr[idx_b] = 0.0 if is_brk else (100.0 if dv_dt[idx_b] > (-0.25 * G_ACCEL) else 35.0)
            spd_b = max(40.0, float(spd[idx_b]))
            best_g = min(
                range(1, 9),
                key=lambda gk: abs(spd_b * est_ratios[gk] - 10800.0) if 5500.0 <= spd_b * est_ratios[gk] <= 12500.0 else 50000.0 + abs(spd_b * est_ratios[gk] - 10500.0),
            )
            gear[idx_b] = best_g
            rpm[idx_b] = float(np.clip(spd_b * est_ratios[best_g], 5200.0, 12500.0))

    # Ensure boundary points cover 0.0 and lap_time_s smoothly without flat tail/head clamping
    if len(t_loc) >= 5:
        if t_cd_raw[0] > 0.05:
            t_cd_raw = np.insert(t_cd_raw, 0, 0.0)
            spd = np.insert(spd, 0, float(np.interp(0.0, t_mid, v_loc_kmh)))
            thr = np.insert(thr, 0, thr[0])
            brk = np.insert(brk, 0, brk[0])
            drs_raw = np.insert(drs_raw, 0, drs_raw[0])
            gear = np.insert(gear, 0, gear[0])
            rpm = np.insert(rpm, 0, rpm[0])
        if t_cd_raw[-1] < lap_time_s - 0.05:
            t_cd_raw = np.append(t_cd_raw, lap_time_s)
            spd = np.append(spd, float(np.interp(lap_time_s, t_mid, v_loc_kmh)))
            thr = np.append(thr, thr[-1])
            brk = np.append(brk, brk[-1])
            drs_raw = np.append(drs_raw, drs_raw[-1])
            gear = np.append(gear, gear[-1])
            rpm = np.append(rpm, rpm[-1])

    # Interpolate everything cleanly onto exact [0.0, lap_time_s] bounds
    t_clipped = np.clip(t_cd_raw, 0.0, lap_time_s)
    _, uniq_idx = np.unique(t_clipped, return_index=True)
    t_cd = t_clipped[uniq_idx]
    spd = spd[uniq_idx]
    thr = thr[uniq_idx]
    brk = brk[uniq_idx]
    drs_raw = drs_raw[uniq_idx]
    gear = gear[uniq_idx]
    rpm = rpm[uniq_idx]

    dt = np.diff(t_cd, prepend=t_cd[0])
    dist = np.cumsum((spd / 3.6) * np.clip(dt, 0.0, 1.5))
    dist = np.maximum.accumulate(dist - dist[0])
    if dist[-1] > 1000.0 and track_len > 1000.0:
        dist = dist * (track_len / dist[-1])

    x_interp = np.interp(t_cd, t_loc, x_loc)
    y_interp = np.interp(t_cd, t_loc, y_loc)

    return pd.DataFrame(
        {
            "t_sec": t_cd,
            "Distance": dist,
            "Speed": spd,
            "Throttle": thr,
            "Brake": brk > 0.5,
            "BrakeNum": (brk > 0.5).astype(int),
            "DRSNum": (drs_raw >= 10.0).astype(int),
            "nGear": gear.astype(int),
            "RPM": rpm,
            "X": x_interp,
            "Y": y_interp,
        }
    )


def build_lap_payload_from_openf1(
    *,
    client: OpenF1Client,
    session_key: int,
    all_laps_df: pd.DataFrame,
    drivers_df: pd.DataFrame,
    stint_lookup: dict[tuple[int, int], str],
    corners_df: pd.DataFrame,
    track_len: float,
    year: int,
    track_key: str,
    session_code: str,
    lap_row: pd.Series,
) -> dict[str, Any]:
    """Build a telemetry theatre payload from OpenF1 free-tier car_data + location endpoints."""
    cat = CIRCUIT_CATALOG[track_key]
    dnum = int(lap_row["driver_number"])
    lnum = int(lap_row["lap_number"])
    lap_time_s = float(lap_row["lap_duration"])
    compound = stint_lookup.get((dnum, lnum), "SOFT").upper()
    if compound in ("", "NAN", "NONE", "UNKNOWN"):
        compound = "SOFT"

    d_hit = drivers_df[drivers_df["driver_number"] == dnum]
    if len(d_hit) > 0:
        drow = d_hit.iloc[0]
        drv_code = str(drow.get("name_acronym", dnum))
        driver_full = str(drow.get("full_name", "")).title() or DRIVER_NAMES_FALLBACK.get(drv_code, drv_code)
        team_name = str(drow.get("team_name", ""))
        team_color = _resolve_team_color(team_name, drow.get("team_colour"))
    else:
        drv_code = str(dnum)
        driver_full = DRIVER_NAMES_FALLBACK.get(drv_code, drv_code)
        team_name = ""
        team_color = "#e8002d"

    t0 = pd.Timestamp(lap_row["date_start"])
    t1 = t0 + pd.Timedelta(seconds=lap_time_s)
    # Pad window slightly (+/- 0.5s) so boundary interpolation covers 0..lap_time_s cleanly
    fmt = "%Y-%m-%dT%H:%M:%S.%fZ"
    q_cd = (
        f"session_key={session_key}&driver_number={dnum}"
        f"&date>={(t0 - pd.Timedelta(seconds=0.4)).strftime(fmt)}"
        f"&date<={(t1 + pd.Timedelta(seconds=0.4)).strftime(fmt)}"
    )
    cd_rows = client._get("car_data", raw_query=q_cd)
    loc_rows = client._get("location", raw_query=q_cd)
    if len(cd_rows) < 40 or len(loc_rows) < 40:
        raise OpenF1Error(f"Incomplete OpenF1 telemetry for {year} {track_key} {drv_code}: cd={len(cd_rows)}, loc={len(loc_rows)}")

    tel = build_openf1_telemetry_df(
        cd_rows=cd_rows,
        loc_rows=loc_rows,
        t0=t0,
        lap_time_s=lap_time_s,
        track_len=track_len,
    )

    # Sector splits + prior OB/PB deltas from OpenF1 session laps
    drv_acronym_map = {
        int(r["driver_number"]): str(r.get("name_acronym", r["driver_number"]))
        for _, r in drivers_df.iterrows()
        if pd.notna(r.get("driver_number"))
    }
    valid_sec = all_laps_df.dropna(
        subset=["lap_duration", "duration_sector_1", "duration_sector_2", "duration_sector_3", "date_start"]
    ).copy()
    valid_sec["ts_start"] = pd.to_datetime(valid_sec["date_start"], utc=True, errors="coerce")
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
    ob_drv = drv_acronym_map.get(int(ob_row["driver_number"]), "BEST") if pd.notna(ob_row.get("driver_number")) else "BEST"

    sector_specs: list[dict[str, Any]] = []
    cum_t = 0.0
    for sec_num in (1, 2, 3):
        col = f"duration_sector_{sec_num}"
        val = lap_row.get(col)
        if pd.isna(val):
            continue
        dur_s = float(val)
        t_start_s = cum_t
        t_end_s = min(lap_time_s, cum_t + dur_s) if sec_num < 3 else lap_time_s
        cum_t = t_end_s

        sess_best = float(valid_sec[col].min()) if len(valid_sec) > 0 else dur_s
        drv_best = float(drv_all[col].min()) if len(drv_all) > 0 else dur_s
        ob_sec = float(ob_row[col]) if pd.notna(ob_row.get(col)) else sess_best
        pb_sec = float(pb_row[col]) if pd.notna(pb_row.get(col)) else drv_best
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

    lap_id = f"{year}_{track_key.lower()}_{session_code}_{drv_code}_{compound}"
    meta_in = {
        "lapId": lap_id,
        "year": year,
        "track": track_key,
        "eventName": cat["event_name"],
        "circuit": cat["track"],
        "circuitFull": cat["circuit_full"],
        "circuitLengthKm": cat["length_km"],
        "drsZones": cat["drs_zones"],
        "session": session_code,
        "sessionLabel": SESSION_LABELS.get(session_code, session_code),
        "driver": drv_code,
        "driverFull": driver_full,
        "team": team_name,
        "teamColor": team_color,
        "lapTime": _format_lap_time(lap_time_s),
        "lapDurationSec": round(lap_time_s, 3),
        "compound": compound,
        "youtubeId": KNOWN_YOUTUBE_IDS.get((year, track_key, session_code, drv_code), ""),
        "dataSource": "OpenF1",
    }
    return _build_core_payload(
        tel_df=tel,
        corners_df=corners_df,
        track_len=track_len,
        meta_in=meta_in,
        sector_specs=sector_specs,
    )


def _manifest_entry(payload: dict[str, Any], rel_path: str) -> dict[str, Any]:
    m = payload["meta"]
    return {
        "lapId": m["lapId"],
        "year": m["year"],
        "track": m["track"],
        "eventName": m["eventName"],
        "circuitFull": m["circuitFull"],
        "session": m["session"],
        "sessionLabel": m["sessionLabel"],
        "driver": m["driver"],
        "driverFull": m["driverFull"],
        "team": m["team"],
        "teamColor": m["teamColor"],
        "compound": m["compound"],
        "lapTime": m["lapTime"],
        "lapDurationSec": m["lapDurationSec"],
        "dataSource": m["dataSource"],
        "path": rel_path,
    }


def export_telemetry_library(
    output_dir: Path | None = None,
    include_openf1: bool = True,
) -> dict[str, Any]:
    """Export curated multi-year, multi-track, multi-session, multi-driver, multi-tyre library."""
    out_root = output_dir or (PATHS.root / "web" / "public" / "telemetry")
    laps_dir = out_root / "laps"
    laps_dir.mkdir(parents=True, exist_ok=True)

    loader = FastF1Loader(PATHS.cache_dir)
    manifest_laps: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    track_corner_cache: dict[str, tuple[pd.DataFrame, float]] = {}

    # 1. Local Cached 2022 FastF1 Sessions (instant, zero auth/network)
    fastf1_plan: list[tuple[int, str, str, int, bool]] = [
        # (year, track_key, session_code, top_n_drivers, include_multi_compound)
        (2022, "Bahrain", "Q", 8, True),
        (2022, "Bahrain", "FP1", 4, True),
        (2022, "Bahrain", "FP2", 5, True),
        (2022, "Bahrain", "FP3", 4, True),
        (2022, "Monaco", "FP2", 4, True),
        (2022, "Monaco", "FP3", 5, True),
        (2022, "Silverstone", "FP2", 4, True),
        (2022, "Silverstone", "FP3", 5, True),
        (2022, "Austria", "FP1", 4, True),
        (2022, "Austria", "S", 5, True),
        (2022, "Monza", "FP2", 4, True),
        (2022, "Monza", "FP3", 5, True),
    ]

    for year, track_key, sess_code, top_n, multi_comp in fastf1_plan:
        cat = CIRCUIT_CATALOG[track_key]
        try:
            sess = loader.load_session(year, cat["fastf1_event"], sess_code, telemetry=True)
            corners_df, track_len = loader.extract_circuit_corners(sess)
            track_corner_cache[track_key] = (corners_df, track_len)
        except Exception as exc:
            logger.warning("Skipping FastF1 %s %s %s: %s", year, track_key, sess_code, exc)
            continue

        valid = sess.laps.dropna(subset=["LapTime", "Sector1Time", "Sector2Time", "Sector3Time"]).copy()
        if "Deleted" in valid.columns:
            valid = valid[~valid["Deleted"].fillna(False).astype(bool)]
        if len(valid) == 0:
            continue
        valid["LapSec"] = pd.to_timedelta(valid["LapTime"]).dt.total_seconds()
        best_per_drv = valid.sort_values("LapSec").groupby("Driver", as_index=False).first().sort_values("LapSec")
        top_drivers = list(best_per_drv["Driver"].head(top_n))

        for drv in top_drivers:
            drv_laps = valid[valid["Driver"] == drv].sort_values("LapSec")
            if multi_comp:
                compounds_seen: list[str] = []
                cand_laps: list[pd.Series] = []
                for _, lrow in drv_laps.iterrows():
                    comp = str(lrow.get("Compound", "SOFT")).upper()
                    if comp not in ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"):
                        continue
                    if comp not in compounds_seen:
                        compounds_seen.append(comp)
                        cand_laps.append(lrow)
            else:
                cand_laps = [drv_laps.iloc[0]]

            for lrow in cand_laps:
                try:
                    payload = build_lap_payload_from_fastf1(
                        sess=sess,
                        corners_df=corners_df,
                        track_len=track_len,
                        year=year,
                        track_key=track_key,
                        session_code=sess_code,
                        lap=lrow,
                    )
                except Exception as exc:
                    logger.warning("Failed FastF1 lap %s %s %s %s: %s", year, track_key, sess_code, drv, exc)
                    continue
                lid = payload["meta"]["lapId"]
                if lid in seen_ids:
                    continue
                seen_ids.add(lid)
                rel = f"laps/{lid}.json"
                (laps_dir / f"{lid}.json").write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
                manifest_laps.append(_manifest_entry(payload, rel))
                print(f"  [FastF1] {lid:34s} {payload['meta']['lapTime']} ({len(payload['samples'])} pts)")

    # 2. OpenF1 Free-Tier 2023 & 2024 Qualifying across all 5 iconic tracks (cached in data/openf1_cache/)
    if include_openf1:
        client = OpenF1Client(min_interval=0.55)
        openf1_plan: list[tuple[int, str, str, int]] = [
            (2023, "Bahrain", "Q", 5),
            (2023, "Monaco", "Q", 4),
            (2023, "Silverstone", "Q", 4),
            (2023, "Austria", "Q", 4),
            (2023, "Monza", "Q", 4),
            (2024, "Bahrain", "Q", 5),
        ]
        for year, track_key, sess_code, top_n in openf1_plan:
            if track_key not in track_corner_cache:
                continue
            corners_df, track_len = track_corner_cache[track_key]
            cat = CIRCUIT_CATALOG[track_key]
            try:
                sk = client.resolve_session_key(year, cat["openf1_query"], sess_code)
                laps_df = client.get_laps(sk)
                drivers_df = client.get_drivers(sk)
                stints_df = client.get_stints(sk)
            except Exception as exc:
                logger.warning("Skipping OpenF1 %s %s %s: %s", year, track_key, sess_code, exc)
                continue

            if len(laps_df) == 0 or len(drivers_df) == 0:
                continue

            stint_lookup: dict[tuple[int, int], str] = {}
            if len(stints_df) > 0:
                for _, srow in stints_df.iterrows():
                    dn = srow.get("driver_number")
                    ls = srow.get("lap_start")
                    le = srow.get("lap_end")
                    cp = str(srow.get("compound", "SOFT")).upper()
                    if pd.notna(dn) and pd.notna(ls) and pd.notna(le):
                        for li in range(int(ls), int(le) + 1):
                            stint_lookup[(int(dn), li)] = cp

            valid = laps_df.dropna(
                subset=["lap_duration", "duration_sector_1", "duration_sector_2", "duration_sector_3", "date_start", "driver_number"]
            ).copy()
            valid["lap_duration"] = pd.to_numeric(valid["lap_duration"], errors="coerce")
            valid = valid[(valid["lap_duration"] >= 55.0) & (valid["lap_duration"] <= 130.0)]
            if "is_pit_out_lap" in valid.columns:
                valid = valid[~valid["is_pit_out_lap"].fillna(False).astype(bool)]
            if len(valid) == 0:
                continue

            best_per_drv = valid.sort_values("lap_duration").groupby("driver_number", as_index=False).first().sort_values("lap_duration")
            for _, lrow in best_per_drv.head(top_n).iterrows():
                try:
                    payload = build_lap_payload_from_openf1(
                        client=client,
                        session_key=sk,
                        all_laps_df=valid,
                        drivers_df=drivers_df,
                        stint_lookup=stint_lookup,
                        corners_df=corners_df,
                        track_len=track_len,
                        year=year,
                        track_key=track_key,
                        session_code=sess_code,
                        lap_row=lrow,
                    )
                except Exception as exc:
                    logger.warning("Failed OpenF1 lap %s %s %s #%s: %s", year, track_key, sess_code, lrow.get("driver_number"), exc)
                    continue
                lid = payload["meta"]["lapId"]
                if lid in seen_ids:
                    continue
                seen_ids.add(lid)
                rel = f"laps/{lid}.json"
                (laps_dir / f"{lid}.json").write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
                manifest_laps.append(_manifest_entry(payload, rel))
                print(f"  [OpenF1] {lid:34s} {payload['meta']['lapTime']} ({len(payload['samples'])} pts)")

    # Sort manifest cleanly: year asc/desc (2022 first default? keep chronological or descending with explicit defaultLapId)
    track_rank = {k: idx for idx, k in enumerate(CIRCUIT_CATALOG.keys())}
    manifest_laps.sort(
        key=lambda x: (
            x["year"],
            track_rank.get(x["track"], 99),
            SESSION_ORDER.get(x["session"], 99),
            x["lapDurationSec"],
            COMPOUND_ORDER.get(x["compound"], 99),
        )
    )

    default_lap_id = "2022_bahrain_Q_LEC_SOFT"
    if not any(x["lapId"] == default_lap_id for x in manifest_laps) and manifest_laps:
        default_lap_id = manifest_laps[0]["lapId"]

    index_payload = {
        "defaultLapId": default_lap_id,
        "lapCount": len(manifest_laps),
        "years": sorted({x["year"] for x in manifest_laps}),
        "tracks": [t for t in CIRCUIT_CATALOG.keys() if any(x["track"] == t for x in manifest_laps)],
        "laps": manifest_laps,
    }
    index_path = out_root / "index.json"
    index_path.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    print(f"\nExported {len(manifest_laps)} laps across {len(index_payload['years'])} seasons & {len(index_payload['tracks'])} circuits -> {index_path}")
    return index_payload
