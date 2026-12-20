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
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, PchipInterpolator, UnivariateSpline, make_smoothing_spline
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
    "Jeddah": {
        "track": "Jeddah",
        "fastf1_event": "Saudi Arabian",
        "openf1_query": "Jeddah",
        "event_name": "Saudi Arabian Grand Prix",
        "circuit_full": "Jeddah Corniche Circuit",
        "length_km": 6.174,
        "drs_zones": 3,
    },
    "Melbourne": {
        "track": "Melbourne",
        "fastf1_event": "Australian",
        "openf1_query": "Melbourne",
        "event_name": "Australian Grand Prix",
        "circuit_full": "Albert Park Circuit",
        "length_km": 5.278,
        "drs_zones": 4,
    },
    "Imola": {
        "track": "Imola",
        "fastf1_event": "Emilia Romagna",
        "openf1_query": "Imola",
        "event_name": "Emilia Romagna Grand Prix",
        "circuit_full": "Autodromo Enzo e Dino Ferrari",
        "length_km": 4.909,
        "drs_zones": 1,
    },
    "Miami": {
        "track": "Miami",
        "fastf1_event": "Miami",
        "openf1_query": "Miami",
        "event_name": "Miami Grand Prix",
        "circuit_full": "Miami International Autodrome",
        "length_km": 5.412,
        "drs_zones": 3,
    },
    "Barcelona": {
        "track": "Barcelona",
        "fastf1_event": "Spanish",
        "openf1_query": "Catalunya",
        "event_name": "Spanish Grand Prix",
        "circuit_full": "Circuit de Barcelona-Catalunya",
        "length_km": 4.675,
        "drs_zones": 2,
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
    "Baku": {
        "track": "Baku",
        "fastf1_event": "Azerbaijan",
        "openf1_query": "Baku",
        "event_name": "Azerbaijan Grand Prix",
        "circuit_full": "Baku City Circuit",
        "length_km": 6.003,
        "drs_zones": 2,
    },
    "Montreal": {
        "track": "Montreal",
        "fastf1_event": "Canadian",
        "openf1_query": "Montreal",
        "event_name": "Canadian Grand Prix",
        "circuit_full": "Circuit Gilles Villeneuve",
        "length_km": 4.361,
        "drs_zones": 3,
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
    "Paul Ricard": {
        "track": "Paul Ricard",
        "fastf1_event": "French",
        "openf1_query": "Le Castellet",
        "event_name": "French Grand Prix",
        "circuit_full": "Circuit Paul Ricard",
        "length_km": 5.842,
        "drs_zones": 2,
    },
    "Budapest": {
        "track": "Budapest",
        "fastf1_event": "Hungarian",
        "openf1_query": "Hungaroring",
        "event_name": "Hungarian Grand Prix",
        "circuit_full": "Hungaroring",
        "length_km": 4.381,
        "drs_zones": 2,
    },
    "Spa": {
        "track": "Spa",
        "fastf1_event": "Belgian",
        "openf1_query": "Spa-Francorchamps",
        "event_name": "Belgian Grand Prix",
        "circuit_full": "Circuit de Spa-Francorchamps",
        "length_km": 7.004,
        "drs_zones": 2,
    },
    "Zandvoort": {
        "track": "Zandvoort",
        "fastf1_event": "Dutch",
        "openf1_query": "Zandvoort",
        "event_name": "Dutch Grand Prix",
        "circuit_full": "Circuit Zandvoort",
        "length_km": 4.259,
        "drs_zones": 2,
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
    "Singapore": {
        "track": "Singapore",
        "fastf1_event": "Singapore",
        "openf1_query": "Singapore",
        "event_name": "Singapore Grand Prix",
        "circuit_full": "Marina Bay Street Circuit",
        "length_km": 5.063,
        "drs_zones": 3,
    },
    "Suzuka": {
        "track": "Suzuka",
        "fastf1_event": "Japanese",
        "openf1_query": "Suzuka",
        "event_name": "Japanese Grand Prix",
        "circuit_full": "Suzuka International Racing Course",
        "length_km": 5.807,
        "drs_zones": 1,
    },
    "Austin": {
        "track": "Austin",
        "fastf1_event": "United States",
        "openf1_query": "Austin",
        "event_name": "United States Grand Prix",
        "circuit_full": "Circuit of the Americas",
        "length_km": 5.513,
        "drs_zones": 2,
    },
    "Mexico City": {
        "track": "Mexico City",
        "fastf1_event": "Mexico City",
        "openf1_query": "Mexico City",
        "event_name": "Mexico City Grand Prix",
        "circuit_full": "Autódromo Hermanos Rodríguez",
        "length_km": 4.304,
        "drs_zones": 3,
    },
    "Interlagos": {
        "track": "Interlagos",
        "fastf1_event": "São Paulo",
        "openf1_query": "Interlagos",
        "event_name": "São Paulo Grand Prix",
        "circuit_full": "Autódromo José Carlos Pace",
        "length_km": 4.309,
        "drs_zones": 2,
    },
    "Abu Dhabi": {
        "track": "Abu Dhabi",
        "fastf1_event": "Abu Dhabi",
        "openf1_query": "Yas Marina",
        "event_name": "Abu Dhabi Grand Prix",
        "circuit_full": "Yas Marina Circuit",
        "length_km": 5.281,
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


def _tv_denoise_1d(signal: np.ndarray, weight: float) -> np.ndarray:
    """Exact O(N) 1D Total Variation denoiser (Condat 2013 direct taut-string solver).

    Solves: ``argmin_x 0.5 * sum((x - y)^2) + weight * sum(|x[i+1] - x[i]|)``.
    Zero external dependencies (pure NumPy) with exact piecewise-constant jump preservation.
    """
    y_arr = np.asarray(signal, dtype=np.float64)
    n = y_arr.size
    if n <= 1 or weight <= 0.0:
        return y_arr.copy()

    x = np.empty(n, dtype=np.float64)
    k = 0
    k0 = 0
    kminus = 0
    kplus = 0
    vmin = y_arr[0] - weight
    vmax = y_arr[0] + weight
    umin = weight
    umax = -weight
    twolam = 2.0 * weight

    while True:
        if k == n - 1:
            x[n - 1] = vmin + umin
            break

        if y_arr[k + 1] + umin < vmin - weight:
            x[k0 : kminus + 1] = vmin
            k = k0 = kminus = kplus = kminus + 1
            vmin = y_arr[k]
            vmax = y_arr[k] + twolam
            umin = weight
            umax = -weight
        elif y_arr[k + 1] + umax > vmax + weight:
            x[k0 : kplus + 1] = vmax
            k = k0 = kminus = kplus = kplus + 1
            vmin = y_arr[k] - twolam
            vmax = y_arr[k]
            umin = weight
            umax = -weight
        else:
            k += 1
            umin += y_arr[k] - vmin
            umax += y_arr[k] - vmax
            if umin >= weight:
                vmin += (umin - weight) / (k - k0 + 1)
                umin = weight
                kminus = k
            if umax <= -weight:
                vmax += (umax + weight) / (k - k0 + 1)
                umax = -weight
                kplus = k
            if k < n - 1:
                continue
            if umin < 0.0:
                x[k0 : kminus + 1] = vmin
                k = k0 = kminus = kplus = kminus + 1
                vmin = y_arr[k]
                vmax = y_arr[k] + twolam
                umin = weight
                umax = -weight
            elif umax > 0.0:
                x[k0 : kplus + 1] = vmax
                k = k0 = kminus = kplus = kplus + 1
                vmin = y_arr[k] - twolam
                vmax = y_arr[k]
                umin = weight
                umax = -weight
            else:
                x[k0:n] = vmin + umin / (k - k0 + 1)
                break
    return x


def _apply_sparse_threshold(
    signal: np.ndarray,
    lam_l1: float,
    *,
    threshold_mode: Literal["firm", "soft"] = "firm",
    gamma: float = 2.5,
) -> np.ndarray:
    """Apply Firm/SCAD (unbiased high-amplitude peaks) or Soft L1 thresholding."""
    arr = np.asarray(signal, dtype=np.float64)
    if lam_l1 <= 0.0:
        return arr.copy()
    abs_u = np.abs(arr)
    sgn = np.sign(arr)
    if threshold_mode == "soft":
        return sgn * np.maximum(abs_u - lam_l1, 0.0)
    if threshold_mode != "firm":
        raise ValueError(f"Unsupported threshold_mode={threshold_mode!r}; expected 'firm' or 'soft'")
    if gamma <= 1.0:
        raise ValueError(f"Firm/SCAD gamma must be > 1.0, got {gamma}")

    out = np.zeros_like(arr, dtype=np.float64)
    mid = (abs_u > lam_l1) & (abs_u < gamma * lam_l1)
    high = abs_u >= gamma * lam_l1
    out[mid] = sgn[mid] * (gamma * (abs_u[mid] - lam_l1) / (gamma - 1.0))
    out[high] = arr[high]
    return out


def _clean_spatial_gps_samples(
    t_pos: np.ndarray,
    x_m: np.ndarray,
    y_m: np.ndarray,
    t_spd: np.ndarray,
    v_mps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deduplicate stalled GPS coordinates and drop backward-regressed OpenF1 packets."""
    if len(t_pos) < 2:
        return t_pos, x_m, y_m
    v_at_p = np.interp(t_pos, t_spd, v_mps) if len(t_spd) >= 2 else np.zeros_like(t_pos)
    kept = [0]
    for i in range(1, len(t_pos)):
        i_prev = kept[-1]
        dx = float(x_m[i] - x_m[i_prev])
        dy = float(y_m[i] - y_m[i_prev])
        ds = math.hypot(dx, dy)
        dt = float(t_pos[i] - t_pos[i_prev])
        # Guard against frozen-packet kinks when moving at speed while preserving slow hairpins
        min_ds = max(1e-3, 0.25 * float(v_at_p[i]) * dt) if (v_at_p[i] > 15.0 and dt > 0.0) else 1e-3
        if ds <= min_ds:
            continue
        if len(kept) >= 2:
            i_prev2 = kept[-2]
            vx0 = float(x_m[i_prev] - x_m[i_prev2])
            vy0 = float(y_m[i_prev] - y_m[i_prev2])
            n0 = math.hypot(vx0, vy0)
            if n0 > 1e-6 and (dx * vx0 + dy * vy0) / (ds * n0) < 0.0:
                continue
        kept.append(i)
    idx = np.asarray(kept, dtype=int)
    return t_pos[idx], x_m[idx], y_m[idx]


def _estimate_coord_noise_var(s_raw: np.ndarray, x_m: np.ndarray, y_m: np.ndarray) -> float:
    """Estimate coordinate noise variance (m^2) via 3rd finite differences."""
    if len(s_raw) < 10:
        return 0.25
    d3x = np.diff(x_m, n=3)
    d3y = np.diff(y_m, n=3)
    sx = float(np.median(np.abs(d3x)) / 0.6745 / math.sqrt(20.0))
    sy = float(np.median(np.abs(d3y)) / 0.6745 / math.sqrt(20.0))
    return 0.5 * (sx * sx + sy * sy)


def estimate_gforces_spatial_tv(
    t_grid: np.ndarray,
    t_pos: np.ndarray,
    x_pos: np.ndarray,
    y_pos: np.ndarray,
    t_spd: np.ndarray,
    speed_kmh: np.ndarray,
    *,
    t_dist: np.ndarray | None = None,
    distance_m: np.ndarray | None = None,
    lam_tv_lat: float = 0.32,
    lam_tv_long: float = 0.32,
    lam_l1_lat: float = 0.22,
    lam_l1_long: float = 0.08,
    gamma: float = 2.5,
    threshold_mode: Literal["firm", "soft"] = "firm",
    spline_s_pos_factor: float = 0.25,
    spline_s_spd_factor: float = 0.05,
    g_clip: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-stage spatial quartic spline (k=4) + 1D TV + Firm/SCAD L1 G-force estimator.

    Stage 1A: Calibrates GPS coordinates to true meters, removes stalled/reversed samples,
    fits quartic (k=4) spatial smoothing splines x(s), y(s) on raw GPS arc-length s_raw,
    and evaluates signed curvature kappa = (x'y'' - y'x'') / (x'^2 + y'^2)^1.5.
    Stage 1B: Fits cubic (k=3) smoothing spline v(t) on raw speed timestamps -> v'(t) / g.
    Stage 2: Independently denoises signed G_lat and G_long via exact 1D Total Variation
    and sparse Firm/SCAD (or Soft) L1 thresholding.
    Stage 3: Clamps outliers to [-g_clip, g_clip] and computes G_res = hypot(ax_g, ay_g).
    """
    t_g = np.asarray(t_grid, dtype=np.float64)

    # Stage 1B: Cubic smoothing spline on raw speed timestamps
    t_s_in = np.asarray(t_spd, dtype=np.float64)
    v_s_in = np.asarray(speed_kmh, dtype=np.float64) / 3.6
    ok_v = np.isfinite(t_s_in) & np.isfinite(v_s_in)
    t_s, v_s = t_s_in[ok_v], v_s_in[ok_v]
    if len(t_s) >= 2:
        ord_v = np.argsort(t_s)
        t_s, v_s = t_s[ord_v], v_s[ord_v]
        keep_v = np.concatenate([[True], np.diff(t_s) > 1e-4])
        t_s, v_s = t_s[keep_v], v_s[keep_v]

    if len(t_s) >= 2:
        n_v = len(t_s)
        k_v = 3 if n_v >= 4 else max(1, n_v - 1)
        spl_v = UnivariateSpline(t_s, v_s, k=k_v, s=spline_s_spd_factor * n_v)
        t_v_eval = np.clip(t_g, float(t_s[0]), float(t_s[-1]))
        v_mps_grid = np.clip(spl_v(t_v_eval), 0.0, None)
        g_long_raw = spl_v.derivative(1)(t_v_eval) / G_ACCEL
        # Guard against FITPACK cubic knot-clustering spikes or telemetry repair seams
        if k_v == 3 and n_v >= 15 and (float(np.max(g_long_raw)) > 3.0 or float(np.min(g_long_raw)) < -7.2):
            spl_v_s = make_smoothing_spline(t_s, v_s, lam=0.002)
            v_mps_s = np.clip(spl_v_s(t_v_eval), 0.0, None)
            g_long_s = spl_v_s.derivative(1)(t_v_eval) / G_ACCEL
            if float(np.max(np.abs(g_long_s))) < float(np.max(np.abs(g_long_raw))):
                v_mps_grid = v_mps_s
                g_long_raw = g_long_s
    else:
        v_mps_grid = np.zeros_like(t_g)
        g_long_raw = np.zeros_like(t_g)

    # Stage 1A: Spatial quartic smoothing spline on raw GPS samples in true meters
    t_p_in = np.asarray(t_pos, dtype=np.float64)
    x_p_in = np.asarray(x_pos, dtype=np.float64)
    y_p_in = np.asarray(y_pos, dtype=np.float64)
    ok_p = np.isfinite(t_p_in) & np.isfinite(x_p_in) & np.isfinite(y_p_in)
    t_p, x_p, y_p = t_p_in[ok_p], x_p_in[ok_p], y_p_in[ok_p]
    if len(t_p) >= 2:
        ord_p = np.argsort(t_p)
        t_p, x_p, y_p = t_p[ord_p], x_p[ord_p], y_p[ord_p]
        keep_p = np.concatenate([[True], np.diff(t_p) > 1e-4])
        t_p, x_p, y_p = t_p[keep_p], x_p[keep_p], y_p[keep_p]

    if len(t_p) >= 4:
        s_p_raw = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x_p), np.diff(y_p)))])
        if t_dist is not None and distance_m is not None and len(t_dist) >= 2:
            t_ref = np.asarray(t_dist, dtype=np.float64)
            d_ref = np.asarray(distance_m, dtype=np.float64)
            t_lo = max(float(t_p[0]), float(t_ref[0]))
            t_hi = min(float(t_p[-1]), float(t_ref[-1]))
            if t_hi > t_lo + 0.1:
                l_raw = float(np.interp(t_hi, t_p, s_p_raw) - np.interp(t_lo, t_p, s_p_raw))
                l_ref = float(np.interp(t_hi, t_ref, d_ref) - np.interp(t_lo, t_ref, d_ref))
            else:
                l_raw = float(s_p_raw[-1])
                l_ref = float(d_ref[-1] - d_ref[0])
        elif len(t_s) >= 2:
            t_lo = max(float(t_p[0]), float(t_s[0]))
            t_hi = min(float(t_p[-1]), float(t_s[-1]))
            if t_hi > t_lo + 0.1:
                mask_p = (t_p >= t_lo) & (t_p <= t_hi)
                t_seg = np.unique(np.concatenate([[t_lo], t_p[mask_p], [t_hi]]))
                l_raw = float(np.interp(t_hi, t_p, s_p_raw) - np.interp(t_lo, t_p, s_p_raw))
                l_ref = float(np.trapezoid(np.interp(t_seg, t_s, v_s), t_seg))
            else:
                l_raw = float(s_p_raw[-1])
                l_ref = float(np.trapezoid(v_s, t_s))
        else:
            l_raw, l_ref = 0.0, 0.0

        xy_scale = (l_ref / l_raw) if (l_ref > 1.0 and l_raw > 1e-6) else 1.0
        x_m = x_p * xy_scale
        y_m = y_p * xy_scale

        t_p, x_m, y_m = _clean_spatial_gps_samples(t_p, x_m, y_m, t_s, v_s)
        ds_m = np.hypot(np.diff(x_m), np.diff(y_m))
        s_raw = np.concatenate([[0.0], np.cumsum(ds_m)]) if len(x_m) >= 2 else np.array([0.0])

        n_pos = len(s_raw)
        if n_pos >= 4 and s_raw[-1] > 1.0:
            k_pos = 4 if n_pos >= 6 else 3
            noise_var = _estimate_coord_noise_var(s_raw, x_m, y_m)
            s_val = (1e-6 * n_pos) if noise_var < 1e-3 else (spline_s_pos_factor * n_pos)
            spl_x = UnivariateSpline(s_raw, x_m, k=k_pos, s=s_val)
            spl_y = UnivariateSpline(s_raw, y_m, k=k_pos, s=s_val)

            t_p_eval = np.clip(t_g, float(t_p[0]), float(t_p[-1]))
            s_grid = np.clip(PchipInterpolator(t_p, s_raw)(t_p_eval), float(s_raw[0]), float(s_raw[-1]))
            dx = spl_x.derivative(1)(s_grid)
            dy = spl_y.derivative(1)(s_grid)
            ddx = spl_x.derivative(2)(s_grid)
            ddy = spl_y.derivative(2)(s_grid)
            kappa = (dx * ddy - dy * ddx) / np.maximum((dx * dx + dy * dy) ** 1.5, 1e-9)
            g_lat_raw = -(v_mps_grid**2 * kappa) / G_ACCEL

            # Guard against FITPACK greedy knot-clustering curvature spikes on noisy OpenF1 GPS
            if k_pos == 4 and n_pos >= 15 and float(np.max(np.abs(g_lat_raw))) > 7.8:
                spl_x_s = make_smoothing_spline(s_raw, x_m, lam=14000.0)
                spl_y_s = make_smoothing_spline(s_raw, y_m, lam=14000.0)
                dx_s = spl_x_s.derivative(1)(s_grid)
                dy_s = spl_y_s.derivative(1)(s_grid)
                ddx_s = spl_x_s.derivative(2)(s_grid)
                ddy_s = spl_y_s.derivative(2)(s_grid)
                kap_s = (dx_s * ddy_s - dy_s * ddx_s) / np.maximum((dx_s * dx_s + dy_s * dy_s) ** 1.5, 1e-9)
                g_lat_s = -(v_mps_grid**2 * kap_s) / G_ACCEL
                if float(np.max(np.abs(g_lat_s))) < float(np.max(np.abs(g_lat_raw))):
                    g_lat_raw = g_lat_s
        else:
            g_lat_raw = np.zeros_like(t_g)
    else:
        g_lat_raw = np.zeros_like(t_g)

    # Stage 2: Independent 1D Total Variation + configurable Firm/SCAD or Soft L1
    g_lat_tv = _tv_denoise_1d(g_lat_raw, lam_tv_lat)
    g_long_tv = _tv_denoise_1d(g_long_raw, lam_tv_long)
    ay_clean = _apply_sparse_threshold(g_lat_tv, lam_l1_lat, threshold_mode=threshold_mode, gamma=gamma)
    ax_clean = _apply_sparse_threshold(g_long_tv, lam_l1_long, threshold_mode=threshold_mode, gamma=gamma)

    # Stage 3: Outlier safety clamp and exact Euclidean resultant vector
    ax_g = np.clip(np.nan_to_num(ax_clean, nan=0.0), -g_clip, g_clip)
    ay_g = np.clip(np.nan_to_num(ay_clean, nan=0.0), -g_clip, g_clip)
    g_mag_g = np.hypot(ax_g, ay_g)
    return ax_g, ay_g, g_mag_g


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
    d_g = np.interp(t_grid, t_arr, d_arr)
    thr_g = np.interp(t_grid, t_arr, thr_arr)
    brk_g = (np.interp(t_grid, t_arr, brk_arr.astype(float)) >= 0.5).astype(int)
    drs_g = (np.interp(t_grid, t_arr, drs_arr.astype(float)) >= 0.5).astype(int)
    rpm_raw_g = np.interp(t_grid, t_arr, rpm_raw)

    # Extract true raw (un-interpolated) GPS and Speed streams when available
    if "Source" in tel.columns:
        pos_rows = tel[tel["Source"] == "pos"]
        car_rows = tel[tel["Source"] == "car"]
        if len(pos_rows) >= 10:
            t_pos_raw = pos_rows["t_sec"].to_numpy(dtype=float)
            x_pos_raw = pos_rows["X"].to_numpy(dtype=float)
            y_pos_raw = pos_rows["Y"].to_numpy(dtype=float)
        else:
            t_pos_raw, x_pos_raw, y_pos_raw = t_arr, xs, ys
        if len(car_rows) >= 10:
            t_spd_raw = car_rows["t_sec"].to_numpy(dtype=float)
            spd_raw_src = car_rows["Speed"].to_numpy(dtype=float)
        else:
            t_spd_raw, spd_raw_src = t_arr, spd_arr
    elif isinstance(tel_df.attrs.get("raw_pos"), tuple) and len(tel_df.attrs["raw_pos"]) == 3:
        t_pos_raw, x_pos_raw, y_pos_raw = tel_df.attrs["raw_pos"]
        t_spd_raw, spd_raw_src = t_arr, spd_arr
    else:
        t_pos_raw, x_pos_raw, y_pos_raw = t_arr, xs, ys
        t_spd_raw, spd_raw_src = t_arr, spd_arr

    # Two-Stage Spatial Quartic Spline (k=4) + 1D TV + Firm/SCAD L1 G-Force Pipeline
    ax_g, ay_g, g_mag_g = estimate_gforces_spatial_tv(
        t_grid=t_grid,
        t_pos=t_pos_raw,
        x_pos=x_pos_raw,
        y_pos=y_pos_raw,
        t_spd=t_spd_raw,
        speed_kmh=spd_raw_src,
        t_dist=t_arr,
        distance_m=d_arr,
    )
    g_deg_g = (np.degrees(np.arctan2(ay_g, ax_g)) + 360.0) % 360.0

    # Smooth track coordinates on 25 Hz grid for SVG rendering & sector crossing markers
    pos_mask = np.concatenate([[True], (np.diff(xs) != 0) | (np.diff(ys) != 0)]) & np.concatenate(
        [[True], np.diff(t_arr) > 1e-4]
    )
    if int(pos_mask.sum()) >= 10:
        t_pos_svg = t_arr[pos_mask]
        t_spline = np.clip(t_grid, float(t_pos_svg[0]), float(t_pos_svg[-1]))
        x_g = CubicSpline(t_pos_svg, xs[pos_mask])(t_spline)
        y_g = CubicSpline(t_pos_svg, ys[pos_mask])(t_spline)
    else:
        x_g = np.interp(t_grid, t_arr, xs)
        y_g = np.interp(t_grid, t_arr, ys)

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

    track_slug = track_key.lower().replace(" ", "_")
    lap_id = f"{year}_{track_slug}_{session_code}_{drv_code}_{compound}"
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

    out_df = pd.DataFrame(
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
    if len(t_loc) >= 4:
        pad_mask = (t_loc >= -0.5) & (t_loc <= lap_time_s + 0.5)
        if int(pad_mask.sum()) >= 4:
            out_df.attrs["raw_pos"] = (
                t_loc[pad_mask].copy(),
                x_loc[pad_mask].copy(),
                y_loc[pad_mask].copy(),
            )
        else:
            out_df.attrs["raw_pos"] = (t_loc.copy(), x_loc.copy(), y_loc.copy())
    return out_df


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

    track_slug = track_key.lower().replace(" ", "_")
    lap_id = f"{year}_{track_slug}_{session_code}_{drv_code}_{compound}"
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

    # 1. Local Cached 2022 FastF1 Sessions (uniform Top-10 Qualifying P1-P10 across all 22 circuits)
    fastf1_plan: list[tuple[int, str, str, int, bool]] = [
        # (year, track_key, session_code, top_n_drivers, include_multi_compound)
        (2022, "Bahrain", "Q", 10, False),
        (2022, "Jeddah", "Q", 10, False),
        (2022, "Melbourne", "Q", 10, False),
        (2022, "Imola", "Q", 10, False),
        (2022, "Miami", "Q", 10, False),
        (2022, "Barcelona", "Q", 10, False),
        (2022, "Monaco", "Q", 10, False),
        (2022, "Baku", "Q", 10, False),
        (2022, "Montreal", "Q", 10, False),
        (2022, "Silverstone", "Q", 10, False),
        (2022, "Austria", "Q", 10, False),
        (2022, "Paul Ricard", "Q", 10, False),
        (2022, "Budapest", "Q", 10, False),
        (2022, "Spa", "Q", 10, False),
        (2022, "Zandvoort", "Q", 10, False),
        (2022, "Monza", "Q", 10, False),
        (2022, "Singapore", "Q", 10, False),
        (2022, "Suzuka", "Q", 10, False),
        (2022, "Austin", "Q", 10, False),
        (2022, "Mexico City", "Q", 10, False),
        (2022, "Interlagos", "Q", 10, False),
        (2022, "Abu Dhabi", "Q", 10, False),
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
        valid_drivers = set(best_per_drv["Driver"].astype(str))
        top_drivers: list[str] = []
        if sess_code == "Q" and getattr(sess, "results", None) is not None and len(sess.results) > 0:
            res_df = sess.results.copy()
            if "Position" in res_df.columns and "Abbreviation" in res_df.columns:
                res_df["PosNum"] = pd.to_numeric(res_df["Position"], errors="coerce")
                res_df = res_df.dropna(subset=["PosNum", "Abbreviation"]).sort_values("PosNum")
                for drv_abbr in res_df["Abbreviation"].astype(str):
                    if drv_abbr in valid_drivers and drv_abbr not in top_drivers:
                        top_drivers.append(drv_abbr)
                        if len(top_drivers) >= top_n:
                            break
        if len(top_drivers) < top_n:
            for drv_abbr in best_per_drv["Driver"].astype(str):
                if drv_abbr not in top_drivers:
                    top_drivers.append(drv_abbr)
                    if len(top_drivers) >= top_n:
                        break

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
            (2023, "Bahrain", "Q", 10),
            (2023, "Monaco", "Q", 10),
            (2023, "Silverstone", "Q", 10),
            (2023, "Austria", "Q", 10),
            (2023, "Monza", "Q", 10),
            (2024, "Bahrain", "Q", 10),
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
