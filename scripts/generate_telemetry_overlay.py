"""Generate Leclerc 2022 Bahrain Pole Lap Telemetry Theatre with Web Audio F1 V6-Hybrid Synth & Local Video Sync."""

from __future__ import annotations

import base64
import json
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
from f1_predictor.features.corners import classify_corner_speed, compute_corner_bounds

G_ACCEL = 9.80665
DEFAULT_YOUTUBE_ID = "jSIAT0UYotQ"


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


def build_overlay_html(
    year: int = 2022,
    event: str = "Bahrain",
    session_code: str = "Q",
    driver: str = "LEC",
    youtube_id: str = DEFAULT_YOUTUBE_ID,
    output_path: Path | None = None,
) -> Path:
    loader = FastF1Loader(PATHS.cache_dir)
    info = loader.get_weekend_info(year, event)
    sess = loader.load_session(year, event, session_code, telemetry=True)
    corners_df, track_len = loader.extract_circuit_corners(sess)

    lap = sess.laps.pick_drivers(driver).pick_fastest()
    drv_code = str(lap["Driver"])
    team_name = str(lap.get("Team", ""))
    lap_time_s = float(pd.to_timedelta(lap["LapTime"]).total_seconds())
    compound = str(lap.get("Compound", "SOFT"))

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
    tel = tel.dropna(subset=["Distance", "Speed", "t_sec", "X", "Y"]).reset_index(drop=True)

    # Normalize track XY into large 920 x 490 stage SVG box preserving aspect ratio
    xs = tel["X"].to_numpy(dtype=float)
    ys = tel["Y"].to_numpy(dtype=float)
    c_xs = corners_df["X"].dropna().to_numpy(dtype=float) if "X" in corners_df.columns else xs
    c_ys = corners_df["Y"].dropna().to_numpy(dtype=float) if "Y" in corners_df.columns else ys
    min_x, max_x = float(min(xs.min(), c_xs.min())), float(max(xs.max(), c_xs.max()))
    min_y, max_y = float(min(ys.min(), c_ys.min())), float(max(ys.max(), c_ys.max()))
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)
    pad = 44.0
    mw, mh = 920.0, 490.0
    scale = min((mw - 2 * pad) / span_x, (mh - 2 * pad) / span_y)
    off_x = pad + ((mw - 2 * pad) - span_x * scale) / 2.0
    off_y = pad + ((mh - 2 * pad) - span_y * scale) / 2.0

    def to_svg(xv: float, yv: float) -> tuple[float, float]:
        sx = off_x + (xv - min_x) * scale
        sy = mh - (off_y + (yv - min_y) * scale)
        return round(sx, 1), round(sy, 1)

    v_mps = tel["Speed"].to_numpy(dtype=float) / 3.6
    t_arr = tel["t_sec"].to_numpy(dtype=float)
    d_arr = tel["Distance"].to_numpy(dtype=float)
    thr_arr = tel["Throttle"].to_numpy(dtype=float)
    brk_arr = tel["BrakeNum"].to_numpy(dtype=int)
    drs_arr = tel["DRSNum"].to_numpy(dtype=int)

    dt_grad = np.gradient(t_arr)
    dt_grad = np.where(np.abs(dt_grad) < 1e-3, np.nan, dt_grad)
    ax_raw_g = np.gradient(v_mps) / dt_grad / G_ACCEL
    ax_raw_g = np.clip(np.nan_to_num(ax_raw_g, nan=0.0), -6.5, 2.8)
    kernel = np.ones(7) / 7.0
    ax_smooth_g = np.convolve(ax_raw_g, kernel, mode="same")

    # =========================================================================
    # DE-ALIAS 3.7 Hz GEAR STREAM INTO SMOOTH 25 Hz SEQUENTIAL GEAR SEQUENCE
    # + DERIVE TRUE 2-D LATERAL G-FORCE (a_y = -v * d(psi)/dt / g) ON 25 Hz GRID
    # =========================================================================
    dt_grid = 0.04  # 25 Hz uniform timeline
    t_grid = np.arange(0.0, float(t_arr[-1]), dt_grid)
    if t_grid[-1] < float(t_arr[-1]) - 0.01:
        t_grid = np.append(t_grid, float(t_arr[-1]))

    spd_g = np.interp(t_grid, t_arr, tel["Speed"].to_numpy(dtype=float))
    v_mps_g = spd_g / 3.6
    d_g = np.interp(t_grid, t_arr, d_arr)
    thr_g = np.interp(t_grid, t_arr, thr_arr)
    brk_g = (np.interp(t_grid, t_arr, brk_arr.astype(float)) >= 0.5).astype(int)
    drs_g = (np.interp(t_grid, t_arr, drs_arr.astype(float)) >= 0.5).astype(int)
    ax_g = np.interp(t_grid, t_arr, ax_smooth_g)
    rpm_raw_g = np.interp(t_grid, t_arr, tel["RPM"].to_numpy(dtype=float))

    # Scale-invariant lateral acceleration from unique GPS/position fixes via CubicSpline + Gaussian smoothing
    # Sign convention (vehicle body frame): +a_y = right-hand turn (R), -a_y = left-hand turn (L)
    pos_mask = np.concatenate([[True], (np.diff(xs) != 0) | (np.diff(ys) != 0)]) & np.concatenate(
        [[True], np.diff(t_arr) > 1e-4]
    )
    if int(pos_mask.sum()) >= 10:
        x_g = CubicSpline(t_arr[pos_mask], xs[pos_mask])(t_grid)
        y_g = CubicSpline(t_arr[pos_mask], ys[pos_mask])(t_grid)
        xs_s = gaussian_filter1d(x_g, sigma=6.0)
        ys_s = gaussian_filter1d(y_g, sigma=6.0)
        dx_dt = np.gradient(xs_s, t_grid)
        dy_dt = np.gradient(ys_s, t_grid)
        psi_unwrapped = np.unwrap(np.arctan2(dy_dt, dx_dt))
        dpsi_dt = gaussian_filter1d(np.gradient(psi_unwrapped, t_grid), sigma=3.6)
        ay_g = np.clip(-(v_mps_g * dpsi_dt) / G_ACCEL, -6.0, 6.0)
    else:
        x_g = np.interp(t_grid, t_arr, xs)
        y_g = np.interp(t_grid, t_arr, ys)
        ay_g = np.zeros_like(t_grid)

    g_mag_g = np.hypot(ax_g, ay_g)
    # 360° vector bearing: 0° = Pure Accel (+ax), 90° = Pure Right (+ay), 180° = Pure Brake (-ax), 270° = Pure Left (-ay)
    g_deg_g = (np.degrees(np.arctan2(ay_g, ax_g)) + 360.0) % 360.0

    drv_tel = {drv_code: [tel[["Distance", "Speed", "Throttle", "Brake"]]]}
    bounded = compute_corner_bounds(corners_df, drv_tel, track_len)

    corners_list = []
    for _, crow in bounded.iterrows():
        cid = str(crow["CornerId"])
        ent_m = float(crow["entry_distance_m"])
        ext_m = float(crow["exit_distance_m"])
        in_zone = (d_arr >= ent_m) & (d_arr <= ext_m)
        if not np.any(in_zone):
            continue
        z_idx = np.where(in_zone)[0]
        min_idx = int(z_idx[int(np.argmin(tel["Speed"].to_numpy()[z_idx]))])
        d_min = float(d_arr[min_idx])
        t_min = float(t_arr[min_idx])
        v_min_kmh = float(tel["Speed"].iloc[min_idx])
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
        v_ent_kmh = float(tel["Speed"].iloc[trig_i])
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
            v_ex_kmh = float(tel["Speed"].iloc[end_i])
            dd_ex = d_ex - d_min
            a_exit_g = (
                (((v_ex_kmh / 3.6) ** 2 - v_min_mps**2) / (2.0 * dd_ex) / G_ACCEL)
                if dd_ex >= 15.0 and v_ex_kmh > v_min_kmh + 10.0
                else None
            )
        else:
            t_ex = float(t_arr[z_idx[-1]])
            a_exit_g = None

        # Peak signed lateral G inside corner zone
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
            else to_svg(float(tel["X"].iloc[min_idx]), float(tel["Y"].iloc[min_idx]))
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
                "isHeavyBraking": bool(trigger == "Brake ON" and (v_ent_kmh - v_min_kmh) >= 80.0),
            }
        )

    # Calibrate real Ferrari 066/7 gear ratios (RPM per km/h) from Leclerc's pole lap
    valid_gr = tel[(tel["Speed"] > 30) & (tel["nGear"] > 0) & (tel["RPM"] > 3000)].copy()
    valid_gr["ratio"] = valid_gr["RPM"] / valid_gr["Speed"]
    gear_ratios: dict[int, float] = {}
    for g_val, grp in valid_gr.groupby("nGear"):
        gear_ratios[int(g_val)] = round(float(grp["ratio"].median()), 3)
    if 1 not in gear_ratios:
        gear_ratios[1] = round(gear_ratios.get(2, 87.8) * 1.24, 3)

    # Nearest-previous raw gear as initial baseline
    raw_idx = np.clip(np.searchsorted(t_arr, t_grid, side="right") - 1, 0, len(t_arr) - 1)
    gear_g = tel["nGear"].to_numpy(dtype=int)[raw_idx].copy()

    # Identify every braking downshift cascade (where gear drops >= 2 gears inside a braking/decel window)
    # and reconstruct every single sequential gear click (e.g. 8->7->6->5->4->3->2) smoothly!
    i = 1
    while i < len(gear_g):
        if gear_g[i] < gear_g[i - 1]:
            # Found start of a downshift sequence: walk back slightly to brake-on / decel start,
            # and walk forward while gear keeps dropping or braking continues to find the lowest gear reached.
            g_start = int(gear_g[i - 1])
            j = i
            g_min = int(gear_g[i])
            t_min_reached = j
            while j < len(gear_g) - 1 and (t_grid[j] - t_grid[i]) < 3.0:
                if gear_g[j + 1] < g_min:
                    g_min = int(gear_g[j + 1])
                    t_min_reached = j + 1
                elif gear_g[j + 1] > g_min:
                    # Started upshifting again -> end of braking cascade
                    break
                j += 1

            n_drops = g_start - g_min
            if n_drops >= 2:
                # Find true start of braking zone (just before first drop, when Brake turned ON or speed dropped)
                k_start = i - 1
                while k_start > 0 and (t_grid[i - 1] - t_grid[k_start]) < 1.1:
                    if brk_g[k_start] == 0 and brk_g[k_start + 1] == 1:
                        break
                    k_start -= 1
                # Shift window: starts ~0.22s after braking onset (first click off top speed) through t_min_reached
                win_start = min(i, k_start + 5)
                win_end = max(t_min_reached, win_start + n_drops * 4)
                win_end = min(win_end, len(gear_g) - 1)

                # Compute natural Speed-crossed timestamps for each sequential gear g = g_start-1 down to g_min
                # Target downshift engage RPM ~ 10,650 rpm (Ferrari 066/7 rhythmic braking cadence)
                target_engage_rpm = 10650.0
                shift_indices: list[int] = []
                for step_k, g_target in enumerate(range(g_start - 1, g_min - 1, -1)):
                    v_thresh = target_engage_rpm / gear_ratios.get(g_target, 55.0)
                    seg_spd = spd_g[win_start : win_end + 1]
                    below = np.where(seg_spd <= v_thresh)[0]
                    if len(below) > 0:
                        cand = win_start + int(below[0])
                    else:
                        # Linearly space fallback inside the braking window
                        frac = (step_k + 1) / (n_drops + 0.3)
                        cand = int(round(win_start + frac * (win_end - win_start)))
                    shift_indices.append(cand)

                # Blend speed-based shift points with rhythmic cadence (~70% physics speed threshold, 30% even cadence)
                # and enforce clean minimum spacing (>= 0.16s = 4 steps @ 25 Hz) so clicks are silky & rhythmic!
                t_first = shift_indices[0]
                t_last = max(shift_indices[-1], t_first + n_drops * 4)
                t_last = min(t_last, win_end)
                even_pts = np.linspace(t_first, t_last, n_drops)
                blended = [int(round(0.65 * s_i + 0.35 * e_i)) for s_i, e_i in zip(shift_indices, even_pts)]
                for idx_s in range(1, len(blended)):
                    if blended[idx_s] < blended[idx_s - 1] + 4:  # >= 160ms minimum cadence
                        blended[idx_s] = blended[idx_s - 1] + 4
                blended = [min(b, len(gear_g) - 1) for b in blended]

                # Apply clean sequential gear steps across [win_start .. win_end]
                gear_g[win_start : blended[0]] = g_start
                for idx_s, g_target in enumerate(range(g_start - 1, g_min - 1, -1)):
                    s_lo = blended[idx_s]
                    s_hi = blended[idx_s + 1] if idx_s + 1 < len(blended) else (win_end + 1)
                    if s_lo < s_hi:
                        gear_g[s_lo:s_hi] = g_target
                i = win_end + 1
                continue
        i += 1

    # Also enforce sequential single-gear upshifts (no skipped gears on acceleration)
    samples = []
    for k in range(len(t_grid)):
        sx, sy = to_svg(float(x_g[k]), float(y_g[k]))
        g_cur = int(gear_g[k])
        spd_cur = float(spd_g[k])
        ratio = gear_ratios.get(g_cur)
        if ratio and spd_cur > 35.0:
            # Physics-locked gear RPM: silky smooth within gear, instant step on every sequential click!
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

    mins = int(lap_time_s // 60)
    secs = lap_time_s - mins * 60
    lap_time_str = f"{mins}:{secs:06.3f}"

    # Print reconstructed T1 gear click timestamps for quick verification
    t1_shifts = [
        (samples[k]["t"], samples[k - 1]["gear"], samples[k]["gear"], samples[k]["spd"], samples[k]["rpm"])
        for k in range(1, len(samples))
        if 6.0 <= samples[k]["t"] <= 10.0 and samples[k]["gear"] != samples[k - 1]["gear"]
    ]
    print("Reconstructed T1 sequential gear clicks (t, g_prev->g_new, spd, rpm):", t1_shifts)

    # Extract official FIA Sector 1, 2, 3 times, session/personal best color status,
    # deltas relative to the current overall best lap (provisional pole) & driver's prior PB lap,
    # and exact track crossing geometry
    valid_sec_laps = sess.laps.dropna(subset=["LapTime", "Sector1Time", "Sector2Time", "Sector3Time"])
    prior_laps = valid_sec_laps[valid_sec_laps["Time"] < lap["Time"]] if len(valid_sec_laps) > 0 else valid_sec_laps
    if len(prior_laps) > 0:
        overall_best_lap = prior_laps.loc[prior_laps["LapTime"].idxmin()]
    elif len(valid_sec_laps) > 0:
        overall_best_lap = valid_sec_laps.loc[valid_sec_laps["LapTime"].idxmin()]
    else:
        overall_best_lap = lap

    prior_drv_laps = prior_laps.pick_drivers(drv_code) if len(prior_laps) > 0 else prior_laps
    if len(prior_drv_laps) > 0:
        pb_lap = prior_drv_laps.loc[prior_drv_laps["LapTime"].idxmin()]
    else:
        pb_lap = lap

    overall_best_driver = str(overall_best_lap.get("Driver", "BEST"))
    drv_sec_laps = valid_sec_laps.pick_drivers(drv_code) if len(valid_sec_laps) > 0 else valid_sec_laps
    centroid_x = float(np.mean([s["x"] for s in samples]))
    centroid_y = float(np.mean([s["y"] for s in samples]))

    sectors_list: list[dict[str, Any]] = []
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
        delta_ob = dur_s - ob_sec
        delta_pb = dur_s - pb_sec

        if dur_s <= sess_best + 1e-4:
            status = "purple"
        elif dur_s <= drv_best + 1e-4:
            status = "green"
        else:
            status = "yellow"

        # Compute exact crossing point + perpendicular FIA timing beam + outward badge offset on 920x490 SVG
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
        # Orient normal outward away from circuit centroid so badges sit cleanly outside the track
        if (nx * (sx0 - centroid_x) + ny * (sy0 - centroid_y)) < 0:
            nx, ny = -nx, -ny
        beam_half = 14.0
        lbl_dist = 34.0
        sectors_list.append(
            {
                "num": sec_num,
                "label": f"S{sec_num}",
                "tStart": round(t_start_s, 3),
                "tEnd": round(t_end_s, 3),
                "duration": round(dur_s, 3),
                "deltaOverallBest": round(delta_ob, 3),
                "deltaPersonalBest": round(delta_pb, 3),
                "overallBestDriver": overall_best_driver,
                "status": status,
                "x": sx0,
                "y": sy0,
                "bx1": round(sx0 - nx * beam_half, 1),
                "by1": round(sy0 - ny * beam_half, 1),
                "bx2": round(sx0 + nx * beam_half, 1),
                "by2": round(sy0 + ny * beam_half, 1),
                "lx": round(sx0 + nx * lbl_dist, 1),
                "ly": round(sy0 + ny * lbl_dist, 1),
            }
        )

    g_heatmap_uri = _build_g_heatmap_data_uri(ax_g, ay_g, g_limit=5.5, size=160)

    payload = {
        "meta": {
            "year": year,
            "eventName": info.event_name,
            "circuit": info.location,
            "session": session_code,
            "driver": drv_code,
            "team": team_name,
            "lapTime": lap_time_str,
            "lapDurationSec": round(lap_time_s, 3),
            "compound": compound,
            "trackLengthM": round(float(d_arr[-1]), 1),
            "youtubeId": youtube_id,
            "gearRatios": {str(k): v for k, v in gear_ratios.items()},
            "gHeatmapUri": g_heatmap_uri,
        },
        "samples": samples,
        "corners": corners_list,
        "sectors": sectors_list,
    }

    html = _render_theatre_html(payload)
    out = output_path or (PATHS.root / "artifacts" / "leclerc_bahrain_overlay.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")

    pub = PATHS.root / "web" / "public" / "leclerc_bahrain_overlay.html"
    pub.parent.mkdir(parents=True, exist_ok=True)
    pub.write_text(html, encoding="utf-8")
    print(f"Generated {out} & {pub} ({out.stat().st_size / 1024:.1f} KB, {len(samples)} samples, {len(corners_list)} corners)")
    return out


def _render_theatre_html(payload: dict[str, Any]) -> str:
    data_json = json.dumps(payload)
    meta = payload["meta"]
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
    @media (max-width: 1060px) {{
      .app-shell {{
        width: calc(100% - 16px);
        height: auto;
        min-height: 0;
        margin: 8px auto;
        border-radius: 16px;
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
    @media (max-width: 1060px) {{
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
    @media (max-width: 1060px) {{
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
      align-items: baseline;
      justify-content: space-between;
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
      align-items: baseline;
      gap: 8px;
    }}
    .g-mag-val {{
      font-size: 22px;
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
        <span class="brand-sub">FastF1 · Pole Lap Replay</span>
      </div>
      <div class="controls">
        <a class="btn" href="https://www.youtube.com/watch?v={meta['youtubeId']}" target="_blank" rel="noopener noreferrer" style="text-decoration:none">
          Watch on YouTube ↗
        </a>
        <a class="btn" href="http://127.0.0.1:5174/" style="text-decoration:none">← Main App</a>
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
                  <option value="{meta['eventName']}" selected>{meta['eventName'].replace('Grand Prix', 'GP')}</option>
                </select>
                <svg class="sel-chev" viewBox="0 0 12 12" fill="none"><path d="M3 4.5L6 7.5L9 4.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
              </span>
            </label>
            <label class="sel-field">
              <span class="sel-lbl">Session</span>
              <span class="sel-wrap">
                <select id="sel-session" aria-label="Session">
                  <option value="{meta['session']}" selected>Qualifying</option>
                </select>
                <svg class="sel-chev" viewBox="0 0 12 12" fill="none"><path d="M3 4.5L6 7.5L9 4.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
              </span>
            </label>
          </div>

          <div class="sel-row-driver">
            <label class="sel-field">
              <span class="sel-lbl">Driver</span>
              <span class="sel-wrap has-bar">
                <span class="sel-lead-bar"></span>
                <select id="sel-driver" aria-label="Driver">
                  <option value="{meta['driver']}" selected>{meta['driver']} · Charles Leclerc ({meta['team']})</option>
                </select>
                <svg class="sel-chev" viewBox="0 0 12 12" fill="none"><path d="M3 4.5L6 7.5L9 4.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
              </span>
            </label>
            <label class="sel-field">
              <span class="sel-lbl">Tyre</span>
              <span class="sel-wrap has-lead">
                <span class="sel-tyre-ring">{meta['compound'][:1]}</span>
                <select id="sel-tyre" aria-label="Tyre compound">
                  <option value="{meta['compound']}" selected>{meta['compound']}</option>
                </select>
                <svg class="sel-chev" viewBox="0 0 12 12" fill="none"><path d="M3 4.5L6 7.5L9 4.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
              </span>
            </label>
          </div>
        </div>

        <!-- Top Cluster: Shift LEDs + Circular Speed/RPM/Pedals Gauge + Bare 1-8 Gear Ladder -->
        <section class="cluster cluster-speed">
          <div class="leds" id="rpm-leds" aria-label="RPM shift lights"></div>

          <svg id="speed-gauge" class="gauge-svg" viewBox="0 0 348 214" role="img" aria-label="Speedometer, shift-coordinated RPM arc, circular throttle and brake arcs">
            <defs>
              <filter id="glowGreen" x="-25%" y="-25%" width="150%" height="150%">
                <feGaussianBlur stdDeviation="3.0" result="blur" />
                <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
              </filter>
              <filter id="glowRed" x="-25%" y="-25%" width="150%" height="150%">
                <feGaussianBlur stdDeviation="3.4" result="blur" />
                <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
              </filter>
            </defs>

            <!-- Outer RPM Arc (coordinated color to shift LEDs — clean dial, no ticks) -->
            <path id="gauge-rpm-bg" fill="none" stroke="#222229" stroke-width="14" stroke-linecap="round" />
            <path id="gauge-rpm-fill" fill="none" stroke="#30d158" stroke-width="14" stroke-linecap="round" />

            <!-- ONLY Throttle & Brake Indicators: Concentric Inner Circular Arcs -->
            <path id="gauge-thr-bg" fill="none" stroke="#1c241e" stroke-width="9" stroke-linecap="round" />
            <path id="gauge-thr-fill" fill="none" stroke="#30d158" stroke-width="9" stroke-linecap="round" filter="url(#glowGreen)" />

            <path id="gauge-brk-bg" fill="none" stroke="#281c1d" stroke-width="9" stroke-linecap="round" />
            <path id="gauge-brk-fill" fill="none" stroke="#ff453a" stroke-width="9" stroke-linecap="round" filter="url(#glowRed)" />

            <!-- Inner dial plate -->
            <circle cx="174" cy="136" r="76" fill="rgba(0,0,0,0.32)" stroke="rgba(255,255,255,0.06)" stroke-width="1" />

            <!-- Center Digital Speedometer, Shift-Coordinated RPM & Real DRS Pill -->
            <text id="hud-speed" x="174" y="130" text-anchor="middle" fill="#f5f5f7" font-size="54" font-weight="800" letter-spacing="-2.2" class="tabular">0</text>
            <text x="174" y="150" text-anchor="middle" fill="#8e8e93" font-size="10.5" font-weight="700" letter-spacing="2.4">KM/H</text>
            <text id="hud-rpm-txt" x="174" y="171" text-anchor="middle" fill="#30d158" font-size="12" font-weight="700" class="tabular">0 RPM</text>
            <rect id="hud-drs-bg" x="155" y="180" width="38" height="16" rx="8" fill="rgba(255,255,255,0.04)" stroke="rgba(255,255,255,0.12)" stroke-width="1" />
            <text id="hud-drs-txt" x="174" y="191.5" text-anchor="middle" fill="#636366" font-size="8.5" font-weight="800" letter-spacing="1.0">DRS</text>

            <!-- Integrated Circular Pedal Labels -->
            <text id="hud-thr-lbl" x="108" y="208" text-anchor="middle" fill="#30d158" font-size="10" font-weight="800" letter-spacing="0.8" class="tabular">THR 0%</text>
            <text id="hud-brk-lbl" x="240" y="208" text-anchor="middle" fill="#636366" font-size="10" font-weight="800" letter-spacing="0.8">BRK</text>
          </svg>

          <!-- Bare 1-8 Gear Ladder (No words) -->
          <div class="gear-ladder" id="gear-ladder" aria-label="Gear 1 through 8"></div>
        </section>

        <!-- Bottom Cluster: Maximized 2-D 360° Reaction G-Force Radar + Slim Axis-Aligned Marginal Bars -->
        <section class="cluster cluster-gforce">
          <div class="g-head">
            <span class="section-eyebrow">G-Force (Reaction)</span>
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
            <text x="21" y="19" text-anchor="end" fill="#636366" font-size="8" font-weight="700" class="tabular">5.5</text>
            <text x="21" y="137" text-anchor="end" fill="#f5f5f7" font-size="8.5" font-weight="800">0</text>
            <text x="21" y="256" text-anchor="end" fill="#636366" font-size="8" font-weight="700" class="tabular">5.5</text>

            <!-- MAXIMIZED HERO 360° RADAR CIRCLE (cx=204, cy=134, R=120 -> y=14..254, x=84..324) -->
            <circle cx="204" cy="134" r="120" fill="rgba(0,0,0,0.48)" stroke="rgba(255,255,255,0.16)" stroke-width="1.2" />
            <!-- Track 2-D G-Force Heat Signature (KDE residence-time heatmap) -->
            <image id="g-heatmap-img" x="84" y="14" width="240" height="240" clip-path="url(#radarClip)" opacity="0.84" preserveAspectRatio="none" />
            <circle cx="204" cy="134" r="87.3" fill="none" stroke="rgba(255,255,255,0.11)" stroke-width="1" stroke-dasharray="2 3" />
            <circle cx="204" cy="134" r="43.6" fill="none" stroke="rgba(255,255,255,0.11)" stroke-width="1" stroke-dasharray="2 3" />
            <line x1="84" y1="134" x2="324" y2="134" stroke="rgba(255,255,255,0.16)" stroke-width="1" />
            <line x1="204" y1="14" x2="204" y2="254" stroke="rgba(255,255,255,0.16)" stroke-width="1" />

            <!-- Ring scale hints -->
            <text x="208" y="95" fill="rgba(255,255,255,0.34)" font-size="8" font-weight="700">2g</text>
            <text x="208" y="52" fill="rgba(255,255,255,0.34)" font-size="8" font-weight="700">4g</text>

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
            <line id="g-vec-line" x1="204" y1="134" x2="204" y2="134" stroke="#f5f5f7" stroke-width="2.4" stroke-linecap="round" />
            <circle cx="204" cy="134" r="2.6" fill="rgba(245,245,247,0.78)" />
            <circle id="g-vec-glow" cx="204" cy="134" r="9.5" fill="#ffffff" opacity="0.28" filter="url(#glowGVec)" />
            <circle id="g-vec-dot" cx="204" cy="134" r="4.8" fill="#ffffff" stroke="#0d0d10" stroke-width="1.5" />

            <!-- SLIM AXIS-ALIGNED HORIZONTAL LATERAL BAR (bottom, x=84..324, 0g at exact x=204 aligned with radar) -->
            <rect x="84" y="271" width="240" height="6" rx="3" fill="rgba(0,0,0,0.55)" stroke="rgba(255,255,255,0.12)" stroke-width="0.9" />
            <rect id="g-horiz-neg" x="204" y="271" width="0" height="6" rx="2" fill="#d1d1d6" />
            <rect id="g-horiz-pos" x="204" y="271" width="0" height="6" rx="2" fill="#d1d1d6" />
            <line x1="204" y1="269" x2="204" y2="279" stroke="rgba(245,245,247,0.9)" stroke-width="1.5" />
            <text x="84" y="290" text-anchor="start" fill="#636366" font-size="8" font-weight="700" class="tabular">5.5 L</text>
            <text x="204" y="290" text-anchor="middle" fill="#f5f5f7" font-size="8.5" font-weight="800">0</text>
            <text x="324" y="290" text-anchor="end" fill="#636366" font-size="8" font-weight="700" class="tabular">5.5 R</text>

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
            <span class="stage-eyebrow">5.412 km · 15 Turns · 3 DRS Zones</span>
            <span class="stage-heading">Bahrain International Circuit</span>
          </div>

          <div id="map-tooltip" class="float-tip tabular"></div>

          <!-- ONE Unified Lap Clock + Distance + Sector Pebbles + Matching Delta Pebbles -->
          <div class="timing-cluster tabular" aria-label="Lap, distance, and FIA sector timing">
            <div class="lap-clock-box">
              <span class="lap-clock-now" id="lap-clock-now">0:00.00</span>
              <span class="lap-clock-ref">/ {meta['lapTime']}</span>
              <span class="lap-clock-sep"></span>
              <span class="lap-dist-wrap"><span class="lap-dist-now" id="lap-dist-now">0</span> / {meta['trackLengthM']:,.0f} m</span>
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
            <button type="button" class="btn sound-on" id="audio-toggle">🔊 Sound: ON</button>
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
    const DATA = {data_json};
    const samples = DATA.samples;
    const corners = DATA.corners;
    const sectors = DATA.sectors || [];
    const LAP_DUR = DATA.meta.lapDurationSec;

    const GEAR_RATIOS = DATA.meta.gearRatios || {{ "1": 108, "2": 87.86, "3": 76.96, "4": 64.26, "5": 54.02, "6": 46.16, "7": 40.32, "8": 35.63 }};

    let playing = false;
    let lapTime = 0;
    let playbackRate = 1.0;
    let audioEnabled = true;
    let lastGear = 0;
    let lastLapTime = 0;
    let lastRaf = performance.now();

    const mix = {{ master: 0.65, exhaust: 0.92, grit: 0.78, wind: 0.30 }};

    // =========================================================================
    // WEB AUDIO API: FFT-CALIBRATED FERRARI 066/7 V6 TURBO-HYBRID SYNTH (v4)
    // Adds 4 physical imperfections on top of the measured FFT order & formant curve:
    //   1. Cycle-to-cycle combustion micro-jitter (low-passed random FM breaks "crystal oscillator" sheen)
    //   2. MGU-K harvest / exhaust flutter AM (chewy 0.5x sub-crank & ragged overrun modulation)
    //   3. Physical tailpipe & carbon-tub comb resonance (2.4ms feedback delay standing wave)
    //   4. Intermittent off-throttle cylinder-cut crackle & wastegate micro-pops
    // =========================================================================
    class F1V6Synth {{
      constructor() {{
        this.ctx = null;
        this.running = false;
        this.blipQueue = [];
        this.upshiftPopUntil = 0;
      }}

      init() {{
        if (this.ctx) return;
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
        const curve = new Float32Array(2048);
        for (let i = 0; i < 2048; i++) {{
          const x = (i * 2) / 2048 - 1;
          curve[i] = Math.tanh(3.1 * (x + 0.13)) - Math.tanh(3.1 * 0.13);
        }}
        this.shaper.curve = curve;
        this.shaper.oversample = "2x";

        // Measured Ferrari 066/7 Formant EQ Curve from videoplayback.m4a FFT
        this.eqBass = ctx.createBiquadFilter();
        this.eqBass.type = "lowshelf";
        this.eqBass.frequency.value = 135;
        this.eqBass.gain.value = 5.5;

        this.eqGrunt = ctx.createBiquadFilter();
        this.eqGrunt.type = "peaking";
        this.eqGrunt.frequency.value = 265;
        this.eqGrunt.Q.value = 1.1;
        this.eqGrunt.gain.value = 5.0;

        this.eqChest = ctx.createBiquadFilter();
        this.eqChest.type = "peaking";
        this.eqChest.frequency.value = 410;
        this.eqChest.Q.value = 1.4;
        this.eqChest.gain.value = 3.5;

        this.eqScoop = ctx.createBiquadFilter();
        this.eqScoop.type = "peaking";
        this.eqScoop.frequency.value = 1000;
        this.eqScoop.Q.value = 0.9;
        this.eqScoop.gain.value = -9.5;

        this.eqPresence = ctx.createBiquadFilter();
        this.eqPresence.type = "peaking";
        this.eqPresence.frequency.value = 2700;
        this.eqPresence.Q.value = 1.2;
        this.eqPresence.gain.value = 4.0;

        this.exhaustLP = ctx.createBiquadFilter();
        this.exhaustLP.type = "lowpass";
        this.exhaustLP.frequency.value = 3800;
        this.exhaustLP.Q.value = 0.85;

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

        this.o05 = makeOrder("sine",     0.18,  0);
        this.o10 = makeOrder("triangle", 0.16, -3);
        this.o15 = makeOrder("triangle", 0.62,  6);
        this.o20 = makeOrder("triangle", 0.95, -5);
        this.o25 = makeOrder("sine",     0.26,  4);
        this.o30 = makeOrder("sawtooth", 0.58,  2);
        this.o45 = makeOrder("triangle", 0.34, -7);
        this.o90 = makeOrder("sine",     0.16,  8);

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
          .connect(this.exhaustLP);

        // Dry path
        this.exhaustLP.connect(this.exhaustGain).connect(this.masterGain);
        // Resonant exhaust-pipe / carbon-tub comb path
        this.exhaustLP.connect(this.pipeDelay);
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
        this.turboFilter.Q.value = 4.2;
        this.turboGain = ctx.createGain();
        this.turboGain.gain.value = 0.0;
        this.oscTurbo.connect(this.turboFilter);
        this.oscMguk.connect(this.turboFilter);
        this.turboFilter.connect(this.turboGain).connect(this.masterGain);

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
        this.jitterSrc.start(now);
        this.crackleSrc.start(now);
        this.chassisSrc.start(now);
        this.combSrc.start(now);
        this.windSrc.start(now);
        this.running = true;
      }}

      triggerUpshift() {{
        if (!this.ctx) return;
        const now = this.ctx.currentTime;
        this.upshiftPopUntil = now + 0.016;
        this.exhaustGain.gain.cancelScheduledValues(now);
        this.exhaustGain.gain.setValueAtTime(mix.exhaust * 0.42, now);
        this.exhaustGain.gain.linearRampToValueAtTime(mix.exhaust * 0.80, now + 0.016);
      }}

      triggerDownshifts(count) {{
        if (!this.ctx) return;
        const now = this.ctx.currentTime;
        const n = Math.max(1, Math.min(2, count));
        for (let k = 0; k < n; k++) {{
          this.blipQueue.push({{ start: now + k * 0.17, dur: 0.115 }});
        }}
      }}

      update(sample, isActive, rate, isGearStep) {{
        if (!this.ctx || !this.running) return;
        const now = this.ctx.currentTime;
        if (this.ctx.state === "suspended" && isActive) {{
          this.ctx.resume().catch(() => {{}});
        }}

        const targetMaster = isActive && audioEnabled ? mix.master * 0.62 : 0.0001;
        this.masterGain.gain.setTargetAtTime(targetMaster, now, 0.02);
        if (!isActive || !audioEnabled) return;

        this.blipQueue = this.blipQueue.filter((b) => now < b.start + b.dur);
        let blipEnv = 0.0;
        for (const b of this.blipQueue) {{
          if (now >= b.start && now <= b.start + b.dur) {{
            const u = (now - b.start) / b.dur;
            const env = u < 0.22
              ? Math.sin((u / 0.22) * (Math.PI / 2))
              : Math.cos(((u - 0.22) / 0.78) * (Math.PI / 2));
            blipEnv = Math.max(blipEnv, env * env);
          }}
        }}

        const rpm = Math.max(4800, Math.min(12900, sample.rpm || 7500));
        const pitchScale = rate < 0.99 ? 0.72 + 0.28 * rate : 1.0;
        const blipPitch = 1.0 + 0.055 * blipEnv;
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
        const gAmt = mix.grit;

        // Smooth morph between measured Full-Throttle & Braking-Overrun FFT order ratios
        const g15 = 0.62 + 0.16 * overrunBlend;
        const g20 = 0.95 + 0.33 * overrunBlend;
        const g30 = (0.42 + 0.26 * effThr) * (1 - 0.58 * overrunBlend) + 0.14 * blipEnv;
        const g45 = (0.18 + 0.22 * effThr) * (1 - 0.55 * overrunBlend) + 0.10 * blipEnv;
        const g90 = (0.08 + 0.12 * effThr) * (1 - 0.60 * overrunBlend);

        this.o15.g.gain.setTargetAtTime(g15, now, 0.018);
        this.o20.g.gain.setTargetAtTime(g20, now, 0.018);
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
        const crackleLvl = gAmt * (0.09 + 0.28 * overrunBlend + 0.22 * blipEnv + 0.07 * (sample.brk ? 1 : 0));
        this.crackleGain.gain.setTargetAtTime(crackleLvl, now, 0.016);

        // 4) Metallic tailpipe/carbon-tub comb resonance
        this.pipeWet.gain.setTargetAtTime(gAmt * 0.28, now, 0.03);
        this.pipeFb.gain.setTargetAtTime(0.14 + gAmt * 0.18, now, 0.03);

        const lpFreq = 1700 + Math.pow(effThr, 0.7) * 2400 + 600 * blipEnv;
        this.exhaustLP.frequency.setTargetAtTime(lpFreq, now, 0.018);

        this.combBP.frequency.setTargetAtTime(340 + fc * 2.4, now, 0.02);
        this.combGain.gain.setTargetAtTime((0.22 + 0.16 * effThr + 0.14 * blipEnv + 0.10 * overrunBlend) * (0.5 + 0.65 * gAmt), now, 0.018);

        if (now >= this.upshiftPopUntil) {{
          const loadGain = 0.52 + 0.34 * Math.pow(effThr, 0.7) + 0.16 * blipEnv;
          this.exhaustGain.gain.setTargetAtTime(mix.exhaust * loadGain * 0.78, now, 0.016);
        }}

        const vNorm = Math.max(0, Math.min(1.1, sample.spd / 320.0));
        this.chassisGain.gain.setTargetAtTime(mix.exhaust * (0.26 + 0.34 * vNorm + 0.14 * thr), now, 0.03);

        // Subtle MGU-H turbo + MGU-K harvest/deploy electrical whine (shifts character under braking harvest!)
        const turboFreq = (2100 + (rpm / 12500) * 1900) * pitchScale;
        const mgukFreq = (1150 + (rpm / 12500) * 1650 + (sample.brk ? 320 : 0)) * pitchScale;
        this.oscTurbo.frequency.setTargetAtTime(turboFreq, now, 0.03);
        this.oscMguk.frequency.setTargetAtTime(mgukFreq, now, 0.025);
        this.turboFilter.frequency.setTargetAtTime(sample.brk ? mgukFreq : turboFreq, now, 0.03);
        const elecLvl = mix.wind * 0.45 * (0.04 + 0.09 * thr + 0.08 * overrunBlend);
        this.turboGain.gain.setTargetAtTime(elecLvl, now, 0.03);

        // Cockpit aero wind rush ∝ v²
        this.windBP.frequency.setTargetAtTime(550 + vNorm * 1350, now, 0.04);
        this.windGain.gain.setTargetAtTime(mix.wind * (vNorm * vNorm) * 0.34, now, 0.04);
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
        const physRpm = Math.max(5000, Math.min(12650, spd * ratio));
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

    // Build Circular 240° Speed / RPM / Throttle / Brake Gauge Geometry
    const GAUGE_CX = 174, GAUGE_CY = 136;
    const GAUGE_R_RPM = 114, GAUGE_R_PED = 92;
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

    const rpmArcD = describeArc(GAUGE_CX, GAUGE_CY, GAUGE_R_RPM, 150, 390, 1);
    const rpmArcLen = GAUGE_R_RPM * ((240 * Math.PI) / 180);
    const gaugeRpmBg = document.getElementById("gauge-rpm-bg");
    const gaugeRpmFill = document.getElementById("gauge-rpm-fill");
    gaugeRpmBg.setAttribute("d", rpmArcD);
    gaugeRpmFill.setAttribute("d", rpmArcD);
    gaugeRpmFill.setAttribute("stroke-dasharray", rpmArcLen.toFixed(2));
    gaugeRpmFill.setAttribute("stroke-dashoffset", rpmArcLen.toFixed(2));

    const thrArcD = describeArc(GAUGE_CX, GAUGE_CY, GAUGE_R_PED, 150, 262, 1);
    const pedArcLen = GAUGE_R_PED * ((112 * Math.PI) / 180);
    const gaugeThrBg = document.getElementById("gauge-thr-bg");
    const gaugeThrFill = document.getElementById("gauge-thr-fill");
    gaugeThrBg.setAttribute("d", thrArcD);
    gaugeThrFill.setAttribute("d", thrArcD);
    gaugeThrFill.setAttribute("stroke-dasharray", pedArcLen.toFixed(2));
    gaugeThrFill.setAttribute("stroke-dashoffset", pedArcLen.toFixed(2));

    const brkArcD = describeArc(GAUGE_CX, GAUGE_CY, GAUGE_R_PED, 390, 278, 0);
    const gaugeBrkBg = document.getElementById("gauge-brk-bg");
    const gaugeBrkFill = document.getElementById("gauge-brk-fill");
    gaugeBrkBg.setAttribute("d", brkArcD);
    gaugeBrkFill.setAttribute("d", brkArcD);
    gaugeBrkFill.setAttribute("stroke-dasharray", pedArcLen.toFixed(2));
    gaugeBrkFill.setAttribute("stroke-dashoffset", pedArcLen.toFixed(2));

    // 2-D 360° Driver Reaction G-Force Radar Geometry + Track Heat Signature
    // Inertial felt-force frame: longFelt = -ax (UP = Braking/thrown forward), latFelt = -ay (LEFT = thrown left in right turn)
    const G_LIMIT = 5.5;
    const GR_CX = 204, GR_CY = 134, GR_R = 120;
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
    if (gHeatImg && DATA.meta.gHeatmapUri) {{
      gHeatImg.setAttribute("href", DATA.meta.gHeatmapUri);
    }}
    const gEnvGroup = document.getElementById("g-envelope");
    for (let i = 0; i < samples.length; i += 4) {{
      const s = samples[i];
      const pt = gToRadar(s.ax, s.ay || 0);
      el("circle", {{ cx: pt.cx.toFixed(1), cy: pt.cy.toFixed(1), r: 0.9, fill: "rgba(255,255,255,0.10)" }}, gEnvGroup);
    }}

    // Build Circuit Stage SVG with FIA Sector Timing Beams, Clickable Badges & Turn Hover Tooltips
    const stageSvg = document.getElementById("stage-map");
    const mapStageEl = document.querySelector(".map-stage");
    const mapTooltip = document.getElementById("map-tooltip");
    const speedColor = (s) => s < 130 ? "#ff453a" : s <= 210 ? "#ffb340" : s <= 275 ? "#30d158" : "#2997ff";
    let trailPath, carPulse, carGlow, carCore, cornerNodes = {{}}, sectorNodes = {{}};
    const FIA_HEX = {{ green: "#30d158", purple: "#bf5af2", yellow: "#ffd60a" }};
    {{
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
        g.addEventListener("click", () => seekTo(Math.max(0, sec.tEnd - 1.6)));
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
            fill: "#111115", stroke: col, "stroke-width": 1.6,
          }}, g);
          const pillTxt = el("text", {{
            x: sec.lx, y: sec.ly + 3.5, "text-anchor": "middle",
            "font-size": 9.5, "font-weight": 800, fill: col,
          }}, g);
          pillTxt.textContent = sec.label;
        }}
        sectorNodes[sec.num] = {{ beam, beamGlow, col }};
      }});

      el("circle", {{ cx: samples[0].x, cy: samples[0].y, r: 7, fill: "#09090b", stroke: "#ffffff", "stroke-width": 2.5 }}, stageSvg);
      // Place S/F · S3 cleanly to the LEFT of the straight so the car marker never overlaps the label
      const sfLbl = el("text", {{ x: samples[0].x - 16, y: samples[0].y + 4, "text-anchor": "end", "font-size": 10.5, "font-weight": 800, fill: "#f5f5f7" }}, stageSvg);
      sfLbl.textContent = "S/F · S3";

      const regColor = {{ slow: "#ff453a", medium: "#ffb340", fast: "#30d158" }};
      corners.forEach((c) => {{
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
          const py = Math.max(12, e.clientY - r.top - 48);
          mapTooltip.style.left = `${{px}}px`;
          mapTooltip.style.top = `${{py}}px`;
          mapTooltip.classList.add("show");
        }});
        g.addEventListener("mouseleave", () => mapTooltip.classList.remove("show"));
        const ring = el("circle", {{ cx: c.x, cy: c.y, r: 16, fill: regColor[c.regime], opacity: 0 }}, g);
        const dot = el("circle", {{ cx: c.x, cy: c.y, r: 10, fill: "#161618", stroke: regColor[c.regime], "stroke-width": 2 }}, g);
        const txt = el("text", {{ x: c.x, y: c.y + 3.5, "text-anchor": "middle", "font-size": 9.5, "font-weight": 800, fill: "#f5f5f7" }}, g);
        txt.textContent = c.id;
        cornerNodes[c.id] = {{ ring, dot }};
      }});

      carPulse = el("circle", {{ cx: samples[0].x, cy: samples[0].y, r: 22, fill: "#e8002d", opacity: 0.2 }}, stageSvg);
      carGlow = el("circle", {{ cx: samples[0].x, cy: samples[0].y, r: 12, fill: "#e8002d", opacity: 0.48 }}, stageSvg);
      carCore = el("circle", {{ cx: samples[0].x, cy: samples[0].y, r: 7, fill: "#e8002d", stroke: "#ffffff", "stroke-width": 2.5 }}, stageSvg);
    }}

    // Build Unified Sector Pebbles + Matching OB & PB Delta Pebbles Directly Underneath
    const sectorRow = document.getElementById("sector-row");
    const secEls = {{}};
    const fmtDelta = (d) => `${{d > 0 ? "+" : ""}}${{d.toFixed(3)}}`;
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
      obPeb.title = `Delta vs current overall best lap (${{sec.overallBestDriver}})`;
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

    // Build Clean Full-Width Time-Series Traces (960 x 222: Map-Matched Speed, Pedals, Stacked Total G)
    const traceSvg = document.getElementById("trace-stack");
    const tracesSectionEl = document.querySelector(".traces-section");
    const traceTooltip = document.getElementById("trace-tooltip");
    const TW = 960, TP = {{ l: 74, r: 14 }};
    const tx = (t) => TP.l + (t / LAP_DUR) * (TW - TP.l - TP.r);
    let playheadLine, hoverLine, phDotSpd, phDotThr, phDotGmag;
    const sy = (v) => 76 - (Math.max(0, Math.min(340, v)) / 340) * 60;
    const py = (v) => 132 - (Math.max(0, Math.min(100, v)) / 100) * 40;
    const gy = (v) => 204 - (Math.max(0, Math.min(G_LIMIT, v)) / G_LIMIT) * 56; // 148 (5.5g) .. 204 (0g)
    {{
      // Speed-zone vertical gradient matching circuit map segments 1-to-1 (<130 Red, 130-210 Amber, 210-275 Green, >275 Blue)
      const tDefs = el("defs", {{}}, traceSvg);
      const spdGrad = el("linearGradient", {{ id: "spdTraceGrad", gradientUnits: "userSpaceOnUse", x1: 0, y1: 76, x2: 0, y2: 16 }}, tDefs);
      [
        ["0%", "#ff453a"], ["38.1%", "#ff453a"],
        ["38.4%", "#ffb340"], ["61.7%", "#ffb340"],
        ["62.0%", "#30d158"], ["80.8%", "#30d158"],
        ["81.1%", "#2997ff"], ["100%", "#2997ff"],
      ].forEach(([off, col]) => el("stop", {{ offset: off, "stop-color": col }}, spdGrad));

      // Vertical 15s time gridlines
      for (let ts = 0; ts <= 90; ts += 15) {{
        const gx = tx(ts);
        el("line", {{ x1: gx, y1: 14, x2: gx, y2: 206, stroke: "rgba(255,255,255,0.05)", "stroke-width": 1 }}, traceSvg);
        el("text", {{ x: gx, y: 219, "text-anchor": "middle", "font-size": 9.5, "font-weight": 600, fill: "#8e8e93" }}, traceSvg).textContent = ts + "s";
      }}

      // FIA Sector 1 & 2 dashed boundaries — labels placed cleanly in the open band between PEDAL and TOTAL G (y=143)
      sectors.filter((sec) => sec.num < 3).forEach((sec) => {{
        const sx = tx(sec.tEnd);
        const col = FIA_HEX[sec.status] || "#ffffff";
        el("line", {{ x1: sx, y1: 14, x2: sx, y2: 206, stroke: col, "stroke-width": 1.15, "stroke-dasharray": "4 3", opacity: 0.5 }}, traceSvg);
        el("text", {{ x: sx + 4, y: 143, "font-size": 8.5, "font-weight": 800, fill: col, opacity: 0.92 }}, traceSvg).textContent = sec.label;
      }});

      // PANEL 1: SPEED (y: 16..76) — Exact track-map speed-zone coloring + 275/210/130/0 ticks + crisp white label
      el("text", {{ x: 4, y: 49, "font-size": 9.5, fill: "#f5f5f7", "font-weight": 800, "letter-spacing": "0.06em" }}, traceSvg).textContent = "KM/H";
      [275, 210, 130].forEach((spdRef) => {{
        const ry = sy(spdRef);
        el("line", {{ x1: TP.l, y1: ry, x2: TW - TP.r, y2: ry, stroke: "rgba(255,255,255,0.06)", "stroke-dasharray": "3 4" }}, traceSvg);
        el("text", {{ x: TP.l - 8, y: ry + 3, "text-anchor": "end", "font-size": 8.5, fill: "#8e8e93" }}, traceSvg).textContent = spdRef;
      }});
      el("text", {{ x: TP.l - 8, y: 78, "text-anchor": "end", "font-size": 8.5, fill: "#8e8e93" }}, traceSvg).textContent = "0";
      el("line", {{ x1: TP.l, y1: 76, x2: TW - TP.r, y2: 76, stroke: "rgba(255,255,255,0.12)" }}, traceSvg);

      // Consistent braking zone bands aligned 1:1 with red Brake ON pulses in the Pedal plot
      corners.forEach((c) => {{
        const isBrakeCorner = c.entryTrigger === "Brake ON" && c.id !== "9";
        if (c.isHeavyBraking || isBrakeCorner) {{
          const bx = tx(c.tTrigger);
          const bw = Math.max(5, tx(c.tMin) - bx);
          el("rect", {{ x: bx, y: 16, width: bw, height: 60, fill: "rgba(255,69,58,0.12)", rx: 2 }}, traceSvg);
          el("text", {{ x: bx + bw / 2, y: 12, "text-anchor": "middle", "font-size": 8.5, "font-weight": 700, fill: "#8e8e93" }}, traceSvg).textContent = "T" + c.id;
        }}
      }});

      const spdPts = samples.map((s) => `${{tx(s.t).toFixed(1)}},${{sy(s.spd).toFixed(1)}}`).join(" ");
      const spdArea = `${{tx(samples[0].t).toFixed(1)}},76 ${{spdPts}} ${{tx(samples[samples.length - 1].t).toFixed(1)}},76`;
      el("polygon", {{ points: spdArea, fill: "rgba(255,255,255,0.05)" }}, traceSvg);
      el("polyline", {{ points: spdPts, fill: "none", stroke: "url(#spdTraceGrad)", "stroke-width": 2.0, "stroke-linejoin": "round" }}, traceSvg);

      // PANEL 2: PEDALS (y: 92..132) — Uniform crisp white axis label + Green (Throttle) / Red (Brake)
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

      // PANEL 3: TOTAL G (y: 148..204, 0..5.5g) — Crisp pure-white resultant line over stacked Brk / Acc / Lat contributions!
      el("text", {{ x: 4, y: 179, "font-size": 9.5, fill: "#f5f5f7", "font-weight": 800, "letter-spacing": "0.06em" }}, traceSvg).textContent = "TOTAL G";
      [4, 2].forEach((gRef) => {{
        const yRef = gy(gRef);
        el("line", {{ x1: TP.l, y1: yRef, x2: TW - TP.r, y2: yRef, stroke: "rgba(255,255,255,0.07)", "stroke-dasharray": "3 4" }}, traceSvg);
        el("text", {{ x: TP.l - 8, y: yRef + 3, "text-anchor": "end", "font-size": 8.5, fill: "#8e8e93" }}, traceSvg).textContent = gRef + "g";
      }});
      el("text", {{ x: TP.l - 8, y: 206, "text-anchor": "end", "font-size": 8.5, fill: "#8e8e93" }}, traceSvg).textContent = "0g";
      el("line", {{ x1: TP.l, y1: 204, x2: TW - TP.r, y2: 204, stroke: "rgba(255,255,255,0.14)" }}, traceSvg);

      // Compute exact energy-proportional split: h_long = |g| * (ax^2 / (ax^2 + ay^2)), h_lat = |g| - h_long
      const gDecomp = samples.map((s) => {{
        const ax2 = s.ax * s.ax;
        const ay2 = (s.ay || 0) * (s.ay || 0);
        const tot2 = ax2 + ay2;
        const gmag = Math.sqrt(tot2);
        const fLong = tot2 > 1e-6 ? ax2 / tot2 : 0;
        const hLong = gmag * fLong;
        return {{
          x: tx(s.t),
          yTot: gy(gmag),
          yLong: gy(hLong),
          isBrk: s.ax < 0,
        }};
      }});

      // Layer A (Bottom): Longitudinal braking (red) & acceleration (green) runs from 0g up to yLong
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

      // Layer B (Stacked Top): Lateral cornering contribution (soft violet) from yLong up to yTot
      const latTop = gDecomp.map((p) => `${{p.x.toFixed(1)}},${{p.yTot.toFixed(1)}}`).join(" ");
      const latBot = [...gDecomp].reverse().map((p) => `${{p.x.toFixed(1)}},${{p.yLong.toFixed(1)}}`).join(" ");
      el("polygon", {{ points: `${{latTop}} ${{latBot}}`, fill: "rgba(191,90,242,0.40)" }}, traceSvg);

      // Crisp Pure-White Total G Resultant Line on Top
      const gmagPts = gDecomp.map((p) => `${{p.x.toFixed(1)}},${{p.yTot.toFixed(1)}}`).join(" ");
      el("polyline", {{ points: gmagPts, fill: "none", stroke: "#f5f5f7", "stroke-width": 1.65, "stroke-linejoin": "round" }}, traceSvg);

      // Hover inspection crosshair + Playhead + Live Tracking Dots
      hoverLine = el("line", {{ x1: TP.l, y1: 14, x2: TP.l, y2: 206, stroke: "rgba(255,255,255,0.38)", "stroke-width": 1.1, "stroke-dasharray": "3 3", opacity: 0 }}, traceSvg);
      playheadLine = el("line", {{ x1: TP.l, y1: 12, x2: TP.l, y2: 206, stroke: "#ffffff", "stroke-width": 1.6, opacity: 0.88 }}, traceSvg);
      phDotSpd = el("circle", {{ cx: TP.l, cy: sy(samples[0].spd), r: 3.8, fill: speedColor(samples[0].spd), stroke: "#ffffff", "stroke-width": 1.4 }}, traceSvg);
      phDotThr = el("circle", {{ cx: TP.l, cy: py(samples[0].thr), r: 3.4, fill: "#30d158", stroke: "#ffffff", "stroke-width": 1.2 }}, traceSvg);
      phDotGmag = el("circle", {{ cx: TP.l, cy: gy(samples[0].gmag || 0), r: 3.8, fill: "#ffffff", stroke: "#0d0d10", "stroke-width": 1.5 }}, traceSvg);

      traceSvg.addEventListener("mousemove", (e) => {{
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
        traceTooltip.innerHTML =
          `<div>${{fmtClock(hs.t)}} · <strong>${{Math.round(hs.spd)}} km/h</strong> · G${{hs.gear}}${{drsStr}}</div>` +
          `<div class="tip-sub">Pedal: ${{pedStr}} · Total G: <strong>${{hs.gmag.toFixed(2)}}g</strong></div>`;
        const relX = e.clientX - secRect.left;
        const flipLeft = relX > secRect.width - 240;
        traceTooltip.style.left = `${{flipLeft ? Math.max(10, relX - 215) : relX + 14}}px`;
        traceTooltip.style.top = "30px";
        traceTooltip.classList.add("show");
      }});
      traceSvg.addEventListener("mouseleave", () => {{
        hoverLine.setAttribute("opacity", "0");
        traceTooltip.classList.remove("show");
      }});

      traceSvg.addEventListener("click", (e) => {{
        const r = traceSvg.getBoundingClientRect();
        const sx = ((e.clientX - r.left) / r.width) * TW;
        const frac = Math.max(0, Math.min(1, (sx - TP.l) / (TW - TP.l - TP.r)));
        seekTo(frac * LAP_DUR);
      }});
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

      // Coordinated Shift LEDs + RPM Arc + RPM Readout Colors
      const litCount = Math.max(0, Math.min(15, Math.round(((s.rpm - 9500) / 2600) * 15)));
      for (let i = 0; i < 15; i++) {{
        ledEls[i].className = i < litCount ? (i < 5 ? "led g" : i < 10 ? "led r" : "led b") : "led";
      }}
      const rpmCol = shiftColorForRpm(s.rpm);
      const rpmFrac = Math.max(0, Math.min(1, (s.rpm - 5000) / 8000));
      gaugeRpmFill.setAttribute("stroke-dashoffset", (rpmArcLen * (1 - rpmFrac)).toFixed(2));
      gaugeRpmFill.setAttribute("stroke", rpmCol);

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

      // Stage animated car + comet trail
      carCore.setAttribute("cx", s.x); carCore.setAttribute("cy", s.y);
      carGlow.setAttribute("cx", s.x); carGlow.setAttribute("cy", s.y);
      carPulse.setAttribute("cx", s.x); carPulse.setAttribute("cy", s.y);
      const trailStart = Math.max(0, s.idx - 16);
      const tPts = samples.slice(trailStart, s.idx + 1).map((p) => `${{p.x}},${{p.y}}`);
      tPts.push(`${{s.x.toFixed(1)}},${{s.y.toFixed(1)}}`);
      trailPath.setAttribute("points", tPts.join(" "));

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
      scrubber.value = s.t.toFixed(2);

      // Drive real-time V6 audio synth quietly under Sound ON/OFF toggle
      synth.update(s, playing && audioEnabled, playbackRate, isGearStep);
    }}

    function togglePlay() {{
      synth.init();
      playing = !playing;
      playBtn.textContent = playing ? "❚❚ Pause" : "▶ Play";
      if (!playing) synth.update(sampleAt(lapTime), false, playbackRate);
    }}

    function seekTo(t) {{
      const clamped = Math.max(0, Math.min(LAP_DUR, t));
      lapTime = clamped;
      renderFrame(clamped);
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
      if (!audioEnabled) synth.update(sampleAt(lapTime), false, playbackRate);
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
      const dt = Math.min(0.1, (now - lastRaf) / 1000);
      lastRaf = now;
      if (playing) {{
        lapTime += dt * playbackRate;
        if (lapTime >= LAP_DUR) {{
          lapTime = 0;
          lapWrappedFinishUntil = performance.now() + 3600;
        }}
      }}
      renderFrame(lapTime);
      requestAnimationFrame(tick);
    }}
    renderFrame(0);
    requestAnimationFrame(tick);
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    build_overlay_html()
