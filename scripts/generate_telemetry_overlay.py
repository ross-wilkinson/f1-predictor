"""Generate Leclerc 2022 Bahrain Pole Lap Telemetry Theatre with Web Audio F1 V6-Hybrid Synth & Local Video Sync."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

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

    # Extract official FIA Sector 1, 2, 3 times, session/personal best color status, and exact track crossing geometry
    valid_sec_laps = sess.laps.dropna(subset=["Sector1Time", "Sector2Time", "Sector3Time"])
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
        delta_best = dur_s - sess_best
        if dur_s <= sess_best + 1e-4:
            status = "purple"
            status_label = "OVERALL FASTEST"
        elif dur_s <= drv_best + 1e-4:
            status = "green"
            status_label = "PERSONAL BEST"
        else:
            status = "yellow"
            status_label = "POLE LAP" if sec_num == 3 else "COMPLETED"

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
                "sessionBest": round(sess_best, 3),
                "deltaToBest": round(delta_best, 3),
                "status": status,
                "statusLabel": status_label,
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
  <title>F1 V6-Hybrid Synth &amp; Telemetry Theatre — {meta['driver']} {meta['year']} {meta['eventName']}</title>
  <style>
    :root {{
      --bg: #000000;
      --rail: #0b0b0e;
      --card: #141417;
      --elevated: #1c1c21;
      --subtle: #202026;
      --border: rgba(255, 255, 255, 0.09);
      --border-strong: rgba(255, 255, 255, 0.16);
      --ink: #f5f5f7;
      --muted: #98989d;
      --muted-2: #6e6e73;
      --accent: #2997ff;
      --apple-blue: #0071e3;
      --ferrari: #e8002d;
      --slow: #ff453a;
      --med: #ffb340;
      --fast: #30d158;
    }}
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      padding: 0;
      min-height: 100%;
      background: var(--bg);
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Inter", system-ui, sans-serif;
      -webkit-font-smoothing: antialiased;
      overflow-x: hidden;
    }}
    .tabular {{ font-variant-numeric: tabular-nums; }}

    /* Top Navigation Bar (Apple HIG Frosted Bar) */
    .topbar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 10px 20px;
      background: rgba(11, 11, 14, 0.88);
      border-bottom: 1px solid var(--border);
      position: sticky;
      top: 0;
      z-index: 30;
      backdrop-filter: blur(18px);
      -webkit-backdrop-filter: blur(18px);
    }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 11px;
      font-size: 14px;
      font-weight: 700;
      letter-spacing: -0.015em;
    }}
    .brand-bar {{ width: 4px; height: 24px; border-radius: 99px; background: var(--ferrari); box-shadow: 0 0 10px rgba(232, 0, 45, 0.55); }}
    .brand-sub {{ font-size: 11.5px; font-weight: 500; color: var(--muted); margin-top: 1px; }}
    .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
    .seg {{
      display: inline-flex;
      background: var(--elevated);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 2px;
    }}
    .seg button {{
      border: 0;
      background: transparent;
      color: var(--muted);
      font-size: 12px;
      font-weight: 600;
      padding: 5px 12px;
      border-radius: 999px;
      cursor: pointer;
      transition: background 140ms ease, color 140ms ease;
    }}
    .seg button.active {{ background: var(--apple-blue); color: #fff; }}
    .btn {{
      border: 1px solid var(--border);
      background: var(--elevated);
      color: var(--ink);
      font-size: 12px;
      font-weight: 600;
      padding: 6px 12px;
      border-radius: 999px;
      cursor: pointer;
      transition: border-color 140ms ease, background 140ms ease, transform 80ms ease;
    }}
    .btn:hover {{ border-color: var(--border-strong); background: #26262d; }}
    .btn:active {{ transform: scale(0.98); }}
    .btn.primary {{ background: var(--apple-blue); border-color: var(--apple-blue); color: #fff; }}
    .btn.primary:hover {{ background: #0077ed; border-color: #0077ed; }}
    .btn.sound-on {{
      background: rgba(48, 209, 88, 0.14);
      border-color: rgba(48, 209, 88, 0.45);
      color: var(--fast);
    }}
    .btn.sound-on:hover {{ background: rgba(48, 209, 88, 0.22); }}

    /* Cockpit Layout: Left Halo Dashboard Rail + Right Circuit & Full-Width Traces */
    .cockpit {{
      display: grid;
      grid-template-columns: 396px minmax(0, 1fr);
      min-height: calc(100vh - 55px);
    }}
    @media (max-width: 1080px) {{
      .cockpit {{ grid-template-columns: 1fr; }}
    }}

    /* LEFT RAIL — F1 HALO BROADCAST COCKPIT (APPLE HIG) */
    .rail {{
      background: var(--rail);
      border-right: 1px solid var(--border);
      padding: 11px 13px;
      display: flex;
      flex-direction: column;
      gap: 9px;
    }}
    @media (max-width: 1080px) {{
      .rail {{ border-right: 0; border-top: 1px solid var(--border); order: 2; }}
    }}
    .panel {{
      background: linear-gradient(180deg, rgba(28, 28, 33, 0.85) 0%, rgba(19, 19, 23, 0.96) 100%);
      border: 1px solid var(--border);
      border-radius: 17px;
      padding: 11px 14px;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.32), inset 0 1px 0 rgba(255, 255, 255, 0.04);
    }}
    .panel-title {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 0.12em;
      text-transform: uppercase;
      color: var(--muted);
      margin-bottom: 7px;
    }}

    /* 15 F1 Steering-Wheel RPM Shift LEDs */
    .leds {{
      display: grid;
      grid-template-columns: repeat(15, 1fr);
      gap: 4px;
      margin-bottom: 6px;
      padding: 6px 8px;
      border-radius: 999px;
      background: rgba(0, 0, 0, 0.36);
      border: 1px solid rgba(255, 255, 255, 0.05);
    }}
    .led {{
      height: 6px;
      border-radius: 999px;
      background: #25252b;
      transition: background 30ms linear, box-shadow 30ms linear;
    }}
    .led.g {{ background: #30d158; box-shadow: 0 0 8px rgba(48, 209, 88, 0.8); }}
    .led.r {{ background: #ff453a; box-shadow: 0 0 9px rgba(255, 69, 58, 0.85); }}
    .led.b {{ background: #2997ff; box-shadow: 0 0 11px rgba(41, 151, 255, 0.95); }}

    /* Hero 240° F1 Halo Arc Gauge */
    .halo-wrap {{
      position: relative;
      width: 100%;
      margin: 2px auto 6px;
    }}
    .halo-svg {{
      width: 100%;
      height: auto;
      display: block;
      overflow: visible;
    }}

    /* Sequential 1-8 Gear Ladder */
    .gear-ladder-wrap {{
      margin-top: 4px;
    }}
    .gear-ladder-meta {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 0.1em;
      text-transform: uppercase;
      color: var(--muted);
      margin-bottom: 6px;
    }}
    .gear-ladder {{
      display: grid;
      grid-template-columns: repeat(8, 1fr);
      gap: 5px;
      padding: 4px;
      border-radius: 12px;
      background: rgba(0, 0, 0, 0.35);
      border: 1px solid var(--border);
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
      background: transparent;
      transition: background 55ms ease, color 55ms ease, box-shadow 55ms ease, transform 55ms ease;
    }}
    .gear-cell.active {{
      background: var(--ferrari);
      color: #ffffff;
      font-size: 15px;
      font-weight: 800;
      box-shadow: 0 0 14px rgba(232, 0, 45, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.25);
    }}

    /* Side-by-Side Throttle & Brake Readout Tiles */
    .pedal-tiles {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      margin-top: 12px;
    }}
    .pedal-tile {{
      background: rgba(0, 0, 0, 0.28);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 9px 11px;
    }}
    .pedal-head {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      margin-bottom: 6px;
    }}
    .pedal-val {{
      font-size: 15px;
      font-weight: 800;
      letter-spacing: -0.02em;
      color: var(--ink);
    }}
    .bar-track {{
      height: 7px;
      width: 100%;
      border-radius: 999px;
      background: #25252b;
      overflow: hidden;
    }}
    .bar-fill {{
      height: 100%;
      border-radius: 999px;
      transition: width 35ms linear;
    }}
    .brake-status {{
      height: 22px;
      border-radius: 7px;
      background: #202026;
      border: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 10.5px;
      font-weight: 800;
      letter-spacing: 0.1em;
      color: var(--muted);
      transition: all 45ms ease;
    }}
    .brake-status.on {{
      background: rgba(255, 69, 58, 0.24);
      border-color: rgba(255, 69, 58, 0.78);
      color: #ff6961;
      box-shadow: 0 0 14px rgba(255, 69, 58, 0.4);
    }}

    /* 2-D 360° G-Force Vector Card (Friction Circle + Centered 0g Ax & Ay Bars) */
    .g-state {{
      font-size: 9.5px;
      font-weight: 800;
      letter-spacing: 0.09em;
      text-transform: uppercase;
      padding: 3px 8px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: rgba(255, 255, 255, 0.04);
      color: var(--muted);
    }}
    .g-state.braking {{
      border-color: rgba(255, 69, 58, 0.55);
      background: rgba(255, 69, 58, 0.16);
      color: #ff6961;
    }}
    .g-state.accel {{
      border-color: rgba(48, 209, 88, 0.5);
      background: rgba(48, 209, 88, 0.14);
      color: var(--fast);
    }}
    .g-state.lateral {{
      border-color: rgba(191, 90, 242, 0.55);
      background: rgba(191, 90, 242, 0.16);
      color: #da8fff;
    }}
    .g-state.combined {{
      border-color: rgba(255, 179, 64, 0.58);
      background: rgba(255, 179, 64, 0.16);
      color: #ffb340;
    }}
    .g2d-layout {{
      display: grid;
      grid-template-columns: 148px minmax(0, 1fr);
      gap: 12px;
      align-items: center;
    }}
    .g-circle-svg {{
      width: 148px;
      height: 148px;
      display: block;
    }}
    .g2d-readouts {{
      display: flex;
      flex-direction: column;
      gap: 9px;
      min-width: 0;
    }}
    .g-vec-hero {{
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 6px;
    }}
    .g-big {{
      font-size: 26px;
      font-weight: 800;
      letter-spacing: -0.03em;
      line-height: 1;
    }}
    .g-angle {{
      font-size: 11px;
      font-weight: 700;
      color: var(--muted);
      background: rgba(255, 255, 255, 0.05);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 2px 6px;
    }}
    .g-bar-block {{
      display: flex;
      flex-direction: column;
      gap: 3px;
    }}
    .g-bar-meta {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      font-size: 10px;
      font-weight: 700;
      color: var(--muted);
    }}
    .g-bar-meta strong {{
      font-size: 11.5px;
      font-weight: 800;
    }}
    .g-meter-track {{
      position: relative;
      height: 10px;
      border-radius: 999px;
      background: rgba(0, 0, 0, 0.48);
      border: 1px solid var(--border);
      overflow: hidden;
    }}
    /* Subtle symmetrical quarter guide ticks at -2.75g (25%) and +2.75g (75%) */
    .g-tick-q1, .g-tick-q3 {{
      position: absolute;
      top: 0;
      bottom: 0;
      width: 1px;
      background: rgba(255, 255, 255, 0.1);
      pointer-events: none;
    }}
    .g-tick-q1 {{ left: 25%; }}
    .g-tick-q3 {{ left: 75%; }}
    /* Exact 50% centered 0g zero-axis hairline */
    .g-zero {{
      position: absolute;
      left: 50%;
      top: 0;
      bottom: 0;
      width: 2px;
      transform: translateX(-1px);
      background: rgba(245, 245, 247, 0.85);
      z-index: 3;
    }}
    .g-fill-neg {{
      position: absolute;
      right: 50%;
      top: 0;
      bottom: 0;
      background: linear-gradient(90deg, #ff453a 0%, #ff6961 100%);
      border-radius: 999px 0 0 999px;
      box-shadow: 0 0 10px rgba(255, 69, 58, 0.45);
      z-index: 2;
    }}
    .g-fill-pos {{
      position: absolute;
      left: 50%;
      top: 0;
      bottom: 0;
      background: linear-gradient(90deg, #30d158 0%, #5ee07c 100%);
      border-radius: 0 999px 999px 0;
      box-shadow: 0 0 10px rgba(48, 209, 88, 0.4);
      z-index: 2;
    }}
    .g-lat-neg {{
      position: absolute;
      right: 50%;
      top: 0;
      bottom: 0;
      background: linear-gradient(90deg, #bf5af2 0%, #da8fff 100%);
      border-radius: 999px 0 0 999px;
      box-shadow: 0 0 10px rgba(191, 90, 242, 0.45);
      z-index: 2;
    }}
    .g-lat-pos {{
      position: absolute;
      left: 50%;
      top: 0;
      bottom: 0;
      background: linear-gradient(90deg, #da8fff 0%, #bf5af2 100%);
      border-radius: 0 999px 999px 0;
      box-shadow: 0 0 10px rgba(191, 90, 242, 0.45);
      z-index: 2;
    }}
    .g-axis-labels {{
      display: grid;
      grid-template-columns: 1fr auto 1fr;
      align-items: center;
      font-size: 9px;
      font-weight: 600;
      color: var(--muted-2);
    }}
    .g-axis-labels span:nth-child(2) {{
      color: var(--muted);
      font-weight: 800;
      text-align: center;
    }}
    .g-axis-labels span:nth-child(3) {{
      text-align: right;
    }}
    .g-peaks {{
      display: flex;
      justify-content: space-between;
      gap: 6px;
      margin-top: 9px;
      padding-top: 8px;
      border-top: 1px solid var(--border);
      font-size: 10.5px;
      color: var(--muted);
    }}

    /* Active Corner Telemetry + Lap Distance Card */
    .corner-banner {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      padding: 11px 13px;
      border-radius: 13px;
      background: rgba(0, 0, 0, 0.3);
      border: 1px solid var(--border);
      transition: border-color 120ms ease, background 120ms ease;
    }}
    .corner-banner.slow {{ border-color: rgba(255, 69, 58, 0.55); background: rgba(255, 69, 58, 0.12); }}
    .corner-banner.medium {{ border-color: rgba(255, 179, 64, 0.55); background: rgba(255, 179, 64, 0.12); }}
    .corner-banner.fast {{ border-color: rgba(48, 209, 88, 0.55); background: rgba(48, 209, 88, 0.12); }}
    .corner-title {{ font-size: 13.5px; font-weight: 800; letter-spacing: -0.01em; }}
    .corner-sub {{ font-size: 11.5px; color: var(--muted); margin-top: 2px; }}
    .corner-stat {{ text-align: right; font-size: 11.5px; font-weight: 700; white-space: nowrap; line-height: 1.35; }}

    .lap-progress {{
      margin-top: 11px;
    }}
    .lap-progress-meta {{
      display: flex;
      justify-content: space-between;
      font-size: 11px;
      color: var(--muted);
      margin-bottom: 5px;
    }}

    /* RIGHT MAIN COLUMN: CIRCUIT THEATRE + SLIM TRANSPORT + WIDE TRACES */
    .stage-col {{
      display: flex;
      flex-direction: column;
      padding: 14px 18px 18px;
      gap: 12px;
      background: radial-gradient(circle at 78% 12%, rgba(232, 0, 45, 0.08), transparent 44%);
      min-width: 0;
    }}
    .theatre-box {{
      position: relative;
      width: 100%;
      aspect-ratio: 16 / 6.7;
      max-height: 368px;
      background: #08080a;
      border: 1px solid var(--border);
      border-radius: 18px;
      overflow: hidden;
      box-shadow: 0 18px 48px rgba(0, 0, 0, 0.55);
    }}
    .theatre-box.video-mode {{
      aspect-ratio: 16 / 9;
      max-height: 520px;
    }}
    .theatre-box svg {{ width: 100%; height: 100%; display: block; }}
    .theatre-box video {{ width: 100%; height: 100%; display: none; background: #000; }}

    .stage-overlay-tl {{
      position: absolute;
      top: 14px;
      left: 16px;
      pointer-events: none;
      display: flex;
      flex-direction: column;
      gap: 3px;
    }}
    .stage-eyebrow {{ font-size: 10px; font-weight: 700; letter-spacing: 0.14em; text-transform: uppercase; color: var(--accent); }}
    .stage-heading {{ font-size: 17px; font-weight: 800; letter-spacing: -0.02em; }}
    .stage-sub {{ font-size: 12px; color: var(--muted); max-width: 560px; }}

    .stage-overlay-tr {{
      position: absolute;
      top: 14px;
      right: 16px;
      display: flex;
      flex-direction: column;
      gap: 7px;
      align-items: flex-end;
    }}
    .synth-pill {{
      font-size: 11px;
      font-weight: 700;
      padding: 4px 11px;
      border-radius: 999px;
      background: rgba(20, 20, 24, 0.85);
      border: 1px solid var(--border);
      color: var(--muted);
      backdrop-filter: blur(8px);
    }}
    .synth-pill.live {{ border-color: rgba(48, 209, 88, 0.55); color: var(--fast); }}

    /* Live FIA Sector Timing Strip (Top-Right of Circuit Theatre) */
    .sector-strip {{
      display: flex;
      gap: 5px;
      align-items: center;
    }}
    .sec-pill {{
      display: flex;
      align-items: center;
      gap: 5px;
      padding: 4px 9px;
      border-radius: 9px;
      background: rgba(16, 16, 20, 0.86);
      border: 1px solid var(--border);
      backdrop-filter: blur(10px);
      font-size: 11px;
      font-weight: 700;
      color: var(--muted);
      cursor: pointer;
      transition: border-color 140ms ease, background 140ms ease, color 140ms ease;
    }}
    .sec-pill:hover {{ border-color: var(--border-strong); }}
    .sec-pill .sec-tag {{ font-size: 9.5px; font-weight: 800; letter-spacing: 0.08em; opacity: 0.78; }}
    .sec-pill.active {{
      border-color: rgba(245, 245, 247, 0.45);
      color: var(--ink);
      background: rgba(34, 34, 42, 0.9);
    }}
    .sec-pill.done-green {{
      border-color: rgba(48, 209, 88, 0.65);
      background: rgba(48, 209, 88, 0.16);
      color: #5ee07c;
    }}
    .sec-pill.done-purple {{
      border-color: rgba(191, 90, 242, 0.72);
      background: rgba(191, 90, 242, 0.2);
      color: #e2a4ff;
    }}
    .sec-pill.done-yellow {{
      border-color: rgba(255, 214, 10, 0.62);
      background: rgba(255, 214, 10, 0.14);
      color: #ffd60a;
    }}

    /* F1 Broadcast Sector-Cross Pop-Up Banner (Docked cleanly beneath S1/S2/S3 strip — zero map overlap) */
    .sector-popup {{
      position: absolute;
      top: 82px;
      right: 16px;
      transform: translateY(-8px) scale(0.97);
      opacity: 0;
      pointer-events: none;
      display: flex;
      align-items: center;
      gap: 12px;
      padding: 9px 14px 9px 12px;
      border-radius: 14px;
      background: rgba(14, 14, 18, 0.92);
      border: 1px solid rgba(255, 255, 255, 0.16);
      backdrop-filter: blur(18px);
      -webkit-backdrop-filter: blur(18px);
      box-shadow: 0 14px 36px rgba(0, 0, 0, 0.68);
      transition: opacity 220ms ease, transform 240ms cubic-bezier(0.22, 1, 0.36, 1);
      z-index: 12;
      white-space: nowrap;
    }}
    .sector-popup.show {{
      opacity: 1;
      transform: translateY(0) scale(1);
    }}
    .sp-bar {{
      width: 4px;
      height: 32px;
      border-radius: 99px;
      background: #30d158;
    }}
    .sector-popup.green .sp-bar {{ background: #30d158; box-shadow: 0 0 12px rgba(48, 209, 88, 0.75); }}
    .sector-popup.purple .sp-bar {{ background: #bf5af2; box-shadow: 0 0 12px rgba(191, 90, 242, 0.8); }}
    .sector-popup.yellow .sp-bar {{ background: #ffd60a; box-shadow: 0 0 12px rgba(255, 214, 10, 0.7); }}
    .sp-eyebrow {{
      font-size: 9.5px;
      font-weight: 800;
      letter-spacing: 0.12em;
      text-transform: uppercase;
      color: var(--muted);
    }}
    .sp-status {{
      font-size: 10px;
      font-weight: 800;
      letter-spacing: 0.08em;
      margin-top: 2px;
    }}
    .sector-popup.green .sp-status {{ color: #30d158; }}
    .sector-popup.purple .sp-status {{ color: #da8fff; }}
    .sector-popup.yellow .sp-status {{ color: #ffd60a; }}
    .sp-time {{
      font-size: 24px;
      font-weight: 800;
      letter-spacing: -0.03em;
      color: var(--ink);
      line-height: 1;
    }}
    .sp-delta {{
      font-size: 11px;
      font-weight: 700;
      color: var(--muted);
      padding: 3px 8px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.06);
      border: 1px solid var(--border);
    }}

    .stage-legend {{
      position: absolute;
      bottom: 11px;
      left: 16px;
      right: 16px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 8px;
      font-size: 11px;
      color: var(--muted);
      pointer-events: none;
    }}
    .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 999px; margin-right: 5px; vertical-align: middle; }}

    /* Slim Transport Bar (NO Audio Tuning Mixer UI) */
    .transport-card {{
      background: linear-gradient(180deg, rgba(26, 26, 31, 0.88) 0%, rgba(19, 19, 23, 0.96) 100%);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 11px 15px;
      display: flex;
      flex-direction: column;
      gap: 9px;
    }}
    .transport-row {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }}
    .group {{ display: flex; flex-wrap: wrap; align-items: center; gap: 7px; }}
    .scrubber {{ width: 100%; accent-color: var(--apple-blue); cursor: pointer; margin: 0; }}

    .sync-row {{
      display: none;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding-top: 8px;
      border-top: 1px solid var(--border);
      font-size: 12px;
    }}
    .sync-row.show {{ display: flex; }}
    .sync-input {{
      width: 68px;
      background: var(--subtle);
      color: var(--ink);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 4px 7px;
      font-family: ui-monospace, Menlo, monospace;
      font-weight: 700;
      text-align: right;
    }}

    /* Full-Width Time-Series Traces Panel Under Circuit Map */
    .traces-card {{
      background: linear-gradient(180deg, rgba(24, 24, 29, 0.9) 0%, rgba(16, 16, 20, 0.98) 100%);
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 13px 16px 14px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }}
    .traces-header {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }}
    .traces-title {{
      font-size: 10.5px;
      font-weight: 700;
      letter-spacing: 0.12em;
      text-transform: uppercase;
      color: var(--muted);
    }}
    .traces-legend {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 12px;
      font-size: 11px;
      color: var(--muted);
    }}
    svg.trace {{
      width: 100%;
      height: auto;
      display: block;
      cursor: pointer;
      user-select: none;
    }}
    .jump-bar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
      padding-top: 8px;
      border-top: 1px solid var(--border);
    }}
    .jump-lbl {{
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 0.1em;
      text-transform: uppercase;
      color: var(--muted);
      margin-right: 4px;
    }}
    .chip {{
      border: 1px solid var(--border);
      background: var(--elevated);
      color: var(--ink);
      font-size: 11px;
      font-weight: 700;
      padding: 4px 9px;
      border-radius: 999px;
      cursor: pointer;
      transition: border-color 120ms ease, color 120ms ease, background 120ms ease;
    }}
    .chip:hover {{ border-color: var(--accent); color: var(--accent); background: rgba(41, 151, 255, 0.1); }}
    .chip.heavy {{ border-color: rgba(255, 69, 58, 0.42); }}

    @media (max-width: 640px) {{
      .topbar {{ padding: 10px 14px; }}
      .rail {{ padding: 12px; }}
      .stage-col {{ padding: 12px; }}
      .theatre-box {{ aspect-ratio: 16 / 12.2; max-height: none; }}
      .theatre-box svg {{ padding: 48px 4px 32px; }}
      .stage-overlay-tl {{ max-width: calc(100% - 135px); }}
      .stage-eyebrow {{ font-size: 9px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
      .stage-heading {{ font-size: 13.5px; }}
      .stage-sub {{ display: none; }}
      .stage-legend {{ font-size: 10px; bottom: 8px; }}
      .stage-legend > span:last-child {{ display: none; }}
      .sector-strip {{ display: none; }}
      .sector-popup {{ top: auto; right: auto; bottom: 30px; left: 50%; transform: translateX(-50%) translateY(8px); padding: 7px 12px 7px 10px; gap: 10px; }}
      .sector-popup.show {{ transform: translateX(-50%) translateY(0); }}
      .sp-time {{ font-size: 18px; }}
    }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <span class="brand-bar"></span>
      <div>
        <div>{meta['driver']} · {meta['year']} {meta['eventName']} Pole Lap ({meta['lapTime']})</div>
        <div class="brand-sub">{meta['team']} · {meta['compound']} · Halo Telemetry + Ferrari 066/7 V6-Hybrid Synth</div>
      </div>
    </div>
    <div class="controls">
      <div class="seg" role="radiogroup" aria-label="Visual stage mode">
        <button type="button" id="mode-theatre" class="active">Telemetry Theatre</button>
        <button type="button" id="mode-local">Local Video Sync</button>
      </div>
      <a class="btn" href="https://www.youtube.com/watch?v={meta['youtubeId']}" target="_blank" rel="noopener noreferrer" style="text-decoration:none">
        Compare on YouTube ↗
      </a>
      <a class="btn" href="http://127.0.0.1:5174/" style="text-decoration:none">← Main App</a>
    </div>
  </header>

  <main class="cockpit">
    <!-- LEFT-HAND F1 HALO BROADCAST TELEMETRY COCKPIT -->
    <aside class="rail" aria-label="F1 Halo live telemetry cockpit">
      <section class="panel">
        <div class="panel-title">
          <span>F1 Halo Telemetry</span>
          <span class="tabular" id="hud-clock">0:00.00 / {meta['lapTime']}</span>
        </div>

        <!-- 15 Steering-Wheel RPM Shift LEDs -->
        <div class="leds" id="rpm-leds" aria-label="RPM shift lights"></div>

        <!-- 240° Halo Arc Gauge: Outer RPM + Inner Left Throttle + Inner Right Brake -->
        <div class="halo-wrap">
          <svg id="halo-gauge" class="halo-svg" viewBox="0 0 348 240" role="img" aria-label="F1 Halo speedometer, RPM, throttle and brake arc gauge">
            <defs>
              <linearGradient id="rpmGrad" x1="0%" y1="100%" x2="100%" y2="0%">
                <stop offset="0%" stop-color="#30d158" />
                <stop offset="55%" stop-color="#ffb340" />
                <stop offset="82%" stop-color="#ff453a" />
                <stop offset="100%" stop-color="#2997ff" />
              </linearGradient>
              <filter id="glowGreen" x="-25%" y="-25%" width="150%" height="150%">
                <feGaussianBlur stdDeviation="3.2" result="blur" />
                <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
              </filter>
              <filter id="glowRed" x="-25%" y="-25%" width="150%" height="150%">
                <feGaussianBlur stdDeviation="3.8" result="blur" />
                <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
              </filter>
            </defs>

            <!-- Dynamic ticks & labels layer populated via JS -->
            <g id="halo-ticks"></g>

            <!-- Outer RPM Halo Track + Active Sweep (center 174,154 r=118, 150°->390°) -->
            <path id="halo-rpm-bg" fill="none" stroke="#222229" stroke-width="14" stroke-linecap="round" />
            <path id="halo-rpm-fill" fill="none" stroke="url(#rpmGrad)" stroke-width="14" stroke-linecap="round" />

            <!-- Inner Left Throttle Arc (r=96, 150°->262° clockwise upward) -->
            <path id="halo-thr-bg" fill="none" stroke="#1e2420" stroke-width="8.5" stroke-linecap="round" />
            <path id="halo-thr-fill" fill="none" stroke="#30d158" stroke-width="8.5" stroke-linecap="round" filter="url(#glowGreen)" />

            <!-- Inner Right Brake Arc (r=96, 30°->278° counter-clockwise upward) -->
            <path id="halo-brk-bg" fill="none" stroke="#281d1e" stroke-width="8.5" stroke-linecap="round" />
            <path id="halo-brk-fill" fill="none" stroke="#ff453a" stroke-width="8.5" stroke-linecap="round" filter="url(#glowRed)" />

            <!-- Subtle inner halo hairline ring -->
            <circle cx="174" cy="154" r="80" fill="rgba(0,0,0,0.28)" stroke="rgba(255,255,255,0.06)" stroke-width="1" />

            <!-- Center Digital Speedometer & RPM Readout -->
            <text id="hud-speed" x="174" y="150" text-anchor="middle" fill="#f5f5f7" font-size="56" font-weight="800" letter-spacing="-2.2" class="tabular">0</text>
            <text x="174" y="171" text-anchor="middle" fill="#98989d" font-size="10.5" font-weight="700" letter-spacing="2.4">KM/H</text>
            <text id="hud-rpm-pill" x="174" y="194" text-anchor="middle" fill="#2997ff" font-size="11.5" font-weight="700" class="tabular">0 RPM · 0 Hz</text>

            <!-- Inner Arc Anchor Labels (cleanly tucked inward away from 5k & 13k outer ticks) -->
            <text x="116" y="232" text-anchor="middle" fill="#30d158" font-size="9.5" font-weight="800" letter-spacing="1.2">THROTTLE</text>
            <text x="232" y="232" text-anchor="middle" fill="#ff453a" font-size="9.5" font-weight="800" letter-spacing="1.2">BRAKE</text>
          </svg>
        </div>

        <!-- Sequential 1-8 Gear Ladder -->
        <div class="gear-ladder-wrap">
          <div class="gear-ladder-meta">
            <span>Sequential Gearbox</span>
            <span class="tabular" id="hud-gear-txt" style="color:var(--ink)">GEAR -</span>
          </div>
          <div class="gear-ladder" id="gear-ladder" aria-label="Sequential gear indicator 1 through 8"></div>
        </div>

        <!-- Throttle / Brake Precision Readout Tiles -->
        <div class="pedal-tiles">
          <div class="pedal-tile">
            <div class="pedal-head">
              <span style="color:var(--fast)">Throttle</span>
              <span class="pedal-val tabular" id="hud-thr">0%</span>
            </div>
            <div class="bar-track">
              <div id="bar-thr" class="bar-fill" style="width:0%;background:#30d158"></div>
            </div>
          </div>
          <div class="pedal-tile">
            <div class="pedal-head">
              <span style="color:var(--slow)">Brake</span>
              <span class="pedal-val tabular" id="hud-brk-txt" style="color:var(--muted)">0</span>
            </div>
            <div id="hud-brk" class="brake-status">OFF</div>
          </div>
        </div>
      </section>

      <!-- 2-D 360° G-Force Vector Card (Friction Circle + Centered Longitudinal & Lateral) -->
      <section class="panel" style="padding:12px 14px">
        <div class="panel-title" style="margin-bottom:8px">
          <span>2-D G-Force Vector (360°)</span>
          <span id="g-state-badge" class="g-state">COASTING</span>
        </div>

        <div class="g2d-layout">
          <svg id="g-circle" class="g-circle-svg" viewBox="0 0 164 164" role="img" aria-label="360-degree 2D friction circle G-force meter">
            <defs>
              <filter id="glowGVec" x="-40%" y="-40%" width="180%" height="180%">
                <feGaussianBlur stdDeviation="2.6" result="blur" />
                <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
              </filter>
            </defs>
            <!-- Concentric radar rings (5.5g, 4g, 2g) + crosshairs centered at (82, 82) -->
            <circle cx="82" cy="82" r="62" fill="rgba(0,0,0,0.44)" stroke="rgba(255,255,255,0.14)" stroke-width="1" />
            <circle cx="82" cy="82" r="45.1" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="1" stroke-dasharray="2 3" />
            <circle cx="82" cy="82" r="22.5" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="1" stroke-dasharray="2 3" />
            <line x1="20" y1="82" x2="144" y2="82" stroke="rgba(255,255,255,0.12)" stroke-width="1" />
            <line x1="82" y1="20" x2="82" y2="144" stroke="rgba(255,255,255,0.12)" stroke-width="1" />

            <!-- Ring scale hint (2g / 4g) -->
            <text x="85" y="61" fill="rgba(255,255,255,0.28)" font-size="7.5" font-weight="700">2g</text>
            <text x="85" y="39" fill="rgba(255,255,255,0.28)" font-size="7.5" font-weight="700">4g</text>

            <!-- Cardinal direction labels -->
            <text x="82" y="13" text-anchor="middle" fill="#30d158" font-size="8.5" font-weight="800" letter-spacing="0.8">ACC</text>
            <text x="82" y="159" text-anchor="middle" fill="#ff453a" font-size="8.5" font-weight="800" letter-spacing="0.8">BRK</text>
            <text x="9" y="85" text-anchor="middle" fill="#da8fff" font-size="9" font-weight="800">L</text>
            <text x="155" y="85" text-anchor="middle" fill="#da8fff" font-size="9" font-weight="800">R</text>

            <!-- Full-lap friction envelope scatter layer -->
            <g id="g-envelope"></g>
            <!-- Recent 0.5s G-vector comet trail -->
            <polyline id="g-trail" points="" fill="none" stroke="#ffb340" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" opacity="0.72" />
            <!-- Live 360° magnitude & direction vector arrow + dot -->
            <line id="g-vec-line" x1="82" y1="82" x2="82" y2="82" stroke="#ffb340" stroke-width="2.2" stroke-linecap="round" />
            <circle cx="82" cy="82" r="2.2" fill="rgba(245,245,247,0.75)" />
            <circle id="g-vec-glow" cx="82" cy="82" r="7.5" fill="#ffb340" opacity="0.32" filter="url(#glowGVec)" />
            <circle id="g-vec-dot" cx="82" cy="82" r="4.2" fill="#ffb340" stroke="#ffffff" stroke-width="1.6" />
          </svg>

          <div class="g2d-readouts">
            <div class="g-vec-hero tabular">
              <div>
                <div style="font-size:9px;font-weight:700;letter-spacing:0.1em;text-transform:uppercase;color:var(--muted);margin-bottom:2px">Resultant |g|</div>
                <div class="g-big" id="hud-gmag">0.00 g</div>
              </div>
              <span class="g-angle" id="hud-gdeg">0°</span>
            </div>

            <!-- Centered 0 g Longitudinal (ax) -->
            <div class="g-bar-block">
              <div class="g-bar-meta tabular">
                <span>Longitudinal aₓ</span>
                <strong id="hud-ax">0.00 g</strong>
              </div>
              <div class="g-meter-track" aria-label="Symmetrical longitudinal G-force bar centered at 0 g">
                <div class="g-tick-q1"></div>
                <div class="g-tick-q3"></div>
                <div class="g-zero"></div>
                <div id="g-neg" class="g-fill-neg" style="width:0%"></div>
                <div id="g-pos" class="g-fill-pos" style="width:0%"></div>
              </div>
              <div class="g-axis-labels tabular">
                <span>-5.5g</span><span>0g</span><span>+5.5g</span>
              </div>
            </div>

            <!-- Centered 0 g Lateral (ay) -->
            <div class="g-bar-block">
              <div class="g-bar-meta tabular">
                <span>Lateral aᵧ</span>
                <strong id="hud-ay" style="color:#da8fff">0.00 g</strong>
              </div>
              <div class="g-meter-track" aria-label="Symmetrical lateral G-force bar centered at 0 g">
                <div class="g-tick-q1"></div>
                <div class="g-tick-q3"></div>
                <div class="g-zero"></div>
                <div id="glat-neg" class="g-lat-neg" style="width:0%"></div>
                <div id="glat-pos" class="g-lat-pos" style="width:0%"></div>
              </div>
              <div class="g-axis-labels tabular">
                <span>5.5g L</span><span>0g</span><span>5.5g R</span>
              </div>
            </div>
          </div>
        </div>

        <div class="g-peaks tabular">
          <span>Brk <strong id="peak-brk" style="color:var(--slow)">--</strong></span>
          <span>Lat <strong id="peak-lat" style="color:#da8fff">--</strong></span>
          <span>|g| <strong id="peak-mag" style="color:var(--med)">--</strong></span>
        </div>
      </section>

      <!-- Active Corner Callout & Lap Progress -->
      <section class="panel">
        <div class="panel-title">
          <span>Active Corner &amp; Track Position</span>
          <span class="tabular" id="hud-pct">0%</span>
        </div>

        <div id="corner-banner" class="corner-banner">
          <div>
            <div class="corner-title" id="c-title">Start / Finish Straight</div>
            <div class="corner-sub" id="c-sub">Press Play (or Spacebar) to launch replay</div>
          </div>
          <div class="corner-stat tabular" id="c-stat"></div>
        </div>

        <div class="lap-progress">
          <div class="lap-progress-meta tabular">
            <span>Lap Distance</span>
            <span><strong style="color:var(--ink)" id="hud-dist">0 m</strong> / {meta['trackLengthM']:.0f} m</span>
          </div>
          <div class="bar-track">
            <div id="bar-dist" class="bar-fill" style="width:0%;background:var(--accent)"></div>
          </div>
        </div>
      </section>
    </aside>

    <!-- RIGHT-HAND MAIN COLUMN: CIRCUIT THEATRE + SLIM TRANSPORT + FULL-WIDTH TRACES -->
    <section class="stage-col">
      <div class="theatre-box" id="theatre-box">
        <svg id="stage-map" viewBox="0 0 920 490" role="img" aria-label="Bahrain International Circuit live telemetry replay"></svg>
        <video id="local-video" controls playsinline></video>

        <div class="stage-overlay-tl" id="stage-overlay-tl">
          <span class="stage-eyebrow">Bahrain International Circuit · 5.412 km · 15 Turns</span>
          <span class="stage-heading">Charles Leclerc — 2022 Pole Lap Replay</span>
          <span class="stage-sub" id="stage-corner-detail">Press Play (or Spacebar) for live circuit replay + Ferrari 066/7 V6-hybrid audio</span>
        </div>

        <div class="stage-overlay-tr" id="stage-overlay-tr">
          <span class="synth-pill tabular" id="synth-status-pill">V6 Audio · Ready</span>
          <div class="sector-strip tabular" id="sector-strip" aria-label="Live FIA sector split times"></div>
        </div>

        <!-- F1 Broadcast Sector-Cross Pop-Up -->
        <div class="sector-popup" id="sector-popup" role="status" aria-live="polite">
          <span class="sp-bar"></span>
          <div>
            <div class="sp-eyebrow" id="sp-eyebrow">SECTOR 1 COMPLETE</div>
            <div class="sp-status" id="sp-status">PERSONAL BEST</div>
          </div>
          <div class="sp-time tabular" id="sp-time">29.115</div>
          <span class="sp-delta tabular" id="sp-delta">+0.145s</span>
        </div>

        <div class="stage-legend" id="stage-legend">
          <div>
            <span style="margin-right:12px"><span class="dot" style="background:#ff453a"></span>Slow &lt;130</span>
            <span style="margin-right:12px"><span class="dot" style="background:#ffb340"></span>Med 130–210</span>
            <span style="margin-right:12px"><span class="dot" style="background:#30d158"></span>Fast &gt;210</span>
            <span><span class="dot" style="background:#2997ff"></span>Straight &gt;275 km/h</span>
          </div>
          <span>Click any turn badge on the map to jump directly into that corner</span>
        </div>
      </div>

      <input type="file" id="file-input" accept="video/*" style="display:none" />

      <!-- Slim Transport Bar (Clean Sound ON/OFF Toggle — No Audio Mixer UI) -->
      <div class="transport-card">
        <div class="transport-row">
          <div class="group">
            <button type="button" class="btn primary" id="play-btn">▶ Play</button>
            <button type="button" class="btn" id="reset-btn">↺ Reset</button>
            <button type="button" class="btn sound-on" id="audio-toggle">🔊 Sound: ON</button>
            <span style="color:var(--muted);font-size:11.5px;margin-left:6px">Speed:</span>
            <button type="button" class="btn rate-btn" data-rate="0.25">0.25×</button>
            <button type="button" class="btn rate-btn" data-rate="0.5">0.5×</button>
            <button type="button" class="btn rate-btn primary" data-rate="1">1×</button>
          </div>
          <span class="tabular" id="time-lbl" style="font-size:12.5px;font-weight:700;color:var(--ink)">0:00.00 / {meta['lapTime']}</span>
        </div>

        <input type="range" id="scrubber" class="scrubber" min="0" max="{meta['lapDurationSec']}" step="0.05" value="0" aria-label="Lap timeline scrubber" />

        <!-- Optional Local Video Sync Row (shown only in Local Video mode) -->
        <div class="sync-row" id="sync-row">
          <div class="group">
            <strong>Local Video Sync Offset:</strong>
            <button type="button" class="btn" id="nudge-m05">-0.5s</button>
            <button type="button" class="btn" id="nudge-m01">-0.1s</button>
            <input type="number" step="0.1" id="offset-input" class="sync-input" value="7.0" />
            <span style="color:var(--muted)">s</span>
            <button type="button" class="btn" id="nudge-p01">+0.1s</button>
            <button type="button" class="btn" id="nudge-p05">+0.5s</button>
          </div>
          <div class="group">
            <button type="button" class="btn primary" id="mark-sf-btn">Mark S/F Line Now</button>
            <button type="button" class="btn" id="pick-file-btn">Choose Local Video…</button>
          </div>
        </div>
      </div>

      <!-- Full-Width Click-to-Seek Time-Series Traces Under Track Map -->
      <section class="traces-card" aria-label="Full-width telemetry time-series traces">
        <div class="traces-header">
          <span class="traces-title">Time-Series Telemetry (Click Anywhere to Seek)</span>
          <div class="traces-legend">
            <span><span class="dot" style="background:#2997ff"></span>Speed (km/h)</span>
            <span><span class="dot" style="background:#30d158"></span>Throttle (%)</span>
            <span><span class="dot" style="background:#ff453a"></span>Brake</span>
            <span><span class="dot" style="background:#ffb340"></span>Longitudinal aₓ</span>
            <span><span class="dot" style="background:#bf5af2"></span>Lateral aᵧ (L− / R+) · 0 g centered</span>
          </div>
        </div>

        <svg id="trace-stack" class="trace" viewBox="0 0 960 258" role="img" aria-label="Speed, throttle, brake, and centered longitudinal G-force traces"></svg>

        <div class="jump-bar">
          <span class="jump-lbl">Jump to Braking Zones</span>
          <div id="jump-chips" style="display:flex;flex-wrap:wrap;gap:6px"></div>
        </div>
      </section>
    </section>
  </main>

  <script>
    const DATA = {data_json};
    const samples = DATA.samples;
    const corners = DATA.corners;
    const sectors = DATA.sectors || [];
    const LAP_DUR = DATA.meta.lapDurationSec;

    const GEAR_RATIOS = DATA.meta.gearRatios || {{ "1": 108, "2": 87.86, "3": 76.96, "4": 64.26, "5": 54.02, "6": 46.16, "7": 40.32, "8": 35.63 }};

    let activeMode = "theatre"; // "theatre" | "local"
    let playing = false;
    let lapTime = 0;
    let playbackRate = 1.0;
    let lapOffsetSec = 7.0;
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

    // Build 15 steering-wheel RPM LEDs
    const ledsWrap = document.getElementById("rpm-leds");
    const ledEls = [];
    for (let i = 0; i < 15; i++) {{
      const d = document.createElement("div");
      d.className = "led";
      ledsWrap.appendChild(d);
      ledEls.push(d);
    }}

    // Build 1-8 Sequential Gear Ladder
    const gearLadderWrap = document.getElementById("gear-ladder");
    const gearCells = [];
    for (let g = 1; g <= 8; g++) {{
      const cell = document.createElement("div");
      cell.className = "gear-cell tabular";
      cell.textContent = String(g);
      gearLadderWrap.appendChild(cell);
      gearCells.push(cell);
    }}

    // Build 240° F1 Halo Arc Gauge Geometry
    const HALO_CX = 174, HALO_CY = 154;
    const HALO_R_RPM = 118, HALO_R_PED = 96;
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

    const haloRpmD = describeArc(HALO_CX, HALO_CY, HALO_R_RPM, 150, 390, 1);
    const haloRpmLen = HALO_R_RPM * ((240 * Math.PI) / 180);
    const haloRpmBg = document.getElementById("halo-rpm-bg");
    const haloRpmFill = document.getElementById("halo-rpm-fill");
    haloRpmBg.setAttribute("d", haloRpmD);
    haloRpmFill.setAttribute("d", haloRpmD);
    haloRpmFill.setAttribute("stroke-dasharray", haloRpmLen.toFixed(2));
    haloRpmFill.setAttribute("stroke-dashoffset", haloRpmLen.toFixed(2));

    // Inner Left Throttle Arc: 150° -> 262° clockwise (112° sweep)
    const haloThrD = describeArc(HALO_CX, HALO_CY, HALO_R_PED, 150, 262, 1);
    const haloPedLen = HALO_R_PED * ((112 * Math.PI) / 180);
    const haloThrBg = document.getElementById("halo-thr-bg");
    const haloThrFill = document.getElementById("halo-thr-fill");
    haloThrBg.setAttribute("d", haloThrD);
    haloThrFill.setAttribute("d", haloThrD);
    haloThrFill.setAttribute("stroke-dasharray", haloPedLen.toFixed(2));
    haloThrFill.setAttribute("stroke-dashoffset", haloPedLen.toFixed(2));

    // Inner Right Brake Arc: 390° (30°) -> 278° counter-clockwise (112° sweep)
    const haloBrkD = describeArc(HALO_CX, HALO_CY, HALO_R_PED, 390, 278, 0);
    const haloBrkBg = document.getElementById("halo-brk-bg");
    const haloBrkFill = document.getElementById("halo-brk-fill");
    haloBrkBg.setAttribute("d", haloBrkD);
    haloBrkFill.setAttribute("d", haloBrkD);
    haloBrkFill.setAttribute("stroke-dasharray", haloPedLen.toFixed(2));
    haloBrkFill.setAttribute("stroke-dashoffset", haloPedLen.toFixed(2));

    // RPM scale tick marks (5k -> 13k) outside the Halo arc
    const haloTicks = document.getElementById("halo-ticks");
    for (let k = 5; k <= 13; k++) {{
      const frac = (k - 5) / 8;
      const deg = 150 + frac * 240;
      const isMajor = k % 2 === 1;
      const p1 = polarToXY(HALO_CX, HALO_CY, HALO_R_RPM + 9, deg);
      const p2 = polarToXY(HALO_CX, HALO_CY, HALO_R_RPM + (isMajor ? 15 : 12), deg);
      el("line", {{
        x1: p1.x.toFixed(1), y1: p1.y.toFixed(1),
        x2: p2.x.toFixed(1), y2: p2.y.toFixed(1),
        stroke: k >= 12 ? "#ff453a" : "rgba(255,255,255,0.28)",
        "stroke-width": isMajor ? 1.6 : 1,
      }}, haloTicks);
      if (isMajor) {{
        const pl = polarToXY(HALO_CX, HALO_CY, HALO_R_RPM + 24, deg);
        const lbl = el("text", {{
          x: pl.x.toFixed(1),
          y: (pl.y + 3.5).toFixed(1),
          "text-anchor": "middle",
          "font-size": 10,
          "font-weight": 700,
          fill: k >= 12 ? "#ff453a" : "#8e8e93",
        }}, haloTicks);
        lbl.textContent = `${{k}}k`;
      }}
    }}

    // Compute lap peak 2-D G-forces + populate subtle full-lap friction envelope on 360° circle
    const G_LIMIT = 5.5; // Symmetrical -5.5g to +5.5g with 0g dead-center!
    const GC_C = 82, GC_R = 62;
    const gToCircle = (axVal, ayVal) => {{
      const mag = Math.hypot(axVal, ayVal);
      const scale = mag > G_LIMIT ? G_LIMIT / mag : 1.0;
      return {{
        cx: GC_C + ((ayVal * scale) / G_LIMIT) * GC_R,
        cy: GC_C - ((axVal * scale) / G_LIMIT) * GC_R,
      }};
    }};

    let lapMinAx = 0, lapMaxLat = 0, lapMaxMag = 0;
    const gEnvGroup = document.getElementById("g-envelope");
    for (let i = 0; i < samples.length; i++) {{
      const s = samples[i];
      if (s.ax < lapMinAx) lapMinAx = s.ax;
      if (Math.abs(s.ay || 0) > lapMaxLat) lapMaxLat = Math.abs(s.ay || 0);
      if ((s.gmag || 0) > lapMaxMag) lapMaxMag = s.gmag || 0;
      if (i % 3 === 0) {{
        const pt = gToCircle(s.ax, s.ay || 0);
        el("circle", {{ cx: pt.cx.toFixed(1), cy: pt.cy.toFixed(1), r: 1.15, fill: "rgba(255,255,255,0.13)" }}, gEnvGroup);
      }}
    }}
    document.getElementById("peak-brk").textContent = `${{lapMinAx.toFixed(2)}}g`;
    document.getElementById("peak-lat").textContent = `${{lapMaxLat.toFixed(2)}}g`;
    document.getElementById("peak-mag").textContent = `${{lapMaxMag.toFixed(2)}}g`;

    // Build Wide Bahrain Circuit Stage SVG
    const stageSvg = document.getElementById("stage-map");
    let trailPath, carPulse, carGlow, carCore, cornerNodes = {{}}, sectorNodes = {{}};
    const FIA_HEX = {{ green: "#30d158", purple: "#bf5af2", yellow: "#ffd60a" }};
    {{
      const speedColor = (s) => s < 130 ? "#ff453a" : s <= 210 ? "#ffb340" : s <= 275 ? "#30d158" : "#2997ff";
      const allPts = samples.map((p) => `${{p.x}},${{p.y}}`).join(" ");
      el("polyline", {{ points: allPts, fill: "none", stroke: "#1f1f24", "stroke-width": 16, "stroke-linecap": "round", "stroke-linejoin": "round" }}, stageSvg);
      for (let i = 0; i < samples.length - 1; i++) {{
        const p = samples[i], q = samples[i + 1];
        el("line", {{ x1: p.x, y1: p.y, x2: q.x, y2: q.y, stroke: speedColor(p.spd), "stroke-width": 5.5, opacity: 0.45, "stroke-linecap": "round" }}, stageSvg);
      }}
      trailPath = el("polyline", {{ points: "", fill: "none", stroke: "#ffffff", "stroke-width": 4.2, "stroke-linecap": "round", "stroke-linejoin": "round", opacity: 0.92 }}, stageSvg);

      // FIA Sector Timing Beams & Clickable S1 / S2 Outward Badges on Track Map
      sectors.forEach((sec) => {{
        const col = FIA_HEX[sec.status] || "#ffffff";
        const g = el("g", {{ style: "cursor:pointer" }}, stageSvg);
        g.addEventListener("click", () => seekTo(Math.max(0, sec.tEnd - 1.8)));
        // Perpendicular timing beam across asphalt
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
          const pillBg = el("rect", {{
            x: sec.lx - 15, y: sec.ly - 10, width: 30, height: 20, rx: 10,
            fill: "#111115", stroke: col, "stroke-width": 1.6,
          }}, g);
          const pillTxt = el("text", {{
            x: sec.lx, y: sec.ly + 3.5, "text-anchor": "middle",
            "font-size": 9.5, "font-weight": 800, fill: col,
          }}, g);
          pillTxt.textContent = sec.label;
          sectorNodes[sec.num] = {{ beam, beamGlow, pillBg, col }};
        }} else {{
          sectorNodes[sec.num] = {{ beam, beamGlow, pillBg: null, col }};
        }}
      }});

      el("circle", {{ cx: samples[0].x, cy: samples[0].y, r: 7, fill: "#09090b", stroke: "#ffffff", "stroke-width": 2.5 }}, stageSvg);
      const sfLbl = el("text", {{ x: samples[0].x + 12, y: samples[0].y + 4, "font-size": 11, "font-weight": 800, fill: "#f5f5f7" }}, stageSvg);
      sfLbl.textContent = "S/F · S3";

      const regColor = {{ slow: "#ff453a", medium: "#ffb340", fast: "#30d158" }};
      corners.forEach((c) => {{
        const g = el("g", {{ style: "cursor:pointer" }}, stageSvg);
        g.addEventListener("click", () => seekTo(Math.max(0, c.tTrigger - 0.8)));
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

    // Build Top-Right Live FIA Sector Timing Pills (Click any sector to preview crossing)
    const secStripDiv = document.getElementById("sector-strip");
    const secPillEls = {{}};
    sectors.forEach((sec) => {{
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sec-pill";
      btn.title = `Jump to end of Sector ${{sec.num}} (${{sec.duration.toFixed(3)}}s)`;
      btn.innerHTML = `<span class="sec-tag">${{sec.label}}</span><span class="sec-val">--.---</span>`;
      btn.addEventListener("click", () => seekTo(sec.num < 3 ? Math.max(0, sec.tEnd - 1.5) : Math.max(0, LAP_DUR - 1.8)));
      secStripDiv.appendChild(btn);
      secPillEls[sec.num] = {{ btn, val: btn.querySelector(".sec-val") }};
    }});

    // Build Full-Width Time-Series Traces SVG Underneath Track Map (960 x 258)
    const traceSvg = document.getElementById("trace-stack");
    const TW = 960, TP = {{ l: 78, r: 14 }};
    const tx = (t) => TP.l + (t / LAP_DUR) * (TW - TP.l - TP.r);
    let playheadLine, phDotSpd, phDotThr, phDotAx, phDotAy;
    const sy = (v) => 84 - (Math.max(0, Math.min(340, v)) / 340) * 68;
    const py = (v) => 144 - (Math.max(0, Math.min(100, v)) / 100) * 44;
    const ay = (v) => 200 - (Math.max(-G_LIMIT, Math.min(G_LIMIT, v)) / G_LIMIT) * 38; // 162 (+5.5g) .. 200 (0g) .. 238 (-5.5g)
    {{
      // Vertical time gridlines every 15s
      for (let ts = 0; ts <= 90; ts += 15) {{
        const gx = tx(ts);
        el("line", {{ x1: gx, y1: 14, x2: gx, y2: 240, stroke: "rgba(255,255,255,0.05)", "stroke-width": 1 }}, traceSvg);
        el("text", {{ x: gx, y: 254, "text-anchor": "middle", "font-size": 10, "font-weight": 600, fill: "#8e8e93" }}, traceSvg).textContent = ts + "s";
      }}

      // FIA Sector 1 & Sector 2 boundary lines across all 3 traces
      sectors.filter((sec) => sec.num < 3).forEach((sec) => {{
        const sx = tx(sec.tEnd);
        const col = FIA_HEX[sec.status] || "#ffffff";
        el("line", {{ x1: sx, y1: 14, x2: sx, y2: 240, stroke: col, "stroke-width": 1.2, "stroke-dasharray": "4 3", opacity: 0.55 }}, traceSvg);
        const sl = el("text", {{ x: sx + 4, y: 234, "font-size": 8.5, "font-weight": 800, fill: col, opacity: 0.88 }}, traceSvg);
        sl.textContent = `${{sec.label}} (${{sec.duration.toFixed(2)}}s)`;
      }});

      // --- PANEL 1: SPEED (y: 16..84) ---
      el("text", {{ x: 4, y: 54, "font-size": 9.5, fill: "#2997ff", "font-weight": 800, "letter-spacing": "0.06em" }}, traceSvg).textContent = "KM/H";
      [300, 210, 130].forEach((spdRef) => {{
        const ry = sy(spdRef);
        el("line", {{ x1: TP.l, y1: ry, x2: TW - TP.r, y2: ry, stroke: "rgba(255,255,255,0.07)", "stroke-dasharray": "3 4" }}, traceSvg);
        el("text", {{ x: TP.l - 8, y: ry + 3, "text-anchor": "end", "font-size": 9, fill: "#8e8e93" }}, traceSvg).textContent = spdRef;
      }});
      el("line", {{ x1: TP.l, y1: 84, x2: TW - TP.r, y2: 84, stroke: "rgba(255,255,255,0.14)" }}, traceSvg);

      // Heavy-braking shaded bands + Turn labels
      corners.forEach((c) => {{
        if (c.isHeavyBraking) {{
          const bx = tx(c.tTrigger);
          const bw = Math.max(4, tx(c.tMin) - bx);
          el("rect", {{ x: bx, y: 16, width: bw, height: 68, fill: "rgba(255,69,58,0.15)", rx: 2 }}, traceSvg);
          const tLbl = el("text", {{ x: bx + bw / 2, y: 12, "text-anchor": "middle", "font-size": 9, "font-weight": 800, fill: "#ff6961" }}, traceSvg);
          tLbl.textContent = "T" + c.id;
        }}
      }});

      const spdPts = samples.map((s) => `${{tx(s.t).toFixed(1)}},${{sy(s.spd).toFixed(1)}}`).join(" ");
      const spdArea = `${{tx(samples[0].t).toFixed(1)}},84 ${{spdPts}} ${{tx(samples[samples.length - 1].t).toFixed(1)}},84`;
      el("polygon", {{ points: spdArea, fill: "rgba(41,151,255,0.11)" }}, traceSvg);
      el("polyline", {{ points: spdPts, fill: "none", stroke: "#2997ff", "stroke-width": 2, "stroke-linejoin": "round" }}, traceSvg);

      // --- PANEL 2: PEDALS (y: 100..144) ---
      el("text", {{ x: 4, y: 126, "font-size": 9.5, fill: "#30d158", "font-weight": 800, "letter-spacing": "0.06em" }}, traceSvg).textContent = "PEDAL";
      el("text", {{ x: TP.l - 8, y: 103, "text-anchor": "end", "font-size": 9, fill: "#8e8e93" }}, traceSvg).textContent = "100";
      el("text", {{ x: TP.l - 8, y: 146, "text-anchor": "end", "font-size": 9, fill: "#8e8e93" }}, traceSvg).textContent = "0";
      el("line", {{ x1: TP.l, y1: 100, x2: TW - TP.r, y2: 100, stroke: "rgba(255,255,255,0.06)", "stroke-dasharray": "3 4" }}, traceSvg);
      el("line", {{ x1: TP.l, y1: 144, x2: TW - TP.r, y2: 144, stroke: "rgba(255,255,255,0.14)" }}, traceSvg);

      const thrPts = samples.map((s) => `${{tx(s.t).toFixed(1)}},${{py(s.thr).toFixed(1)}}`).join(" ");
      const thrArea = `${{tx(samples[0].t).toFixed(1)}},144 ${{thrPts}} ${{tx(samples[samples.length - 1].t).toFixed(1)}},144`;
      el("polygon", {{ points: thrArea, fill: "rgba(48,209,88,0.10)" }}, traceSvg);
      el("polyline", {{ points: thrPts, fill: "none", stroke: "#30d158", "stroke-width": 1.7 }}, traceSvg);

      const brkPts = samples.map((s) => `${{tx(s.t).toFixed(1)}},${{py(s.brk * 100).toFixed(1)}}`).join(" ");
      const brkArea = `${{tx(samples[0].t).toFixed(1)}},144 ${{brkPts}} ${{tx(samples[samples.length - 1].t).toFixed(1)}},144`;
      el("polygon", {{ points: brkArea, fill: "rgba(255,69,58,0.18)" }}, traceSvg);
      el("polyline", {{ points: brkPts, fill: "none", stroke: "#ff453a", "stroke-width": 1.6 }}, traceSvg);

      // --- PANEL 3: CENTERED SYMMETRICAL 2-D G-FORCE (a_x & a_y, y: 162..238, 0g at exact y=200) ---
      const ay0 = ay(0);
      el("text", {{ x: 4, y: 203, "font-size": 9.5, fill: "#ffb340", "font-weight": 800, "letter-spacing": "0.06em" }}, traceSvg).textContent = "G-2D";
      el("rect", {{ x: TP.l, y: 162, width: TW - TP.l - TP.r, height: 38, fill: "rgba(48,209,88,0.035)" }}, traceSvg);
      el("rect", {{ x: TP.l, y: 200, width: TW - TP.l - TP.r, height: 38, fill: "rgba(255,69,58,0.035)" }}, traceSvg);
      [5, 2.5, -2.5, -5].forEach((gRef) => {{
        const gy = ay(gRef);
        el("line", {{ x1: TP.l, y1: gy, x2: TW - TP.r, y2: gy, stroke: "rgba(255,255,255,0.07)", "stroke-dasharray": "3 4" }}, traceSvg);
        if (Math.abs(gRef) === 5) {{
          el("text", {{ x: TP.l - 8, y: gy + 3, "text-anchor": "end", "font-size": 9, fill: gRef > 0 ? "#30d158" : "#ff453a", "font-weight": 700 }}, traceSvg).textContent = (gRef > 0 ? "+" : "") + gRef + "g";
        }}
      }});
      // Centered 0 g bold axis line right at exact vertical midpoint
      el("line", {{ x1: TP.l, y1: ay0, x2: TW - TP.r, y2: ay0, stroke: "rgba(245,245,247,0.58)", "stroke-width": 1.2, "stroke-dasharray": "4 3" }}, traceSvg);
      el("text", {{ x: TP.l - 8, y: ay0 + 3.5, "text-anchor": "end", "font-size": 9.5, fill: "#f5f5f7", "font-weight": 800 }}, traceSvg).textContent = "0g";
      el("line", {{ x1: TP.l, y1: 238, x2: TW - TP.r, y2: 238, stroke: "rgba(255,255,255,0.14)" }}, traceSvg);

      // Clipped emerald fill above 0g and crimson fill below 0g for longitudinal ax
      const axPts = samples.map((s) => `${{tx(s.t).toFixed(1)}},${{ay(s.ax).toFixed(1)}}`).join(" ");
      const axPolyPts = `${{tx(samples[0].t).toFixed(1)}},${{ay0}} ${{axPts}} ${{tx(samples[samples.length - 1].t).toFixed(1)}},${{ay0}}`;
      const defs = el("defs", {{}}, traceSvg);
      const cpPos = el("clipPath", {{ id: "gPosClip" }}, defs);
      el("rect", {{ x: TP.l, y: 158, width: TW - TP.l - TP.r, height: ay0 - 158 }}, cpPos);
      const cpNeg = el("clipPath", {{ id: "gNegClip" }}, defs);
      el("rect", {{ x: TP.l, y: ay0, width: TW - TP.l - TP.r, height: 242 - ay0 }}, cpNeg);

      el("polygon", {{ points: axPolyPts, fill: "rgba(48,209,88,0.22)", "clip-path": "url(#gPosClip)" }}, traceSvg);
      el("polygon", {{ points: axPolyPts, fill: "rgba(255,69,58,0.22)", "clip-path": "url(#gNegClip)" }}, traceSvg);
      // Lateral G-force trace (violet #bf5af2, L- / R+ centered at 0g)
      const ayPts = samples.map((s) => `${{tx(s.t).toFixed(1)}},${{ay(s.ay || 0).toFixed(1)}}`).join(" ");
      el("polyline", {{ points: ayPts, fill: "none", stroke: "#bf5af2", "stroke-width": 1.75, "stroke-linejoin": "round", opacity: 0.92 }}, traceSvg);
      // Longitudinal G-force trace (amber #ffb340)
      el("polyline", {{ points: axPts, fill: "none", stroke: "#ffb340", "stroke-width": 1.65, "stroke-linejoin": "round" }}, traceSvg);

      // Luminous playhead + live sample tracking dots
      playheadLine = el("line", {{ x1: TP.l, y1: 12, x2: TP.l, y2: 240, stroke: "#ffffff", "stroke-width": 1.8, opacity: 0.9 }}, traceSvg);
      phDotSpd = el("circle", {{ cx: TP.l, cy: sy(samples[0].spd), r: 4, fill: "#2997ff", stroke: "#ffffff", "stroke-width": 1.5 }}, traceSvg);
      phDotThr = el("circle", {{ cx: TP.l, cy: py(samples[0].thr), r: 3.5, fill: "#30d158", stroke: "#ffffff", "stroke-width": 1.2 }}, traceSvg);
      phDotAy = el("circle", {{ cx: TP.l, cy: ay(samples[0].ay || 0), r: 3.8, fill: "#bf5af2", stroke: "#ffffff", "stroke-width": 1.4 }}, traceSvg);
      phDotAx = el("circle", {{ cx: TP.l, cy: ay(samples[0].ax), r: 3.8, fill: "#ffb340", stroke: "#ffffff", "stroke-width": 1.4 }}, traceSvg);

      traceSvg.addEventListener("click", (e) => {{
        const r = traceSvg.getBoundingClientRect();
        const sx = ((e.clientX - r.left) / r.width) * TW;
        const frac = Math.max(0, Math.min(1, (sx - TP.l) / (TW - TP.l - TP.r)));
        seekTo(frac * LAP_DUR);
      }});
    }}

    // Corner jump chips
    const chipsDiv = document.getElementById("jump-chips");
    corners.filter((c) => c.isHeavyBraking || c.id === "10" || c.id === "15").forEach((c) => {{
      const b = document.createElement("button");
      b.type = "button";
      b.className = "chip" + (c.isHeavyBraking ? " heavy" : "");
      b.textContent = `Turn ${{c.id}}${{c.brakeDecelG ? ' · ' + c.brakeDecelG.toFixed(1) + 'g' : ''}}`;
      b.addEventListener("click", () => seekTo(Math.max(0, c.tTrigger - 1.0)));
      chipsDiv.appendChild(b);
    }});

    // DOM refs
    const theatreBox = document.getElementById("theatre-box");
    const hudClock = document.getElementById("hud-clock");
    const hudSpeed = document.getElementById("hud-speed");
    const hudRpmPill = document.getElementById("hud-rpm-pill");
    const hudGearTxt = document.getElementById("hud-gear-txt");
    const hudDist = document.getElementById("hud-dist");
    const hudPct = document.getElementById("hud-pct");
    const barDist = document.getElementById("bar-dist");
    const hudThr = document.getElementById("hud-thr");
    const barThr = document.getElementById("bar-thr");
    const hudBrk = document.getElementById("hud-brk");
    const hudBrkTxt = document.getElementById("hud-brk-txt");
    const hudAx = document.getElementById("hud-ax");
    const hudAy = document.getElementById("hud-ay");
    const hudGmag = document.getElementById("hud-gmag");
    const hudGdeg = document.getElementById("hud-gdeg");
    const gStateBadge = document.getElementById("g-state-badge");
    const gNeg = document.getElementById("g-neg");
    const gPos = document.getElementById("g-pos");
    const gLatNeg = document.getElementById("glat-neg");
    const gLatPos = document.getElementById("glat-pos");
    const gTrail = document.getElementById("g-trail");
    const gVecLine = document.getElementById("g-vec-line");
    const gVecGlow = document.getElementById("g-vec-glow");
    const gVecDot = document.getElementById("g-vec-dot");
    const cBanner = document.getElementById("corner-banner");
    const cTitle = document.getElementById("c-title");
    const cSub = document.getElementById("c-sub");
    const cStat = document.getElementById("c-stat");
    const stageDetail = document.getElementById("stage-corner-detail");
    const synthPill = document.getElementById("synth-status-pill");
    const sectorPopup = document.getElementById("sector-popup");
    const spEyebrow = document.getElementById("sp-eyebrow");
    const spStatus = document.getElementById("sp-status");
    const spTime = document.getElementById("sp-time");
    const spDelta = document.getElementById("sp-delta");
    let lapWrappedFinishUntil = 0;
    const scrubber = document.getElementById("scrubber");
    const timeLbl = document.getElementById("time-lbl");
    const playBtn = document.getElementById("play-btn");
    const audioBtn = document.getElementById("audio-toggle");
    const localVideo = document.getElementById("local-video");

    function renderFrame(t) {{
      const s = sampleAt(t);

      // Gear shift acoustic triggers (ignore huge jumps from manual scrubbing)
      const isContinuousPlay = Math.abs(t - lastLapTime) < 0.5;
      const isGearStep = lastGear > 0 && s.gear !== lastGear && isContinuousPlay;
      if (isGearStep && playing && activeMode === "theatre") {{
        const dg = s.gear - lastGear;
        if (dg > 0) synth.triggerUpshift();
        else synth.triggerDownshifts(Math.abs(dg));
      }}
      lastGear = s.gear;
      lastLapTime = t;

      // Update F1 shift LEDs (9,500 -> 12,100 rpm)
      const litCount = Math.max(0, Math.min(15, Math.round(((s.rpm - 9500) / 2600) * 15)));
      for (let i = 0; i < 15; i++) {{
        ledEls[i].className = i < litCount ? (i < 5 ? "led g" : i < 10 ? "led r" : "led b") : "led";
      }}

      // Update 240° Halo Arc Gauge (RPM 5,000 -> 13,000, inner Throttle, inner Brake)
      const rpmFrac = Math.max(0, Math.min(1, (s.rpm - 5000) / 8000));
      haloRpmFill.setAttribute("stroke-dashoffset", (haloRpmLen * (1 - rpmFrac)).toFixed(2));

      const thrFrac = Math.max(0, Math.min(1, s.thr / 100));
      haloThrFill.setAttribute("stroke-dashoffset", (haloPedLen * (1 - thrFrac)).toFixed(2));
      haloBrkFill.setAttribute("stroke-dashoffset", s.brk ? "0" : haloPedLen.toFixed(2));

      const f0 = Math.round((s.rpm / 60) * 3);
      hudClock.textContent = `${{fmtClock(s.t)}} / {meta['lapTime']}`;
      hudSpeed.textContent = Math.round(s.spd);
      hudRpmPill.textContent = `${{Math.round(s.rpm).toLocaleString()}} RPM · ${{f0}} Hz`;
      hudRpmPill.setAttribute("fill", s.rpm > 11700 ? "#ff453a" : s.rpm > 10600 ? "#ffb340" : "#2997ff");

      // Update Sequential 1-8 Gear Ladder
      hudGearTxt.textContent = s.gear > 0 ? `GEAR ${{s.gear}}` : "NEUTRAL";
      for (let i = 0; i < 8; i++) {{
        gearCells[i].className = (i + 1 === s.gear) ? "gear-cell tabular active" : "gear-cell tabular";
      }}

      // Update Throttle & Brake readout tiles
      hudThr.textContent = `${{Math.round(s.thr)}}%`;
      barThr.style.width = `${{Math.round(s.thr)}}%`;

      hudBrkTxt.textContent = s.brk ? "1" : "0";
      hudBrkTxt.style.color = s.brk ? "#ff6961" : "var(--muted)";
      hudBrk.textContent = s.brk ? "BRAKE ON" : "OFF";
      hudBrk.className = s.brk ? "brake-status on" : "brake-status";

      // Update 2-D 360° G-Force Vector Card (Friction Circle + Centered Longitudinal & Lateral)
      hudGmag.textContent = `${{s.gmag.toFixed(2)}} g`;
      hudGdeg.textContent = s.gmag >= 0.25 ? `${{Math.round(s.gdeg)}}°` : "0°";

      const isBrk = s.ax < -0.5;
      const isAcc = s.ax > 0.35;
      const isLat = Math.abs(s.ay) > 0.85;
      const latDir = s.ay >= 0 ? "R" : "L";

      let vecColor = "#f5f5f7";
      if (isBrk && isLat) {{
        vecColor = "#ffb340";
        gStateBadge.textContent = `TRAIL-BRAKE ${{latDir}}`;
        gStateBadge.className = "g-state combined";
      }} else if (isBrk) {{
        vecColor = "#ff453a";
        gStateBadge.textContent = "BRAKING";
        gStateBadge.className = "g-state braking";
      }} else if (isLat) {{
        vecColor = "#bf5af2";
        gStateBadge.textContent = `CORNERING ${{latDir}}`;
        gStateBadge.className = "g-state lateral";
      }} else if (isAcc) {{
        vecColor = "#30d158";
        gStateBadge.textContent = "ACCELERATING";
        gStateBadge.className = "g-state accel";
      }} else {{
        vecColor = "#98989d";
        gStateBadge.textContent = "COASTING";
        gStateBadge.className = "g-state";
      }}
      hudGmag.style.color = vecColor === "#98989d" ? "var(--ink)" : vecColor;

      // Move 360° vector line, glowing dot, and 0.5s comet trail inside friction circle
      const gPt = gToCircle(s.ax, s.ay);
      gVecLine.setAttribute("x2", gPt.cx.toFixed(1));
      gVecLine.setAttribute("y2", gPt.cy.toFixed(1));
      gVecLine.setAttribute("stroke", vecColor);
      gVecGlow.setAttribute("cx", gPt.cx.toFixed(1));
      gVecGlow.setAttribute("cy", gPt.cy.toFixed(1));
      gVecGlow.setAttribute("fill", vecColor);
      gVecDot.setAttribute("cx", gPt.cx.toFixed(1));
      gVecDot.setAttribute("cy", gPt.cy.toFixed(1));
      gVecDot.setAttribute("fill", vecColor);

      const gTrailStart = Math.max(0, s.idx - 12);
      const gTrailPts = samples.slice(gTrailStart, s.idx + 1).map((p) => {{
        const pt = gToCircle(p.ax, p.ay || 0);
        return `${{pt.cx.toFixed(1)}},${{pt.cy.toFixed(1)}}`;
      }});
      gTrailPts.push(`${{gPt.cx.toFixed(1)}},${{gPt.cy.toFixed(1)}}`);
      gTrail.setAttribute("points", gTrailPts.join(" "));
      gTrail.setAttribute("stroke", vecColor);

      // Centered Longitudinal a_x mini-bar (-5.5g <- 0g at 50% -> +5.5g)
      hudAx.textContent = `${{s.ax >= 0 ? "+" : ""}}${{s.ax.toFixed(2)}} g`;
      hudAx.style.color = s.ax < -0.35 ? "var(--slow)" : s.ax > 0.25 ? "var(--fast)" : "var(--ink)";
      if (s.ax < 0) {{
        gNeg.style.width = `${{Math.min(50, (Math.abs(s.ax) / G_LIMIT) * 50).toFixed(2)}}%`;
        gPos.style.width = "0%";
      }} else {{
        gPos.style.width = `${{Math.min(50, (s.ax / G_LIMIT) * 50).toFixed(2)}}%`;
        gNeg.style.width = "0%";
      }}

      // Centered Lateral a_y mini-bar (5.5g L <- 0g at 50% -> 5.5g R)
      hudAy.textContent = Math.abs(s.ay) >= 0.1 ? `${{Math.abs(s.ay).toFixed(2)}} g ${{latDir}}` : "0.00 g";
      if (s.ay < 0) {{
        gLatNeg.style.width = `${{Math.min(50, (Math.abs(s.ay) / G_LIMIT) * 50).toFixed(2)}}%`;
        gLatPos.style.width = "0%";
      }} else {{
        gLatPos.style.width = `${{Math.min(50, (s.ay / G_LIMIT) * 50).toFixed(2)}}%`;
        gLatNeg.style.width = "0%";
      }}

      // Distance & Lap Progress
      const lapPct = Math.max(0, Math.min(100, (s.t / LAP_DUR) * 100));
      hudDist.textContent = `${{Math.round(s.d).toLocaleString()}} m`;
      hudPct.textContent = `${{lapPct.toFixed(0)}}%`;
      barDist.style.width = `${{lapPct.toFixed(1)}}%`;

      // Stage animated car + 18-sample glowing comet trail
      carCore.setAttribute("cx", s.x); carCore.setAttribute("cy", s.y);
      carGlow.setAttribute("cx", s.x); carGlow.setAttribute("cy", s.y);
      carPulse.setAttribute("cx", s.x); carPulse.setAttribute("cy", s.y);
      const trailStart = Math.max(0, s.idx - 16);
      const tPts = samples.slice(trailStart, s.idx + 1).map((p) => `${{p.x}},${{p.y}}`);
      tPts.push(`${{s.x.toFixed(1)}},${{s.y.toFixed(1)}}`);
      trailPath.setAttribute("points", tPts.join(" "));

      // Playhead + Live Dots on Wide Traces
      const px = tx(s.t);
      playheadLine.setAttribute("x1", px); playheadLine.setAttribute("x2", px);
      phDotSpd.setAttribute("cx", px); phDotSpd.setAttribute("cy", sy(s.spd));
      phDotThr.setAttribute("cx", px); phDotThr.setAttribute("cy", py(s.thr));
      phDotAy.setAttribute("cx", px); phDotAy.setAttribute("cy", ay(s.ay));
      phDotAx.setAttribute("cx", px); phDotAx.setAttribute("cy", ay(s.ax));
      scrubber.value = s.t.toFixed(2);
      timeLbl.textContent = `${{fmtClock(s.t)}} / {meta['lapTime']}`;

      // Active corner callout + stage ring highlight
      const activeC = corners.find((c) => s.t >= c.tStart && s.t <= c.tEnd);
      Object.entries(cornerNodes).forEach(([cid, nodes]) => {{
        const on = activeC && activeC.id === cid;
        nodes.ring.setAttribute("opacity", on ? "0.35" : "0");
        nodes.dot.setAttribute("r", on ? "12" : "10");
      }});
      if (activeC) {{
        cBanner.className = `corner-banner ${{activeC.regime}}`;
        cTitle.textContent = `Turn ${{activeC.id}} · ${{activeC.regime.toUpperCase()}} (${{activeC.entryTrigger}})`;
        const latVal = activeC.peakLatG !== null ? `${{Math.abs(activeC.peakLatG).toFixed(2)}}g ${{activeC.peakLatG >= 0 ? 'R' : 'L'}}` : "";
        cSub.textContent = `Entry ${{activeC.entrySpeedKmh}} → Min ${{activeC.minSpeedKmh}} km/h`;
        const bStr = activeC.brakeDecelG !== null ? `${{activeC.brakeDecelG.toFixed(2)}}g brk` : "";
        const eStr = activeC.exitAccelG !== null ? `+${{activeC.exitAccelG.toFixed(2)}}g exit` : "";
        cStat.innerHTML =
          (latVal ? `<div style="color:#da8fff">${{latVal}} lat</div>` : "") +
          (bStr ? `<div style="color:var(--slow)">${{bStr}}</div>` : "") +
          (eStr ? `<div style="color:var(--fast)">${{eStr}}</div>` : "");
        stageDetail.textContent = `Turn ${{activeC.id}} (${{activeC.entryTrigger}}) · Min ${{activeC.minSpeedKmh}} km/h${{latVal ? ' · Peak Lat ' + latVal : ''}} ${{bStr ? '· ' + bStr : ''}} ${{eStr ? '· ' + eStr : ''}}`;
      }} else {{
        cBanner.className = "corner-banner";
        cTitle.textContent = s.spd > 275 ? "Full-Throttle Straight" : "Transition / Approach";
        cSub.textContent = `${{Math.round(s.spd)}} km/h · Gear ${{s.gear}} · ${{s.brk ? 'Braking' : Math.round(s.thr) + '% Throttle'}}`;
        cStat.innerHTML = "";
        stageDetail.textContent = `${{Math.round(s.spd)}} km/h · Gear ${{s.gear}} · ${{Math.round(s.rpm).toLocaleString()}} rpm · ${{s.brk ? 'BRAKE ON' : Math.round(s.thr) + '% Throttle'}}`;
      }}

      // Update FIA Live Sector Timing Strip + Map Beam Pulse + Broadcast Sector-Cross Pop-Up
      let popupSec = null;
      const nowPerf = performance.now();
      sectors.forEach((sec) => {{
        const pill = secPillEls[sec.num];
        const node = sectorNodes[sec.num];
        const completed = sec.num < 3 ? (s.t >= sec.tEnd) : (s.t >= LAP_DUR - 0.15);
        const inSec = s.t >= sec.tStart && !completed;
        if (pill) {{
          if (completed) {{
            pill.btn.className = `sec-pill done-${{sec.status}}`;
            pill.val.textContent = sec.duration.toFixed(3);
          }} else if (inSec) {{
            pill.btn.className = "sec-pill active";
            pill.val.textContent = Math.max(0, s.t - sec.tStart).toFixed(2);
          }} else {{
            pill.btn.className = "sec-pill";
            pill.val.textContent = "--.---";
          }}
        }}
        if (node) {{
          const nearCross = Math.abs(s.t - sec.tEnd) < 1.35 || (sec.num === 3 && nowPerf < lapWrappedFinishUntil);
          node.beamGlow.setAttribute("opacity", nearCross ? "0.75" : completed ? "0.28" : "0.0");
          node.beam.setAttribute("stroke", (nearCross || completed) ? node.col : "#f5f5f7");
        }}
        // Trigger Broadcast Pop-Up for 4.5s immediately after crossing S1 or S2, or at S3 finish/wrap
        if (sec.num < 3 && s.t >= sec.tEnd && s.t <= sec.tEnd + 4.5) {{
          popupSec = sec;
        }} else if (sec.num === 3 && (s.t >= LAP_DUR - 0.35 || nowPerf < lapWrappedFinishUntil)) {{
          popupSec = sec;
        }}
      }});
      if (popupSec && activeMode === "theatre") {{
        sectorPopup.className = `sector-popup ${{popupSec.status}} show`;
        spEyebrow.textContent = popupSec.num === 3 ? `SECTOR 3 · POLE LAP ({meta['lapTime']})` : `SECTOR ${{popupSec.num}} COMPLETE`;
        spStatus.textContent = popupSec.statusLabel;
        spTime.textContent = popupSec.duration.toFixed(3);
        spDelta.textContent = popupSec.deltaToBest <= 0.0005 ? "BEST 0.000s" : `+${{popupSec.deltaToBest.toFixed(3)}}s vs best`;
      }} else {{
        sectorPopup.className = "sector-popup";
      }}

      // Drive real-time V6 audio synth
      const synthActive = activeMode === "theatre" && playing && audioEnabled;
      synth.update(s, synthActive, playbackRate, isGearStep);
      synthPill.textContent = synthActive
        ? `V6 Audio LIVE · ${{f0}} Hz`
        : audioEnabled ? "V6 Audio · Ready" : "Sound Off";
      synthPill.className = synthActive ? "synth-pill live tabular" : "synth-pill tabular";
    }}

    function togglePlay() {{
      if (activeMode === "local") {{
        if (localVideo.paused) localVideo.play().catch(() => {{}});
        else localVideo.pause();
        return;
      }}
      synth.init();
      playing = !playing;
      playBtn.textContent = playing ? "❚❚ Pause" : "▶ Play";
      if (!playing) synth.update(sampleAt(lapTime), false, playbackRate);
    }}

    function seekTo(t) {{
      const clamped = Math.max(0, Math.min(LAP_DUR, t));
      if (activeMode === "local" && localVideo.src) {{
        localVideo.currentTime = Math.max(0, clamped + lapOffsetSec);
      }} else {{
        lapTime = clamped;
      }}
      renderFrame(clamped);
    }}

    // Controls wiring
    playBtn.addEventListener("click", togglePlay);
    document.getElementById("reset-btn").addEventListener("click", () => {{
      lapTime = 0;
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
        localVideo.playbackRate = playbackRate;
        document.querySelectorAll(".rate-btn").forEach((x) => x.classList.remove("primary"));
        b.classList.add("primary");
      }});
    }});

    // Stage mode switching (Telemetry Theatre vs Local Video)
    const stageOverlayIds = ["stage-map", "stage-overlay-tl", "stage-overlay-tr", "stage-legend", "sector-popup"];
    const syncRow = document.getElementById("sync-row");
    function setStageMode(m) {{
      activeMode = m;
      document.getElementById("mode-theatre").classList.toggle("active", m === "theatre");
      document.getElementById("mode-local").classList.toggle("active", m === "local");
      theatreBox.classList.toggle("video-mode", m === "local");
      stageOverlayIds.forEach((id) => {{
        document.getElementById(id).style.display = m === "theatre" ? "" : "none";
      }});
      localVideo.style.display = m === "local" ? "block" : "none";
      syncRow.classList.toggle("show", m === "local");
      if (m === "local") {{
        playing = false;
        playBtn.textContent = "▶ Play / Pause Video";
        synth.update(sampleAt(lapTime), false, playbackRate);
        if (!localVideo.src) document.getElementById("file-input").click();
      }} else {{
        playBtn.textContent = playing ? "❚❚ Pause" : "▶ Play";
      }}
    }}
    document.getElementById("mode-theatre").addEventListener("click", () => setStageMode("theatre"));
    document.getElementById("mode-local").addEventListener("click", () => setStageMode("local"));
    document.getElementById("pick-file-btn").addEventListener("click", () => document.getElementById("file-input").click());
    document.getElementById("file-input").addEventListener("change", (e) => {{
      const file = e.target.files?.[0];
      if (!file) return;
      localVideo.src = URL.createObjectURL(file);
      setStageMode("local");
      localVideo.play().catch(() => {{}});
    }});

    const offsetInp = document.getElementById("offset-input");
    const setOffset = (v) => {{ lapOffsetSec = Math.round(v * 100) / 100; offsetInp.value = lapOffsetSec.toFixed(1); }};
    document.getElementById("nudge-m05").addEventListener("click", () => setOffset(lapOffsetSec - 0.5));
    document.getElementById("nudge-m01").addEventListener("click", () => setOffset(lapOffsetSec - 0.1));
    document.getElementById("nudge-p01").addEventListener("click", () => setOffset(lapOffsetSec + 0.1));
    document.getElementById("nudge-p05").addEventListener("click", () => setOffset(lapOffsetSec + 0.5));
    offsetInp.addEventListener("change", () => setOffset(parseFloat(offsetInp.value) || 0));
    document.getElementById("mark-sf-btn").addEventListener("click", () => setOffset(localVideo.currentTime || 0));

    // Spacebar Play/Pause shortcut
    window.addEventListener("keydown", (e) => {{
      if (e.code === "Space" && e.target.tagName !== "INPUT" && e.target.tagName !== "BUTTON") {{
        e.preventDefault();
        togglePlay();
      }}
    }});

    // 60fps loop
    function tick(now) {{
      const dt = Math.min(0.1, (now - lastRaf) / 1000);
      lastRaf = now;
      if (activeMode === "theatre") {{
        if (playing) {{
          lapTime += dt * playbackRate;
          if (lapTime >= LAP_DUR) {{
            lapTime = 0;
            lapWrappedFinishUntil = performance.now() + 3800;
          }}
        }}
        renderFrame(lapTime);
      }} else {{
        renderFrame((localVideo.currentTime || 0) - lapOffsetSec);
      }}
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
