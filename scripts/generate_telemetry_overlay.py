"""Generate Leclerc 2022 Bahrain Pole Lap Telemetry Theatre with Web Audio F1 V6-Hybrid Synth & Local Video Sync."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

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

        sx, sy = (
            to_svg(float(crow["X"]), float(crow["Y"]))
            if pd.notna(crow.get("X"))
            else to_svg(float(tel["X"].iloc[min_idx]), float(tel["Y"].iloc[min_idx]))
        )
        corners_list.append(
            {
                "id": cid,
                "tStart": round(float(t_arr[z_idx[0]]), 2),
                "tTrigger": round(t_trig, 2),
                "tMin": round(t_min, 2),
                "tEnd": round(float(t_arr[z_idx[-1]]), 2),
                "tExitEval": round(t_ex, 2),
                "entryTrigger": trigger,
                "entrySpeedKmh": round(v_ent_kmh, 1),
                "minSpeedKmh": round(v_min_kmh, 1),
                "regime": classify_corner_speed(v_min_kmh),
                "brakeDecelG": _safe_float(a_brake_g, 2),
                "exitAccelG": _safe_float(a_exit_g, 2),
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

    # =========================================================================
    # DE-ALIAS 3.7 Hz GEAR STREAM INTO SMOOTH 25 Hz SEQUENTIAL GEAR SEQUENCE
    # Raw 3.7 Hz telemetry frequently drops intermediate gears (e.g. T1: 8->7->5->3->2).
    # Reconstruct every single clicked gear in a braking cascade using Speed(t) * gear_ratio[g]
    # crossing the natural F1 rev-match downshift window (~10,700 rpm), with clean rhythmic spacing!
    # =========================================================================
    t_grid = np.arange(0.0, float(t_arr[-1]), 0.04)  # 25 Hz uniform timeline
    if t_grid[-1] < float(t_arr[-1]) - 0.01:
        t_grid = np.append(t_grid, float(t_arr[-1]))

    spd_g = np.interp(t_grid, t_arr, tel["Speed"].to_numpy(dtype=float))
    d_g = np.interp(t_grid, t_arr, d_arr)
    thr_g = np.interp(t_grid, t_arr, thr_arr)
    brk_g = (np.interp(t_grid, t_arr, brk_arr.astype(float)) >= 0.5).astype(int)
    ax_g = np.interp(t_grid, t_arr, ax_smooth_g)
    x_g = np.interp(t_grid, t_arr, tel["X"].to_numpy(dtype=float))
    y_g = np.interp(t_grid, t_arr, tel["Y"].to_numpy(dtype=float))
    rpm_raw_g = np.interp(t_grid, t_arr, tel["RPM"].to_numpy(dtype=float))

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
      --rail: #0d0d0f;
      --card: #161618;
      --subtle: #1f1f23;
      --border: #2c2c30;
      --ink: #f5f5f7;
      --muted: #98989d;
      --accent: #2997ff;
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
    }}
    .tabular {{ font-variant-numeric: tabular-nums; }}

    /* Top header */
    .topbar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 10px 18px;
      background: rgba(13, 13, 15, 0.92);
      border-bottom: 1px solid var(--border);
      position: sticky;
      top: 0;
      z-index: 30;
      backdrop-filter: blur(14px);
    }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 10px;
      font-size: 14px;
      font-weight: 700;
      letter-spacing: -0.015em;
    }}
    .brand-bar {{ width: 4px; height: 22px; border-radius: 3px; background: var(--ferrari); }}
    .brand-sub {{ font-size: 12px; font-weight: 500; color: var(--muted); }}
    .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
    .seg {{
      display: inline-flex;
      background: var(--subtle);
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
    }}
    .seg button.active {{ background: #0071e3; color: #fff; }}
    .btn {{
      border: 1px solid var(--border);
      background: var(--subtle);
      color: var(--ink);
      font-size: 12px;
      font-weight: 600;
      padding: 6px 11px;
      border-radius: 9px;
      cursor: pointer;
    }}
    .btn:hover {{ border-color: var(--accent); }}
    .btn.primary {{ background: #0071e3; border-color: #0071e3; color: #fff; }}
    .btn.primary:hover {{ background: #0077ed; }}
    .btn.audio-on {{ background: rgba(48, 209, 88, 0.16); border-color: var(--fast); color: var(--fast); }}

    /* Cockpit layout: Left Telemetry Rail + Right 16:9 Stage */
    .cockpit {{
      display: grid;
      grid-template-columns: 376px minmax(0, 1fr);
      min-height: calc(100vh - 53px);
    }}
    @media (max-width: 1040px) {{
      .cockpit {{ grid-template-columns: 1fr; }}
    }}

    .rail {{
      background: var(--rail);
      border-right: 1px solid var(--border);
      padding: 12px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }}
    @media (max-width: 1040px) {{
      .rail {{ border-right: 0; border-top: 1px solid var(--border); order: 2; }}
    }}
    .panel {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 12px 13px;
    }}
    .panel-title {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 0.11em;
      text-transform: uppercase;
      color: var(--muted);
      margin-bottom: 8px;
    }}

    /* F1 Steering-Wheel Shift LEDs */
    .leds {{
      display: grid;
      grid-template-columns: repeat(15, 1fr);
      gap: 4px;
      margin-bottom: 10px;
    }}
    .led {{
      height: 7px;
      border-radius: 999px;
      background: #232327;
      transition: background 35ms linear, box-shadow 35ms linear;
    }}
    .led.g {{ background: #30d158; box-shadow: 0 0 8px rgba(48, 209, 88, 0.7); }}
    .led.r {{ background: #ff453a; box-shadow: 0 0 8px rgba(255, 69, 58, 0.75); }}
    .led.b {{ background: #2997ff; box-shadow: 0 0 10px rgba(41, 151, 255, 0.9); }}

    .hud-top {{
      display: grid;
      grid-template-columns: 1fr auto;
      align-items: center;
      gap: 10px;
    }}
    .speed-val {{ font-size: 46px; font-weight: 800; line-height: 1; letter-spacing: -0.04em; }}
    .speed-unit {{ font-size: 12px; font-weight: 600; color: var(--muted); margin-left: 4px; }}
    .gear-box {{
      width: 60px;
      height: 60px;
      border-radius: 13px;
      background: var(--subtle);
      border: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
    }}
    .gear-lbl {{ font-size: 9px; font-weight: 700; color: var(--muted); letter-spacing: 0.08em; }}
    .gear-num {{ font-size: 28px; font-weight: 800; line-height: 1.05; color: var(--accent); }}

    .rpm-row {{ margin-top: 8px; }}
    .rpm-meta {{ display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); margin-bottom: 4px; }}
    .bar-track {{ height: 7px; width: 100%; border-radius: 999px; background: var(--subtle); overflow: hidden; }}
    .bar-fill {{ height: 100%; border-radius: 999px; }}

    .pedal-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px; }}
    .pedal-lbl {{ display: flex; justify-content: space-between; font-size: 11px; font-weight: 600; margin-bottom: 4px; }}
    .brake-pill {{
      height: 22px;
      border-radius: 7px;
      background: var(--subtle);
      border: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 11px;
      font-weight: 800;
      letter-spacing: 0.08em;
      color: var(--muted);
    }}
    .brake-pill.on {{
      background: rgba(255, 69, 58, 0.28);
      border-color: var(--slow);
      color: #ff6961;
      box-shadow: 0 0 14px rgba(255, 69, 58, 0.45);
    }}

    .g-wrap {{ margin-top: 10px; }}
    .g-track {{ position: relative; height: 10px; border-radius: 999px; background: var(--subtle); overflow: hidden; }}
    .g-zero {{ position: absolute; left: 72%; top: 0; bottom: 0; width: 1.5px; background: var(--muted); }}
    .g-fill-neg {{ position: absolute; right: 28%; top: 0; bottom: 0; background: var(--slow); }}
    .g-fill-pos {{ position: absolute; left: 72%; top: 0; bottom: 0; background: var(--fast); }}

    .corner-banner {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      padding: 10px 12px;
      border-radius: 12px;
      background: var(--subtle);
      border: 1px solid var(--border);
    }}
    .corner-banner.slow {{ border-color: rgba(255, 69, 58, 0.55); background: rgba(255, 69, 58, 0.11); }}
    .corner-banner.medium {{ border-color: rgba(255, 179, 64, 0.55); background: rgba(255, 179, 64, 0.11); }}
    .corner-banner.fast {{ border-color: rgba(48, 209, 88, 0.55); background: rgba(48, 209, 88, 0.11); }}
    .corner-title {{ font-size: 13px; font-weight: 800; }}
    .corner-sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
    .corner-stat {{ text-align: right; font-size: 11.5px; font-weight: 700; white-space: nowrap; }}

    svg.trace {{ width: 100%; height: auto; display: block; cursor: pointer; user-select: none; }}
    .jump-chips {{ display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }}
    .chip {{
      border: 1px solid var(--border);
      background: var(--subtle);
      color: var(--ink);
      font-size: 10.5px;
      font-weight: 700;
      padding: 3px 7px;
      border-radius: 7px;
      cursor: pointer;
    }}
    .chip:hover {{ border-color: var(--accent); color: var(--accent); }}
    .chip.heavy {{ border-color: rgba(255, 69, 58, 0.45); }}

    /* Right Main Stage */
    .stage-col {{
      display: flex;
      flex-direction: column;
      padding: 14px 18px;
      gap: 12px;
      background: radial-gradient(circle at 75% 15%, rgba(232, 0, 45, 0.08), transparent 46%);
    }}
    .theatre-box {{
      position: relative;
      width: 100%;
      aspect-ratio: 16 / 9;
      background: #09090b;
      border: 1px solid var(--border);
      border-radius: 16px;
      overflow: hidden;
      box-shadow: 0 18px 48px rgba(0, 0, 0, 0.55);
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
      gap: 4px;
    }}
    .stage-eyebrow {{ font-size: 10px; font-weight: 700; letter-spacing: 0.14em; text-transform: uppercase; color: var(--accent); }}
    .stage-heading {{ font-size: 18px; font-weight: 800; letter-spacing: -0.02em; }}
    .stage-sub {{ font-size: 12px; color: var(--muted); }}

    .stage-overlay-tr {{
      position: absolute;
      top: 14px;
      right: 16px;
      display: flex;
      gap: 6px;
      align-items: center;
    }}
    .synth-pill {{
      font-size: 11px;
      font-weight: 700;
      padding: 4px 10px;
      border-radius: 999px;
      background: rgba(22, 22, 24, 0.85);
      border: 1px solid var(--border);
      color: var(--muted);
    }}
    .synth-pill.live {{ border-color: rgba(48, 209, 88, 0.55); color: var(--fast); }}

    .stage-legend {{
      position: absolute;
      bottom: 12px;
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

    /* Transport + Audio Synth Mixer Bar */
    .transport-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 12px 14px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }}
    .transport-row {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }}
    .group {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }}
    .scrubber {{ width: 100%; accent-color: #0071e3; cursor: pointer; }}

    .mixer-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      padding-top: 8px;
      border-top: 1px solid var(--border);
    }}
    @media (max-width: 720px) {{
      .mixer-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
    .mix-item label {{
      display: flex;
      justify-content: space-between;
      font-size: 11px;
      font-weight: 600;
      color: var(--muted);
      margin-bottom: 4px;
    }}
    .mix-item input[type="range"] {{ width: 100%; accent-color: #2997ff; cursor: pointer; }}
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
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <span class="brand-bar"></span>
      <div>
        <div>{meta['driver']} · {meta['year']} {meta['eventName']} Pole Lap ({meta['lapTime']})</div>
        <div class="brand-sub">{meta['team']} · {meta['compound']} · Real Telemetry + Web Audio 1.6L V6-Hybrid Synth</div>
      </div>
    </div>
    <div class="controls">
      <div class="seg" role="radiogroup" aria-label="Visual stage mode">
        <button type="button" id="mode-theatre" class="active">Telemetry Theatre + V6 Synth</button>
        <button type="button" id="mode-local">Local Video Sync</button>
      </div>
      <a class="btn" href="https://www.youtube.com/watch?v={meta['youtubeId']}" target="_blank" rel="noopener noreferrer" style="text-decoration:none">
        Compare Real Clip on YouTube ↗
      </a>
      <a class="btn" href="http://127.0.0.1:5174/" style="text-decoration:none">← Main App</a>
    </div>
  </header>

  <main class="cockpit">
    <!-- LEFT-HAND LIVE TELEMETRY PANEL -->
    <aside class="rail" aria-label="Time-synced telemetry panel">
      <section class="panel">
        <div class="panel-title">
          <span>Live Car Telemetry</span>
          <span class="tabular" id="hud-clock">t = 0:00.00 / {meta['lapTime']}</span>
        </div>

        <!-- 15 F1 Steering-Wheel RPM Shift LEDs -->
        <div class="leds" id="rpm-leds" aria-label="RPM shift lights"></div>

        <div class="hud-top">
          <div>
            <span class="speed-val tabular" id="hud-speed">0</span>
            <span class="speed-unit">km/h</span>
            <div style="font-size:11px;color:var(--muted);margin-top:3px" class="tabular">
              Dist: <strong style="color:var(--ink)" id="hud-dist">0 m</strong> / {meta['trackLengthM']:.0f} m
            </div>
          </div>
          <div class="gear-box">
            <span class="gear-lbl">GEAR</span>
            <span class="gear-num tabular" id="hud-gear">-</span>
          </div>
        </div>

        <div class="rpm-row">
          <div class="rpm-meta tabular">
            <span>Engine RPM <span id="hud-freq" style="color:var(--accent)"></span></span>
            <strong id="hud-rpm" style="color:var(--ink)">0 rpm</strong>
          </div>
          <div class="bar-track"><div id="bar-rpm" class="bar-fill" style="width:0%;background:#30d158"></div></div>
        </div>

        <div class="pedal-grid">
          <div>
            <div class="pedal-lbl tabular">
              <span style="color:var(--fast)">Throttle</span>
              <span id="hud-thr">0%</span>
            </div>
            <div class="bar-track" style="height:22px;border-radius:7px;border:1px solid var(--border)">
              <div id="bar-thr" class="bar-fill" style="width:0%;background:#30d158;border-radius:6px"></div>
            </div>
          </div>
          <div>
            <div class="pedal-lbl">
              <span style="color:var(--slow)">Brake Switch</span>
              <span id="hud-brk-txt" class="tabular">0</span>
            </div>
            <div id="hud-brk" class="brake-pill">OFF</div>
          </div>
        </div>

        <div class="g-wrap">
          <div class="pedal-lbl tabular">
            <span>Longitudinal aₓ (Derived)</span>
            <strong id="hud-ax">0.00 g</strong>
          </div>
          <div class="g-track">
            <div class="g-zero"></div>
            <div id="g-neg" class="g-fill-neg" style="width:0%"></div>
            <div id="g-pos" class="g-fill-pos" style="width:0%"></div>
          </div>
          <div style="display:flex;justify-content:space-between;font-size:9.5px;color:var(--muted);margin-top:2px" class="tabular">
            <span>-5.0g Braking</span><span>0g</span><span>+2.0g Accel</span>
          </div>
        </div>
      </section>

      <!-- Active Corner Callout -->
      <section id="corner-banner" class="corner-banner">
        <div>
          <div class="corner-title" id="c-title">Start / Finish Straight</div>
          <div class="corner-sub" id="c-sub">Press Play (or Spacebar) to hear the V6 synth</div>
        </div>
        <div class="corner-stat tabular" id="c-stat"></div>
      </section>

      <!-- Stacked Live Traces (Click to Seek) -->
      <section class="panel" style="padding:11px 12px;flex:1;display:flex;flex-direction:column;justify-content:space-between">
        <div>
          <div class="panel-title">
            <span>Traces (Click to Seek)</span>
            <span>Speed · Pedals · g</span>
          </div>
          <svg id="trace-stack" class="trace" viewBox="0 0 350 235"></svg>
        </div>
        <div>
          <div style="font-size:10px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:var(--muted);margin-top:8px">
            Jump to Heavy Braking Zones
          </div>
          <div class="jump-chips" id="jump-chips"></div>
        </div>
      </section>
    </aside>

    <!-- RIGHT-HAND 16:9 LIVE TELEMETRY THEATRE + V6 SYNTH MIXER -->
    <section class="stage-col">
      <div class="theatre-box" id="theatre-box">
        <svg id="stage-map" viewBox="0 0 920 490" role="img" aria-label="Bahrain International Circuit live telemetry replay"></svg>
        <video id="local-video" controls playsinline></video>

        <div class="stage-overlay-tl" id="stage-overlay-tl">
          <span class="stage-eyebrow">Bahrain International Circuit · 5.412 km · 15 Turns</span>
          <span class="stage-heading">Charles Leclerc — 2022 Pole Lap Replay</span>
          <span class="stage-sub" id="stage-corner-detail">Click Play (or Spacebar) to launch live track replay + telemetry-driven Ferrari 066/7 V6 synth</span>
        </div>

        <div class="stage-overlay-tr" id="stage-overlay-tr">
          <span class="synth-pill tabular" id="synth-status-pill">V6 Synth · Standby</span>
        </div>

        <div class="stage-legend" id="stage-legend">
          <div>
            <span style="margin-right:12px"><span class="dot" style="background:#ff453a"></span>Slow &lt;130</span>
            <span style="margin-right:12px"><span class="dot" style="background:#ffb340"></span>Med 130–210</span>
            <span style="margin-right:12px"><span class="dot" style="background:#30d158"></span>Fast &gt;210</span>
            <span><span class="dot" style="background:#2997ff"></span>Straight &gt;275 km/h</span>
          </div>
          <span>Click any turn badge on the circuit to jump directly into that corner</span>
        </div>
      </div>

      <input type="file" id="file-input" accept="video/*" style="display:none" />

      <!-- Transport + Web Audio V6-Hybrid Engine Synth Controls -->
      <div class="transport-card">
        <div class="transport-row">
          <div class="group">
            <button type="button" class="btn primary" id="play-btn">▶ Play with V6 Synth</button>
            <button type="button" class="btn" id="reset-btn">↺ Reset</button>
            <button type="button" class="btn audio-on" id="audio-toggle">🔊 Synth Audio: ON</button>
            <span style="color:var(--muted);font-size:12px;margin-left:6px">Rate:</span>
            <button type="button" class="btn rate-btn" data-rate="0.25">0.25×</button>
            <button type="button" class="btn rate-btn" data-rate="0.5">0.5×</button>
            <button type="button" class="btn rate-btn primary" data-rate="1">1×</button>
          </div>
          <span class="tabular" id="time-lbl" style="font-size:12.5px;font-weight:600;color:var(--muted)">0:00.00 / {meta['lapTime']}</span>
        </div>

        <input type="range" id="scrubber" class="scrubber" min="0" max="{meta['lapDurationSec']}" step="0.05" value="0" aria-label="Lap timeline scrubber" />

        <!-- Real-Time Acoustic Layer Mixer -->
        <div class="mixer-grid">
          <div class="mix-item">
            <label><span>Master Volume</span><span class="tabular" id="val-master">65%</span></label>
            <input type="range" id="mix-master" min="0" max="1" step="0.02" value="0.65" />
          </div>
          <div class="mix-item">
            <label><span>Low-Mid V6 Grunt</span><span class="tabular" id="val-exhaust">92%</span></label>
            <input type="range" id="mix-exhaust" min="0" max="1" step="0.02" value="0.92" />
          </div>
          <div class="mix-item">
            <label><span>Mechanical / MGU-K Grit</span><span class="tabular" id="val-grit">78%</span></label>
            <input type="range" id="mix-grit" min="0" max="1" step="0.02" value="0.78" />
          </div>
          <div class="mix-item">
            <label><span>Turbo &amp; Aero Wind</span><span class="tabular" id="val-wind">30%</span></label>
            <input type="range" id="mix-wind" min="0" max="1" step="0.02" value="0.30" />
          </div>
        </div>

        <!-- Optional Local Video Sync Row (shown in Local Video mode) -->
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
    </section>
  </main>

  <script>
    const DATA = {data_json};
    const samples = DATA.samples;
    const corners = DATA.corners;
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

      return {{
        idx: lo,
        t: tc,
        d: a.d + (b.d - a.d) * f,
        spd,
        thr: a.thr + (b.thr - a.thr) * f,
        brk: f < 0.5 ? a.brk : b.brk,
        gear,
        rpm,
        ax: a.ax + (b.ax - a.ax) * f,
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

    // Build Large 16:9 Bahrain Circuit Stage SVG
    const stageSvg = document.getElementById("stage-map");
    let trailPath, carPulse, carGlow, carCore, cornerNodes = {{}};
    {{
      const speedColor = (s) => s < 130 ? "#ff453a" : s <= 210 ? "#ffb340" : s <= 275 ? "#30d158" : "#2997ff";
      const allPts = samples.map((p) => `${{p.x}},${{p.y}}`).join(" ");
      // Asphalt base
      el("polyline", {{ points: allPts, fill: "none", stroke: "#1f1f24", "stroke-width": 16, "stroke-linecap": "round", "stroke-linejoin": "round" }}, stageSvg);
      // Speed-colored racing line
      for (let i = 0; i < samples.length - 1; i++) {{
        const p = samples[i], q = samples[i + 1];
        el("line", {{ x1: p.x, y1: p.y, x2: q.x, y2: q.y, stroke: speedColor(p.spd), "stroke-width": 5.5, opacity: 0.42, "stroke-linecap": "round" }}, stageSvg);
      }}
      // Glowing live traversed trail
      trailPath = el("polyline", {{ points: "", fill: "none", stroke: "#ffffff", "stroke-width": 4.2, "stroke-linecap": "round", "stroke-linejoin": "round", opacity: 0.92 }}, stageSvg);

      // Start / Finish marker
      el("circle", {{ cx: samples[0].x, cy: samples[0].y, r: 7, fill: "#09090b", stroke: "#ffffff", "stroke-width": 2.5 }}, stageSvg);
      const sfLbl = el("text", {{ x: samples[0].x + 12, y: samples[0].y + 4, "font-size": 11, "font-weight": 800, fill: "#f5f5f7" }}, stageSvg);
      sfLbl.textContent = "S/F";

      // Interactive numbered corner badges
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

      // Animated Ferrari car marker
      carPulse = el("circle", {{ cx: samples[0].x, cy: samples[0].y, r: 22, fill: "#e8002d", opacity: 0.18 }}, stageSvg);
      carGlow = el("circle", {{ cx: samples[0].x, cy: samples[0].y, r: 12, fill: "#e8002d", opacity: 0.45 }}, stageSvg);
      carCore = el("circle", {{ cx: samples[0].x, cy: samples[0].y, r: 7, fill: "#e8002d", stroke: "#ffffff", "stroke-width": 2.5 }}, stageSvg);
    }}

    // Build Left-Hand Stacked Traces SVG
    const traceSvg = document.getElementById("trace-stack");
    const TW = 350, TP = {{ l: 28, r: 8 }};
    const tx = (t) => TP.l + (t / LAP_DUR) * (TW - TP.l - TP.r);
    let playheadLine;
    {{
      const sy = (v) => 74 - (v / 340) * 64;
      el("text", {{ x: 2, y: 16, "font-size": 8.5, fill: "#98989d", "font-weight": 700 }}, traceSvg).textContent = "KM/H";
      el("line", {{ x1: TP.l, y1: 74, x2: TW - TP.r, y2: 74, stroke: "#2c2c30" }}, traceSvg);
      corners.forEach((c) => {{
        if (c.isHeavyBraking) {{
          el("rect", {{ x: tx(c.tTrigger), y: 8, width: Math.max(2, tx(c.tMin) - tx(c.tTrigger)), height: 66, fill: "rgba(255,69,58,0.16)" }}, traceSvg);
        }}
      }});
      el("polyline", {{ points: samples.map((s) => `${{tx(s.t).toFixed(1)}},${{sy(s.spd).toFixed(1)}}`).join(" "), fill: "none", stroke: "#2997ff", "stroke-width": 1.8 }}, traceSvg);

      const py = (v) => 140 - (v / 105) * 50;
      el("text", {{ x: 2, y: 96, "font-size": 8.5, fill: "#98989d", "font-weight": 700 }}, traceSvg).textContent = "PED";
      el("line", {{ x1: TP.l, y1: 140, x2: TW - TP.r, y2: 140, stroke: "#2c2c30" }}, traceSvg);
      el("polyline", {{ points: samples.map((s) => `${{tx(s.t).toFixed(1)}},${{py(s.thr).toFixed(1)}}`).join(" "), fill: "none", stroke: "#30d158", "stroke-width": 1.5 }}, traceSvg);
      el("polyline", {{ points: samples.map((s) => `${{tx(s.t).toFixed(1)}},${{py(s.brk * 100).toFixed(1)}}`).join(" "), fill: "none", stroke: "#ff453a", "stroke-width": 1.3 }}, traceSvg);

      const ay = (v) => 218 - ((Math.max(-5.5, Math.min(2.2, v)) + 5.5) / 7.7) * 62;
      const ay0 = ay(0);
      el("text", {{ x: 2, y: 162, "font-size": 8.5, fill: "#98989d", "font-weight": 700 }}, traceSvg).textContent = "G";
      el("line", {{ x1: TP.l, y1: ay0, x2: TW - TP.r, y2: ay0, stroke: "#52525b", "stroke-dasharray": "2 2" }}, traceSvg);
      el("line", {{ x1: TP.l, y1: 218, x2: TW - TP.r, y2: 218, stroke: "#2c2c30" }}, traceSvg);
      el("polyline", {{ points: samples.map((s) => `${{tx(s.t).toFixed(1)}},${{ay(s.ax).toFixed(1)}}`).join(" "), fill: "none", stroke: "#ffb340", "stroke-width": 1.6 }}, traceSvg);

      [0, 30, 60, 90].forEach((ts) => {{
        el("text", {{ x: tx(ts), y: 231, "text-anchor": "middle", "font-size": 8.5, fill: "#98989d" }}, traceSvg).textContent = ts + "s";
      }});
      playheadLine = el("line", {{ x1: TP.l, y1: 6, x2: TP.l, y2: 220, stroke: "#ffffff", "stroke-width": 1.8 }}, traceSvg);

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
      b.textContent = `T${{c.id}}${{c.brakeDecelG ? ' ' + c.brakeDecelG.toFixed(1) + 'g' : ''}}`;
      b.addEventListener("click", () => seekTo(Math.max(0, c.tTrigger - 1.0)));
      chipsDiv.appendChild(b);
    }});

    // DOM refs
    const hudClock = document.getElementById("hud-clock");
    const hudSpeed = document.getElementById("hud-speed");
    const hudDist = document.getElementById("hud-dist");
    const hudGear = document.getElementById("hud-gear");
    const hudRpm = document.getElementById("hud-rpm");
    const hudFreq = document.getElementById("hud-freq");
    const barRpm = document.getElementById("bar-rpm");
    const hudThr = document.getElementById("hud-thr");
    const barThr = document.getElementById("bar-thr");
    const hudBrk = document.getElementById("hud-brk");
    const hudBrkTxt = document.getElementById("hud-brk-txt");
    const hudAx = document.getElementById("hud-ax");
    const gNeg = document.getElementById("g-neg");
    const gPos = document.getElementById("g-pos");
    const cBanner = document.getElementById("corner-banner");
    const cTitle = document.getElementById("c-title");
    const cSub = document.getElementById("c-sub");
    const cStat = document.getElementById("c-stat");
    const stageDetail = document.getElementById("stage-corner-detail");
    const synthPill = document.getElementById("synth-status-pill");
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

      const f0 = Math.round((s.rpm / 60) * 3);
      hudClock.textContent = `t = ${{fmtClock(s.t)}} / {meta['lapTime']}`;
      hudSpeed.textContent = Math.round(s.spd);
      hudDist.textContent = `${{Math.round(s.d)}} m`;
      hudGear.textContent = s.gear > 0 ? s.gear : "-";
      hudRpm.textContent = `${{Math.round(s.rpm).toLocaleString()}} rpm`;
      hudFreq.textContent = `(${{f0}} Hz V6)`;

      const rpmPct = Math.max(0, Math.min(100, ((s.rpm - 4500) / 8200) * 100));
      barRpm.style.width = `${{rpmPct}}%`;
      barRpm.style.background = s.rpm > 11700 ? "#ff453a" : s.rpm > 10500 ? "#ffb340" : "#30d158";

      hudThr.textContent = `${{Math.round(s.thr)}}%`;
      barThr.style.width = `${{Math.round(s.thr)}}%`;

      hudBrkTxt.textContent = s.brk ? "1" : "0";
      hudBrk.textContent = s.brk ? "BRAKE ON" : "OFF";
      hudBrk.className = s.brk ? "brake-pill on" : "brake-pill";

      hudAx.textContent = `${{s.ax >= 0 ? "+" : ""}}${{s.ax.toFixed(2)}} g`;
      hudAx.style.color = s.ax < -0.35 ? "var(--slow)" : s.ax > 0.25 ? "var(--fast)" : "var(--ink)";
      if (s.ax < 0) {{
        gNeg.style.width = `${{Math.min(72, (Math.abs(s.ax) / 5.0) * 72)}}%`;
        gPos.style.width = "0%";
      }} else {{
        gPos.style.width = `${{Math.min(28, (s.ax / 2.0) * 28)}}%`;
        gNeg.style.width = "0%";
      }}

      // Stage animated car + 18-sample glowing comet trail
      carCore.setAttribute("cx", s.x); carCore.setAttribute("cy", s.y);
      carGlow.setAttribute("cx", s.x); carGlow.setAttribute("cy", s.y);
      carPulse.setAttribute("cx", s.x); carPulse.setAttribute("cy", s.y);
      const trailStart = Math.max(0, s.idx - 16);
      const tPts = samples.slice(trailStart, s.idx + 1).map((p) => `${{p.x}},${{p.y}}`);
      tPts.push(`${{s.x.toFixed(1)}},${{s.y.toFixed(1)}}`);
      trailPath.setAttribute("points", tPts.join(" "));

      // Playhead
      const px = tx(s.t);
      playheadLine.setAttribute("x1", px); playheadLine.setAttribute("x2", px);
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
        cSub.textContent = `Entry ${{activeC.entrySpeedKmh}} → Min ${{activeC.minSpeedKmh}} km/h`;
        const bStr = activeC.brakeDecelG !== null ? `${{activeC.brakeDecelG.toFixed(2)}}g brk` : "";
        const eStr = activeC.exitAccelG !== null ? `+${{activeC.exitAccelG.toFixed(2)}}g exit` : "";
        cStat.innerHTML = `<div style="color:var(--slow)">${{bStr}}</div><div style="color:var(--fast)">${{eStr}}</div>`;
        stageDetail.textContent = `Turn ${{activeC.id}} (${{activeC.entryTrigger}}) · Min ${{activeC.minSpeedKmh}} km/h ${{bStr ? '· ' + bStr : ''}} ${{eStr ? '· ' + eStr : ''}}`;
      }} else {{
        cBanner.className = "corner-banner";
        cTitle.textContent = s.spd > 275 ? "Full-Throttle Straight" : "Transition / Approach";
        cSub.textContent = `Lap progress ${{(s.t / LAP_DUR * 100).toFixed(0)}}%`;
        cStat.innerHTML = "";
        stageDetail.textContent = `${{Math.round(s.spd)}} km/h · Gear ${{s.gear}} · ${{Math.round(s.rpm).toLocaleString()}} rpm · ${{s.brk ? 'BRAKE ON' : Math.round(s.thr) + '% Throttle'}}`;
      }}

      // Drive real-time V6 audio synth
      const synthActive = activeMode === "theatre" && playing && audioEnabled;
      synth.update(s, synthActive, playbackRate, isGearStep);
      synthPill.textContent = synthActive
        ? `V6 Synth LIVE · ${{f0}} Hz`
        : audioEnabled ? "V6 Synth · Ready" : "V6 Synth · Muted";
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
      playBtn.textContent = playing ? "❚❚ Pause" : "▶ Play with V6 Synth";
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
      audioBtn.textContent = audioEnabled ? "🔊 Synth Audio: ON" : "🔇 Synth Audio: OFF";
      audioBtn.className = audioEnabled ? "btn audio-on" : "btn";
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

    // Mixer sliders
    ["master", "exhaust", "grit", "wind"].forEach((k) => {{
      const inp = document.getElementById("mix-" + k);
      const lbl = document.getElementById("val-" + k);
      inp.addEventListener("input", () => {{
        mix[k] = parseFloat(inp.value);
        lbl.textContent = Math.round(mix[k] * 100) + "%";
      }});
    }});

    // Stage mode switching (Telemetry Theatre vs Local Video)
    const stageOverlayIds = ["stage-map", "stage-overlay-tl", "stage-overlay-tr", "stage-legend"];
    const syncRow = document.getElementById("sync-row");
    function setStageMode(m) {{
      activeMode = m;
      document.getElementById("mode-theatre").classList.toggle("active", m === "theatre");
      document.getElementById("mode-local").classList.toggle("active", m === "local");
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
        playBtn.textContent = playing ? "❚❚ Pause" : "▶ Play with V6 Synth";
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
          if (lapTime >= LAP_DUR) lapTime = 0;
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
