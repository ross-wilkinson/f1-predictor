"""Generate a time-synced video + left-hand F1 telemetry overlay cockpit (Leclerc 2022 Bahrain Q Pole Lap)."""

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

    # Use merged telemetry (Speed, Throttle, Brake, nGear, RPM, Distance, X, Y, Time)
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

    # Normalize track XY into 320 x 200 SVG box preserving aspect ratio
    xs = tel["X"].to_numpy(dtype=float)
    ys = tel["Y"].to_numpy(dtype=float)
    c_xs = corners_df["X"].dropna().to_numpy(dtype=float) if "X" in corners_df.columns else xs
    c_ys = corners_df["Y"].dropna().to_numpy(dtype=float) if "Y" in corners_df.columns else ys
    min_x, max_x = float(min(xs.min(), c_xs.min())), float(max(xs.max(), c_xs.max()))
    min_y, max_y = float(min(ys.min(), c_ys.min())), float(max(ys.max(), c_ys.max()))
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)
    pad = 18.0
    mw, mh = 320.0, 200.0
    scale = min((mw - 2 * pad) / span_x, (mh - 2 * pad) / span_y)
    off_x = pad + ((mw - 2 * pad) - span_x * scale) / 2.0
    off_y = pad + ((mh - 2 * pad) - span_y * scale) / 2.0

    def to_svg(xv: float, yv: float) -> tuple[float, float]:
        sx = off_x + (xv - min_x) * scale
        sy = mh - (off_y + (yv - min_y) * scale)
        return round(sx, 1), round(sy, 1)

    # Compute longitudinal acceleration in g
    v_mps = tel["Speed"].to_numpy(dtype=float) / 3.6
    t_arr = tel["t_sec"].to_numpy(dtype=float)
    d_arr = tel["Distance"].to_numpy(dtype=float)
    thr_arr = tel["Throttle"].to_numpy(dtype=float)
    brk_arr = tel["BrakeNum"].to_numpy(dtype=int)

    # Resample/deduplicate identical timestamps for clean gradient
    dt_grad = np.gradient(t_arr)
    dt_grad = np.where(np.abs(dt_grad) < 1e-3, np.nan, dt_grad)
    ax_raw_g = np.gradient(v_mps) / dt_grad / G_ACCEL
    ax_raw_g = np.clip(np.nan_to_num(ax_raw_g, nan=0.0), -6.5, 2.8)
    kernel = np.ones(7) / 7.0
    ax_smooth_g = np.convolve(ax_raw_g, kernel, mode="same")

    # Bounded corners + Brake ON entry detection + kinematic g-loads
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

        # Exit traction window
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

        sx, sy = to_svg(float(crow["X"]), float(crow["Y"])) if pd.notna(crow.get("X")) else to_svg(float(tel["X"].iloc[min_idx]), float(tel["Y"].iloc[min_idx]))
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

    # Downsample merged telemetry slightly (~360 points across 90s -> ~4 Hz crisp, tiny JSON, interpolated at 60fps in JS!)
    step = max(1, len(tel) // 360)
    samples = []
    for i in range(0, len(tel), step):
        sx, sy = to_svg(float(tel["X"].iloc[i]), float(tel["Y"].iloc[i]))
        samples.append(
            {
                "t": round(float(t_arr[i]), 3),
                "d": round(float(d_arr[i]), 1),
                "spd": round(float(tel["Speed"].iloc[i]), 1),
                "thr": round(float(thr_arr[i]), 0),
                "brk": int(brk_arr[i]),
                "gear": int(tel["nGear"].iloc[i]),
                "rpm": int(round(float(tel["RPM"].iloc[i]))),
                "ax": round(float(ax_smooth_g[i]), 2),
                "x": sx,
                "y": sy,
            }
        )
    # Guarantee final sample included
    if samples[-1]["t"] < round(float(t_arr[-1]), 3):
        sx, sy = to_svg(float(tel["X"].iloc[-1]), float(tel["Y"].iloc[-1]))
        samples.append(
            {
                "t": round(float(t_arr[-1]), 3),
                "d": round(float(d_arr[-1]), 1),
                "spd": round(float(tel["Speed"].iloc[-1]), 1),
                "thr": round(float(thr_arr[-1]), 0),
                "brk": int(brk_arr[-1]),
                "gear": int(tel["nGear"].iloc[-1]),
                "rpm": int(round(float(tel["RPM"].iloc[-1]))),
                "ax": round(float(ax_smooth_g[-1]), 2),
                "x": sx,
                "y": sy,
            }
        )

    mins = int(lap_time_s // 60)
    secs = lap_time_s - mins * 60
    lap_time_str = f"{mins}:{secs:06.3f}"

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
            "defaultOffsetSec": 7.0,
        },
        "samples": samples,
        "corners": corners_list,
    }

    html = _render_overlay_html(payload)
    out = output_path or (PATHS.root / "artifacts" / "leclerc_bahrain_overlay.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")

    # Also publish into web/public so it is served on http://127.0.0.1:5174/leclerc_bahrain_overlay.html
    pub = PATHS.root / "web" / "public" / "leclerc_bahrain_overlay.html"
    pub.parent.mkdir(parents=True, exist_ok=True)
    pub.write_text(html, encoding="utf-8")
    print(f"Generated {out} & {pub} ({out.stat().st_size / 1024:.1f} KB, {len(samples)} samples, {len(corners_list)} corners)")
    return out


def _render_overlay_html(payload: dict[str, Any]) -> str:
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
  <title>Onboard Telemetry Overlay — {meta['driver']} {meta['year']} {meta['eventName']} Pole Lap</title>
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
    /* Top broadcast header */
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
    .controls {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }}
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
      padding: 5px 11px;
      border-radius: 999px;
      cursor: pointer;
    }}
    .seg button.active {{
      background: #0071e3;
      color: #ffffff;
    }}
    .btn {{
      border: 1px solid var(--border);
      background: var(--subtle);
      color: var(--ink);
      font-size: 12px;
      font-weight: 600;
      padding: 5px 10px;
      border-radius: 9px;
      cursor: pointer;
    }}
    .btn:hover {{ border-color: var(--accent); }}
    .btn.primary {{ background: #0071e3; border-color: #0071e3; color: #fff; }}
    .btn.primary:hover {{ background: #0077ed; }}
    .btn.danger {{ background: rgba(232, 0, 45, 0.16); border-color: rgba(232, 0, 45, 0.5); color: #ff6961; }}

    /* Main split cockpit: Left Telemetry Rail + Right Video Stage */
    .cockpit {{
      display: grid;
      grid-template-columns: 380px minmax(0, 1fr);
      min-height: calc(100vh - 53px);
    }}
    @media (max-width: 1040px) {{
      .cockpit {{ grid-template-columns: 1fr; }}
    }}

    /* Left Telemetry Sidebar */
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
      padding: 11px 13px;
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

    /* Live Speed + Gear + Pedals HUD */
    .hud-top {{
      display: grid;
      grid-template-columns: 1fr auto;
      align-items: center;
      gap: 10px;
    }}
    .speed-val {{
      font-size: 44px;
      font-weight: 800;
      line-height: 1;
      letter-spacing: -0.04em;
    }}
    .speed-unit {{ font-size: 12px; font-weight: 600; color: var(--muted); margin-left: 4px; }}
    .gear-box {{
      width: 58px;
      height: 58px;
      border-radius: 13px;
      background: var(--subtle);
      border: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
    }}
    .gear-lbl {{ font-size: 9px; font-weight: 700; color: var(--muted); letter-spacing: 0.08em; }}
    .gear-num {{ font-size: 26px; font-weight: 800; line-height: 1.05; color: var(--accent); }}

    .rpm-row {{ margin-top: 8px; }}
    .rpm-meta {{ display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); margin-bottom: 4px; }}
    .bar-track {{
      height: 7px;
      width: 100%;
      border-radius: 999px;
      background: var(--subtle);
      overflow: hidden;
    }}
    .bar-fill {{ height: 100%; border-radius: 999px; transition: width 40ms linear; }}

    .pedal-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      margin-top: 10px;
    }}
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
      background: rgba(255, 69, 58, 0.25);
      border-color: var(--slow);
      color: #ff6961;
      box-shadow: 0 0 12px rgba(255, 69, 58, 0.35);
    }}

    /* Bi-directional Longitudinal G bar */
    .g-wrap {{ margin-top: 10px; }}
    .g-track {{
      position: relative;
      height: 10px;
      border-radius: 999px;
      background: var(--subtle);
      overflow: hidden;
    }}
    .g-zero {{
      position: absolute;
      left: 72%;
      top: 0;
      bottom: 0;
      width: 1.5px;
      background: var(--muted);
    }}
    .g-fill-neg {{
      position: absolute;
      right: 28%;
      top: 0;
      bottom: 0;
      background: var(--slow);
    }}
    .g-fill-pos {{
      position: absolute;
      left: 72%;
      top: 0;
      bottom: 0;
      background: var(--fast);
    }}

    /* Active Corner Callout */
    .corner-banner {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      padding: 9px 11px;
      border-radius: 12px;
      background: var(--subtle);
      border: 1px solid var(--border);
    }}
    .corner-banner.slow {{ border-color: rgba(255, 69, 58, 0.55); background: rgba(255, 69, 58, 0.10); }}
    .corner-banner.medium {{ border-color: rgba(255, 179, 64, 0.55); background: rgba(255, 179, 64, 0.10); }}
    .corner-banner.fast {{ border-color: rgba(48, 209, 88, 0.55); background: rgba(48, 209, 88, 0.10); }}
    .corner-title {{ font-size: 13px; font-weight: 800; }}
    .corner-sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
    .corner-stat {{ text-align: right; font-size: 11.5px; font-weight: 700; white-space: nowrap; }}

    /* Mini Track Map & Stacked Time-Series Traces */
    svg.mini-map {{ width: 100%; height: auto; display: block; }}
    svg.trace {{ width: 100%; height: auto; display: block; cursor: pointer; user-select: none; }}
    .jump-chips {{
      display: flex;
      flex-wrap: wrap;
      gap: 5px;
      margin-top: 7px;
    }}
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

    /* Right Video Stage */
    .stage-col {{
      display: flex;
      flex-direction: column;
      padding: 16px 20px;
      gap: 12px;
      background: radial-gradient(circle at top right, rgba(232, 0, 45, 0.08), transparent 45%);
    }}
    .video-shell {{
      position: relative;
      width: 100%;
      aspect-ratio: 16 / 9;
      background: #0a0a0c;
      border: 1px solid var(--border);
      border-radius: 16px;
      overflow: hidden;
      box-shadow: 0 18px 48px rgba(0, 0, 0, 0.55);
    }}
    .video-shell iframe, .video-shell video {{
      width: 100%;
      height: 100%;
      border: 0;
      display: block;
      background: #000;
    }}
    .fallback-overlay {{
      position: absolute;
      inset: 0;
      background: #0b0b0e;
      display: none;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      text-align: center;
      padding: 28px;
      gap: 12px;
    }}
    .fallback-overlay.show {{ display: flex; }}
    .fallback-overlay h3 {{ margin: 0; font-size: 18px; }}
    .fallback-overlay p {{ margin: 0; font-size: 13px; color: var(--muted); max-width: 54ch; line-height: 1.5; }}
    .fallback-actions {{ display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; margin-top: 6px; }}

    /* Sync Bar beneath video */
    .sync-bar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 12px 14px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      font-size: 12.5px;
    }}
    .sync-group {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }}
    .sync-input {{
      width: 72px;
      background: var(--subtle);
      color: var(--ink);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 4px 8px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12.5px;
      font-weight: 700;
      text-align: right;
    }}
    .scrubber {{ width: 100%; accent-color: #0071e3; cursor: pointer; }}
    .sim-bar {{
      display: none;
      flex-direction: column;
      gap: 8px;
      padding: 12px 14px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
    }}
    .sim-bar.show {{ display: flex; }}
    .hint-box {{
      font-size: 12px;
      color: var(--muted);
      line-height: 1.5;
      padding: 10px 14px;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: rgba(22, 22, 24, 0.7);
    }}
    a.yt-link {{ color: var(--accent); text-decoration: none; font-weight: 600; }}
    a.yt-link:hover {{ text-decoration: underline; }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <span class="brand-bar"></span>
      <div>
        <div>{meta['driver']} · {meta['year']} {meta['eventName']} Pole Lap ({meta['lapTime']})</div>
        <div class="brand-sub">{meta['team']} · {meta['compound']} · Time-Synced Raw &amp; Derived Telemetry Cockpit</div>
      </div>
    </div>
    <div class="controls">
      <div class="seg" role="radiogroup" aria-label="Playback source">
        <button type="button" id="mode-yt" class="active">YouTube Onboard</button>
        <button type="button" id="mode-local">Local Video</button>
        <button type="button" id="mode-sim">Telemetry Replay</button>
      </div>
      <a class="btn" href="http://127.0.0.1:5174/" style="text-decoration:none">← Main App</a>
    </div>
  </header>

  <main class="cockpit">
    <!-- LEFT-HAND TIME-SYNCED TELEMETRY PANEL -->
    <aside class="rail" aria-label="Time-synced telemetry overlay">
      <!-- 1. Live HUD -->
      <section class="panel">
        <div class="panel-title">
          <span>Live Car Telemetry</span>
          <span class="tabular" id="hud-clock">t = 0:00.00 / {meta['lapTime']}</span>
        </div>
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
            <span>Engine RPM</span>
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

      <!-- 2. Active Corner Callout -->
      <section id="corner-banner" class="corner-banner">
        <div>
          <div class="corner-title" id="c-title">Start / Finish Straight</div>
          <div class="corner-sub" id="c-sub">Press Play or click any turn trace below</div>
        </div>
        <div class="corner-stat tabular" id="c-stat"></div>
      </section>

      <!-- 3. Live Mini Bahrain Track Map -->
      <section class="panel" style="padding:10px">
        <div class="panel-title">
          <span>Bahrain Track Position</span>
          <span>15 Turns · Live GPS</span>
        </div>
        <svg id="mini-map" class="mini-map" viewBox="0 0 320 200"></svg>
      </section>

      <!-- 4. Stacked Live Traces (Click to Seek!) -->
      <section class="panel" style="padding:10px 12px">
        <div class="panel-title">
          <span>Traces (Click to Seek)</span>
          <span>Speed · Pedals · g</span>
        </div>
        <svg id="trace-stack" class="trace" viewBox="0 0 350 225"></svg>
        <div class="jump-chips" id="jump-chips"></div>
      </section>
    </aside>

    <!-- RIGHT-HAND VIDEO STAGE + SYNC CONTROLS -->
    <section class="stage-col">
      <div class="video-shell" id="video-shell">
        <div id="yt-player"></div>
        <video id="local-video" controls playsinline style="display:none"></video>

        <!-- Standalone / Fallback Overlay -->
        <div id="fallback-overlay" class="fallback-overlay">
          <h3 id="fb-title">YouTube Embedding Restricted by Formula 1</h3>
          <p id="fb-desc">
            The official FORMULA 1 YouTube channel blocks third-party iframe playback on some onboard
            clips (YouTube Error 150/101). You can still run the exact 60 fps time-synced telemetry
            overlay by loading a local video file or using Telemetry Replay mode alongside the YouTube clip.
          </p>
          <div class="fallback-actions">
            <button type="button" class="btn primary" id="fb-sim-btn">Launch 60fps Telemetry Replay</button>
            <button type="button" class="btn" id="fb-local-btn">Drop / Load Local MP4</button>
            <a
              class="btn"
              href="https://www.youtube.com/watch?v={meta['youtubeId']}"
              target="_blank"
              rel="noopener noreferrer"
              style="text-decoration:none"
            >
              Open on YouTube ↗
            </a>
          </div>
          <div style="display:flex;gap:6px;align-items:center;margin-top:8px;max-width:440px;width:100%">
            <input
              type="text"
              id="custom-yt-input"
              placeholder="Or paste any embeddable YouTube URL / ID…"
              style="flex:1;background:var(--subtle);color:var(--ink);border:1px solid var(--border);border-radius:9px;padding:6px 10px;font-size:12px"
            />
            <button type="button" class="btn" id="custom-yt-load">Load YT</button>
          </div>
        </div>
      </div>

      <!-- Hidden local file input -->
      <input type="file" id="file-input" accept="video/*" style="display:none" />

      <!-- Sync Calibration Bar -->
      <div class="sync-bar">
        <div class="sync-group">
          <strong style="font-size:12px">Video Sync Offset:</strong>
          <button type="button" class="btn" id="nudge-m05">-0.5s</button>
          <button type="button" class="btn" id="nudge-m01">-0.1s</button>
          <input type="number" step="0.1" id="offset-input" class="sync-input" value="{meta['defaultOffsetSec']}" aria-label="Lap start offset in seconds" />
          <span style="color:var(--muted)">s</span>
          <button type="button" class="btn" id="nudge-p01">+0.1s</button>
          <button type="button" class="btn" id="nudge-p05">+0.5s</button>
        </div>
        <div class="sync-group">
          <button type="button" class="btn primary" id="mark-sf-btn" title="Set current video timestamp as Lap Start (t = 0.00s)">
            Mark S/F Line Now (t = 0.0s)
          </button>
          <button type="button" class="btn" id="pick-file-btn">Load Local Video…</button>
        </div>
      </div>

      <!-- Built-in Telemetry Replay Transport (shown in Telemetry Replay mode) -->
      <div class="sim-bar" id="sim-bar">
        <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px">
          <div class="sync-group">
            <button type="button" class="btn primary" id="sim-play">▶ Play Lap</button>
            <button type="button" class="btn" id="sim-reset">↺ Reset</button>
            <span style="color:var(--muted);font-size:12px;margin-left:6px">Speed:</span>
            <button type="button" class="btn sim-rate" data-rate="0.25">0.25×</button>
            <button type="button" class="btn sim-rate" data-rate="0.5">0.5×</button>
            <button type="button" class="btn sim-rate primary" data-rate="1">1×</button>
          </div>
          <span class="tabular" id="sim-time-lbl" style="font-size:12px;color:var(--muted)">0:00.00 / {meta['lapTime']}</span>
        </div>
        <input type="range" id="sim-scrub" class="scrubber" min="0" max="{meta['lapDurationSec']}" step="0.05" value="0" />
      </div>

      <div class="hint-box">
        <strong>How to nail exact frame sync:</strong> Pause the onboard video right as Leclerc crosses the
        <strong>Start/Finish gantry</strong> at the beginning of the flying lap and click
        <strong>Mark S/F Line Now</strong> (or fine-tune with <code>±0.1s</code>). Click anywhere on the
        left-hand telemetry traces—or any heavy-braking corner chip—to jump straight to that braking zone.
        Source clip:
        <a class="yt-link" href="https://www.youtube.com/watch?v={meta['youtubeId']}" target="_blank" rel="noopener noreferrer">
          youtube.com/watch?v={meta['youtubeId']}
        </a>.
      </div>
    </section>
  </main>

  <script>
    const DATA = {data_json};
    const samples = DATA.samples;
    const corners = DATA.corners;
    const LAP_DUR = DATA.meta.lapDurationSec;
    const YT_ID = DATA.meta.youtubeId;

    let activeMode = "yt"; // "yt" | "local" | "sim"
    let lapOffsetSec = DATA.meta.defaultOffsetSec;
    let ytPlayer = null;
    let ytReady = false;
    let simPlaying = false;
    let simLapTime = 0;
    let simRate = 1.0;
    let lastRafTs = performance.now();

    const svgNS = "http://www.w3.org/2000/svg";
    function el(tag, attrs, parent) {{
      const n = document.createElementNS(svgNS, tag);
      for (const [k, v] of Object.entries(attrs || {{}})) n.setAttribute(k, String(v));
      if (parent) parent.appendChild(n);
      return n;
    }}

    // Interpolate telemetry smoothly at any lapTime t in [0, LAP_DUR]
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
      return {{
        t: tc,
        d: a.d + (b.d - a.d) * f,
        spd: a.spd + (b.spd - a.spd) * f,
        thr: a.thr + (b.thr - a.thr) * f,
        brk: f < 0.5 ? a.brk : b.brk,
        gear: f < 0.5 ? a.gear : b.gear,
        rpm: a.rpm + (b.rpm - a.rpm) * f,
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

    // 1. Build Mini Bahrain Track Map SVG
    const mapSvg = document.getElementById("mini-map");
    let carDotHalo, carDot;
    {{
      const speedColor = (s) => s < 130 ? "#ff453a" : s <= 210 ? "#ffb340" : s <= 275 ? "#30d158" : "#2997ff";
      const allPts = samples.map((p) => `${{p.x}},${{p.y}}`).join(" ");
      el("polyline", {{ points: allPts, fill: "none", stroke: "#2c2c30", "stroke-width": 8, "stroke-linecap": "round", "stroke-linejoin": "round" }}, mapSvg);
      for (let i = 0; i < samples.length - 1; i++) {{
        const p = samples[i], q = samples[i + 1];
        el("line", {{ x1: p.x, y1: p.y, x2: q.x, y2: q.y, stroke: speedColor(p.spd), "stroke-width": 4, "stroke-linecap": "round" }}, mapSvg);
      }}
      // Turn dots
      corners.forEach((c) => {{
        const g = el("g", {{ style: "cursor:pointer" }}, mapSvg);
        g.addEventListener("click", () => seekToLapTime(Math.max(0, c.tStart - 0.5)));
        el("circle", {{ cx: c.x, cy: c.y, r: 4.5, fill: "#161618", stroke: "#98989d", "stroke-width": 1.2 }}, g);
        const txt = el("text", {{ x: c.x, y: c.y + 2.5, "text-anchor": "middle", "font-size": 6.5, "font-weight": 700, fill: "#f5f5f7" }}, g);
        txt.textContent = c.id;
      }});
      carDotHalo = el("circle", {{ cx: samples[0].x, cy: samples[0].y, r: 10, fill: "#e8002d", opacity: 0.32 }}, mapSvg);
      carDot = el("circle", {{ cx: samples[0].x, cy: samples[0].y, r: 5.5, fill: "#e8002d", stroke: "#ffffff", "stroke-width": 2 }}, mapSvg);
    }}

    // 2. Build Stacked Mini Time-Series SVG (Speed + Pedals + Longitudinal g)
    const traceSvg = document.getElementById("trace-stack");
    const TW = 350, TP = {{ l: 28, r: 8 }};
    const tx = (t) => TP.l + (t / LAP_DUR) * (TW - TP.l - TP.r);
    let playheadLine;
    {{
      // Band 1: Speed (y: 8..72)
      const sy = (v) => 72 - (v / 340) * 62;
      el("text", {{ x: 2, y: 16, "font-size": 8.5, fill: "#98989d", "font-weight": 700 }}, traceSvg).textContent = "KM/H";
      el("line", {{ x1: TP.l, y1: 72, x2: TW - TP.r, y2: 72, stroke: "#2c2c30" }}, traceSvg);
      corners.forEach((c) => {{
        if (c.isHeavyBraking) {{
          el("rect", {{ x: tx(c.tTrigger), y: 8, width: Math.max(2, tx(c.tMin) - tx(c.tTrigger)), height: 64, fill: "rgba(255,69,58,0.16)" }}, traceSvg);
        }}
      }});
      el("polyline", {{ points: samples.map((s) => `${{tx(s.t).toFixed(1)}},${{sy(s.spd).toFixed(1)}}`).join(" "), fill: "none", stroke: "#2997ff", "stroke-width": 1.8 }}, traceSvg);

      // Band 2: Throttle & Brake (y: 86..136)
      const py = (v) => 136 - (v / 105) * 48;
      el("text", {{ x: 2, y: 94, "font-size": 8.5, fill: "#98989d", "font-weight": 700 }}, traceSvg).textContent = "PED";
      el("line", {{ x1: TP.l, y1: 136, x2: TW - TP.r, y2: 136, stroke: "#2c2c30" }}, traceSvg);
      el("polyline", {{ points: samples.map((s) => `${{tx(s.t).toFixed(1)}},${{py(s.thr).toFixed(1)}}`).join(" "), fill: "none", stroke: "#30d158", "stroke-width": 1.5 }}, traceSvg);
      el("polyline", {{ points: samples.map((s) => `${{tx(s.t).toFixed(1)}},${{py(s.brk * 100).toFixed(1)}}`).join(" "), fill: "none", stroke: "#ff453a", "stroke-width": 1.3 }}, traceSvg);

      // Band 3: Longitudinal a_x (g) (y: 150..212, range -5.5..+2.2)
      const ay = (v) => 212 - ((Math.max(-5.5, Math.min(2.2, v)) + 5.5) / 7.7) * 60;
      const ay0 = ay(0);
      el("text", {{ x: 2, y: 158, "font-size": 8.5, fill: "#98989d", "font-weight": 700 }}, traceSvg).textContent = "G";
      el("line", {{ x1: TP.l, y1: ay0, x2: TW - TP.r, y2: ay0, stroke: "#52525b", "stroke-dasharray": "2 2" }}, traceSvg);
      el("line", {{ x1: TP.l, y1: 212, x2: TW - TP.r, y2: 212, stroke: "#2c2c30" }}, traceSvg);
      el("polyline", {{ points: samples.map((s) => `${{tx(s.t).toFixed(1)}},${{ay(s.ax).toFixed(1)}}`).join(" "), fill: "none", stroke: "#ffb340", "stroke-width": 1.6 }}, traceSvg);

      // Time axis labels
      [0, 30, 60, 90].forEach((ts) => {{
        const t = el("text", {{ x: tx(ts), y: 223, "text-anchor": "middle", "font-size": 8.5, fill: "#98989d" }}, traceSvg);
        t.textContent = ts + "s";
      }});

      playheadLine = el("line", {{ x1: TP.l, y1: 6, x2: TP.l, y2: 214, stroke: "#ffffff", "stroke-width": 1.8 }}, traceSvg);

      traceSvg.addEventListener("click", (e) => {{
        const r = traceSvg.getBoundingClientRect();
        const sx = ((e.clientX - r.left) / r.width) * TW;
        const frac = Math.max(0, Math.min(1, (sx - TP.l) / (TW - TP.l - TP.r)));
        seekToLapTime(frac * LAP_DUR);
      }});
    }}

    // Quick Heavy-Braking Corner Jump Chips
    const chipsDiv = document.getElementById("jump-chips");
    corners.filter((c) => c.isHeavyBraking || c.id === "10" || c.id === "15").forEach((c) => {{
      const b = document.createElement("button");
      b.type = "button";
      b.className = "chip" + (c.isHeavyBraking ? " heavy" : "");
      b.textContent = `T${{c.id}}${{c.brakeDecelG ? ' ' + c.brakeDecelG.toFixed(1) + 'g' : ''}}`;
      b.title = `Jump to Turn ${{c.id}} (${{c.entryTrigger}}, min ${{c.minSpeedKmh}} km/h)`;
      b.addEventListener("click", () => seekToLapTime(Math.max(0, c.tTrigger - 1.0)));
      chipsDiv.appendChild(b);
    }});

    // Render HUD from a lap time t
    const hudClock = document.getElementById("hud-clock");
    const hudSpeed = document.getElementById("hud-speed");
    const hudDist = document.getElementById("hud-dist");
    const hudGear = document.getElementById("hud-gear");
    const hudRpm = document.getElementById("hud-rpm");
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

    function renderTelemetry(lapT) {{
      const s = sampleAt(lapT);
      hudClock.textContent = `t = ${{fmtClock(s.t)}} / {meta['lapTime']}`;
      hudSpeed.textContent = Math.round(s.spd);
      hudDist.textContent = `${{Math.round(s.d)}} m`;
      hudGear.textContent = s.gear > 0 ? s.gear : "-";
      hudRpm.textContent = `${{Math.round(s.rpm).toLocaleString()}} rpm`;

      const rpmPct = Math.max(0, Math.min(100, ((s.rpm - 4000) / 9000) * 100));
      barRpm.style.width = `${{rpmPct}}%`;
      barRpm.style.background = s.rpm > 11800 ? "#ff453a" : s.rpm > 10500 ? "#ffb340" : "#30d158";

      const thrPct = Math.round(s.thr);
      hudThr.textContent = `${{thrPct}}%`;
      barThr.style.width = `${{thrPct}}%`;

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

      // Move live car dot & vertical playhead
      carDot.setAttribute("cx", s.x);
      carDot.setAttribute("cy", s.y);
      carDotHalo.setAttribute("cx", s.x);
      carDotHalo.setAttribute("cy", s.y);
      const px = tx(s.t);
      playheadLine.setAttribute("x1", px);
      playheadLine.setAttribute("x2", px);

      // Active corner banner
      const activeC = corners.find((c) => s.t >= c.tStart && s.t <= c.tEnd);
      if (activeC) {{
        cBanner.className = `corner-banner ${{activeC.regime}}`;
        cTitle.textContent = `Turn ${{activeC.id}} · ${{activeC.regime.toUpperCase()}} (${{activeC.entryTrigger}})`;
        cSub.textContent = `Entry ${{activeC.entrySpeedKmh}} → Min ${{activeC.minSpeedKmh}} km/h`;
        const bStr = activeC.brakeDecelG !== null ? `${{activeC.brakeDecelG.toFixed(2)}}g brk` : "";
        const eStr = activeC.exitAccelG !== null ? `+${{activeC.exitAccelG.toFixed(2)}}g exit` : "";
        cStat.innerHTML = `<div style="color:var(--slow)">${{bStr}}</div><div style="color:var(--fast)">${{eStr}}</div>`;
      }} else {{
        cBanner.className = "corner-banner";
        cTitle.textContent = s.spd > 275 ? "Full-Throttle Straight" : "Transition / Approach";
        cSub.textContent = `Lap progress ${{(s.t / LAP_DUR * 100).toFixed(0)}}%`;
        cStat.innerHTML = "";
      }}
    }}

    // Playback source switching & seeking
    const localVideo = document.getElementById("local-video");
    const fallbackOverlay = document.getElementById("fallback-overlay");
    const simBar = document.getElementById("sim-bar");
    const simScrub = document.getElementById("sim-scrub");
    const simTimeLbl = document.getElementById("sim-time-lbl");
    const simPlayBtn = document.getElementById("sim-play");
    const offsetInput = document.getElementById("offset-input");

    function setMode(next) {{
      activeMode = next;
      ["yt", "local", "sim"].forEach((m) => {{
        document.getElementById("mode-" + m).classList.toggle("active", m === next);
      }});
      const ytEl = document.getElementById("yt-player");
      ytEl.style.display = next === "yt" ? "block" : "none";
      localVideo.style.display = next === "local" ? "block" : "none";
      simBar.classList.toggle("show", next === "sim");
      if (next === "sim") {{
        fallbackOverlay.classList.add("show");
        document.getElementById("fb-title").textContent = "Standalone 60fps Telemetry Replay Active";
        document.getElementById("fb-desc").textContent =
          "Use Play/Pause, slow-motion speed controls (0.25× / 0.5× / 1×), or click any corner on the left-hand traces to inspect Leclerc's pole lap frame-by-frame.";
      }} else if (next === "local") {{
        fallbackOverlay.classList.remove("show");
        if (!localVideo.src) document.getElementById("file-input").click();
      }} else {{
        fallbackOverlay.classList.remove("show");
      }}
    }}

    function getCurrentVideoTime() {{
      if (activeMode === "yt" && ytPlayer && ytReady && typeof ytPlayer.getCurrentTime === "function") {{
        return ytPlayer.getCurrentTime();
      }}
      if (activeMode === "local") return localVideo.currentTime || 0;
      return simLapTime + lapOffsetSec;
    }}

    function seekToLapTime(lapT) {{
      const clamped = Math.max(0, Math.min(LAP_DUR, lapT));
      if (activeMode === "yt" && ytPlayer && ytReady && typeof ytPlayer.seekTo === "function") {{
        ytPlayer.seekTo(Math.max(0, clamped + lapOffsetSec), true);
      }} else if (activeMode === "local" && localVideo.src) {{
        localVideo.currentTime = Math.max(0, clamped + lapOffsetSec);
      }} else {{
        simLapTime = clamped;
        simScrub.value = clamped;
      }}
      renderTelemetry(clamped);
    }}

    function setOffset(val) {{
      lapOffsetSec = Math.round(val * 100) / 100;
      offsetInput.value = lapOffsetSec.toFixed(1);
    }}

    document.getElementById("mode-yt").addEventListener("click", () => setMode("yt"));
    document.getElementById("mode-local").addEventListener("click", () => setMode("local"));
    document.getElementById("mode-sim").addEventListener("click", () => setMode("sim"));
    document.getElementById("fb-sim-btn").addEventListener("click", () => {{ setMode("sim"); simPlaying = true; simPlayBtn.textContent = "❚❚ Pause"; }});
    document.getElementById("fb-local-btn").addEventListener("click", () => {{ setMode("local"); document.getElementById("file-input").click(); }});
    document.getElementById("pick-file-btn").addEventListener("click", () => document.getElementById("file-input").click());

    // Drag-and-drop local video directly onto the 16:9 stage
    const shell = document.getElementById("video-shell");
    shell.addEventListener("dragover", (e) => {{ e.preventDefault(); shell.style.borderColor = "#2997ff"; }});
    shell.addEventListener("dragleave", () => {{ shell.style.borderColor = "var(--border)"; }});
    shell.addEventListener("drop", (e) => {{
      e.preventDefault();
      shell.style.borderColor = "var(--border)";
      const file = e.dataTransfer?.files?.[0];
      if (!file) return;
      localVideo.src = URL.createObjectURL(file);
      setMode("local");
      localVideo.play().catch(() => {{}});
    }});

    // Allow pasting any embeddable YouTube URL or 11-char ID
    document.getElementById("custom-yt-load").addEventListener("click", () => {{
      const raw = (document.getElementById("custom-yt-input").value || "").trim();
      const match = raw.match(/(?:v=|youtu\\.be\\/|embed\\/)([A-Za-z0-9_-]{{11}})/) || raw.match(/^([A-Za-z0-9_-]{{11}})$/);
      if (!match) return;
      fallbackOverlay.classList.remove("show");
      setMode("yt");
      if (ytPlayer && ytReady && typeof ytPlayer.loadVideoById === "function") {{
        ytPlayer.loadVideoById(match[1]);
      }}
    }});

    document.getElementById("file-input").addEventListener("change", (e) => {{
      const file = e.target.files?.[0];
      if (!file) return;
      localVideo.src = URL.createObjectURL(file);
      setMode("local");
      localVideo.play().catch(() => {{}});
    }});

    document.getElementById("nudge-m05").addEventListener("click", () => setOffset(lapOffsetSec - 0.5));
    document.getElementById("nudge-m01").addEventListener("click", () => setOffset(lapOffsetSec - 0.1));
    document.getElementById("nudge-p01").addEventListener("click", () => setOffset(lapOffsetSec + 0.1));
    document.getElementById("nudge-p05").addEventListener("click", () => setOffset(lapOffsetSec + 0.5));
    offsetInput.addEventListener("change", () => setOffset(parseFloat(offsetInput.value) || 0));
    document.getElementById("mark-sf-btn").addEventListener("click", () => {{
      const vt = getCurrentVideoTime();
      setOffset(vt);
      renderTelemetry(0);
    }});

    // Standalone Replay controls
    simPlayBtn.addEventListener("click", () => {{
      simPlaying = !simPlaying;
      simPlayBtn.textContent = simPlaying ? "❚❚ Pause" : "▶ Play Lap";
    }});
    document.getElementById("sim-reset").addEventListener("click", () => {{
      simLapTime = 0;
      simScrub.value = 0;
      renderTelemetry(0);
    }});
    simScrub.addEventListener("input", () => {{
      simLapTime = parseFloat(simScrub.value) || 0;
      renderTelemetry(simLapTime);
    }});
    document.querySelectorAll(".sim-rate").forEach((btn) => {{
      btn.addEventListener("click", () => {{
        simRate = parseFloat(btn.dataset.rate) || 1;
        document.querySelectorAll(".sim-rate").forEach((b) => b.classList.remove("primary"));
        btn.classList.add("primary");
      }});
    }});

    // YouTube IFrame Player API bootstrap
    window.onYouTubeIframeAPIReady = function () {{
      const playerVars = {{ rel: 0, modestbranding: 1, playsinline: 1 }};
      if (window.location.protocol.startsWith("http")) {{
        playerVars.origin = window.location.origin;
      }}
      ytPlayer = new YT.Player("yt-player", {{
        videoId: YT_ID,
        width: "100%",
        height: "100%",
        playerVars,
        events: {{
          onReady: () => {{ ytReady = true; }},
          onError: (evt) => {{
            // 101 / 150 = owner disabled third-party embedding (common on F1 official channel)
            if (evt.data === 101 || evt.data === 150 || evt.data === 153) {{
              fallbackOverlay.classList.add("show");
            }}
          }},
        }},
      }});
    }};
    (function loadYT() {{
      const tag = document.createElement("script");
      tag.src = "https://www.youtube.com/iframe_api";
      document.head.appendChild(tag);
    }})();

    // 60fps Sync Loop
    function tick(now) {{
      const dt = Math.min(0.1, (now - lastRafTs) / 1000);
      lastRafTs = now;
      if (activeMode === "yt" && ytPlayer && ytReady && typeof ytPlayer.getCurrentTime === "function") {{
        const vt = ytPlayer.getCurrentTime();
        renderTelemetry(vt - lapOffsetSec);
      }} else if (activeMode === "local") {{
        renderTelemetry((localVideo.currentTime || 0) - lapOffsetSec);
      }} else if (activeMode === "sim") {{
        if (simPlaying) {{
          simLapTime += dt * simRate;
          if (simLapTime >= LAP_DUR) {{ simLapTime = 0; }}
          simScrub.value = simLapTime.toFixed(2);
        }}
        simTimeLbl.textContent = `${{fmtClock(simLapTime)}} / {meta['lapTime']}`;
        renderTelemetry(simLapTime);
      }}
      requestAnimationFrame(tick);
    }}
    renderTelemetry(0);
    requestAnimationFrame(tick);
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    build_overlay_html()
