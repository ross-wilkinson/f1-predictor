"""Generate a self-contained HTML exemplar panel showing raw and derived F1 telemetry for one driver on one lap."""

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


def _safe_float(v: Any, digits: int = 2) -> float | None:
    if v is None:
        return None
    f = float(v)
    return None if not math.isfinite(f) else round(f, digits)


def build_exemplar_html(
    year: int = 2022,
    event: str = "Bahrain",
    session_code: str = "Q",
    driver: str | None = None,
    output_path: Path | None = None,
) -> Path:
    loader = FastF1Loader(PATHS.cache_dir)
    info = loader.get_weekend_info(year, event)
    sess = loader.load_session(year, event, session_code, telemetry=True)
    corners_df, track_len = loader.extract_circuit_corners(sess)

    if driver:
        lap = sess.laps.pick_drivers(driver).pick_fastest()
    else:
        lap = sess.laps.pick_fastest()

    drv_code = str(lap["Driver"])
    team_name = str(lap.get("Team", ""))
    lap_time_s = float(pd.to_timedelta(lap["LapTime"]).total_seconds())
    compound = str(lap.get("Compound", "SOFT"))

    car = lap.get_car_data().add_distance().copy()
    car["t_sec"] = pd.to_timedelta(car["Time"]).dt.total_seconds()
    car["t_sec"] = car["t_sec"] - float(car["t_sec"].iloc[0])
    car["Speed"] = pd.to_numeric(car["Speed"], errors="coerce")
    car["Distance"] = pd.to_numeric(car["Distance"], errors="coerce")
    car["Throttle"] = pd.to_numeric(car["Throttle"], errors="coerce").fillna(0.0)
    car["BrakeNum"] = car["Brake"].astype("boolean").fillna(False).astype(int)
    car["nGear"] = pd.to_numeric(car.get("nGear", 0), errors="coerce").fillna(0).astype(int)
    car["RPM"] = pd.to_numeric(car.get("RPM", 0), errors="coerce").fillna(0.0)
    car = car.dropna(subset=["Distance", "Speed", "t_sec"]).reset_index(drop=True)

    # Derived continuous longitudinal acceleration: raw dv/dt (in g) and 5-sample smoothed (in g)
    v_mps = car["Speed"].to_numpy(dtype=float) / 3.6
    t_arr = car["t_sec"].to_numpy(dtype=float)
    d_arr = car["Distance"].to_numpy(dtype=float)
    thr_arr = car["Throttle"].to_numpy(dtype=float)
    brk_arr = car["BrakeNum"].to_numpy(dtype=int)

    # Raw central-difference dv/dt in g
    dt_grad = np.gradient(t_arr)
    dt_grad = np.where(np.abs(dt_grad) < 1e-4, np.nan, dt_grad)
    ax_raw_g = np.gradient(v_mps) / dt_grad / G_ACCEL
    ax_raw_g = np.clip(np.nan_to_num(ax_raw_g, nan=0.0), -6.5, 3.0)
    # 5-point moving average (~0.5s window) for cleaner instantaneous g trace
    kernel = np.ones(5) / 5.0
    ax_smooth_g = np.convolve(ax_raw_g, kernel, mode="same")

    # Compute bounded corner corridors using this session's driver telemetry
    drv_tel = {drv_code: [car[["Distance", "Speed", "Throttle", "Brake"]]]}
    bounded = compute_corner_bounds(corners_df, drv_tel, track_len)

    # Refine each corner using binary Brake ON edge (when present) vs Throttle Lift (when no brake),
    # and compute kinematic braking deceleration & corner-exit traction acceleration in g!
    corner_rows: list[dict[str, Any]] = []
    for _, crow in bounded.iterrows():
        cid = str(crow["CornerId"])
        d_mark = float(crow["Distance"])
        ent_m = float(crow["entry_distance_m"])
        ext_m = float(crow["exit_distance_m"])

        in_zone = (d_arr >= ent_m) & (d_arr <= ext_m)
        if not np.any(in_zone):
            continue
        z_idx = np.where(in_zone)[0]
        min_rel = int(np.argmin(car["Speed"].to_numpy()[z_idx]))
        min_idx = int(z_idx[min_rel])
        d_min = float(d_arr[min_idx])
        v_min_kmh = float(car["Speed"].iloc[min_idx])
        v_min_mps = v_min_kmh / 3.6

        # Look between ent_m and d_min for binary Brake ON rising edge
        approach_mask = (d_arr >= ent_m) & (d_arr <= d_min)
        app_idx = np.where(approach_mask)[0]
        brake_in_approach = app_idx[brk_arr[app_idx] == 1]

        if len(brake_in_approach) >= 2:
            entry_trigger = "Brake ON"
            brk_start_idx = int(brake_in_approach[0])
            d_brake_on = float(d_arr[brk_start_idx])
            v_entry_kmh = float(car["Speed"].iloc[brk_start_idx])
        else:
            # Lift-only or flat-out corner: look for first throttle drop <95% in approach
            lift_idx = app_idx[thr_arr[app_idx] < 95.0]
            if len(lift_idx) >= 1:
                entry_trigger = "Throttle Lift"
                brk_start_idx = int(lift_idx[0])
                d_brake_on = float(d_arr[brk_start_idx])
                v_entry_kmh = float(car["Speed"].iloc[brk_start_idx])
            else:
                entry_trigger = "Flat / Speed Dip"
                brk_start_idx = int(app_idx[0]) if len(app_idx) > 0 else min_idx
                d_brake_on = float(d_arr[brk_start_idx])
                v_entry_kmh = float(car["Speed"].iloc[brk_start_idx])

        v_entry_mps = v_entry_kmh / 3.6
        dv_entry_kmh = v_entry_kmh - v_min_kmh
        dd_brake = d_min - d_brake_on
        if dd_brake >= 12.0 and dv_entry_kmh >= 25.0:
            a_brake_g = (v_min_mps**2 - v_entry_mps**2) / (2.0 * dd_brake) / G_ACCEL
        else:
            a_brake_g = None

        # Corner exit traction: from d_min to min(ext_m, d_min + 150m) (or before next brake)
        exit_end_m = min(ext_m, d_min + 150.0)
        exit_mask = (d_arr >= d_min) & (d_arr <= exit_end_m)
        ex_idx = np.where(exit_mask)[0]
        # Stop if car hits brake again
        if len(ex_idx) > 2:
            re_brake = np.where(brk_arr[ex_idx[1:]] == 1)[0]
            if len(re_brake) > 0:
                ex_idx = ex_idx[: int(re_brake[0]) + 1]

        if len(ex_idx) >= 2:
            end_i = int(ex_idx[-1])
            d_exit_eval = float(d_arr[end_i])
            v_exit_kmh = float(car["Speed"].iloc[end_i])
            dd_exit = d_exit_eval - d_min
            if dd_exit >= 15.0 and v_exit_kmh > v_min_kmh + 10.0:
                a_exit_g = ((v_exit_kmh / 3.6) ** 2 - v_min_mps**2) / (2.0 * dd_exit) / G_ACCEL
            else:
                a_exit_g = None
        else:
            d_exit_eval = ext_m
            v_exit_kmh = v_min_kmh
            a_exit_g = None

        corner_rows.append(
            {
                "id": cid,
                "distance": round(d_mark, 1),
                "entryM": round(ent_m, 1),
                "triggerM": round(d_brake_on, 1),
                "minSpeedM": round(d_min, 1),
                "exitM": round(ext_m, 1),
                "exitEvalM": round(d_exit_eval, 1),
                "entryTrigger": entry_trigger,
                "entrySpeedKmh": round(v_entry_kmh, 1),
                "minSpeedKmh": round(v_min_kmh, 1),
                "exitSpeedKmh": round(v_exit_kmh, 1),
                "regime": classify_corner_speed(v_min_kmh),
                "brakeDecelG": _safe_float(a_brake_g, 2),
                "exitAccelG": _safe_float(a_exit_g, 2),
                "isHeavyBraking": bool(entry_trigger == "Brake ON" and dv_entry_kmh >= 80.0),
            }
        )

    # Package full-resolution telemetry samples (~350-450 samples at ~4-10 Hz -> tiny & lossless!)
    samples = []
    for i in range(len(car)):
        samples.append(
            {
                "d": round(float(d_arr[i]), 1),
                "t": round(float(t_arr[i]), 2),
                "spd": round(float(car["Speed"].iloc[i]), 1),
                "thr": round(float(thr_arr[i]), 0),
                "brk": int(brk_arr[i]),
                "gear": int(car["nGear"].iloc[i]),
                "rpm": int(round(float(car["RPM"].iloc[i]))),
                "axRaw": round(float(ax_raw_g[i]), 2),
                "axSmooth": round(float(ax_smooth_g[i]), 2),
            }
        )

    mins = int(lap_time_s // 60)
    secs = lap_time_s - mins * 60
    lap_time_str = f"{mins}:{secs:06.3f}"

    heavy_brakes = [c["brakeDecelG"] for c in corner_rows if c["isHeavyBraking"] and c["brakeDecelG"] is not None]
    slow_exits = [c["exitAccelG"] for c in corner_rows if c["regime"] in ("slow", "medium") and c["exitAccelG"] is not None]

    payload = {
        "meta": {
            "year": year,
            "eventName": info.event_name,
            "circuit": info.location,
            "session": session_code,
            "driver": drv_code,
            "team": team_name,
            "lapTime": lap_time_str,
            "compound": compound,
            "trackLengthM": round(float(d_arr[-1]), 1),
            "nSamples": len(samples),
            "sampleHz": round(len(samples) / max(float(t_arr[-1]), 1.0), 1),
            "meanHeavyBrakeG": round(float(np.mean(heavy_brakes)), 2) if heavy_brakes else None,
            "meanTractionExitG": round(float(np.mean(slow_exits)), 2) if slow_exits else None,
            "peakSpeedKmh": round(float(car["Speed"].max()), 1),
        },
        "samples": samples,
        "corners": corner_rows,
    }

    html = _render_html(payload)
    out = output_path or (PATHS.root / "artifacts" / "telemetry_exemplar.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"Generated {out} ({out.stat().st_size / 1024:.1f} KB) for {year} {info.event_name} {session_code} — {drv_code} ({lap_time_str}, {len(samples)} samples @ {payload['meta']['sampleHz']} Hz)")
    return out


def _render_html(payload: dict[str, Any]) -> str:
    data_json = json.dumps(payload)
    meta = payload["meta"]
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>F1 Raw &amp; Derived Telemetry Exemplar — {meta['driver']} ({meta['year']} {meta['eventName']})</title>
  <style>
    :root {{
      --bg: #ffffff;
      --surface: #ffffff;
      --subtle: #f5f5f7;
      --border: #d2d2d7;
      --ink: #1d1d1f;
      --muted: #6e6e73;
      --accent: #0066cc;
      --slow: #c42b1c;
      --med: #b45309;
      --fast: #15803d;
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: #000000;
        --surface: #1c1c1e;
        --subtle: #141416;
        --border: #38383a;
        --ink: #f5f5f7;
        --muted: #a1a1a6;
        --accent: #2997ff;
        --slow: #ff6961;
        --med: #ffb340;
        --fast: #30d158;
      }}
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", system-ui, sans-serif;
      background: var(--bg);
      color: var(--ink);
      -webkit-font-smoothing: antialiased;
    }}
    .wrap {{ max-width: 1220px; margin: 0 auto; padding: 28px 20px 56px; }}
    .eyebrow {{ font-size: 11px; font-weight: 700; letter-spacing: 0.14em; text-transform: uppercase; color: var(--accent); margin: 0 0 6px; }}
    h1 {{ font-size: 28px; letter-spacing: -0.025em; margin: 0 0 8px; line-height: 1.15; }}
    .sub {{ color: var(--muted); font-size: 14px; max-width: 78ch; margin: 0 0 20px; line-height: 1.5; }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 20px; }}
    .kpi {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 14px 16px;
      font-variant-numeric: tabular-nums;
    }}
    .kpi .lbl {{ font-size: 11px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }}
    .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
    .kpi .hint {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
    .card {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 16px; padding: 18px 20px;
      margin-bottom: 18px;
    }}
    .card-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 10px; }}
    .card h2 {{ font-size: 16px; margin: 0; letter-spacing: -0.01em; }}
    .badge {{
      display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700;
      background: var(--subtle); color: var(--muted); border: 1px solid var(--border);
    }}
    .badge.raw {{ color: var(--accent); }}
    .badge.derived {{ color: var(--fast); }}
    .readout {{
      position: sticky; top: 8px; z-index: 20;
      display: flex; flex-wrap: wrap; gap: 14px; align-items: center; justify-content: space-between;
      background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 10px 16px;
      margin-bottom: 18px; font-size: 13px; font-variant-numeric: tabular-nums;
      box-shadow: 0 4px 16px rgba(0,0,0,0.08);
    }}
    .readout span strong {{ color: var(--ink); }}
    .readout .m {{ color: var(--muted); }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted); margin-top: 6px; }}
    .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 999px; margin-right: 5px; vertical-align: middle; }}
    svg.chart {{ width: 100%; height: auto; display: block; cursor: crosshair; user-select: none; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }}
    th {{
      text-align: left; font-size: 10.5px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase;
      color: var(--muted); border-bottom: 1px solid var(--border); padding: 8px 10px; background: var(--subtle);
    }}
    td {{ padding: 7px 10px; border-bottom: 1px solid color-mix(in srgb, var(--border) 55%, transparent); white-space: nowrap; }}
    tr:hover td {{ background: var(--subtle); }}
    .r {{ text-align: right; }}
    .pill {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 10.5px; font-weight: 700; text-transform: uppercase; }}
    .pill.slow {{ background: color-mix(in srgb, var(--slow) 16%, transparent); color: var(--slow); }}
    .pill.medium {{ background: color-mix(in srgb, var(--med) 16%, transparent); color: var(--med); }}
    .pill.fast {{ background: color-mix(in srgb, var(--fast) 16%, transparent); color: var(--fast); }}
    .pill.brk {{ background: color-mix(in srgb, var(--slow) 14%, transparent); color: var(--slow); }}
    .pill.lift {{ background: color-mix(in srgb, var(--accent) 14%, transparent); color: var(--accent); }}
    .table-wrap {{ overflow-x: auto; }}
  </style>
</head>
<body>
  <div class="wrap">
    <p class="eyebrow">Exemplar Telemetry Panel · Raw Channels &amp; Derived Kinematics</p>
    <h1>{meta['driver']} ({meta['team']}) — {meta['year']} {meta['eventName']} ({meta['session']})</h1>
    <p class="sub">
      Synchronized distance-domain telemetry for a single real Qualifying lap ({meta['lapTime']} on {meta['compound']},
      {meta['nSamples']} samples at ~{meta['sampleHz']} Hz). Move your cursor over any chart to inspect raw signals
      (Speed, Throttle, binary Brake, Gear) alongside derived entry-to-exit corner corridors and kinematic longitudinal
      braking/exit g-loads.
    </p>

    <div class="kpis">
      <div class="kpi"><div class="lbl">Lap Time</div><div class="val">{meta['lapTime']}</div><div class="hint">{meta['compound']} · {meta['trackLengthM']:.0f} m</div></div>
      <div class="kpi"><div class="lbl">Sampling Rate</div><div class="val">{meta['sampleHz']} Hz</div><div class="hint">{meta['nSamples']} raw car_data points</div></div>
      <div class="kpi"><div class="lbl">Peak Speed</div><div class="val">{meta['peakSpeedKmh']} km/h</div><div class="hint">End-of-straight velocity</div></div>
      <div class="kpi"><div class="lbl">Heavy Braking Avg</div><div class="val" style="color:var(--slow)">{meta['meanHeavyBrakeG']} g</div><div class="hint">Kinematic (v₂²−v₁²)/(2Δd), Δv≥80</div></div>
      <div class="kpi"><div class="lbl">Traction Exit Avg</div><div class="val" style="color:var(--fast)">+{meta['meanTractionExitG']} g</div><div class="hint">Slow/Med corner exit (≤150m)</div></div>
    </div>

    <div class="readout" id="readout">
      <span class="m">Hover over any chart to sync crosshair across all raw &amp; derived channels…</span>
    </div>

    <!-- Panel 1: Speed + Corner Bounds -->
    <div class="card">
      <div class="card-head">
        <h2>1. Speed Trace + Bounded Entry-to-Exit Corner Corridors</h2>
        <span class="badge raw">RAW Speed + DERIVED Bounds</span>
      </div>
      <svg id="chart-speed" class="chart" viewBox="0 0 1140 230"></svg>
      <div class="legend">
        <span><span class="dot" style="background:#0071e3"></span>Speed (km/h)</span>
        <span><span class="dot" style="background:rgba(196,43,28,0.35)"></span>Slow corner (&lt;130)</span>
        <span><span class="dot" style="background:rgba(180,83,9,0.35)"></span>Medium corner (130–210)</span>
        <span><span class="dot" style="background:rgba(21,128,61,0.35)"></span>Fast corner (&gt;210)</span>
        <span><span class="dot" style="background:#c42b1c"></span>Binary Brake ON edge (vertical tick)</span>
      </div>
    </div>

    <!-- Panel 2: Throttle & Binary Brake -->
    <div class="card">
      <div class="card-head">
        <h2>2. Continuous Throttle (0–100%) &amp; Binary Brake Switch (0 / 1)</h2>
        <span class="badge raw">RAW Pedal Telemetry</span>
      </div>
      <svg id="chart-pedals" class="chart" viewBox="0 0 1140 165"></svg>
      <div class="legend">
        <span><span class="dot" style="background:#16a34a"></span>Throttle (%) — continuous pedal trace</span>
        <span><span class="dot" style="background:#e11d48"></span>Brake (0/1) — binary switch (true braking-zone entry trigger)</span>
      </div>
    </div>

    <!-- Panel 3: Derived Longitudinal Acceleration -->
    <div class="card">
      <div class="card-head">
        <h2>3. Derived Longitudinal Acceleration (g): Raw dv/dt vs. Smoothed vs. Kinematic Zone Bars</h2>
        <span class="badge derived">DERIVED Kinematics</span>
      </div>
      <svg id="chart-accel" class="chart" viewBox="0 0 1140 215"></svg>
      <div class="legend">
        <span><span class="dot" style="background:rgba(148,163,184,0.65)"></span>Raw dv/dt (noisy at low Hz)</span>
        <span><span class="dot" style="background:#0071e3"></span>5-pt smoothed dv/dt (g)</span>
        <span><span class="dot" style="background:rgba(225,29,72,0.55)"></span>Kinematic braking zone avg (v₂²−v₁²)/(2Δd)</span>
        <span><span class="dot" style="background:rgba(22,163,74,0.55)"></span>Kinematic exit traction avg (v₂²−v₁²)/(2Δd)</span>
      </div>
    </div>

    <!-- Panel 4: Gear & RPM -->
    <div class="card">
      <div class="card-head">
        <h2>4. Gear Selection (1–8) &amp; Engine RPM</h2>
        <span class="badge raw">RAW Powertrain Telemetry</span>
      </div>
      <svg id="chart-gear" class="chart" viewBox="0 0 1140 155"></svg>
      <div class="legend">
        <span><span class="dot" style="background:#7c3aed"></span>Gear (1–8, step trace)</span>
        <span><span class="dot" style="background:#d97706"></span>RPM (6,000–13,000)</span>
      </div>
    </div>

    <!-- Corner-by-Corner Breakdown Table -->
    <div class="card">
      <div class="card-head">
        <h2>5. Corner-by-Corner Entry Trigger, Minimum Speed &amp; Kinematic g-Load Breakdown</h2>
        <span class="badge derived">DERIVED Feature Table</span>
      </div>
      <div class="table-wrap">
        <table id="corner-table">
          <thead>
            <tr>
              <th>Turn</th>
              <th>Entry Trigger</th>
              <th class="r">Trigger → Min → Exit (m)</th>
              <th class="r">Entry Spd</th>
              <th class="r">Min Spd</th>
              <th>Regime</th>
              <th class="r">Brake Decel (g)</th>
              <th class="r">Exit Accel (g)</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    const DATA = {data_json};
    const samples = DATA.samples;
    const corners = DATA.corners;
    const maxD = DATA.meta.trackLengthM;
    const PAD = {{ l: 56, r: 22, t: 16, b: 26 }};
    const W = 1140;

    const svgNS = "http://www.w3.org/2000/svg";
    function el(tag, attrs, parent) {{
      const node = document.createElementNS(svgNS, tag);
      for (const [k, v] of Object.entries(attrs || {{}})) node.setAttribute(k, String(v));
      if (parent) parent.appendChild(node);
      return node;
    }}
    const xMap = (d) => PAD.l + (d / maxD) * (W - PAD.l - PAD.r);
    const yMap = (v, minV, maxV, H) => H - PAD.b - ((v - minV) / (maxV - minV)) * (H - PAD.t - PAD.b);

    const regimeFill = {{
      slow: "rgba(225, 29, 72, 0.14)",
      medium: "rgba(217, 119, 6, 0.14)",
      fast: "rgba(22, 163, 74, 0.14)",
    }};
    const regimeStroke = {{ slow: "#e11d48", medium: "#d97706", fast: "#16a34a" }};

    function drawAxes(svg, H, yTicks, yMin, yMax, yFmt) {{
      // Horizontal grid + Y labels
      yTicks.forEach((yv) => {{
        const y = yMap(yv, yMin, yMax, H);
        el("line", {{ x1: PAD.l, y1: y, x2: W - PAD.r, y2: y, stroke: "var(--border)", "stroke-dasharray": "3 3", opacity: 0.65 }}, svg);
        const t = el("text", {{ x: PAD.l - 8, y: y + 3.5, "text-anchor": "end", "font-size": 10.5, fill: "var(--muted)" }}, svg);
        t.textContent = yFmt(yv);
      }});
      // X distance ticks every 1000m
      for (let d = 0; d <= maxD; d += 1000) {{
        const x = xMap(d);
        el("line", {{ x1: x, y1: PAD.t, x2: x, y2: H - PAD.b, stroke: "var(--border)", opacity: 0.35 }}, svg);
        const t = el("text", {{ x, y: H - 7, "text-anchor": "middle", "font-size": 10.5, fill: "var(--muted)" }}, svg);
        t.textContent = d + "m";
      }}
      el("line", {{ x1: PAD.l, y1: H - PAD.b, x2: W - PAD.r, y2: H - PAD.b, stroke: "var(--border)" }}, svg);
    }}

    // 1. Speed chart
    const svgSpeed = document.getElementById("chart-speed");
    {{
      const H = 230;
      // Corner corridors
      corners.forEach((c) => {{
        const x1 = xMap(c.entryM), x2 = xMap(c.exitM);
        el("rect", {{ x: x1, y: PAD.t, width: Math.max(2, x2 - x1), height: H - PAD.t - PAD.b, fill: regimeFill[c.regime] }}, svgSpeed);
        if (c.entryTrigger === "Brake ON") {{
          const xb = xMap(c.triggerM);
          el("line", {{ x1: xb, y1: PAD.t, x2: xb, y2: H - PAD.b, stroke: "#e11d48", "stroke-width": 1.2, opacity: 0.75 }}, svgSpeed);
        }}
        const lbl = el("text", {{ x: xMap(c.minSpeedM), y: PAD.t + 11, "text-anchor": "middle", "font-size": 9.5, "font-weight": 700, fill: regimeStroke[c.regime] }}, svgSpeed);
        lbl.textContent = "T" + c.id;
      }});
      drawAxes(svgSpeed, H, [0, 100, 130, 210, 300, 340], 0, 350, (v) => v + "");
      // Regime dashed lines at 130 & 210
      [130, 210].forEach((v, idx) => {{
        const y = yMap(v, 0, 350, H);
        el("line", {{ x1: PAD.l, y1: y, x2: W - PAD.r, y2: y, stroke: idx === 0 ? "#e11d48" : "#16a34a", "stroke-dasharray": "5 4", "stroke-width": 1.1 }}, svgSpeed);
      }});
      const pts = samples.map((s) => `${{xMap(s.d).toFixed(1)}},${{yMap(s.spd, 0, 350, H).toFixed(1)}}`).join(" ");
      el("polyline", {{ points: pts, fill: "none", stroke: "#0071e3", "stroke-width": 2.2 }}, svgSpeed);
    }}

    // 2. Pedals chart
    const svgPedals = document.getElementById("chart-pedals");
    {{
      const H = 165;
      drawAxes(svgPedals, H, [0, 50, 100], 0, 105, (v) => v + "%");
      // Shaded Brake=1 zones
      let brkStart = null;
      samples.forEach((s, i) => {{
        if (s.brk === 1 && brkStart === null) brkStart = s.d;
        if ((s.brk === 0 || i === samples.length - 1) && brkStart !== null) {{
          const x1 = xMap(brkStart), x2 = xMap(s.d);
          el("rect", {{ x: x1, y: PAD.t, width: Math.max(2, x2 - x1), height: H - PAD.t - PAD.b, fill: "rgba(225,29,72,0.22)" }}, svgPedals);
          brkStart = null;
        }}
      }});
      const thrPts = samples.map((s) => `${{xMap(s.d).toFixed(1)}},${{yMap(s.thr, 0, 105, H).toFixed(1)}}`).join(" ");
      el("polyline", {{ points: thrPts, fill: "none", stroke: "#16a34a", "stroke-width": 2 }}, svgPedals);
      const brkPts = samples.map((s) => `${{xMap(s.d).toFixed(1)}},${{yMap(s.brk * 100, 0, 105, H).toFixed(1)}}`).join(" ");
      el("polyline", {{ points: brkPts, fill: "none", stroke: "#e11d48", "stroke-width": 1.6 }}, svgPedals);
    }}

    // 3. Derived Longitudinal Acceleration chart
    const svgAccel = document.getElementById("chart-accel");
    {{
      const H = 215;
      drawAxes(svgAccel, H, [-5, -3, -1, 0, 1, 2], -5.8, 2.5, (v) => (v > 0 ? "+" + v : v) + "g");
      const y0 = yMap(0, -5.8, 2.5, H);
      el("line", {{ x1: PAD.l, y1: y0, x2: W - PAD.r, y2: y0, stroke: "var(--muted)", "stroke-width": 1.2 }}, svgAccel);
      // Kinematic braking & exit zone bars
      corners.forEach((c) => {{
        if (c.brakeDecelG !== null) {{
          const x1 = xMap(c.triggerM), x2 = xMap(c.minSpeedM);
          const yv = yMap(Math.max(-5.6, c.brakeDecelG), -5.8, 2.5, H);
          el("rect", {{ x: x1, y: y0, width: Math.max(3, x2 - x1), height: Math.max(2, yv - y0), fill: "rgba(225,29,72,0.34)", stroke: "#e11d48", "stroke-width": 0.9 }}, svgAccel);
        }}
        if (c.exitAccelG !== null) {{
          const x1 = xMap(c.minSpeedM), x2 = xMap(c.exitEvalM);
          const yv = yMap(Math.min(2.4, c.exitAccelG), -5.8, 2.5, H);
          el("rect", {{ x: x1, y: yv, width: Math.max(3, x2 - x1), height: Math.max(2, y0 - yv), fill: "rgba(22,163,74,0.34)", stroke: "#16a34a", "stroke-width": 0.9 }}, svgAccel);
        }}
      }});
      const rawPts = samples.map((s) => `${{xMap(s.d).toFixed(1)}},${{yMap(Math.max(-5.6, Math.min(2.4, s.axRaw)), -5.8, 2.5, H).toFixed(1)}}`).join(" ");
      el("polyline", {{ points: rawPts, fill: "none", stroke: "rgba(148,163,184,0.65)", "stroke-width": 1.1 }}, svgAccel);
      const smPts = samples.map((s) => `${{xMap(s.d).toFixed(1)}},${{yMap(Math.max(-5.6, Math.min(2.4, s.axSmooth)), -5.8, 2.5, H).toFixed(1)}}`).join(" ");
      el("polyline", {{ points: smPts, fill: "none", stroke: "#0071e3", "stroke-width": 2 }}, svgAccel);
    }}

    // 4. Gear & RPM chart
    const svgGear = document.getElementById("chart-gear");
    {{
      const H = 155;
      drawAxes(svgGear, H, [1, 3, 5, 8], 0.5, 8.5, (v) => "G" + v);
      const rpmPts = samples.map((s) => `${{xMap(s.d).toFixed(1)}},${{yMap(s.rpm, 5500, 13200, H).toFixed(1)}}`).join(" ");
      el("polyline", {{ points: rpmPts, fill: "none", stroke: "#d97706", "stroke-width": 1.4, opacity: 0.8 }}, svgGear);
      const gPts = samples.map((s) => `${{xMap(s.d).toFixed(1)}},${{yMap(s.gear, 0.5, 8.5, H).toFixed(1)}}`).join(" ");
      el("polyline", {{ points: gPts, fill: "none", stroke: "#7c3aed", "stroke-width": 2.2 }}, svgGear);
    }}

    // Synchronized crosshair lines across all 4 SVGs
    const charts = [
      {{ svg: svgSpeed, H: 230 }},
      {{ svg: svgPedals, H: 165 }},
      {{ svg: svgAccel, H: 215 }},
      {{ svg: svgGear, H: 155 }},
    ];
    const cursors = charts.map(({{ svg, H }}) =>
      el("line", {{ x1: -10, y1: PAD.t, x2: -10, y2: H - PAD.b, stroke: "var(--ink)", "stroke-dasharray": "3 3", "stroke-width": 1.2, opacity: 0 }}, svg)
    );
    const readout = document.getElementById("readout");

    function updateCursor(clientX, svgEl) {{
      const rect = svgEl.getBoundingClientRect();
      const sx = ((clientX - rect.left) / rect.width) * W;
      const dist = Math.max(0, Math.min(maxD, ((sx - PAD.l) / (W - PAD.l - PAD.r)) * maxD));
      // Nearest sample
      let best = samples[0], bestDiff = Infinity;
      for (const s of samples) {{
        const diff = Math.abs(s.d - dist);
        if (diff < bestDiff) {{ bestDiff = diff; best = s; }}
      }}
      const cx = xMap(best.d);
      cursors.forEach((line) => {{ line.setAttribute("x1", cx); line.setAttribute("x2", cx); line.setAttribute("opacity", "0.75"); }});
      const inC = corners.find((c) => best.d >= c.entryM && best.d <= c.exitM);
      const cTag = inC ? `T${{inC.id}} (${{inC.regime.toUpperCase()}}, ${{inC.entryTrigger}})` : "Straight / Transition";
      readout.innerHTML = `
        <span><strong>${{best.d.toFixed(0)}} m</strong> <span class="m">(${{best.t.toFixed(2)}}s)</span></span>
        <span>Speed: <strong>${{best.spd.toFixed(0)}} km/h</strong></span>
        <span>Throttle: <strong style="color:var(--fast)">${{best.thr.toFixed(0)}}%</strong></span>
        <span>Brake: <strong style="color:${{best.brk ? 'var(--slow)' : 'var(--muted)'}}">${{best.brk ? 'ON (1)' : 'OFF (0)'}}</strong></span>
        <span>aₓ smooth: <strong>${{best.axSmooth >= 0 ? '+' : ''}}${{best.axSmooth.toFixed(2)}} g</strong> <span class="m">(raw ${{best.axRaw.toFixed(2)}}g)</span></span>
        <span>Gear: <strong>G${{best.gear}}</strong> <span class="m">${{best.rpm}} rpm</span></span>
        <span class="badge">${{cTag}}</span>
      `;
    }}
    charts.forEach(({{ svg }}) => {{
      svg.addEventListener("mousemove", (e) => updateCursor(e.clientX, svg));
      svg.addEventListener("mouseleave", () => cursors.forEach((l) => l.setAttribute("opacity", "0")));
    }});

    // Populate corner table
    const tbody = document.querySelector("#corner-table tbody");
    corners.forEach((c) => {{
      const tr = document.createElement("tr");
      const trigCls = c.entryTrigger === "Brake ON" ? "brk" : "lift";
      tr.innerHTML = `
        <td><strong>T${{c.id}}</strong></td>
        <td><span class="pill ${{trigCls}}">${{c.entryTrigger}}</span></td>
        <td class="r">${{c.triggerM.toFixed(0)}} → ${{c.minSpeedM.toFixed(0)}} → ${{c.exitM.toFixed(0)}}</td>
        <td class="r">${{c.entrySpeedKmh.toFixed(1)}} km/h</td>
        <td class="r"><strong>${{c.minSpeedKmh.toFixed(1)}} km/h</strong></td>
        <td><span class="pill ${{c.regime}}">${{c.regime}}</span></td>
        <td class="r" style="color:${{c.brakeDecelG !== null ? 'var(--slow)' : 'var(--muted)'}};font-weight:600">${{c.brakeDecelG !== null ? c.brakeDecelG.toFixed(2) + ' g' : '—'}}</td>
        <td class="r" style="color:${{c.exitAccelG !== null ? 'var(--fast)' : 'var(--muted)'}};font-weight:600">${{c.exitAccelG !== null ? '+' + c.exitAccelG.toFixed(2) + ' g' : '—'}}</td>
      `;
      tbody.appendChild(tr);
    }});
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    build_exemplar_html(year=2022, event="Bahrain", session_code="Q")
