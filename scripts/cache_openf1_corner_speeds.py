"""Resumable OpenF1 per-driver corner-speed & telemetry caching pipeline.

Extracts real per-driver corner speeds (slow / medium / fast bounded corridors),
top speed, and full-throttle percentage from OpenF1 free-tier telemetry across
2023-2026 Grand Prix weekends (default newest-first: 2026 -> 2025 -> 2024 -> 2023).

Key invariants:
- Zero redundant /laps or /drivers calls: reads locally cached JSONs in
  `data/openf1_cache/` via OpenF1Client (falling back to network only if missing).
- Per-driver disk caching in `data/openf1_cache/corner_laps/sk{sk}_drv{dn}.json`
  with atomic .tmp writes; existing clean cache files load with zero API calls.
- Telemetry freeze / 104-sentinel protection: detects frozen (speed, rpm, n_gear)
  packet runs and 104 invalid CAN bytes, falling back to clean candidate laps or
  the prior dry FP session when available.
- Line-independent 2D outline alignment: projects OpenF1 (x, y) onto the circuit's
  densified 2D outline within a +/-450m circular window around trapezoidal v*dt
  distance (prevents both v*dt drift and figure-8 crossover jumps at Suzuka).
- Checkpoints `data/processed/openf1_driver_corner_speeds.parquet` atomically after
  every completed weekend.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from f1_predictor.config import PATHS  # noqa: E402
from f1_predictor.data.openf1_client import OpenF1Client, OpenF1Error  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_OUT_PARQUET = PATHS.processed_dir / "openf1_driver_corner_speeds.parquet"
CORNER_LAPS_DIR = PATHS.root / "data" / "openf1_cache" / "corner_laps"
QUALI_LAPS_DIR = PATHS.root / "data" / "openf1_cache" / "quali_laps"

OUTPUT_COLUMNS = [
    "year",
    "circuit_key",
    "Driver",
    "slow_corner_delta",
    "medium_corner_delta",
    "fast_corner_delta",
    "top_speed_delta",
    "full_throttle_pct_delta",
    "slow_corner_speed",
    "medium_corner_speed",
    "fast_corner_speed",
    "top_speed",
    "full_throttle_pct",
    "fp_source_session",
    "fp_lap_duration",
]


def _safe_pos(val: Any) -> int | None:
    """Safely parse an OpenF1 integer value (e.g. position), returning None for 'RT'/'DNS'/'DSQ'."""
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _slug_circuit(name: str) -> str:
    """Canonicalize OpenF1 circuit_short_name / location into circuit_key."""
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


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def _atomic_write_parquet(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def _prepare_outline_grid(geom: dict[str, Any]) -> dict[str, np.ndarray] | None:
    """Build a dense (~2m) normalized 2D outline array for fast local track-distance projection."""
    outline = geom.get("outline") or []
    track_len = float(geom.get("trackLengthM") or 0.0)
    if len(outline) < 20 or track_len <= 0:
        return None
    ox = np.array([float(p["x"]) for p in outline], dtype=float)
    oy = np.array([float(p["y"]) for p in outline], dtype=float)
    od = np.array([float(p["d"]) for p in outline], dtype=float)
    order = np.argsort(od)
    ox, oy, od = ox[order], oy[order], od[order]
    uniq_d, uniq_idx = np.unique(od, return_index=True)
    if len(uniq_d) < 20:
        return None
    ox, oy, od = ox[uniq_idx], oy[uniq_idx], uniq_d

    d_dense = np.arange(0.0, od[-1], 2.0)
    if len(d_dense) < 50:
        return None
    ox_d = np.interp(d_dense, od, ox)
    oy_d = np.interp(d_dense, od, oy)
    cx = 0.5 * (float(ox_d.min()) + float(ox_d.max()))
    cy = 0.5 * (float(oy_d.min()) + float(oy_d.max()))
    scale = max(float(ox_d.max() - ox_d.min()), float(oy_d.max() - oy_d.min()), 1.0)
    return {
        "d": d_dense,
        "oxn": (ox_d - cx) / scale,
        "oyn": (oy_d - cy) / scale,
        "track_len": np.array([track_len], dtype=float),
    }


def load_circuit_geometries() -> dict[str, dict[str, Any]]:
    """Load circuit trackLengthM, densified outline, and bounded corner corridors."""
    geoms: dict[str, dict[str, Any]] = {}
    fdata_path = PATHS.root / "web" / "src" / "data" / "f1Data.json"
    if fdata_path.exists():
        fdata = json.loads(fdata_path.read_text(encoding="utf-8"))
        for ckey, cinfo in (fdata.get("circuits") or {}).items():
            if isinstance(cinfo, dict) and cinfo.get("corners") and cinfo.get("trackLengthM"):
                entry = dict(cinfo)
                entry["_outline_grid"] = _prepare_outline_grid(cinfo)
                geoms[str(ckey)] = entry

    cache_dir = PATHS.root / "data" / "openf1_cache"
    for p in cache_dir.glob("circuit_map_v1_*.json"):
        ckey = p.stem.replace("circuit_map_v1_", "")
        if ckey not in geoms:
            try:
                cinfo = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(cinfo, dict) and cinfo.get("corners") and cinfo.get("trackLengthM"):
                    entry = dict(cinfo)
                    entry["_outline_grid"] = _prepare_outline_grid(cinfo)
                    geoms[ckey] = entry
            except Exception as exc:
                logger.warning("Failed reading %s: %s", p, exc)
    return geoms


def _polite_get_raw(
    client: OpenF1Client,
    endpoint: str,
    raw_query: str,
    *,
    max_retries: int = 10,
) -> list[dict[str, Any]]:
    """Fetch OpenF1 endpoint with polite pacing and 429 exponential/20s backoff."""
    url = f"{client.base_url}/{endpoint.lstrip('/')}?{raw_query}"
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        elapsed = time.monotonic() - client._last_req_ts
        if elapsed < client._min_interval:
            time.sleep(client._min_interval - elapsed)
        client._last_req_ts = time.monotonic()
        try:
            resp = client._session.get(url, timeout=client.timeout)
            if resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After")
                if retry_after and retry_after.replace(".", "", 1).isdigit():
                    wait = min(float(retry_after), 20.0)
                else:
                    wait = min(2.0 * (2**attempt), 20.0)
                logger.warning(
                    "OpenF1 429 rate-limit on %s (attempt %d/%d); sleeping %.1fs",
                    endpoint,
                    attempt + 1,
                    max_retries,
                    wait,
                )
                time.sleep(wait)
                continue
            if resp.status_code == 404:
                return []
            if 500 <= resp.status_code < 600:
                wait = min(2.0 * (2**attempt), 20.0)
                logger.warning("OpenF1 %d on %s; retrying in %.1fs", resp.status_code, endpoint, wait)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, list):
                raise OpenF1Error(f"Unexpected payload type from {url}")
            return data
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                wait = min(1.5 * (2**attempt), 20.0)
                logger.warning("OpenF1 error on %s (%s); retrying in %.1fs", endpoint, exc, wait)
                time.sleep(wait)
    raise OpenF1Error(f"OpenF1 GET {url} failed after {max_retries} attempts: {last_exc}")


def _extract_valid_fp_laps(
    laps_df: pd.DataFrame,
    drivers_df: pd.DataFrame,
    target_drivers: set[str] | None,
) -> tuple[dict[str, list[dict[str, Any]]], float]:
    """Return top-3 clean flying laps per driver sorted fastest-first, plus session p10 pace."""
    if len(laps_df) == 0 or len(drivers_df) == 0:
        return {}, float("nan")

    drv_map: dict[int, str] = {}
    for _, r in drivers_df.iterrows():
        if pd.notna(r.get("driver_number")):
            drv_map[int(r["driver_number"])] = str(r.get("name_acronym", r["driver_number"]))

    df = laps_df.copy()
    df["driver_number"] = pd.to_numeric(df.get("driver_number"), errors="coerce")
    df["lap_duration"] = pd.to_numeric(df.get("lap_duration"), errors="coerce")
    df["lap_number"] = pd.to_numeric(df.get("lap_number"), errors="coerce")
    if "is_pit_out_lap" in df.columns:
        df = df[~df["is_pit_out_lap"].fillna(False).astype(bool)]
    df = df.dropna(subset=["driver_number", "lap_duration", "date_start"]).copy()
    df = df[(df["lap_duration"] >= 50.0) & (df["lap_duration"] <= 170.0)].copy()
    if len(df) == 0:
        return {}, float("nan")

    session_p05 = float(df["lap_duration"].quantile(0.05))
    session_p10 = float(df["lap_duration"].quantile(0.10))
    flying = df[df["lap_duration"] <= session_p05 * 1.12].copy()
    if len(flying) == 0:
        flying = df

    candidates: dict[str, list[dict[str, Any]]] = {}
    for dn_raw, grp in flying.groupby("driver_number"):
        dn = int(dn_raw)
        code = drv_map.get(dn, str(dn))
        if target_drivers and code not in target_drivers:
            continue
        sorted_grp = grp.sort_values("lap_duration")
        cands = []
        for _, row in sorted_grp.head(3).iterrows():
            cands.append(
                {
                    "driver": code,
                    "driver_number": dn,
                    "lap_number": int(row["lap_number"]) if pd.notna(row.get("lap_number")) else -1,
                    "lap_duration": float(row["lap_duration"]),
                    "date_start": str(row["date_start"]),
                }
            )
        if cands:
            candidates[code] = cands
    return candidates, session_p10


def _resolve_quali_start_ts(meeting_sessions: pd.DataFrame) -> pd.Timestamp | None:
    """Return UTC start timestamp of Main Qualifying in meeting_sessions, if present and valid."""
    if "session_name" not in meeting_sessions.columns or "date_start" not in meeting_sessions.columns:
        return None
    q_hits = meeting_sessions[meeting_sessions["session_name"] == "Qualifying"]
    if len(q_hits) == 0:
        return None
    q_ts = pd.to_datetime(q_hits.iloc[-1].get("date_start"), utc=True, errors="coerce")
    return q_ts if pd.notna(q_ts) else None


def _select_weekend_driver_sessions(
    client: OpenF1Client,
    meeting_sessions: pd.DataFrame,
    target_drivers: set[str] | None,
    session_order: list[tuple[str, str]] | None = None,
    *,
    year: int | None = None,
    enforce_pre_quali: bool = True,
) -> dict[str, list[tuple[str, int, list[dict[str, Any]]]]]:
    """Build ordered session fallback chains per driver (default dry FP3 -> FP2 -> FP1; FP1 on Sprint)."""
    fp_order = session_order or [
        ("FP3", "Practice 3"),
        ("FP2", "Practice 2"),
        ("FP1", "Practice 1"),
    ]
    eff_year = year
    if eff_year is None and "year" in meeting_sessions.columns:
        yr_vals = pd.to_numeric(meeting_sessions["year"], errors="coerce").dropna()
        if len(yr_vals) > 0:
            eff_year = int(yr_vals.iloc[0])
    if eff_year is None and "date_start" in meeting_sessions.columns:
        ds_vals = pd.to_datetime(meeting_sessions["date_start"], utc=True, errors="coerce").dropna()
        if len(ds_vals) > 0:
            eff_year = int(ds_vals.iloc[0].year)

    quali_ts = _resolve_quali_start_ts(meeting_sessions) if enforce_pre_quali else None
    has_quali_row = (
        "session_name" in meeting_sessions.columns
        and len(meeting_sessions[meeting_sessions["session_name"] == "Qualifying"]) > 0
    )

    parsed_sessions: list[tuple[str, int, dict[str, list[dict[str, Any]]], float]] = []
    for scode, sname in fp_order:
        if enforce_pre_quali and eff_year == 2023 and scode == "SQ":
            logger.info(
                "Skipping %s (%s) in 2023: Sprint Shootout/Qualifying occurs after Main Qualifying",
                scode,
                sname,
            )
            continue
        hit = meeting_sessions[meeting_sessions["session_name"] == sname]
        if len(hit) == 0:
            continue
        if enforce_pre_quali:
            if quali_ts is not None:
                if "date_start" not in hit.columns:
                    continue
                sess_ts = pd.to_datetime(hit["date_start"], utc=True, errors="coerce")
                hit = hit[sess_ts.notna() & (sess_ts < quali_ts)]
                if len(hit) == 0:
                    logger.info(
                        "Skipping %s (%s): session date_start is not strictly before Qualifying (%s)",
                        scode,
                        sname,
                        quali_ts.isoformat(),
                    )
                    continue
            elif has_quali_row and scode == "SQ":
                continue
        sk = int(hit.iloc[-1]["session_key"])
        try:
            laps_df = client.get_laps(sk)
            drvs_df = client.get_drivers(sk)
        except OpenF1Error as exc:
            logger.warning("Could not load cached/remote FP laps for sk=%d: %s", sk, exc)
            continue
        cands, p10 = _extract_valid_fp_laps(laps_df, drvs_df, target_drivers)
        if cands and np.isfinite(p10):
            parsed_sessions.append((scode, sk, cands, p10))

    if not parsed_sessions:
        return {}

    # Prefer dry sessions first; relegate wet sessions (>6% slower than fastest dry FP)
    dry_ref_p10 = (
        min(item[3] for item in parsed_sessions if len(item[2]) >= 8)
        if any(len(item[2]) >= 8 for item in parsed_sessions)
        else min(item[3] for item in parsed_sessions)
    )
    dry_sessions = [item for item in parsed_sessions if item[3] <= dry_ref_p10 * 1.06]
    wet_sessions = [item for item in parsed_sessions if item[3] > dry_ref_p10 * 1.06]

    chains: dict[str, list[tuple[str, int, list[dict[str, Any]]]]] = {}
    for scode, sk, cands, _ in dry_sessions + wet_sessions:
        for drv_code, lap_list in cands.items():
            chains.setdefault(drv_code, []).append((scode, sk, lap_list))
    return chains


def _detect_frozen_mask(cd: pd.DataFrame) -> tuple[np.ndarray, int]:
    """Detect genuine telemetry packet freezes (sustained 104 CAN sentinels or >=2.0s / >=10-sample freezes)."""
    thr = pd.to_numeric(cd.get("throttle", np.nan), errors="coerce").to_numpy(dtype=float)
    brk = pd.to_numeric(cd.get("brake", np.nan), errors="coerce").to_numpy(dtype=float)
    spd = pd.to_numeric(cd.get("speed", np.nan), errors="coerce").to_numpy(dtype=float)
    rpm = pd.to_numeric(cd.get("rpm", np.nan), errors="coerce").to_numpy(dtype=float)
    gear = pd.to_numeric(cd.get("n_gear", np.nan), errors="coerce").to_numpy(dtype=float)
    t_sec = cd["t_sec"].to_numpy(dtype=float) if "t_sec" in cd.columns else np.arange(len(cd), dtype=float) * 0.27

    n = len(cd)
    sentinel_bad = (thr == 104.0) | (thr > 100.0) | (thr < 0.0) | (brk == 104.0)

    # Check sustained consecutive 104 sentinel streaks (>= 5 consecutive samples)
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


def _parse_and_validate_car_data(
    car_data_rows: list[dict[str, Any]],
    t0: pd.Timestamp,
    dur: float,
    track_len: float,
) -> dict[str, Any] | None:
    """Parse car_data into clean arrays anchored at [0, dur] and report freeze severity."""
    if not car_data_rows or len(car_data_rows) < 40:
        return None
    cd = pd.DataFrame(car_data_rows)
    if "date" not in cd.columns or "speed" not in cd.columns:
        return None
    cd["ts"] = pd.to_datetime(cd["date"], utc=True, errors="coerce")
    cd["Speed"] = pd.to_numeric(cd["speed"], errors="coerce")
    cd["Throttle"] = pd.to_numeric(cd.get("throttle", np.nan), errors="coerce")
    cd = cd.dropna(subset=["ts", "Speed"]).sort_values("ts").reset_index(drop=True)
    if len(cd) < 40:
        return None

    cd["t_sec"] = (cd["ts"] - t0).dt.total_seconds()
    cd = cd[(cd["t_sec"] >= -0.6) & (cd["t_sec"] <= dur + 0.6)].drop_duplicates(subset=["t_sec"]).reset_index(drop=True)
    if len(cd) < 40:
        return None

    t_raw = cd["t_sec"].to_numpy(dtype=float)
    if t_raw[0] > 2.5 or t_raw[-1] < dur - 2.5:
        return None
    spd_raw = cd["Speed"].to_numpy(dtype=float)
    if float(np.nanmax(spd_raw)) < 150.0:
        return None

    bad_mask, max_frozen_run = _detect_frozen_mask(cd)

    # Anchor exact S/F boundaries t=0 and t=dur
    interior = (t_raw > 0.0) & (t_raw < dur)
    t_grid = np.concatenate([[0.0], t_raw[interior], [dur]])
    spd_grid = np.interp(t_grid, t_raw, spd_raw)

    dt = np.diff(t_grid)
    v_avg_mps = 0.5 * (spd_grid[:-1] + spd_grid[1:]) / 3.6
    dist_raw = np.concatenate([[0.0], np.cumsum(v_avg_mps * np.clip(dt, 0.0, 2.0))])
    total_dist = float(dist_raw[-1])
    if not np.isfinite(total_dist) or total_dist < 0.70 * track_len or total_dist > 1.30 * track_len:
        return None

    dist_vdt = dist_raw * (track_len / total_dist)

    # Propagate frozen mask onto t_grid (nearest sample)
    bad_float = bad_mask.astype(float)
    bad_grid = np.interp(t_grid, t_raw, bad_float) > 0.5

    thr_raw = cd["Throttle"].to_numpy(dtype=float)
    thr_valid_mask = np.isfinite(thr_raw) & (~bad_mask) & (thr_raw >= 0.0) & (thr_raw <= 100.0) & (t_raw >= -0.05) & (t_raw <= dur + 0.05)
    valid_thr = thr_raw[thr_valid_mask]

    return {
        "t_grid": t_grid,
        "dist_vdt": dist_vdt,
        "spd_grid": spd_grid,
        "bad_grid": bad_grid,
        "valid_thr": valid_thr,
        "max_frozen_run": max_frozen_run,
        "has_severe_freeze": max_frozen_run >= 5,
    }


def _align_distance_with_outline(
    parsed: dict[str, Any],
    location_rows: list[dict[str, Any]],
    t0: pd.Timestamp,
    outline_grid: dict[str, np.ndarray] | None,
) -> np.ndarray:
    """Refine v*dt distance by projecting 2D location onto the circuit's outline within +/-450m."""
    dist_vdt = parsed["dist_vdt"]
    if outline_grid is None or not location_rows or len(location_rows) < 40:
        return dist_vdt

    loc = pd.DataFrame(location_rows)
    if "date" not in loc.columns or "x" not in loc.columns or "y" not in loc.columns:
        return dist_vdt
    loc["ts"] = pd.to_datetime(loc["date"], utc=True, errors="coerce")
    loc["x"] = pd.to_numeric(loc["x"], errors="coerce")
    loc["y"] = pd.to_numeric(loc["y"], errors="coerce")
    loc = loc.dropna(subset=["ts", "x", "y"]).sort_values("ts").reset_index(drop=True)
    if len(loc) < 40:
        return dist_vdt

    loc["t_sec"] = (loc["ts"] - t0).dt.total_seconds()
    loc = loc.drop_duplicates(subset=["t_sec"]).reset_index(drop=True)
    t_loc = loc["t_sec"].to_numpy(dtype=float)
    t_grid = parsed["t_grid"]
    if t_loc[0] > 3.0 or t_loc[-1] < t_grid[-1] - 3.0:
        return dist_vdt

    lx = np.interp(t_grid, t_loc, loc["x"].to_numpy(dtype=float))
    ly = np.interp(t_grid, t_loc, loc["y"].to_numpy(dtype=float))
    span_x = float(lx.max() - lx.min())
    span_y = float(ly.max() - ly.min())
    if span_x < 50.0 and span_y < 50.0:
        return dist_vdt

    cx_l = 0.5 * (float(lx.min()) + float(lx.max()))
    cy_l = 0.5 * (float(ly.min()) + float(ly.max()))
    scale_l = max(span_x, span_y, 1.0)
    lxn = (lx - cx_l) / scale_l
    lyn_raw = (ly - cy_l) / scale_l

    d_dense = outline_grid["d"]
    oxn = outline_grid["oxn"]
    oyn = outline_grid["oyn"]
    track_len = float(outline_grid["track_len"][0])

    # Auto-verify SVG Y inversion vs non-inverted orientation against dist_vdt
    prior_idx = np.clip(np.searchsorted(d_dense, dist_vdt), 0, len(d_dense) - 1)
    err_flip = float(np.mean(np.hypot(oxn[prior_idx] - lxn, oyn[prior_idx] - (-lyn_raw))))
    err_noflip = float(np.mean(np.hypot(oxn[prior_idx] - lxn, oyn[prior_idx] - lyn_raw)))
    if min(err_flip, err_noflip) > 0.04:
        return dist_vdt
    lyn = -lyn_raw if err_flip <= err_noflip else lyn_raw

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


def _load_or_fetch_driver_session_lap(
    client: OpenF1Client,
    session_key: int,
    lap_candidates: list[dict[str, Any]],
    track_len: float,
    stats: dict[str, int],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None, bool]:
    """Load/fetch the cleanest telemetry lap from one session; returns (payload, meta, parsed, is_clean)."""
    if not lap_candidates:
        return None, None, None, False
    dn = int(lap_candidates[0]["driver_number"])
    cache_path = CORNER_LAPS_DIR / f"sk{session_key}_drv{dn}.json"

    best_fallback: tuple[dict[str, Any], dict[str, Any], dict[str, Any]] | None = None
    cached_lap_num: int | None = None

    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            stats["cache_hits"] += 1
            if cached.get("unavailable"):
                return None, None, None, False
            if cached.get("car_data"):
                cached_lap_num = cached.get("lap_number")
                matched = next((c for c in lap_candidates if c["lap_number"] == cached_lap_num), lap_candidates[0])
                meta = {
                    "lap_duration": float(cached.get("lap_duration", matched["lap_duration"])),
                    "date_start": str(cached.get("date_start", matched["date_start"])),
                    "lap_number": cached_lap_num or matched["lap_number"],
                }
                t0 = pd.to_datetime(meta["date_start"], utc=True, errors="coerce")
                parsed = _parse_and_validate_car_data(cached["car_data"], t0, meta["lap_duration"], track_len) if pd.notna(t0) else None
                if parsed is not None:
                    if not parsed["has_severe_freeze"] or cached.get("freeze_checked"):
                        return cached, meta, parsed, not parsed["has_severe_freeze"]
                    best_fallback = (cached, meta, parsed)
        except Exception as exc:
            logger.warning("Corrupt cache %s (%s); re-fetching", cache_path, exc)

    fmt = "%Y-%m-%dT%H:%M:%S.%fZ"
    for cand in lap_candidates:
        if cached_lap_num is not None and cand["lap_number"] == cached_lap_num and best_fallback is not None:
            continue
        dur = float(cand["lap_duration"])
        t0 = pd.to_datetime(cand["date_start"], utc=True, errors="coerce")
        if pd.isna(t0):
            continue
        t1 = t0 + pd.Timedelta(seconds=dur)
        q = (
            f"session_key={session_key}&driver_number={dn}"
            f"&date>={(t0 - pd.Timedelta(seconds=0.5)).strftime(fmt)}"
            f"&date<={(t1 + pd.Timedelta(seconds=0.5)).strftime(fmt)}"
        )
        try:
            cd_rows = _polite_get_raw(client, "car_data", q, max_retries=10)
            stats["api_calls"] += 1
        except OpenF1Error as exc:
            logger.warning("OpenF1 error for sk=%d drv=%d lap=%s: %s", session_key, dn, cand["lap_number"], exc)
            continue

        parsed = _parse_and_validate_car_data(cd_rows, t0, dur, track_len)
        if parsed is None:
            continue

        try:
            loc_rows = _polite_get_raw(client, "location", q, max_retries=10)
            stats["api_calls"] += 1
        except OpenF1Error as exc:
            logger.warning("OpenF1 location error for sk=%d drv=%d lap=%s: %s", session_key, dn, cand["lap_number"], exc)
            loc_rows = []

        payload = {
            "session_key": session_key,
            "driver_number": dn,
            "driver": cand["driver"],
            "lap_number": cand["lap_number"],
            "lap_duration": dur,
            "date_start": cand["date_start"],
            "car_data": cd_rows,
            "location": loc_rows or [],
        }
        if not parsed["has_severe_freeze"]:
            _atomic_write_json(cache_path, payload)
            return payload, cand, parsed, True
        if best_fallback is None:
            best_fallback = (payload, cand, parsed)

    if best_fallback is not None:
        payload, meta, parsed = best_fallback
        payload["freeze_checked"] = True
        _atomic_write_json(cache_path, payload)
        return payload, meta, parsed, False

    logger.warning("No usable OpenF1 telemetry for sk=%d drv=%d (%s)", session_key, dn, lap_candidates[0]["driver"])
    return None, None, None, False


def _load_best_clean_driver_lap(
    client: OpenF1Client,
    session_chain: list[tuple[str, int, list[dict[str, Any]]]],
    track_len: float,
    stats: dict[str, int],
) -> tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]] | None:
    """Prefer primary session clean lap; fall back across FP sessions if telemetry has a severe freeze."""
    fallback_pick: tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]] | None = None
    for scode, sk, cands in session_chain:
        payload, meta, parsed, is_clean = _load_or_fetch_driver_session_lap(client, sk, cands, track_len, stats)
        if payload is not None and meta is not None and parsed is not None:
            if is_clean:
                return scode, payload, meta, parsed
            if fallback_pick is None:
                fallback_pick = (scode, payload, meta, parsed)
    return fallback_pick


def _extract_driver_corner_mins(
    payload: dict[str, Any],
    lap_meta: dict[str, Any],
    parsed: dict[str, Any],
    geom: dict[str, Any],
) -> tuple[dict[str, float], dict[str, float]]:
    """Extract per-corner min speeds (excluding frozen packets) and lap top speed / full throttle."""
    t0 = pd.to_datetime(lap_meta["date_start"], utc=True)
    dist = _align_distance_with_outline(parsed, payload.get("location") or [], t0, geom.get("_outline_grid"))
    spd = parsed["spd_grid"]
    bad = parsed["bad_grid"]
    valid_thr = parsed["valid_thr"]

    corner_mins: dict[str, float] = {}
    for corner in geom.get("corners") or []:
        cid = str(corner["id"])
        ent_m = float(corner["entryDistance"])
        ext_m = float(corner["exitDistance"])
        mask = (dist >= ent_m) & (dist <= ext_m) & (~bad)
        if int(mask.sum()) < 2:
            mask = (dist >= ent_m - 15.0) & (dist <= ext_m + 15.0) & (~bad)
        if int(mask.sum()) == 0:
            continue
        v_min = float(np.nanmin(spd[mask]))
        if np.isfinite(v_min):
            corner_mins[cid] = v_min

    valid_spd = spd[~bad] if (~bad).sum() >= 20 else spd
    lap_stats = {
        "top_speed": float(np.nanpercentile(valid_spd, 99.5)) if len(valid_spd) > 0 else np.nan,
        "full_throttle_pct": float(np.mean(valid_thr >= 95.0)) if len(valid_thr) > 0 else np.nan,
    }
    return corner_mins, lap_stats


def _cache_quali_top3(
    client: OpenF1Client,
    year: int,
    circuit_key: str,
    meeting_sessions: pd.DataFrame,
    stats: dict[str, int],
    *,
    top_n: int = 3,
) -> None:
    """Cache top-N Qualifying car_data + location laps into data/openf1_cache/quali_laps/."""
    top_n = max(1, int(top_n))
    q_hits = meeting_sessions[meeting_sessions["session_name"] == "Qualifying"]
    if len(q_hits) == 0:
        return
    q_sk = int(q_hits.iloc[-1]["session_key"])

    existing_quali = list(QUALI_LAPS_DIR.glob(f"sk{q_sk}_drv*.json"))
    if len(existing_quali) >= top_n:
        stats["quali_cache_hits"] += len(existing_quali)
        return

    try:
        q_res = client._get("session_result", {"session_key": q_sk})
        q_drivers = client.get_drivers(q_sk)
        q_laps = client.get_laps(q_sk)
        client.get_stints(q_sk)
    except OpenF1Error as exc:
        logger.warning("Could not load Qualifying metadata for %d %s (sk=%d): %s", year, circuit_key, q_sk, exc)
        return
    if len(q_laps) == 0:
        return

    dmap = {
        int(r["driver_number"]): str(r.get("name_acronym", r["driver_number"]))
        for _, r in q_drivers.iterrows()
        if pd.notna(r.get("driver_number"))
    }
    laps = q_laps.copy()
    laps["driver_number"] = pd.to_numeric(laps.get("driver_number"), errors="coerce")
    laps["lap_duration"] = pd.to_numeric(laps.get("lap_duration"), errors="coerce")
    laps["lap_number"] = pd.to_numeric(laps.get("lap_number"), errors="coerce")
    if "is_pit_out_lap" in laps.columns:
        laps = laps[~laps["is_pit_out_lap"].fillna(False).astype(bool)]
    laps = laps.dropna(subset=["driver_number", "lap_duration", "date_start"])
    laps = laps[(laps["lap_duration"] >= 50.0) & (laps["lap_duration"] <= 170.0)]
    if len(laps) == 0:
        return

    ordered_rows = sorted(
        [
            r
            for r in (q_res or [])
            if _safe_pos(r.get("position")) is not None
            and (_safe_pos(r.get("position")) or 0) >= 1
            and _safe_pos(r.get("driver_number")) is not None
        ],
        key=lambda r: _safe_pos(r.get("position")) or 999,
    )
    seen_dns = {_safe_pos(r.get("driver_number")) for r in ordered_rows}
    best_by_drv = (
        laps.sort_values("lap_duration")
        .groupby("driver_number", as_index=False)
        .first()
        .sort_values("lap_duration")
    )
    next_pos = (max((_safe_pos(r.get("position")) or 0 for r in ordered_rows), default=0)) + 1
    for _, row in best_by_drv.iterrows():
        dn_fb = int(row["driver_number"])
        if dn_fb in seen_dns:
            continue
        ordered_rows.append({"position": next_pos, "driver_number": dn_fb})
        seen_dns.add(dn_fb)
        next_pos += 1
    if not ordered_rows:
        return

    fmt = "%Y-%m-%dT%H:%M:%S.%fZ"
    kept_count = 0
    for r in ordered_rows:
        if kept_count >= top_n:
            break
        dn = _safe_pos(r.get("driver_number"))
        pos = _safe_pos(r.get("position"))
        if dn is None or pos is None:
            continue
        code = dmap.get(dn, str(dn))
        cache_path = QUALI_LAPS_DIR / f"sk{q_sk}_drv{dn}.json"
        if cache_path.exists():
            stats["quali_cache_hits"] += 1
            kept_count += 1
            continue

        dlaps = laps[laps["driver_number"] == dn].sort_values("lap_duration")
        if len(dlaps) == 0:
            continue
        cached_this_drv = False
        for _, best in dlaps.head(2).iterrows():
            dur = float(best["lap_duration"])
            t0 = pd.to_datetime(best["date_start"], utc=True, errors="coerce")
            if pd.isna(t0):
                continue
            t1 = t0 + pd.Timedelta(seconds=dur)
            q = (
                f"session_key={q_sk}&driver_number={dn}"
                f"&date>={(t0 - pd.Timedelta(seconds=0.5)).strftime(fmt)}"
                f"&date<={(t1 + pd.Timedelta(seconds=0.5)).strftime(fmt)}"
            )
            try:
                cd_rows = _polite_get_raw(client, "car_data", q, max_retries=10)
                stats["api_calls"] += 1
                loc_rows = _polite_get_raw(client, "location", q, max_retries=10)
                stats["api_calls"] += 1
            except OpenF1Error as exc:
                logger.warning("Quali fetch failed for %d %s P%d %s: %s", year, circuit_key, pos, code, exc)
                break
            if len(cd_rows) < 40 or len(loc_rows or []) < 40:
                logger.warning(
                    "Incomplete Quali telemetry for %d %s P%d %s (lap %s: cd=%d, loc=%d)",
                    year,
                    circuit_key,
                    pos,
                    code,
                    best.get("lap_number"),
                    len(cd_rows),
                    len(loc_rows or []),
                )
                continue

            payload = {
                "year": year,
                "circuit_key": circuit_key,
                "session_key": q_sk,
                "quali_position": pos,
                "driver_number": dn,
                "driver": code,
                "lap_number": int(best["lap_number"]) if pd.notna(best.get("lap_number")) else -1,
                "lap_duration": dur,
                "date_start": str(best["date_start"]),
                "car_data": cd_rows,
                "location": loc_rows or [],
            }
            _atomic_write_json(cache_path, payload)
            stats["quali_cached"] += 1
            kept_count += 1
            cached_this_drv = True
            break
        if not cached_this_drv:
            logger.warning("No usable Quali telemetry found for %d %s P%d %s", year, circuit_key, pos, code)


def process_weekend(
    client: OpenF1Client,
    year: int,
    circuit_key: str,
    meeting_sessions: pd.DataFrame,
    target_drivers: set[str] | None,
    geom: dict[str, Any],
    stats: dict[str, int],
) -> pd.DataFrame:
    """Extract per-corner speeds and weekend-median-centered deltas for one Grand Prix."""
    track_len = float(geom["trackLengthM"])
    corners = list(geom.get("corners") or [])
    if not corners or track_len <= 0:
        return pd.DataFrame()

    corner_regime = {str(c["id"]): str(c.get("regime", "")).lower() for c in corners}

    def _collect_from_chains(
        chains: dict[str, list[tuple[str, int, list[dict[str, Any]]]]],
    ) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, Any]]]:
        mins: dict[str, dict[str, float]] = {}
        info: dict[str, dict[str, Any]] = {}
        for drv_code in sorted(chains):
            picked = _load_best_clean_driver_lap(client, chains[drv_code], track_len, stats)
            if picked is None:
                continue
            scode, payload, used_meta, parsed = picked
            cmins, lstats = _extract_driver_corner_mins(payload, used_meta, parsed, geom)
            mins[drv_code] = cmins
            info[drv_code] = {
                **lstats,
                "fp_source_session": scode,
                "fp_lap_duration": round(float(used_meta["lap_duration"]), 3),
            }
        return mins, info

    driver_chains = _select_weekend_driver_sessions(
        client,
        meeting_sessions,
        target_drivers,
        year=year,
        enforce_pre_quali=True,
    )
    driver_corner_mins, driver_lap_info = _collect_from_chains(driver_chains) if driver_chains else ({}, {})

    # Last-resort fallback for 2024+ Sprint weekends whose single FP1 lacks usable OpenF1 telemetry
    # (never allow SQ fallback in 2023 or whenever session.date_start >= Qualifying.date_start)
    if len(driver_corner_mins) < 3 and int(year) != 2023:
        sq_chains = _select_weekend_driver_sessions(
            client,
            meeting_sessions,
            target_drivers,
            session_order=[("SQ", "Sprint Qualifying"), ("SQ", "Sprint Shootout")],
            year=year,
            enforce_pre_quali=True,
        )
        if sq_chains:
            sq_mins, sq_info = _collect_from_chains(sq_chains)
            if len(sq_mins) > len(driver_corner_mins):
                logger.info(
                    "%d %s: FP sessions yielded %d usable driver(s); falling back to Sprint Qualifying (%d driver(s))",
                    year,
                    circuit_key,
                    len(driver_corner_mins),
                    len(sq_mins),
                )
                driver_corner_mins, driver_lap_info = sq_mins, sq_info

    if not driver_corner_mins:
        return pd.DataFrame()

    # Compute per-corner medians (handles occasional missing corner cleanly without scale bias)
    corner_medians: dict[str, float] = {}
    for cid in corner_regime:
        vals = [cm[cid] for cm in driver_corner_mins.values() if cid in cm and np.isfinite(cm[cid])]
        if len(vals) >= 3:
            corner_medians[cid] = float(np.median(vals))

    rows: list[dict[str, Any]] = []
    for drv_code, cmins in driver_corner_mins.items():
        info = driver_lap_info[drv_code]
        raw_by_reg: dict[str, list[float]] = {"slow": [], "medium": [], "fast": []}
        delta_by_reg: dict[str, list[float]] = {"slow": [], "medium": [], "fast": []}
        for cid, vmin in cmins.items():
            reg = corner_regime.get(cid, "")
            if reg not in raw_by_reg:
                continue
            raw_by_reg[reg].append(vmin)
            if cid in corner_medians:
                delta_by_reg[reg].append(vmin - corner_medians[cid])

        rows.append(
            {
                "year": int(year),
                "circuit_key": str(circuit_key),
                "Driver": str(drv_code),
                "slow_corner_speed": float(np.mean(raw_by_reg["slow"])) if raw_by_reg["slow"] else np.nan,
                "medium_corner_speed": float(np.mean(raw_by_reg["medium"])) if raw_by_reg["medium"] else np.nan,
                "fast_corner_speed": float(np.mean(raw_by_reg["fast"])) if raw_by_reg["fast"] else np.nan,
                "slow_corner_delta": float(np.mean(delta_by_reg["slow"])) if delta_by_reg["slow"] else np.nan,
                "medium_corner_delta": float(np.mean(delta_by_reg["medium"])) if delta_by_reg["medium"] else np.nan,
                "fast_corner_delta": float(np.mean(delta_by_reg["fast"])) if delta_by_reg["fast"] else np.nan,
                "top_speed": info["top_speed"],
                "full_throttle_pct": info["full_throttle_pct"],
                "fp_source_session": info["fp_source_session"],
                "fp_lap_duration": info["fp_lap_duration"],
            }
        )

    wk_df = pd.DataFrame(rows)
    for dcol in ("slow_corner_delta", "medium_corner_delta", "fast_corner_delta"):
        if wk_df[dcol].notna().sum() >= 3:
            wk_df[dcol] = wk_df[dcol] - float(wk_df[dcol].median())
        else:
            wk_df[dcol] = np.nan

    for raw_col, dcol in (("top_speed", "top_speed_delta"), ("full_throttle_pct", "full_throttle_pct_delta")):
        if wk_df[raw_col].notna().sum() >= 3:
            wk_df[dcol] = wk_df[raw_col] - float(wk_df[raw_col].median())
        else:
            wk_df[dcol] = np.nan

    return wk_df.reindex(columns=OUTPUT_COLUMNS)


def run_pipeline(
    *,
    years: list[int],
    circuit_filter: str | None = None,
    also_cache_quali_top3: bool = False,
    quali_only: bool = False,
    quali_top_n: int = 3,
    min_interval: float = 0.55,
    out_path: Path = DEFAULT_OUT_PARQUET,
) -> pd.DataFrame:
    """Run resumable corner-speed caching & extraction newest-first with per-weekend checkpoints."""
    t_start = time.monotonic()
    client = OpenF1Client(min_interval=min_interval, max_retries=10)
    geoms = {} if quali_only else load_circuit_geometries()

    of1_path = PATHS.processed_dir / "f1_openf1_2023_2026.parquet"
    if not of1_path.exists():
        raise FileNotFoundError(f"Expected OpenF1 weekend dataset at {of1_path}")
    of1_df = pd.read_parquet(of1_path)

    target_pairs: list[tuple[int, str, set[str]]] = []
    for yr in years:
        sub_yr = of1_df[of1_df["year"] == yr]
        if len(sub_yr) == 0:
            continue
        for ckey, grp in sub_yr.groupby("circuit_key", sort=True):
            ckey_str = str(ckey)
            if circuit_filter and ckey_str.lower() != circuit_filter.strip().lower():
                continue
            target_pairs.append((int(yr), ckey_str, set(grp["Driver"].astype(str))))

    existing_df = pd.DataFrame(columns=OUTPUT_COLUMNS) if quali_only else (
        pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame(columns=OUTPUT_COLUMNS)
    )

    sessions_by_year: dict[int, pd.DataFrame] = {}
    for yr in years:
        sdf = client.get_sessions(yr)
        if len(sdf) > 0:
            sdf = sdf.copy()
            sdf["circuit_key"] = sdf.apply(
                lambda r: _slug_circuit(str(r.get("circuit_short_name") or r.get("location") or "")),
                axis=1,
            )
            sessions_by_year[yr] = sdf

    stats: dict[str, int] = {"api_calls": 0, "cache_hits": 0, "quali_cache_hits": 0, "quali_cached": 0}
    total_wk = len(target_pairs)
    logger.info(
        "Starting OpenF1 %s across %d weekend(s) (years=%s, circuit=%s, quali_enabled=%s, quali_top_n=%d)",
        f"quali-only top-{quali_top_n} backfill" if quali_only else "corner-speed extraction",
        total_wk,
        years,
        circuit_filter or "ALL",
        also_cache_quali_top3 or quali_only,
        quali_top_n,
    )

    for idx, (yr, ckey, target_drivers) in enumerate(target_pairs, start=1):
        geom = geoms.get(ckey) if not quali_only else None
        if not quali_only and not geom:
            logger.warning("[%d/%d] Skipping %d %s (missing circuit geometry)", idx, total_wk, yr, ckey)
            continue

        sdf = sessions_by_year.get(yr, pd.DataFrame())
        if len(sdf) == 0:
            continue
        c_sub = sdf[sdf["circuit_key"] == ckey]
        q_mkeys = c_sub[c_sub["session_name"] == "Qualifying"]["meeting_key"].unique()
        if len(q_mkeys) > 0:
            c_sub = c_sub[c_sub["meeting_key"] == q_mkeys[-1]]

        calls_before = stats["api_calls"]
        wk_df = pd.DataFrame() if quali_only else process_weekend(client, yr, ckey, c_sub, target_drivers, geom, stats)

        if also_cache_quali_top3 or quali_only:
            _cache_quali_top3(client, yr, ckey, c_sub, stats, top_n=quali_top_n)

        if not quali_only and len(wk_df) > 0:
            if len(existing_df) > 0:
                keep_mask = ~((existing_df["year"] == yr) & (existing_df["circuit_key"] == ckey))
                existing_df = pd.concat([existing_df.loc[keep_mask], wk_df], ignore_index=True)
            else:
                existing_df = wk_df.copy()
            existing_df = existing_df.sort_values(["year", "circuit_key", "Driver"], ascending=[False, True, True]).reset_index(drop=True)
            _atomic_write_parquet(out_path, existing_df)

        calls_used = stats["api_calls"] - calls_before
        logger.info(
            "[%d/%d] %d %-20s drivers=%2d | api_calls=%3d (total=%d, quali_cached=%d, quali_hits=%d) | checkpoint_rows=%d",
            idx,
            total_wk,
            yr,
            ckey,
            len(wk_df),
            calls_used,
            stats["api_calls"],
            stats["quali_cached"],
            stats["quali_cache_hits"],
            len(existing_df),
        )

    elapsed = time.monotonic() - t_start
    logger.info(
        "Completed in %.1fs | total api_calls=%d | cache_hits=%d | quali_cached=%d (hits=%d) -> %s",
        elapsed,
        stats["api_calls"],
        stats["cache_hits"],
        stats["quali_cached"],
        stats["quali_cache_hits"],
        "quali_laps_only" if quali_only else out_path,
    )
    return existing_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable OpenF1 per-driver corner speed & telemetry cache builder")
    parser.add_argument("--years", nargs="+", type=int, default=[2026, 2025, 2024, 2023], help="Years in processing order")
    parser.add_argument("--circuit", type=str, default=None, help="Optional circuit_key filter (e.g. monza)")
    parser.add_argument(
        "--also-cache-quali-top3",
        action="store_true",
        help="Also cache 2023-2026 Qualifying pole/P2/P3 laps into data/openf1_cache/quali_laps/",
    )
    parser.add_argument(
        "--quali-only",
        action="store_true",
        help="Skip corner-speed extraction and only backfill top-N Qualifying laps into data/openf1_cache/quali_laps/",
    )
    parser.add_argument(
        "--quali-top-n",
        type=int,
        default=3,
        help="Number of top Qualifying drivers per weekend to cache (default: 3)",
    )
    parser.add_argument("--min-interval", type=float, default=0.55, help="Minimum seconds between OpenF1 HTTP requests")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PARQUET, help="Output parquet checkpoint path")
    args = parser.parse_args()

    run_pipeline(
        years=args.years,
        circuit_filter=args.circuit,
        also_cache_quali_top3=args.also_cache_quali_top3,
        quali_only=args.quali_only,
        quali_top_n=args.quali_top_n,
        min_interval=args.min_interval,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
