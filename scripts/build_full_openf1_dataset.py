"""Build full 2023-2026 OpenF1 Grand Prix dataset and merge with 2022 FastF1 into f1_weekend_dataset.parquet.

Implements the unified Phase 2 pipeline:
  - Routes all OpenF1 sessions through ``OpenF1Client.normalize_openf1_laps`` ->
    ``extract_stint_features`` -> ``normalize_session_deltas`` -> ``aggregate_session_features``.
  - Filters FP1-only rookie testers via ``detect_rookie_fp1_drivers``.
  - Enforces strict Sprint Weekend zero-leakage:
      * 2024-2026 Sprint weekends (FP1 -> SQ -> Sprint -> Main Q -> Main Race):
          FP1 + SQ + S feed both Main Qualifying and Main Race.
      * 2023 Sprint weekends (FP1 -> Main Q -> SQ -> Sprint -> Main Race):
          Main Qualifying uses FP1 ONLY (never falls back to SQ/S!).
          Main Race uses FP1 + SQ + S.
  - Merges cached ``starting_grid``, ``session_result`` (points, classified status,
    number_of_laps-ordered DNF/DNS/DSQ), ``race_date``, ``quali_no_time_flag``,
    and coalesced ``Team`` across Q/R/FP drivers.
  - Rebuilds 2022 FastF1 rows (from local cache when available), merges cached
    ``openf1_driver_corner_speeds.parquet`` for 2023+ without overwriting 2022 FastF1,
    causally forward-fills track fingerprints, computes causal hierarchical priors,
    and saves ``data/processed/f1_weekend_dataset.parquet``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import fastf1
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from f1_predictor.config import PATHS, canonicalize_circuit_key  # noqa: E402
from f1_predictor.data.fastf1_loader import FastF1Loader  # noqa: E402
from f1_predictor.data.openf1_client import OpenF1Client, OpenF1Error  # noqa: E402
from f1_predictor.features.dataset import build_multi_weekend_dataset  # noqa: E402
from f1_predictor.features.hierarchical import (  # noqa: E402
    DEFAULT_2022_CALENDAR_ROUNDS,
    DEFAULT_2022_ROUND_NUMS,
    compute_hierarchical_features,
)
from f1_predictor.features.normalize import (  # noqa: E402
    RAW_TO_DELTA_MAP,
    aggregate_session_features,
    normalize_session_deltas,
)
from f1_predictor.features.stints import detect_rookie_fp1_drivers, extract_stint_features  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

_2022_FASTF1_EVENTS: tuple[str, ...] = (
    "Bahrain",
    "Saudi Arabian",
    "Australian",
    "Emilia Romagna",
    "Miami",
    "Spanish",
    "Monaco",
    "Azerbaijan",
    "Canadian",
    "British",
    "Austrian",
    "French",
    "Hungarian",
    "Belgian",
    "Dutch",
    "Italian",
    "Singapore",
    "Japanese",
    "United States",
    "Mexico City",
    "São Paulo",
    "Abu Dhabi",
)

_TRACK_FP_COLS: tuple[str, ...] = (
    "pct_slow_corners",
    "pct_medium_corners",
    "pct_fast_corners",
    "straight_fraction",
    "corners_per_km",
    "n_corners",
    "mean_apex_speed_kmh",
)

_CORNER_SPEED_COLS: tuple[str, ...] = (
    "slow_corner_delta",
    "medium_corner_delta",
    "fast_corner_delta",
    "top_speed_delta",
    "full_throttle_pct_delta",
)


def _is_valid_str(val: object) -> bool:
    if val is None or pd.isna(val):
        return False
    s = str(val).strip()
    return bool(s) and s.lower() not in {"nan", "none", "null", "<na>"}


def _build_driver_lookup(
    drivers_df: pd.DataFrame,
    dnum_to_code: dict[int, str] | None = None,
    driver_team_map: dict[str, str] | None = None,
) -> dict[int, str]:
    """Extract driver_number -> acronym map and update coalesced acronym/team lookups."""
    local_map: dict[int, str] = {}
    if drivers_df is None or len(drivers_df) == 0:
        return local_map
    for _, r in drivers_df.iterrows():
        dn_raw = pd.to_numeric(r.get("driver_number"), errors="coerce")
        if pd.isna(dn_raw):
            continue
        dn = int(dn_raw)
        acr = r.get("name_acronym")
        code = str(acr).strip() if _is_valid_str(acr) else str(dn)
        local_map[dn] = code
        if dnum_to_code is not None and (dn not in dnum_to_code or not dnum_to_code[dn]):
            dnum_to_code[dn] = code
        tm = r.get("team_name")
        if driver_team_map is not None and _is_valid_str(tm) and code not in driver_team_map:
            driver_team_map[code] = str(tm).strip()
    return local_map


def _fetch_sprint_session_results(
    client: OpenF1Client,
    session_key: int,
    drivers_df: pd.DataFrame,
) -> tuple[dict[str, float], dict[str, float]]:
    """Return (position_map, points_map) for Sprint Qualifying or Sprint Race."""
    res = client._get("session_result", {"session_key": session_key})
    if not res:
        return {}, {}
    dmap = _build_driver_lookup(drivers_df)
    pos_map: dict[str, float] = {}
    pts_map: dict[str, float] = {}
    max_p = 0
    missing: list[tuple[int, float, int]] = []
    for item in res:
        dn_raw = pd.to_numeric(item.get("driver_number"), errors="coerce")
        if pd.isna(dn_raw):
            continue
        dn = int(dn_raw)
        code = dmap.get(dn, str(dn))
        pts = pd.to_numeric(item.get("points"), errors="coerce")
        pts_map[code] = float(pts) if pd.notna(pts) else 0.0

        p = pd.to_numeric(item.get("position"), errors="coerce")
        if pd.notna(p) and np.isfinite(float(p)):
            pos_map[code] = float(p)
            max_p = max(max_p, int(p))
        else:
            dnf = bool(item.get("dnf", False))
            dns = bool(item.get("dns", False))
            dsq = bool(item.get("dsq", False))
            prio = 2 if dsq else (1 if dns else 0)
            laps_done = pd.to_numeric(item.get("number_of_laps"), errors="coerce")
            nl = float(laps_done) if pd.notna(laps_done) else 0.0
            missing.append((prio, -nl, dn))

    missing.sort()
    for off, (_, _, dn) in enumerate(missing, start=1):
        code = dmap.get(dn, str(dn))
        pos_map[code] = float(max_p + off)
    return pos_map, pts_map


def _parse_qualifying_targets(
    q_res_raw: list[dict[str, Any]],
    q_dmap: dict[int, str],
    driver_team_map: dict[str, str],
) -> pd.DataFrame:
    q_t_rows: list[dict[str, Any]] = []
    for item in q_res_raw:
        dn_raw = pd.to_numeric(item.get("driver_number"), errors="coerce")
        if pd.isna(dn_raw):
            continue
        dn = int(dn_raw)
        code = q_dmap.get(dn, str(dn))
        dur = item.get("duration")
        best_q = np.nan
        if isinstance(dur, list):
            vt = [float(x) for x in dur if x is not None and np.isfinite(float(x)) and float(x) > 0]
            if vt:
                best_q = min(vt)
        elif dur is not None and np.isfinite(float(dur)):
            best_q = float(dur)
        pos = pd.to_numeric(item.get("position"), errors="coerce")
        q_t_rows.append(
            {
                "Driver": code,
                "DriverNumber_q": dn,
                "Team_q": driver_team_map.get(code, ""),
                "quali_position": float(pos) if pd.notna(pos) else np.nan,
                "quali_best_time": best_q,
                "quali_no_time_flag": bool(pd.isna(best_q)),
                "_q_dsq": bool(item.get("dsq", False)),
            }
        )
    q_tdf = pd.DataFrame(q_t_rows)
    if len(q_tdf) == 0:
        return q_tdf
    q_tdf = q_tdf.drop_duplicates("Driver", keep="first").reset_index(drop=True)
    if q_tdf["quali_best_time"].notna().any():
        med_q = float(q_tdf["quali_best_time"].median())
        q_tdf["quali_time_delta"] = q_tdf["quali_best_time"] - med_q
        q_tdf["quali_pct_delta"] = 100.0 * (q_tdf["quali_best_time"] - med_q) / med_q
    else:
        q_tdf["quali_time_delta"] = np.nan
        q_tdf["quali_pct_delta"] = np.nan
    return q_tdf


def _parse_race_targets(
    r_res_raw: list[dict[str, Any]],
    r_dmap: dict[int, str],
    driver_team_map: dict[str, str],
) -> pd.DataFrame:
    r_t_rows: list[dict[str, Any]] = []
    for item in r_res_raw:
        dn_raw = pd.to_numeric(item.get("driver_number"), errors="coerce")
        if pd.isna(dn_raw):
            continue
        dn = int(dn_raw)
        code = r_dmap.get(dn, str(dn))
        pos = pd.to_numeric(item.get("position"), errors="coerce")
        pts = pd.to_numeric(item.get("points"), errors="coerce")
        dnf = bool(item.get("dnf", False))
        dns = bool(item.get("dns", False))
        dsq = bool(item.get("dsq", False))
        laps_done = pd.to_numeric(item.get("number_of_laps"), errors="coerce")
        n_laps = float(laps_done) if pd.notna(laps_done) else 0.0
        status = "DNF" if dnf else ("DNS" if dns else ("DSQ" if dsq else "Finished"))
        classified = bool(pd.notna(pos) and not dnf and not dns and not dsq)
        r_t_rows.append(
            {
                "Driver": code,
                "DriverNumber_r": dn,
                "Team_r": driver_team_map.get(code, ""),
                "race_position": float(pos) if pd.notna(pos) else np.nan,
                "race_points": float(pts) if pd.notna(pts) else 0.0,
                "race_status": status,
                "race_classified": classified,
                "_r_laps": n_laps,
                "_r_prio": 2 if dsq else (1 if dns else 0),
                "_r_dn": dn,
            }
        )
    r_tdf = pd.DataFrame(r_t_rows)
    if len(r_tdf) == 0:
        return r_tdf
    r_tdf = r_tdf.drop_duplicates("Driver", keep="first").reset_index(drop=True)

    if r_tdf["race_position"].isna().any():
        max_p = int(r_tdf["race_position"].max(skipna=True)) if r_tdf["race_position"].notna().any() else 0
        na_rows = r_tdf[r_tdf["race_position"].isna()].sort_values(
            by=["_r_prio", "_r_laps", "_r_dn"],
            ascending=[True, False, True],
        )
        for off, idx in enumerate(na_rows.index, start=1):
            r_tdf.loc[idx, "race_position"] = float(max_p + off)

    return r_tdf.drop(columns=["_r_laps", "_r_prio", "_r_dn"], errors="ignore")


def build_openf1_season(client: OpenF1Client, year: int) -> pd.DataFrame:
    sessions = client.get_sessions(year)
    if len(sessions) == 0:
        return pd.DataFrame()

    sessions = sessions.copy()
    if "is_cancelled" in sessions.columns:
        canc = sessions["is_cancelled"].astype("boolean").fillna(False).to_numpy(dtype=bool)
        sessions = sessions[~canc].copy()
    sessions["ts_start"] = pd.to_datetime(sessions.get("date_start"), utc=True, errors="coerce")

    # Sort meetings chronologically by Race timestamp (for deterministic calendar_round / round_num)
    race_rows = sessions[sessions["session_name"].astype(str) == "Race"].sort_values("ts_start")
    meeting_cal_round: dict[Any, int] = {}
    for cal_idx, (_, rrow) in enumerate(race_rows.iterrows(), start=1):
        mk = rrow.get("meeting_key")
        if mk not in meeting_cal_round:
            meeting_cal_round[mk] = cal_idx

    meeting_order = sorted(
        sessions["meeting_key"].dropna().unique(),
        key=lambda mk: (
            sessions.loc[sessions["meeting_key"] == mk, "ts_start"].min(),
            meeting_cal_round.get(mk, 999),
        ),
    )

    all_rows: list[pd.DataFrame] = []
    completed_round_num = 0

    for mkey in meeting_order:
        mgrp = sessions[sessions["meeting_key"] == mkey].sort_values("ts_start")
        snames = set(mgrp["session_name"].astype(str))
        if "Qualifying" not in snames or "Race" not in snames:
            continue

        q_row = mgrp[mgrp["session_name"] == "Qualifying"].iloc[-1]
        r_row = mgrp[mgrp["session_name"] == "Race"].iloc[-1]
        q_key = int(q_row["session_key"])
        r_key = int(r_row["session_key"])
        q_ts = q_row["ts_start"]
        r_ts = r_row["ts_start"]

        circuit_short = str(q_row.get("circuit_short_name") or q_row.get("location") or mkey)
        country = str(q_row.get("country_name") or circuit_short)
        event_name = f"{country} Grand Prix"
        ckey = canonicalize_circuit_key(circuit_short, event_name)
        is_sprint = "Sprint" in snames
        wk_fmt = "sprint" if is_sprint else "standard"
        race_date = r_ts.strftime("%Y-%m-%d") if pd.notna(r_ts) else None

        try:
            q_drivers = client.get_drivers(q_key)
            r_drivers = client.get_drivers(r_key)
            q_res_raw = client._get("session_result", {"session_key": q_key})
            r_res_raw = client._get("session_result", {"session_key": r_key})
        except OpenF1Error as exc:
            logger.warning("Skipping %s %s (%s)", year, event_name, exc)
            continue
        if not q_res_raw or not r_res_raw:
            logger.info("Skipping %s %s (no completed Q/R results yet)", year, event_name)
            continue

        # Coalesce driver number -> acronym and acronym -> Team across R, Q, and FP sessions
        dnum_to_code: dict[int, str] = {}
        driver_team_map: dict[str, str] = {}
        r_dmap = _build_driver_lookup(r_drivers, dnum_to_code, driver_team_map)
        q_dmap = _build_driver_lookup(q_drivers, dnum_to_code, driver_team_map)

        code_map = {
            "Practice 1": "FP1",
            "Practice 2": "FP2",
            "Practice 3": "FP3",
            "Sprint Qualifying": "SQ",
            "Sprint Shootout": "SQ",
            "Sprint": "S",
        }

        raw_laps_by_code: dict[str, pd.DataFrame] = {}
        session_drivers_by_code: dict[str, pd.DataFrame] = {}
        before_q_flags: dict[str, bool] = {}
        sessions_used: list[str] = []
        sq_pos_map: dict[str, float] = {}
        sr_pos_map: dict[str, float] = {}
        sr_pts_map: dict[str, float] = {}

        for _, srow in mgrp.iterrows():
            sname = str(srow["session_name"])
            if sname not in code_map:
                continue
            scode = code_map[sname]
            sk = int(srow["session_key"])
            sts = srow["ts_start"]
            before_q = pd.notna(sts) and pd.notna(q_ts) and sts < q_ts
            before_r = pd.notna(sts) and pd.notna(r_ts) and sts < r_ts
            if not before_r:
                continue
            try:
                s_drv = client.get_drivers(sk)
                s_laps = client.get_laps(sk)
            except OpenF1Error:
                continue
            try:
                s_stints = client.get_stints(sk)
            except OpenF1Error:
                s_stints = pd.DataFrame()

            _build_driver_lookup(s_drv, dnum_to_code, driver_team_map)
            norm_laps = OpenF1Client.normalize_openf1_laps(s_laps, s_stints, s_drv)
            if len(norm_laps) == 0:
                continue

            raw_laps_by_code[scode] = norm_laps
            session_drivers_by_code[scode] = s_drv
            before_q_flags[scode] = bool(before_q)
            sessions_used.append(scode)

            if scode == "SQ":
                sq_pos_map, _ = _fetch_sprint_session_results(client, sk, s_drv)
            elif scode == "S":
                sr_pos_map, sr_pts_map = _fetch_sprint_session_results(client, sk, s_drv)

        if not raw_laps_by_code:
            continue

        # Detect FP1-only rookie testers against all subsequent weekend drivers (FP2/FP3/SQ/S/Q/R)
        rookies: set[str] = set()
        if "FP1" in raw_laps_by_code:
            other_drivers: set[str] = set(r_dmap.values()) | set(q_dmap.values())
            for sc, ldf in raw_laps_by_code.items():
                if sc != "FP1" and "Driver" in ldf.columns:
                    other_drivers.update(str(d).strip() for d in ldf["Driver"].dropna() if _is_valid_str(d))
            rookies = detect_rookie_fp1_drivers(raw_laps_by_code["FP1"], other_drivers)

        # Unified Phase 2 pipeline: extract_stint_features -> rookie guard -> normalize_session_deltas
        norm_sessions: dict[str, pd.DataFrame] = {}
        for scode, norm_laps in raw_laps_by_code.items():
            stint_df = extract_stint_features(
                norm_laps,
                year=year,
                is_sprint_race=(scode == "S"),
            )
            if len(stint_df) == 0:
                continue
            if scode == "FP1" and rookies:
                filtered = stint_df[~stint_df["Driver"].isin(rookies)].copy()
                if len(filtered) > 0:
                    stint_df = filtered
            norm_df = normalize_session_deltas(stint_df)
            if len(norm_df) > 0:
                norm_sessions[scode] = norm_df

        if not norm_sessions:
            continue

        # Separate pre-Quali vs pre-Race sessions (Conflict #7 fix: NEVER fallback SQ/S into year <= 2023 Q!)
        pre_quali_norm = {c: df for c, df in norm_sessions.items() if before_q_flags.get(c, False)}
        pre_race_norm = norm_sessions

        if is_sprint and int(year) <= 2023:
            pq_agg = (
                aggregate_session_features(
                    pre_quali_norm,
                    circuit_key=ckey,
                    year=year,
                    is_sprint=True,
                    stage="pre_quali",
                )
                if pre_quali_norm
                else pd.DataFrame(columns=["Driver"])
            )
            pr_agg = aggregate_session_features(
                pre_race_norm,
                circuit_key=ckey,
                year=year,
                is_sprint=True,
                stage="gp",
            )
        else:
            pq_source = pre_quali_norm if pre_quali_norm else pre_race_norm
            pq_agg = aggregate_session_features(
                pq_source,
                circuit_key=ckey,
                year=year,
                is_sprint=is_sprint,
                stage="gp",
            )
            pr_agg = aggregate_session_features(
                pre_race_norm,
                circuit_key=ckey,
                year=year,
                is_sprint=is_sprint,
                stage="gp",
            )

        q_tdf = _parse_qualifying_targets(q_res_raw, q_dmap, driver_team_map)
        r_tdf = _parse_race_targets(r_res_raw, r_dmap, driver_team_map)
        if len(q_tdf) == 0 or len(r_tdf) == 0:
            continue

        wk = q_tdf.merge(r_tdf, on="Driver", how="outer")

        # Coalesce Team across Q -> R -> FP sessions so SAR/BOR/SAI/STR/VER never have Team=NaN
        t_q = wk["Team_q"].where(wk["Team_q"].map(_is_valid_str))
        t_r = wk["Team_r"].where(wk["Team_r"].map(_is_valid_str))
        t_fp = wk["Driver"].map(driver_team_map)
        wk["Team"] = t_q.combine_first(t_r).combine_first(t_fp).fillna("")

        # Merge Starting Grid (prefer cached session_key directly to avoid uncached 404s; never Sprint grid)
        try:
            r_sg_cached = client._cache_path("starting_grid", {"session_key": int(r_key)}, None).exists()
            q_sg_cached = client._cache_path("starting_grid", {"session_key": int(q_key)}, None).exists()
            if q_sg_cached and not r_sg_cached:
                grid_df = client.fetch_starting_grid(
                    year,
                    circuit_short,
                    quali_session_key=q_key,
                )
            else:
                grid_df = client.fetch_starting_grid(
                    year,
                    circuit_short,
                    race_session_key=r_key,
                    quali_session_key=q_key,
                    meeting_key=int(mkey),
                )
        except OpenF1Error:
            grid_df = pd.DataFrame(columns=["driver_number", "grid_position", "lap_duration"])

        if len(grid_df) > 0:
            grid_work = grid_df.copy()
            grid_work["dn_int"] = pd.to_numeric(grid_work["driver_number"], errors="coerce")
            grid_work = grid_work.dropna(subset=["dn_int"]).copy()
            grid_work["Driver"] = grid_work["dn_int"].astype(int).map(lambda dn: dnum_to_code.get(dn, str(dn)))
            grid_map = (
                grid_work.drop_duplicates("Driver")
                .set_index("Driver")["grid_position"]
                .to_dict()
            )
            wk["grid_position"] = pd.to_numeric(wk["Driver"].map(grid_map), errors="coerce")
        else:
            wk["grid_position"] = np.nan

        # Ensure quali_no_time_flag & tail quali_position for Q1 non-qualifiers / missed-Q entrants
        wk["quali_no_time_flag"] = wk["quali_best_time"].isna().astype(bool)
        if wk["quali_position"].isna().any():
            max_q = int(wk["quali_position"].max(skipna=True)) if wk["quali_position"].notna().any() else 0
            wk["_q_dsq_ord"] = wk["_q_dsq"].fillna(False).astype(bool)
            na_q = wk[wk["quali_position"].isna()].sort_values(
                by=["_q_dsq_ord", "quali_best_time", "grid_position", "Driver"],
                ascending=[True, True, True, True],
                na_position="last",
            )
            for off, idx in enumerate(na_q.index, start=1):
                wk.loc[idx, "quali_position"] = float(max_q + off)

        # Pit-lane start detection (started race but missing from starting_grid or grid_position == 0)
        driver_started = wk["race_status"].fillna("Finished") != "DNS"
        has_valid_grid = len(grid_df) > 0 and grid_df["grid_position"].notna().any()
        if has_valid_grid:
            wk["pit_lane_start_flag"] = (
                driver_started & (wk["grid_position"].isna() | (wk["grid_position"] == 0.0))
            ).astype(bool)
            pos_grid = wk.loc[wk["grid_position"] > 0, "grid_position"]
            max_grid = float(pos_grid.max()) if len(pos_grid) > 0 else float(driver_started.sum())
            if wk["pit_lane_start_flag"].any():
                wk.loc[wk["pit_lane_start_flag"], "grid_position"] = max_grid + 1.0
            wk.loc[(~driver_started) & (wk["grid_position"] == 0.0), "grid_position"] = np.nan
        else:
            wk["pit_lane_start_flag"] = False

        wk["grid_penalty_delta"] = wk["grid_position"] - wk["quali_position"]
        wk["race_date"] = race_date

        wk = wk.drop(
            columns=["DriverNumber_q", "DriverNumber_r", "Team_q", "Team_r", "_q_dsq", "_q_dsq_ord"],
            errors="ignore",
        )

        # Merge pre-Quali & pre-Race practice features cleanly
        quali_feat_cols = [
            "quali_pace_delta",
            "best_lap_delta",
            "theoretical_best_delta",
            "ideal_lap_gap_delta",
            "s1_delta",
            "s2_delta",
            "s3_delta",
            "speed_trap_delta",
            "n_sessions_used",
        ]
        pq_keep = ["Driver"] + [c for c in quali_feat_cols if c in pq_agg.columns]
        if len(pq_agg) > 0 and len(pq_keep) > 1:
            wk = wk.merge(pq_agg[pq_keep], on="Driver", how="left")
        else:
            for c in quali_feat_cols:
                wk[c] = np.nan

        race_feat_cols = [
            "long_run_pace_delta",
            "tire_deg_slope_delta",
            "long_run_consistency_delta",
            "total_fp_laps",
            "total_long_run_laps",
        ]
        pr_keep = ["Driver"] + [c for c in race_feat_cols if c in pr_agg.columns]
        if len(pr_agg) > 0 and len(pr_keep) > 1:
            wk = wk.merge(pr_agg[pr_keep], on="Driver", how="left")
        else:
            for c in race_feat_cols:
                wk[c] = np.nan

        # Sprint targets & Sprint Race competitive long-run overrides
        if is_sprint:
            wk["sprint_race_pos"] = wk["Driver"].map(sr_pos_map)
            wk["sprint_quali_pos"] = wk["Driver"].map(sq_pos_map)
            wk["sprint_points"] = wk["Driver"].map(sr_pts_map).fillna(0.0) if sr_pts_map else 0.0
            if "SQ" in norm_sessions and "quali_pace_delta" in norm_sessions["SQ"].columns:
                sq_pace_map = (
                    norm_sessions["SQ"].drop_duplicates("Driver").set_index("Driver")["quali_pace_delta"].to_dict()
                )
                wk["sprint_quali_pace_delta"] = wk["Driver"].map(sq_pace_map)
            else:
                wk["sprint_quali_pace_delta"] = np.nan

            if "S" in norm_sessions:
                s_idx = norm_sessions["S"].drop_duplicates("Driver").set_index("Driver")
                for col in ("long_run_pace_delta", "tire_deg_slope_delta", "long_run_consistency_delta"):
                    if col in s_idx.columns:
                        wk[col] = wk["Driver"].map(s_idx[col]).combine_first(wk[col])
        else:
            wk["sprint_race_pos"] = np.nan
            wk["sprint_quali_pos"] = np.nan
            wk["sprint_quali_pace_delta"] = np.nan
            wk["sprint_points"] = 0.0

        completed_round_num += 1
        cal_rnd = meeting_cal_round.get(mkey, completed_round_num)
        wk["year"] = int(year)
        wk["round_number"] = int(cal_rnd)
        wk["calendar_round"] = int(cal_rnd)
        wk["round_num"] = int(completed_round_num)
        wk["circuit_key"] = ckey
        wk["event_name"] = event_name
        wk["weekend_format"] = wk_fmt
        wk["sessions_used"] = ",".join(sessions_used)

        all_rows.append(wk)
        logger.info(
            "  [%d] R%02d %-24s (%-8s) sessions=%-18s drivers=%d",
            year,
            cal_rnd,
            event_name,
            wk_fmt,
            ",".join(sessions_used),
            len(wk),
        )

    return pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()


def _load_or_rebuild_2022_fastf1(existing_weekend_path: Path) -> pd.DataFrame:
    """Rebuild 2022 FastF1 rows from local cache using Phase 2 feature extraction."""
    cache_2022 = PATHS.cache_dir / "2022"
    if cache_2022.exists():
        try:
            logger.info("Rebuilding 2022 FastF1 rows from offline cache %s...", cache_2022)
            fastf1.Cache.offline_mode(True)
            loader = FastF1Loader(PATHS.cache_dir)
            tmp_2022 = PATHS.processed_dir / "f1_fastf1_2022.parquet"
            df_2022 = build_multi_weekend_dataset(
                loader,
                [(2022, ev) for ev in _2022_FASTF1_EVENTS],
                output_path=tmp_2022,
                use_cache_file=False,
            )
            if tmp_2022.exists():
                tmp_2022.unlink()
            if len(df_2022) > 0:
                df_2022["circuit_key"] = df_2022["circuit_key"].astype(str).map(canonicalize_circuit_key)
                df_2022["calendar_round"] = df_2022["circuit_key"].map(DEFAULT_2022_CALENDAR_ROUNDS).fillna(
                    pd.to_numeric(df_2022.get("round_number"), errors="coerce")
                )
                df_2022["round_num"] = df_2022["circuit_key"].map(DEFAULT_2022_ROUND_NUMS).fillna(
                    pd.to_numeric(df_2022.get("round_num"), errors="coerce")
                )
                logger.info("Rebuilt %d 2022 FastF1 rows across %d circuits.", len(df_2022), df_2022["circuit_key"].nunique())
                return df_2022
        except Exception as exc:
            logger.warning("Offline 2022 FastF1 rebuild failed (%s); falling back to existing 2022 rows.", exc)
        finally:
            try:
                fastf1.Cache.offline_mode(False)
            except Exception:
                pass

    if existing_weekend_path.exists():
        prev = pd.read_parquet(existing_weekend_path)
        prev_2022 = prev[prev["year"] == 2022].copy()
        if len(prev_2022) > 0:
            prev_2022["circuit_key"] = prev_2022["circuit_key"].astype(str).map(canonicalize_circuit_key)
            return prev_2022
    return pd.DataFrame()


def _merge_cached_corner_speeds(combined: pd.DataFrame, corner_speeds_path: Path) -> pd.DataFrame:
    """Merge cached OpenF1 corner speeds onto 2023+ rows without overwriting 2022 FastF1 values."""
    if not corner_speeds_path.exists() or len(combined) == 0:
        return combined
    cs_df = pd.read_parquet(corner_speeds_path)
    avail_cs = [c for c in _CORNER_SPEED_COLS if c in cs_df.columns]
    if not avail_cs or not {"year", "circuit_key", "Driver"}.issubset(cs_df.columns):
        return combined

    cs_clean = cs_df[["year", "circuit_key", "Driver"] + avail_cs].copy()
    cs_clean["year"] = pd.to_numeric(cs_clean["year"], errors="coerce")
    cs_clean = cs_clean.dropna(subset=["year"]).copy()
    cs_clean["year"] = cs_clean["year"].astype(int)
    cs_clean = cs_clean[cs_clean["year"] >= 2023].copy()
    if len(cs_clean) == 0:
        return combined

    cs_clean["circuit_key"] = cs_clean["circuit_key"].astype(str).map(canonicalize_circuit_key)
    cs_clean["Driver"] = cs_clean["Driver"].astype(str)
    cs_clean = cs_clean.drop_duplicates(subset=["year", "circuit_key", "Driver"])

    out = combined.copy()
    out["year"] = pd.to_numeric(out["year"], errors="coerce").astype(int)
    out["circuit_key"] = out["circuit_key"].astype(str).map(canonicalize_circuit_key)
    out["Driver"] = out["Driver"].astype(str)

    rename_cs = {c: f"{c}__of1cs" for c in avail_cs}
    out = out.merge(
        cs_clean.rename(columns=rename_cs),
        on=["year", "circuit_key", "Driver"],
        how="left",
    )
    is_openf1_era = out["year"] >= 2023
    for col in avail_cs:
        src_col = f"{col}__of1cs"
        if col not in out.columns:
            out[col] = np.nan
        # Fill 2023+ nulls only; never touch 2022 FastF1 values
        filled = out.loc[is_openf1_era, col].combine_first(out.loc[is_openf1_era, src_col])
        out.loc[is_openf1_era, col] = filled
    return out.drop(columns=list(rename_cs.values()))


def _attach_causal_circuit_fingerprints(
    combined: pd.DataFrame,
    openf1_cache_dir: Path,
) -> pd.DataFrame:
    """Chronologically forward-fill 2022 FastF1 fingerprints and fill unseen circuits from cached maps."""
    out = combined.sort_values(["year", "round_num", "circuit_key", "Driver"]).reset_index(drop=True)
    for col in _TRACK_FP_COLS:
        if col in out.columns:
            out[col] = out.groupby("circuit_key", sort=False)[col].ffill()

    # For circuits never run in 2022 FastF1, fill remaining nulls from cached OpenF1 circuit_map_v1 JSONs
    cached_fps: dict[str, dict[str, float]] = {}
    if openf1_cache_dir.exists():
        for p in sorted(openf1_cache_dir.glob("circuit_map_v1_*.json")):
            try:
                payload = json.loads(p.read_text(encoding="utf-8"))
                fp = payload.get("fingerprint") or {}
                raw_ck = payload.get("circuitKey") or p.stem.replace("circuit_map_v1_", "")
                ck = canonicalize_circuit_key(str(raw_ck))
                if isinstance(fp, dict):
                    cached_fps[ck] = {k: float(v) for k, v in fp.items() if k in _TRACK_FP_COLS and v is not None}
            except Exception:
                continue

    if cached_fps:
        for col in _TRACK_FP_COLS:
            fp_map = {ck: vals[col] for ck, vals in cached_fps.items() if col in vals}
            if fp_map:
                mapped = out["circuit_key"].map(fp_map)
                if col in out.columns:
                    out[col] = out[col].combine_first(mapped)
                else:
                    out[col] = mapped
    return out


def merge_and_save_weekend_dataset(
    openf1_df: pd.DataFrame,
    *,
    weekend_out_path: Path,
    corner_speeds_path: Path,
    openf1_cache_dir: Path,
) -> pd.DataFrame:
    """Merge 2022 FastF1 + 2023-2026 OpenF1 + corner speeds + hierarchical priors."""
    df_2022 = _load_or_rebuild_2022_fastf1(weekend_out_path)
    frames = [f for f in (df_2022, openf1_df) if len(f) > 0]
    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined["circuit_key"] = combined["circuit_key"].astype(str).map(canonicalize_circuit_key)
    combined = combined.drop_duplicates(subset=["year", "circuit_key", "Driver"], keep="last").reset_index(drop=True)

    # Ensure corner delta columns exist consistently
    for col in _CORNER_SPEED_COLS:
        if col not in combined.columns:
            combined[col] = np.nan

    combined = _merge_cached_corner_speeds(combined, corner_speeds_path)
    combined = _attach_causal_circuit_fingerprints(combined, openf1_cache_dir)
    combined = compute_hierarchical_features(combined)

    weekend_out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(weekend_out_path, index=False)
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="Build full 2023-2026 OpenF1 Grand Prix dataset")
    parser.add_argument("--years", nargs="+", type=int, default=[2023, 2024, 2025, 2026])
    args = parser.parse_args()

    client = OpenF1Client(min_interval=0.55)
    out_path = PATHS.processed_dir / "f1_openf1_2023_2026.parquet"
    weekend_path = PATHS.processed_dir / "f1_weekend_dataset.parquet"
    corner_speeds_path = PATHS.processed_dir / "openf1_driver_corner_speeds.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    for yr in args.years:
        logger.info("=== Building %d OpenF1 Season ===", yr)
        sdf = build_openf1_season(client, yr)
        if len(sdf) > 0:
            frames.append(sdf)
            combined_of1 = pd.concat(frames, ignore_index=True)
            combined_of1.to_parquet(out_path, index=False)
            logger.info(
                "Checkpoint saved: %d rows across %d weekends -> %s",
                len(combined_of1),
                combined_of1.groupby(["year", "circuit_key"]).ngroups,
                out_path,
            )

    if frames:
        full_of1 = pd.concat(frames, ignore_index=True)
        merged = merge_and_save_weekend_dataset(
            full_of1,
            weekend_out_path=weekend_path,
            corner_speeds_path=corner_speeds_path,
            openf1_cache_dir=client.cache_dir,
        )
        logger.info(
            "Merged full weekend dataset: %d rows across %d weekends -> %s",
            len(merged),
            merged.groupby(["year", "circuit_key"]).ngroups,
            weekend_path,
        )


if __name__ == "__main__":
    main()
