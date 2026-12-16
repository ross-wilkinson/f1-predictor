"""Build full 2023-2026 OpenF1 free-tier Grand Prix dataset with leakage-free Sprint weekend integration.

Implements the Sprint Weekend Strategy:
  - Standard weekends: FP1 + FP2 + FP3 -> predict Main Qualifying & Main Race.
  - 2024-2026 Sprint weekends (FP1 -> SQ -> Sprint -> Main Q -> Main Race):
      * Main Qualifying uses FP1 + Sprint Quali + Sprint Race (all occur strictly before Main Q).
      * Main Race uses FP1 + Sprint Quali + Sprint Race (+ Main Q in post-Quali mode).
  - 2023 Sprint weekends (FP1 -> Main Q -> SQ -> Sprint -> Main Race):
      * Main Qualifying uses FP1 only (zero future leakage from Saturday Sprint).
      * Main Race uses FP1 + Sprint Shootout + Sprint Race (+ Main Q in post-Quali mode).

All HTTP responses are permanently cached in data/openf1_cache/ with polite pacing so re-runs
complete in seconds. Writes incremental checkpoints after every season.
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from f1_predictor.config import PATHS
from f1_predictor.data.openf1_client import OpenF1Client, OpenF1Error

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _slug_circuit(name: str) -> str:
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


def _extract_session_driver_stats(
    laps_df: pd.DataFrame,
    stints_df: pd.DataFrame,
    drivers_df: pd.DataFrame,
    *,
    is_sprint_race: bool = False,
) -> pd.DataFrame:
    """Compute clean quali-sim pace, sector splits, speed traps, and long-run/deg stats per driver."""
    if len(laps_df) == 0 or len(drivers_df) == 0:
        return pd.DataFrame()

    drv_map: dict[int, tuple[str, str]] = {}
    for _, r in drivers_df.iterrows():
        if pd.notna(r.get("driver_number")):
            dn = int(r["driver_number"])
            drv_map[dn] = (str(r.get("name_acronym", dn)), str(r.get("team_name", "")))

    stint_lookup: dict[tuple[int, int], tuple[int, str]] = {}
    if len(stints_df) > 0:
        for _, srow in stints_df.iterrows():
            dn = srow.get("driver_number")
            ls = srow.get("lap_start")
            le = srow.get("lap_end")
            sn = srow.get("stint_number", 1)
            cp = str(srow.get("compound", "UNKNOWN")).upper()
            if pd.notna(dn) and pd.notna(ls) and pd.notna(le):
                for li in range(int(ls), int(le) + 1):
                    stint_lookup[(int(dn), li)] = (int(sn), cp)

    df = laps_df.copy()
    df["driver_number"] = pd.to_numeric(df["driver_number"], errors="coerce")
    df["lap_number"] = pd.to_numeric(df.get("lap_number"), errors="coerce")
    df["lap_duration"] = pd.to_numeric(df.get("lap_duration"), errors="coerce")
    df["duration_sector_1"] = pd.to_numeric(df.get("duration_sector_1"), errors="coerce")
    df["duration_sector_2"] = pd.to_numeric(df.get("duration_sector_2"), errors="coerce")
    df["duration_sector_3"] = pd.to_numeric(df.get("duration_sector_3"), errors="coerce")
    df["st_speed"] = pd.to_numeric(df.get("st_speed"), errors="coerce")
    df = df.dropna(subset=["driver_number", "lap_duration"]).copy()
    if "is_pit_out_lap" in df.columns:
        df = df[~df["is_pit_out_lap"].fillna(False).astype(bool)]
    if len(df) == 0:
        return pd.DataFrame()

    # Drop extreme slow/safety-car/in-lap outliers (> 108% of session median fastest)
    session_min = float(df["lap_duration"].quantile(0.05))
    df = df[(df["lap_duration"] >= max(50.0, session_min * 0.94)) & (df["lap_duration"] <= session_min * 1.12)].copy()
    if is_sprint_race and "lap_number" in df.columns:
        # Exclude standing-start Lap 1 from race pace & tyre deg slopes
        df = df[df["lap_number"] >= 2].copy()
    if len(df) == 0:
        return pd.DataFrame()

    stint_ids = []
    compounds = []
    for dn, ln in zip(df["driver_number"].astype(int), df["lap_number"].fillna(-1).astype(int)):
        sn, cp = stint_lookup.get((dn, ln), (1, "UNKNOWN"))
        stint_ids.append(sn)
        compounds.append(cp)
    df["stint"] = stint_ids
    df["compound"] = compounds

    rows: list[dict[str, Any]] = []
    for dn_raw, grp in df.groupby("driver_number"):
        dn = int(dn_raw)
        drv_code, team = drv_map.get(dn, (str(dn), ""))
        best_lap = float(grp["lap_duration"].min())
        s1 = float(grp["duration_sector_1"].min()) if grp["duration_sector_1"].notna().any() else np.nan
        s2 = float(grp["duration_sector_2"].min()) if grp["duration_sector_2"].notna().any() else np.nan
        s3 = float(grp["duration_sector_3"].min()) if grp["duration_sector_3"].notna().any() else np.nan
        theo = (s1 + s2 + s3) if np.isfinite(s1) and np.isfinite(s2) and np.isfinite(s3) else best_lap
        trap = float(grp["st_speed"].quantile(0.95)) if grp["st_speed"].notna().any() else np.nan

        # Short-run / quali-sim pace: fastest clean lap on SOFT (or overall best if no softs)
        softs = grp[grp["compound"] == "SOFT"]
        quali_pace = float(softs["lap_duration"].min()) if len(softs) > 0 else best_lap

        # Long-run race stint: >= 5 consecutive clean timed laps in same stint (or full Sprint race!)
        lr_paces: list[float] = []
        lr_slopes: list[float] = []
        lr_cons: list[float] = []
        lr_laps = 0
        for _, sgrp in grp.groupby("stint"):
            sgrp = sgrp.sort_values("lap_number")
            if len(sgrp) < 5:
                continue
            med_s = float(sgrp["lap_duration"].median())
            clean = sgrp[sgrp["lap_duration"] <= med_s * 1.035]
            if len(clean) < 5:
                continue
            t_vals = clean["lap_duration"].to_numpy(dtype=float)
            x_idx = np.arange(len(t_vals), dtype=float)
            lr_paces.append(float(np.median(t_vals)))
            lr_cons.append(float(np.std(t_vals)))
            lr_laps += len(clean)
            if len(t_vals) >= 5:
                slope = float(np.polyfit(x_idx, t_vals, 1)[0])
                if -0.4 <= slope <= 0.8:
                    lr_slopes.append(slope)

        rows.append(
            {
                "Driver": drv_code,
                "DriverNumber": dn,
                "Team": team,
                "best_lap": best_lap,
                "quali_pace": quali_pace,
                "theoretical_best": theo,
                "s1": s1,
                "s2": s2,
                "s3": s3,
                "speed_trap": trap,
                "long_run_pace": float(np.mean(lr_paces)) if lr_paces else np.nan,
                "tire_deg_slope": float(np.mean(lr_slopes)) if lr_slopes else np.nan,
                "long_run_consistency": float(np.mean(lr_cons)) if lr_cons else np.nan,
                "n_laps": int(len(grp)),
                "n_lr_laps": int(lr_laps),
            }
        )

    out = pd.DataFrame(rows)
    if len(out) == 0:
        return out

    # Cross-era session-median centering (eliminates regulation, tyre & fuel-baseline shifts)
    for col, dcol in (
        ("best_lap", "best_lap_delta"),
        ("quali_pace", "quali_pace_delta"),
        ("theoretical_best", "theoretical_best_delta"),
        ("s1", "s1_delta"),
        ("s2", "s2_delta"),
        ("s3", "s3_delta"),
        ("speed_trap", "speed_trap_delta"),
        ("long_run_pace", "long_run_pace_delta"),
        ("tire_deg_slope", "tire_deg_slope_delta"),
        ("long_run_consistency", "long_run_consistency_delta"),
    ):
        if out[col].notna().sum() >= 3:
            med = float(out[col].median())
            out[dcol] = out[col] - med
        else:
            out[dcol] = np.nan
    return out


def _fetch_session_result_pos(client: OpenF1Client, session_key: int, drivers_df: pd.DataFrame) -> dict[str, float]:
    res = client._get("session_result", {"session_key": session_key})
    if not res:
        return {}
    dmap = {
        int(r["driver_number"]): str(r.get("name_acronym", r["driver_number"]))
        for _, r in drivers_df.iterrows()
        if pd.notna(r.get("driver_number"))
    }
    pos_map: dict[str, float] = {}
    max_p = 0
    missing: list[str] = []
    for item in res:
        dn = item.get("driver_number")
        if dn is None:
            continue
        code = dmap.get(int(dn), str(dn))
        p = item.get("position")
        if p is not None and np.isfinite(float(p)):
            pos_map[code] = float(p)
            max_p = max(max_p, int(p))
        else:
            missing.append(code)
    for off, code in enumerate(missing, start=1):
        pos_map[code] = float(max_p + off)
    return pos_map


def build_openf1_season(client: OpenF1Client, year: int) -> pd.DataFrame:
    sessions = client.get_sessions(year)
    if len(sessions) == 0:
        return pd.DataFrame()

    sessions = sessions.copy()
    sessions["ts_start"] = pd.to_datetime(sessions.get("date_start"), utc=True, errors="coerce")
    all_rows: list[pd.DataFrame] = []

    for mkey, mgrp in sessions.groupby("meeting_key", sort=False):
        mgrp = mgrp.sort_values("ts_start")
        snames = set(mgrp["session_name"].astype(str))
        if "Qualifying" not in snames or "Race" not in snames:
            continue  # skip pre-season testing or incomplete future events

        q_row = mgrp[mgrp["session_name"] == "Qualifying"].iloc[-1]
        r_row = mgrp[mgrp["session_name"] == "Race"].iloc[-1]
        q_key = int(q_row["session_key"])
        r_key = int(r_row["session_key"])
        q_ts = q_row["ts_start"]
        r_ts = r_row["ts_start"]

        circuit_short = str(q_row.get("circuit_short_name") or q_row.get("location") or mkey)
        ckey = _slug_circuit(circuit_short)
        country = str(q_row.get("country_name", circuit_short))
        event_name = f"{country} Grand Prix"
        is_sprint = "Sprint" in snames
        wk_fmt = "sprint" if is_sprint else "standard"

        # Fetch targets first; skip future 2026 races that haven't happened yet (no race result!)
        try:
            q_drivers = client.get_drivers(q_key)
            q_res_raw = client._get("session_result", {"session_key": q_key})
            r_res_raw = client._get("session_result", {"session_key": r_key})
        except OpenF1Error as exc:
            logger.warning("Skipping %s %s (%s)", year, event_name, exc)
            continue
        if not q_res_raw or not r_res_raw:
            logger.info("Skipping %s %s (no completed Q/R results yet)", year, event_name)
            continue

        # Target tables
        q_targets = client.fetch_qualifying_targets(year, circuit_short) if False else None
        # Build targets directly from session_key so duplicate circuit names in same country never collide
        q_dmap = {
            int(r["driver_number"]): (str(r.get("name_acronym", r["driver_number"])), str(r.get("team_name", "")))
            for _, r in q_drivers.iterrows()
            if pd.notna(r.get("driver_number"))
        }
        q_t_rows = []
        for item in q_res_raw:
            dn = int(item["driver_number"])
            code, tm = q_dmap.get(dn, (str(dn), ""))
            dur = item.get("duration")
            best_q = np.nan
            if isinstance(dur, list):
                vt = [float(x) for x in dur if x is not None and np.isfinite(float(x)) and float(x) > 0]
                if vt:
                    best_q = min(vt)
            elif dur is not None and np.isfinite(float(dur)):
                best_q = float(dur)
            q_t_rows.append(
                {
                    "Driver": code,
                    "Team": tm,
                    "quali_position": pd.to_numeric(item.get("position"), errors="coerce"),
                    "quali_best_time": best_q,
                }
            )
        q_tdf = pd.DataFrame(q_t_rows)
        if len(q_tdf) == 0:
            continue
        if q_tdf["quali_best_time"].notna().any():
            med_q = float(q_tdf["quali_best_time"].median())
            q_tdf["quali_time_delta"] = q_tdf["quali_best_time"] - med_q
        else:
            q_tdf["quali_time_delta"] = np.nan

        r_drivers = client.get_drivers(r_key)
        r_dmap = {
            int(r["driver_number"]): str(r.get("name_acronym", r["driver_number"]))
            for _, r in r_drivers.iterrows()
            if pd.notna(r.get("driver_number"))
        }
        r_t_rows = []
        for item in r_res_raw:
            dn = int(item["driver_number"])
            code = r_dmap.get(dn, str(dn))
            pos = pd.to_numeric(item.get("position"), errors="coerce")
            dnf = bool(item.get("dnf", False))
            dns = bool(item.get("dns", False))
            dsq = bool(item.get("dsq", False))
            r_t_rows.append(
                {
                    "Driver": code,
                    "race_position": pos,
                    "race_status": "DNF" if dnf else ("DNS" if dns else ("DSQ" if dsq else "Finished")),
                }
            )
        r_tdf = pd.DataFrame(r_t_rows)
        if len(r_tdf) > 0 and r_tdf["race_position"].isna().any():
            max_p = int(r_tdf["race_position"].max(skipna=True)) if r_tdf["race_position"].notna().any() else 0
            for off, idx in enumerate(r_tdf[r_tdf["race_position"].isna()].index, start=1):
                r_tdf.loc[idx, "race_position"] = float(max_p + off)

        # Gather all pre-Race input sessions (FP1/FP2/FP3 + Sprint Quali/Shootout + Sprint Race)
        pre_quali_frames: list[pd.DataFrame] = []
        pre_race_frames: list[pd.DataFrame] = []
        sessions_used: list[str] = []
        sq_pos_map: dict[str, float] = {}
        sr_pos_map: dict[str, float] = {}
        sq_pace_map: dict[str, float] = {}
        sr_lr_map: dict[str, float] = {}
        sr_deg_map: dict[str, float] = {}
        sr_cons_map: dict[str, float] = {}

        code_map = {
            "Practice 1": "FP1",
            "Practice 2": "FP2",
            "Practice 3": "FP3",
            "Sprint Qualifying": "SQ",
            "Sprint Shootout": "SQ",
            "Sprint": "S",
        }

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
                s_stints = client.get_stints(sk)
            except OpenF1Error:
                continue
            stats = _extract_session_driver_stats(s_laps, s_stints, s_drv, is_sprint_race=(scode == "S"))
            if len(stats) == 0:
                continue
            sessions_used.append(scode)
            pre_race_frames.append(stats)
            if before_q:
                pre_quali_frames.append(stats)

            if scode == "SQ":
                sq_pos_map = _fetch_session_result_pos(client, sk, s_drv)
                for _, sr in stats.iterrows():
                    if pd.notna(sr.get("quali_pace_delta")):
                        sq_pace_map[str(sr["Driver"])] = float(sr["quali_pace_delta"])
            elif scode == "S":
                sr_pos_map = _fetch_session_result_pos(client, sk, s_drv)
                for _, sr in stats.iterrows():
                    drv = str(sr["Driver"])
                    if pd.notna(sr.get("long_run_pace_delta")):
                        sr_lr_map[drv] = float(sr["long_run_pace_delta"])
                    if pd.notna(sr.get("tire_deg_slope_delta")):
                        sr_deg_map[drv] = float(sr["tire_deg_slope_delta"])
                    if pd.notna(sr.get("long_run_consistency_delta")):
                        sr_cons_map[drv] = float(sr["long_run_consistency_delta"])

        if not pre_race_frames:
            continue

        # Aggregate pre-Quali features (strictly zero leakage!) & pre-Race features (including Sprint Race!)
        pq_cat = pd.concat(pre_quali_frames if pre_quali_frames else pre_race_frames, ignore_index=True)
        pr_cat = pd.concat(pre_race_frames, ignore_index=True)

        mean_cols = [
            "quali_pace_delta",
            "best_lap_delta",
            "theoretical_best_delta",
            "s1_delta",
            "s2_delta",
            "s3_delta",
            "speed_trap_delta",
        ]
        pq_agg = pq_cat.groupby("Driver", as_index=False)[mean_cols].mean()
        pr_lr = pr_cat.groupby("Driver", as_index=False)[
            ["long_run_pace_delta", "tire_deg_slope_delta", "long_run_consistency_delta"]
        ].mean()
        pr_laps = pr_cat.groupby("Driver", as_index=False)[["n_laps", "n_lr_laps"]].sum().rename(
            columns={"n_laps": "total_fp_laps", "n_lr_laps": "total_long_run_laps"}
        )

        wk = (
            q_tdf.merge(r_tdf, on="Driver", how="outer")
            .merge(pq_agg, on="Driver", how="left")
            .merge(pr_lr, on="Driver", how="left")
            .merge(pr_laps, on="Driver", how="left")
        )
        # Prefer genuine Sprint Race competitive long-run / deg metrics when available!
        if sr_lr_map:
            wk["sprint_race_pos"] = wk["Driver"].map(sr_pos_map)
            wk["sprint_quali_pos"] = wk["Driver"].map(sq_pos_map)
            wk["sprint_quali_pace_delta"] = wk["Driver"].map(sq_pace_map)
            wk["long_run_pace_delta"] = wk["Driver"].map(sr_lr_map).combine_first(wk["long_run_pace_delta"])
            wk["tire_deg_slope_delta"] = wk["Driver"].map(sr_deg_map).combine_first(wk["tire_deg_slope_delta"])
            wk["long_run_consistency_delta"] = wk["Driver"].map(sr_cons_map).combine_first(wk["long_run_consistency_delta"])
        else:
            wk["sprint_race_pos"] = np.nan
            wk["sprint_quali_pos"] = np.nan
            wk["sprint_quali_pace_delta"] = np.nan

        wk["year"] = int(year)
        wk["circuit_key"] = ckey
        wk["event_name"] = event_name
        wk["weekend_format"] = wk_fmt
        wk["sessions_used"] = ",".join(sessions_used)
        all_rows.append(wk)
        logger.info(
            "  [%d] %-24s (%-8s) sessions=%-18s drivers=%d",
            year,
            event_name,
            wk_fmt,
            ",".join(sessions_used),
            len(wk),
        )

    return pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build full 2023-2026 OpenF1 Grand Prix dataset")
    parser.add_argument("--years", nargs="+", type=int, default=[2023, 2024, 2025, 2026])
    args = parser.parse_args()

    client = OpenF1Client(min_interval=0.55)
    out_path = PATHS.processed_dir / "f1_openf1_2023_2026.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    for yr in args.years:
        logger.info("=== Pulling %d OpenF1 Season ===", yr)
        sdf = build_openf1_season(client, yr)
        if len(sdf) > 0:
            frames.append(sdf)
            combined = pd.concat(frames, ignore_index=True)
            combined.to_parquet(out_path, index=False)
            logger.info(
                "Checkpoint saved: %d rows across %d weekends -> %s",
                len(combined),
                combined.groupby(["year", "circuit_key"]).ngroups,
                out_path,
            )


if __name__ == "__main__":
    main()
