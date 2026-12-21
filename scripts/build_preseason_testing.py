"""Build 2022-2026 Bahrain Pre-Season Testing feature table (strictly no F1TV creds).

Sources:
  - 2022: FastF1 mirror Bahrain Test 2 (Day 1, Day 2, Day 3; telemetry=False, weather=False, messages=False).
  - 2023: OpenF1 meeting_key=1140 (session_key=9222, 7763, 7764).
  - 2024: OpenF1 meeting_key=1228 (session_key=9462, 9463, 9464).
  - 2025: OpenF1 meeting_key=1253 (session_key=9683, 9684, 9685).
  - 2026: OpenF1 meeting_key=1304 (11465, 11466, 11467 Test 1)
          & meeting_key=1305 (11470, 11469, 11468 Test 2).

All testing laps pass through the exact same normalization & stint pipeline used
for race weekends (`extract_stint_features(..., year=year)` + `normalize_session_deltas(...)`),
producing both constructor-level (`Driver="__TEAM__"`) and driver-level summaries in
`data/processed/preseason_testing_features.parquet`.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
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

from f1_predictor.config import PATHS  # noqa: E402
from f1_predictor.data.fastf1_loader import FastF1Loader  # noqa: E402
from f1_predictor.data.openf1_client import OpenF1Client  # noqa: E402
from f1_predictor.features.hierarchical import resolve_constructor_lineage  # noqa: E402
from f1_predictor.features.normalize import normalize_session_deltas  # noqa: E402
from f1_predictor.features.stints import extract_stint_features  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Locked Bahrain pre-season test session manifests (free-tier OpenF1 + FastF1 mirror)
OPENF1_TEST_MANIFEST: dict[int, list[dict[str, Any]]] = {
    2023: [
        {"test_id": 1, "day_num": 1, "meeting_key": 1140, "session_key": 9222, "day_weight": 0.20},
        {"test_id": 1, "day_num": 2, "meeting_key": 1140, "session_key": 7763, "day_weight": 0.30},
        {"test_id": 1, "day_num": 3, "meeting_key": 1140, "session_key": 7764, "day_weight": 0.50},
    ],
    2024: [
        {"test_id": 1, "day_num": 1, "meeting_key": 1228, "session_key": 9462, "day_weight": 0.20},
        {"test_id": 1, "day_num": 2, "meeting_key": 1228, "session_key": 9463, "day_weight": 0.30},
        {"test_id": 1, "day_num": 3, "meeting_key": 1228, "session_key": 9464, "day_weight": 0.50},
    ],
    2025: [
        {"test_id": 1, "day_num": 1, "meeting_key": 1253, "session_key": 9683, "day_weight": 0.20},
        {"test_id": 1, "day_num": 2, "meeting_key": 1253, "session_key": 9684, "day_weight": 0.30},
        {"test_id": 1, "day_num": 3, "meeting_key": 1253, "session_key": 9685, "day_weight": 0.50},
    ],
    2026: [
        # Test 1 pooled at 0.25 total weight; Test 2 carries 0.75 recency weight
        {"test_id": 1, "day_num": 1, "meeting_key": 1304, "session_key": 11465, "day_weight": 0.06},
        {"test_id": 1, "day_num": 2, "meeting_key": 1304, "session_key": 11466, "day_weight": 0.08},
        {"test_id": 1, "day_num": 3, "meeting_key": 1304, "session_key": 11467, "day_weight": 0.11},
        {"test_id": 2, "day_num": 1, "meeting_key": 1305, "session_key": 11470, "day_weight": 0.15},
        {"test_id": 2, "day_num": 2, "meeting_key": 1305, "session_key": 11469, "day_weight": 0.22},
        {"test_id": 2, "day_num": 3, "meeting_key": 1305, "session_key": 11468, "day_weight": 0.38},
    ],
}

FASTF1_2022_DAY_WEIGHTS: dict[int, float] = {1: 0.20, 2: 0.30, 3: 0.50}

# Static reserve/test driver -> team fallback (used only when session lacks Team metadata)
_RESERVE_DRIVER_TEAM_FALLBACK: dict[tuple[int, str], str] = {
    (2022, "FIT"): "Haas F1 Team",
    (2022, "MAG"): "Haas F1 Team",
    (2023, "DRU"): "Aston Martin",
    (2024, "BEA"): "Ferrari",
    (2025, "LIN"): "Racing Bulls",
    (2026, "LIN"): "Racing Bulls",
}

_DRY_VALID_COMPOUNDS: frozenset[str] = frozenset({"SOFT", "MEDIUM", "HARD"})
_WET_COMPOUNDS: frozenset[str] = frozenset({"INTERMEDIATE", "WET"})


def _is_valid_team(val: object) -> bool:
    if val is None or pd.isna(val):
        return False
    s = str(val).strip()
    return bool(s) and s.lower() not in {"nan", "none", "null", "<na>", "unknown"}


def sanitize_testing_compounds(laps_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Normalize testing tyre compounds cleanly without dropping prototype/unknown teams.

    - Maps ``TEST_UNKNOWN``, empty, ``NONE``, ``NAN`` -> ``"UNKNOWN"``.
    - Filters out ``INTERMEDIATE`` / ``WET`` laps from dry pace extraction when dry laps exist.
    Returns ``(dry_laps_df, compound_counts_dict)``.
    """
    if laps_df is None or len(laps_df) == 0:
        return pd.DataFrame(), {}

    df = laps_df.copy()
    if "Compound" not in df.columns:
        df["Compound"] = "UNKNOWN"

    raw_comp = df["Compound"].fillna("UNKNOWN").astype(str).str.strip().str.upper()
    counts = {str(k): int(v) for k, v in raw_comp.value_counts().items()}

    # Normalize prototype/blank labels to UNKNOWN so stints.py handles them cleanly
    mapped = raw_comp.where(
        raw_comp.isin(_DRY_VALID_COMPOUNDS | _WET_COMPOUNDS),
        other="UNKNOWN",
    )
    df["Compound"] = mapped

    # Drop wet/inter laps only when dry/unknown laps exist so wet checks never poison slick deltas
    dry_mask = ~mapped.isin(_WET_COMPOUNDS)
    if dry_mask.any():
        df = df.loc[dry_mask].copy()
    return df, counts


def build_roster_team_lookup(weekend_dataset_path: Path | None = None) -> dict[tuple[int, str], str]:
    """Build ``(year, Driver) -> Team`` lookup from race weekend dataset for empty testing Team fields."""
    lookup = dict(_RESERVE_DRIVER_TEAM_FALLBACK)
    ds_path = weekend_dataset_path or (PATHS.processed_dir / "f1_weekend_dataset.parquet")
    if ds_path.exists():
        wdf = pd.read_parquet(ds_path, columns=["year", "round_num", "Driver", "Team"])
        wdf = wdf.sort_values(["year", "round_num", "Driver"])
        for _, row in wdf.drop_duplicates(subset=["year", "Driver"], keep="first").iterrows():
            yr = int(row["year"])
            drv = str(row["Driver"]).strip()
            tm = row.get("Team")
            if drv and _is_valid_team(tm):
                lookup.setdefault((yr, drv), str(tm).strip())
    return lookup


def assign_testing_teams_and_lineages(
    df: pd.DataFrame,
    year: int,
    roster_lookup: dict[tuple[int, str], str],
) -> pd.DataFrame:
    """Populate missing ``Team`` values and resolve canonical ``constructor_lineage_id``."""
    out = df.copy()
    teams: list[str] = []
    lineages: list[str] = []
    for _, row in out.iterrows():
        drv = str(row.get("Driver", "")).strip()
        raw_tm = row.get("Team", "")
        if _is_valid_team(raw_tm):
            tm = str(raw_tm).strip()
        else:
            tm = roster_lookup.get((int(year), drv), "")
        lin, _ = resolve_constructor_lineage(tm, drv)
        teams.append(tm)
        lineages.append(lin)
    out["Team"] = teams
    out["constructor_lineage_id"] = lineages
    return out


def _weighted_nanmean(vals: np.ndarray, weights: np.ndarray) -> float:
    mask = np.isfinite(vals) & np.isfinite(weights) & (weights > 0.0)
    if not mask.any():
        return float("nan")
    w = weights[mask]
    return float(np.dot(vals[mask], w) / np.sum(w))


def _zscore_series(s: pd.Series) -> pd.Series:
    vals = pd.to_numeric(s, errors="coerce")
    valid = vals.dropna()
    if len(valid) < 2:
        return pd.Series(0.0, index=s.index, dtype=float).where(vals.notna(), np.nan)
    sd = float(valid.std(ddof=0))
    if not np.isfinite(sd) or sd <= 1e-9:
        return pd.Series(0.0, index=s.index, dtype=float).where(vals.notna(), np.nan)
    return (vals - float(valid.mean())) / sd


def _count_total_laps_per_driver(raw_laps: pd.DataFrame) -> pd.Series:
    """Count total completed/started testing laps per driver across raw normalized laps."""
    if raw_laps is None or len(raw_laps) == 0 or "Driver" not in raw_laps.columns:
        return pd.Series(dtype=float)
    tmp = raw_laps.copy()
    tmp["Driver"] = tmp["Driver"].astype(str).str.strip()
    if "LapNumber" in tmp.columns and tmp["LapNumber"].notna().any():
        # Count distinct valid LapNumber rows per driver (handles duplicate timing emits)
        return tmp.groupby("Driver")["LapNumber"].nunique(dropna=True).astype(float)
    return tmp.groupby("Driver").size().astype(float)


def extract_testing_day_features(
    raw_laps: pd.DataFrame,
    *,
    year: int,
    test_id: int,
    day_num: int,
    day_weight: float,
    source: str,
    roster_lookup: dict[tuple[int, str], str],
    session_key: int | None = None,
    meeting_key: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run unified race-weekend stint + normalization pipeline on one Bahrain test day."""
    if raw_laps is None or len(raw_laps) == 0:
        return pd.DataFrame(), {"rows": 0}

    laps_with_team = assign_testing_teams_and_lineages(raw_laps, year, roster_lookup)
    total_laps_map = _count_total_laps_per_driver(laps_with_team)
    dry_laps, comp_counts = sanitize_testing_compounds(laps_with_team)

    # Extract stint features using exact race-weekend fuel burn (0.059 / 0.045), compound offsets, EB deg
    stint_df = extract_stint_features(dry_laps, year=int(year), is_sprint_race=False)
    if len(stint_df) == 0:
        return pd.DataFrame(), {"rows": len(raw_laps), "compounds": comp_counts, "drivers_with_stints": 0}

    norm_df = normalize_session_deltas(stint_df)
    norm_df = assign_testing_teams_and_lineages(norm_df, year, roster_lookup)

    # Keep total raw laps (reliability/mileage) separately from clean flying laps
    norm_df["day_total_laps"] = norm_df["Driver"].map(total_laps_map).fillna(0.0)
    norm_df["day_clean_laps"] = pd.to_numeric(norm_df.get("n_clean_laps"), errors="coerce").fillna(0.0)
    norm_df["day_long_run_laps"] = pd.to_numeric(norm_df.get("long_run_laps"), errors="coerce").fillna(0.0)
    norm_df["day_best_lap_raw"] = norm_df["Driver"].map(
        stint_df.drop_duplicates("Driver").set_index("Driver")["best_lap"]
    )
    norm_df["day_speed_trap_raw"] = norm_df["Driver"].map(
        stint_df.drop_duplicates("Driver").set_index("Driver")["speed_trap_kmh"]
    )
    norm_df["year"] = int(year)
    norm_df["test_id"] = int(test_id)
    norm_df["day_num"] = int(day_num)
    norm_df["day_weight"] = float(day_weight)
    norm_df["source"] = str(source)
    norm_df["session_key"] = int(session_key) if session_key is not None else -1
    norm_df["meeting_key"] = int(meeting_key) if meeting_key is not None else -1

    # Also capture total laps for drivers who ran ONLY out-laps / wet laps with zero clean flying laps
    extra_drvs = sorted(set(total_laps_map.index) - set(norm_df["Driver"].astype(str)))
    if extra_drvs:
        extra_rows = []
        for ed in extra_drvs:
            drv_sub = laps_with_team[laps_with_team["Driver"].astype(str).str.strip() == ed]
            tm = str(drv_sub["Team"].iloc[0]) if len(drv_sub) > 0 else ""
            lin = str(drv_sub["constructor_lineage_id"].iloc[0]) if len(drv_sub) > 0 else resolve_constructor_lineage(tm, ed)[0]
            extra_rows.append(
                {
                    "Driver": ed,
                    "Team": tm,
                    "constructor_lineage_id": lin,
                    "day_total_laps": float(total_laps_map.loc[ed]),
                    "day_clean_laps": 0.0,
                    "day_long_run_laps": 0.0,
                    "year": int(year),
                    "test_id": int(test_id),
                    "day_num": int(day_num),
                    "day_weight": float(day_weight),
                    "source": str(source),
                    "session_key": int(session_key) if session_key is not None else -1,
                    "meeting_key": int(meeting_key) if meeting_key is not None else -1,
                }
            )
        norm_df = pd.concat([norm_df, pd.DataFrame(extra_rows)], ignore_index=True, sort=False)

    # Check if any driver has unresolved unknown_* lineage
    unk_drvs = sorted(
        norm_df.loc[norm_df["constructor_lineage_id"].astype(str).str.startswith("unknown_"), "Driver"].unique()
    )
    meta = {
        "year": int(year),
        "test_id": int(test_id),
        "day_num": int(day_num),
        "session_key": session_key,
        "meeting_key": meeting_key,
        "source": source,
        "raw_lap_rows": int(len(raw_laps)),
        "dry_lap_rows": int(len(dry_laps)),
        "n_drivers": int(norm_df["Driver"].nunique()),
        "n_constructors": int(norm_df["constructor_lineage_id"].nunique()),
        "compounds": comp_counts,
        "n_unknown_compound_laps": int(
            sum(v for k, v in comp_counts.items() if k not in _DRY_VALID_COMPOUNDS and k not in _WET_COMPOUNDS)
        ),
        "n_wet_laps_dropped": int(sum(v for k, v in comp_counts.items() if k in _WET_COMPOUNDS)),
        "unresolved_drivers": unk_drvs,
    }
    return norm_df, meta


def aggregate_year_testing_features(day_frames: list[pd.DataFrame], year: int) -> pd.DataFrame:
    """Pool multi-day Bahrain testing features into constructor-level and driver-level tables."""
    if not day_frames:
        return pd.DataFrame()
    all_days = pd.concat(day_frames, ignore_index=True, sort=False)
    all_days = all_days[all_days["year"].astype(int) == int(year)].copy()
    if len(all_days) == 0:
        return pd.DataFrame()

    # Keep only valid resolved constructors
    all_days = all_days[~all_days["constructor_lineage_id"].astype(str).str.startswith("unknown_")].copy()

    def _agg_subset(sub: pd.DataFrame, group_mode: str, test_filter: int | None = None) -> pd.DataFrame:
        sdf = sub if test_filter is None else sub[sub["test_id"].astype(int) == int(test_filter)]
        if len(sdf) == 0:
            return pd.DataFrame()

        n_days = int(sdf[["test_id", "day_num"]].drop_duplicates().shape[0])
        rows: list[dict[str, Any]] = []

        if group_mode == "constructor":
            groups = sdf.groupby("constructor_lineage_id", sort=True)
            for lin, grp in groups:
                # Per-day peak single-lap pace (min across teammates) and speed trap (max across teammates)
                d_keys = []
                d_best = []
                d_quali = []
                d_spd = []
                d_w = []
                for (_, _), dgrp in grp.groupby(["test_id", "day_num"], sort=True):
                    w = float(dgrp["day_weight"].iloc[0])
                    bl = pd.to_numeric(dgrp["best_lap_delta"], errors="coerce").dropna()
                    qp = pd.to_numeric(dgrp["quali_pace_delta"], errors="coerce").dropna()
                    sp = pd.to_numeric(dgrp["speed_trap_delta"], errors="coerce").dropna()
                    d_keys.append(1)
                    d_w.append(w)
                    d_best.append(float(bl.min()) if len(bl) > 0 else np.nan)
                    d_quali.append(float(qp.min()) if len(qp) > 0 else np.nan)
                    d_spd.append(float(sp.max()) if len(sp) > 0 else np.nan)

                dw_arr = np.asarray(d_w, dtype=float)
                lr_laps = pd.to_numeric(grp["day_long_run_laps"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                row_w = pd.to_numeric(grp["day_weight"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                lr_w = row_w * np.maximum(lr_laps, 0.0)

                team_label = grp["Team"].replace("", np.nan).dropna()
                tm_str = str(team_label.iloc[0]) if len(team_label) > 0 else str(lin)
                rows.append(
                    {
                        "year": int(year),
                        "level": "constructor",
                        "constructor_lineage_id": str(lin),
                        "Driver": "__TEAM__",
                        "Team": tm_str,
                        "n_days_active": int(len(d_keys)),
                        "n_days_total": n_days,
                        "n_drivers_run": int(grp["Driver"].nunique()),
                        "test_best_lap_pct_delta": _weighted_nanmean(np.asarray(d_best, dtype=float), dw_arr),
                        "test_quali_pace_pct_delta": _weighted_nanmean(np.asarray(d_quali, dtype=float), dw_arr),
                        "test_long_run_pace_pct_delta": _weighted_nanmean(
                            pd.to_numeric(grp["long_run_pace_delta"], errors="coerce").to_numpy(dtype=float), lr_w
                        ),
                        "test_tire_deg_delta": _weighted_nanmean(
                            pd.to_numeric(grp["tire_deg_slope_delta"], errors="coerce").to_numpy(dtype=float), lr_w
                        ),
                        "test_consistency_pct_delta": _weighted_nanmean(
                            pd.to_numeric(grp["long_run_consistency_delta"], errors="coerce").to_numpy(dtype=float),
                            lr_w,
                        ),
                        "test_speed_trap_delta": _weighted_nanmean(np.asarray(d_spd, dtype=float), dw_arr),
                        "test_total_laps": float(pd.to_numeric(grp["day_total_laps"], errors="coerce").fillna(0.0).sum()),
                        "test_clean_laps": float(pd.to_numeric(grp["day_clean_laps"], errors="coerce").fillna(0.0).sum()),
                        "test_long_run_laps": float(np.sum(lr_laps)),
                    }
                )
        else:
            groups = sdf.groupby(["constructor_lineage_id", "Driver"], sort=True)
            for (lin, drv), grp in groups:
                dw_arr = pd.to_numeric(grp["day_weight"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                lr_laps = pd.to_numeric(grp["day_long_run_laps"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                lr_w = dw_arr * np.maximum(lr_laps, 0.0)
                team_label = grp["Team"].replace("", np.nan).dropna()
                tm_str = str(team_label.iloc[0]) if len(team_label) > 0 else str(lin)
                rows.append(
                    {
                        "year": int(year),
                        "level": "driver",
                        "constructor_lineage_id": str(lin),
                        "Driver": str(drv),
                        "Team": tm_str,
                        "n_days_active": int(grp[["test_id", "day_num"]].drop_duplicates().shape[0]),
                        "n_days_total": n_days,
                        "n_drivers_run": 1,
                        "test_best_lap_pct_delta": _weighted_nanmean(
                            pd.to_numeric(grp["best_lap_delta"], errors="coerce").to_numpy(dtype=float), dw_arr
                        ),
                        "test_quali_pace_pct_delta": _weighted_nanmean(
                            pd.to_numeric(grp["quali_pace_delta"], errors="coerce").to_numpy(dtype=float), dw_arr
                        ),
                        "test_long_run_pace_pct_delta": _weighted_nanmean(
                            pd.to_numeric(grp["long_run_pace_delta"], errors="coerce").to_numpy(dtype=float), lr_w
                        ),
                        "test_tire_deg_delta": _weighted_nanmean(
                            pd.to_numeric(grp["tire_deg_slope_delta"], errors="coerce").to_numpy(dtype=float), lr_w
                        ),
                        "test_consistency_pct_delta": _weighted_nanmean(
                            pd.to_numeric(grp["long_run_consistency_delta"], errors="coerce").to_numpy(dtype=float),
                            lr_w,
                        ),
                        "test_speed_trap_delta": _weighted_nanmean(
                            pd.to_numeric(grp["speed_trap_delta"], errors="coerce").to_numpy(dtype=float), dw_arr
                        ),
                        "test_total_laps": float(pd.to_numeric(grp["day_total_laps"], errors="coerce").fillna(0.0).sum()),
                        "test_clean_laps": float(pd.to_numeric(grp["day_clean_laps"], errors="coerce").fillna(0.0).sum()),
                        "test_long_run_laps": float(np.sum(lr_laps)),
                    }
                )

        out_df = pd.DataFrame(rows)
        if len(out_df) == 0:
            return out_df

        # Re-center delta columns cleanly to field median within year/level so pooled deltas stay zero-anchored
        center_cols = (
            "test_best_lap_pct_delta",
            "test_quali_pace_pct_delta",
            "test_long_run_pace_pct_delta",
            "test_tire_deg_delta",
            "test_consistency_pct_delta",
            "test_speed_trap_delta",
        )
        for col in center_cols:
            vals = pd.to_numeric(out_df[col], errors="coerce")
            if vals.notna().any():
                out_df[col] = vals - float(vals.median(skipna=True))

        out_df["test_laps_z"] = _zscore_series(out_df["test_total_laps"])
        out_df["test_has_long_run"] = out_df["test_long_run_pace_pct_delta"].notna()
        return out_df

    con_df = _agg_subset(all_days, "constructor", test_filter=None)
    drv_df = _agg_subset(all_days, "driver", test_filter=None)

    # Track Test 1 and Test 2 separately for multi-test years (2026)
    test_ids = sorted(int(t) for t in all_days["test_id"].unique())
    for tid in test_ids:
        if len(test_ids) == 1:
            break
        suffix = f"_t{tid}"
        c_t = _agg_subset(all_days, "constructor", test_filter=tid)
        if len(c_t) > 0:
            c_t = c_t[
                [
                    "constructor_lineage_id",
                    "test_best_lap_pct_delta",
                    "test_long_run_pace_pct_delta",
                    "test_speed_trap_delta",
                    "test_total_laps",
                ]
            ].rename(
                columns={
                    "test_best_lap_pct_delta": f"test_best_lap_pct_delta{suffix}",
                    "test_long_run_pace_pct_delta": f"test_long_run_pace_pct_delta{suffix}",
                    "test_speed_trap_delta": f"test_speed_trap_delta{suffix}",
                    "test_total_laps": f"test_total_laps{suffix}",
                }
            )
            con_df = con_df.merge(c_t, on="constructor_lineage_id", how="left")

        d_t = _agg_subset(all_days, "driver", test_filter=tid)
        if len(d_t) > 0:
            d_t = d_t[
                [
                    "constructor_lineage_id",
                    "Driver",
                    "test_best_lap_pct_delta",
                    "test_long_run_pace_pct_delta",
                    "test_speed_trap_delta",
                    "test_total_laps",
                ]
            ].rename(
                columns={
                    "test_best_lap_pct_delta": f"test_best_lap_pct_delta{suffix}",
                    "test_long_run_pace_pct_delta": f"test_long_run_pace_pct_delta{suffix}",
                    "test_speed_trap_delta": f"test_speed_trap_delta{suffix}",
                    "test_total_laps": f"test_total_laps{suffix}",
                }
            )
            drv_df = drv_df.merge(d_t, on=["constructor_lineage_id", "Driver"], how="left")

    # Add driver-vs-team offset diagnostic
    if len(con_df) > 0 and len(drv_df) > 0:
        t_bl = con_df.set_index("constructor_lineage_id")["test_best_lap_pct_delta"]
        t_lr = con_df.set_index("constructor_lineage_id")["test_long_run_pace_pct_delta"]
        drv_df["test_driver_vs_team_best_lap_delta"] = drv_df["test_best_lap_pct_delta"] - drv_df[
            "constructor_lineage_id"
        ].map(t_bl)
        drv_df["test_driver_vs_team_long_run_delta"] = drv_df["test_long_run_pace_pct_delta"] - drv_df[
            "constructor_lineage_id"
        ].map(t_lr)

    combined = pd.concat([con_df, drv_df], ignore_index=True, sort=False)
    return combined.sort_values(["year", "level", "constructor_lineage_id", "Driver"]).reset_index(drop=True)


def fetch_2022_fastf1_testing(roster_lookup: dict[tuple[int, str], str]) -> tuple[list[pd.DataFrame], list[dict[str, Any]]]:
    """Fetch 2022 Bahrain Pre-Season Test 2 (Days 1-3) from FastF1 mirror without F1TV creds."""
    fastf1.Cache.configure(cache_dir=str(PATHS.cache_dir))
    logging.getLogger("fastf1").setLevel(logging.WARNING)
    day_frames: list[pd.DataFrame] = []
    meta_list: list[dict[str, Any]] = []

    for day_num in (1, 2, 3):
        t0 = time.time()
        logger.info("[2022 FastF1] Loading Bahrain Test 2 Day %d...", day_num)
        sess = fastf1.get_testing_session(2022, 2, day_num)
        sess.load(laps=True, telemetry=False, weather=False, messages=False)
        raw_laps = FastF1Loader.extract_normalized_laps(sess)
        day_df, meta = extract_testing_day_features(
            raw_laps,
            year=2022,
            test_id=2,
            day_num=day_num,
            day_weight=FASTF1_2022_DAY_WEIGHTS[day_num],
            source="fastf1",
            roster_lookup=roster_lookup,
        )
        meta["elapsed_s"] = round(time.time() - t0, 2)
        if len(day_df) > 0:
            day_frames.append(day_df)
        meta_list.append(meta)
        logger.info(
            "[2022 FastF1 D%d] %d raw laps -> %d drivers / %d teams (unknown_comp=%d, unresolved=%s, %.1fs)",
            day_num,
            meta.get("raw_lap_rows", 0),
            meta.get("n_drivers", 0),
            meta.get("n_constructors", 0),
            meta.get("n_unknown_compound_laps", 0),
            meta.get("unresolved_drivers", []),
            meta["elapsed_s"],
        )
    return day_frames, meta_list


def fetch_openf1_testing(
    years: list[int],
    roster_lookup: dict[tuple[int, str], str],
    *,
    min_interval: float = 0.75,
) -> tuple[list[pd.DataFrame], list[dict[str, Any]]]:
    """Fetch 2023-2026 Bahrain Pre-Season Testing sessions from OpenF1 (cached & paced)."""
    client = OpenF1Client(min_interval=min_interval)
    day_frames: list[pd.DataFrame] = []
    meta_list: list[dict[str, Any]] = []

    for yr in years:
        manifest = OPENF1_TEST_MANIFEST.get(int(yr), [])
        for entry in manifest:
            sk = int(entry["session_key"])
            mk = int(entry["meeting_key"])
            tid = int(entry["test_id"])
            day_num = int(entry["day_num"])
            dw = float(entry["day_weight"])
            t0 = time.time()
            logger.info("[%d OpenF1] Fetching T%d Day %d (mk=%d, sk=%d)...", yr, tid, day_num, mk, sk)
            drvs = client.get_drivers(sk)
            laps = client.get_laps(sk)
            stints = client.get_stints(sk)
            raw_laps = client.normalize_openf1_laps(laps, stints, drvs)

            day_df, meta = extract_testing_day_features(
                raw_laps,
                year=int(yr),
                test_id=tid,
                day_num=day_num,
                day_weight=dw,
                source="openf1",
                roster_lookup=roster_lookup,
                session_key=sk,
                meeting_key=mk,
            )
            meta["elapsed_s"] = round(time.time() - t0, 2)
            if len(day_df) > 0:
                day_frames.append(day_df)
            meta_list.append(meta)
            logger.info(
                "[%d OpenF1 T%d D%d sk=%d] %d raw laps -> %d drivers / %d teams (unknown_comp=%d, wet_drop=%d, unresolved=%s, %.1fs)",
                yr,
                tid,
                day_num,
                sk,
                meta.get("raw_lap_rows", 0),
                meta.get("n_drivers", 0),
                meta.get("n_constructors", 0),
                meta.get("n_unknown_compound_laps", 0),
                meta.get("n_wet_laps_dropped", 0),
                meta.get("unresolved_drivers", []),
                meta["elapsed_s"],
            )
    return day_frames, meta_list


def build_preseason_testing_dataset(
    *,
    years: tuple[int, ...] = (2022, 2023, 2024, 2025, 2026),
    min_interval: float = 0.75,
    output_path: Path | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    roster_lookup = build_roster_team_lookup()
    all_day_frames: list[pd.DataFrame] = []
    all_meta: list[dict[str, Any]] = []

    if 2022 in years:
        f22, m22 = fetch_2022_fastf1_testing(roster_lookup)
        all_day_frames.extend(f22)
        all_meta.extend(m22)

    openf1_years = [int(y) for y in years if int(y) >= 2023]
    if openf1_years:
        fo, mo = fetch_openf1_testing(openf1_years, roster_lookup, min_interval=min_interval)
        all_day_frames.extend(fo)
        all_meta.extend(mo)

    year_tables: list[pd.DataFrame] = []
    for yr in sorted(years):
        yt = aggregate_year_testing_features(all_day_frames, int(yr))
        if len(yt) > 0:
            year_tables.append(yt)

    if not year_tables:
        raise RuntimeError("No pre-season testing features extracted for requested years.")

    final_df = pd.concat(year_tables, ignore_index=True, sort=False)
    out_p = output_path or (PATHS.processed_dir / "preseason_testing_features.parquet")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_parquet(out_p, index=False)
    logger.info(
        "Saved %d rows (%d constructor rows, %d driver rows) -> %s",
        len(final_df),
        int((final_df["level"] == "constructor").sum()),
        int((final_df["level"] == "driver").sum()),
        out_p,
    )
    return final_df, all_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 2022-2026 Bahrain Pre-Season Testing features")
    parser.add_argument("--years", nargs="+", type=int, default=[2022, 2023, 2024, 2025, 2026])
    parser.add_argument("--min-interval", type=float, default=0.75)
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args()

    out_path = Path(args.output) if args.output else None
    df, meta = build_preseason_testing_dataset(
        years=tuple(int(y) for y in args.years),
        min_interval=float(args.min_interval),
        output_path=out_path,
    )

    print("\n=== Pre-Season Testing Coverage Summary ===")
    for yr in sorted(df["year"].unique()):
        csub = df[(df["year"] == yr) & (df["level"] == "constructor")]
        dsub = df[(df["year"] == yr) & (df["level"] == "driver")]
        print(
            f"  {yr}: constructors={len(csub)} (lr_ok={int(csub['test_long_run_pace_pct_delta'].notna().sum())}, "
            f"spd_ok={int(csub['test_speed_trap_delta'].notna().sum())}, "
            f"laps={int(csub['test_total_laps'].sum())}) | "
            f"drivers={len(dsub)} (lr_ok={int(dsub['test_long_run_pace_pct_delta'].notna().sum())})"
        )

    c26 = df[(df["year"] == 2026) & (df["level"] == "constructor")].sort_values("test_long_run_pace_pct_delta")
    if len(c26) > 0:
        cols = [
            "constructor_lineage_id",
            "test_long_run_pace_pct_delta",
            "test_best_lap_pct_delta",
            "test_tire_deg_delta",
            "test_speed_trap_delta",
            "test_total_laps",
            "test_laps_z",
            "test_long_run_pace_pct_delta_t1",
            "test_long_run_pace_pct_delta_t2",
            "test_total_laps_t1",
            "test_total_laps_t2",
        ]
        avail = [c for c in cols if c in c26.columns]
        print("\n=== 2026 Bahrain Testing Constructor Table (sorted by long-run pace) ===")
        print(c26[avail].round(3).to_string(index=False))

    # Write lightweight metadata json next to artifacts only? No, keep meta saved under data/openf1_cache
    meta_path = PATHS.root / "data" / "openf1_cache" / "preseason_testing_ingest_meta.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
