"""Cross-era & track-evolution normalization (deltas relative to session median)."""

from __future__ import annotations

import numpy as np
import pandas as pd


# Mapping from raw session column -> normalized delta column name
RAW_TO_DELTA_MAP: dict[str, str] = {
    "quali_pace": "quali_pace_delta",
    "best_lap": "best_lap_delta",
    "best_s1": "s1_delta",
    "best_s2": "s2_delta",
    "best_s3": "s3_delta",
    "theoretical_best": "theoretical_best_delta",
    "long_run_pace": "long_run_pace_delta",
    "tire_deg_slope": "tire_deg_slope_delta",
    "long_run_consistency": "long_run_consistency_delta",
    "speed_trap_kmh": "speed_trap_delta",
    "top_speed_kmh": "top_speed_delta",
    "full_throttle_pct": "full_throttle_pct_delta",
}

# Columns that are ALREADY normalized per-corner relative to session median
PRE_NORMALIZED_DELTAS: tuple[str, ...] = (
    "slow_corner_delta",
    "medium_corner_delta",
    "fast_corner_delta",
)


def normalize_session_deltas(session_df: pd.DataFrame) -> pd.DataFrame:
    """Express all session performance features as deltas relative to session median.

    Sign conventions:
      - Time deltas (seconds): driver - session_median (negative = faster).
      - Speed / throttle deltas (km/h or fraction): driver - session_median (positive = faster).
    """
    if session_df is None or len(session_df) == 0:
        return pd.DataFrame(columns=["Driver"])

    df = session_df.copy()
    keep_cols = ["Driver"] + ([c for c in ("Team", "long_run_laps", "n_clean_laps") if c in df.columns])
    out = df[keep_cols].copy()

    for raw_col, delta_col in RAW_TO_DELTA_MAP.items():
        if raw_col in df.columns:
            vals = pd.to_numeric(df[raw_col], errors="coerce")
            med = vals.median(skipna=True)
            out[delta_col] = vals - med if np.isfinite(med) else np.nan
        else:
            out[delta_col] = np.nan

    for col in PRE_NORMALIZED_DELTAS:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            # Re-center to exact 0 median across drivers for strict cross-era invariance
            med = vals.median(skipna=True)
            out[col] = vals - med if np.isfinite(med) else np.nan
        else:
            out[col] = np.nan

    return out


def aggregate_session_features(
    session_dfs: dict[str, pd.DataFrame],
    session_weights: dict[str, float],
) -> pd.DataFrame:
    """Combine normalized driver deltas across available practice sessions using weighted averages.

    Handles missing sessions (e.g., FP3 delayed -> automatically renormalizes FP1+FP2 weights)
    and drivers who missed a single session or had no long run in FP3 (falls back to FP2 long run).
    """
    available = {k: v for k, v in session_dfs.items() if v is not None and len(v) > 0}
    if not available:
        return pd.DataFrame(columns=["Driver"])

    # Determine all drivers and metadata
    all_drivers = sorted(
        {str(d) for df in available.values() for d in df["Driver"].dropna().unique()}
    )
    delta_cols = list(RAW_TO_DELTA_MAP.values()) + list(PRE_NORMALIZED_DELTAS)

    # Track driver's team from latest available session
    ordered_codes = sorted(
        available.keys(),
        key=lambda c: session_weights.get(c, 0.1),
        reverse=True,
    )
    team_map: dict[str, str] = {}
    for code in ordered_codes:
        df = available[code]
        if "Team" in df.columns:
            for _, r in df.iterrows():
                drv = str(r["Driver"])
                if drv not in team_map and str(r.get("Team", "")).strip():
                    team_map[drv] = str(r["Team"])

    # Index each session by Driver for fast lookup
    indexed = {code: df.drop_duplicates("Driver").set_index("Driver") for code, df in available.items()}

    rows: list[dict[str, object]] = []
    for drv in all_drivers:
        row: dict[str, object] = {
            "Driver": drv,
            "Team": team_map.get(drv, ""),
            "sessions_used": ",".join(sorted(available.keys())),
            "n_sessions_used": len(available),
        }

        for col in delta_cols:
            num = 0.0
            den = 0.0
            for code, idf in indexed.items():
                if drv in idf.index and col in idf.columns:
                    val = idf.loc[drv, col]
                    if pd.notna(val) and np.isfinite(float(val)):
                        # Race long runs happen primarily in FP2; boost FP2 weight slightly for long_run_*
                        w = float(session_weights.get(code, 0.15))
                        if col.startswith(("long_run_", "tire_deg_")) and code == "FP2":
                            w *= 1.5
                        num += w * float(val)
                        den += w
            row[col] = num / den if den > 0 else np.nan

        # Total clean laps across sessions
        total_laps = 0.0
        total_lr_laps = 0.0
        for code, idf in indexed.items():
            if drv in idf.index:
                if "n_clean_laps" in idf.columns and pd.notna(idf.loc[drv, "n_clean_laps"]):
                    total_laps += float(idf.loc[drv, "n_clean_laps"])
                if "long_run_laps" in idf.columns and pd.notna(idf.loc[drv, "long_run_laps"]):
                    total_lr_laps += float(idf.loc[drv, "long_run_laps"])
        row["total_fp_laps"] = total_laps
        row["total_long_run_laps"] = total_lr_laps
        rows.append(row)

    agg = pd.DataFrame(rows)
    # Final re-centering so aggregated weekend deltas are zero-median across the grid
    for col in delta_cols:
        if col in agg.columns and agg[col].notna().any():
            agg[col] = agg[col] - agg[col].median(skipna=True)
    return agg
