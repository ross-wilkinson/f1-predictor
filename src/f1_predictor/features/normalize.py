"""Cross-era & track-evolution normalization (% of session median best_lap & anchor centering)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from f1_predictor.config import (
    NIGHT_CIRCUITS,
    WORKFLOW_CONFIG,
    WorkflowConfig,
    canonicalize_circuit_key,
)

# Mapping from raw session column -> normalized delta column name
RAW_TO_DELTA_MAP: dict[str, str] = {
    "quali_pace": "quali_pace_delta",
    "best_lap": "best_lap_delta",
    "best_s1": "s1_delta",
    "best_s2": "s2_delta",
    "best_s3": "s3_delta",
    "theoretical_best": "theoretical_best_delta",
    "ideal_lap_gap": "ideal_lap_gap_delta",
    "long_run_pace": "long_run_pace_delta",
    "tire_deg_slope": "tire_deg_slope_delta",
    "long_run_consistency": "long_run_consistency_delta",
    "speed_trap_kmh": "speed_trap_delta",
    "top_speed_kmh": "top_speed_delta",
    "full_throttle_pct": "full_throttle_pct_delta",
}

# Columns expressed as % of session median best_lap (100 * delta / ref_lap_sec)
# Note: `tire_deg_slope_delta` is also scaled as %/lap so 65s vs 105s circuits share an invariant scale.
LAP_TIME_PCT_RAW_COLS: frozenset[str] = frozenset(
    {
        "quali_pace",
        "best_lap",
        "best_s1",
        "best_s2",
        "best_s3",
        "theoretical_best",
        "ideal_lap_gap",
        "long_run_pace",
        "long_run_consistency",
        "tire_deg_slope",
    }
)

# Full-lap pace features whose sparse subsets (<85% coverage) anchor to full-grid `best_lap`
_PACE_ANCHOR_RAW_COLS: frozenset[str] = frozenset(
    {
        "quali_pace",
        "best_lap",
        "theoretical_best",
        "long_run_pace",
    }
)

_SECTOR_ANCHOR_RAW_COLS: frozenset[str] = frozenset({"best_s1", "best_s2", "best_s3"})

_PACE_ANCHOR_DELTA_COLS: frozenset[str] = frozenset(
    {
        "quali_pace_delta",
        "best_lap_delta",
        "theoretical_best_delta",
        "long_run_pace_delta",
    }
)

_SPARSE_SUBSET_THRESHOLD: float = 0.85

# Columns that are ALREADY normalized per-corner relative to session median
PRE_NORMALIZED_DELTAS: tuple[str, ...] = (
    "slow_corner_delta",
    "medium_corner_delta",
    "fast_corner_delta",
)


def _resolve_ref_lap_seconds(df: pd.DataFrame) -> float:
    """Resolve session reference lap time (median best_lap, with pace fallbacks)."""
    for col in ("best_lap", "quali_pace", "long_run_pace"):
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            vals = vals[vals > 0.0]
            if len(vals) > 0:
                med = float(vals.median())
                if np.isfinite(med) and med > 0.0:
                    return med
    return 100.0


def normalize_session_deltas(session_df: pd.DataFrame) -> pd.DataFrame:
    """Express session performance features relative to full-grid session baselines.

    Sign & unit conventions:
      - Lap-time, sector, consistency, and degradation deltas: expressed in ``%`` of
        session median ``best_lap`` (``100.0 * (vals - center) / ref_lap_sec``, negative = faster;
        ``tire_deg_slope_delta`` in ``%/lap``).
      - Speed / throttle deltas (km/h or fraction): ``driver - session_median`` (positive = faster).
      - Subsample bias fix: when a pace feature has ``< 85%`` driver coverage, its centering
        reference is anchored to the full-grid ``best_lap`` offset of that subset rather
        than naively centering a skewed fast/slow subset to ``0.0``.
    """
    if session_df is None or len(session_df) == 0:
        return pd.DataFrame(columns=["Driver"])

    df = session_df.copy()
    keep_cols = ["Driver"] + ([c for c in ("Team", "long_run_laps", "n_clean_laps") if c in df.columns])
    out = df[keep_cols].copy()

    ref_lap_sec = _resolve_ref_lap_seconds(df)
    n_total = max(len(df), 1)

    anchor_delta_pct: pd.Series | None = None
    for anchor_col in ("best_lap", "quali_pace"):
        if anchor_col in df.columns:
            avals = pd.to_numeric(df[anchor_col], errors="coerce")
            if avals.notna().any():
                amed = float(avals.median(skipna=True))
                if np.isfinite(amed):
                    anchor_delta_pct = 100.0 * (avals - amed) / ref_lap_sec
                    break

    for raw_col, delta_col in RAW_TO_DELTA_MAP.items():
        if raw_col not in df.columns:
            out[delta_col] = np.nan
            continue

        vals = pd.to_numeric(df[raw_col], errors="coerce")
        valid_mask = vals.notna()
        n_valid = int(valid_mask.sum())
        if n_valid == 0:
            out[delta_col] = np.nan
            continue

        coverage = float(n_valid) / float(n_total)
        med = float(vals.median(skipna=True))

        if raw_col in LAP_TIME_PCT_RAW_COLS:
            delta_pct = 100.0 * (vals - med) / ref_lap_sec
            if coverage < _SPARSE_SUBSET_THRESHOLD and anchor_delta_pct is not None:
                both_ok = valid_mask & anchor_delta_pct.notna()
                if both_ok.any():
                    anchor_shift = float(anchor_delta_pct.loc[both_ok].median())
                    if raw_col in _PACE_ANCHOR_RAW_COLS:
                        delta_pct = delta_pct + anchor_shift
                    elif raw_col in _SECTOR_ANCHOR_RAW_COLS and med > 0.0:
                        sector_share = float(np.clip(med / ref_lap_sec, 0.1, 0.6))
                        delta_pct = delta_pct + sector_share * anchor_shift
            out[delta_col] = delta_pct
        else:
            out[delta_col] = vals - med if np.isfinite(med) else np.nan

    for col in PRE_NORMALIZED_DELTAS:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            n_valid = int(vals.notna().sum())
            if n_valid == 0:
                out[col] = np.nan
            elif float(n_valid) / float(n_total) >= _SPARSE_SUBSET_THRESHOLD:
                med = float(vals.median(skipna=True))
                out[col] = vals - med if np.isfinite(med) else np.nan
            else:
                out[col] = vals
        else:
            out[col] = np.nan

    return out


def resolve_session_weights(
    *,
    circuit_key: str = "",
    year: int | None = None,
    is_sprint: bool = False,
    stage: str = "gp",
    cfg: WorkflowConfig = WORKFLOW_CONFIG,
) -> dict[str, float]:
    """Resolve regime-aware session weights (day/night circuits & 2022-2023 vs 2024+ Sprints)."""
    if is_sprint:
        if year is not None and int(year) <= 2023 and stage in ("pre_quali", "quali", "sprint"):
            return dict(cfg.sprint_2022_2023_pre_quali_weights)
        if stage == "sprint":
            return dict(cfg.sprint_early_weights)
        return dict(cfg.sprint_gp_weights)

    canon = canonicalize_circuit_key(circuit_key) if circuit_key else ""
    if canon in NIGHT_CIRCUITS:
        return dict(cfg.night_session_weights)
    return dict(cfg.standard_session_weights)


def aggregate_session_features(
    session_dfs: dict[str, pd.DataFrame],
    session_weights: dict[str, float] | None = None,
    *,
    circuit_key: str = "",
    year: int | None = None,
    is_sprint: bool = False,
    stage: str = "gp",
    cfg: WorkflowConfig = WORKFLOW_CONFIG,
) -> pd.DataFrame:
    """Combine normalized driver deltas across available sessions using regime-aware weights.

    Automatically applies ``WORKFLOW_CONFIG.night_session_weights`` for ``NIGHT_CIRCUITS``,
    enforces ``FP1: 1.0`` for ``year <= 2023`` Sprint pre-quali (never leaking post-Q SQ/S),
    and avoids re-centering sparse (<85%) features to ``0.0``.
    """
    available = {k: v for k, v in session_dfs.items() if v is not None and len(v) > 0}
    if is_sprint and year is not None and int(year) <= 2023 and stage in ("pre_quali", "quali", "sprint"):
        available = {"FP1": available["FP1"]} if "FP1" in available else {}
    if not available:
        return pd.DataFrame(columns=["Driver"])

    resolved_weights = (
        dict(session_weights)
        if session_weights is not None
        else resolve_session_weights(
            circuit_key=circuit_key,
            year=year,
            is_sprint=is_sprint,
            stage=stage,
            cfg=cfg,
        )
    )

    all_drivers = sorted(
        {str(d) for df in available.values() for d in df["Driver"].dropna().unique()}
    )
    delta_cols = list(RAW_TO_DELTA_MAP.values()) + list(PRE_NORMALIZED_DELTAS)

    ordered_codes = sorted(
        available.keys(),
        key=lambda c: resolved_weights.get(c, 0.1),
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
                        w = float(resolved_weights.get(code, 0.15))
                        if col.startswith(("long_run_", "tire_deg_")) and code == "FP2":
                            w *= 1.5
                        num += w * float(val)
                        den += w
            row[col] = num / den if den > 0 else np.nan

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
    n_grid = max(len(agg), 1)
    anchor_col = (
        "best_lap_delta"
        if "best_lap_delta" in agg.columns and agg["best_lap_delta"].notna().any()
        else ("quali_pace_delta" if "quali_pace_delta" in agg.columns and agg["quali_pace_delta"].notna().any() else None)
    )

    # Re-center full-coverage columns; anchor sparse pace subsets without pulling them to 0.0
    for col in delta_cols:
        if col not in agg.columns or not agg[col].notna().any():
            continue
        valid_m = agg[col].notna()
        coverage = float(valid_m.sum()) / float(n_grid)
        if coverage >= _SPARSE_SUBSET_THRESHOLD:
            agg[col] = agg[col] - agg[col].median(skipna=True)
        elif col in _PACE_ANCHOR_DELTA_COLS and anchor_col is not None and col != anchor_col:
            both_m = valid_m & agg[anchor_col].notna()
            if both_m.any():
                anchor_target = float(agg.loc[both_m, anchor_col].median())
                agg[col] = agg[col] - float(agg.loc[valid_m, col].median()) + anchor_target
    return agg
