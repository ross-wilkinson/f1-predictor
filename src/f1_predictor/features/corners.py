"""Corner regime segmentation (Slow / Medium / Fast) and track-layout fingerprinting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from f1_predictor.config import CORNER_CONFIG, CornerConfig


@dataclass
class CornerRegimeResult:
    """Outputs of corner regime segmentation for a single session."""

    corner_catalog: pd.DataFrame
    driver_features: pd.DataFrame
    track_fingerprint: dict[str, float]


def classify_corner_speed(
    min_apex_kmh: float,
    cfg: CornerConfig = CORNER_CONFIG,
) -> str:
    """Classify a corner into slow (<130 km/h), medium (130-210), or fast (>210)."""
    if min_apex_kmh < cfg.slow_max_kmh:
        return "slow"
    if min_apex_kmh <= cfg.medium_max_kmh:
        return "medium"
    return "fast"


def _slice_corner_min_speed(
    tel: pd.DataFrame,
    apex_distance: float,
    window_m: float,
    min_samples: int,
) -> float:
    """Extract minimum speed within ±window_m of a corner apex."""
    d = tel["Distance"].to_numpy()
    s = tel["Speed"].to_numpy()
    mask = (d >= apex_distance - window_m) & (d <= apex_distance + window_m)
    if int(mask.sum()) < min_samples:
        # Fallback: widen slightly if telemetry sampling is sparse on a fast section
        mask = (d >= apex_distance - window_m * 1.5) & (d <= apex_distance + window_m * 1.5)
    if int(mask.sum()) == 0:
        return float("nan")
    return float(np.nanmin(s[mask]))


def extract_corner_and_speed_features(
    corners_df: pd.DataFrame,
    driver_telemetry: dict[str, list[pd.DataFrame]],
    track_length_m: float,
    cfg: CornerConfig = CORNER_CONFIG,
) -> CornerRegimeResult:
    """Segment telemetry around every CircuitInfo corner and compute driver regime speeds.

    1. For each driver and each corner apex, slices ±window_m from representative fast laps
       and records the driver's best (max across representative laps) minimum apex speed.
    2. Classifies each corner at the track level using the session median apex speed across
       all drivers so every driver is evaluated on identical Slow/Medium/Fast corner sets.
    3. Computes per-corner deltas relative to the corner's session median, then averages
       within each regime (handling any single missing corner cleanly without baseline bias).
    4. Builds a track-layout fingerprint (fraction of slow/medium/fast corners, straight
       fraction, corners per km) for hierarchical/interaction pooled models.
    """
    if len(corners_df) == 0 or not driver_telemetry:
        return CornerRegimeResult(
            corner_catalog=pd.DataFrame(),
            driver_features=pd.DataFrame(columns=["Driver"]),
            track_fingerprint={
                "pct_slow_corners": np.nan,
                "pct_medium_corners": np.nan,
                "pct_fast_corners": np.nan,
                "straight_fraction": np.nan,
                "corners_per_km": np.nan,
                "n_corners": 0.0,
                "mean_apex_speed_kmh": np.nan,
            },
        )

    # Step 1: Collect (Driver, CornerId) -> best minimum apex speed & lap-wide telemetry metrics
    corner_records: list[dict[str, object]] = []
    driver_lap_metrics: dict[str, dict[str, float]] = {}

    for drv, tel_list in driver_telemetry.items():
        top_speeds: list[float] = []
        full_throttle_pcts: list[float] = []
        straight_fracs: list[float] = []

        for tel in tel_list:
            spd = tel["Speed"].to_numpy()
            if len(spd) > 0:
                top_speeds.append(float(np.nanpercentile(spd, 99.5)))
            if "Throttle" in tel.columns:
                thr = pd.to_numeric(tel["Throttle"], errors="coerce").to_numpy()
                valid_thr = thr[np.isfinite(thr)]
                if len(valid_thr) > 0:
                    full_throttle_pcts.append(float(np.mean(valid_thr >= 95.0)))
                    straight_fracs.append(
                        float(np.mean((valid_thr >= 95.0) & (spd[: len(valid_thr)] >= 240.0)))
                    )

        driver_lap_metrics[drv] = {
            "top_speed_kmh": float(np.nanmax(top_speeds)) if top_speeds else np.nan,
            "full_throttle_pct": float(np.nanmean(full_throttle_pcts))
            if full_throttle_pcts
            else np.nan,
            "straight_frac_lap": float(np.nanmean(straight_fracs)) if straight_fracs else np.nan,
        }

        for _, crow in corners_df.iterrows():
            cid = str(crow["CornerId"])
            dist = float(crow["Distance"])
            lap_min_speeds = [
                _slice_corner_min_speed(tel, dist, cfg.window_meters, cfg.min_samples_in_window)
                for tel in tel_list
            ]
            lap_min_speeds = [v for v in lap_min_speeds if np.isfinite(v)]
            if lap_min_speeds:
                # Best apex speed carried across driver's representative fast laps
                corner_records.append(
                    {
                        "Driver": drv,
                        "CornerId": cid,
                        "Distance": dist,
                        "min_apex_speed_kmh": float(np.max(lap_min_speeds)),
                    }
                )

    rec_df = pd.DataFrame(corner_records)
    if len(rec_df) == 0:
        return CornerRegimeResult(
            corner_catalog=corners_df.copy(),
            driver_features=pd.DataFrame(columns=["Driver"]),
            track_fingerprint={
                "pct_slow_corners": np.nan,
                "pct_medium_corners": np.nan,
                "pct_fast_corners": np.nan,
                "straight_fraction": np.nan,
                "corners_per_km": np.nan,
                "n_corners": float(len(corners_df)),
                "mean_apex_speed_kmh": np.nan,
            },
        )

    # Step 2: Track-level corner classification based on session median apex speed
    corner_stats = (
        rec_df.groupby("CornerId", as_index=False)["min_apex_speed_kmh"]
        .median()
        .rename(columns={"min_apex_speed_kmh": "median_apex_speed_kmh"})
    )
    corner_stats["regime"] = corner_stats["median_apex_speed_kmh"].map(
        lambda v: classify_corner_speed(float(v), cfg)
    )
    corner_catalog = corners_df.merge(corner_stats, on="CornerId", how="left")

    # Step 3: Per-corner delta vs session median, aggregated by regime
    rec_df = rec_df.merge(
        corner_stats[["CornerId", "median_apex_speed_kmh", "regime"]],
        on="CornerId",
        how="left",
    )
    rec_df["corner_speed_delta"] = (
        rec_df["min_apex_speed_kmh"] - rec_df["median_apex_speed_kmh"]
    )

    drv_rows = []
    for drv, grp in rec_df.groupby("Driver"):
        row: dict[str, object] = {"Driver": drv}
        for regime in ("slow", "medium", "fast"):
            sub = grp[grp["regime"] == regime]
            if len(sub) > 0:
                row[f"{regime}_corner_speed_kmh"] = float(sub["min_apex_speed_kmh"].mean())
                row[f"{regime}_corner_delta"] = float(sub["corner_speed_delta"].mean())
            else:
                row[f"{regime}_corner_speed_kmh"] = np.nan
                row[f"{regime}_corner_delta"] = np.nan
        metrics = driver_lap_metrics.get(str(drv), {})
        row["top_speed_kmh"] = metrics.get("top_speed_kmh", np.nan)
        row["full_throttle_pct"] = metrics.get("full_throttle_pct", np.nan)
        drv_rows.append(row)

    driver_features = pd.DataFrame(drv_rows)

    # Step 4: Track-layout fingerprint
    classified = corner_catalog.dropna(subset=["regime"])
    n_cls = max(len(classified), 1)
    counts = classified["regime"].value_counts().to_dict()
    straight_vals = [
        m["straight_frac_lap"]
        for m in driver_lap_metrics.values()
        if np.isfinite(m.get("straight_frac_lap", np.nan))
    ]
    if straight_vals:
        straight_fraction = float(np.median(straight_vals))
    else:
        # Geometric fallback: fraction of track outside ±50m corner windows
        corner_span = min(len(classified) * (2.0 * cfg.window_meters), track_length_m)
        straight_fraction = float(max(0.0, 1.0 - corner_span / max(track_length_m, 1.0)))

    track_fingerprint = {
        "pct_slow_corners": float(counts.get("slow", 0) / n_cls),
        "pct_medium_corners": float(counts.get("medium", 0) / n_cls),
        "pct_fast_corners": float(counts.get("fast", 0) / n_cls),
        "straight_fraction": straight_fraction,
        "corners_per_km": float(len(classified) / max(track_length_m / 1000.0, 0.5)),
        "n_corners": float(len(classified)),
        "mean_apex_speed_kmh": float(classified["median_apex_speed_kmh"].mean())
        if len(classified) > 0
        else np.nan,
    }

    return CornerRegimeResult(
        corner_catalog=corner_catalog,
        driver_features=driver_features,
        track_fingerprint=track_fingerprint,
    )
