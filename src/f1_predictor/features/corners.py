"""Corner regime segmentation (Slow / Medium / Fast) with entry-to-exit bounds and track fingerprinting."""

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


def _build_reference_speed_profile(
    driver_telemetry: dict[str, list[pd.DataFrame]],
    track_length_m: float,
    grid_step_m: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the session-median speed profile on a uniform distance grid."""
    grid = np.arange(0.0, max(track_length_m, 100.0) + grid_step_m, grid_step_m)
    interpolated: list[np.ndarray] = []

    for tel_list in driver_telemetry.values():
        for tel in tel_list:
            d = tel["Distance"].to_numpy(dtype=float)
            s = tel["Speed"].to_numpy(dtype=float)
            valid = np.isfinite(d) & np.isfinite(s)
            if int(valid.sum()) < 15:
                continue
            d_v = d[valid]
            s_v = s[valid]
            order = np.argsort(d_v)
            d_v = d_v[order]
            s_v = s_v[order]
            # Deduplicate monotonic distance before interpolation
            uniq_d, uniq_idx = np.unique(d_v, return_index=True)
            if len(uniq_d) < 15:
                continue
            interp = np.interp(grid, uniq_d, s_v[uniq_idx], left=np.nan, right=np.nan)
            interpolated.append(interp)

    if not interpolated:
        return grid, np.full_like(grid, np.nan)

    stack = np.vstack(interpolated)
    has_val = np.any(np.isfinite(stack), axis=0)
    med_speed = np.full(stack.shape[1], np.nan, dtype=float)
    if np.any(has_val):
        med_speed[has_val] = np.nanmedian(stack[:, has_val], axis=0)
    return grid, med_speed


def compute_corner_bounds(
    corners_df: pd.DataFrame,
    driver_telemetry: dict[str, list[pd.DataFrame]],
    track_length_m: float,
    cfg: CornerConfig = CORNER_CONFIG,
) -> pd.DataFrame:
    """Compute [entry_distance_m, exit_distance_m] bounds for each corner.

    In 'bounded' mode (default):
      1. Clamps each corner's search corridor to non-overlapping Voronoi midpoints between
         adjacent turns so tight chicanes (e.g., Monza T1-T2, T4-T5) never bleed into each other.
      2. Walks backward from the reference speed minimum to find braking/deceleration entry
         (local speed peak) and forward to find acceleration exit (local speed peak), capped
         by max_entry_lookback_m / max_exit_lookahead_m.
      3. Taking each driver's minimum speed within [entry_distance_m, exit_distance_m] captures
         their true minimum corner speed regardless of early-apex vs. late-apex line choice.

    In 'fixed' mode:
      Uses symmetric [Distance - window_meters, Distance + window_meters].
    """
    df = corners_df.sort_values("Distance").reset_index(drop=True).copy()
    n = len(df)
    if n == 0:
        df["entry_distance_m"] = pd.Series(dtype=float)
        df["exit_distance_m"] = pd.Series(dtype=float)
        return df

    distances = df["Distance"].to_numpy(dtype=float)

    if cfg.window_mode == "fixed":
        df["entry_distance_m"] = np.clip(distances - cfg.window_meters, 0.0, track_length_m)
        df["exit_distance_m"] = np.clip(distances + cfg.window_meters, 0.0, track_length_m)
        return df

    grid, ref_speed = _build_reference_speed_profile(driver_telemetry, track_length_m, grid_step_m=5.0)
    has_ref = bool(np.isfinite(ref_speed).sum() >= 20)

    entries = np.empty(n, dtype=float)
    exits = np.empty(n, dtype=float)

    for i in range(n):
        d_i = float(distances[i])
        # Non-overlapping Voronoi limits with adjacent turns
        if i > 0:
            prev_mid = 0.5 * (float(distances[i - 1]) + d_i)
        else:
            prev_mid = max(0.0, d_i - cfg.max_entry_lookback_m)

        if i < n - 1:
            next_mid = 0.5 * (d_i + float(distances[i + 1]))
        else:
            next_mid = min(track_length_m, d_i + cfg.max_exit_lookahead_m)

        left_lim = max(0.0, max(prev_mid, d_i - cfg.max_entry_lookback_m))
        right_lim = min(track_length_m, min(next_mid, d_i + cfg.max_exit_lookahead_m))

        # Handle corners with nearly identical Distance markers (e.g. double-apex markers in CircuitInfo)
        if right_lim - left_lim < 10.0:
            left_lim = max(0.0, d_i - cfg.min_half_width_m)
            right_lim = min(track_length_m, d_i + cfg.min_half_width_m)

        if not has_ref:
            entries[i] = max(left_lim, d_i - cfg.window_meters)
            exits[i] = min(right_lim, d_i + cfg.window_meters)
            continue

        # Locate reference minimum speed near corner marker within the non-overlapping corridor
        apex_search_lo = max(left_lim, d_i - 40.0)
        apex_search_hi = min(right_lim, d_i + 40.0)
        apex_mask = (grid >= apex_search_lo) & (grid <= apex_search_hi) & np.isfinite(ref_speed)
        if not np.any(apex_mask):
            entries[i] = max(left_lim, d_i - cfg.window_meters)
            exits[i] = min(right_lim, d_i + cfg.window_meters)
            continue

        apex_indices = np.where(apex_mask)[0]
        min_idx = int(apex_indices[int(np.argmin(ref_speed[apex_indices]))])
        min_d = float(grid[min_idx])

        # Walk backward from min_idx to left_lim to find braking/entry local maximum
        entry_idx = min_idx
        best_left_spd = float(ref_speed[min_idx])
        k = min_idx - 1
        while k >= 0 and grid[k] >= left_lim:
            spd = float(ref_speed[k])
            if np.isfinite(spd):
                if spd >= best_left_spd - 0.5:
                    if spd > best_left_spd:
                        best_left_spd = spd
                    entry_idx = k
                elif best_left_spd - float(ref_speed[min_idx]) >= 8.0:
                    # We already climbed onto the entry straight and speed dropped again -> stop at peak
                    break
            k -= 1

        # Walk forward from min_idx to right_lim to find acceleration/exit local maximum
        exit_idx = min_idx
        best_right_spd = float(ref_speed[min_idx])
        k = min_idx + 1
        while k < len(grid) and grid[k] <= right_lim:
            spd = float(ref_speed[k])
            if np.isfinite(spd):
                if spd >= best_right_spd - 0.5:
                    if spd > best_right_spd:
                        best_right_spd = spd
                    exit_idx = k
                elif best_right_spd - float(ref_speed[min_idx]) >= 8.0:
                    break
            k += 1

        ent_d = min(float(grid[entry_idx]), max(left_lim, min_d - cfg.min_half_width_m))
        ext_d = max(float(grid[exit_idx]), min(right_lim, min_d + cfg.min_half_width_m))
        entries[i] = max(left_lim, ent_d)
        exits[i] = min(right_lim, ext_d)

    df["entry_distance_m"] = np.round(entries, 1)
    df["exit_distance_m"] = np.round(exits, 1)
    return df


def _slice_corner_min_speed_bounds(
    tel: pd.DataFrame,
    entry_m: float,
    exit_m: float,
    min_samples: int,
) -> float:
    """Extract minimum speed within [entry_m, exit_m] (independent of racing-line apex location)."""
    d = tel["Distance"].to_numpy()
    s = tel["Speed"].to_numpy()
    mask = (d >= entry_m) & (d <= exit_m)
    if int(mask.sum()) < min_samples:
        pad = 15.0
        mask = (d >= entry_m - pad) & (d <= exit_m + pad)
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

    1. Computes non-overlapping corner [entry_distance_m, exit_distance_m] bounds (or fixed ±50m).
    2. For each driver and corner corridor, records their best (max across representative fast
       laps) minimum speed between entry and exit—handling early- vs. late-apex line differences.
    3. Classifies each corner at the track level using the session median minimum speed across
       all drivers so every driver is evaluated on identical Slow/Medium/Fast corner sets.
    4. Computes per-corner deltas relative to the corner's session median, then averages within
       each regime, and builds the circuit layout fingerprint for pooled interaction models.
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

    bounded_corners = compute_corner_bounds(corners_df, driver_telemetry, track_length_m, cfg)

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

        for _, crow in bounded_corners.iterrows():
            cid = str(crow["CornerId"])
            ent_m = float(crow["entry_distance_m"])
            ext_m = float(crow["exit_distance_m"])
            lap_min_speeds = [
                _slice_corner_min_speed_bounds(tel, ent_m, ext_m, cfg.min_samples_in_window)
                for tel in tel_list
            ]
            lap_min_speeds = [v for v in lap_min_speeds if np.isfinite(v)]
            if lap_min_speeds:
                corner_records.append(
                    {
                        "Driver": drv,
                        "CornerId": cid,
                        "Distance": float(crow["Distance"]),
                        "min_apex_speed_kmh": float(np.max(lap_min_speeds)),
                    }
                )

    rec_df = pd.DataFrame(corner_records)
    if len(rec_df) == 0:
        return CornerRegimeResult(
            corner_catalog=bounded_corners,
            driver_features=pd.DataFrame(columns=["Driver"]),
            track_fingerprint={
                "pct_slow_corners": np.nan,
                "pct_medium_corners": np.nan,
                "pct_fast_corners": np.nan,
                "straight_fraction": np.nan,
                "corners_per_km": np.nan,
                "n_corners": float(len(bounded_corners)),
                "mean_apex_speed_kmh": np.nan,
            },
        )

    corner_stats = (
        rec_df.groupby("CornerId", as_index=False)["min_apex_speed_kmh"]
        .median()
        .rename(columns={"min_apex_speed_kmh": "median_apex_speed_kmh"})
    )
    corner_stats["regime"] = corner_stats["median_apex_speed_kmh"].map(
        lambda v: classify_corner_speed(float(v), cfg)
    )
    corner_catalog = bounded_corners.merge(corner_stats, on="CornerId", how="left")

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
        total_corner_span = float(
            (classified["exit_distance_m"] - classified["entry_distance_m"]).clip(lower=0.0).sum()
        )
        straight_fraction = float(max(0.0, 1.0 - min(total_corner_span, track_length_m) / max(track_length_m, 1.0)))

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
