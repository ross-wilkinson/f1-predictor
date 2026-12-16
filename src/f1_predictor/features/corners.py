"""Corner regime segmentation (Slow / Medium / Fast) with entry-to-exit bounds and track fingerprinting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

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
    *,
    v_p95: float | None = None,
    apex_lateral_g: float | None = None,
) -> str:
    """Classify a corner into slow, medium, or fast using configured regime mode.

    Supported ``cfg.regime_mode`` values:
      - ``"fixed_kmh"``: ``< slow_max_kmh`` slow, ``<= medium_max_kmh`` medium, else fast.
      - ``"era_quantile"``: ``< 0.42 * v_p95`` slow, ``<= 0.68 * v_p95`` medium, else fast.
      - ``"lateral_g"``: ``< 2.5g`` slow, ``<= 4.0g`` medium, else fast (via ``lateral_g_thresholds``).
    """
    mode = str(getattr(cfg, "regime_mode", "fixed_kmh")).strip().lower()
    if mode == "lateral_g" and apex_lateral_g is not None and np.isfinite(apex_lateral_g):
        lo_g, hi_g = cfg.lateral_g_thresholds
        if apex_lateral_g < lo_g:
            return "slow"
        if apex_lateral_g <= hi_g:
            return "medium"
        return "fast"

    if mode == "era_quantile" and v_p95 is not None and np.isfinite(v_p95) and v_p95 > 0.0:
        if min_apex_kmh < 0.42 * float(v_p95):
            return "slow"
        if min_apex_kmh <= 0.68 * float(v_p95):
            return "medium"
        return "fast"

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


def _compute_track_curvature_profile(
    driver_telemetry: dict[str, list[pd.DataFrame]],
    track_length_m: float,
    grid_step_m: float = 5.0,
    sigma: float = 3.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build Gaussian-smoothed, Distance-calibrated curvature kappa(d) on a 5m grid."""
    best_tel: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    best_count = 0

    for tel_list in driver_telemetry.values():
        for tel in tel_list:
            x_col = "X" if "X" in tel.columns else ("x" if "x" in tel.columns else None)
            y_col = "Y" if "Y" in tel.columns else ("y" if "y" in tel.columns else None)
            if x_col is None or y_col is None or "Distance" not in tel.columns:
                continue
            d = pd.to_numeric(tel["Distance"], errors="coerce").to_numpy(dtype=float)
            x = pd.to_numeric(tel[x_col], errors="coerce").to_numpy(dtype=float)
            y = pd.to_numeric(tel[y_col], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(d) & np.isfinite(x) & np.isfinite(y)
            cnt = int(valid.sum())
            if cnt >= 25 and cnt > best_count:
                d_v, x_v, y_v = d[valid], x[valid], y[valid]
                if float(np.max(d_v) - np.min(d_v)) > 100.0:
                    best_count = cnt
                    best_tel = (d_v, x_v, y_v)

    if best_tel is None:
        return None

    d_v, x_v, y_v = best_tel
    order = np.argsort(d_v)
    d_v, x_v, y_v = d_v[order], x_v[order], y_v[order]
    uniq_d, uniq_idx = np.unique(d_v, return_index=True)
    if len(uniq_d) < 25:
        return None
    x_v = x_v[uniq_idx]
    y_v = y_v[uniq_idx]

    grid = np.arange(0.0, max(track_length_m, float(uniq_d[-1]), 100.0) + grid_step_m, grid_step_m)
    x_g = np.interp(grid, uniq_d, x_v)
    y_g = np.interp(grid, uniq_d, y_v)

    ptp_max = max(float(np.ptp(x_g)), float(np.ptp(y_g)), 1.0)
    is_closed = float(np.hypot(x_g[-1] - x_g[0], y_g[-1] - y_g[0])) < 0.12 * ptp_max
    smooth_mode = "wrap" if is_closed else "nearest"
    x_smooth = gaussian_filter1d(x_g, sigma=sigma, mode=smooth_mode)
    y_smooth = gaussian_filter1d(y_g, sigma=sigma, mode=smooth_mode)

    span_mask = (grid >= float(uniq_d[0])) & (grid <= float(uniq_d[-1]))
    if int(span_mask.sum()) < 10:
        span_mask = np.ones(len(grid), dtype=bool)
    l_dist = float(grid[span_mask][-1] - grid[span_mask][0])
    l_xy = float(np.sum(np.hypot(np.diff(x_smooth[span_mask]), np.diff(y_smooth[span_mask]))))
    if l_xy <= 1e-9 or l_dist <= 0.0:
        return None

    scale = l_dist / l_xy
    x_m = x_smooth * scale
    y_m = y_smooth * scale

    dx = np.gradient(x_m)
    dy = np.gradient(y_m)
    ds = np.hypot(dx, dy)
    valid_ds = ds > 1e-9
    tx = np.where(valid_ds, dx / np.maximum(ds, 1e-9), 0.0)
    ty = np.where(valid_ds, dy / np.maximum(ds, 1e-9), 0.0)
    dtx = np.gradient(tx) / np.maximum(ds, 1e-9)
    dty = np.gradient(ty) / np.maximum(ds, 1e-9)
    kappa = np.where(valid_ds, np.hypot(dtx, dty), 0.0)
    return grid, kappa


def extract_corner_and_speed_features(
    corners_df: pd.DataFrame,
    driver_telemetry: dict[str, list[pd.DataFrame]],
    track_length_m: float,
    cfg: CornerConfig = CORNER_CONFIG,
) -> CornerRegimeResult:
    """Segment telemetry around every CircuitInfo corner and compute driver regime speeds.

    1. Computes non-overlapping corner [entry_distance_m, exit_distance_m] bounds (or fixed ±50m).
    2. Computes distance-weighted straight_fraction and full_throttle_pct via trapezoidal
       integration over ``dd = np.diff(d, prepend=d[0])``.
    3. Classifies each corner at the track level via ``cfg.regime_mode``:
       ``"fixed_kmh"``, ``"era_quantile"`` (relative to session ``v_p95``), or
       ``"lateral_g"`` (peak lateral acceleration on Gaussian-smoothed calibrated (X, Y)).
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
    lap_p95_speeds: list[float] = []

    for drv, tel_list in driver_telemetry.items():
        top_speeds: list[float] = []
        full_throttle_pcts: list[float] = []
        straight_fracs: list[float] = []

        for tel in tel_list:
            d = pd.to_numeric(tel["Distance"], errors="coerce").to_numpy(dtype=float)
            spd = pd.to_numeric(tel["Speed"], errors="coerce").to_numpy(dtype=float)
            valid_spd = spd[np.isfinite(spd)]
            if len(valid_spd) > 0:
                top_speeds.append(float(np.nanpercentile(valid_spd, 99.5)))
                lap_p95_speeds.append(float(np.nanpercentile(valid_spd, 95.0)))
            if "Throttle" in tel.columns:
                thr = pd.to_numeric(tel["Throttle"], errors="coerce").to_numpy(dtype=float)
                valid_mask = np.isfinite(d) & np.isfinite(spd) & np.isfinite(thr)
                if int(valid_mask.sum()) >= 2:
                    d_v = d[valid_mask]
                    s_v = spd[valid_mask]
                    t_v = thr[valid_mask]
                    order = np.argsort(d_v)
                    d_v, s_v, t_v = d_v[order], s_v[order], t_v[order]
                    dd = np.diff(d_v, prepend=d_v[0])
                    dd = np.clip(dd, 0.0, 250.0)
                    tot_d = float(np.sum(dd))
                    if tot_d > 0.0:
                        full_throttle_pcts.append(float(np.sum(dd[t_v >= 95.0]) / tot_d))
                        straight_fracs.append(
                            float(np.sum(dd[(t_v >= 95.0) & (s_v >= 240.0)]) / tot_d)
                        )
                    else:
                        full_throttle_pcts.append(float(np.mean(t_v >= 95.0)))
                        straight_fracs.append(float(np.mean((t_v >= 95.0) & (s_v >= 240.0))))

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
    corner_catalog = bounded_corners.merge(corner_stats, on="CornerId", how="left")

    # Compute era straight-speed benchmark v_p95 from uniform distance grid (causal, current session)
    _, ref_speed = _build_reference_speed_profile(driver_telemetry, track_length_m, grid_step_m=5.0)
    valid_ref = ref_speed[np.isfinite(ref_speed)]
    if len(valid_ref) >= 20:
        v_p95 = float(np.nanpercentile(valid_ref, 95.0))
    elif lap_p95_speeds:
        v_p95 = float(np.nanmedian(lap_p95_speeds))
    else:
        v_p95 = float("nan")

    # Compute peak lateral G from smoothed calibrated (X, Y) when position telemetry is present
    curv_profile = _compute_track_curvature_profile(driver_telemetry, track_length_m, grid_step_m=5.0, sigma=3.0)
    apex_lat_g_vals: list[float] = []
    regimes: list[object] = []
    for _, crow in corner_catalog.iterrows():
        med_v = crow.get("median_apex_speed_kmh", np.nan)
        if pd.isna(med_v) or not np.isfinite(float(med_v)):
            apex_lat_g_vals.append(np.nan)
            regimes.append(np.nan)
            continue

        med_vf = float(med_v)
        lat_g = np.nan
        if curv_profile is not None:
            k_grid, kappa = curv_profile
            ent_m = float(crow["entry_distance_m"])
            ext_m = float(crow["exit_distance_m"])
            k_mask = (k_grid >= ent_m) & (k_grid <= ext_m)
            if not np.any(k_mask):
                k_mask = (k_grid >= ent_m - 15.0) & (k_grid <= ext_m + 15.0)
            if np.any(k_mask):
                kappa_peak = float(np.nanmax(kappa[k_mask]))
                if np.isfinite(kappa_peak):
                    lat_g = float(((med_vf / 3.6) ** 2) * kappa_peak / 9.80665)

        apex_lat_g_vals.append(lat_g)
        regimes.append(
            classify_corner_speed(
                med_vf,
                cfg,
                v_p95=v_p95 if np.isfinite(v_p95) else None,
                apex_lateral_g=lat_g if np.isfinite(lat_g) else None,
            )
        )

    corner_catalog["apex_lateral_g"] = apex_lat_g_vals
    corner_catalog["regime"] = regimes

    rec_df = rec_df.merge(
        corner_catalog[["CornerId", "median_apex_speed_kmh", "regime"]],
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
