"""Stint filtering separating low-fuel Qualifying simulations from high-fuel Race long runs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from f1_predictor.config import STINT_CONFIG, StintConfig


def _is_green_track(status: str) -> bool:
    """Return True if TrackStatus indicates green-flag conditions (no SC/VSC/Red)."""
    s = str(status).strip()
    if not s or s.lower() == "nan":
        return True
    # FastF1 TrackStatus codes: 1=AllClear, 2=Yellow, 4=SC, 5=Red, 6=VSC, 7=VSC Ending
    return not any(code in s for code in ("4", "5", "6", "7"))


def _split_consecutive_runs(stint_df: pd.DataFrame) -> list[pd.DataFrame]:
    """Split a driver's stint laps into maximal runs of consecutive LapNumbers."""
    df = stint_df.sort_values("LapNumber")
    if len(df) == 0:
        return []
    lap_diffs = df["LapNumber"].diff().fillna(1)
    run_id = (lap_diffs > 1).cumsum()
    return [grp for _, grp in df.groupby(run_id, sort=True)]


def _robust_deg_slope(lap_times: np.ndarray) -> float:
    """Estimate tire degradation slope (sec/lap) over a long run using median-filtered OLS."""
    n = len(lap_times)
    if n < 3:
        return float("nan")
    x = np.arange(n, dtype=float)
    med = np.median(lap_times)
    mad = np.median(np.abs(lap_times - med))
    # Keep laps within 3.5*MAD (or 1.5s if MAD is tiny) to avoid single traffic spikes
    tol = max(3.5 * 1.4826 * mad, 1.5)
    mask = np.abs(lap_times - med) <= tol
    if int(mask.sum()) < 3:
        mask = np.ones(n, dtype=bool)
    x_f = x[mask]
    y_f = lap_times[mask]
    x_centered = x_f - x_f.mean()
    denom = float(np.dot(x_centered, x_centered))
    if denom <= 0:
        return 0.0
    return float(np.dot(x_centered, y_f - y_f.mean()) / denom)


def extract_stint_features(
    laps_df: pd.DataFrame,
    cfg: StintConfig = STINT_CONFIG,
) -> pd.DataFrame:
    """Extract Qualifying-sim and Race-long-run features per driver from normalized laps.

    Qualifying simulation runs:
      - Short low-fuel runs (1-3 consecutive clean timed laps), preferring SOFT compound
        runs when available, else fastest short run.
    Race long runs:
      - High-fuel runs of 5+ consecutive timed laps on the same stint with low lap-time
        variance (CV <= cfg.race_max_cv after removing isolated traffic spikes),
        extracting sustained median pace, tire degradation slope (sec/lap), and consistency.
    """
    if laps_df is None or len(laps_df) == 0:
        return pd.DataFrame(columns=["Driver"])

    df = laps_df.copy()
    # Basic cleanliness filter
    pit_mask = df["IsPitLap"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    del_mask = df["Deleted"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    valid_mask = (
        df["LapTimeSeconds"].notna()
        & (df["LapTimeSeconds"] >= cfg.min_valid_lap_seconds)
        & (~pit_mask)
        & (~del_mask)
        & df["TrackStatus"].map(_is_green_track)
    )
    clean = df[valid_mask].copy()
    if len(clean) == 0:
        return pd.DataFrame(columns=["Driver"])

    # Remove >107% outliers relative to session fast benchmark (25th percentile)
    benchmark = float(clean["LapTimeSeconds"].quantile(0.25))
    clean = clean[clean["LapTimeSeconds"] <= benchmark * cfg.lap_outlier_pct].copy()
    if len(clean) == 0:
        return pd.DataFrame(columns=["Driver"])

    # Assign fallback stint ID if missing
    if clean["Stint"].isna().all():
        clean["Stint"] = 1
    else:
        clean["Stint"] = clean["Stint"].fillna(-1)

    rows: list[dict[str, object]] = []
    for drv, grp in clean.groupby("Driver"):
        team = str(grp["Team"].dropna().iloc[0]) if "Team" in grp.columns and grp["Team"].notna().any() else ""
        best_lap = float(grp["LapTimeSeconds"].min())
        best_s1 = float(grp["Sector1Seconds"].min()) if grp["Sector1Seconds"].notna().any() else np.nan
        best_s2 = float(grp["Sector2Seconds"].min()) if grp["Sector2Seconds"].notna().any() else np.nan
        best_s3 = float(grp["Sector3Seconds"].min()) if grp["Sector3Seconds"].notna().any() else np.nan
        theoretical_best = (
            best_s1 + best_s2 + best_s3
            if all(np.isfinite(x) for x in (best_s1, best_s2, best_s3))
            else np.nan
        )
        speed_trap = (
            float(grp["SpeedST"].quantile(0.95))
            if "SpeedST" in grp.columns and grp["SpeedST"].notna().any()
            else np.nan
        )

        # Partition stints into qualifying short runs vs race long runs
        quali_soft_times: list[float] = []
        quali_any_times: list[float] = []
        long_runs: list[dict[str, float]] = []

        for _, stint_grp in grp.groupby("Stint"):
            runs = _split_consecutive_runs(stint_grp)
            for run in runs:
                n_laps = len(run)
                times = run["LapTimeSeconds"].to_numpy(dtype=float)
                compounds = run["Compound"].astype(str).str.upper()
                is_soft = bool((compounds == "SOFT").any())

                if cfg.quali_min_laps <= n_laps <= cfg.quali_max_laps:
                    run_best = float(np.min(times))
                    quali_any_times.append(run_best)
                    if is_soft:
                        quali_soft_times.append(run_best)

                if n_laps >= cfg.race_min_laps:
                    # Trim single extreme traffic lap if run has >= 6 laps before variance check
                    med = float(np.median(times))
                    trimmed = times[times <= med * 1.03]
                    if len(trimmed) < cfg.race_min_laps:
                        trimmed = times
                    cv = float(np.std(trimmed) / max(np.mean(trimmed), 1e-6))
                    if cv <= cfg.race_max_cv:
                        long_runs.append(
                            {
                                "n_laps": float(len(trimmed)),
                                "median_pace": float(np.median(trimmed)),
                                "deg_slope": _robust_deg_slope(times),
                                "consistency_iqr": float(
                                    np.percentile(trimmed, 75) - np.percentile(trimmed, 25)
                                ),
                            }
                        )

        # Qualifying pace: prefer SOFT short run, then any short run, then overall best lap
        if quali_soft_times:
            quali_pace = float(min(quali_soft_times))
        elif quali_any_times:
            quali_pace = float(min(quali_any_times))
        else:
            quali_pace = best_lap

        # Race pace: prefer the longest valid long run (tie-break by fastest median pace)
        if long_runs:
            best_lr = sorted(long_runs, key=lambda r: (-r["n_laps"], r["median_pace"]))[0]
            long_run_pace = best_lr["median_pace"]
            tire_deg_slope = best_lr["deg_slope"]
            long_run_consistency = best_lr["consistency_iqr"]
            long_run_laps = best_lr["n_laps"]
        else:
            # Graceful fallback when session had no 5+ lap runs (e.g., rain/red flags)
            long_run_pace = np.nan
            tire_deg_slope = np.nan
            long_run_consistency = np.nan
            long_run_laps = 0.0

        rows.append(
            {
                "Driver": str(drv),
                "Team": team,
                "best_lap": best_lap,
                "quali_pace": quali_pace,
                "best_s1": best_s1,
                "best_s2": best_s2,
                "best_s3": best_s3,
                "theoretical_best": theoretical_best,
                "speed_trap_kmh": speed_trap,
                "long_run_pace": long_run_pace,
                "tire_deg_slope": tire_deg_slope,
                "long_run_consistency": long_run_consistency,
                "long_run_laps": long_run_laps,
                "n_clean_laps": float(len(grp)),
            }
        )

    return pd.DataFrame(rows)
