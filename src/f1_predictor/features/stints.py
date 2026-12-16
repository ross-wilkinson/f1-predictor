"""Stint filtering separating low-fuel Qualifying simulations from high-fuel Race long runs."""

from __future__ import annotations

from collections import Counter
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from f1_predictor.config import STINT_CONFIG, StintConfig

_DRY_COMPOUNDS: tuple[str, ...] = ("SOFT", "MEDIUM", "HARD")


def _is_green_track(status: object) -> bool:
    """Return True if TrackStatus indicates green-flag conditions (no SC/VSC/Red)."""
    if status is None or pd.isna(status):
        return True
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


def detect_rookie_fp1_drivers(
    fp1_df: pd.DataFrame,
    other_drivers: Iterable[str] | pd.DataFrame | None,
) -> set[str]:
    """Identify FP1-only rookie/reserve testers absent from all subsequent weekend sessions.

    Returns an empty set when ``other_drivers`` is empty (e.g., live FP1-only stage)
    so regular drivers are never dropped before later sessions populate.
    """
    if fp1_df is None or len(fp1_df) == 0 or "Driver" not in fp1_df.columns or other_drivers is None:
        return set()

    if isinstance(other_drivers, pd.DataFrame):
        if "Driver" not in other_drivers.columns:
            return set()
        other_set = {
            str(d).strip()
            for d in other_drivers["Driver"].dropna()
            if str(d).strip() and str(d).strip().lower() not in {"nan", "none"}
        }
    else:
        other_set = {
            str(d).strip()
            for d in other_drivers
            if d is not None and pd.notna(d) and str(d).strip() and str(d).strip().lower() not in {"nan", "none"}
        }

    if not other_set:
        return set()

    fp1_drivers = {
        str(d).strip()
        for d in fp1_df["Driver"].dropna()
        if str(d).strip() and str(d).strip().lower() not in {"nan", "none"}
    }
    return fp1_drivers - other_set


def _clean_flying_mask(df: pd.DataFrame, cfg: StintConfig = STINT_CONFIG) -> np.ndarray:
    """Boolean mask selecting green-flag, non-pit, non-deleted laps within 1.07 * p25."""
    pit_mask = (
        df["IsPitLap"].astype("boolean").fillna(False).to_numpy(dtype=bool)
        if "IsPitLap" in df.columns
        else np.zeros(len(df), dtype=bool)
    )
    del_mask = (
        df["Deleted"].astype("boolean").fillna(False).to_numpy(dtype=bool)
        if "Deleted" in df.columns
        else np.zeros(len(df), dtype=bool)
    )
    green_mask = (
        df["TrackStatus"].map(_is_green_track).to_numpy(dtype=bool)
        if "TrackStatus" in df.columns
        else np.ones(len(df), dtype=bool)
    )
    lap_t = pd.to_numeric(df["LapTimeSeconds"], errors="coerce").to_numpy(dtype=float)
    base_mask = np.isfinite(lap_t) & (lap_t >= cfg.min_valid_lap_seconds) & (~pit_mask) & (~del_mask) & green_mask
    if not np.any(base_mask):
        return base_mask
    p25 = float(np.nanpercentile(lap_t[base_mask], 25))
    return base_mask & (lap_t <= p25 * cfg.lap_outlier_pct)


def _has_rain_reset_jump(t_sorted: np.ndarray, y_sorted: np.ndarray, threshold: float = 0.03) -> bool:
    """Return True if rolling 5-min (300s) field median jumps by more than ``threshold``."""
    if len(t_sorted) < 6:
        return False
    ts_idx = pd.to_datetime(t_sorted, unit="s")
    min_p = min(4, max(3, len(t_sorted) // 8))
    roll_med = pd.Series(y_sorted, index=ts_idx).rolling("300s", min_periods=min_p).median()
    valid = roll_med.notna().to_numpy(dtype=bool)
    if int(valid.sum()) < 2:
        return False

    t_rm = t_sorted[valid]
    rm = roll_med.to_numpy(dtype=float)[valid]

    # Check consecutive rolling medians (catches sudden jumps across red-flag/rain gaps too)
    denom_adj = np.minimum(rm[1:], rm[:-1])
    if np.any((denom_adj > 0) & (np.abs(rm[1:] - rm[:-1]) / denom_adj > threshold)):
        return True

    # Two-pointer check across all pairs within 360s so gradual mixing triggers accurately
    left = 0
    for right in range(len(t_rm)):
        while t_rm[right] - t_rm[left] > 360.0:
            left += 1
        if right > left:
            window = rm[left : right + 1]
            w_min = float(np.min(window))
            w_max = float(np.max(window))
            if w_min > 0 and (w_max - w_min) / w_min > threshold:
                return True
    return False


def _detrend_track_evolution(df: pd.DataFrame, cfg: StintConfig = STINT_CONFIG) -> pd.DataFrame:
    """Detrend within-session track rubbering-in anchored at end of session (u = 1.0).

    Fits a monotone non-increasing isotonic curve over normalized ``LapStartSeconds`` on
    per-driver log-time residuals for clean flying laps (if >= 25 laps have timestamps),
    skipping automatically when a >3% rolling 5-min median jump signals a rain reset.
    """
    if df is None or len(df) == 0 or "LapStartSeconds" not in df.columns:
        return df

    out = df.copy()
    t_all = pd.to_numeric(out["LapStartSeconds"], errors="coerce").to_numpy(dtype=float)
    y_all = pd.to_numeric(out["LapTimeSeconds"], errors="coerce").to_numpy(dtype=float)
    clean_mask = _clean_flying_mask(out, cfg) & np.isfinite(t_all) & np.isfinite(y_all) & (y_all > 0.0)
    if int(clean_mask.sum()) < 25:
        return out

    t_clean = t_all[clean_mask]
    y_clean = y_all[clean_mask]
    t_min = float(np.min(t_clean))
    t_max = float(np.max(t_clean))
    if t_max - t_min <= 1.0:
        return out

    order = np.argsort(t_clean)
    if _has_rain_reset_jump(t_clean[order], y_clean[order], threshold=0.03):
        return out

    # Per-driver log-time residual vs driver median (require >= 2 clean laps per driver)
    drv_clean = out.loc[clean_mask, "Driver"].astype(str)
    drv_counts = drv_clean.value_counts()
    valid_drvs = set(drv_counts[drv_counts >= 2].index)
    if not valid_drvs:
        return out

    fit_mask = clean_mask & out["Driver"].astype(str).isin(valid_drvs).to_numpy(dtype=bool)
    if int(fit_mask.sum()) < 10:
        return out

    fit_drv = out.loc[fit_mask, "Driver"].astype(str)
    fit_y = pd.Series(y_all[fit_mask], index=fit_drv.index)
    drv_meds = fit_y.groupby(fit_drv).transform("median").to_numpy(dtype=float)
    r_fit = np.log(y_all[fit_mask] / np.maximum(drv_meds, 1e-6))

    # MAD-clip isolated single-lap spikes before isotonic fit
    r_med = float(np.median(r_fit))
    r_mad = float(1.4826 * np.median(np.abs(r_fit - r_med)))
    tol = max(3.5 * r_mad, 0.035)
    r_fit = np.clip(r_fit, r_med - tol, r_med + tol)

    u_fit = np.clip((t_all[fit_mask] - t_min) / (t_max - t_min), 0.0, 1.0)
    iso = IsotonicRegression(increasing=False, out_of_bounds="clip")
    iso.fit(u_fit, r_fit)

    g_end = float(iso.predict([1.0])[0])
    finite_t = np.isfinite(t_all)
    if not np.any(finite_t):
        return out

    u_eval = np.clip((t_all[finite_t] - t_min) / (t_max - t_min), 0.0, 1.0)
    delta_log = np.maximum(0.0, iso.predict(u_eval) - g_end)
    if float(np.max(delta_log)) <= 1e-9:
        return out

    factors = np.ones(len(out), dtype=float)
    factors[finite_t] = np.exp(-delta_log)

    out["LapTimeSeconds"] = pd.to_numeric(out["LapTimeSeconds"], errors="coerce") * factors
    for sec_col in ("Sector1Seconds", "Sector2Seconds", "Sector3Seconds"):
        if sec_col in out.columns:
            out[sec_col] = pd.to_numeric(out[sec_col], errors="coerce") * factors
    return out


def _estimate_compound_offsets(
    clean_df: pd.DataFrame,
    cfg: StintConfig = STINT_CONFIG,
) -> dict[str, float]:
    """Estimate within-session compound offsets anchored at SOFT=0.0 via damped WLS.

    Uses within-driver same-session compound pairs with Bayesian prior shrinkage
    (prior weight = 3 pairs) toward ``cfg.compound_prior_pct[comp] * ref_lap / 100.0``.
    """
    if clean_df is None or len(clean_df) == 0 or "Compound" not in clean_df.columns:
        ref_lap = 90.0
        return {
            "SOFT": 0.0,
            "MEDIUM": float(cfg.compound_prior_pct.get("MEDIUM", 0.60)) * ref_lap / 100.0,
            "HARD": float(cfg.compound_prior_pct.get("HARD", 1.05)) * ref_lap / 100.0,
        }

    lap_t = pd.to_numeric(clean_df["LapTimeSeconds"], errors="coerce").dropna()
    ref_lap = float(lap_t.median()) if len(lap_t) > 0 and float(lap_t.median()) > 0 else 90.0

    mu0_m = float(cfg.compound_prior_pct.get("MEDIUM", 0.60)) * ref_lap / 100.0
    mu0_h = float(cfg.compound_prior_pct.get("HARD", 1.05)) * ref_lap / 100.0
    prior_map = {"SOFT": 0.0, "MEDIUM": mu0_m, "HARD": mu0_h}

    prior_weight = 3.0
    A = prior_weight * np.eye(2, dtype=float)
    b = prior_weight * np.array([mu0_m, mu0_h], dtype=float)

    e_vec = {
        "SOFT": np.array([0.0, 0.0], dtype=float),
        "MEDIUM": np.array([1.0, 0.0], dtype=float),
        "HARD": np.array([0.0, 1.0], dtype=float),
    }
    max_resid_tol = max(2.2, 0.028 * ref_lap)

    has_stint = "Stint" in clean_df.columns and "LapNumber" in clean_df.columns
    for _, drv_grp in clean_df.groupby("Driver"):
        short_times: dict[str, list[float]] = {}
        long_times: dict[str, list[float]] = {}
        all_times: dict[str, list[float]] = {}

        if has_stint:
            for _, stint_grp in drv_grp.groupby("Stint"):
                for run in _split_consecutive_runs(stint_grp):
                    comp = str(run["Compound"].iloc[0]).strip().upper()
                    if comp not in _DRY_COMPOUNDS:
                        continue
                    vals = pd.to_numeric(run["LapTimeSeconds"], errors="coerce").dropna().to_numpy(dtype=float)
                    if len(vals) == 0:
                        continue
                    all_times.setdefault(comp, []).extend(vals.tolist())
                    if len(vals) >= cfg.race_min_laps:
                        long_times.setdefault(comp, []).append(float(np.median(vals)))
                    else:
                        short_times.setdefault(comp, []).append(float(np.min(vals)))
        else:
            for comp_raw, cgrp in drv_grp.groupby("Compound"):
                comp = str(comp_raw).strip().upper()
                if comp in _DRY_COMPOUNDS:
                    vals = pd.to_numeric(cgrp["LapTimeSeconds"], errors="coerce").dropna().to_numpy(dtype=float)
                    if len(vals) > 0:
                        all_times[comp] = vals.tolist()

        # Prefer pairs within matching fuel-load regime; fallback to min-lap pairs within tolerance
        paired = False
        for regime_dict, reducer in ((short_times, min), (long_times, lambda xs: float(np.median(xs)))):
            avail = [c for c in _DRY_COMPOUNDS if c in regime_dict and regime_dict[c]]
            if len(avail) >= 2:
                for i in range(len(avail)):
                    for j in range(i + 1, len(avail)):
                        ca, cb = avail[i], avail[j]
                        diff_obs = float(reducer(regime_dict[cb])) - float(reducer(regime_dict[ca]))
                        diff_prior = prior_map[cb] - prior_map[ca]
                        if abs(diff_obs - diff_prior) <= max_resid_tol:
                            x_row = e_vec[cb] - e_vec[ca]
                            A += np.outer(x_row, x_row)
                            b += diff_obs * x_row
                            paired = True

        if not paired:
            avail = [c for c in _DRY_COMPOUNDS if c in all_times and all_times[c]]
            if len(avail) >= 2:
                for i in range(len(avail)):
                    for j in range(i + 1, len(avail)):
                        ca, cb = avail[i], avail[j]
                        diff_obs = float(min(all_times[cb])) - float(min(all_times[ca]))
                        diff_prior = prior_map[cb] - prior_map[ca]
                        if abs(diff_obs - diff_prior) <= max_resid_tol:
                            x_row = e_vec[cb] - e_vec[ca]
                            A += np.outer(x_row, x_row)
                            b += diff_obs * x_row

    beta = np.linalg.solve(A, b)
    return {
        "SOFT": 0.0,
        "MEDIUM": float(max(0.0, beta[0])),
        "HARD": float(max(0.0, beta[1])),
    }


def _robust_deg_slope_details(
    lap_times: np.ndarray,
    x_vals: np.ndarray | None = None,
) -> tuple[float, float, float, float, int]:
    """Compute MAD-filtered OLS slope, s_xx, detrended MAD, within-stint SS, and dof."""
    n = len(lap_times)
    if n < 3:
        return float("nan"), 0.0, float("nan"), 0.0, 0
    x = np.arange(n, dtype=float) if x_vals is None else np.asarray(x_vals, dtype=float)
    med = np.median(lap_times)
    mad = np.median(np.abs(lap_times - med))
    # Keep laps within 3.5*MAD (or 1.5s if MAD is tiny) to avoid single traffic spikes
    tol = max(3.5 * 1.4826 * mad, 1.5)
    mask = np.abs(lap_times - med) <= tol
    if int(mask.sum()) < 3:
        mask = np.ones(n, dtype=bool)
    x_f = x[mask]
    y_f = lap_times[mask]
    x_bar = float(np.mean(x_f))
    y_bar = float(np.mean(y_f))
    x_centered = x_f - x_bar
    s_xx = float(np.dot(x_centered, x_centered))
    if s_xx <= 0:
        resid = y_f - y_bar
        detrended_mad = float(1.4826 * np.median(np.abs(resid - np.median(resid))))
        return 0.0, 0.0, detrended_mad, float(np.dot(resid, resid)), max(len(x_f) - 2, 1)
    slope = float(np.dot(x_centered, y_f - y_bar) / s_xx)
    resid = y_f - (y_bar + slope * x_centered)
    detrended_mad = float(1.4826 * np.median(np.abs(resid - np.median(resid))))
    within_ss = float(np.dot(resid, resid))
    dof = max(len(x_f) - 2, 1)
    return slope, s_xx, detrended_mad, within_ss, dof


def _robust_deg_slope(lap_times: np.ndarray) -> float:
    """Estimate tire degradation slope (sec/lap) over a long run using median-filtered OLS."""
    slope, _, _, _, _ = _robust_deg_slope_details(lap_times)
    return slope


def _dominant_run_compound(compounds: pd.Series) -> str:
    """Return the modal dry compound in a run, or UNKNOWN if absent."""
    dry = [c for c in compounds.astype(str).str.upper() if c in _DRY_COMPOUNDS]
    if not dry:
        return "UNKNOWN"
    counts = Counter(dry)
    for pref in ("MEDIUM", "HARD", "SOFT"):
        if counts[pref] == max(counts.values()):
            return pref
    return counts.most_common(1)[0][0]


def extract_stint_features(
    laps_df: pd.DataFrame,
    cfg: StintConfig = STINT_CONFIG,
    *,
    year: int = 2024,
    is_sprint_race: bool = False,
) -> pd.DataFrame:
    """Extract Qualifying-sim and Race-long-run features per driver from normalized laps.

    Applies within-session track-evolution detrending (when ``LapStartSeconds`` has
    >= 25 clean flying laps without a >3% rain reset), Bayesian within-session compound
    offsets anchored at ``SOFT = 0.0``, standing-start Lap 1 exclusion when
    ``is_sprint_race=True``, push-cool-push rejection, era-specific fuel-burn correction
    (``0.059 s/lap`` for ``year < 2026``; ``0.045 s/lap`` for ``year >= 2026``), unified
    ``detrended_mad`` consistency, ``s_xx``-weighted multi-stint aggregation, and
    DerSimonian-Laird Empirical-Bayes shrinkage across the grid.
    """
    if laps_df is None or len(laps_df) == 0:
        return pd.DataFrame(columns=["Driver"])

    df = laps_df.copy()
    if is_sprint_race and "LapNumber" in df.columns:
        lap_num_s = pd.to_numeric(df["LapNumber"], errors="coerce")
        df = df[lap_num_s.fillna(0) >= 2].copy()
        if len(df) == 0:
            return pd.DataFrame(columns=["Driver"])

    # Within-session track evolution detrending prior to session lap selection
    df = _detrend_track_evolution(df, cfg)

    clean = df[_clean_flying_mask(df, cfg)].copy()
    if len(clean) == 0:
        return pd.DataFrame(columns=["Driver"])

    # Assign fallback stint ID if missing
    if "Stint" not in clean.columns or clean["Stint"].isna().all():
        clean["Stint"] = 1
    else:
        clean["Stint"] = clean["Stint"].fillna(-1)
    if "Compound" not in clean.columns:
        clean["Compound"] = "UNKNOWN"
    if "LapNumber" not in clean.columns:
        clean["LapNumber"] = np.arange(1, len(clean) + 1)

    compound_offsets = _estimate_compound_offsets(clean, cfg)

    # Pre-compute SOFT-equivalent lap & sector times so single-lap metrics stay compound-aligned
    comp_upper = clean["Compound"].astype(str).str.upper()
    lap_offsets = comp_upper.map(lambda c: compound_offsets.get(c, 0.0)).to_numpy(dtype=float)
    raw_lap_t = pd.to_numeric(clean["LapTimeSeconds"], errors="coerce").to_numpy(dtype=float)
    clean["_soft_lap_t"] = raw_lap_t - lap_offsets
    for sec_col, out_col in (
        ("Sector1Seconds", "_soft_s1"),
        ("Sector2Seconds", "_soft_s2"),
        ("Sector3Seconds", "_soft_s3"),
    ):
        if sec_col in clean.columns:
            sec_vals = pd.to_numeric(clean[sec_col], errors="coerce").to_numpy(dtype=float)
            shares = np.where(
                np.isfinite(sec_vals) & np.isfinite(raw_lap_t) & (raw_lap_t > 0),
                sec_vals / np.maximum(raw_lap_t, 1e-6),
                1.0 / 3.0,
            )
            clean[out_col] = sec_vals - lap_offsets * shares
        else:
            clean[out_col] = np.nan

    fuel_burn_rate = cfg.fuel_burn_2026_s_per_lap if int(year) >= 2026 else cfg.fuel_burn_s_per_lap

    driver_meta: list[dict[str, object]] = []
    driver_long_runs: dict[str, list[dict[str, object]]] = {}
    all_lr_compounds: list[str] = []

    for drv, grp in clean.groupby("Driver"):
        drv_str = str(drv)
        team = str(grp["Team"].dropna().iloc[0]) if "Team" in grp.columns and grp["Team"].notna().any() else ""
        best_lap = float(grp["_soft_lap_t"].min())
        best_s1 = float(grp["_soft_s1"].min()) if grp["_soft_s1"].notna().any() else np.nan
        best_s2 = float(grp["_soft_s2"].min()) if grp["_soft_s2"].notna().any() else np.nan
        best_s3 = float(grp["_soft_s3"].min()) if grp["_soft_s3"].notna().any() else np.nan
        theoretical_best = (
            best_s1 + best_s2 + best_s3
            if all(np.isfinite(x) for x in (best_s1, best_s2, best_s3))
            else np.nan
        )
        ideal_lap_gap = float(best_lap - theoretical_best) if np.isfinite(theoretical_best) else np.nan
        speed_trap = (
            float(grp["SpeedST"].quantile(0.95))
            if "SpeedST" in grp.columns and grp["SpeedST"].notna().any()
            else np.nan
        )

        quali_soft_times: list[float] = []
        quali_any_times: list[float] = []
        long_runs: list[dict[str, object]] = []

        for _, stint_grp in grp.groupby("Stint"):
            runs = _split_consecutive_runs(stint_grp)
            for run in runs:
                n_laps = len(run)
                raw_times = pd.to_numeric(run["LapTimeSeconds"], errors="coerce").to_numpy(dtype=float)
                soft_times = run["_soft_lap_t"].to_numpy(dtype=float)
                run_comp = _dominant_run_compound(run["Compound"])
                is_soft = bool((run["Compound"].astype(str).str.upper() == "SOFT").any())

                if cfg.quali_min_laps <= n_laps <= cfg.quali_max_laps:
                    quali_any_times.append(float(np.min(soft_times)))
                    if is_soft:
                        soft_only = soft_times[
                            (run["Compound"].astype(str).str.upper() == "SOFT").to_numpy(dtype=bool)
                        ]
                        quali_soft_times.append(
                            float(np.min(soft_only)) if len(soft_only) > 0 else float(np.min(soft_times))
                        )

                if n_laps >= cfg.race_min_laps:
                    med = float(np.median(raw_times))
                    steady_mask = raw_times <= med * 1.03
                    trimmed = raw_times[steady_mask]
                    lap_nums = pd.to_numeric(run["LapNumber"], errors="coerce").to_numpy(dtype=float)
                    if np.isnan(lap_nums).any():
                        lap_nums = np.arange(len(raw_times), dtype=float)
                    trimmed_laps = lap_nums[steady_mask]

                    # Push-cool-push guard: require >= race_min_laps steady laps and >= 70% clean ratio
                    if len(trimmed) < cfg.race_min_laps or (len(trimmed) / len(raw_times)) < 0.70:
                        continue

                    cv = float(np.std(trimmed) / max(np.mean(trimmed), 1e-6))
                    if cv > cfg.race_max_cv:
                        continue

                    # Guard against alternating mild push-cool-push inside the 3% band
                    consec_mask = np.diff(trimmed_laps) == 1
                    if np.any(consec_mask):
                        denom_step = np.minimum(trimmed[:-1][consec_mask], trimmed[1:][consec_mask])
                        step_pct = np.abs(np.diff(trimmed)[consec_mask]) / np.maximum(denom_step, 1e-6)
                        if len(step_pct) >= 2 and float(np.median(step_pct)) > cfg.steady_run_max_step_pct:
                            continue

                    x_rel = trimmed_laps - trimmed_laps[0]
                    y_fuel_corr = trimmed + fuel_burn_rate * x_rel
                    deg_slope, s_xx, detrended_mad, within_ss, dof = _robust_deg_slope_details(
                        y_fuel_corr, x_rel
                    )
                    long_runs.append(
                        {
                            "compound": run_comp,
                            "n_laps": float(len(trimmed)),
                            "raw_median_pace": float(np.median(trimmed)),
                            "deg_slope": deg_slope,
                            "s_xx": s_xx,
                            "consistency": detrended_mad,
                            "within_ss": within_ss,
                            "dof": dof,
                        }
                    )
                    if run_comp in _DRY_COMPOUNDS:
                        all_lr_compounds.append(run_comp)

        if quali_soft_times:
            quali_pace = float(min(quali_soft_times))
        elif quali_any_times:
            quali_pace = float(min(quali_any_times))
        else:
            quali_pace = best_lap

        driver_long_runs[drv_str] = long_runs
        driver_meta.append(
            {
                "Driver": drv_str,
                "Team": team,
                "best_lap": best_lap,
                "quali_pace": quali_pace,
                "best_s1": best_s1,
                "best_s2": best_s2,
                "best_s3": best_s3,
                "theoretical_best": theoretical_best,
                "ideal_lap_gap": ideal_lap_gap,
                "speed_trap_kmh": speed_trap,
                "n_clean_laps": float(len(grp)),
            }
        )

    # Resolve modal long-run compound (MEDIUM-equivalent tie-break)
    if all_lr_compounds:
        lr_counts = Counter(all_lr_compounds)
        max_cnt = max(lr_counts.values())
        modal_lr_comp = next(
            (c for c in ("MEDIUM", "HARD", "SOFT") if lr_counts.get(c, 0) == max_cnt),
            "MEDIUM",
        )
    else:
        modal_lr_comp = "MEDIUM"
    modal_lr_offset = compound_offsets.get(modal_lr_comp, compound_offsets["MEDIUM"])

    # Aggregate ALL valid long-run stints per driver and pool within-stint variance
    total_within_ss = 0.0
    total_dof = 0
    raw_deg_info: dict[str, tuple[float, float]] = {}

    for meta in driver_meta:
        drv_str = str(meta["Driver"])
        lrs = driver_long_runs.get(drv_str, [])
        if lrs:
            tot_n = float(sum(float(r["n_laps"]) for r in lrs))
            adj_paces = [
                float(r["raw_median_pace"])
                - (
                    compound_offsets[str(r["compound"])] - modal_lr_offset
                    if str(r["compound"]) in compound_offsets
                    else 0.0
                )
                for r in lrs
            ]
            meta["long_run_pace"] = float(
                sum(float(r["n_laps"]) * p for r, p in zip(lrs, adj_paces)) / tot_n
            )
            meta["long_run_consistency"] = float(
                sum(float(r["n_laps"]) * float(r["consistency"]) for r in lrs) / tot_n
            )
            meta["long_run_laps"] = tot_n

            valid_deg = [r for r in lrs if np.isfinite(float(r["deg_slope"])) and float(r["s_xx"]) > 0.0]
            if valid_deg:
                tot_s_xx = float(sum(float(r["s_xx"]) for r in valid_deg))
                raw_slope = float(
                    sum(float(r["s_xx"]) * float(r["deg_slope"]) for r in valid_deg) / tot_s_xx
                )
                raw_deg_info[drv_str] = (raw_slope, tot_s_xx)
                meta["tire_deg_slope"] = raw_slope
                for r in valid_deg:
                    total_within_ss += float(r["within_ss"])
                    total_dof += int(r["dof"])
            else:
                meta["tire_deg_slope"] = np.nan
        else:
            meta["long_run_pace"] = np.nan
            meta["tire_deg_slope"] = np.nan
            meta["long_run_consistency"] = np.nan
            meta["long_run_laps"] = 0.0

    # DerSimonian-Laird Empirical-Bayes shrinkage across the grid
    if len(raw_deg_info) >= 2:
        pooled_sigma_sq = max(
            total_within_ss / max(total_dof, 1),
            cfg.deg_min_lap_sigma_sq,
        )
        drvs_deg = list(raw_deg_info.keys())
        y_arr = np.array([raw_deg_info[d][0] for d in drvs_deg], dtype=float)
        sxx_arr = np.array([raw_deg_info[d][1] for d in drvs_deg], dtype=float)
        v_arr = pooled_sigma_sq / np.maximum(sxx_arr, 1e-9)
        w_fe = 1.0 / v_arr
        sum_w = float(np.sum(w_fe))
        mu_fe = float(np.dot(w_fe, y_arr) / sum_w)
        q_stat = float(np.dot(w_fe, (y_arr - mu_fe) ** 2))
        c_denom = sum_w - float(np.dot(w_fe, w_fe)) / sum_w
        if c_denom > 0.0:
            tau_sq = max((q_stat - (len(drvs_deg) - 1)) / c_denom, cfg.deg_prior_tau_sq)
        else:
            tau_sq = cfg.deg_prior_tau_sq

        w_re = 1.0 / (v_arr + tau_sq)
        mu_eb = float(np.dot(w_re, y_arr) / np.sum(w_re))
        b_factors = tau_sq / (tau_sq + v_arr)
        shrunk = mu_eb + b_factors * (y_arr - mu_eb)
        shrunk_map = {d: float(val) for d, val in zip(drvs_deg, shrunk)}
        for meta in driver_meta:
            d = str(meta["Driver"])
            if d in shrunk_map:
                meta["tire_deg_slope"] = shrunk_map[d]

    return pd.DataFrame(driver_meta)
