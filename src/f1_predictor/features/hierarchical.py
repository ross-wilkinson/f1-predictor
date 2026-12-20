"""Causal hierarchical driver-nested-in-constructor rolling prior features.

Zero-leakage online state estimation:
    y_{y,r,d} = c_{y,r,team(d)} + u_{y,r,d} + eps

For every (year, round_num, Driver, Team) row, features depend STRICTLY on
past seasons (y' < y) and strictly prior rounds (r' < r) within season `y`:
  - `constructor_rolling_form` (c_hat): conjugate normal-normal carryover
    from prior season's end-of-year lineage estimate (`0.55 * c_{y-1}` across
    standard off-seasons with prior weight k_c = 2.0; shrunk to `0.15 * c_{2025}`
    with k_c = 1.0 across `REGULATION_BREAK_YEARS`; `0.0` with k_c = 1.0 for
    genuine new entrants like `cadillac_2026`), updated causally with
    exponentially decayed (0.85/round) within-season observations.
  - `driver_within_constructor_offset` (u_hat): conjugate carryover (`0.65 * u_{y-1}`
    with k_d = 3.0) updated with exponentially decayed within-team residuals
    (y_d - team_mean, computed only when >=2 valid team cars competed in r').
  - `hierarchical_prior_score`: c_hat + u_hat.
"""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np
import pandas as pd

from f1_predictor.config import REGULATION_BREAK_YEARS

CONSTRUCTOR_LINEAGE_ALIASES: dict[str, str] = {
    # Faenza lineage
    "Toro Rosso": "rb_faenza",
    "Scuderia Toro Rosso": "rb_faenza",
    "AlphaTauri": "rb_faenza",
    "Scuderia AlphaTauri": "rb_faenza",
    "RB": "rb_faenza",
    "Visa Cash App RB": "rb_faenza",
    "Racing Bulls": "rb_faenza",
    "Visa Cash App Racing Bulls": "rb_faenza",
    # Hinwil lineage
    "Sauber": "sauber_hinwil",
    "Alfa Romeo": "sauber_hinwil",
    "Alfa Romeo Racing": "sauber_hinwil",
    "Alfa Romeo F1 Team Stake": "sauber_hinwil",
    "Kick Sauber": "sauber_hinwil",
    "Stake F1 Team Kick Sauber": "sauber_hinwil",
    "Audi": "sauber_hinwil",
    "Audi F1 Team": "sauber_hinwil",
    # Enstone lineage
    "Renault": "alpine_enstone",
    "Alpine": "alpine_enstone",
    "Alpine F1 Team": "alpine_enstone",
    "BWT Alpine F1 Team": "alpine_enstone",
    # Silverstone lineage
    "Racing Point": "aston_silverstone",
    "Aston Martin": "aston_silverstone",
    "Aston Martin Aramco": "aston_silverstone",
    "Aston Martin F1 Team": "aston_silverstone",
    # Milton Keynes lineage
    "Red Bull Racing": "red_bull",
    "Red Bull": "red_bull",
    "Oracle Red Bull Racing": "red_bull",
    "RBR": "red_bull",
    # Haas lineage
    "Haas F1 Team": "haas",
    "Haas": "haas",
    "MoneyGram Haas F1 Team": "haas",
    # Cadillac (2026 new entrant)
    "Cadillac": "cadillac_2026",
    "Cadillac F1 Team": "cadillac_2026",
    "Andretti Cadillac": "cadillac_2026",
    # Maranello lineage
    "Ferrari": "ferrari",
    "Scuderia Ferrari": "ferrari",
    "FER": "ferrari",
    # Woking lineage
    "McLaren": "mclaren",
    "McLaren F1 Team": "mclaren",
    "McLaren Racing": "mclaren",
    # Brackley lineage
    "Mercedes": "mercedes",
    "Mercedes-AMG": "mercedes",
    "Mercedes-AMG Petronas": "mercedes",
    "MER": "mercedes",
    # Grove lineage
    "Williams": "williams",
    "Williams Racing": "williams",
    "Atlassian Williams Racing": "williams",
}

_CONSTRUCTOR_ALIAS_LOWER: dict[str, str] = {
    k.lower(): v for k, v in CONSTRUCTOR_LINEAGE_ALIASES.items()
}

_CONSTRUCTOR_SUBSTRING_ALIASES: tuple[tuple[str, str], ...] = (
    ("racing bulls", "rb_faenza"),
    ("alphatauri", "rb_faenza"),
    ("alpha tauri", "rb_faenza"),
    ("toro rosso", "rb_faenza"),
    ("visa cash app rb", "rb_faenza"),
    ("kick sauber", "sauber_hinwil"),
    ("alfa romeo", "sauber_hinwil"),
    ("aston martin", "aston_silverstone"),
    ("racing point", "aston_silverstone"),
    ("red bull", "red_bull"),
    ("cadillac", "cadillac_2026"),
    ("mercedes", "mercedes"),
    ("williams", "williams"),
    ("mclaren", "mclaren"),
    ("ferrari", "ferrari"),
    ("alpine", "alpine_enstone"),
    ("renault", "alpine_enstone"),
    ("sauber", "sauber_hinwil"),
    ("haas", "haas"),
    ("audi", "sauber_hinwil"),
)

_KNOWN_NEW_ENTRANT_YEARS: dict[str, int] = {
    "cadillac_2026": 2026,
}

DEFAULT_2022_CALENDAR_ROUNDS: dict[str, int] = {
    "bahrain": 1,
    "jeddah": 2,
    "melbourne": 3,
    "imola": 4,
    "miami": 5,
    "catalunya": 6,
    "monaco": 7,
    "baku": 8,
    "montreal": 9,
    "silverstone": 10,
    "austria": 11,
    "paul_ricard": 12,
    "hungaroring": 13,
    "spa_francorchamps": 14,
    "zandvoort": 15,
    "monza": 16,
    "singapore": 17,
    "suzuka": 18,
    "austin": 19,
    "mexico_city": 20,
    "interlagos": 21,
    "yas_marina_circuit": 22,
}

DEFAULT_2022_ROUND_NUMS: dict[str, int] = dict(DEFAULT_2022_CALENDAR_ROUNDS)

HIERARCHICAL_COLUMNS: list[str] = [
    "quali_constructor_rolling_form",
    "quali_driver_within_constructor_offset",
    "quali_hierarchical_prior_score",
    "quali_constructor_eff_n",
    "race_constructor_rolling_form",
    "race_driver_within_constructor_offset",
    "race_hierarchical_prior_score",
    "race_constructor_eff_n",
]

_NON_PRACTICE_IMPUTE_COLS: frozenset[str] = frozenset(
    {
        "quali_time_delta",
        "quali_position",
        "grid_position",
        "grid_penalty_delta",
        "pit_lane_start_flag",
        "quali_no_time_flag",
        "race_position",
        "sprint_race_pos",
        "sprint_quali_pos",
        "pct_slow_corners",
        "pct_medium_corners",
        "pct_fast_corners",
        "straight_fraction",
        "corners_per_km",
        "n_corners",
        "mean_apex_speed_kmh",
        *HIERARCHICAL_COLUMNS,
    }
)


def resolve_constructor_lineage(team: object, driver: object = "") -> tuple[str, bool]:
    """Map a constructor/team string to `(canonical_lineage_id, is_resolved_team)`.

    Handles `NaN`/empty strings cleanly by returning `(f"unknown_{driver}", False)`
    so unrelated missing-team drivers are never pooled together.
    """
    drv_str = "" if driver is None or pd.isna(driver) else str(driver).strip()

    if team is None or pd.isna(team):
        return f"unknown_{drv_str}", False

    raw = str(team).strip()
    lower = raw.lower()
    if not raw or lower in {"nan", "none", "null", "na", "n/a", "<na>", "unknown"}:
        return f"unknown_{drv_str}", False

    if raw in CONSTRUCTOR_LINEAGE_ALIASES:
        return CONSTRUCTOR_LINEAGE_ALIASES[raw], True
    if lower in _CONSTRUCTOR_ALIAS_LOWER:
        return _CONSTRUCTOR_ALIAS_LOWER[lower], True

    for pat, lineage in _CONSTRUCTOR_SUBSTRING_ALIASES:
        if pat in lower:
            return lineage, True

    if re.search(r"(?:^|[^a-z0-9])rb(?:$|[^a-z0-9])", lower):
        return "rb_faenza", True

    slug = re.sub(r"[^a-z0-9]+", "_", lower).strip("_")
    if not slug:
        return f"unknown_{drv_str}", False
    return slug, True


def ensure_round_num_column(df: pd.DataFrame) -> pd.Series:
    """Resolve chronological integer `round_num` (1..N per year) without mutating input."""
    if "round_num" in df.columns:
        rn = pd.to_numeric(df["round_num"], errors="coerce")
        if rn.notna().all():
            return rn.astype(int)

    if "calendar_round" in df.columns:
        cr = pd.to_numeric(df["calendar_round"], errors="coerce")
        if cr.notna().all():
            out = pd.Series(index=df.index, dtype=int)
            for _, grp in df.groupby("year", sort=False):
                ranks = cr.loc[grp.index].rank(method="dense").astype(int)
                out.loc[grp.index] = ranks
            return out

    if "round_number" in df.columns:
        rnum = pd.to_numeric(df["round_number"], errors="coerce")
        if rnum.notna().all():
            out = pd.Series(index=df.index, dtype=int)
            for _, grp in df.groupby("year", sort=False):
                ranks = rnum.loc[grp.index].rank(method="dense").astype(int)
                out.loc[grp.index] = ranks
            return out

    # Fallback: preserve order of unique circuit_key appearance per year
    out = pd.Series(index=df.index, dtype=int)
    for _, grp in df.groupby("year", sort=False):
        seen: dict[str, int] = {}
        vals: list[int] = []
        for ckey in grp["circuit_key"].astype(str):
            if ckey not in seen:
                seen[ckey] = len(seen) + 1
            vals.append(seen[ckey])
        out.loc[grp.index] = vals
    return out


def _weekend_zscore(series: pd.Series) -> pd.Series:
    """Compute within-weekend zero-mean unit-std z-scores, preserving NaNs."""
    s = pd.to_numeric(series, errors="coerce")
    valid = s.dropna()
    if len(valid) == 0:
        return pd.Series(np.nan, index=series.index, dtype=float)
    if len(valid) < 2:
        return pd.Series(0.0, index=series.index, dtype=float).where(s.notna(), np.nan)
    std = float(valid.std(ddof=0))
    if not np.isfinite(std) or std < 1e-9:
        return pd.Series(0.0, index=series.index, dtype=float).where(s.notna(), np.nan)
    return (s - float(valid.mean())) / std


def compute_weekend_standardized_signals(
    df: pd.DataFrame,
    *,
    quali_clip_seconds: float = 3.5,
    race_weight: float = 0.70,
) -> tuple[pd.Series, pd.Series]:
    """Compute strictly per-weekend standardized Qualifying and Race performance signals.

    Lower (more negative) values indicate faster / higher-finishing performance,
    matching the sign convention of `quali_time_delta` and `race_position`.
    Qualifying signals ONLY inspect qualifying columns and retain Q1 non-qualifiers
    by mapping missing-time `quali_position` values onto the weekend z-score scale
    (clipped to `[-2.5, 2.5]`).
    """
    round_nums = ensure_round_num_column(df)
    y_quali = pd.Series(np.nan, index=df.index, dtype=float)
    y_race_only = pd.Series(np.nan, index=df.index, dtype=float)

    grp_keys = pd.DataFrame({"year": df["year"].astype(int), "round_num": round_nums}, index=df.index)
    for _, idx in grp_keys.groupby(["year", "round_num"], sort=False).groups.items():
        sub = df.loc[idx]
        if "quali_time_delta" in sub.columns:
            qt = pd.to_numeric(sub["quali_time_delta"], errors="coerce")
        else:
            qt = pd.Series(np.nan, index=idx, dtype=float)

        qp = (
            pd.to_numeric(sub["quali_position"], errors="coerce")
            if "quali_position" in sub.columns
            else pd.Series(np.nan, index=idx, dtype=float)
        )

        if qt.notna().sum() >= 2:
            med = float(qt.median(skipna=True))
            qt_clipped = qt.clip(lower=med - quali_clip_seconds, upper=med + quali_clip_seconds)
            zq = _weekend_zscore(qt_clipped)

            missing_q_mask = qt.isna() & qp.notna()
            if missing_q_mask.any():
                z_pos = _weekend_zscore(qp)
                med_qp = float(qp.median(skipna=True))
                for mi in qp[missing_q_mask].sort_values().index:
                    pos_i = float(qp.loc[mi])
                    est = float(z_pos.loc[mi]) if np.isfinite(z_pos.loc[mi]) else 0.0
                    if pos_i > med_qp:
                        faster = zq[(qp < pos_i) & zq.notna()]
                        if len(faster) > 0:
                            est = max(est, float(faster.max()) + 0.10)
                    zq.loc[mi] = float(np.clip(est, -2.5, 2.5))

            y_quali.loc[idx] = zq
        elif qp.notna().sum() >= 1:
            y_quali.loc[idx] = _weekend_zscore(qp).clip(lower=-2.5, upper=2.5)

        if "race_position" in sub.columns:
            y_race_only.loc[idx] = _weekend_zscore(sub["race_position"])

    q_weight = 1.0 - race_weight
    both_valid = y_race_only.notna() & y_quali.notna()
    y_race = pd.Series(
        np.where(
            both_valid,
            race_weight * y_race_only + q_weight * y_quali,
            np.where(y_race_only.notna(), y_race_only, y_quali),
        ),
        index=df.index,
        dtype=float,
    )
    return y_quali, y_race


def _roll_causal_prior(
    years: np.ndarray,
    rounds: np.ndarray,
    lineages: np.ndarray,
    is_known_team: np.ndarray,
    drivers: np.ndarray,
    signals: np.ndarray,
    *,
    decay: float,
    k_c: float,
    k_d: float,
    constructor_carryover: float = 0.55,
    driver_carryover: float = 0.65,
    reg_break_carryover: float = 0.15,
    k_c_new_entrant: float = 1.0,
    k_c_reg_break: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sequentially compute causal c_hat, u_hat, constructor eff_n, and new-entrant flags."""
    n = len(years)
    c_hat = np.zeros(n, dtype=float)
    u_hat = np.zeros(n, dtype=float)
    w_eff_c = np.zeros(n, dtype=float)
    new_entrant = np.zeros(n, dtype=bool)
    if n == 0:
        return c_hat, u_hat, w_eff_c, new_entrant

    min_dataset_year = int(np.min(years))
    prev_c_hat: dict[str, tuple[int, float]] = {}
    prev_u_hat: dict[str, tuple[int, float]] = {}
    seen_lineages: set[str] = set()

    for yr in np.sort(np.unique(years)):
        yr_int = int(yr)
        is_first_year = yr_int == min_dataset_year
        is_reg_break = yr_int in REGULATION_BREAK_YEARS

        yr_mask = years == yr
        yr_rounds = np.sort(np.unique(rounds[yr_mask]))
        team_hist: dict[str, list[tuple[int, float]]] = {}
        drv_resid_hist: dict[str, list[tuple[int, float]]] = {}

        # Resolve per-season starting conjugate priors (mu_0, k_0) from strictly prior years
        yr_lin_prior: dict[str, tuple[float, float, bool]] = {}
        yr_drv_prior: dict[str, tuple[float, float]] = {}
        yr_known_lineages: set[str] = set()

        for idx in np.flatnonzero(yr_mask):
            lin = str(lineages[idx])
            known = bool(is_known_team[idx])
            drv = str(drivers[idx])

            if known:
                yr_known_lineages.add(lin)
                if lin not in yr_lin_prior:
                    is_known_new = _KNOWN_NEW_ENTRANT_YEARS.get(lin) == yr_int
                    if is_first_year:
                        k0 = k_c_new_entrant if is_known_new else k_c
                        yr_lin_prior[lin] = (0.0, k0, is_known_new)
                    elif is_known_new or lin not in seen_lineages:
                        yr_lin_prior[lin] = (0.0, k_c_new_entrant, True)
                    else:
                        prev_entry = prev_c_hat.get(lin)
                        if prev_entry is None:
                            mu0_c = 0.0
                        else:
                            prev_yr, prev_c = prev_entry
                            if is_reg_break:
                                mu0_c = reg_break_carryover * prev_c
                            else:
                                gap = max(1, yr_int - prev_yr)
                                mu0_c = (constructor_carryover ** gap) * prev_c
                        k0 = k_c_reg_break if is_reg_break else k_c
                        yr_lin_prior[lin] = (mu0_c, k0, False)

            if drv not in yr_drv_prior:
                if is_first_year or drv not in prev_u_hat:
                    yr_drv_prior[drv] = (0.0, k_d)
                else:
                    prev_dyr, prev_u = prev_u_hat[drv]
                    gap_d = max(1, yr_int - prev_dyr)
                    yr_drv_prior[drv] = ((driver_carryover ** gap_d) * prev_u, k_d)

        for r in yr_rounds:
            r_int = int(r)
            r_indices = np.flatnonzero(yr_mask & (rounds == r))

            # 1. Assign strictly causal priors from y' < y and rounds r' < r ONLY
            for idx in r_indices:
                lin = str(lineages[idx])
                known = bool(is_known_team[idx])
                drv = str(drivers[idx])

                if known:
                    mu0_c, k0_c, is_new = yr_lin_prior[lin]
                    new_entrant[idx] = is_new
                    th = team_hist.get(lin)
                    if th:
                        ws = np.array([decay ** (r_int - 1 - rp) for rp, _ in th], dtype=float)
                        ys = np.array([yp for _, yp in th], dtype=float)
                        w_sum = float(ws.sum())
                        c_hat[idx] = float((k0_c * mu0_c + np.dot(ws, ys)) / (k0_c + w_sum))
                        w_eff_c[idx] = w_sum
                    else:
                        c_hat[idx] = float(mu0_c)
                        w_eff_c[idx] = 0.0
                else:
                    c_hat[idx] = 0.0
                    w_eff_c[idx] = 0.0
                    new_entrant[idx] = False

                mu0_d, k0_d = yr_drv_prior[drv]
                dh = drv_resid_hist.get(drv)
                if dh:
                    ws_d = np.array([decay ** (r_int - 1 - rp) for rp, _ in dh], dtype=float)
                    rs_d = np.array([rv for _, rv in dh], dtype=float)
                    u_hat[idx] = float((k0_d * mu0_d + np.dot(ws_d, rs_d)) / (k0_d + float(ws_d.sum())))
                else:
                    u_hat[idx] = float(mu0_d)

            # 2. Update constructor & within-constructor driver state after round r finishes
            team_groups: dict[str, list[tuple[str, float]]] = {}
            for idx in r_indices:
                if not bool(is_known_team[idx]):
                    continue
                sig_val = float(signals[idx])
                if not np.isfinite(sig_val):
                    continue
                lin = str(lineages[idx])
                drv = str(drivers[idx])
                team_groups.setdefault(lin, []).append((drv, sig_val))

            for lin, entries in team_groups.items():
                t_hist = team_hist.setdefault(lin, [])
                for _, val in entries:
                    t_hist.append((r_int, val))
                if len(entries) >= 2:
                    t_mean = float(np.mean([val for _, val in entries]))
                    for drv, val in entries:
                        drv_resid_hist.setdefault(drv, []).append((r_int, val - t_mean))

        # 3. Compute end-of-season posterior estimates for next year's carryover
        if len(yr_rounds) > 0:
            r_last = int(yr_rounds[-1])
            for lin, th in team_hist.items():
                if not th:
                    continue
                mu0_c, k0_c, _ = yr_lin_prior[lin]
                ws = np.array([decay ** (r_last - rp) for rp, _ in th], dtype=float)
                ys = np.array([yp for _, yp in th], dtype=float)
                w_sum = float(ws.sum())
                prev_c_hat[lin] = (yr_int, float((k0_c * mu0_c + np.dot(ws, ys)) / (k0_c + w_sum)))

            for drv, dh in drv_resid_hist.items():
                if not dh:
                    continue
                mu0_d, k0_d = yr_drv_prior[drv]
                ws_d = np.array([decay ** (r_last - rp) for rp, _ in dh], dtype=float)
                rs_d = np.array([rv for _, rv in dh], dtype=float)
                prev_u_hat[drv] = (yr_int, float((k0_d * mu0_d + np.dot(ws_d, rs_d)) / (k0_d + float(ws_d.sum()))))

        seen_lineages.update(yr_known_lineages)

    return c_hat, u_hat, w_eff_c, new_entrant


def compute_hierarchical_features(
    df: pd.DataFrame,
    *,
    decay: float = 0.85,
    k_c: float = 2.0,
    k_d: float = 3.0,
    constructor_carryover: float = 0.55,
    driver_carryover: float = 0.65,
    reg_break_carryover: float = 0.15,
    k_c_new_entrant: float = 1.0,
    k_c_reg_break: float = 1.0,
) -> pd.DataFrame:
    """Return a copy of `df` enriched with zero-leakage causal hierarchical features.

    Qualifying features (`quali_*`) strictly use prior Qualifying rounds (y' < y or r' < r);
    Race features (`race_*`) strictly use prior Race + Qualifying rounds (y' < y or r' < r).
    Emits `constructor_lineage_id` and `is_new_entrant`.
    """
    out = df.copy()
    round_nums = ensure_round_num_column(out)
    out["round_num"] = round_nums

    y_quali, y_race = compute_weekend_standardized_signals(out)

    years_arr = out["year"].astype(int).to_numpy()
    rounds_arr = round_nums.astype(int).to_numpy()
    teams_seq = out["Team"].tolist() if "Team" in out.columns else [None] * len(out)
    drivers_seq = out["Driver"].tolist() if "Driver" in out.columns else [""] * len(out)

    resolved = [resolve_constructor_lineage(t, d) for t, d in zip(teams_seq, drivers_seq)]
    lineages_arr = np.array([lin for lin, _ in resolved], dtype=object)
    known_arr = np.array([known for _, known in resolved], dtype=bool)
    drivers_arr = np.array(
        ["" if d is None or pd.isna(d) else str(d).strip() for d in drivers_seq],
        dtype=object,
    )

    q_c, q_u, q_w, new_ent = _roll_causal_prior(
        years_arr,
        rounds_arr,
        lineages_arr,
        known_arr,
        drivers_arr,
        y_quali.to_numpy(dtype=float),
        decay=decay,
        k_c=k_c,
        k_d=k_d,
        constructor_carryover=constructor_carryover,
        driver_carryover=driver_carryover,
        reg_break_carryover=reg_break_carryover,
        k_c_new_entrant=k_c_new_entrant,
        k_c_reg_break=k_c_reg_break,
    )
    r_c, r_u, r_w, new_ent_r = _roll_causal_prior(
        years_arr,
        rounds_arr,
        lineages_arr,
        known_arr,
        drivers_arr,
        y_race.to_numpy(dtype=float),
        decay=decay,
        k_c=k_c,
        k_d=k_d,
        constructor_carryover=constructor_carryover,
        driver_carryover=driver_carryover,
        reg_break_carryover=reg_break_carryover,
        k_c_new_entrant=k_c_new_entrant,
        k_c_reg_break=k_c_reg_break,
    )

    out["constructor_lineage_id"] = lineages_arr.astype(str)
    out["is_new_entrant"] = new_ent | new_ent_r

    out["quali_constructor_rolling_form"] = q_c
    out["quali_driver_within_constructor_offset"] = q_u
    out["quali_hierarchical_prior_score"] = q_c + q_u
    out["quali_constructor_eff_n"] = q_w

    out["race_constructor_rolling_form"] = r_c
    out["race_driver_within_constructor_offset"] = r_u
    out["race_hierarchical_prior_score"] = r_c + r_u
    out["race_constructor_eff_n"] = r_w
    return out


def apply_teammate_practice_imputation(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    shrink: float = 0.85,
) -> pd.DataFrame:
    """Borrow missing practice features strictly from the same-weekend teammate.

    Groups strictly by weekend (`year`, `round_num`/`circuit_key`) and
    `constructor_lineage_id`, skipping `unknown_*` lineages so unrelated missing-team
    drivers are never pooled. Emits `missing_fp_quali_flag` and
    `missing_fp_long_run_flag` prior to borrowing if not already present.
    """
    out = df.copy()
    if len(out) == 0:
        if "missing_fp_quali_flag" not in out.columns:
            out["missing_fp_quali_flag"] = pd.Series(dtype=float)
        if "missing_fp_long_run_flag" not in out.columns:
            out["missing_fp_long_run_flag"] = pd.Series(dtype=float)
        return out

    if "missing_fp_quali_flag" not in out.columns:
        if "quali_pace_delta" in out.columns:
            out["missing_fp_quali_flag"] = (
                pd.to_numeric(out["quali_pace_delta"], errors="coerce").isna().astype(float)
            )
        elif "best_lap_delta" in out.columns:
            out["missing_fp_quali_flag"] = (
                pd.to_numeric(out["best_lap_delta"], errors="coerce").isna().astype(float)
            )
        else:
            out["missing_fp_quali_flag"] = 0.0

    if "missing_fp_long_run_flag" not in out.columns:
        if "long_run_pace_delta" in out.columns:
            out["missing_fp_long_run_flag"] = (
                pd.to_numeric(out["long_run_pace_delta"], errors="coerce").isna().astype(float)
            )
        else:
            out["missing_fp_long_run_flag"] = 0.0

    if "constructor_lineage_id" in out.columns:
        lineages = out["constructor_lineage_id"].fillna("").astype(str)
    else:
        teams_seq = out["Team"].tolist() if "Team" in out.columns else [None] * len(out)
        drivers_seq = out["Driver"].tolist() if "Driver" in out.columns else [""] * len(out)
        lineages = pd.Series(
            [resolve_constructor_lineage(t, d)[0] for t, d in zip(teams_seq, drivers_seq)],
            index=out.index,
            dtype=str,
        )

    eligible = (~lineages.str.startswith("unknown_")) & (lineages.str.len() > 0)
    if not eligible.any():
        return out

    # Build weekend group identifier without leaking across rounds/years
    wk_parts: list[pd.Series] = []
    if "year" in out.columns:
        wk_parts.append(out["year"].astype(str))
    if "round_num" in out.columns:
        wk_parts.append(out["round_num"].astype(str))
    elif "circuit_key" in out.columns:
        wk_parts.append(out["circuit_key"].astype(str))
    if wk_parts:
        wk_key = wk_parts[0]
        for p in wk_parts[1:]:
            wk_key = wk_key + "|" + p
    else:
        wk_key = pd.Series("single_weekend", index=out.index, dtype=str)

    imputable_cols = [
        c
        for c in feature_cols
        if c in out.columns
        and c not in _NON_PRACTICE_IMPUTE_COLS
        and not str(c).startswith(("missing_", "pred_"))
    ]

    for col in imputable_cols:
        vals = pd.to_numeric(out[col], errors="coerce")
        miss_mask = eligible & vals.isna()
        if not miss_mask.any():
            continue
        grp_means = vals.where(eligible).groupby([wk_key, lineages], sort=False).transform("mean")
        can_fill = miss_mask & grp_means.notna()
        if can_fill.any():
            vals.loc[can_fill] = float(shrink) * grp_means.loc[can_fill]
            out[col] = vals

    return out
