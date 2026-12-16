"""Causal hierarchical driver-nested-in-constructor rolling prior features.

Zero-leakage online state estimation:
    y_{y,r,d} = c_{y,r,team(d)} + u_{y,r,d} + eps

For every (year, round_num, Driver, Team) row, features depend STRICTLY on
rounds r' < r within the same season `year`:
  - `constructor_rolling_form` (c_hat): exponentially decayed (0.85/round)
    mean standardized performance of constructor `c` across r' < r, shrunk
    toward 0.0 with effective sample size k_c = 2.0 driver-starts.
  - `driver_within_constructor_offset` (u_hat): exponentially decayed mean
    within-team residual (y_d - team_mean, computed only when >=2 valid team
    cars competed in round r') across r' < r, shrunk toward 0.0 with k_d = 3.0.
  - `hierarchical_prior_score`: c_hat + u_hat.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CONSTRUCTOR_LINEAGE_ALIASES: dict[str, str] = {
    "AlphaTauri": "rb_faenza",
    "RB": "rb_faenza",
    "Racing Bulls": "rb_faenza",
    "Alfa Romeo": "sauber_hinwil",
    "Kick Sauber": "sauber_hinwil",
    "Audi": "sauber_hinwil",
}

DEFAULT_2022_CALENDAR_ROUNDS: dict[str, int] = {
    "bahrain": 1,
    "monaco": 7,
    "silverstone": 10,
    "austria": 11,
    "monza": 16,
}

DEFAULT_2022_ROUND_NUMS: dict[str, int] = {
    "bahrain": 1,
    "monaco": 2,
    "silverstone": 3,
    "austria": 4,
    "monza": 5,
}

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
    Qualifying signals ONLY inspect qualifying columns; Race signals combine
    within-weekend standardized race finish (`race_weight`) and qualifying pace
    (`1 - race_weight`) for use exclusively on strictly later rounds.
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

        if qt.notna().sum() >= 2:
            med = float(qt.median(skipna=True))
            qt_clipped = qt.clip(lower=med - quali_clip_seconds, upper=med + quali_clip_seconds)
            y_quali.loc[idx] = _weekend_zscore(qt_clipped)
        elif "quali_position" in sub.columns:
            y_quali.loc[idx] = _weekend_zscore(sub["quali_position"])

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
    teams: np.ndarray,
    drivers: np.ndarray,
    signals: np.ndarray,
    *,
    decay: float,
    k_c: float,
    k_d: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sequentially compute causal c_hat, u_hat, and constructor effective sample size."""
    n = len(years)
    c_hat = np.zeros(n, dtype=float)
    u_hat = np.zeros(n, dtype=float)
    w_eff_c = np.zeros(n, dtype=float)

    for yr in np.unique(years):
        yr_mask = years == yr
        yr_rounds = np.sort(np.unique(rounds[yr_mask]))
        team_hist: dict[str, list[tuple[int, float]]] = {}
        drv_resid_hist: dict[str, list[tuple[int, float]]] = {}

        for r in yr_rounds:
            r_int = int(r)
            r_indices = np.flatnonzero(yr_mask & (rounds == r))

            # 1. Assign strictly causal priors from rounds r' < r ONLY
            for idx in r_indices:
                team = str(teams[idx])
                drv = str(drivers[idx])

                th = team_hist.get(team)
                if th:
                    ws = np.array([decay ** (r_int - 1 - rp) for rp, _ in th], dtype=float)
                    ys = np.array([yp for _, yp in th], dtype=float)
                    w_sum = float(ws.sum())
                    c_hat[idx] = float(np.dot(ws, ys) / (w_sum + k_c))
                    w_eff_c[idx] = w_sum

                dh = drv_resid_hist.get(drv)
                if dh:
                    ws_d = np.array([decay ** (r_int - 1 - rp) for rp, _ in dh], dtype=float)
                    rs_d = np.array([rv for _, rv in dh], dtype=float)
                    u_hat[idx] = float(np.dot(ws_d, rs_d) / (float(ws_d.sum()) + k_d))

            # 2. Update constructor & within-constructor driver state after round r finishes
            team_groups: dict[str, list[tuple[str, float]]] = {}
            for idx in r_indices:
                sig_val = float(signals[idx])
                if not np.isfinite(sig_val):
                    continue
                team = str(teams[idx])
                drv = str(drivers[idx])
                team_groups.setdefault(team, []).append((drv, sig_val))

            for team, entries in team_groups.items():
                t_hist = team_hist.setdefault(team, [])
                for _, val in entries:
                    t_hist.append((r_int, val))
                if len(entries) >= 2:
                    t_mean = float(np.mean([val for _, val in entries]))
                    for drv, val in entries:
                        # Equivalent to ((m - 1) / m) * (y_d - mean(y_teammates)),
                        # keeping c_hat + u_hat on exact Car + Driver|Car scale.
                        drv_resid_hist.setdefault(drv, []).append((r_int, val - t_mean))

    return c_hat, u_hat, w_eff_c


def compute_hierarchical_features(
    df: pd.DataFrame,
    *,
    decay: float = 0.85,
    k_c: float = 2.0,
    k_d: float = 3.0,
) -> pd.DataFrame:
    """Return a copy of `df` enriched with zero-leakage causal hierarchical features.

    Qualifying features (`quali_*`) strictly use prior Qualifying rounds (r' < r);
    Race features (`race_*`) strictly use prior Race + Qualifying rounds (r' < r).
    """
    out = df.copy()
    round_nums = ensure_round_num_column(out)
    out["round_num"] = round_nums

    y_quali, y_race = compute_weekend_standardized_signals(out)

    years_arr = out["year"].astype(int).to_numpy()
    rounds_arr = round_nums.astype(int).to_numpy()
    teams_arr = out["Team"].fillna("").astype(str).to_numpy() if "Team" in out.columns else np.full(len(out), "")
    drivers_arr = out["Driver"].fillna("").astype(str).to_numpy() if "Driver" in out.columns else np.full(len(out), "")

    q_c, q_u, q_w = _roll_causal_prior(
        years_arr,
        rounds_arr,
        teams_arr,
        drivers_arr,
        y_quali.to_numpy(dtype=float),
        decay=decay,
        k_c=k_c,
        k_d=k_d,
    )
    r_c, r_u, r_w = _roll_causal_prior(
        years_arr,
        rounds_arr,
        teams_arr,
        drivers_arr,
        y_race.to_numpy(dtype=float),
        decay=decay,
        k_c=k_c,
        k_d=k_d,
    )

    out["quali_constructor_rolling_form"] = q_c
    out["quali_driver_within_constructor_offset"] = q_u
    out["quali_hierarchical_prior_score"] = q_c + q_u
    out["quali_constructor_eff_n"] = q_w

    out["race_constructor_rolling_form"] = r_c
    out["race_driver_within_constructor_offset"] = r_u
    out["race_hierarchical_prior_score"] = r_c + r_u
    out["race_constructor_eff_n"] = r_w
    return out
