"""Estimands 4 & 5: Era-Aware WDC & WCC Championship Simulator and Causal Backtest.

Implements:
- Exact historical FIA Formula 1 scoring rules (2022-2026):
  - Main Race points: 25-18-15-12-10-8-6-4-2-1
  - Sprint Race points: 8-7-6-5-4-3-2-1
  - Fastest Lap +1 point for top-10 finishers in 2022-2024 ONLY (abolished in 2025+)
  - Art. 7.2 lexicographic countback tie-breaking (most P1s, then P2s, ..., then PNs)
  - Driver-follows-points (WDC) vs. Constructor-retains-points (WCC) across seat swaps
- Strictly causal checkpoint ledger construction (`round_num <= upto_round`)
- Joint Monte Carlo remaining-season simulator with correlated teammate AR(1)
  upgrade drift + team-weekend shocks vs. independent i.i.d. Henderson & Kirrane (2018) ablation
- All-rounds causal championship backtest comparing:
  1. `naive_ytd_pace`
  2. `attrition_pure_history_iid`
  3. `attrition_hierarchical_correlated`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from f1_predictor.models.attrition import (
    REGULATION_BREAK_YEARS,
    HierarchicalAttritionModel,
    compute_hdi,
    ensure_round_num_column,
    resolve_constructor_lineage,
    resolve_lineage_safe,
    resolve_race_timestamps,
)

FIA_MAIN_POINTS: list[int] = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]
FIA_SPRINT_POINTS: list[int] = [8, 7, 6, 5, 4, 3, 2, 1]
KEY_CHECKPOINTS: tuple[int, ...] = (0, 1, 5, 10, 15, 20)

_UNCLASSIFIED_STATUSES: frozenset[str] = frozenset({"DSQ", "DNS", "EX", "EXCLUDED", "WD"})


def has_fastest_lap_point(year: int) -> bool:
    """Return True if Fastest Lap +1 point for top-10 finishers applies in `year`."""
    yr = int(year)
    return 2022 <= yr <= 2024


def _is_unclassified_status(status: object) -> bool:
    if status is None or pd.isna(status):
        return False
    return str(status).strip().upper() in _UNCLASSIFIED_STATUSES


def _main_points_from_row(row: MappingLike | pd.Series) -> float:
    if "race_points" in row and pd.notna(row["race_points"]):
        return float(row["race_points"])
    if "race_status" in row and _is_unclassified_status(row["race_status"]):
        return 0.0
    pos = pd.to_numeric(row.get("race_position", np.nan), errors="coerce")
    if np.isfinite(pos):
        p_int = int(round(float(pos)))
        if 1 <= p_int <= 10:
            return float(FIA_MAIN_POINTS[p_int - 1])
    return 0.0


def _sprint_points_from_row(row: MappingLike | pd.Series) -> float:
    if "sprint_points" in row and pd.notna(row["sprint_points"]):
        return float(row["sprint_points"])
    s_pos = pd.to_numeric(row.get("sprint_race_pos", np.nan), errors="coerce")
    if np.isfinite(s_pos):
        p_int = int(round(float(s_pos)))
        if 1 <= p_int <= 8:
            return float(FIA_SPRINT_POINTS[p_int - 1])
    return 0.0


MappingLike = dict[str, Any]


@dataclass
class ChampionshipLedger:
    """Causal year-to-date championship ledger up to `upto_round`."""

    year: int
    upto_round: int
    drivers: list[str]
    constructors: list[str]
    wdc_pts: dict[str, float]
    wcc_pts: dict[str, float]
    wdc_pos_counts: dict[str, np.ndarray]
    wcc_pos_counts: dict[str, np.ndarray]
    active_driver_team: dict[str, str]
    active_lineup: dict[str, list[str]]
    driver_team_labels: dict[str, str]
    max_pos: int


@dataclass
class ChampionshipForecast:
    """Monte Carlo remaining-season forecast for WDC and WCC."""

    year: int
    upto_round: int
    remaining_rounds: list[int]
    n_sims: int
    correlated: bool
    wdc_table: pd.DataFrame
    wcc_table: pd.DataFrame
    ledger: ChampionshipLedger


@dataclass
class ChampionshipBacktestBundle:
    """All-rounds causal championship backtest results for Estimands 4 & 5."""

    per_checkpoint_metrics: pd.DataFrame
    summary_eval: pd.DataFrame
    summary_stress_test: pd.DataFrame
    checkpoint_summary_eval: pd.DataFrame
    checkpoint_summary_stress_test: pd.DataFrame
    ground_truth_wdc: pd.DataFrame
    ground_truth_wcc: pd.DataFrame
    eval_years: tuple[int, ...]
    stress_test_years: tuple[int, ...]


def build_ytd_ledger(season_df: pd.DataFrame, upto_round: int) -> ChampionshipLedger:
    """Build strictly causal WDC/WCC ledger from rounds `<= upto_round`.

    At `upto_round == 0`, reads ONLY the Round 1 entry roster (`Driver`, `Team`,
    `constructor_lineage_id`) with zero race results or future points.
    Across mid-season seat swaps, WDC points follow `Driver` while WCC points
    remain with `constructor_lineage_id`.
    """
    if len(season_df) == 0:
        raise ValueError("season_df must not be empty.")

    work = season_df.copy()
    work["_round_num"] = ensure_round_num_column(work).astype(int)
    year = int(pd.to_numeric(work["year"], errors="coerce").dropna().iloc[0]) if "year" in work.columns else 0

    max_field = int(work.groupby("_round_num").size().max()) if len(work) > 0 else 20
    max_pos = max(25, max_field + 2)
    upto_r = int(upto_round)

    wdc_pts: dict[str, float] = {}
    wcc_pts: dict[str, float] = {}
    wdc_pos_counts: dict[str, np.ndarray] = {}
    wcc_pos_counts: dict[str, np.ndarray] = {}
    active_driver_team: dict[str, str] = {}
    driver_team_labels: dict[str, str] = {}

    def _ensure_driver(d: str) -> None:
        if d not in wdc_pts:
            wdc_pts[d] = 0.0
            wdc_pos_counts[d] = np.zeros(max_pos, dtype=np.int32)

    def _ensure_constructor(c: str) -> None:
        if c not in wcc_pts:
            wcc_pts[c] = 0.0
            wcc_pos_counts[c] = np.zeros(max_pos, dtype=np.int32)

    if upto_r <= 0:
        first_round = int(work["_round_num"].min())
        r1 = work[work["_round_num"] == first_round].sort_values("Driver", kind="mergesort")
        has_lin_col = "constructor_lineage_id" in r1.columns
        for _, row in r1.iterrows():
            drv = str(row["Driver"])
            raw_team = row.get("Team", "")
            if has_lin_col and pd.notna(row.get("constructor_lineage_id")):
                lin = str(row["constructor_lineage_id"])
            else:
                lin = resolve_lineage_safe(raw_team, drv)
            _ensure_driver(drv)
            _ensure_constructor(lin)
            active_driver_team[drv] = lin
            driver_team_labels[drv] = "" if pd.isna(raw_team) else str(raw_team)

        lineup: dict[str, list[str]] = {c: [] for c in sorted(wcc_pts.keys())}
        for drv in sorted(wdc_pts.keys()):
            lin = active_driver_team[drv]
            if len(lineup[lin]) < 2:
                lineup[lin].append(drv)

        return ChampionshipLedger(
            year=year,
            upto_round=0,
            drivers=sorted(wdc_pts.keys()),
            constructors=sorted(wcc_pts.keys()),
            wdc_pts=wdc_pts,
            wcc_pts=wcc_pts,
            wdc_pos_counts=wdc_pos_counts,
            wcc_pos_counts=wcc_pos_counts,
            active_driver_team=active_driver_team,
            active_lineup=lineup,
            driver_team_labels=driver_team_labels,
            max_pos=max_pos,
        )

    hist = work[work["_round_num"] <= upto_r].sort_values(["_round_num", "Driver"], kind="mergesort")
    has_lin_col = "constructor_lineage_id" in hist.columns
    has_race_pts = "race_points" in hist.columns
    has_sprint_pts = "sprint_points" in hist.columns
    has_sprint_pos = "sprint_race_pos" in hist.columns
    has_status = "race_status" in hist.columns

    last_valid_lin: dict[str, str] = {}
    last_valid_label: dict[str, str] = {}
    team_drv_stats: dict[tuple[str, str], list[int]] = {}  # (lin, drv) -> [last_round, count]

    r_nums = hist["_round_num"].to_numpy(dtype=int)
    drvs = hist["Driver"].fillna("UNK").astype(str).tolist()
    teams_raw = hist["Team"].tolist() if "Team" in hist.columns else [""] * len(hist)
    lins_col = hist["constructor_lineage_id"].tolist() if has_lin_col else [None] * len(hist)
    r_pos_arr = pd.to_numeric(hist["race_position"], errors="coerce").to_numpy(dtype=float) if "race_position" in hist.columns else np.full(len(hist), np.nan)
    r_pts_arr = pd.to_numeric(hist["race_points"], errors="coerce").to_numpy(dtype=float) if has_race_pts else np.full(len(hist), np.nan)
    s_pts_arr = pd.to_numeric(hist["sprint_points"], errors="coerce").to_numpy(dtype=float) if has_sprint_pts else np.full(len(hist), np.nan)
    s_pos_arr = pd.to_numeric(hist["sprint_race_pos"], errors="coerce").to_numpy(dtype=float) if has_sprint_pos else np.full(len(hist), np.nan)
    status_arr = hist["race_status"].tolist() if has_status else [None] * len(hist)

    for i in range(len(hist)):
        rn = int(r_nums[i])
        drv = drvs[i]
        raw_team = teams_raw[i]
        lin_override = lins_col[i]

        if lin_override is not None and pd.notna(lin_override) and str(lin_override).strip():
            lin = str(lin_override).strip()
            last_valid_lin[drv] = lin
            if raw_team is not None and not pd.isna(raw_team) and str(raw_team).strip():
                last_valid_label[drv] = str(raw_team).strip()
        elif raw_team is not None and not pd.isna(raw_team) and str(raw_team).strip():
            lin = resolve_lineage_safe(raw_team, drv)
            last_valid_lin[drv] = lin
            last_valid_label[drv] = str(raw_team).strip()
        else:
            lin = last_valid_lin.get(drv, resolve_lineage_safe(None, drv))

        _ensure_driver(drv)
        _ensure_constructor(lin)
        active_driver_team[drv] = lin
        driver_team_labels[drv] = last_valid_label.get(drv, "")

        stat = team_drv_stats.get((lin, drv))
        if stat is None:
            team_drv_stats[(lin, drv)] = [rn, 1]
        else:
            stat[0] = max(stat[0], rn)
            stat[1] += 1

        unclassified = _is_unclassified_status(status_arr[i])
        if np.isfinite(r_pts_arr[i]):
            main_pts = float(r_pts_arr[i])
        elif not unclassified and np.isfinite(r_pos_arr[i]):
            p_int = int(round(r_pos_arr[i]))
            main_pts = float(FIA_MAIN_POINTS[p_int - 1]) if 1 <= p_int <= 10 else 0.0
        else:
            main_pts = 0.0

        if np.isfinite(s_pts_arr[i]):
            sprint_pts = float(s_pts_arr[i])
        elif np.isfinite(s_pos_arr[i]):
            sp_int = int(round(s_pos_arr[i]))
            sprint_pts = float(FIA_SPRINT_POINTS[sp_int - 1]) if 1 <= sp_int <= 8 else 0.0
        else:
            sprint_pts = 0.0

        wdc_pts[drv] += main_pts + sprint_pts
        wcc_pts[lin] += main_pts + sprint_pts

        if not unclassified and np.isfinite(r_pos_arr[i]):
            p_int = int(round(r_pos_arr[i]))
            if 1 <= p_int <= max_pos:
                wdc_pos_counts[drv][p_int - 1] += 1
                wcc_pos_counts[lin][p_int - 1] += 1

    # Determine each constructor's active 2-car lineup as of `upto_round`
    drivers_sorted = sorted(wdc_pts.keys())
    constructors_sorted = sorted(wcc_pts.keys())
    active_lineup: dict[str, list[str]] = {c: [] for c in constructors_sorted}

    by_team: dict[str, list[tuple[int, int, str]]] = {c: [] for c in constructors_sorted}
    for drv in drivers_sorted:
        lin = active_driver_team[drv]
        last_r, n_starts = team_drv_stats.get((lin, drv), [0, 0])
        by_team[lin].append((last_r, n_starts, drv))

    for lin in constructors_sorted:
        # Most recent round for team desc, total starts desc, driver name asc
        cands = sorted(by_team[lin], key=lambda t: (-t[0], -t[1], t[2]))
        active_lineup[lin] = [t[2] for t in cands[:2]]

    return ChampionshipLedger(
        year=year,
        upto_round=upto_r,
        drivers=drivers_sorted,
        constructors=constructors_sorted,
        wdc_pts=wdc_pts,
        wcc_pts=wcc_pts,
        wdc_pos_counts=wdc_pos_counts,
        wcc_pos_counts=wcc_pos_counts,
        active_driver_team=active_driver_team,
        active_lineup=active_lineup,
        driver_team_labels=driver_team_labels,
        max_pos=max_pos,
    )


def rank_with_countback(points: np.ndarray, pos_counts: np.ndarray) -> np.ndarray:
    """Vectorized FIA Art. 7.2 lexicographic ranking across all simulations.

    Ranks by:
      1. `points` descending
      2. P1 finishes (`pos_counts[..., 0]`) descending
      3. P2 finishes (`pos_counts[..., 1]`) descending, ..., PN descending

    Accepts either `(K,)` + `(K, P)` (returns `(K,)`) or `(M, K)` + `(M, K, P)`
    (returns `(M, K)` with integer ranks `1..K`).
    """
    pts = np.asarray(points, dtype=np.float64)
    pc = np.asarray(pos_counts, dtype=np.int64)
    squeeze_out = pts.ndim == 1
    if squeeze_out:
        pts = pts[None, :]
        pc = pc[None, :, :]

    if pts.ndim != 2 or pc.ndim != 3 or pc.shape[:2] != pts.shape:
        raise ValueError(f"Incompatible shapes for rank_with_countback: points={pts.shape}, pos_counts={pc.shape}.")

    M, K = pts.shape
    P = pc.shape[2]
    if K == 0:
        return np.empty((M, 0), dtype=np.int16) if not squeeze_out else np.empty(0, dtype=np.int16)

    # np.lexsort uses the LAST key as primary sort key
    tie_idx = np.broadcast_to(np.arange(K, dtype=np.int64), (M, K))
    keys = [tie_idx] + [-pc[:, :, p] for p in range(P - 1, -1, -1)] + [-pts]
    order = np.lexsort(tuple(keys), axis=1)

    ranks = np.empty((M, K), dtype=np.int16)
    rank_vals = np.broadcast_to(np.arange(1, K + 1, dtype=np.int16)[None, :], (M, K))
    np.put_along_axis(ranks, order, rank_vals, axis=1)
    return ranks[0] if squeeze_out else ranks


def _summarize_mc_standings(
    names: list[str],
    ytd_pts: np.ndarray,
    total_pts: np.ndarray,
    ranks: np.ndarray,
    *,
    id_col: str,
    extra_cols: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """Summarize `(M, K)` Monte Carlo points and ranks into calibrated standing tables."""
    k = len(names)
    k3 = min(3, k)
    if k > 0:
        pct_pts = np.percentile(total_pts, [10, 25, 50, 75, 90], axis=0)
        pts_hdi_low, pts_hdi_high = compute_hdi(total_pts, cred_mass=0.6827)
        pct_rnk = np.percentile(ranks, [10, 50, 90], axis=0)
    else:
        empty = np.empty(0, dtype=np.float64)
        pct_pts = np.empty((5, 0), dtype=np.float64)
        pts_hdi_low, pts_hdi_high = empty, empty
        pct_rnk = np.empty((3, 0), dtype=np.float64)

    data: dict[str, Any] = {id_col: names}
    if extra_cols:
        for col, vals in extra_cols.items():
            data[col] = vals
    data.update(
        {
            "ytd_points": ytd_pts.astype(np.float64),
            "expected_final_points": total_pts.mean(axis=0) if k > 0 else np.empty(0, dtype=np.float64),
            "points_hdi_low": pts_hdi_low,
            "points_hdi_high": pts_hdi_high,
            "points_p10": pct_pts[0],
            "points_p25": pct_pts[1],
            "points_p50": pct_pts[2],
            "points_p75": pct_pts[3],
            "points_p90": pct_pts[4],
            "p_champion": (ranks == 1).mean(axis=0) if k > 0 else np.empty(0, dtype=np.float64),
            "p_top3": (ranks <= k3).mean(axis=0) if k > 0 else np.empty(0, dtype=np.float64),
            "expected_final_rank": ranks.mean(axis=0) if k > 0 else np.empty(0, dtype=np.float64),
            "rank_p10": pct_rnk[0],
            "rank_p50": pct_rnk[1],
            "rank_p90": pct_rnk[2],
        }
    )
    df = pd.DataFrame(data)
    return df.sort_values(
        ["expected_final_rank", "expected_final_points"],
        ascending=[True, False],
        kind="mergesort",
    ).reset_index(drop=True)


def _extract_remaining_schedule(season_df: pd.DataFrame, upto_round: int) -> list[tuple[int, str]]:
    """Return sorted `(round_num, weekend_format)` for future rounds `> upto_round`."""
    work = season_df.copy()
    work["_round_num"] = ensure_round_num_column(work).astype(int)
    rem = work[work["_round_num"] > int(upto_round)]
    if len(rem) == 0:
        return []
    sched: list[tuple[int, str]] = []
    has_fmt = "weekend_format" in rem.columns
    for r_num, grp in rem.groupby("_round_num", sort=True):
        fmt = "standard"
        if has_fmt:
            fmts = grp["weekend_format"].dropna().astype(str).str.lower()
            if len(fmts) > 0:
                fmt = fmts.iloc[0]
        sched.append((int(r_num), fmt))
    return sched


def _simulate_season_from_ledger(
    ledger: ChampionshipLedger,
    remaining_schedule: list[tuple[int, str]],
    model: HierarchicalAttritionModel,
    *,
    n_sims: int,
    correlated: bool,
    rho_upgrade: float,
    sigma_upgrade: float,
    sigma_team_wk: float,
    sigma_drv_wk: float,
    gen: np.random.Generator,
) -> ChampionshipForecast:
    """Core vectorized Monte Carlo remaining-season engine."""
    target_year = ledger.year
    M = int(n_sims)
    all_drivers = ledger.drivers
    all_constructors = ledger.constructors
    D_all = len(all_drivers)
    C_all = len(all_constructors)
    max_pos = ledger.max_pos

    drv_to_all_idx = {d: i for i, d in enumerate(all_drivers)}
    con_to_idx = {c: i for i, c in enumerate(all_constructors)}

    # Active simulation grid (at most 2 drivers per constructor)
    sim_drivers: list[str] = []
    sim_teams: list[str] = []
    sim_lineages: list[str] = []
    sim_c_idx_list: list[int] = []
    active_to_all_list: list[int] = []

    for c in all_constructors:
        for d in ledger.active_lineup.get(c, []):
            sim_drivers.append(d)
            sim_teams.append(ledger.driver_team_labels.get(d, ""))
            sim_lineages.append(c)
            sim_c_idx_list.append(con_to_idx[c])
            active_to_all_list.append(drv_to_all_idx[d])

    N_sim = len(sim_drivers)
    sim_c_idx = np.asarray(sim_c_idx_list, dtype=np.int64)
    active_to_all = np.asarray(active_to_all_list, dtype=np.int64)

    ytd_wdc_arr = np.array([ledger.wdc_pts[d] for d in all_drivers], dtype=np.float64)
    ytd_wcc_arr = np.array([ledger.wcc_pts[c] for c in all_constructors], dtype=np.float64)
    ytd_wdc_pos = np.stack([ledger.wdc_pos_counts[d] for d in all_drivers], axis=0) if D_all > 0 else np.zeros((0, max_pos), dtype=np.int32)
    ytd_wcc_pos = np.stack([ledger.wcc_pos_counts[c] for c in all_constructors], axis=0) if C_all > 0 else np.zeros((0, max_pos), dtype=np.int32)

    fut_wdc_pts = np.zeros((M, N_sim), dtype=np.float64)
    fut_wdc_pos = np.zeros((M, N_sim, max_pos), dtype=np.int32)

    if len(remaining_schedule) > 0 and N_sim > 0:
        entry_df = pd.DataFrame(
            {
                "Driver": sim_drivers,
                "Team": sim_teams,
                "constructor_lineage_id": sim_lineages,
                "year": target_year,
            }
        )
        theta_base, _, _, _, _, _ = model.sample_entry_strength_draws(
            entry_df,
            target_year=target_year,
            n_sims=M,
            correlated=correlated,
            rng=gen,
        )

        ar1_u = np.zeros((M, C_all), dtype=np.float64) if correlated else None
        fl_active = has_fastest_lap_point(target_year)

        k_m = min(10, N_sim)
        k_s = min(8, N_sim)
        main_pts_vec = np.array(FIA_MAIN_POINTS[:k_m], dtype=np.float64)[None, :]
        sprint_pts_vec = np.array(FIA_SPRINT_POINTS[:k_s], dtype=np.float64)[None, :]
        sim_idx = np.arange(M, dtype=np.int64)[:, None]
        sim_1d = np.arange(M, dtype=np.int64)
        pos_idx = np.arange(N_sim, dtype=np.int64)[None, :]

        for _r_num, wk_fmt in remaining_schedule:
            if correlated:
                assert ar1_u is not None
                ar1_u = rho_upgrade * ar1_u + gen.normal(0.0, sigma_upgrade, size=(M, C_all))
                team_wk = gen.normal(0.0, sigma_team_wk, size=(M, C_all))
                drv_wk = gen.normal(0.0, sigma_drv_wk, size=(M, N_sim))
                theta_wk = theta_base + ar1_u[:, sim_c_idx] + team_wk[:, sim_c_idx] + drv_wk
            else:
                theta_wk = theta_base

            if wk_fmt == "sprint":
                u_s = gen.uniform(1e-12, 1.0 - 1e-12, size=(M, N_sim))
                scores_s = theta_wk + np.log(-np.log(u_s))
                order_s = np.argsort(-scores_s, axis=1)
                fut_wdc_pts[sim_idx, order_s[:, :k_s]] += sprint_pts_vec

            u_r = gen.uniform(1e-12, 1.0 - 1e-12, size=(M, N_sim))
            scores_r = theta_wk + np.log(-np.log(u_r))
            order_r = np.argsort(-scores_r, axis=1)
            top_k_drv = order_r[:, :k_m]

            fut_wdc_pts[sim_idx, top_k_drv] += main_pts_vec
            fut_wdc_pos[sim_idx, order_r, pos_idx] += 1

            if fl_active and k_m > 0:
                logits_fl = 0.25 * theta_wk[sim_idx, top_k_drv]
                u_fl = gen.uniform(1e-12, 1.0 - 1e-12, size=(M, k_m))
                k_fl = np.argmax(logits_fl - np.log(-np.log(u_fl)), axis=1)
                fl_drv = top_k_drv[sim_1d, k_fl]
                fut_wdc_pts[sim_1d, fl_drv] += 1.0

    total_wdc_pts = np.broadcast_to(ytd_wdc_arr[None, :], (M, D_all)).copy()
    total_wdc_pos = np.broadcast_to(ytd_wdc_pos[None, :, :], (M, D_all, max_pos)).copy()
    if N_sim > 0:
        total_wdc_pts[:, active_to_all] += fut_wdc_pts
        total_wdc_pos[:, active_to_all, :] += fut_wdc_pos

    wdc_ranks = rank_with_countback(total_wdc_pts, total_wdc_pos)

    # Aggregate future driver points and race counts into constructors
    total_wcc_pts = np.broadcast_to(ytd_wcc_arr[None, :], (M, C_all)).copy()
    total_wcc_pos = np.broadcast_to(ytd_wcc_pos[None, :, :], (M, C_all, max_pos)).copy()
    if N_sim > 0 and C_all > 0:
        onehot_f = np.zeros((N_sim, C_all), dtype=np.float64)
        onehot_f[np.arange(N_sim), sim_c_idx] = 1.0
        total_wcc_pts += fut_wdc_pts @ onehot_f
        for c_i in range(C_all):
            mem = sim_c_idx == c_i
            if np.any(mem):
                total_wcc_pos[:, c_i, :] += fut_wdc_pos[:, mem, :].sum(axis=1)

    wcc_ranks = rank_with_countback(total_wcc_pts, total_wcc_pos)

    wdc_table = _summarize_mc_standings(
        all_drivers,
        ytd_wdc_arr,
        total_wdc_pts,
        wdc_ranks,
        id_col="Driver",
        extra_cols={
            "constructor_lineage_id": [ledger.active_driver_team[d] for d in all_drivers],
            "Team": [ledger.driver_team_labels.get(d, "") for d in all_drivers],
        },
    )
    wcc_table = _summarize_mc_standings(
        all_constructors,
        ytd_wcc_arr,
        total_wcc_pts,
        wcc_ranks,
        id_col="constructor_lineage_id",
    )

    return ChampionshipForecast(
        year=target_year,
        upto_round=ledger.upto_round,
        remaining_rounds=[r for r, _ in remaining_schedule],
        n_sims=M,
        correlated=correlated,
        wdc_table=wdc_table,
        wcc_table=wcc_table,
        ledger=ledger,
    )


def simulate_remaining_championship(
    dataset: pd.DataFrame,
    target_year: int,
    upto_round: int,
    *,
    model: HierarchicalAttritionModel | None = None,
    hierarchical: bool = True,
    correlated: bool = True,
    mode: Literal["pure_history", "covariate"] = "pure_history",
    n_sims: int = 2000,
    rho_upgrade: float = 0.96,
    sigma_upgrade: float = 0.08,
    sigma_team_wk: float = 0.25,
    sigma_drv_wk: float = 0.15,
    rng: np.random.Generator | int | None = None,
    seed: int = 42,
) -> ChampionshipForecast:
    """Strictly causally fit (unless `model` given) and simulate remaining WDC & WCC rounds."""
    work = dataset.copy()
    work["_year"] = pd.to_numeric(work["year"], errors="coerce").astype(int)
    work["_round_num"] = ensure_round_num_column(work).astype(int)

    season_df = work[work["_year"] == int(target_year)].copy()
    if len(season_df) == 0:
        raise ValueError(f"No rows found in dataset for target_year={target_year}.")

    ledger = build_ytd_ledger(season_df, upto_round=int(upto_round))
    remaining_schedule = _extract_remaining_schedule(season_df, upto_round=int(upto_round))

    if model is None:
        train_df = work[
            (work["_year"] < int(target_year))
            | ((work["_year"] == int(target_year)) & (work["_round_num"] <= int(upto_round)))
        ].copy()

        in_year_train = train_df[train_df["_year"] == int(target_year)]
        if len(in_year_train) > 0:
            ref_ts = pd.Timestamp(resolve_race_timestamps(in_year_train).max())
        else:
            ref_ts = pd.Timestamp(f"{int(target_year)}-01-01") + pd.Timedelta(days=14)

        model = HierarchicalAttritionModel(
            mode=mode,
            hierarchical=hierarchical,
            random_state=seed,
        ).fit(train_df, reference_date=ref_ts, reference_year=int(target_year))

    if rng is None:
        gen = np.random.default_rng(seed)
    elif isinstance(rng, (int, np.integer)):
        gen = np.random.default_rng(int(rng))
    else:
        gen = rng

    return _simulate_season_from_ledger(
        ledger,
        remaining_schedule,
        model,
        n_sims=int(n_sims),
        correlated=bool(correlated),
        rho_upgrade=float(rho_upgrade),
        sigma_upgrade=float(sigma_upgrade),
        sigma_team_wk=float(sigma_team_wk),
        sigma_drv_wk=float(sigma_drv_wk),
        gen=gen,
    )


def _simulate_naive_ytd_pace(
    ledger: ChampionshipLedger,
    prev_ledger: ChampionshipLedger | None,
    n_total_rounds: int,
    n_prev_rounds: int,
    *,
    n_sims: int,
    gen: np.random.Generator,
) -> ChampionshipForecast:
    """Baseline 1: prior-year standings softmax at `r=0`; linear YTD pace + shrinking Gaussian MC at `r>=1`."""
    M = int(n_sims)
    r = ledger.upto_round
    R = max(int(n_total_rounds), 1)
    rem = max(R - r, 0)

    def _run_entity(
        names: list[str],
        ytd_dict: dict[str, float],
        prev_dict: dict[str, float],
        pos_dict: dict[str, np.ndarray],
        sigma_round_floor: float,
        tau_floor: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        K = len(names)
        ytd_arr = np.array([ytd_dict[n] for n in names], dtype=np.float64)
        pos_arr = np.stack([pos_dict[n] for n in names], axis=0) if K > 0 else np.zeros((0, ledger.max_pos), dtype=np.int32)
        if K == 0:
            return np.zeros((M, 0), dtype=np.float64), np.zeros((M, 0), dtype=np.int16)

        if r == 0:
            scale_r = float(R) / float(max(n_prev_rounds, 1))
            base = np.array([prev_dict.get(n, 0.0) * scale_r for n in names], dtype=np.float64)
            tau = max(float(np.std(base)) * 0.70, tau_floor)
            u = gen.uniform(1e-12, 1.0 - 1e-12, size=(M, K))
            # Centered Gumbel noise -> exact softmax P(rank == 1) = softmax(base / tau)
            g = (-np.log(-np.log(u)) - np.euler_gamma) * tau
            scores = base[None, :] + g
            order = np.argsort(-scores, axis=1)
            ranks = np.empty((M, K), dtype=np.int16)
            rank_vals = np.broadcast_to(np.arange(1, K + 1, dtype=np.int16)[None, :], (M, K))
            np.put_along_axis(ranks, order, rank_vals, axis=1)
            total_pts = np.maximum(scores, 0.0)
            return total_pts, ranks

        pace = ytd_arr / float(r)
        mu_final = ytd_arr + float(rem) * pace
        if rem == 0:
            total_pts = np.broadcast_to(ytd_arr[None, :], (M, K)).copy()
            pos_3d = np.broadcast_to(pos_arr[None, :, :], (M, K, ledger.max_pos)).copy()
            ranks = rank_with_countback(total_pts, pos_3d)
            return total_pts, ranks

        sd_rem = sigma_round_floor * np.sqrt(float(rem))
        z = gen.standard_normal((M, K))
        total_pts = np.maximum(ytd_arr[None, :], mu_final[None, :] + sd_rem * z)
        pos_3d = np.broadcast_to(pos_arr[None, :, :], (M, K, ledger.max_pos)).copy()
        ranks = rank_with_countback(total_pts, pos_3d)
        return total_pts, ranks

    prev_wdc = prev_ledger.wdc_pts if prev_ledger is not None else {}
    prev_wcc = prev_ledger.wcc_pts if prev_ledger is not None else {}

    wdc_tot, wdc_ranks = _run_entity(
        ledger.drivers, ledger.wdc_pts, prev_wdc, ledger.wdc_pos_counts, sigma_round_floor=7.5, tau_floor=35.0
    )
    wcc_tot, wcc_ranks = _run_entity(
        ledger.constructors, ledger.wcc_pts, prev_wcc, ledger.wcc_pos_counts, sigma_round_floor=13.0, tau_floor=65.0
    )

    wdc_ytd = np.array([ledger.wdc_pts[d] for d in ledger.drivers], dtype=np.float64)
    wcc_ytd = np.array([ledger.wcc_pts[c] for c in ledger.constructors], dtype=np.float64)

    wdc_table = _summarize_mc_standings(
        ledger.drivers,
        wdc_ytd,
        wdc_tot,
        wdc_ranks,
        id_col="Driver",
        extra_cols={
            "constructor_lineage_id": [ledger.active_driver_team[d] for d in ledger.drivers],
            "Team": [ledger.driver_team_labels.get(d, "") for d in ledger.drivers],
        },
    )
    wcc_table = _summarize_mc_standings(
        ledger.constructors,
        wcc_ytd,
        wcc_tot,
        wcc_ranks,
        id_col="constructor_lineage_id",
    )

    return ChampionshipForecast(
        year=ledger.year,
        upto_round=r,
        remaining_rounds=list(range(r + 1, R + 1)),
        n_sims=M,
        correlated=False,
        wdc_table=wdc_table,
        wcc_table=wcc_table,
        ledger=ledger,
    )


def _score_championship_table(
    pred_df: pd.DataFrame,
    true_names: list[str],
    true_pts: np.ndarray,
    true_ranks: np.ndarray,
    *,
    id_col: str,
) -> dict[str, float]:
    """Compute proper scoring rules and ranking accuracy on identical ground-truth entities."""
    by_id = pred_df.set_index(id_col)
    k = len(true_names)
    fallback_rank = float(k + 1)

    pred_pts = np.array(
        [float(by_id.loc[n, "expected_final_points"]) if n in by_id.index else 0.0 for n in true_names],
        dtype=np.float64,
    )
    pred_rank_raw = np.array(
        [float(by_id.loc[n, "expected_final_rank"]) if n in by_id.index else fallback_rank for n in true_names],
        dtype=np.float64,
    )
    p_champ = np.array(
        [float(by_id.loc[n, "p_champion"]) if n in by_id.index else 0.0 for n in true_names],
        dtype=np.float64,
    )
    p_top3 = np.array(
        [float(by_id.loc[n, "p_top3"]) if n in by_id.index else 0.0 for n in true_names],
        dtype=np.float64,
    )

    y_champ = (true_ranks == 1).astype(np.float64)
    y_top3 = (true_ranks <= min(3, k)).astype(np.float64)

    eps = 1e-6
    pc_clip = np.clip(p_champ, eps, 1.0 - eps)
    pt3_clip = np.clip(p_top3, eps, 1.0 - eps)

    brier_champ = float(np.mean((p_champ - y_champ) ** 2))
    brier_top3 = float(np.mean((p_top3 - y_top3) ** 2))
    logloss_champ = float(-np.mean(y_champ * np.log(pc_clip) + (1.0 - y_champ) * np.log(1.0 - pc_clip)))
    logloss_top3 = float(-np.mean(y_top3 * np.log(pt3_clip) + (1.0 - y_top3) * np.log(1.0 - pt3_clip)))

    winner_idx = int(np.argmax(y_champ))
    champion_nll = float(-np.log(pc_clip[winner_idx]))

    # Tie-break ordering deterministically using (-pred_pts) where unseen ranks collide
    order_key = pred_rank_raw + 1e-6 * (-pred_pts)
    rho = float(spearmanr(true_ranks, order_key).statistic) if k >= 3 else np.nan
    tau = float(kendalltau(true_ranks, order_key).statistic) if k >= 3 else np.nan
    pts_mae = float(np.mean(np.abs(pred_pts - true_pts)))

    if k > 0:
        pred_ranks = np.empty(k, dtype=np.float64)
        pts_order = np.lexsort((pred_rank_raw, -pred_pts))
        pred_ranks[pts_order] = np.arange(1, k + 1, dtype=np.float64)
        abs_pos_err = np.abs(pred_ranks - np.asarray(true_ranks, dtype=np.float64))
        pos_error_sum = float(np.sum(abs_pos_err))
        pos_mae = float(np.mean(abs_pos_err))
    else:
        pos_error_sum = np.nan
        pos_mae = np.nan

    return {
        "brier_champion": brier_champ,
        "logloss_champion": logloss_champ,
        "champion_nll": champion_nll,
        "brier_top3": brier_top3,
        "logloss_top3": logloss_top3,
        "spearman_rho": rho,
        "kendall_tau": tau,
        "points_mae": pts_mae,
        "pos_error_sum": pos_error_sum,
        "pos_mae": pos_mae,
    }


def evaluate_championship_backtest(
    dataset: pd.DataFrame,
    *,
    eval_years: Sequence[int] = (2023, 2024, 2025),
    stress_test_years: Sequence[int] = (2026,),
    n_sims: int = 1500,
    seed: int = 42,
) -> ChampionshipBacktestBundle:
    """Run causal all-rounds (`r = 0..R-1`) WDC & WCC backtest across 3 models.

    Compares:
      1. `naive_ytd_pace`
      2. `attrition_pure_history_iid`
      3. `attrition_hierarchical_correlated`

    Separates `eval_years` (2023-2025 ground-effect stability) from
    `stress_test_years` (2026 active-aero / 22-car regulation break).
    """
    work = dataset.copy()
    work["_year"] = pd.to_numeric(work["year"], errors="coerce").astype(int)
    work["_round_num"] = ensure_round_num_column(work).astype(int)
    work["_race_ts"] = resolve_race_timestamps(work)

    avail_years = set(work["_year"].unique().tolist())
    eval_yrs = tuple(int(y) for y in eval_years if int(y) in avail_years)
    stress_yrs = tuple(int(y) for y in stress_test_years if int(y) in avail_years)
    all_target_years = eval_yrs + stress_yrs

    if not all_target_years:
        raise ValueError(f"None of eval_years={eval_years} or stress_test_years={stress_test_years} found in dataset.")

    # Precompute final ground-truth standings per year (plus prior years for naive r=0)
    year_max_round: dict[int, int] = {}
    final_ledgers: dict[int, ChampionshipLedger] = {}
    gt_wdc_frames: list[pd.DataFrame] = []
    gt_wcc_frames: list[pd.DataFrame] = []

    for yr in sorted(avail_years):
        sdf = work[work["_year"] == yr].copy()
        max_r = int(sdf["_round_num"].max())
        year_max_round[yr] = max_r
        fin = build_ytd_ledger(sdf, upto_round=max_r)
        final_ledgers[yr] = fin

        if yr in all_target_years:
            d_names = fin.drivers
            d_pts = np.array([fin.wdc_pts[d] for d in d_names], dtype=np.float64)
            d_pos = np.stack([fin.wdc_pos_counts[d] for d in d_names], axis=0)
            d_ranks = rank_with_countback(d_pts, d_pos)
            gt_wdc_frames.append(
                pd.DataFrame(
                    {
                        "year": yr,
                        "Driver": d_names,
                        "constructor_lineage_id": [fin.active_driver_team[d] for d in d_names],
                        "final_points": d_pts,
                        "final_rank": d_ranks.astype(int),
                    }
                ).sort_values("final_rank")
            )

            c_names = fin.constructors
            c_pts = np.array([fin.wcc_pts[c] for c in c_names], dtype=np.float64)
            c_pos = np.stack([fin.wcc_pos_counts[c] for c in c_names], axis=0)
            c_ranks = rank_with_countback(c_pts, c_pos)
            gt_wcc_frames.append(
                pd.DataFrame(
                    {
                        "year": yr,
                        "constructor_lineage_id": c_names,
                        "final_points": c_pts,
                        "final_rank": c_ranks.astype(int),
                    }
                ).sort_values("final_rank")
            )

    gt_wdc_df = pd.concat(gt_wdc_frames, ignore_index=True) if gt_wdc_frames else pd.DataFrame()
    gt_wcc_df = pd.concat(gt_wcc_frames, ignore_index=True) if gt_wcc_frames else pd.DataFrame()

    gen = np.random.default_rng(seed)
    metric_rows: list[dict[str, Any]] = []

    for yr in all_target_years:
        sdf = work[work["_year"] == yr].copy()
        R_total = year_max_round[yr]
        fin = final_ledgers[yr]

        true_d_names = fin.drivers
        true_d_pts = np.array([fin.wdc_pts[d] for d in true_d_names], dtype=np.float64)
        true_d_ranks = rank_with_countback(true_d_pts, np.stack([fin.wdc_pos_counts[d] for d in true_d_names], axis=0))

        true_c_names = fin.constructors
        true_c_pts = np.array([fin.wcc_pts[c] for c in true_c_names], dtype=np.float64)
        true_c_ranks = rank_with_countback(true_c_pts, np.stack([fin.wcc_pos_counts[c] for c in true_c_names], axis=0))

        prev_ledger = final_ledgers.get(yr - 1)
        prev_rounds = year_max_round.get(yr - 1, R_total)
        regime = "stress_test_2026" if yr in stress_yrs else "eval_2023_2025"

        prior_years_df = work[work["_year"] < yr]

        for r in range(0, R_total):
            ledger_r = build_ytd_ledger(sdf, upto_round=r)
            rem_sched = _extract_remaining_schedule(sdf, upto_round=r)

            in_yr_r = sdf[sdf["_round_num"] <= r]
            train_r = pd.concat([prior_years_df, in_yr_r], ignore_index=True) if r > 0 else prior_years_df
            if len(in_yr_r) > 0:
                ref_ts = pd.Timestamp(in_yr_r["_race_ts"].max())
            else:
                ref_ts = pd.Timestamp(f"{yr}-01-01") + pd.Timedelta(days=14)

            # 1. Naive YTD Pace
            fc_naive = _simulate_naive_ytd_pace(
                ledger_r,
                prev_ledger,
                n_total_rounds=R_total,
                n_prev_rounds=prev_rounds,
                n_sims=n_sims,
                gen=gen,
            )

            # 2. Pure-history i.i.d. Attrition (Henderson & Kirrane 2018 ablation)
            m_iid = HierarchicalAttritionModel(
                mode="pure_history",
                hierarchical=False,
                random_state=seed,
            ).fit(train_r, reference_date=ref_ts, reference_year=yr)
            fc_iid = _simulate_season_from_ledger(
                ledger_r,
                rem_sched,
                m_iid,
                n_sims=n_sims,
                correlated=False,
                rho_upgrade=0.96,
                sigma_upgrade=0.08,
                sigma_team_wk=0.25,
                sigma_drv_wk=0.15,
                gen=gen,
            )

            # 3. Hierarchical + Correlated Teammate Attrition
            m_hier = HierarchicalAttritionModel(
                mode="pure_history",
                hierarchical=True,
                random_state=seed,
            ).fit(train_r, reference_date=ref_ts, reference_year=yr)
            fc_hier = _simulate_season_from_ledger(
                ledger_r,
                rem_sched,
                m_hier,
                n_sims=n_sims,
                correlated=True,
                rho_upgrade=0.96,
                sigma_upgrade=0.08,
                sigma_team_wk=0.25,
                sigma_drv_wk=0.15,
                gen=gen,
            )

            forecasts = {
                "naive_ytd_pace": fc_naive,
                "attrition_pure_history_iid": fc_iid,
                "attrition_hierarchical_correlated": fc_hier,
            }
            for model_name, fc in forecasts.items():
                wdc_scores = _score_championship_table(
                    fc.wdc_table, true_d_names, true_d_pts, true_d_ranks, id_col="Driver"
                )
                wdc_scores.update(
                    {
                        "estimand": "wdc",
                        "model": model_name,
                        "year": yr,
                        "round_r": r,
                        "n_remaining_rounds": len(rem_sched),
                        "regime": regime,
                    }
                )
                metric_rows.append(wdc_scores)

                wcc_scores = _score_championship_table(
                    fc.wcc_table, true_c_names, true_c_pts, true_c_ranks, id_col="constructor_lineage_id"
                )
                wcc_scores.update(
                    {
                        "estimand": "wcc",
                        "model": model_name,
                        "year": yr,
                        "round_r": r,
                        "n_remaining_rounds": len(rem_sched),
                        "regime": regime,
                    }
                )
                metric_rows.append(wcc_scores)

    per_cp = pd.DataFrame(metric_rows)
    agg_cols = [
        "brier_champion",
        "logloss_champion",
        "champion_nll",
        "brier_top3",
        "logloss_top3",
        "spearman_rho",
        "kendall_tau",
        "points_mae",
        "pos_error_sum",
        "pos_mae",
    ]

    def _summarize(df_sub: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
        if len(df_sub) == 0:
            return pd.DataFrame(columns=group_cols + agg_cols)
        return (
            df_sub.groupby(group_cols, as_index=False, sort=True)[agg_cols]
            .mean()
            .sort_values(group_cols[:-1] + ["brier_champion"], ascending=[True] * (len(group_cols) - 1) + [True])
            .reset_index(drop=True)
        )

    eval_df = per_cp[per_cp["year"].isin(eval_yrs)]
    stress_df = per_cp[per_cp["year"].isin(stress_yrs)]

    summary_eval = _summarize(eval_df, ["estimand", "model"])
    summary_stress = _summarize(stress_df, ["estimand", "model"])

    cp_eval = _summarize(eval_df[eval_df["round_r"].isin(KEY_CHECKPOINTS)], ["estimand", "round_r", "model"])
    cp_stress = _summarize(stress_df[stress_df["round_r"].isin(KEY_CHECKPOINTS)], ["estimand", "round_r", "model"])

    return ChampionshipBacktestBundle(
        per_checkpoint_metrics=per_cp,
        summary_eval=summary_eval,
        summary_stress_test=summary_stress,
        checkpoint_summary_eval=cp_eval,
        checkpoint_summary_stress_test=cp_stress,
        ground_truth_wdc=gt_wdc_df,
        ground_truth_wcc=gt_wcc_df,
        eval_years=eval_yrs,
        stress_test_years=stress_yrs,
    )
