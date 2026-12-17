"""Hierarchical Time-Weighted Reverse Plackett-Luce ("Attrition", a.tw) Model.

Implements the Reverse Plackett-Luce survival/attrition rank-permutation likelihood
(Graves, Reese & Fitzgerald 2003; Henderson & Kirrane 2018) with nested
constructor-lineage + constructor-season + driver random effects grounded in
van Kesteren & Bergkamp (2023) and Bell et al. (2016):

    theta_{r, i} = alpha_{c(i)} + alpha_{c(i), s(r)} + delta_i + beta^T x_{r, i}

Higher `theta` indicates stronger / longer-surviving car-driver combinations.
Under Reverse Plackett-Luce, race finishing permutations pi_r = (pi_r(1), ..., pi_r(n_r))
from P1 (longest survivor) to Pn_r (first dropout / last finisher) follow:

    log P(pi_r | theta_r) = sum_{k=2}^{n_r} [ -theta_{r, pi_r(k)}
        - log sum_{m=1}^{k} exp(-theta_{r, pi_r(m)}) ]

Combined with geometric day-decay power priors w_r(t*) = xi^max((t* - t_r)_days, 0)
* gamma_reg(s(r), s*), convex L2 MAP optimization via L-BFGS-B with exact
analytical gradients, and a dense Laplace Hessian posterior covariance approximation.
"""

from __future__ import annotations

import inspect
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from f1_predictor.config import BASE_RACE_FEATURES

try:
    from f1_predictor.features.hierarchical import ensure_round_num_column
except ImportError:  # pragma: no cover

    def ensure_round_num_column(df: pd.DataFrame) -> pd.Series:
        if "round_num" in df.columns:
            rn = pd.to_numeric(df["round_num"], errors="coerce")
            if rn.notna().all():
                return rn.astype(int)
        if "round_number" in df.columns:
            rn = pd.to_numeric(df["round_number"], errors="coerce")
            if rn.notna().all():
                return rn.astype(int)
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


try:
    from f1_predictor.features.hierarchical import (
        REGULATION_BREAK_YEARS,
        resolve_constructor_lineage,
    )
except ImportError:
    REGULATION_BREAK_YEARS: tuple[int, ...] = (2026,)

    _CANONICAL_LINEAGE_MAP: dict[str, str] = {
        "alphatauri": "rb_faenza",
        "alpha tauri": "rb_faenza",
        "rb": "rb_faenza",
        "racing bulls": "rb_faenza",
        "toro rosso": "rb_faenza",
        "alfa romeo": "sauber_hinwil",
        "kick sauber": "sauber_hinwil",
        "sauber": "sauber_hinwil",
        "audi": "sauber_hinwil",
        "renault": "alpine_enstone",
        "alpine": "alpine_enstone",
        "racing point": "aston_silverstone",
        "force india": "aston_silverstone",
        "aston martin": "aston_silverstone",
        "red bull": "red_bull",
        "red bull racing": "red_bull",
        "haas": "haas",
        "haas f1 team": "haas",
        "cadillac": "cadillac_2026",
        "ferrari": "ferrari",
        "mclaren": "mclaren",
        "mercedes": "mercedes",
        "williams": "williams",
    }

    def resolve_constructor_lineage(team: object, driver: object = "") -> str:
        """Resolve canonical constructor lineage ID across team rebrands."""
        if team is None or pd.isna(team):
            drv = str(driver).strip() if driver is not None and not pd.isna(driver) else ""
            return f"unknown_{drv}" if drv else "unknown_driver"
        raw = str(team).strip()
        if not raw or raw.lower() in {"nan", "none", "null"}:
            drv = str(driver).strip() if driver is not None and not pd.isna(driver) else ""
            return f"unknown_{drv}" if drv else "unknown_driver"
        key = raw.lower()
        if key in _CANONICAL_LINEAGE_MAP:
            return _CANONICAL_LINEAGE_MAP[key]
        return key.replace(" ", "_")


_LINEAGE_ACCEPTS_DRIVER = len(inspect.signature(resolve_constructor_lineage).parameters) >= 2


def resolve_lineage_safe(team: object, driver: object = "") -> str:
    """Safely resolve constructor_lineage_id across 1-arg/2-arg and str/tuple helpers."""
    if team is None or pd.isna(team):
        drv = str(driver).strip() if driver is not None and not pd.isna(driver) else ""
        return f"unknown_{drv}" if drv else "unknown_driver"
    raw = str(team).strip()
    if not raw or raw.lower() in {"nan", "none", "null"}:
        drv = str(driver).strip() if driver is not None and not pd.isna(driver) else ""
        return f"unknown_{drv}" if drv else "unknown_driver"
    if _LINEAGE_ACCEPTS_DRIVER:
        out = resolve_constructor_lineage(raw, driver)
    else:
        out = resolve_constructor_lineage(raw)
    if isinstance(out, tuple):
        out = out[0] if len(out) > 0 else ""
    if out is None or pd.isna(out):
        drv = str(driver).strip() if driver is not None and not pd.isna(driver) else ""
        return f"unknown_{drv}" if drv else "unknown_driver"
    out_str = str(out).strip()
    if not out_str or out_str.lower() in {"nan", "none", "unknown"}:
        drv = str(driver).strip() if driver is not None and not pd.isna(driver) else ""
        return f"unknown_{drv}" if drv else "unknown_driver"
    return out_str


def resolve_race_timestamps(df: pd.DataFrame) -> pd.Series:
    """Extract tz-naive race timestamps, approximating from year + round_num * 14 days."""
    round_nums = ensure_round_num_column(df)
    years = pd.to_numeric(df["year"], errors="coerce").fillna(2022).astype(int)

    approx = pd.to_datetime(years.astype(str) + "-01-01") + pd.to_timedelta(
        round_nums.to_numpy(dtype=int) * 14, unit="D"
    )

    date_col = "race_date" if "race_date" in df.columns else ("date" if "date" in df.columns else None)
    if date_col is None:
        return approx

    parsed = pd.to_datetime(df[date_col], errors="coerce", utc=True).dt.tz_localize(None)
    return parsed.fillna(approx)


def reverse_pl_loglik_single(theta_ordered: np.ndarray) -> float:
    """Compute exact Reverse Plackett-Luce log-likelihood for one ordered race (P1..PN)."""
    n = len(theta_ordered)
    if n < 2:
        return 0.0
    eta = -np.asarray(theta_ordered, dtype=np.float64)
    cum_lse = np.logaddexp.accumulate(eta)
    return float(np.sum(eta - cum_lse))


def _reverse_pl_batch_nll_and_grad(
    eta: np.ndarray,
    mask: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Vectorized O(R * N_max) Reverse-PL weighted NLL and gradient w.r.t. theta.

    `eta` has shape `(R, N_max)` with `-theta` at `mask == True` (ordered P1..Pn_r)
    and `-inf` at `mask == False`.
    """
    cum_lse = np.logaddexp.accumulate(eta, axis=1)
    race_ll = np.sum(np.where(mask, eta - cum_lse, 0.0), axis=1)
    weighted_nll = -float(np.dot(weights, race_ll))

    neg_l = np.where(mask, -cum_lse, -np.inf)
    log_suffix = np.logaddexp.accumulate(neg_l[:, ::-1], axis=1)[:, ::-1]
    grad_ll_theta = np.where(mask, np.exp(eta + log_suffix) - 1.0, 0.0)
    grad_nll_theta = -(weights[:, None] * grad_ll_theta)
    return weighted_nll, grad_nll_theta


def compute_hdi(samples: np.ndarray, cred_mass: float = 0.6827) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact shortest Highest Density Interval (HDI) along ``axis=0``.

    For an ``(M, N)`` array of posterior/Monte Carlo draws, sorts each column
    and finds the minimum-width interval containing ``max(1, floor(cred_mass * M))``
    index steps (default ``0.6827`` ≈ ±1σ).
    """
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 0:
        raise ValueError("samples must be at least 1-dimensional.")
    squeeze_1d = arr.ndim == 1
    if squeeze_1d:
        arr = arr[:, None]
    m, n = arr.shape
    if m == 0:
        raise ValueError("samples must be non-empty along axis=0.")
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty

    sorted_s = np.sort(arr, axis=0)
    if m == 1:
        low = sorted_s[0].copy()
        high = sorted_s[0].copy()
    else:
        n_in = min(max(1, int(np.floor(float(cred_mass) * m))), m - 1)
        widths = sorted_s[n_in:] - sorted_s[: m - n_in]
        best_idx = np.argmin(widths, axis=0)
        cols = np.arange(n)
        low = sorted_s[best_idx, cols]
        high = sorted_s[best_idx + n_in, cols]

    if squeeze_1d:
        return np.asarray(low[0], dtype=np.float64), np.asarray(high[0], dtype=np.float64)
    return low, high


@dataclass
class AttritionRaceForecast:
    """Probabilistic full-field race forecast from Monte Carlo Reverse-PL simulation."""

    driver_probs: pd.DataFrame
    sim_orders: np.ndarray  # (M, N) int16: driver indices (0..N-1 in driver_probs) ordered P1..PN
    sim_ranks: np.ndarray  # (M, N) int16: finishing ranks 1..N aligned to driver_probs rows
    theta_draws: np.ndarray | None = None  # (M, N) float64: posterior predictive latent strengths
    target_year: int | None = None
    n_sims: int = 4000

    def leaderboard(self) -> pd.DataFrame:
        """Return `driver_probs` sorted by `expected_rank` ascending."""
        return self.driver_probs.sort_values("expected_rank", ascending=True).reset_index(drop=True)


def score_race_probabilities(
    forecast: AttritionRaceForecast,
    actual_positions: pd.DataFrame | pd.Series | Mapping[str, float] | Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Evaluate proper scoring rules on a race forecast vs realized finishing order.

    Returns:
        dict with `brier_win`, `brier_top3`, `brier_top10`, `log_loss_win`,
        `log_loss_top3`, `order_log_score` (and `order_log_score_map`).
    """
    dp = forecast.driver_probs
    drivers = dp["Driver"].astype(str).tolist()
    n = len(drivers)

    if isinstance(actual_positions, pd.DataFrame):
        pos_col = "race_position" if "race_position" in actual_positions.columns else "position"
        mapping = {
            str(d): float(p)
            for d, p in zip(actual_positions["Driver"], pd.to_numeric(actual_positions[pos_col], errors="coerce"))
        }
        act_pos = np.array([mapping.get(d, np.nan) for d in drivers], dtype=np.float64)
    elif isinstance(actual_positions, Mapping):
        act_pos = np.array([float(actual_positions.get(d, np.nan)) for d in drivers], dtype=np.float64)
    elif isinstance(actual_positions, pd.Series) and set(map(str, actual_positions.index)) >= set(drivers):
        s_map = {str(k): float(v) for k, v in actual_positions.items()}
        act_pos = np.array([s_map.get(d, np.nan) for d in drivers], dtype=np.float64)
    else:
        arr = np.asarray(actual_positions, dtype=np.float64)
        if len(arr) != n:
            raise ValueError(f"Expected {n} actual positions matching driver_probs, got {len(arr)}.")
        act_pos = arr

    valid = np.isfinite(act_pos)
    if int(valid.sum()) < 2:
        return {
            "brier_win": np.nan,
            "brier_top3": np.nan,
            "brier_top10": np.nan,
            "log_loss_win": np.nan,
            "log_loss_top3": np.nan,
            "order_log_score": np.nan,
            "order_log_score_map": np.nan,
        }

    pos_v = act_pos[valid]
    p_win = dp["p_win"].to_numpy(dtype=np.float64)[valid]
    p_top3 = dp["p_top3"].to_numpy(dtype=np.float64)[valid]
    p_top10 = dp["p_top10"].to_numpy(dtype=np.float64)[valid]
    theta_hat = dp["theta_hat"].to_numpy(dtype=np.float64)[valid]

    y_win = (np.rint(pos_v) == 1).astype(np.float64)
    y_top3 = (pos_v <= 3.0 + 1e-9).astype(np.float64)
    y_top10 = (pos_v <= 10.0 + 1e-9).astype(np.float64)

    eps = 1e-6

    def _brier(p: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean((p - y) ** 2))

    def _logloss(p: np.ndarray, y: np.ndarray) -> float:
        pc = np.clip(p, eps, 1.0 - eps)
        return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))

    # Realized permutation (P1 .. PN) among valid finishers
    perm = np.argsort(pos_v, kind="mergesort")
    map_ll = reverse_pl_loglik_single(theta_hat[perm])

    if forecast.theta_draws is not None and forecast.theta_draws.shape[1] == n:
        draws_v = forecast.theta_draws[:, valid][:, perm]
        eta_m = -draws_v
        cum_m = np.logaddexp.accumulate(eta_m, axis=1)
        lls = np.sum(eta_m - cum_m, axis=1)
        post_ll = float(logsumexp(lls) - np.log(len(lls)))
    else:
        post_ll = map_ll

    return {
        "brier_win": _brier(p_win, y_win),
        "brier_top3": _brier(p_top3, y_top3),
        "brier_top10": _brier(p_top10, y_top10),
        "log_loss_win": _logloss(p_win, y_win),
        "log_loss_top3": _logloss(p_top3, y_top3),
        "order_log_score": post_ll,
        "order_log_score_map": map_ll,
    }


class HierarchicalAttritionModel:
    """Time-weighted Hierarchical Reverse Plackett-Luce ("Attrition", a.tw) model."""

    def __init__(
        self,
        mode: Literal["pure_history", "covariate"] = "pure_history",
        hierarchical: bool = True,
        *,
        xi: float = 0.9970,
        reg_break_discount: float = 0.20,
        sigma_c: float = 1.5,
        sigma_cs: float = 0.70,
        sigma_d: float | None = None,
        sigma_beta: float = 1.0,
        feature_cols: Sequence[str] | None = None,
        regulation_break_years: Sequence[int] = REGULATION_BREAK_YEARS,
        predict_n_sims: int = 2000,
        random_state: int = 42,
    ) -> None:
        if mode not in ("pure_history", "covariate"):
            raise ValueError(f"Unknown mode '{mode}'; expected 'pure_history' or 'covariate'.")
        self.mode: Literal["pure_history", "covariate"] = mode
        self.hierarchical = bool(hierarchical)
        self.xi = float(xi)
        self.reg_break_discount = float(reg_break_discount)
        self.sigma_c = float(sigma_c)
        self.sigma_cs = float(sigma_cs)
        self._sigma_d_explicit = sigma_d is not None
        self.sigma_d = 0.50 if sigma_d is None else float(sigma_d)
        self.sigma_beta = float(sigma_beta)
        self.feature_cols = list(feature_cols) if feature_cols is not None else None
        self.regulation_break_years = tuple(sorted({int(y) for y in regulation_break_years}))
        self.predict_n_sims = int(predict_n_sims)
        self.random_state = int(random_state)

        # Fitted state
        self.fitted_: bool = False
        self.effective_sigma_d_: float = self.sigma_d
        self.c_vocab_: list[str] = []
        self.cs_vocab_: list[tuple[str, int]] = []
        self.d_vocab_: list[str] = []
        self.c_to_idx_: dict[str, int] = {}
        self.cs_to_idx_: dict[tuple[str, int], int] = {}
        self.d_to_idx_: dict[str, int] = {}

        self.active_feature_cols_: list[str] = []
        self.feature_medians_: np.ndarray = np.empty(0, dtype=np.float64)
        self.feature_means_: np.ndarray = np.empty(0, dtype=np.float64)
        self.feature_stds_: np.ndarray = np.empty(0, dtype=np.float64)

        self.psi_hat_: np.ndarray = np.empty(0, dtype=np.float64)
        self.hessian_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.cov_post_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.L_cov_: np.ndarray = np.empty((0, 0), dtype=np.float64)

        self.alpha_c_hat_: dict[str, float] = {}
        self.alpha_cs_hat_: dict[tuple[str, int], float] = {}
        self.delta_hat_: dict[str, float] = {}
        self.beta_hat_: np.ndarray = np.empty(0, dtype=np.float64)

        self.reference_date_: pd.Timestamp | None = None
        self.reference_year_: int = 2022
        self.n_train_races_: int = 0
        self.opt_success_: bool = True
        self.opt_nit_: int = 0

    def _crosses_reg_break(self, s_r: int, s_star: int) -> bool:
        lo, hi = (s_r, s_star) if s_r <= s_star else (s_star, s_r)
        return any(lo < b <= hi for b in self.regulation_break_years)

    def _prepare_covariates_fit(self, df: pd.DataFrame) -> np.ndarray:
        if self.mode != "covariate":
            self.active_feature_cols_ = []
            self.feature_medians_ = np.empty(0, dtype=np.float64)
            self.feature_means_ = np.empty(0, dtype=np.float64)
            self.feature_stds_ = np.empty(0, dtype=np.float64)
            return np.zeros((len(df), 0), dtype=np.float64)

        candidates = self.feature_cols if self.feature_cols is not None else list(BASE_RACE_FEATURES)
        valid_cols = []
        for col in candidates:
            if col in df.columns:
                vals = pd.to_numeric(df[col], errors="coerce")
                if vals.notna().any() and float(vals.std(skipna=True) or 0.0) > 1e-12:
                    valid_cols.append(col)

        if self.feature_cols is not None and len(valid_cols) == 0:
            raise ValueError("None of the specified feature_cols are present with finite variance in training data.")

        self.active_feature_cols_ = valid_cols
        if not valid_cols:
            self.feature_medians_ = np.empty(0, dtype=np.float64)
            self.feature_means_ = np.empty(0, dtype=np.float64)
            self.feature_stds_ = np.empty(0, dtype=np.float64)
            return np.zeros((len(df), 0), dtype=np.float64)

        raw = np.column_stack([pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64) for c in valid_cols])
        medians = np.nanmedian(raw, axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)
        imputed = np.where(np.isfinite(raw), raw, medians[None, :])
        means = np.mean(imputed, axis=0)
        stds = np.std(imputed, axis=0)
        stds = np.where(stds > 1e-8, stds, 1.0)

        self.feature_medians_ = medians
        self.feature_means_ = means
        self.feature_stds_ = stds
        return (imputed - means[None, :]) / stds[None, :]

    def _transform_covariates(self, df: pd.DataFrame) -> np.ndarray:
        k = len(self.active_feature_cols_)
        if self.mode != "covariate" or k == 0:
            return np.zeros((len(df), 0), dtype=np.float64)
        cols = []
        for j, col in enumerate(self.active_feature_cols_):
            if col in df.columns:
                v = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            else:
                v = np.full(len(df), np.nan, dtype=np.float64)
            v = np.where(np.isfinite(v), v, self.feature_medians_[j])
            cols.append((v - self.feature_means_[j]) / self.feature_stds_[j])
        return np.column_stack(cols)

    def fit(
        self,
        train_df: pd.DataFrame,
        target_col: str | None = None,
        reference_date: str | pd.Timestamp | None = None,
        *,
        reference_year: int | None = None,
    ) -> "HierarchicalAttritionModel":
        """Fit L2-regularized MAP and dense Laplace Hessian covariance on historical races."""
        tcol = target_col or "race_position"

        # Match total prior variance in non-hierarchical Henderson & Kirrane (2018) ablation
        # unless the caller explicitly pinned `sigma_d`.
        if not self.hierarchical and not self._sigma_d_explicit:
            self.effective_sigma_d_ = float(np.sqrt(self.sigma_c**2 + self.sigma_cs**2 + self.sigma_d**2))
        else:
            self.effective_sigma_d_ = self.sigma_d

        if len(train_df) == 0 or tcol not in train_df.columns:
            self._init_empty_fit(reference_date=reference_date, reference_year=reference_year)
            return self

        work = train_df.copy()
        work["_target_pos"] = pd.to_numeric(work[tcol], errors="coerce")
        work = work[np.isfinite(work["_target_pos"])].copy()
        if len(work) == 0:
            self._init_empty_fit(reference_date=reference_date, reference_year=reference_year)
            return self

        work["_year"] = pd.to_numeric(work["year"], errors="coerce").astype(int)
        work["_round_num"] = ensure_round_num_column(work).astype(int)
        work["_race_ts"] = resolve_race_timestamps(work)
        work["_driver"] = work["Driver"].fillna("UNK").astype(str)

        if "constructor_lineage_id" in work.columns and work["constructor_lineage_id"].notna().all():
            work["_lineage"] = work["constructor_lineage_id"].astype(str)
        elif "Team" in work.columns:
            work["_lineage"] = [
                resolve_lineage_safe(tm, drv) for tm, drv in zip(work["Team"], work["_driver"])
            ]
        else:
            work["_lineage"] = [f"unknown_{drv}" for drv in work["_driver"]]

        if reference_date is not None:
            ts_ref = pd.Timestamp(reference_date)
            if ts_ref.tzinfo is not None:
                ts_ref = ts_ref.tz_localize(None)
            self.reference_date_ = ts_ref
        else:
            self.reference_date_ = pd.Timestamp(work["_race_ts"].max())

        if reference_year is not None:
            self.reference_year_ = int(reference_year)
        elif reference_date is not None:
            self.reference_year_ = int(self.reference_date_.year)
        else:
            self.reference_year_ = int(work["_year"].max())

        # Sort chronologically by race, and within each race in finishing order (P1 .. PN)
        work = work.sort_values(["_year", "_round_num", "_target_pos", "_driver"], kind="mergesort").reset_index(drop=True)
        X_all = self._prepare_covariates_fit(work)

        # Build race groups with >= 2 starters
        race_groups: list[np.ndarray] = []
        race_weights: list[float] = []
        for (yr, _rn), idx in work.groupby(["_year", "_round_num"], sort=True).groups.items():
            idx_arr = np.asarray(list(idx), dtype=np.int64)
            if len(idx_arr) < 2:
                continue
            # Sort strictly in finishing order P1..PN
            idx_arr = idx_arr[np.argsort(work["_target_pos"].to_numpy()[idx_arr], kind="mergesort")]
            t_r = pd.Timestamp(work["_race_ts"].iloc[idx_arr[0]])
            delta_days = max((self.reference_date_ - t_r).total_seconds() / 86400.0, 0.0)
            gamma = self.reg_break_discount if self._crosses_reg_break(int(yr), self.reference_year_) else 1.0
            w_r = (self.xi**delta_days) * gamma
            if w_r <= 0.0:
                continue
            race_groups.append(idx_arr)
            race_weights.append(float(w_r))

        if not race_groups:
            self._init_empty_fit(reference_date=self.reference_date_, reference_year=self.reference_year_)
            return self

        self.n_train_races_ = len(race_groups)

        # Vocabularies over active training rows
        used_idx = np.concatenate(race_groups)
        self.d_vocab_ = sorted(set(work["_driver"].iloc[used_idx]))
        self.d_to_idx_ = {d: i for i, d in enumerate(self.d_vocab_)}

        if self.hierarchical:
            self.c_vocab_ = sorted(set(work["_lineage"].iloc[used_idx]))
            self.c_to_idx_ = {c: i for i, c in enumerate(self.c_vocab_)}
            cs_pairs = sorted(set(zip(work["_lineage"].iloc[used_idx], work["_year"].iloc[used_idx].astype(int))))
            self.cs_vocab_ = cs_pairs
            self.cs_to_idx_ = {cs: i for i, cs in enumerate(self.cs_vocab_)}
        else:
            self.c_vocab_ = []
            self.cs_vocab_ = []
            self.c_to_idx_ = {}
            self.cs_to_idx_ = {}

        n_c = len(self.c_vocab_)
        n_cs = len(self.cs_vocab_)
        n_d = len(self.d_vocab_)
        n_b = len(self.active_feature_cols_)
        P = n_c + n_cs + n_d + n_b

        # Parameter offsets and prior inverse variances
        off_c = 0
        off_cs = off_c + n_c
        off_d = off_cs + n_cs
        off_b = off_d + n_d

        inv_var = np.empty(P, dtype=np.float64)
        if n_c > 0:
            inv_var[off_c:off_cs] = 1.0 / (self.sigma_c**2)
        if n_cs > 0:
            inv_var[off_cs:off_d] = 1.0 / (self.sigma_cs**2)
        if n_d > 0:
            inv_var[off_d:off_b] = 1.0 / (self.effective_sigma_d_**2)
        if n_b > 0:
            inv_var[off_b:P] = 1.0 / (self.sigma_beta**2)

        # Pack all races into a single padded (R, N_max) boolean-masked tensor for O(R*N) vectorized grads
        R = len(race_groups)
        N_max = max(len(g) for g in race_groups)
        mask = np.zeros((R, N_max), dtype=bool)
        for r_i, g in enumerate(race_groups):
            mask[r_i, : len(g)] = True

        w_arr = np.asarray(race_weights, dtype=np.float64)
        d_flat = np.array([self.d_to_idx_[work["_driver"].iat[i]] for i in used_idx], dtype=np.int64)
        if self.hierarchical:
            c_flat = np.array([self.c_to_idx_[work["_lineage"].iat[i]] for i in used_idx], dtype=np.int64)
            cs_flat = np.array(
                [self.cs_to_idx_[(work["_lineage"].iat[i], int(work["_year"].iat[i]))] for i in used_idx],
                dtype=np.int64,
            )
        else:
            c_flat = np.empty(0, dtype=np.int64)
            cs_flat = np.empty(0, dtype=np.int64)

        X_flat = X_all[used_idx] if n_b > 0 else np.empty((len(used_idx), 0), dtype=np.float64)
        hier = self.hierarchical

        def obj_and_grad(psi: np.ndarray) -> tuple[float, np.ndarray]:
            theta_flat = psi[off_d + d_flat].copy()
            if hier:
                theta_flat += psi[off_c + c_flat] + psi[off_cs + cs_flat]
            if n_b > 0:
                theta_flat += X_flat @ psi[off_b:P]

            eta = np.full((R, N_max), -np.inf, dtype=np.float64)
            eta[mask] = -theta_flat

            nll, grad_theta_2d = _reverse_pl_batch_nll_and_grad(eta, mask, w_arr)
            grad_flat = grad_theta_2d[mask]

            grad_psi = np.empty(P, dtype=np.float64)
            if n_c > 0:
                grad_psi[off_c:off_cs] = np.bincount(c_flat, weights=grad_flat, minlength=n_c)
            if n_cs > 0:
                grad_psi[off_cs:off_d] = np.bincount(cs_flat, weights=grad_flat, minlength=n_cs)
            if n_d > 0:
                grad_psi[off_d:off_b] = np.bincount(d_flat, weights=grad_flat, minlength=n_d)
            if n_b > 0:
                grad_psi[off_b:P] = X_flat.T @ grad_flat

            # Gaussian L2 prior: 0.5 * sum(psi^2 / sigma^2)
            nll += 0.5 * float(np.dot(psi * psi, inv_var))
            grad_psi += psi * inv_var
            return nll, grad_psi

        self._last_obj_and_grad = obj_and_grad  # retained only until after Hessian; cleared before pickle if desired

        psi0 = np.zeros(P, dtype=np.float64)
        res = minimize(
            obj_and_grad,
            psi0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 600, "ftol": 1e-11, "gtol": 1e-7},
        )
        psi_hat = np.asarray(res.x, dtype=np.float64)
        self.opt_success_ = bool(res.success)
        self.opt_nit_ = int(res.nit)

        # Exact dense Laplace Hessian via centered finite differences of the analytical gradient
        eps_h = 1e-5
        H = np.zeros((P, P), dtype=np.float64)
        for j in range(P):
            p_plus = psi_hat.copy()
            p_minus = psi_hat.copy()
            p_plus[j] += eps_h
            p_minus[j] -= eps_h
            _, g_plus = obj_and_grad(p_plus)
            _, g_minus = obj_and_grad(p_minus)
            H[:, j] = (g_plus - g_minus) / (2.0 * eps_h)
        H = 0.5 * (H + H.T)

        delattr(self, "_last_obj_and_grad")

        jitter = 0.0
        cov = np.empty((P, P), dtype=np.float64)
        L_cov = np.empty((P, P), dtype=np.float64)
        for _ in range(7):
            try:
                H_reg = H if jitter == 0.0 else H + jitter * np.eye(P, dtype=np.float64)
                cov_try = np.linalg.inv(H_reg)
                cov_try = 0.5 * (cov_try + cov_try.T)
                L_try = np.linalg.cholesky(cov_try)
                H = H_reg
                cov = cov_try
                L_cov = L_try
                break
            except np.linalg.LinAlgError:
                jitter = 1e-8 if jitter == 0.0 else jitter * 10.0
        else:  # pragma: no cover
            eigvals, eigvecs = np.linalg.eigh(H)
            eigvals = np.maximum(eigvals, 1e-6)
            cov = (eigvecs / eigvals) @ eigvecs.T
            cov = 0.5 * (cov + cov.T)
            L_cov = np.linalg.cholesky(cov)

        self.psi_hat_ = psi_hat
        self.hessian_ = H
        self.cov_post_ = cov
        self.L_cov_ = L_cov

        self.alpha_c_hat_ = {c: float(psi_hat[off_c + idx]) for c, idx in self.c_to_idx_.items()}
        self.alpha_cs_hat_ = {cs: float(psi_hat[off_cs + idx]) for cs, idx in self.cs_to_idx_.items()}
        self.delta_hat_ = {d: float(psi_hat[off_d + idx]) for d, idx in self.d_to_idx_.items()}
        self.beta_hat_ = psi_hat[off_b:P].copy() if n_b > 0 else np.empty(0, dtype=np.float64)
        self.fitted_ = True
        return self

    def _init_empty_fit(
        self,
        *,
        reference_date: str | pd.Timestamp | None,
        reference_year: int | None,
    ) -> None:
        self.c_vocab_ = []
        self.cs_vocab_ = []
        self.d_vocab_ = []
        self.c_to_idx_ = {}
        self.cs_to_idx_ = {}
        self.d_to_idx_ = {}
        self.active_feature_cols_ = []
        self.psi_hat_ = np.empty(0, dtype=np.float64)
        self.hessian_ = np.empty((0, 0), dtype=np.float64)
        self.cov_post_ = np.empty((0, 0), dtype=np.float64)
        self.L_cov_ = np.empty((0, 0), dtype=np.float64)
        self.alpha_c_hat_ = {}
        self.alpha_cs_hat_ = {}
        self.delta_hat_ = {}
        self.beta_hat_ = np.empty(0, dtype=np.float64)
        self.n_train_races_ = 0
        self.reference_date_ = pd.Timestamp(reference_date) if reference_date is not None else None
        self.reference_year_ = (
            int(reference_year)
            if reference_year is not None
            else (int(self.reference_date_.year) if self.reference_date_ is not None else 2022)
        )
        self.fitted_ = True

    def _entry_linear_map(
        self,
        entry_df: pd.DataFrame,
        *,
        target_year: int | None = None,
    ) -> tuple[np.ndarray, list[str], list[str], list[str], list[int], np.ndarray]:
        """Build `(N, P)` parameter design matrix A and unseen prior variances for `entry_df`."""
        n = len(entry_df)
        P = len(self.psi_hat_)
        n_c = len(self.c_vocab_)
        n_cs = len(self.cs_vocab_)
        n_d = len(self.d_vocab_)
        off_c = 0
        off_cs = n_c
        off_d = off_cs + n_cs
        off_b = off_d + n_d

        drivers = entry_df["Driver"].fillna("UNK").astype(str).tolist()
        raw_teams = entry_df["Team"].tolist() if "Team" in entry_df.columns else [""] * n
        if "constructor_lineage_id" in entry_df.columns and entry_df["constructor_lineage_id"].notna().all():
            lineages = entry_df["constructor_lineage_id"].astype(str).tolist()
        else:
            lineages = [resolve_lineage_safe(tm, drv) for tm, drv in zip(raw_teams, drivers)]

        if target_year is not None:
            years = [int(target_year)] * n
        elif "year" in entry_df.columns:
            years = pd.to_numeric(entry_df["year"], errors="coerce").fillna(self.reference_year_).astype(int).tolist()
        else:
            years = [self.reference_year_] * n

        A = np.zeros((n, P), dtype=np.float64)
        unseen_var = np.zeros(n, dtype=np.float64)

        X_cov = self._transform_covariates(entry_df)
        if X_cov.shape[1] > 0:
            A[:, off_b:P] = X_cov

        for i in range(n):
            drv = drivers[i]
            lin = lineages[i]
            yr = years[i]

            if drv in self.d_to_idx_:
                A[i, off_d + self.d_to_idx_[drv]] = 1.0
            else:
                unseen_var[i] += self.effective_sigma_d_**2

            if self.hierarchical:
                if lin in self.c_to_idx_:
                    A[i, off_c + self.c_to_idx_[lin]] = 1.0
                else:
                    unseen_var[i] += self.sigma_c**2

                if (lin, yr) in self.cs_to_idx_:
                    A[i, off_cs + self.cs_to_idx_[(lin, yr)]] = 1.0
                else:
                    unseen_var[i] += self.sigma_cs**2

        team_labels = ["" if pd.isna(t) else str(t) for t in raw_teams]
        return A, drivers, team_labels, lineages, years, unseen_var

    def sample_entry_strength_draws(
        self,
        entry_df: pd.DataFrame,
        *,
        target_year: int | None = None,
        n_sims: int = 4000,
        correlated: bool = True,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str], list[str]]:
        """Draw `(M, N)` baseline latent strengths from posterior + unseen priors.

        When `correlated=True`, teammates share both observed constructor parameters from
        the joint Laplace Cholesky draw and unseen constructor/season prior draws.
        When `correlated=False`, each driver draws independently from its marginal
        posterior `N(theta_hat_i, theta_se_i^2)` (matching i.i.d. ablation).
        """
        if not self.fitted_:
            raise RuntimeError("HierarchicalAttritionModel must be fitted before simulation/prediction.")
        if rng is None:
            rng = np.random.default_rng(self.random_state)

        A, drivers, team_labels, lineages, years, unseen_var = self._entry_linear_map(
            entry_df, target_year=target_year
        )
        n = len(drivers)
        P = len(self.psi_hat_)

        if P > 0:
            theta_hat = A @ self.psi_hat_
            var_obs = np.einsum("ij,jk,ik->i", A, self.cov_post_, A)
        else:
            theta_hat = np.zeros(n, dtype=np.float64)
            var_obs = np.zeros(n, dtype=np.float64)
        theta_se = np.sqrt(np.maximum(var_obs + unseen_var, 0.0))

        if not correlated:
            # Independent marginal draws per driver around field mean so unidentifiable
            # global intercept variance does not inflate independent relative uncertainty.
            if P > 0 and n >= 2:
                A_rel = A - A.mean(axis=0, keepdims=True)
                var_rel_obs = np.einsum("ij,jk,ik->i", A_rel, self.cov_post_, A_rel)
            else:
                var_rel_obs = var_obs
            se_rel = np.sqrt(np.maximum(var_rel_obs + unseen_var, 0.0))
            Z_ind = rng.standard_normal((n_sims, n))
            theta_draws = theta_hat[None, :] + Z_ind * se_rel[None, :]
            return theta_draws, theta_hat, theta_se, drivers, team_labels, lineages

        if P > 0:
            Z = rng.standard_normal((n_sims, P))
            psi_draws = self.psi_hat_[None, :] + Z @ self.L_cov_.T
            theta_draws = psi_draws @ A.T
        else:
            theta_draws = np.zeros((n_sims, n), dtype=np.float64)

        # Shared unseen constructor and constructor-season prior draws across teammates
        if self.hierarchical:
            unseen_c_groups: dict[str, list[int]] = {}
            unseen_cs_groups: dict[tuple[str, int], list[int]] = {}
            for i, (lin, yr) in enumerate(zip(lineages, years)):
                if lin not in self.c_to_idx_:
                    unseen_c_groups.setdefault(lin, []).append(i)
                if (lin, yr) not in self.cs_to_idx_:
                    unseen_cs_groups.setdefault((lin, yr), []).append(i)

            for idxs in unseen_c_groups.values():
                draw_c = rng.normal(0.0, self.sigma_c, size=(n_sims, 1))
                theta_draws[:, idxs] += draw_c
            for idxs in unseen_cs_groups.values():
                draw_cs = rng.normal(0.0, self.sigma_cs, size=(n_sims, 1))
                theta_draws[:, idxs] += draw_cs

        unseen_d_groups: dict[str, list[int]] = {}
        for i, drv in enumerate(drivers):
            if drv not in self.d_to_idx_:
                unseen_d_groups.setdefault(drv, []).append(i)
        for idxs in unseen_d_groups.values():
            draw_d = rng.normal(0.0, self.effective_sigma_d_, size=(n_sims, 1))
            theta_draws[:, idxs] += draw_d

        return theta_draws, theta_hat, theta_se, drivers, team_labels, lineages

    def simulate_race(
        self,
        entry_df: pd.DataFrame,
        *,
        target_year: int | None = None,
        n_sims: int = 4000,
        rng: np.random.Generator | int | None = None,
    ) -> AttritionRaceForecast:
        """Simulate `n_sims` full-field permutations via posterior draws + Reverse-PL noise."""
        if not self.fitted_:
            raise RuntimeError("HierarchicalAttritionModel must be fitted before calling simulate_race().")
        if len(entry_df) == 0:
            raise ValueError("entry_df must contain at least 1 driver.")

        if rng is None:
            gen = np.random.default_rng(self.random_state)
        elif isinstance(rng, (int, np.integer)):
            gen = np.random.default_rng(int(rng))
        else:
            gen = rng

        theta_draws, theta_hat, theta_se, drivers, team_labels, lineages = (
            self.sample_entry_strength_draws(
                entry_df,
                target_year=target_year,
                n_sims=n_sims,
                correlated=self.hierarchical,
                rng=gen,
            )
        )

        n = len(drivers)
        u = gen.uniform(1e-12, 1.0 - 1e-12, size=(n_sims, n))
        survival_scores = theta_draws + np.log(-np.log(u))
        sim_orders = np.argsort(-survival_scores, axis=1).astype(np.int16)

        sim_ranks = np.empty((n_sims, n), dtype=np.int16)
        pos_grid = np.broadcast_to(np.arange(1, n + 1, dtype=np.int16)[None, :], (n_sims, n))
        np.put_along_axis(sim_ranks, sim_orders, pos_grid, axis=1)

        k3 = min(3, n)
        k10 = min(10, n)
        k15 = min(15, n)
        p_win = (sim_ranks == 1).mean(axis=0)
        p_top3 = (sim_ranks <= k3).mean(axis=0)
        p_top10 = (sim_ranks <= k10).mean(axis=0)
        p_top15 = (sim_ranks <= k15).mean(axis=0)
        expected_rank = sim_ranks.mean(axis=0)
        rank_hdi_low, rank_hdi_high = compute_hdi(sim_ranks, cred_mass=0.6827)
        pcts = np.percentile(sim_ranks, [10, 25, 50, 75, 90], axis=0)

        driver_probs = pd.DataFrame(
            {
                "Driver": drivers,
                "Team": team_labels,
                "constructor_lineage_id": lineages,
                "theta_hat": theta_hat,
                "theta_se": theta_se,
                "p_win": p_win,
                "p_top3": p_top3,
                "p_top10": p_top10,
                "p_top15": p_top15,
                "expected_rank": expected_rank,
                "rank_hdi_low": rank_hdi_low,
                "rank_hdi_high": rank_hdi_high,
                "rank_p10": pcts[0],
                "rank_p25": pcts[1],
                "rank_p50": pcts[2],
                "rank_p75": pcts[3],
                "rank_p90": pcts[4],
            }
        )

        return AttritionRaceForecast(
            driver_probs=driver_probs,
            sim_orders=sim_orders,
            sim_ranks=sim_ranks,
            theta_draws=theta_draws,
            target_year=target_year,
            n_sims=int(n_sims),
        )

    def predict(self, test_df: pd.DataFrame) -> np.ndarray:
        """Sklearn-compatible prediction returning expected finishing rank (lower = better)."""
        if not self.fitted_:
            raise RuntimeError("Model must be fitted before calling predict().")
        if len(test_df) == 0:
            return np.empty(0, dtype=np.float64)

        preds = np.full(len(test_df), np.nan, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)

        group_cols: list[str] = []
        if "year" in test_df.columns:
            group_cols.append("year")
        if "round_num" in test_df.columns:
            group_cols.append("round_num")
        elif "round_number" in test_df.columns:
            group_cols.append("round_number")
        elif "circuit_key" in test_df.columns:
            group_cols.append("circuit_key")

        if not group_cols:
            fc = self.simulate_race(test_df, n_sims=self.predict_n_sims, rng=rng)
            return fc.driver_probs["expected_rank"].to_numpy(dtype=np.float64)

        gb_key: str | list[str] = group_cols[0] if len(group_cols) == 1 else group_cols
        for keys, idx in test_df.groupby(gb_key, sort=False).groups.items():
            sub = test_df.loc[idx]
            if "year" in group_cols:
                yr = int(keys[0]) if isinstance(keys, tuple) else int(keys)
            else:
                yr = None
            fc = self.simulate_race(sub, target_year=yr, n_sims=self.predict_n_sims, rng=rng)
            preds[test_df.index.get_indexer(idx)] = fc.driver_probs["expected_rank"].to_numpy(dtype=np.float64)
        return preds

    def save(self, path: Path | str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path | str) -> "HierarchicalAttritionModel":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}")
        return obj
