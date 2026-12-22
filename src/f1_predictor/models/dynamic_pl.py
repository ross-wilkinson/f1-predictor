"""Two-Stage Causal Architecture: Stage-1 RE-Debiased Encoders -> Stage-2 Dynamic State-Space Reverse Plackett-Luce.

Implements:
1. Stage-1 Within-Weekend Encoders (``generate_causal_stage1_scores``):
   - ``encoder="gpboost_fixed_only"``: ``GPBoostMixedEffectsModel(include_rolling_priors=False)``
     extracting strictly the RE-debiased GBDT ``fixed_effect`` (flipped so higher = faster/better).
   - ``encoder="linear_fixed_only"``: Ridge regression absorbing ``constructor_lineage_season``
     nuisance dummies so only within-weekend practice/quali/grid/track slopes enter the score.
   - Train-set scores are generated strictly out-of-fold (LOYO across past years when >=2 years
     exist, else 4-block chronological cross-fitting on a single training year like 2022).
   - Scores are standardized independently within each weekend: ``z = clip((s - mean) / std, -4, 4)``.

2. ``DynamicReversePLModel`` (State-Space AR(1)/RW Reverse Plackett-Luce, plus ``forward_pl`` ablation):
   - Constructor latent state trajectory ``alpha_{c, t}`` per ``constructor_lineage_id``:
       * Initial-season grid anchor (unseen lineage entering at ``year == min_year``):
         ``alpha_{c, debut} ~ Normal(0, sigma_c0^2)`` (``sigma_c0 = 1.50``)
       * Clean-sheet expansion entrant (new unseen lineage entering at ``year > min_year``,
         such as ``cadillac_2026``):
         ``alpha_{c, debut} ~ Normal(mu_new_entrant, sigma_new_entrant^2)``
         (``mu_new_entrant = -1.0``, ``sigma_new_entrant = 0.75``)
       * Within-season step:
         ``alpha_{c, t} = rho_in * alpha_{c, t-1} + sigma_rw * eta_{c, t}``
       * Standard off-season step:
         ``alpha_{c, t} = rho_off * alpha_{c, t-1} + sigma_off * eta_{c, t}``
       * Regulation-break off-season (``year in REGULATION_BREAK_YEARS``):
         ``alpha_{c, t} = rho_reg * alpha_{c, t-1} + sigma_reg * eta_{c, t}``
   - Driver skill ``delta_d ~ Normal(0, sigma_d^2)``
   - Optional Stage-1 covariate slope ``beta_s1 ~ Normal(0, sigma_beta^2)``
   - Exact Reverse-PL ("Attrition") or Forward-PL log-likelihood with NO ad-hoc day decay.
   - Dual exact inference backends sharing the identical joint log-posterior:
       * ``backend="laplace"``: Exact vectorized O(T*N) analytical gradient L-BFGS-B MAP +
         exact analytical sparse Hessian + SuperLU ``splu`` marginal posterior covariance on
         the predictive sufficient state ``[alpha_latest, delta, beta_s1]`` + optional
         Empirical-Bayes ``sigma_rw`` selection via exact Laplace log marginal likelihood.
       * ``backend="nutpie"``: Full PyMC + ``nutpie`` NUTS MCMC jointly sampling
         ``(sigma_rw, sigma_off, sigma_d, alpha, delta, beta_s1)`` in pure BLAS PyTensor.

3. Posterior-Driven Monte Carlo Simulators:
   - ``simulate_next_race``: draws ``(alpha_{c,last}, delta, beta_s1)``, propagates one exact
     state-space step forward, adds Stage-1 covariate contribution, and simulates full-field
     survival/Gumbel permutations with exact 68% and 90% HDIs.
   - ``simulate_championship_dynamic``: propagates the exact learned state-space random walk
     across all remaining Main + Sprint rounds using ``championship.py`` FIA scoring rules.

Windows backend note:
    ``PYTENSOR_FLAGS="cxx="`` is set lazily before importing ``pymc`` / ``pytensor``,
    and MCMC sampling always uses ``nuts_sampler="nutpie"``.
"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csc_matrix, coo_matrix
from scipy.sparse.linalg import splu
from scipy.special import logsumexp

from f1_predictor.config import PATHS

from f1_predictor.features.hierarchical import (
    apply_teammate_practice_imputation,
    ensure_round_num_column,
)
from f1_predictor.models.attrition import (
    REGULATION_BREAK_YEARS,
    AttritionRaceForecast,
    compute_hdi,
    resolve_lineage_safe,
    resolve_race_timestamps,
    reverse_pl_loglik_single,
)
from f1_predictor.models.championship import (
    FIA_MAIN_POINTS,
    FIA_SPRINT_POINTS,
    ChampionshipForecast,
    _extract_remaining_schedule,
    _summarize_mc_standings,
    build_ytd_ledger,
    has_fastest_lap_point,
    rank_with_countback,
)
from f1_predictor.models.gpboost_model import (
    DEFAULT_QUALI_CLIP_SECONDS,
    GPBoostMixedEffectsModel,
    _extract_raw_feature_matrix,
    _resolve_race_classified_mask,
    _split_inner_chronological,
    default_gpboost_features,
)
from f1_predictor.models.within_track import TargetKind, compute_rankit_targets

EncoderKind = Literal["gpboost_fixed_only", "linear_fixed_only"]
LikelihoodKind = Literal["reverse_pl", "forward_pl"]
BackendKind = Literal["laplace", "nutpie"]
DriverExperienceMode = Literal["uniform", "experience_decay"]

DEFAULT_SIGMA_RW_GRID: tuple[float, ...] = (0.04, 0.07, 0.10, 0.13, 0.16, 0.20, 0.25, 0.32)
DEFAULT_SIGMA_D_OFF_GRID: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.35)


def load_pre_2022_driver_starts(path: Path | str | None = None) -> dict[str, int]:
    """Load exact pre-2022 F1 Grand Prix race starts per driver code from reference JSON."""
    ref_path = (
        Path(path)
        if path is not None
        else PATHS.root / "data" / "reference" / "driver_career_starts_pre_2022.json"
    )
    payload = json.loads(ref_path.read_text(encoding="utf-8"))
    drivers = payload.get("drivers", {})
    return {str(code): int(rec["starts_pre_2022"]) for code, rec in drivers.items()}


def forward_pl_loglik_single(theta_ordered: np.ndarray) -> float:
    """Compute exact Forward Plackett-Luce log-likelihood for one ordered race (P1..PN)."""
    n = len(theta_ordered)
    if n < 2:
        return 0.0
    th_rev = np.asarray(theta_ordered, dtype=np.float64)[::-1]
    cum_lse = np.logaddexp.accumulate(th_rev)
    return float(np.sum(th_rev - cum_lse))


def _reverse_pl_batch_nll_and_grad_unit(
    eta: np.ndarray,
    mask: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Vectorized unit-weight Reverse-PL NLL and gradient w.r.t. theta.

    ``eta`` has shape ``(T, N_max)`` with ``-theta`` at ``mask == True`` (ordered P1..Pn_t)
    and ``-inf`` at ``mask == False``.
    """
    cum_lse = np.logaddexp.accumulate(eta, axis=1)
    safe_cum = np.where(mask, cum_lse, 0.0)
    safe_eta = np.where(mask, eta, 0.0)
    nll = -float(np.sum(np.where(mask, safe_eta - safe_cum, 0.0)))
    neg_l = np.where(mask, -safe_cum, -np.inf)
    log_suffix = np.logaddexp.accumulate(neg_l[:, ::-1], axis=1)[:, ::-1]
    safe_exp_arg = np.where(mask, safe_eta + np.where(mask, log_suffix, 0.0), -np.inf)
    grad_ll_theta = np.where(mask, np.exp(np.clip(safe_exp_arg, -700.0, 50.0)) - 1.0, 0.0)
    return nll, -grad_ll_theta


def _forward_pl_batch_nll_and_grad_unit(
    theta_pad: np.ndarray,
    mask: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Vectorized unit-weight Forward-PL NLL and gradient w.r.t. theta.

    ``theta_pad`` has shape ``(T, N_max)`` with ``+theta`` at ``mask == True`` (ordered P1..Pn_t)
    and ``-inf`` at ``mask == False``. Exploits exact identity: Forward-PL on P1..PN equals
    Reverse-PL on PN..P1 with negated theta.
    """
    eta_rev = theta_pad[:, ::-1]
    mask_rev = mask[:, ::-1]
    nll, grad_neg_theta_rev = _reverse_pl_batch_nll_and_grad_unit(eta_rev, mask_rev)
    return nll, -grad_neg_theta_rev[:, ::-1]


def _single_race_pl_hessian_theta(
    theta_ord: np.ndarray,
    likelihood: LikelihoodKind,
) -> np.ndarray:
    """Exact analytical PSD Hessian of negative PL log-likelihood w.r.t. ``theta_ord``."""
    n = len(theta_ord)
    if n < 2:
        return np.zeros((n, n), dtype=np.float64)

    if likelihood == "reverse_pl":
        eta = -np.asarray(theta_ord, dtype=np.float64)
        cum_lse = np.logaddexp.accumulate(eta)
        # P[j, m] = exp(eta[m] - cum_lse[j]) for m <= j, else 0
        diff = eta[None, :] - cum_lse[:, None]
        tril = np.tril(np.ones((n, n), dtype=bool))
        P = np.where(tril, np.exp(np.clip(diff, -700.0, 50.0)), 0.0)
        H = np.diag(P.sum(axis=0)) - (P.T @ P)
        return 0.5 * (H + H.T)

    # Forward PL: identical to Reverse PL evaluated on reversed ordering with -theta
    th_rev = np.asarray(theta_ord, dtype=np.float64)[::-1]
    cum_lse = np.logaddexp.accumulate(th_rev)
    diff = th_rev[None, :] - cum_lse[:, None]
    tril = np.tril(np.ones((n, n), dtype=bool))
    P = np.where(tril, np.exp(np.clip(diff, -700.0, 50.0)), 0.0)
    H_rev = np.diag(P.sum(axis=0)) - (P.T @ P)
    H = H_rev[::-1, ::-1]
    return 0.5 * (H + H.T)


def _resolve_lineage_list(df: pd.DataFrame) -> list[str]:
    drivers = df["Driver"].fillna("UNK").astype(str).tolist() if "Driver" in df.columns else ["UNK"] * len(df)
    if "constructor_lineage_id" in df.columns and df["constructor_lineage_id"].notna().all():
        return df["constructor_lineage_id"].astype(str).tolist()
    teams = df["Team"].tolist() if "Team" in df.columns else [""] * len(df)
    existing = df["constructor_lineage_id"].tolist() if "constructor_lineage_id" in df.columns else [None] * len(df)
    out: list[str] = []
    for tm, drv, ex in zip(teams, drivers, existing):
        if ex is not None and pd.notna(ex) and str(ex).strip():
            s = str(ex).strip()
            if s.lower() not in {"nan", "none", "null", "unknown"}:
                out.append(s)
                continue
        out.append(resolve_lineage_safe(tm, drv))
    return out


def standardize_within_weekend(
    df: pd.DataFrame,
    raw_scores: np.ndarray,
    *,
    clip: float = 4.0,
) -> np.ndarray:
    """Standardize scores independently within each ``(year, round_num)`` weekend."""
    n = len(df)
    arr = np.asarray(raw_scores, dtype=np.float64)
    if len(arr) != n:
        raise ValueError(f"Expected {n} raw scores, got {len(arr)}.")
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out

    if "year" in df.columns:
        yrs = pd.to_numeric(df["year"], errors="coerce").fillna(-1).astype(int).to_numpy()
    else:
        yrs = np.full(n, -1, dtype=int)
    if "round_num" in df.columns or "round_number" in df.columns or "circuit_key" in df.columns:
        rns = ensure_round_num_column(df).to_numpy(dtype=int)
    else:
        rns = np.zeros(n, dtype=int)

    groups: dict[tuple[int, int], list[int]] = {}
    for i in range(n):
        groups.setdefault((int(yrs[i]), int(rns[i])), []).append(i)

    for idxs in groups.values():
        idx_arr = np.asarray(idxs, dtype=int)
        vals = arr[idx_arr]
        finite = np.isfinite(vals)
        if int(finite.sum()) < 2:
            continue
        mu = float(np.mean(vals[finite]))
        sd = float(np.std(vals[finite], ddof=0))
        if sd <= 1e-8:
            out[idx_arr] = 0.0
        else:
            z = (vals - mu) / sd
            z = np.where(finite, np.clip(z, -float(clip), float(clip)), 0.0)
            out[idx_arr] = z
    return out


class LinearFixedOnlyModel:
    """RE-debiased Ridge model absorbing ``constructor_lineage_season`` nuisance dummies.

    Solves:
        min_{b, w, u} ||y - b - X_std w - Z_cs u||^2 + alpha_x ||w||^2 + alpha_cs ||u||^2

    so only within-weekend practice/quali/grid/track slopes enter ``predict_fixed_effect``.
    """

    def __init__(
        self,
        target_kind: TargetKind = "quali",
        *,
        feature_cols: Sequence[str] | None = None,
        train_on_classified_only: bool = True,
        quali_clip_seconds: float = DEFAULT_QUALI_CLIP_SECONDS,
        alpha_candidates: Sequence[float] | None = None,
        alpha_nuisance: float = 2.0,
    ) -> None:
        self.target_kind: TargetKind = target_kind
        self.target_col = "quali_time_delta" if target_kind == "quali" else "race_position"
        self.feature_cols_spec = (
            list(feature_cols)
            if feature_cols is not None
            else default_gpboost_features(target_kind, include_rolling_priors=False)
        )
        self.train_on_classified_only = bool(train_on_classified_only)
        self.quali_clip_seconds = float(quali_clip_seconds)
        self.alpha_candidates = (
            tuple(float(a) for a in alpha_candidates)
            if alpha_candidates is not None
            else tuple(np.logspace(0.0, 4.0, 17).tolist())
        )
        self.alpha_nuisance = float(alpha_nuisance)

        self.feature_cols_: list[str] = []
        self.medians_: pd.Series = pd.Series(dtype=float)
        self.means_: np.ndarray = np.empty(0, dtype=np.float64)
        self.stds_: np.ndarray = np.empty(0, dtype=np.float64)
        self.intercept_: float = 0.0
        self.coef_: np.ndarray = np.empty(0, dtype=np.float64)
        self.selected_alpha_: float = 100.0

    @staticmethod
    def _build_nuisance_dummies(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        lins = _resolve_lineage_list(df)
        yrs = (
            pd.to_numeric(df["year"], errors="coerce").fillna(0).astype(int).tolist()
            if "year" in df.columns
            else [0] * len(df)
        )
        keys = [f"{lin}_{yr}" for lin, yr in zip(lins, yrs)]
        vocab = sorted(set(keys))
        k_to_i = {k: i for i, k in enumerate(vocab)}
        Z = np.zeros((len(df), len(vocab)), dtype=np.float64)
        for row_i, k in enumerate(keys):
            Z[row_i, k_to_i[k]] = 1.0
        return Z, vocab

    @staticmethod
    def _fit_ridge_block(
        X_std: np.ndarray,
        Z_cs: np.ndarray,
        y: np.ndarray,
        *,
        alpha_x: float,
        alpha_cs: float,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        y_mean = float(np.mean(y))
        yc = y - y_mean
        px = X_std.shape[1]
        pz = Z_cs.shape[1]
        D = np.hstack([X_std, Z_cs]) if pz > 0 else X_std
        gram = D.T @ D
        diag_pen = np.empty(px + pz, dtype=np.float64)
        diag_pen[:px] = float(alpha_x)
        if pz > 0:
            diag_pen[px:] = float(alpha_cs)
        gram[np.diag_indices(px + pz)] += diag_pen
        rhs = D.T @ yc
        sol = np.linalg.solve(gram, rhs)
        return y_mean, sol[:px], sol[px:]

    def fit(self, df: pd.DataFrame) -> "LinearFixedOnlyModel":
        work = df.copy()
        if self.target_kind != "quali" and self.train_on_classified_only:
            cls_mask = (
                work["_is_classified"].to_numpy(dtype=bool)
                if "_is_classified" in work.columns
                else _resolve_race_classified_mask(work).to_numpy(dtype=bool)
            )
            if int(cls_mask.sum()) >= 15:
                work = work.loc[cls_mask].copy()

        work[self.target_col] = pd.to_numeric(work[self.target_col], errors="coerce")
        train = work.dropna(subset=[self.target_col]).copy().reset_index(drop=True)
        if len(train) < 10:
            raise ValueError(f"Insufficient training rows ({len(train)}) for target '{self.target_col}'.")

        if self.target_kind == "quali":
            y_all = np.clip(
                train[self.target_col].to_numpy(dtype=np.float64),
                -self.quali_clip_seconds,
                self.quali_clip_seconds,
            )
        else:
            y_all = compute_rankit_targets(train, self.target_col)

        valid_y = np.isfinite(y_all)
        train = train.loc[valid_y].copy().reset_index(drop=True)
        y_all = y_all[valid_y]

        train_imp = apply_teammate_practice_imputation(train, self.feature_cols_spec)
        raw_all = _extract_raw_feature_matrix(train_imp, self.feature_cols_spec, allow_grid_fallback=False)
        self.feature_cols_ = [
            c
            for c in self.feature_cols_spec
            if raw_all[c].notna().any() and float(raw_all[c].std(skipna=True) or 0.0) > 1e-12
        ]
        if not self.feature_cols_:
            raise ValueError("No finite-variance fixed-effect features available for LinearFixedOnlyModel.")

        # Select alpha_x via strictly chronological inner split (fixed-effect prediction MSE on unseen block)
        split = _split_inner_chronological(train)
        best_alpha = self.alpha_candidates[len(self.alpha_candidates) // 2]
        if split is not None:
            tr_idx, va_idx, _ = split
            raw_tr = raw_all.iloc[tr_idx][self.feature_cols_]
            med_tr = raw_tr.median(skipna=True).fillna(0.0)
            X_tr_raw = raw_tr.fillna(med_tr).to_numpy(dtype=np.float64)
            mu_tr = X_tr_raw.mean(axis=0)
            sd_tr = X_tr_raw.std(axis=0)
            sd_tr = np.where(sd_tr > 1e-8, sd_tr, 1.0)
            X_tr_std = (X_tr_raw - mu_tr) / sd_tr

            va_imp = apply_teammate_practice_imputation(train.iloc[va_idx], self.feature_cols_)
            raw_va = _extract_raw_feature_matrix(va_imp, self.feature_cols_, allow_grid_fallback=True)
            X_va_raw = raw_va.fillna(med_tr).to_numpy(dtype=np.float64)
            X_va_std = (X_va_raw - mu_tr) / sd_tr

            Z_tr, _ = self._build_nuisance_dummies(train.iloc[tr_idx])
            y_tr = y_all[tr_idx]
            y_va = y_all[va_idx]
            y_va_c = y_va - float(np.mean(y_va))

            best_mse = float("inf")
            for a_cand in self.alpha_candidates:
                _, w_cand, _ = self._fit_ridge_block(
                    X_tr_std, Z_tr, y_tr, alpha_x=a_cand, alpha_cs=self.alpha_nuisance
                )
                pred_va = X_va_std @ w_cand
                pred_va_c = pred_va - float(np.mean(pred_va))
                mse = float(np.mean((y_va_c - pred_va_c) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_alpha = float(a_cand)

        self.selected_alpha_ = float(best_alpha)
        raw_final = raw_all[self.feature_cols_]
        self.medians_ = raw_final.median(skipna=True).fillna(0.0)
        X_raw = raw_final.fillna(self.medians_).to_numpy(dtype=np.float64)
        self.means_ = X_raw.mean(axis=0)
        stds = X_raw.std(axis=0)
        self.stds_ = np.where(stds > 1e-8, stds, 1.0)
        X_std = (X_raw - self.means_) / self.stds_
        Z_all, _ = self._build_nuisance_dummies(train)
        b_hat, w_hat, _ = self._fit_ridge_block(
            X_std, Z_all, y_all, alpha_x=self.selected_alpha_, alpha_cs=self.alpha_nuisance
        )
        self.intercept_ = float(b_hat)
        self.coef_ = np.asarray(w_hat, dtype=np.float64)
        return self

    def predict_fixed_effect(self, df: pd.DataFrame) -> np.ndarray:
        if len(df) == 0:
            return np.empty(0, dtype=np.float64)
        work = apply_teammate_practice_imputation(df, self.feature_cols_)
        raw = _extract_raw_feature_matrix(work, self.feature_cols_, allow_grid_fallback=True)
        X_raw = raw.fillna(self.medians_.reindex(self.feature_cols_).fillna(0.0)).to_numpy(dtype=np.float64)
        X_std = (X_raw - self.means_) / self.stds_
        return self.intercept_ + X_std @ self.coef_


def _fit_and_predict_stage1_fixed_effect(
    fit_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    *,
    encoder: EncoderKind,
    target_kind: TargetKind,
    feature_cols: Sequence[str] | None,
    random_state: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    if encoder == "gpboost_fixed_only":
        model = GPBoostMixedEffectsModel(
            target_kind=target_kind,
            include_rolling_priors=False,
            feature_cols=feature_cols,
            random_state=random_state,
        ).fit(fit_df)
        raw_fe = np.asarray(model.predict_components(pred_df)["fixed_effect"], dtype=np.float64)
        info = {
            "max_depth": model.selected_params_.get("max_depth"),
            "num_boost_round": model.selected_params_.get("num_boost_round"),
            "n_features": len(model.feature_cols_),
            "variance_components": model.variance_components_,
        }
        return raw_fe, info

    if encoder == "linear_fixed_only":
        model_lin = LinearFixedOnlyModel(
            target_kind=target_kind,
            feature_cols=feature_cols,
        ).fit(fit_df)
        raw_fe = model_lin.predict_fixed_effect(pred_df)
        info = {
            "selected_alpha": model_lin.selected_alpha_,
            "n_features": len(model_lin.feature_cols_),
            "alpha_nuisance": model_lin.alpha_nuisance,
        }
        return raw_fe, info

    raise ValueError(f"Unknown Stage-1 encoder '{encoder}'.")


def generate_causal_stage1_scores(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    target_kind: TargetKind,
    encoder: EncoderKind = "gpboost_fixed_only",
    feature_cols: Sequence[str] | None = None,
    clip: float = 4.0,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Generate strictly causal out-of-fold Stage-1 scores on ``train_df`` and forward scores on ``test_df``.

    - Strictly enforces ``max(train_df.year) < min(test_df.year)`` when both contain ``year``.
    - Uses ``include_rolling_priors=False`` so Stage 1 uses ONLY within-weekend practice/quali/grid/track features.
    - OOF scheme on ``train_df``:
        * ``>= 2`` unique training years: leave-one-year-out cross-fitting inside ``train_df``
          (never touching ``test_df``).
        * ``1`` unique training year (e.g., ``2022``): 4-block contiguous chronological cross-fitting.
    - Flips sign so **higher = faster / better predicted finish** (both ``quali_time_delta`` and
      ``race_position`` Rankit targets have lower = better).
    - Standardizes within each ``(year, round_num)`` weekend (mean 0, std 1, clipped ``[-clip, +clip]``).
    """
    if len(train_df) == 0:
        raise ValueError("train_df must be non-empty.")

    tr = train_df.copy().reset_index(drop=True)
    te = test_df.copy().reset_index(drop=True)
    tr_years = pd.to_numeric(tr["year"], errors="coerce").dropna().astype(int)
    te_years = pd.to_numeric(te["year"], errors="coerce").dropna().astype(int) if len(te) > 0 else pd.Series(dtype=int)

    if len(tr_years) > 0 and len(te_years) > 0 and int(tr_years.max()) >= int(te_years.min()):
        raise ValueError(
            f"Causal violation: max(train_df.year)={int(tr_years.max())} >= min(test_df.year)={int(te_years.min())}."
        )

    tr_yr_arr = pd.to_numeric(tr["year"], errors="coerce").fillna(-1).astype(int).to_numpy()
    uniq_tr_years = sorted(int(y) for y in np.unique(tr_yr_arr) if y >= 0)
    raw_train_fe = np.full(len(tr), np.nan, dtype=np.float64)
    fold_infos: list[dict[str, Any]] = []

    if len(uniq_tr_years) >= 2:
        oof_scheme = f"loyo_within_train_{len(uniq_tr_years)}y"
        for k, val_y in enumerate(uniq_tr_years):
            fit_mask = tr_yr_arr != val_y
            val_mask = tr_yr_arr == val_y
            if int(fit_mask.sum()) < 15 or int(val_mask.sum()) == 0:
                continue
            fe_val, info = _fit_and_predict_stage1_fixed_effect(
                tr.loc[fit_mask],
                tr.loc[val_mask],
                encoder=encoder,
                target_kind=target_kind,
                feature_cols=feature_cols,
                random_state=random_state + 100 + k,
            )
            raw_train_fe[val_mask] = fe_val
            info["oof_fold"] = int(val_y)
            fold_infos.append(info)
    else:
        oof_scheme = "chronological_4block_cv"
        tr_rounds = ensure_round_num_column(tr).to_numpy(dtype=int)
        uniq_rounds = sorted(int(r) for r in np.unique(tr_rounds))
        n_blocks = min(4, len(uniq_rounds))
        if n_blocks < 2:
            raise ValueError(f"Need >= 2 unique rounds inside single training year for OOF CV, got {len(uniq_rounds)}.")
        blocks = np.array_split(np.asarray(uniq_rounds, dtype=int), n_blocks)
        for b_i, blk in enumerate(blocks):
            blk_set = set(int(x) for x in blk.tolist())
            val_mask = np.isin(tr_rounds, list(blk_set))
            fit_mask = ~val_mask
            if int(fit_mask.sum()) < 15 or int(val_mask.sum()) == 0:
                continue
            fe_val, info = _fit_and_predict_stage1_fixed_effect(
                tr.loc[fit_mask],
                tr.loc[val_mask],
                encoder=encoder,
                target_kind=target_kind,
                feature_cols=feature_cols,
                random_state=random_state + 200 + b_i,
            )
            raw_train_fe[val_mask] = fe_val
            info["oof_fold"] = f"block_{b_i}"
            info["val_rounds"] = [int(x) for x in blk.tolist()]
            fold_infos.append(info)

    # Full Stage-1 fit on ALL of train_df (year < test_year) for forward test prediction
    raw_test_fe, final_info = _fit_and_predict_stage1_fixed_effect(
        tr,
        te,
        encoder=encoder,
        target_kind=target_kind,
        feature_cols=feature_cols,
        random_state=random_state,
    )

    # Flip sign: lower quali_time_delta / lower race_position Rankit = better -> higher score = better!
    train_z = standardize_within_weekend(tr, -raw_train_fe, clip=clip)
    test_z = standardize_within_weekend(te, -raw_test_fe, clip=clip) if len(te) > 0 else np.empty(0, dtype=np.float64)

    pos_col = "quali_position" if target_kind == "quali" else "race_position"
    corr_tr = float("nan")
    corr_te = float("nan")
    if pos_col in tr.columns:
        pt = pd.to_numeric(tr[pos_col], errors="coerce").to_numpy(dtype=np.float64)
        m = np.isfinite(pt) & np.isfinite(train_z)
        if int(m.sum()) >= 5 and np.std(train_z[m]) > 1e-12:
            corr_tr = float(np.corrcoef(train_z[m], -pt[m])[0, 1])
    if len(te) > 0 and pos_col in te.columns:
        pte = pd.to_numeric(te[pos_col], errors="coerce").to_numpy(dtype=np.float64)
        m = np.isfinite(pte) & np.isfinite(test_z)
        if int(m.sum()) >= 5 and np.std(test_z[m]) > 1e-12:
            corr_te = float(np.corrcoef(test_z[m], -pte[m])[0, 1])

    meta: dict[str, Any] = {
        "encoder": encoder,
        "target_kind": target_kind,
        "oof_scheme": oof_scheme,
        "n_train_rows": int(len(tr)),
        "n_test_rows": int(len(te)),
        "train_years": uniq_tr_years,
        "corr_with_neg_pos_train_oof": round(corr_tr, 4) if np.isfinite(corr_tr) else None,
        "corr_with_neg_pos_test": round(corr_te, 4) if np.isfinite(corr_te) else None,
        "final_fit_info": final_info,
        "oof_fold_infos": fold_infos,
    }
    return train_z, test_z, meta


def score_dynamic_race_probabilities(
    forecast: AttritionRaceForecast,
    actual_positions: pd.DataFrame | pd.Series | Mapping[str, float] | Sequence[float] | np.ndarray,
    *,
    likelihood: LikelihoodKind = "reverse_pl",
) -> dict[str, float]:
    """Proper scoring rules matching the fitted likelihood (Reverse-PL or Forward-PL)."""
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

    perm = np.argsort(pos_v, kind="mergesort")
    if likelihood == "reverse_pl":
        map_ll = reverse_pl_loglik_single(theta_hat[perm])
    else:
        map_ll = forward_pl_loglik_single(theta_hat[perm])

    if forecast.theta_draws is not None and forecast.theta_draws.shape[1] == n:
        draws_v = forecast.theta_draws[:, valid][:, perm]
        if likelihood == "reverse_pl":
            eta_m = -draws_v
            cum_m = np.logaddexp.accumulate(eta_m, axis=1)
            lls = np.sum(eta_m - cum_m, axis=1)
        else:
            th_rev = draws_v[:, ::-1]
            cum_m = np.logaddexp.accumulate(th_rev, axis=1)
            lls = np.sum(th_rev - cum_m, axis=1)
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


@dataclass
class _StateEdge:
    """Directed Gaussian AR(1) prior edge between consecutive observations of one constructor or driver."""

    u: int  # parent node index (-1 for debut node)
    v: int  # child node index
    kind: Literal["debut", "expansion_debut", "in_season", "off_season", "reg_break"]
    gap: int = 1
    n_prior_starts: int = 0
    n_prior_seasons: int = 0


class DynamicReversePLModel:
    """State-Space AR(1)/RW Reverse Plackett-Luce (plus ``forward_pl`` ablation) with Laplace & ``nutpie`` backends."""

    def __init__(
        self,
        *,
        likelihood: LikelihoodKind = "reverse_pl",
        backend: BackendKind = "laplace",
        rho_in: float = 0.99,
        rho_off: float = 0.72,
        rho_reg: float = 0.30,
        sigma_c0: float = 1.50,
        mu_new_entrant: float = -1.0,
        sigma_new_entrant: float = 0.75,
        sigma_rw: float = 0.14,
        sigma_off: float = 0.60,
        sigma_reg: float = 1.15,
        sigma_d: float = 0.55,
        sigma_beta: float = 2.00,
        dynamic_driver_form: bool = False,
        rho_d_off: float = 0.80,
        sigma_d_off: float = 0.35,
        driver_experience_mode: DriverExperienceMode = "uniform",
        rho_d_vet: float = 0.96,
        sigma_d_off_vet: float = 0.10,
        rho_d_rookie: float = 0.70,
        sigma_d_off_rookie: float = 0.35,
        veteran_min_starts: int = 35,
        rookie_prior_sd_mult: float = 1.0,
        prior_career_starts: Mapping[str, int] | None = None,
        eb_sigma_d_off: bool = False,
        sigma_d_off_grid: Sequence[float] = DEFAULT_SIGMA_D_OFF_GRID,
        eb_sigma_rw: bool = False,
        sigma_rw_grid: Sequence[float] = DEFAULT_SIGMA_RW_GRID,
        stage1_col: str | None = None,
        regulation_break_years: Sequence[int] = REGULATION_BREAK_YEARS,
        predict_n_sims: int = 2000,
        draws: int = 600,
        tune: int = 600,
        chains: int = 4,
        cores: int = 1,
        target_accept: float = 0.92,
        random_state: int = 42,
    ) -> None:
        if likelihood not in ("reverse_pl", "forward_pl"):
            raise ValueError(f"Unknown likelihood '{likelihood}'.")
        if backend not in ("laplace", "nutpie"):
            raise ValueError(f"Unknown backend '{backend}'.")
        if driver_experience_mode not in ("uniform", "experience_decay"):
            raise ValueError(f"Unknown driver_experience_mode '{driver_experience_mode}'.")
        self.likelihood: LikelihoodKind = likelihood
        self.backend: BackendKind = backend
        self.rho_in = float(rho_in)
        self.rho_off = float(rho_off)
        self.rho_reg = float(rho_reg)
        self.sigma_c0 = float(sigma_c0)
        self.mu_new_entrant = float(mu_new_entrant)
        self.sigma_new_entrant = float(sigma_new_entrant)
        self.sigma_rw = float(sigma_rw)
        self.sigma_off = float(sigma_off)
        self.sigma_reg = float(sigma_reg)
        self.sigma_d = float(sigma_d)
        self.sigma_beta = float(sigma_beta)
        self.dynamic_driver_form = bool(dynamic_driver_form)
        self.rho_d_off = float(rho_d_off)
        self.sigma_d_off = float(sigma_d_off)
        self.driver_experience_mode: DriverExperienceMode = driver_experience_mode
        self.rho_d_vet = float(rho_d_vet)
        self.sigma_d_off_vet = float(sigma_d_off_vet)
        self.rho_d_rookie = float(rho_d_rookie)
        self.sigma_d_off_rookie = float(sigma_d_off_rookie)
        self.veteran_min_starts = int(veteran_min_starts)
        self.rookie_prior_sd_mult = float(rookie_prior_sd_mult)
        self.prior_career_starts: dict[str, int] = (
            {str(k): int(v) for k, v in prior_career_starts.items()}
            if prior_career_starts is not None
            else {}
        )
        self.eb_sigma_d_off = bool(eb_sigma_d_off)
        self.sigma_d_off_grid = tuple(float(v) for v in sigma_d_off_grid)
        self.eb_sigma_rw = bool(eb_sigma_rw)
        self.sigma_rw_grid = tuple(float(v) for v in sigma_rw_grid)
        self.stage1_col = stage1_col
        self.regulation_break_years = tuple(sorted({int(y) for y in regulation_break_years}))
        self.predict_n_sims = int(predict_n_sims)
        self.draws = int(draws)
        self.tune = int(tune)
        self.chains = int(chains)
        self.cores = int(cores)
        self.target_accept = float(target_accept)
        self.random_state = int(random_state)

        # Fitted state
        self.fitted_: bool = False
        self.effective_sigma_rw_: float = self.sigma_rw
        self.effective_sigma_off_: float = self.sigma_off
        self.effective_sigma_d_: float = self.sigma_d
        self.effective_sigma_d_off_: float = self.sigma_d_off
        self.use_stage1_: bool = False

        self.c_vocab_: list[str] = []
        self.d_vocab_: list[str] = []
        self.c_to_idx_: dict[str, int] = {}
        self.d_to_idx_: dict[str, int] = {}

        # Per-constructor latest state metadata (for exact one-step/multi-step forward propagation)
        self.c_last_node_: dict[str, int] = {}
        self.c_last_year_: dict[str, int] = {}
        self.c_last_round_: dict[str, int] = {}
        self.c_last_time_idx_: dict[str, int] = {}

        # Per-driver seasonal state metadata (used when dynamic_driver_form=True)
        self.d_last_node_: dict[str, int] = {}
        self.d_last_year_: dict[str, int] = {}
        self.d_node_meta_: list[tuple[str, int]] = []  # (driver, year)
        self.d_edges_: list[_StateEdge] = []
        self.d_starts_by_year_: dict[tuple[str, int], int] = {}
        self.d_prior_starts_before_year_: dict[tuple[str, int], int] = {}
        self.delta_season_hat_: dict[tuple[str, int], float] = {}

        self.n_alpha_: int = 0
        self.n_d_: int = 0
        self.n_beta_: int = 0
        self.n_params_: int = 0
        self.n_train_races_: int = 0
        self.race_keys_: list[tuple[int, int]] = []
        self.node_meta_: list[tuple[str, int, int, int]] = []  # (lineage, year, round_num, time_idx)
        self.edges_: list[_StateEdge] = []

        # Full state MAP & sufficient-state posterior summary: S = [alpha_last(c) for c in c_vocab, delta(d), beta_s1?]
        self.psi_hat_: np.ndarray = np.empty(0, dtype=np.float64)
        self.suff_indices_: np.ndarray = np.empty(0, dtype=np.int64)
        self.suff_mean_: np.ndarray = np.empty(0, dtype=np.float64)
        self.suff_cov_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.suff_L_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.suff_draws_: np.ndarray | None = None  # (M_mcmc, |S|) when backend == "nutpie"
        self.sigma_rw_draws_: np.ndarray | None = None
        self.sigma_off_draws_: np.ndarray | None = None
        self.sigma_d_draws_: np.ndarray | None = None

        self.alpha_last_hat_: dict[str, float] = {}
        self.delta_hat_: dict[str, float] = {}
        self.beta_s1_hat_: float = 0.0
        self.lml_: float = float("nan")
        self.opt_success_: bool = True
        self.opt_nit_: int = 0
        self.eb_history_: list[dict[str, float]] = []
        self.eb_d_off_history_: list[dict[str, float]] = []
        self.diagnostics_: dict[str, Any] = {}
        self.reference_year_: int = 2022
        self.reference_round_: int = 0
        self.min_year_: int | None = None

        # Cached problem tensors for gradient checks / tests
        self._last_problem_: dict[str, Any] | None = None

    def _crosses_reg_break(self, y_prev: int, y_curr: int) -> bool:
        lo, hi = (y_prev, y_curr) if y_prev <= y_curr else (y_curr, y_prev)
        return any(lo < b <= hi for b in self.regulation_break_years)

    def _unseen_constructor_prior(self, target_year: int) -> tuple[float, float]:
        """Return ``(mu, sigma)`` for an unseen constructor lineage entering ``target_year``.

        Distinguishes initial-season grid anchors (``year == min_year`` -> ``N(0, sigma_c0^2)``)
        from clean-sheet expansion entrants arriving after ``min_year``
        (``year > min_year`` -> ``N(mu_new_entrant, sigma_new_entrant^2)``).
        """
        if self.min_year_ is not None and int(target_year) > int(self.min_year_):
            return self.mu_new_entrant, self.sigma_new_entrant
        return 0.0, self.sigma_c0

    def _edge_params(self, edge: _StateEdge, sigma_rw: float) -> tuple[float, float]:
        if edge.kind == "debut":
            return 0.0, self.sigma_c0
        if edge.kind == "expansion_debut":
            return 0.0, self.sigma_new_entrant
        if edge.kind == "reg_break":
            return self.rho_reg, self.sigma_reg
        if edge.kind == "off_season":
            return self.rho_off, self.sigma_off
        g = max(1, int(edge.gap))
        rho = self.rho_in**g
        if g == 1 or abs(self.rho_in - 1.0) < 1e-12:
            var = (sigma_rw**2) * float(g)
        else:
            var = (sigma_rw**2) * (1.0 - self.rho_in ** (2 * g)) / (1.0 - self.rho_in**2)
        return rho, float(np.sqrt(max(var, 1e-12)))

    def _driver_transition_hyperparams(
        self,
        n_prior_starts: int,
        *,
        sigma_d_off: float | None = None,
    ) -> tuple[float, float]:
        """Return base 1-season AR(1) ``(rho_d, sigma_d_off)`` for a driver entering a new season."""
        if self.driver_experience_mode == "experience_decay":
            if int(n_prior_starts) >= self.veteran_min_starts:
                return self.rho_d_vet, self.sigma_d_off_vet
            return self.rho_d_rookie, self.sigma_d_off_rookie * self.rookie_prior_sd_mult
        sig = self.sigma_d_off if sigma_d_off is None else float(sigma_d_off)
        return self.rho_d_off, sig

    def _driver_edge_params(
        self,
        edge: _StateEdge,
        *,
        sigma_d_off: float | None = None,
    ) -> tuple[float, float]:
        if edge.kind == "debut":
            return 0.0, self.sigma_d
        rho_base, sig_base = self._driver_transition_hyperparams(
            edge.n_prior_starts,
            sigma_d_off=sigma_d_off,
        )
        g = max(1, int(edge.gap))
        rho = rho_base**g
        if g == 1:
            return rho, sig_base
        if abs(rho_base - 1.0) < 1e-12:
            var = (sig_base**2) * float(g)
        else:
            var = (sig_base**2) * (1.0 - rho_base ** (2 * g)) / (1.0 - rho_base**2)
        return rho, float(np.sqrt(max(var, 1e-12)))

    def _driver_step_params(
        self,
        driver: str,
        target_year: int,
    ) -> tuple[float, float, bool]:
        """Return ``(rho, sigma, is_known_driver)`` for predicting ``target_year``."""
        if driver not in self.d_to_idx_:
            return 0.0, self.effective_sigma_d_, False
        if not self.dynamic_driver_form:
            return 1.0, 0.0, True
        y_prev = self.d_last_year_.get(driver)
        if y_prev is None:
            return 0.0, self.effective_sigma_d_, False
        ty = int(target_year)
        if ty > y_prev:
            n_prior_starts = int(self.prior_career_starts.get(driver, 0)) + sum(
                cnt for (d_k, y_k), cnt in self.d_starts_by_year_.items() if d_k == driver and y_k < ty
            )
            rho_base, sig_base = self._driver_transition_hyperparams(
                n_prior_starts,
                sigma_d_off=self.effective_sigma_d_off_,
            )
            gap = ty - y_prev
            rho = rho_base**gap
            if gap == 1:
                return rho, sig_base, True
            if abs(rho_base - 1.0) < 1e-12:
                var = (sig_base**2) * float(gap)
            else:
                var = (sig_base**2) * (1.0 - rho_base ** (2 * gap)) / (1.0 - rho_base**2)
            return rho, float(np.sqrt(max(var, 1e-12))), True
        return 1.0, 0.0, True

    def _step_params(
        self,
        lineage: str,
        target_year: int,
        target_round: int,
        *,
        sigma_rw: float,
        sigma_off: float,
    ) -> tuple[float, float, bool]:
        """Return ``(rho, sigma, is_known_constructor)`` for predicting ``(target_year, target_round)``."""
        if lineage not in self.c_last_year_:
            _mu, sig = self._unseen_constructor_prior(target_year)
            return 0.0, sig, False
        y_prev = self.c_last_year_[lineage]
        r_prev = self.c_last_round_[lineage]
        ty = int(target_year)
        tr = int(target_round)
        if ty > y_prev:
            if self._crosses_reg_break(y_prev, ty):
                return self.rho_reg, self.sigma_reg, True
            return self.rho_off, sigma_off, True
        gap = max(1, tr - r_prev) if ty == y_prev else 1
        rho = self.rho_in**gap
        if gap == 1 or abs(self.rho_in - 1.0) < 1e-12:
            var = (sigma_rw**2) * float(gap)
        else:
            var = (sigma_rw**2) * (1.0 - self.rho_in ** (2 * gap)) / (1.0 - self.rho_in**2)
        return rho, float(np.sqrt(max(var, 1e-12))), True

    def _build_problem(self, train_df: pd.DataFrame, target_col: str) -> dict[str, Any]:
        work = train_df.copy()
        work["_target_pos"] = pd.to_numeric(work[target_col], errors="coerce")
        work = work[np.isfinite(work["_target_pos"])].copy()
        if len(work) == 0:
            return {"empty": True}

        work["_year"] = pd.to_numeric(work["year"], errors="coerce").astype(int)
        work["_round_num"] = ensure_round_num_column(work).astype(int)
        work["_driver"] = work["Driver"].fillna("UNK").astype(str)
        work["_lineage"] = _resolve_lineage_list(work)

        if self.stage1_col is not None:
            if self.stage1_col in work.columns:
                s_vals = pd.to_numeric(work[self.stage1_col], errors="coerce").to_numpy(dtype=np.float64)
                s_vals = np.where(np.isfinite(s_vals), s_vals, 0.0)
            else:
                s_vals = np.zeros(len(work), dtype=np.float64)
            work["_s1"] = s_vals
        else:
            work["_s1"] = 0.0

        work = work.sort_values(["_year", "_round_num", "_target_pos", "_driver"], kind="mergesort").reset_index(drop=True)

        race_keys: list[tuple[int, int]] = []
        race_groups: list[np.ndarray] = []
        grouped = work.groupby(["_year", "_round_num"], sort=True).groups
        for (yr, rn), idx in sorted(grouped.items()):
            idx_arr = np.asarray(list(idx), dtype=np.int64)
            if len(idx_arr) < 2:
                continue
            idx_arr = idx_arr[np.argsort(work["_target_pos"].to_numpy()[idx_arr], kind="mergesort")]
            race_keys.append((int(yr), int(rn)))
            race_groups.append(idx_arr)

        if not race_groups:
            return {"empty": True}

        used_idx = np.concatenate(race_groups)
        c_vocab = sorted(set(work["_lineage"].iloc[used_idx]))
        d_vocab = sorted(set(work["_driver"].iloc[used_idx]))
        c_to_idx = {c: i for i, c in enumerate(c_vocab)}
        d_to_idx = {d: i for i, d in enumerate(d_vocab)}

        # Count causal completed starts per (driver, year) strictly within train_df
        used_drvs = work["_driver"].iloc[used_idx].tolist()
        used_yrs = work["_year"].iloc[used_idx].tolist()
        d_starts_by_year: dict[tuple[str, int], int] = {}
        for d, y in zip(used_drvs, used_yrs):
            key = (str(d), int(y))
            d_starts_by_year[key] = d_starts_by_year.get(key, 0) + 1

        # Construct driver state nodes: 1 static node per driver (default) OR 1 AR(1) node per active (driver, year)
        d_node_meta: list[tuple[str, int]] = []
        d_edges: list[_StateEdge] = []
        d_last_node: dict[str, int] = {}
        d_last_year: dict[str, int] = {}
        d_year_to_node: dict[tuple[str, int], int] = {}
        d_prior_starts_before_year: dict[tuple[str, int], int] = {}
        if self.dynamic_driver_form:
            active_dy = sorted({(int(y), str(d)) for d, y in zip(used_drvs, used_yrs)})
            for yr_d, drv in active_dy:
                n_prior_starts = int(self.prior_career_starts.get(drv, 0)) + sum(
                    cnt for (d_k, y_k), cnt in d_starts_by_year.items() if d_k == drv and y_k < yr_d
                )
                n_prior_seasons = sum(
                    1 for (d_k, y_k), cnt in d_starts_by_year.items() if d_k == drv and y_k < yr_d and cnt > 0
                )
                d_prior_starts_before_year[(drv, yr_d)] = n_prior_starts
                dnid = len(d_node_meta)
                d_node_meta.append((drv, yr_d))
                d_year_to_node[(drv, yr_d)] = dnid
                if drv not in d_last_node:
                    d_edges.append(
                        _StateEdge(
                            u=-1,
                            v=dnid,
                            kind="debut",
                            gap=1,
                            n_prior_starts=n_prior_starts,
                            n_prior_seasons=n_prior_seasons,
                        )
                    )
                else:
                    gap_y = max(1, yr_d - d_last_year[drv])
                    d_edges.append(
                        _StateEdge(
                            u=d_last_node[drv],
                            v=dnid,
                            kind="off_season",
                            gap=gap_y,
                            n_prior_starts=n_prior_starts,
                            n_prior_seasons=n_prior_seasons,
                        )
                    )
                d_last_node[drv] = dnid
                d_last_year[drv] = yr_d
            n_d = len(d_node_meta)
        else:
            for d, y in zip(used_drvs, used_yrs):
                yi = int(y)
                if d not in d_last_year or yi > d_last_year[d]:
                    d_last_year[d] = yi
            d_last_node = dict(d_to_idx)
            n_d = len(d_vocab)

        # Construct sparse active constructor-round state nodes & edges in chronological order
        node_meta: list[tuple[str, int, int, int]] = []
        edges: list[_StateEdge] = []
        c_last_node: dict[str, int] = {}
        c_last_year: dict[str, int] = {}
        c_last_round: dict[str, int] = {}
        c_last_time_idx: dict[str, int] = {}

        # Map each observation inside used_idx to (alpha_node_idx, driver_idx)
        alpha_flat_list: list[int] = []
        driver_flat_list: list[int] = []
        s1_flat_list: list[float] = []
        race_obs_slices: list[tuple[int, int]] = []
        race_t_idx_list: list[int] = []

        min_year = int(race_keys[0][0])

        cursor = 0
        for t_idx, ((yr, rn), idx_arr) in enumerate(zip(race_keys, race_groups)):
            race_lins = work["_lineage"].iloc[idx_arr].tolist()
            race_drvs = work["_driver"].iloc[idx_arr].tolist()
            race_s1 = work["_s1"].to_numpy(dtype=np.float64)[idx_arr]

            local_lin_node: dict[str, int] = {}
            for lin in sorted(set(race_lins)):
                node_id = len(node_meta)
                node_meta.append((lin, yr, rn, t_idx))
                if lin not in c_last_node:
                    deb_kind: Literal["debut", "expansion_debut"] = (
                        "expansion_debut" if yr > min_year else "debut"
                    )
                    edges.append(_StateEdge(u=-1, v=node_id, kind=deb_kind, gap=1))
                else:
                    y_prev = c_last_year[lin]
                    t_prev = c_last_time_idx[lin]
                    if yr > y_prev:
                        kind: Literal["debut", "expansion_debut", "in_season", "off_season", "reg_break"] = (
                            "reg_break" if self._crosses_reg_break(y_prev, yr) else "off_season"
                        )
                        edges.append(_StateEdge(u=c_last_node[lin], v=node_id, kind=kind, gap=1))
                    else:
                        edges.append(
                            _StateEdge(u=c_last_node[lin], v=node_id, kind="in_season", gap=max(1, t_idx - t_prev))
                        )
                c_last_node[lin] = node_id
                c_last_year[lin] = yr
                c_last_round[lin] = rn
                c_last_time_idx[lin] = t_idx
                local_lin_node[lin] = node_id

            for lin, drv, sv in zip(race_lins, race_drvs, race_s1):
                alpha_flat_list.append(local_lin_node[lin])
                if self.dynamic_driver_form:
                    driver_flat_list.append(d_year_to_node[(drv, yr)])
                else:
                    driver_flat_list.append(d_to_idx[drv])
                s1_flat_list.append(float(sv))
            race_obs_slices.append((cursor, cursor + len(idx_arr)))
            race_t_idx_list.append(t_idx)
            cursor += len(idx_arr)

        T = len(race_groups)
        N_max = max(len(g) for g in race_groups)
        mask = np.zeros((T, N_max), dtype=bool)
        race_idx_flat = np.empty(cursor, dtype=np.int64)
        pos_idx_flat = np.empty(cursor, dtype=np.int64)
        rev_pos_idx_flat = np.empty(cursor, dtype=np.int64)
        for r_i, g in enumerate(race_groups):
            ln = len(g)
            mask[r_i, :ln] = True
            st, en = race_obs_slices[r_i]
            race_idx_flat[st:en] = r_i
            pos_arr = np.arange(ln, dtype=np.int64)
            pos_idx_flat[st:en] = pos_arr
            rev_pos_idx_flat[st:en] = (ln - 1) - pos_arr

        n_alpha = len(node_meta)
        use_s1 = self.stage1_col is not None
        n_beta = 1 if use_s1 else 0
        P = n_alpha + n_d + n_beta

        return {
            "empty": False,
            "min_year": min_year,
            "race_keys": race_keys,
            "c_vocab": c_vocab,
            "d_vocab": d_vocab,
            "c_to_idx": c_to_idx,
            "d_to_idx": d_to_idx,
            "node_meta": node_meta,
            "edges": edges,
            "c_last_node": c_last_node,
            "c_last_year": c_last_year,
            "c_last_round": c_last_round,
            "c_last_time_idx": c_last_time_idx,
            "d_node_meta": d_node_meta,
            "d_edges": d_edges,
            "d_starts_by_year": d_starts_by_year,
            "d_prior_starts_before_year": d_prior_starts_before_year,
            "d_last_node": d_last_node,
            "d_last_year": d_last_year,
            "alpha_flat": np.asarray(alpha_flat_list, dtype=np.int64),
            "driver_flat": np.asarray(driver_flat_list, dtype=np.int64),
            "s1_flat": np.asarray(s1_flat_list, dtype=np.float64),
            "race_obs_slices": race_obs_slices,
            "race_idx_flat": race_idx_flat,
            "pos_idx_flat": pos_idx_flat,
            "rev_pos_idx_flat": rev_pos_idx_flat,
            "mask": mask,
            "n_alpha": n_alpha,
            "n_d": n_d,
            "n_beta": n_beta,
            "P": P,
            "use_s1": use_s1,
            "T": T,
            "N_max": N_max,
        }

    def _build_prior_precision(
        self,
        prob: dict[str, Any],
        sigma_rw: float,
        *,
        sigma_d_off: float | None = None,
    ) -> tuple[csc_matrix, float]:
        """Construct exact sparse tridiagonal+diagonal prior precision ``Q_prior`` and ``0.5 * log|Q_prior|``."""
        P = prob["P"]
        n_alpha = prob["n_alpha"]
        n_d = prob["n_d"]
        n_beta = prob["n_beta"]

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        half_logdet = 0.0

        for edge in prob["edges"]:
            rho, sig = self._edge_params(edge, sigma_rw)
            inv_var = 1.0 / (sig * sig)
            half_logdet -= float(np.log(sig))
            v = edge.v
            if edge.u < 0:
                rows.append(v)
                cols.append(v)
                vals.append(inv_var)
            else:
                u = edge.u
                rows.extend([u, v, u, v])
                cols.extend([u, v, v, u])
                vals.extend([rho * rho * inv_var, inv_var, -rho * inv_var, -rho * inv_var])

        d_edges = prob.get("d_edges", [])
        if self.dynamic_driver_form and d_edges:
            for edge in d_edges:
                rho, sig = self._driver_edge_params(edge, sigma_d_off=sigma_d_off)
                inv_var = 1.0 / (sig * sig)
                half_logdet -= float(np.log(sig))
                v = n_alpha + edge.v
                if edge.u < 0:
                    rows.append(v)
                    cols.append(v)
                    vals.append(inv_var)
                else:
                    u = n_alpha + edge.u
                    rows.extend([u, v, u, v])
                    cols.extend([u, v, v, u])
                    vals.extend([rho * rho * inv_var, inv_var, -rho * inv_var, -rho * inv_var])
        else:
            inv_vd = 1.0 / (self.sigma_d * self.sigma_d)
            log_sd = float(np.log(self.sigma_d))
            for j in range(n_d):
                idx = n_alpha + j
                rows.append(idx)
                cols.append(idx)
                vals.append(inv_vd)
                half_logdet -= log_sd

        if n_beta > 0:
            inv_vb = 1.0 / (self.sigma_beta * self.sigma_beta)
            rows.append(n_alpha + n_d)
            cols.append(n_alpha + n_d)
            vals.append(inv_vb)
            half_logdet -= float(np.log(self.sigma_beta))

        Q = coo_matrix((vals, (rows, cols)), shape=(P, P), dtype=np.float64).tocsc()
        return Q, half_logdet

    def _build_prior_mean(self, prob: dict[str, Any]) -> np.ndarray:
        """Construct prior mean vector ``m_prior`` (nonzero only at clean-sheet expansion debuts)."""
        m_prior = np.zeros(prob["P"], dtype=np.float64)
        if self.mu_new_entrant != 0.0:
            for edge in prob["edges"]:
                if edge.kind == "expansion_debut":
                    m_prior[edge.v] = self.mu_new_entrant
        return m_prior

    def _make_obj_and_grad(
        self,
        prob: dict[str, Any],
        Q_prior: csc_matrix,
        *,
        use_prior_mean: bool = True,
    ):
        T = prob["T"]
        N_max = prob["N_max"]
        mask = prob["mask"]
        alpha_flat = prob["alpha_flat"]
        driver_flat = prob["driver_flat"]
        s1_flat = prob["s1_flat"]
        n_alpha = prob["n_alpha"]
        n_d = prob["n_d"]
        n_beta = prob["n_beta"]
        P = prob["P"]
        use_s1 = prob["use_s1"]
        off_d = n_alpha
        off_b = n_alpha + n_d
        lik = self.likelihood
        m_prior = self._build_prior_mean(prob) if use_prior_mean else np.zeros(P, dtype=np.float64)
        has_nonzero_mean = bool(np.any(m_prior != 0.0))

        def obj_and_grad(psi: np.ndarray) -> tuple[float, np.ndarray]:
            theta_flat = psi[alpha_flat] + psi[off_d + driver_flat]
            if use_s1:
                theta_flat = theta_flat + psi[off_b] * s1_flat

            if lik == "reverse_pl":
                eta = np.full((T, N_max), -np.inf, dtype=np.float64)
                eta[mask] = -theta_flat
                nll, grad_2d = _reverse_pl_batch_nll_and_grad_unit(eta, mask)
            else:
                th_pad = np.full((T, N_max), -np.inf, dtype=np.float64)
                th_pad[mask] = theta_flat
                nll, grad_2d = _forward_pl_batch_nll_and_grad_unit(th_pad, mask)

            g_flat = grad_2d[mask]
            grad_psi = np.empty(P, dtype=np.float64)
            grad_psi[:n_alpha] = np.bincount(alpha_flat, weights=g_flat, minlength=n_alpha)
            grad_psi[off_d:off_b] = np.bincount(driver_flat, weights=g_flat, minlength=n_d)
            if n_beta > 0:
                grad_psi[off_b] = float(np.dot(s1_flat, g_flat))

            diff = (psi - m_prior) if has_nonzero_mean else psi
            Qp = Q_prior @ diff
            nll += 0.5 * float(np.dot(diff, Qp))
            grad_psi += Qp
            return nll, grad_psi

        return obj_and_grad

    def _assemble_full_hessian_csc(
        self,
        prob: dict[str, Any],
        Q_prior: csc_matrix,
        psi_hat: np.ndarray,
    ) -> csc_matrix:
        P = prob["P"]
        alpha_flat = prob["alpha_flat"]
        driver_flat = prob["driver_flat"]
        s1_flat = prob["s1_flat"]
        off_d = prob["n_alpha"]
        off_b = prob["n_alpha"] + prob["n_d"]
        use_s1 = prob["use_s1"]
        lik = self.likelihood

        theta_all = psi_hat[alpha_flat] + psi_hat[off_d + driver_flat]
        if use_s1:
            theta_all = theta_all + psi_hat[off_b] * s1_flat

        rows_list: list[np.ndarray] = []
        cols_list: list[np.ndarray] = []
        vals_list: list[np.ndarray] = []

        for st, en in prob["race_obs_slices"]:
            n_r = en - st
            if n_r < 2:
                continue
            H_th = _single_race_pl_hessian_theta(theta_all[st:en], lik)
            # Map theta_i = alpha[a_i] + delta[d_i] + s1_i * beta
            a_idx = alpha_flat[st:en]
            d_idx = off_d + driver_flat[st:en]
            ii, jj = np.meshgrid(np.arange(n_r), np.arange(n_r), indexing="ij")
            flat_h = H_th.ravel()
            aa_r = a_idx[ii].ravel()
            aa_c = a_idx[jj].ravel()
            dd_r = d_idx[ii].ravel()
            dd_c = d_idx[jj].ravel()

            rows_list.extend([aa_r, dd_r, aa_r, dd_r])
            cols_list.extend([aa_c, dd_c, dd_c, aa_c])
            vals_list.extend([flat_h, flat_h, flat_h, flat_h])

            if use_s1:
                sr = s1_flat[st:en]
                hs = H_th @ sr
                b_arr = np.full(n_r, off_b, dtype=np.int64)
                rows_list.extend([a_idx, b_arr, d_idx, b_arr, np.array([off_b], dtype=np.int64)])
                cols_list.extend([b_arr, a_idx, b_arr, d_idx, np.array([off_b], dtype=np.int64)])
                vals_list.extend([hs, hs, hs, hs, np.array([float(sr @ hs)], dtype=np.float64)])

        if vals_list:
            H_lik = coo_matrix(
                (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
                shape=(P, P),
                dtype=np.float64,
            ).tocsc()
            return (Q_prior + H_lik).tocsc()
        return Q_prior.copy()

    def _solve_laplace_for_sigma_rw(
        self,
        prob: dict[str, Any],
        sigma_rw: float,
        psi_init: np.ndarray,
        *,
        sigma_d_off: float | None = None,
    ) -> dict[str, Any]:
        Q_prior, half_logdet_Q = self._build_prior_precision(prob, sigma_rw, sigma_d_off=sigma_d_off)
        obj_and_grad = self._make_obj_and_grad(prob, Q_prior)
        res = minimize(
            obj_and_grad,
            psi_init,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 400, "ftol": 1e-11, "gtol": 1e-6},
        )
        psi_hat = np.asarray(res.x, dtype=np.float64)
        nll_hat = float(res.fun)
        H_csc = self._assemble_full_hessian_csc(prob, Q_prior, psi_hat)
        # Tiny stabilizing ridge only if LU fails (should already be strictly SPD)
        jitter = 0.0
        lu = None
        for _ in range(5):
            try:
                H_use = H_csc if jitter == 0.0 else (H_csc + jitter * csc_matrix(np.eye(prob["P"]))).tocsc()
                lu = splu(H_use)
                break
            except RuntimeError:
                jitter = 1e-8 if jitter == 0.0 else jitter * 10.0
        if lu is None:  # pragma: no cover
            raise RuntimeError("Sparse LU factorization failed on DynamicReversePL Hessian.")
        diag_u = np.abs(lu.U.diagonal())
        half_logdet_H = 0.5 * float(np.sum(np.log(np.maximum(diag_u, 1e-300))))
        # Laplace log marginal likelihood: log p(D|psi) + log p(psi) + P/2 log(2pi) - 1/2 log|H|
        # = -nll_hat + 0.5 log|Q_prior| - 0.5 log|H|
        lml = -nll_hat + half_logdet_Q - half_logdet_H
        return {
            "sigma_rw": float(sigma_rw),
            "sigma_d_off": float(self.sigma_d_off if sigma_d_off is None else sigma_d_off),
            "psi_hat": psi_hat,
            "nll_hat": nll_hat,
            "lml": lml,
            "lu": lu,
            "Q_prior": Q_prior,
            "H_csc": H_csc,
            "opt_success": bool(res.success),
            "opt_nit": int(res.nit),
            "obj_and_grad": obj_and_grad,
        }

    def _fit_laplace(self, prob: dict[str, Any]) -> None:
        P = prob["P"]
        psi_warm = np.zeros(P, dtype=np.float64)
        self.eb_history_ = []
        self.eb_d_off_history_ = []

        has_driver_off_season = any(e.kind == "off_season" for e in prob.get("d_edges", []))
        use_eb_d_off = (
            self.eb_sigma_d_off
            and self.dynamic_driver_form
            and self.driver_experience_mode == "uniform"
            and has_driver_off_season
        )
        use_eb_rw = self.eb_sigma_rw and len(prob["race_keys"]) >= 4

        rw_cands = self.sigma_rw_grid if use_eb_rw else (self.sigma_rw,)
        d_off_cands = self.sigma_d_off_grid if use_eb_d_off else (self.sigma_d_off,)

        if use_eb_rw or use_eb_d_off:
            best_sol: dict[str, Any] | None = None
            for sig_d_off in d_off_cands:
                for sig_rw in rw_cands:
                    sol = self._solve_laplace_for_sigma_rw(
                        prob,
                        float(sig_rw),
                        psi_warm,
                        sigma_d_off=float(sig_d_off),
                    )
                    psi_warm = sol["psi_hat"]
                    # Weak HalfNormal(0.25) prior only on sigma_rw when EB-selecting sigma_rw;
                    # pure flat Laplace LML on sigma_d_off.
                    log_hp = (-0.5 * (float(sig_rw) / 0.25) ** 2) if use_eb_rw else 0.0
                    score = sol["lml"] + log_hp
                    entry = {
                        "sigma_rw": float(sig_rw),
                        "sigma_d_off": float(sig_d_off),
                        "lml": float(sol["lml"]),
                        "lml_penalized": float(score),
                    }
                    self.eb_history_.append(entry)
                    if use_eb_d_off:
                        self.eb_d_off_history_.append(entry)
                    if best_sol is None or score > best_sol["_eb_score"]:
                        sol["_eb_score"] = score
                        best_sol = sol
            assert best_sol is not None
            sol = best_sol
        else:
            sol = self._solve_laplace_for_sigma_rw(
                prob,
                self.sigma_rw,
                psi_warm,
                sigma_d_off=self.sigma_d_off,
            )

        self.effective_sigma_rw_ = float(sol["sigma_rw"])
        self.effective_sigma_off_ = float(self.sigma_off)
        self.effective_sigma_d_ = float(self.sigma_d)
        self.effective_sigma_d_off_ = float(sol["sigma_d_off"])
        self.psi_hat_ = sol["psi_hat"]
        self.lml_ = float(sol["lml"])
        self.opt_success_ = bool(sol["opt_success"])
        self.opt_nit_ = int(sol["opt_nit"])
        self._last_problem_ = {
            "obj_and_grad": sol["obj_and_grad"],
            "H_csc": sol["H_csc"],
            "Q_prior": sol["Q_prior"],
        }

        # Exact marginal posterior covariance on predictive sufficient state S via sparse splu solves
        suff_idx = self.suff_indices_
        k_s = len(suff_idx)
        lu = sol["lu"]
        cov_s = np.empty((k_s, k_s), dtype=np.float64)
        for j, col_idx in enumerate(suff_idx):
            e = np.zeros(P, dtype=np.float64)
            e[int(col_idx)] = 1.0
            x = lu.solve(e)
            cov_s[:, j] = x[suff_idx]
        cov_s = 0.5 * (cov_s + cov_s.T)
        self.suff_mean_ = self.psi_hat_[suff_idx].copy()
        self.suff_cov_ = cov_s
        self.suff_L_ = _safe_cholesky(cov_s)
        self.suff_draws_ = None
        self.diagnostics_ = {
            "backend": "laplace",
            "likelihood": self.likelihood,
            "opt_success": self.opt_success_,
            "opt_nit": self.opt_nit_,
            "lml": self.lml_,
            "sigma_rw": self.effective_sigma_rw_,
            "sigma_off": self.effective_sigma_off_,
            "sigma_d": self.effective_sigma_d_,
            "sigma_d_off": self.effective_sigma_d_off_,
            "driver_experience_mode": self.driver_experience_mode,
            "has_driver_off_season": bool(has_driver_off_season),
            "n_params": int(P),
            "n_suff": int(k_s),
        }

    def _fit_nutpie(self, prob: dict[str, Any]) -> None:
        if self.dynamic_driver_form:
            raise NotImplementedError("dynamic_driver_form=True is currently implemented for backend='laplace'.")
        os.environ["PYTENSOR_FLAGS"] = "cxx="
        import arviz as az
        import pymc as pm
        import pytensor.tensor as pt

        c_vocab = prob["c_vocab"]
        n_c = len(c_vocab)
        n_d = prob["n_d"]
        use_s1 = prob["use_s1"]
        race_keys = prob["race_keys"]
        min_year = int(prob["min_year"])
        years_per_race = [yr for yr, _ in race_keys]
        uniq_years = sorted(set(years_per_race))

        # Group chronological race indices by season year (only <=5 seasons)
        season_t_indices: dict[int, list[int]] = {}
        for t_i, (yr, _rn) in enumerate(race_keys):
            season_t_indices.setdefault(yr, []).append(t_i)

        # Build mapping (c_idx, t_i) -> slot inside flattened per-season state vector
        node_to_flat_pos: dict[int, int] = {}
        flat_lookup: dict[tuple[str, int], int] = {}
        # Precompute per-season structure for pure BLAS non-centered AR(1) recursion
        season_specs: list[dict[str, Any]] = []
        c_last_seen_year: dict[str, int] = {}
        c_last_seen_global_idx: dict[str, int] = {}
        global_cursor = 0

        for yr in uniq_years:
            t_list = season_t_indices[yr]
            k_s = len(t_list)
            # Constructors active at least once in this season
            c_in_yr = sorted({meta[0] for meta in prob["node_meta"] if meta[1] == yr})
            c_local_idx = {c: i for i, c in enumerate(c_in_yr)}
            n_cs = len(c_in_yr)

            # Determine transition type into the start of season `yr` for each active constructor
            prev_gidx = np.full(n_cs, -1, dtype=np.int64)
            is_debut = np.zeros(n_cs, dtype=bool)
            is_exp_debut = np.zeros(n_cs, dtype=bool)
            is_reg = np.zeros(n_cs, dtype=bool)
            is_off = np.zeros(n_cs, dtype=bool)
            for i_c, lin in enumerate(c_in_yr):
                if lin not in c_last_seen_year:
                    if yr > min_year:
                        is_exp_debut[i_c] = True
                    else:
                        is_debut[i_c] = True
                elif self._crosses_reg_break(c_last_seen_year[lin], yr):
                    is_reg[i_c] = True
                    prev_gidx[i_c] = c_last_seen_global_idx[lin]
                else:
                    is_off[i_c] = True
                    prev_gidx[i_c] = c_last_seen_global_idx[lin]

            # Lower-triangular geometric matrix for within-season innovations j = 1..k_s-1
            p_vec = np.array([self.rho_in**i for i in range(k_s)], dtype=np.float64)
            A_in = np.zeros((k_s, max(k_s - 1, 0)), dtype=np.float64)
            for i in range(1, k_s):
                for j in range(1, i + 1):
                    A_in[i, j - 1] = self.rho_in ** (i - j)

            # Record global flat offset (n_cs, k_s) for each (lin, t_i) in this season
            t_to_local = {t_i: j for j, t_i in enumerate(t_list)}
            for i_c, lin in enumerate(c_in_yr):
                for t_i in t_list:
                    flat_lookup[(lin, t_i)] = global_cursor + i_c * k_s + t_to_local[t_i]
                c_last_seen_year[lin] = yr
                c_last_seen_global_idx[lin] = global_cursor + i_c * k_s + (k_s - 1)

            season_specs.append(
                {
                    "year": yr,
                    "n_cs": n_cs,
                    "k_s": k_s,
                    "prev_gidx": prev_gidx,
                    "is_debut": is_debut,
                    "is_exp_debut": is_exp_debut,
                    "is_reg": is_reg,
                    "is_off": is_off,
                    "p_vec": p_vec,
                    "A_in": A_in,
                }
            )
            global_cursor += n_cs * k_s

        # Map each sparse node_id -> flat tensor index in concatenated season blocks
        for node_id, (lin, _yr, _rn, t_i) in enumerate(prob["node_meta"]):
            node_to_flat_pos[node_id] = flat_lookup[(lin, t_i)]

        obs_alpha_flat = np.array([node_to_flat_pos[int(nid)] for nid in prob["alpha_flat"]], dtype=np.int64)
        suff_alpha_flat = np.array(
            [node_to_flat_pos[prob["c_last_node"][lin]] for lin in c_vocab], dtype=np.int64
        )
        driver_flat = prob["driver_flat"]
        s1_flat = prob["s1_flat"]
        race_idx_flat = prob["race_idx_flat"]
        pos_idx_flat = prob["pos_idx_flat"]
        rev_pos_idx_flat = prob["rev_pos_idx_flat"]
        mask = prob["mask"]
        n_races, n_max = mask.shape
        upper_ones = np.triu(np.ones((n_max, n_max), dtype=np.float64))
        lik = self.likelihood

        with pm.Model() as m:
            sigma_rw = pm.HalfNormal("sigma_rw", sigma=0.25)
            sigma_off = pm.HalfNormal("sigma_off", sigma=0.75)
            sigma_d = pm.HalfNormal("sigma_d", sigma=0.75)

            alpha_blocks: list[Any] = []
            alpha_all_so_far: Any = None
            for spec in season_specs:
                yr = spec["year"]
                n_cs = spec["n_cs"]
                k_s = spec["k_s"]
                z0 = pm.Normal(f"z0_{yr}", mu=0.0, sigma=1.0, shape=(n_cs,))
                is_deb_t = pt.as_tensor_variable(spec["is_debut"].astype(np.float64))
                is_exp_t = pt.as_tensor_variable(spec["is_exp_debut"].astype(np.float64))
                is_reg_t = pt.as_tensor_variable(spec["is_reg"].astype(np.float64))
                is_off_t = pt.as_tensor_variable(spec["is_off"].astype(np.float64))

                if alpha_all_so_far is None:
                    init_state = self.sigma_c0 * z0
                else:
                    safe_prev = np.maximum(spec["prev_gidx"], 0)
                    prev_vals = alpha_all_so_far[safe_prev]
                    mean_init = (
                        (self.rho_off * is_off_t + self.rho_reg * is_reg_t) * prev_vals
                        + self.mu_new_entrant * is_exp_t
                    )
                    sig_init = (
                        self.sigma_c0 * is_deb_t
                        + self.sigma_new_entrant * is_exp_t
                        + sigma_off * is_off_t
                        + self.sigma_reg * is_reg_t
                    )
                    init_state = mean_init + sig_init * z0

                p_t = pt.as_tensor_variable(spec["p_vec"])
                if k_s > 1:
                    z_in = pm.Normal(f"zin_{yr}", mu=0.0, sigma=1.0, shape=(n_cs, k_s - 1))
                    A_t = pt.as_tensor_variable(spec["A_in"].T)
                    alpha_s = init_state[:, None] * p_t[None, :] + sigma_rw * pt.dot(z_in, A_t)
                else:
                    alpha_s = init_state[:, None]

                alpha_blocks.append(alpha_s.ravel())
                alpha_all_so_far = pt.concatenate(alpha_blocks, axis=0)

            assert alpha_all_so_far is not None
            z_d = pm.Normal("z_d", mu=0.0, sigma=1.0, shape=(n_d,))
            delta = pm.Deterministic("delta", sigma_d * z_d)
            alpha_last = pm.Deterministic("alpha_last", alpha_all_so_far[suff_alpha_flat])

            theta_flat = alpha_all_so_far[obs_alpha_flat] + delta[driver_flat]
            if use_s1:
                beta_s1 = pm.Normal("beta_s1", mu=0.0, sigma=self.sigma_beta)
                theta_flat = theta_flat + beta_s1 * pt.as_tensor_variable(s1_flat)

            valid_t = pt.as_tensor_variable(mask.astype(np.float64))
            u_t = pt.as_tensor_variable(upper_ones)
            eta = pt.zeros((n_races, n_max), dtype="float64")
            if lik == "reverse_pl":
                eta = pt.set_subtensor(eta[race_idx_flat, pos_idx_flat], -theta_flat)
            else:
                eta = pt.set_subtensor(eta[race_idx_flat, rev_pos_idx_flat], theta_flat)
            row_max = pt.max(pt.where(valid_t > 0.5, eta, -1e9), axis=1, keepdims=True)
            eta_shift = pt.where(valid_t > 0.5, eta - row_max, 0.0)
            e_shift = pt.exp(pt.maximum(eta_shift, -500.0)) * valid_t
            cum_exp = pt.dot(e_shift, u_t)
            log_cum = row_max + pt.log(pt.maximum(cum_exp, 1e-300))
            ll_total = pt.sum((eta - log_cum) * valid_t)
            pm.Potential("pl_likelihood", ll_total)

            idata = pm.sample(
                draws=self.draws,
                tune=self.tune,
                chains=self.chains,
                cores=self.cores,
                nuts_sampler="nutpie",
                target_accept=self.target_accept,
                random_seed=self.random_state,
                progressbar=False,
            )

        # Extract posterior draws on sufficient state [alpha_last, delta, beta_s1?]
        a_s = np.asarray(idata.posterior["alpha_last"].values, dtype=np.float64).reshape(-1, n_c)
        d_s = np.asarray(idata.posterior["delta"].values, dtype=np.float64).reshape(-1, n_d)
        parts = [a_s, d_s]
        if use_s1:
            b_s = np.asarray(idata.posterior["beta_s1"].values, dtype=np.float64).reshape(-1, 1)
            parts.append(b_s)
        suff_draws = np.hstack(parts)

        rw_s = np.asarray(idata.posterior["sigma_rw"].values, dtype=np.float64).reshape(-1)
        off_s = np.asarray(idata.posterior["sigma_off"].values, dtype=np.float64).reshape(-1)
        sd_s = np.asarray(idata.posterior["sigma_d"].values, dtype=np.float64).reshape(-1)

        self.suff_draws_ = suff_draws
        self.sigma_rw_draws_ = rw_s
        self.sigma_off_draws_ = off_s
        self.sigma_d_draws_ = sd_s
        self.effective_sigma_rw_ = float(np.mean(rw_s))
        self.effective_sigma_off_ = float(np.mean(off_s))
        self.effective_sigma_d_ = float(np.mean(sd_s))
        self.suff_mean_ = suff_draws.mean(axis=0)
        self.suff_cov_ = np.cov(suff_draws, rowvar=False)
        if self.suff_cov_.ndim == 0:
            self.suff_cov_ = np.array([[float(self.suff_cov_)]], dtype=np.float64)
        self.suff_L_ = _safe_cholesky(self.suff_cov_)
        self.psi_hat_ = np.zeros(prob["P"], dtype=np.float64)
        self.psi_hat_[self.suff_indices_] = self.suff_mean_

        # Convergence diagnostics
        var_list = ["sigma_rw", "sigma_off", "sigma_d", "alpha_last", "delta"]
        if use_s1:
            var_list.append("beta_s1")
        n_div = 0
        if hasattr(idata, "sample_stats") and "diverging" in idata.sample_stats:
            n_div = int(np.asarray(idata.sample_stats["diverging"].values).sum())
        max_rhat = float("nan")
        max_rhat_var = ""
        min_ess = float("nan")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            summ = az.summary(idata, var_names=var_list)
            if "r_hat" in summ.columns:
                rh = pd.to_numeric(summ["r_hat"], errors="coerce").dropna()
                if len(rh) > 0:
                    max_rhat = float(rh.max())
                    max_rhat_var = str(rh.idxmax())
            if "ess_bulk" in summ.columns:
                eb = pd.to_numeric(summ["ess_bulk"], errors="coerce").dropna()
                if len(eb) > 0:
                    min_ess = float(eb.min())

        self.diagnostics_ = {
            "backend": "nutpie",
            "likelihood": self.likelihood,
            "chains": int(self.chains),
            "draws": int(self.draws),
            "tune": int(self.tune),
            "n_divergences": n_div,
            "max_r_hat": round(max_rhat, 4) if np.isfinite(max_rhat) else None,
            "max_r_hat_var": max_rhat_var,
            "min_ess_bulk": round(min_ess, 1) if np.isfinite(min_ess) else None,
            "sigma_rw_mean": float(np.mean(rw_s)),
            "sigma_rw_sd": float(np.std(rw_s)),
            "sigma_rw_hdi68": [float(v) for v in compute_hdi(rw_s, 0.6827)],
            "sigma_off_mean": float(np.mean(off_s)),
            "sigma_off_sd": float(np.std(off_s)),
            "sigma_off_hdi68": [float(v) for v in compute_hdi(off_s, 0.6827)],
            "sigma_d_mean": float(np.mean(sd_s)),
            "sigma_d_sd": float(np.std(sd_s)),
            "sigma_d_hdi68": [float(v) for v in compute_hdi(sd_s, 0.6827)],
            "beta_s1_mean": float(self.suff_mean_[-1]) if use_s1 else None,
            "beta_s1_sd": float(np.std(suff_draws[:, -1])) if use_s1 else None,
            "beta_s1_hdi68": [float(v) for v in compute_hdi(suff_draws[:, -1], 0.6827)] if use_s1 else None,
            "n_suff": int(len(self.suff_indices_)),
            "n_races": int(n_races),
        }

    def fit(
        self,
        train_df: pd.DataFrame,
        target_col: str = "race_position",
    ) -> "DynamicReversePLModel":
        """Fit Dynamic State-Space Reverse-PL (or Forward-PL) on ordered historical races."""
        prob = self._build_problem(train_df, target_col=target_col)
        if prob.get("empty", False):
            self._init_empty_fit()
            return self

        self.c_vocab_ = prob["c_vocab"]
        self.d_vocab_ = prob["d_vocab"]
        self.c_to_idx_ = prob["c_to_idx"]
        self.d_to_idx_ = prob["d_to_idx"]
        self.c_last_node_ = prob["c_last_node"]
        self.c_last_year_ = prob["c_last_year"]
        self.c_last_round_ = prob["c_last_round"]
        self.c_last_time_idx_ = prob["c_last_time_idx"]
        self.d_last_node_ = prob["d_last_node"]
        self.d_last_year_ = prob["d_last_year"]
        self.d_node_meta_ = prob["d_node_meta"]
        self.d_edges_ = prob["d_edges"]
        self.d_starts_by_year_ = prob["d_starts_by_year"]
        self.d_prior_starts_before_year_ = prob["d_prior_starts_before_year"]
        self.node_meta_ = prob["node_meta"]
        self.edges_ = prob["edges"]
        self.race_keys_ = prob["race_keys"]
        self.n_alpha_ = prob["n_alpha"]
        self.n_d_ = prob["n_d"]
        self.n_beta_ = prob["n_beta"]
        self.n_params_ = prob["P"]
        self.use_stage1_ = prob["use_s1"]
        self.n_train_races_ = prob["T"]
        self.min_year_ = int(prob["min_year"])
        self.reference_year_, self.reference_round_ = self.race_keys_[-1]

        suff_idx_list = [self.c_last_node_[c] for c in self.c_vocab_]
        suff_idx_list.extend(self.n_alpha_ + self.d_last_node_[d] for d in self.d_vocab_)
        if self.n_beta_ > 0:
            suff_idx_list.append(self.n_alpha_ + self.n_d_)
        self.suff_indices_ = np.asarray(suff_idx_list, dtype=np.int64)

        if self.backend == "laplace":
            self._fit_laplace(prob)
        else:
            self._fit_nutpie(prob)

        n_c = len(self.c_vocab_)
        n_d = len(self.d_vocab_)
        self.alpha_last_hat_ = {c: float(self.suff_mean_[i]) for i, c in enumerate(self.c_vocab_)}
        self.delta_hat_ = {d: float(self.suff_mean_[n_c + j]) for j, d in enumerate(self.d_vocab_)}
        if self.dynamic_driver_form and self.d_node_meta_:
            self.delta_season_hat_ = {
                (drv, yr): float(self.psi_hat_[self.n_alpha_ + idx])
                for idx, (drv, yr) in enumerate(self.d_node_meta_)
            }
        else:
            self.delta_season_hat_ = {}
        self.beta_s1_hat_ = float(self.suff_mean_[n_c + n_d]) if self.n_beta_ > 0 else 0.0
        self.fitted_ = True
        return self

    def _init_empty_fit(self) -> None:
        self.c_vocab_ = []
        self.d_vocab_ = []
        self.c_to_idx_ = {}
        self.d_to_idx_ = {}
        self.c_last_node_ = {}
        self.c_last_year_ = {}
        self.c_last_round_ = {}
        self.c_last_time_idx_ = {}
        self.d_last_node_ = {}
        self.d_last_year_ = {}
        self.d_node_meta_ = []
        self.d_edges_ = []
        self.d_starts_by_year_ = {}
        self.d_prior_starts_before_year_ = {}
        self.delta_season_hat_ = {}
        self.node_meta_ = []
        self.edges_ = []
        self.race_keys_ = []
        self.n_alpha_ = 0
        self.n_d_ = 0
        self.n_beta_ = 0
        self.n_params_ = 0
        self.n_train_races_ = 0
        self.min_year_ = None
        self.use_stage1_ = self.stage1_col is not None
        self.effective_sigma_rw_ = self.sigma_rw
        self.effective_sigma_off_ = self.sigma_off
        self.effective_sigma_d_ = self.sigma_d
        self.effective_sigma_d_off_ = self.sigma_d_off
        self.psi_hat_ = np.empty(0, dtype=np.float64)
        self.suff_indices_ = np.empty(0, dtype=np.int64)
        self.suff_mean_ = np.empty(0, dtype=np.float64)
        self.suff_cov_ = np.empty((0, 0), dtype=np.float64)
        self.suff_L_ = np.empty((0, 0), dtype=np.float64)
        self.suff_draws_ = None
        self.alpha_last_hat_ = {}
        self.delta_hat_ = {}
        self.beta_s1_hat_ = 0.0
        self.diagnostics_ = {"backend": self.backend, "likelihood": self.likelihood, "empty": True}
        self.fitted_ = True

    def _draw_suff_samples(self, n_sims: int, gen: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(suff_draws, sigma_rw_vec, sigma_off_vec, sigma_d_vec)`` of length ``n_sims``."""
        k_s = len(self.suff_indices_)
        if k_s == 0:
            return (
                np.zeros((n_sims, 0), dtype=np.float64),
                np.full(n_sims, self.effective_sigma_rw_, dtype=np.float64),
                np.full(n_sims, self.effective_sigma_off_, dtype=np.float64),
                np.full(n_sims, self.effective_sigma_d_, dtype=np.float64),
            )
        if self.suff_draws_ is not None and len(self.suff_draws_) > 0:
            pick = gen.integers(0, len(self.suff_draws_), size=n_sims)
            return (
                self.suff_draws_[pick],
                self.sigma_rw_draws_[pick] if self.sigma_rw_draws_ is not None else np.full(n_sims, self.effective_sigma_rw_),
                self.sigma_off_draws_[pick] if self.sigma_off_draws_ is not None else np.full(n_sims, self.effective_sigma_off_),
                self.sigma_d_draws_[pick] if self.sigma_d_draws_ is not None else np.full(n_sims, self.effective_sigma_d_),
            )
        z = gen.standard_normal((n_sims, k_s))
        draws = self.suff_mean_[None, :] + z @ self.suff_L_.T
        return (
            draws,
            np.full(n_sims, self.effective_sigma_rw_, dtype=np.float64),
            np.full(n_sims, self.effective_sigma_off_, dtype=np.float64),
            np.full(n_sims, self.effective_sigma_d_, dtype=np.float64),
        )

    def _draw_permutations(self, theta_draws: np.ndarray, gen: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        n_sims, n = theta_draws.shape
        u = gen.uniform(1e-12, 1.0 - 1e-12, size=(n_sims, n))
        if self.likelihood == "reverse_pl":
            # Survival T_i = Exp(rate = exp(-theta_i)) -> log(T_i) = theta_i + log(-log(u))
            scores = theta_draws + np.log(-np.log(u))
        else:
            # Forward-PL Gumbel-max -> theta_i - log(-log(u))
            scores = theta_draws - np.log(-np.log(u))
        sim_orders = np.argsort(-scores, axis=1).astype(np.int16)
        sim_ranks = np.empty((n_sims, n), dtype=np.int16)
        pos_grid = np.broadcast_to(np.arange(1, n + 1, dtype=np.int16)[None, :], (n_sims, n))
        np.put_along_axis(sim_ranks, sim_orders, pos_grid, axis=1)
        return sim_orders, sim_ranks

    def simulate_next_race(
        self,
        entry_df: pd.DataFrame,
        *,
        target_year: int | None = None,
        target_round: int | None = None,
        n_sims: int | None = None,
        rng: np.random.Generator | int | None = None,
    ) -> AttritionRaceForecast:
        """Draw posterior state, propagate ONE exact state-space step forward, and simulate permutations."""
        if not self.fitted_:
            raise RuntimeError("DynamicReversePLModel must be fitted before simulate_next_race().")
        if len(entry_df) == 0:
            raise ValueError("entry_df must contain at least 1 driver.")

        M = int(self.predict_n_sims if n_sims is None else n_sims)
        if rng is None:
            gen = np.random.default_rng(self.random_state)
        elif isinstance(rng, (int, np.integer)):
            gen = np.random.default_rng(int(rng))
        else:
            gen = rng

        drivers = entry_df["Driver"].fillna("UNK").astype(str).tolist()
        raw_teams = entry_df["Team"].tolist() if "Team" in entry_df.columns else [""] * len(entry_df)
        team_labels = ["" if pd.isna(t) else str(t) for t in raw_teams]
        lineages = _resolve_lineage_list(entry_df)
        if target_year is None:
            if "year" in entry_df.columns:
                target_year = int(pd.to_numeric(entry_df["year"], errors="coerce").dropna().iloc[0])
            else:
                target_year = self.reference_year_
        if target_round is None:
            if "round_num" in entry_df.columns or "round_number" in entry_df.columns:
                target_round = int(ensure_round_num_column(entry_df).iloc[0])
            else:
                target_round = self.reference_round_ + 1 if target_year == self.reference_year_ else 1

        if self.use_stage1_ and self.stage1_col is not None and self.stage1_col in entry_df.columns:
            s1_vals = pd.to_numeric(entry_df[self.stage1_col], errors="coerce").to_numpy(dtype=np.float64)
            s1_vals = np.where(np.isfinite(s1_vals), s1_vals, 0.0)
        else:
            s1_vals = np.zeros(len(drivers), dtype=np.float64)

        n = len(drivers)
        n_c = len(self.c_vocab_)
        n_d = len(self.d_vocab_)
        suff_draws, rw_vec, off_vec, sd_vec = self._draw_suff_samples(M, gen)

        theta_draws = np.zeros((M, n), dtype=np.float64)
        theta_hat = np.zeros(n, dtype=np.float64)

        # Shared constructor-level state propagation draws across teammates
        uniq_lins = sorted(set(lineages))
        lin_to_cols: dict[str, list[int]] = {lin: [] for lin in uniq_lins}
        for i, lin in enumerate(lineages):
            lin_to_cols[lin].append(i)

        for lin in uniq_lins:
            cols = lin_to_cols[lin]
            rho, sig_pt, known = self._step_params(
                lin,
                target_year,
                target_round,
                sigma_rw=self.effective_sigma_rw_,
                sigma_off=self.effective_sigma_off_,
            )
            if known:
                c_idx = self.c_to_idx_[lin]
                if target_year > self.c_last_year_[lin] and not self._crosses_reg_break(self.c_last_year_[lin], target_year):
                    sig_draw = off_vec
                elif target_year > self.c_last_year_[lin]:
                    sig_draw = np.full(M, sig_pt, dtype=np.float64)
                else:
                    gap = max(1, int(target_round) - self.c_last_round_[lin]) if target_year == self.c_last_year_[lin] else 1
                    scale = np.sqrt((1.0 - self.rho_in ** (2 * gap)) / (1.0 - self.rho_in**2)) if gap > 1 else 1.0
                    sig_draw = rw_vec * scale
                alpha_next = rho * suff_draws[:, c_idx] + sig_draw * gen.standard_normal(M)
                theta_hat[cols] += rho * float(self.suff_mean_[c_idx])
            else:
                mu_u, sig_u = self._unseen_constructor_prior(target_year)
                alpha_next = mu_u + sig_u * gen.standard_normal(M)
                theta_hat[cols] += mu_u
            theta_draws[:, cols] += alpha_next[:, None]

        # Driver skill draws (shared across identical driver entries if any; exact AR(1) step across seasons)
        drv_to_cols: dict[str, list[int]] = {}
        for i, drv in enumerate(drivers):
            drv_to_cols.setdefault(drv, []).append(i)
        for drv, cols in drv_to_cols.items():
            rho_d, sig_d, known_d = self._driver_step_params(drv, target_year)
            if known_d:
                d_idx = n_c + self.d_to_idx_[drv]
                if sig_d > 0.0:
                    d_draw = rho_d * suff_draws[:, d_idx] + sig_d * gen.standard_normal(M)
                else:
                    d_draw = rho_d * suff_draws[:, d_idx]
                theta_draws[:, cols] += d_draw[:, None]
                theta_hat[cols] += rho_d * float(self.suff_mean_[d_idx])
            else:
                theta_draws[:, cols] += (sd_vec * gen.standard_normal(M))[:, None]

        # Stage-1 covariate term
        if self.n_beta_ > 0:
            b_idx = n_c + n_d
            beta_draws = suff_draws[:, b_idx]
            theta_draws += beta_draws[:, None] * s1_vals[None, :]
            theta_hat += float(self.suff_mean_[b_idx]) * s1_vals

        theta_se = theta_draws.std(axis=0, ddof=0)
        sim_orders, sim_ranks = self._draw_permutations(theta_draws, gen)

        k3 = min(3, n)
        k10 = min(10, n)
        k15 = min(15, n)
        rank_hdi_low, rank_hdi_high = compute_hdi(sim_ranks, cred_mass=0.6827)
        rank_hdi90_low, rank_hdi90_high = compute_hdi(sim_ranks, cred_mass=0.90)
        pcts = np.percentile(sim_ranks, [10, 25, 50, 75, 90], axis=0)

        driver_probs = pd.DataFrame(
            {
                "Driver": drivers,
                "Team": team_labels,
                "constructor_lineage_id": lineages,
                "theta_hat": theta_hat,
                "theta_se": theta_se,
                "p_win": (sim_ranks == 1).mean(axis=0),
                "p_top3": (sim_ranks <= k3).mean(axis=0),
                "p_top10": (sim_ranks <= k10).mean(axis=0),
                "p_top15": (sim_ranks <= k15).mean(axis=0),
                "expected_rank": sim_ranks.mean(axis=0),
                "rank_hdi_low": rank_hdi_low,
                "rank_hdi_high": rank_hdi_high,
                "rank_hdi90_low": rank_hdi90_low,
                "rank_hdi90_high": rank_hdi90_high,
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
            target_year=int(target_year),
            n_sims=M,
        )

    def simulate_championship_dynamic(
        self,
        season_df: pd.DataFrame,
        upto_round: int,
        *,
        n_sims: int = 2000,
        sigma_team_wk: float = 0.0,
        sigma_drv_wk: float = 0.0,
        rng: np.random.Generator | int | None = None,
    ) -> ChampionshipForecast:
        """Propagate the exact learned state-space random walk forward across remaining WDC & WCC rounds."""
        if not self.fitted_:
            raise RuntimeError("DynamicReversePLModel must be fitted before simulate_championship_dynamic().")

        M = int(n_sims)
        if rng is None:
            gen = np.random.default_rng(self.random_state)
        elif isinstance(rng, (int, np.integer)):
            gen = np.random.default_rng(int(rng))
        else:
            gen = rng

        ledger = build_ytd_ledger(season_df, upto_round=int(upto_round))
        remaining_schedule = _extract_remaining_schedule(season_df, upto_round=int(upto_round))
        target_year = ledger.year

        all_drivers = ledger.drivers
        all_constructors = ledger.constructors
        D_all = len(all_drivers)
        C_all = len(all_constructors)
        max_pos = ledger.max_pos

        drv_to_all_idx = {d: i for i, d in enumerate(all_drivers)}
        con_to_idx = {c: i for i, c in enumerate(all_constructors)}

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
        ytd_wdc_pos = (
            np.stack([ledger.wdc_pos_counts[d] for d in all_drivers], axis=0)
            if D_all > 0
            else np.zeros((0, max_pos), dtype=np.int32)
        )
        ytd_wcc_pos = (
            np.stack([ledger.wcc_pos_counts[c] for c in all_constructors], axis=0)
            if C_all > 0
            else np.zeros((0, max_pos), dtype=np.int32)
        )

        fut_wdc_pts = np.zeros((M, N_sim), dtype=np.float64)
        fut_wdc_pos = np.zeros((M, N_sim, max_pos), dtype=np.int32)

        if len(remaining_schedule) > 0 and N_sim > 0:
            n_c_fit = len(self.c_vocab_)
            suff_draws, rw_vec, off_vec, sd_vec = self._draw_suff_samples(M, gen)

            # Initialize constructor state matrix at last observed state before first remaining round
            alpha_curr = np.zeros((M, C_all), dtype=np.float64)
            c_prev_year = np.full(C_all, -1, dtype=int)
            c_prev_round = np.full(C_all, -1, dtype=int)
            c_known = np.zeros(C_all, dtype=bool)
            for c_i, lin in enumerate(all_constructors):
                if lin in self.c_to_idx_:
                    alpha_curr[:, c_i] = suff_draws[:, self.c_to_idx_[lin]]
                    c_prev_year[c_i] = self.c_last_year_[lin]
                    c_prev_round[c_i] = self.c_last_round_[lin]
                    c_known[c_i] = True

            # Driver skill draws (time-invariant within season; exact AR(1) step across seasons)
            delta_sim = np.zeros((M, N_sim), dtype=np.float64)
            for d_i, drv in enumerate(sim_drivers):
                rho_d, sig_d, known_d = self._driver_step_params(drv, target_year)
                if known_d:
                    d_base = suff_draws[:, n_c_fit + self.d_to_idx_[drv]]
                    if sig_d > 0.0:
                        delta_sim[:, d_i] = rho_d * d_base + sig_d * gen.standard_normal(M)
                    else:
                        delta_sim[:, d_i] = rho_d * d_base
                else:
                    delta_sim[:, d_i] = sd_vec * gen.standard_normal(M)

            fl_active = has_fastest_lap_point(target_year)
            k_m = min(10, N_sim)
            k_s = min(8, N_sim)
            main_pts_vec = np.array(FIA_MAIN_POINTS[:k_m], dtype=np.float64)[None, :]
            sprint_pts_vec = np.array(FIA_SPRINT_POINTS[:k_s], dtype=np.float64)[None, :]
            sim_idx = np.arange(M, dtype=np.int64)[:, None]
            sim_1d = np.arange(M, dtype=np.int64)
            pos_idx = np.arange(N_sim, dtype=np.int64)[None, :]

            for r_num, wk_fmt in remaining_schedule:
                # Exact state-space transition for each constructor
                for c_i in range(C_all):
                    if not c_known[c_i]:
                        mu_u, sig_u = self._unseen_constructor_prior(target_year)
                        alpha_curr[:, c_i] = mu_u + sig_u * gen.standard_normal(M)
                        c_known[c_i] = True
                        c_prev_year[c_i] = target_year
                        c_prev_round[c_i] = int(r_num)
                    elif target_year > int(c_prev_year[c_i]):
                        if self._crosses_reg_break(int(c_prev_year[c_i]), target_year):
                            alpha_curr[:, c_i] = (
                                self.rho_reg * alpha_curr[:, c_i] + self.sigma_reg * gen.standard_normal(M)
                            )
                        else:
                            alpha_curr[:, c_i] = (
                                self.rho_off * alpha_curr[:, c_i] + off_vec * gen.standard_normal(M)
                            )
                        c_prev_year[c_i] = target_year
                        c_prev_round[c_i] = int(r_num)
                    else:
                        gap = max(1, int(r_num) - int(c_prev_round[c_i]))
                        rho_g = self.rho_in**gap
                        scale = (
                            np.sqrt((1.0 - self.rho_in ** (2 * gap)) / (1.0 - self.rho_in**2))
                            if gap > 1
                            else 1.0
                        )
                        alpha_curr[:, c_i] = (
                            rho_g * alpha_curr[:, c_i] + (rw_vec * scale) * gen.standard_normal(M)
                        )
                        c_prev_round[c_i] = int(r_num)

                theta_wk = alpha_curr[:, sim_c_idx] + delta_sim
                if sigma_team_wk > 0.0:
                    theta_wk = theta_wk + gen.normal(0.0, sigma_team_wk, size=(M, C_all))[:, sim_c_idx]
                if sigma_drv_wk > 0.0:
                    theta_wk = theta_wk + gen.normal(0.0, sigma_drv_wk, size=(M, N_sim))

                if wk_fmt == "sprint":
                    order_s, _ = self._draw_permutations(theta_wk, gen)
                    fut_wdc_pts[sim_idx, order_s[:, :k_s]] += sprint_pts_vec

                order_r, _ = self._draw_permutations(theta_wk, gen)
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
            correlated=True,
            wdc_table=wdc_table,
            wcc_table=wcc_table,
            ledger=ledger,
        )


def _safe_cholesky(mat: np.ndarray) -> np.ndarray:
    m = mat.shape[0]
    if m == 0:
        return np.empty((0, 0), dtype=np.float64)
    jitter = 0.0
    for _ in range(7):
        try:
            use = mat if jitter == 0.0 else mat + jitter * np.eye(m, dtype=np.float64)
            return np.linalg.cholesky(use)
        except np.linalg.LinAlgError:
            jitter = 1e-8 if jitter == 0.0 else jitter * 10.0
    eigvals, eigvecs = np.linalg.eigh(mat)
    eigvals = np.maximum(eigvals, 1e-8)
    return eigvecs @ np.diag(np.sqrt(eigvals))
