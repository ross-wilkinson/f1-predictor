"""Bayesian Hierarchical GAMM & Horseshoe-Spline Reverse Plackett-Luce Models.

Implements two domain-matched PyMC + ``nutpie`` models grounded in ``docs/DOMAIN_PRIORS.md``:

1. ``BayesianQualiGAMM`` (Qualifying):
   Heavy-tailed Student-t hierarchical generalized additive mixed model on
   ``quali_time_delta`` (clipped to ``[-3.5, 3.5]``) with non-centered nested
   random effects (constructor lineage, lineage x season, driver), orthogonalized
   cubic B-spline bases built via ``scipy.interpolate.BSpline.design_matrix``,
   and a Regularized (Finnish) Horseshoe prior (Piironen & Vehtari 2017) across
   all linear and spline basis weights.

2. ``HorseshoeSplineAttritionModel`` (Race / Post-Quali Race / WDC / WCC):
   Embeds orthogonalized cubic B-spline nonlinearities and a Regularized
   Horseshoe prior directly inside the exact Graves (2003) / Henderson & Kirrane
   (2018) Reverse Plackett-Luce ("Attrition", ``a.tw``) log-likelihood with
   geometric day-decay power priors (``xi = 0.9970/day``) and regulation-break
   discounting (``0.20`` across 2026).

Windows backend note:
    ``PYTENSOR_FLAGS="cxx="`` is enforced before importing ``pymc`` / ``pytensor``,
    and sampling always uses ``nuts_sampler="nutpie"`` (prebuilt Rust/Numba wheel).
"""

from __future__ import annotations

import os

# Must be set BEFORE importing pymc / pytensor on Windows without g++.
os.environ["PYTENSOR_FLAGS"] = "cxx="

import warnings
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy.interpolate import BSpline
from scipy.special import gammaln

from f1_predictor.config import (
    BASE_QUALI_FEATURES,
    BASE_RACE_FEATURES,
    HIERARCHICAL_QUALI_PRIOR_FEATURES,
    HIERARCHICAL_RACE_PRIOR_FEATURES,
    POST_QUALI_RACE_FEATURES,
    REGULATION_BREAK_YEARS,
    TRACK_LAYOUT_FEATURES,
)
from f1_predictor.features.hierarchical import (
    apply_teammate_practice_imputation,
    ensure_round_num_column,
)
from f1_predictor.models.attrition import (
    AttritionRaceForecast,
    compute_hdi,
    resolve_lineage_safe,
    resolve_race_timestamps,
)

# Default spline feature sets grounded in DOMAIN_PRIORS.md curvature hypotheses.
DEFAULT_QUALI_SPLINE_FEATURES: tuple[str, ...] = (
    "quali_pace_delta",
    "s1_delta",
    "s2_delta",
    "s3_delta",
    "long_run_pace_delta",
    "quali_hierarchical_prior_score",
)

DEFAULT_RACE_SPLINE_FEATURES: tuple[str, ...] = (
    "long_run_pace_delta",
    "tire_deg_slope_delta",
    "race_hierarchical_prior_score",
)

DEFAULT_POST_QUALI_SPLINE_FEATURES: tuple[str, ...] = (
    "grid_position",
    "quali_time_delta",
    "long_run_pace_delta",
    "tire_deg_slope_delta",
    "race_hierarchical_prior_score",
)

TargetKindRace = Literal["race", "race_post_quali"]


def _resolve_grid_and_clip_features(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    fit_mode: bool,
    has_grid_in_train: bool,
    quali_delta_clip: float = 3.5,
) -> tuple[pd.DataFrame, bool]:
    """Apply teammate practice imputation, grid fallback, and extreme quali-delta clipping."""
    work = apply_teammate_practice_imputation(df, list(feature_cols)).copy()
    has_grid = has_grid_in_train
    if "grid_position" in feature_cols:
        col_has_grid = (
            "grid_position" in work.columns
            and pd.to_numeric(work["grid_position"], errors="coerce").notna().any()
        )
        if fit_mode:
            has_grid = bool(col_has_grid)
        if col_has_grid:
            g = pd.to_numeric(work["grid_position"], errors="coerce")
            if "quali_position" in work.columns:
                work["grid_position"] = g.combine_first(
                    pd.to_numeric(work["quali_position"], errors="coerce")
                )
            else:
                work["grid_position"] = g
        elif not fit_mode and has_grid and "quali_position" in work.columns:
            work["grid_position"] = pd.to_numeric(work["quali_position"], errors="coerce")

    if "quali_time_delta" in work.columns and "quali_time_delta" in feature_cols:
        work["quali_time_delta"] = np.clip(
            pd.to_numeric(work["quali_time_delta"], errors="coerce"),
            -quali_delta_clip,
            quali_delta_clip,
        )
    return work, has_grid


@dataclass
class _SplineFeatureSpec:
    col: str
    median: float
    mean: float
    std: float
    use_spline: bool
    lo: float = 0.0
    hi: float = 1.0
    knots: np.ndarray | None = None
    proj_weights: np.ndarray | None = None  # (2, B) mapping [1, x_lin_clipped] -> B_raw
    v_keep: np.ndarray | None = None  # (B, n_nl) right singular vectors
    nl_stds: np.ndarray | None = None  # (n_nl,)
    out_names: tuple[str, ...] = ()


class OrthogonalBSplineBasis:
    """Train-fitted orthogonalized cubic B-spline + standardized linear design matrix.

    For each feature in ``spline_features`` with sufficient distinct support:
      - Outputs 1 standardized linear term ``{col}__lin`` (extrapolates linearly, clipped at ``±clip_z``)
      - Outputs up to ``spline_df - 1`` smooth nonlinear residual columns ``{col}__sp1..k``
        built via ``scipy.interpolate.BSpline.design_matrix`` (degree 3) orthogonalized against
        ``[1, x_lin]`` on the training set and scaled to unit variance. Out-of-range test inputs
        are clamped to ``[lo, hi]`` on the nonlinear residual so extrapolation stays linear.
    For remaining linear features, outputs standardized ``{col}``.
    """

    def __init__(
        self,
        spline_features: Sequence[str],
        linear_features: Sequence[str],
        *,
        spline_df: int = 4,
        clip_z: float = 5.0,
        quali_delta_clip: float = 3.5,
    ) -> None:
        self.spline_features = list(dict.fromkeys(spline_features))
        spline_set = set(self.spline_features)
        self.linear_features = [c for c in dict.fromkeys(linear_features) if c not in spline_set]
        self.all_input_cols = self.spline_features + self.linear_features
        self.spline_df = max(2, int(spline_df))
        self.clip_z = float(clip_z)
        self.quali_delta_clip = float(quali_delta_clip)

        self.specs_: list[_SplineFeatureSpec] = []
        self.col_names_: list[str] = []
        self.col_groups_: list[str] = []
        self.is_nonlinear_: np.ndarray = np.empty(0, dtype=bool)
        self._has_grid_in_train: bool = False

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        work, self._has_grid_in_train = _resolve_grid_and_clip_features(
            df,
            self.all_input_cols,
            fit_mode=True,
            has_grid_in_train=False,
            quali_delta_clip=self.quali_delta_clip,
        )
        spline_set = set(self.spline_features)
        self.specs_ = []
        self.col_names_ = []
        self.col_groups_ = []
        nl_flags: list[bool] = []
        blocks: list[np.ndarray] = []

        n_rows = len(work)
        for col in self.all_input_cols:
            if col not in work.columns:
                continue
            raw = pd.to_numeric(work[col], errors="coerce").to_numpy(dtype=np.float64)
            finite = np.isfinite(raw)
            if not finite.any():
                continue
            med = float(np.nanmedian(raw))
            imp = np.where(finite, raw, med)
            std = float(np.std(imp))
            if not np.isfinite(std) or std <= 1e-10:
                continue
            mean = float(np.mean(imp))
            x_lin = np.clip((imp - mean) / std, -self.clip_z, self.clip_z)

            want_spline = col in spline_set
            spec = _SplineFeatureSpec(col=col, median=med, mean=mean, std=std, use_spline=False)

            if want_spline:
                lo = float(np.percentile(imp, 1.0))
                hi = float(np.percentile(imp, 99.0))
                if hi <= lo + 1e-8:
                    lo = float(np.min(imp))
                    hi = float(np.max(imp))
                x_c = np.clip(imp, lo, hi)
                n_unique = len(np.unique(np.round(x_c, 8)))
                n_interior = max(1, self.spline_df - 2)
                if hi > lo + 1e-8 and n_unique >= self.spline_df + 2:
                    q_probs = np.linspace(0.0, 100.0, n_interior + 2)[1:-1]
                    interior = np.unique(np.percentile(x_c, q_probs))
                    interior = interior[(interior > lo + 1e-8) & (interior < hi - 1e-8)]
                    if len(interior) >= 1:
                        knots = np.concatenate(
                            [np.repeat(lo, 4), interior, np.repeat(hi, 4)]
                        ).astype(np.float64)
                        B_raw = BSpline.design_matrix(x_c, knots, 3).toarray()
                        x_lin_c = (x_c - mean) / std
                        design_lin = np.column_stack([np.ones(n_rows, dtype=np.float64), x_lin_c])
                        proj_w, _, _, _ = np.linalg.lstsq(design_lin, B_raw, rcond=None)
                        B_res = B_raw - design_lin @ proj_w
                        _, svals, vt = np.linalg.svd(B_res, full_matrices=False)
                        n_nl_max = max(1, self.spline_df - 1)
                        if len(svals) > 0 and svals[0] > 1e-6:
                            keep = (svals > 1e-4 * svals[0])
                            n_keep = int(min(n_nl_max, np.sum(keep)))
                            if n_keep >= 1:
                                v_keep = vt[:n_keep].T  # (B, n_keep)
                                Z_nl_raw = B_res @ v_keep
                                nl_stds = np.std(Z_nl_raw, axis=0)
                                good_nl = nl_stds > 1e-6
                                if np.any(good_nl):
                                    v_keep = v_keep[:, good_nl]
                                    nl_stds = nl_stds[good_nl]
                                    Z_nl = np.clip(
                                        (B_res @ v_keep) / nl_stds[None, :],
                                        -self.clip_z,
                                        self.clip_z,
                                    )
                                    names = (f"{col}__lin",) + tuple(
                                        f"{col}__sp{j + 1}" for j in range(Z_nl.shape[1])
                                    )
                                    spec = _SplineFeatureSpec(
                                        col=col,
                                        median=med,
                                        mean=mean,
                                        std=std,
                                        use_spline=True,
                                        lo=lo,
                                        hi=hi,
                                        knots=knots,
                                        proj_weights=proj_w,
                                        v_keep=v_keep,
                                        nl_stds=nl_stds,
                                        out_names=names,
                                    )
                                    blocks.append(np.column_stack([x_lin, Z_nl]))
                                    self.col_names_.extend(names)
                                    self.col_groups_.extend([col] * len(names))
                                    nl_flags.append(False)
                                    nl_flags.extend([True] * Z_nl.shape[1])
                                    self.specs_.append(spec)
                                    continue

            spec.out_names = (col,)
            blocks.append(x_lin[:, None])
            self.col_names_.append(col)
            self.col_groups_.append(col)
            nl_flags.append(False)
            self.specs_.append(spec)

        self.is_nonlinear_ = np.asarray(nl_flags, dtype=bool)
        if not blocks:
            return np.zeros((n_rows, 0), dtype=np.float64)
        return np.hstack(blocks).astype(np.float64)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        n_rows = len(df)
        if not self.specs_ or n_rows == 0:
            return np.zeros((n_rows, len(self.col_names_)), dtype=np.float64)

        work, _ = _resolve_grid_and_clip_features(
            df,
            self.all_input_cols,
            fit_mode=False,
            has_grid_in_train=self._has_grid_in_train,
            quali_delta_clip=self.quali_delta_clip,
        )
        blocks: list[np.ndarray] = []
        for spec in self.specs_:
            if spec.col in work.columns:
                raw = pd.to_numeric(work[spec.col], errors="coerce").to_numpy(dtype=np.float64)
            else:
                raw = np.full(n_rows, np.nan, dtype=np.float64)
            imp = np.where(np.isfinite(raw), raw, spec.median)
            x_lin = np.clip((imp - spec.mean) / spec.std, -self.clip_z, self.clip_z)

            if spec.use_spline and spec.knots is not None and spec.proj_weights is not None:
                assert spec.v_keep is not None and spec.nl_stds is not None
                x_c = np.clip(imp, spec.lo, spec.hi)
                B_new = BSpline.design_matrix(x_c, spec.knots, 3).toarray()
                x_lin_c = (x_c - spec.mean) / spec.std
                design_lin = np.column_stack([np.ones(n_rows, dtype=np.float64), x_lin_c])
                B_res = B_new - design_lin @ spec.proj_weights
                Z_nl = np.clip((B_res @ spec.v_keep) / spec.nl_stds[None, :], -self.clip_z, self.clip_z)
                blocks.append(np.column_stack([x_lin, Z_nl]))
            else:
                blocks.append(x_lin[:, None])

        return np.hstack(blocks).astype(np.float64)


@dataclass
class _InteractionSpec:
    feat_a: str
    feat_b: str
    name: str
    proj_weights: np.ndarray  # (3,) OLS weights for [1, z_a, z_b] -> z_a * z_b
    r_mean: float
    r_std: float


class OrthogonalInteractionBasis:
    """Train-fitted residualized pairwise interaction basis orthogonal to main effects.

    For each candidate pair ``(a, b)`` (skipping self-pairs and duplicate unordered pairs):
      1. Imputes missing values with frozen ``imputer_medians`` (after optional teammate
         practice borrowing / grid fallback / quali-delta clipping).
      2. Standardizes ``z_a = clip((a - mean_a) / std_a, -clip_z, clip_z)`` and similarly ``z_b``.
      3. Forms ``prod = z_a * z_b`` and fits OLS ``prod ~ 1 + z_a + z_b`` strictly on ``train_df``.
      4. Residualizes ``r = prod - pred`` and stores ``r_mean, r_std`` (guarded by ``r_std > 1e-6``)
         so ``transform(df)`` applies the exact frozen train-only orthogonalization to ``test_df``.
    """

    def __init__(
        self,
        *,
        clip_z: float = 5.0,
        quali_delta_clip: float = 3.5,
        apply_preprocess: bool = True,
    ) -> None:
        self.clip_z = float(clip_z)
        self.quali_delta_clip = float(quali_delta_clip)
        self.apply_preprocess = bool(apply_preprocess)

        self.pairs_: list[tuple[str, str]] = []
        self.col_names_: list[str] = []
        self.specs_: list[_InteractionSpec] = []
        self.imputer_medians_: dict[str, float] = {}
        self.col_means_: dict[str, float] = {}
        self.col_stds_: dict[str, float] = {}
        self._all_input_cols: list[str] = []
        self._has_grid_in_train: bool = False
        self.fitted_: bool = False

    def _standardize_col(self, work: pd.DataFrame, col: str, n_rows: int) -> np.ndarray | None:
        std = self.col_stds_.get(col, float("nan"))
        if not np.isfinite(std) or std <= 1e-10:
            return None
        med = self.imputer_medians_.get(col, 0.0)
        mean = self.col_means_.get(col, 0.0)
        if col in work.columns:
            raw = pd.to_numeric(work[col], errors="coerce").to_numpy(dtype=np.float64)
        else:
            raw = np.full(n_rows, np.nan, dtype=np.float64)
        imp = np.where(np.isfinite(raw), raw, med)
        return np.clip((imp - mean) / std, -self.clip_z, self.clip_z)

    def fit(
        self,
        train_df: pd.DataFrame,
        pairs: Sequence[tuple[str, str]],
        imputer_medians: Mapping[str, float] | pd.Series,
        col_means: Mapping[str, float] | pd.Series,
        col_stds: Mapping[str, float] | pd.Series,
        *,
        has_grid_in_train: bool | None = None,
    ) -> "OrthogonalInteractionBasis":
        self.imputer_medians_ = {str(k): float(v) for k, v in dict(imputer_medians).items()}
        self.col_means_ = {str(k): float(v) for k, v in dict(col_means).items()}
        self.col_stds_ = {str(k): float(v) for k, v in dict(col_stds).items()}

        dedup_pairs: list[tuple[str, str]] = []
        seen_unordered: set[tuple[str, str]] = set()
        needed_cols: list[str] = []
        for raw_a, raw_b in pairs:
            a, b = str(raw_a), str(raw_b)
            if a == b:
                continue
            key = (a, b) if a <= b else (b, a)
            if key in seen_unordered:
                continue
            seen_unordered.add(key)
            dedup_pairs.append((a, b))
            if a not in needed_cols:
                needed_cols.append(a)
            if b not in needed_cols:
                needed_cols.append(b)
        self._all_input_cols = needed_cols

        n_rows = len(train_df)
        if self.apply_preprocess and needed_cols:
            fit_mode = has_grid_in_train is None
            work, self._has_grid_in_train = _resolve_grid_and_clip_features(
                train_df,
                needed_cols,
                fit_mode=fit_mode,
                has_grid_in_train=bool(has_grid_in_train) if has_grid_in_train is not None else False,
                quali_delta_clip=self.quali_delta_clip,
            )
        else:
            work = train_df
            self._has_grid_in_train = bool(has_grid_in_train) if has_grid_in_train is not None else False

        self.pairs_ = []
        self.col_names_ = []
        self.specs_ = []

        if n_rows < 5 or not dedup_pairs:
            self.fitted_ = True
            return self

        ones = np.ones(n_rows, dtype=np.float64)
        for a, b in dedup_pairs:
            if a not in work.columns or b not in work.columns:
                continue
            z_a = self._standardize_col(work, a, n_rows)
            z_b = self._standardize_col(work, b, n_rows)
            if z_a is None or z_b is None:
                continue
            if float(np.std(z_a)) <= 1e-10 or float(np.std(z_b)) <= 1e-10:
                continue

            prod = z_a * z_b
            design = np.column_stack([ones, z_a, z_b])
            proj_w, _, _, _ = np.linalg.lstsq(design, prod, rcond=None)
            resid = prod - design @ proj_w
            r_mean = float(np.mean(resid))
            r_std = float(np.std(resid))
            if not np.isfinite(r_std) or r_std <= 1e-6:
                continue

            col_name = f"{a}__x__{b}"
            self.pairs_.append((a, b))
            self.col_names_.append(col_name)
            self.specs_.append(
                _InteractionSpec(
                    feat_a=a,
                    feat_b=b,
                    name=col_name,
                    proj_weights=proj_w.astype(np.float64),
                    r_mean=r_mean,
                    r_std=r_std,
                )
            )

        self.fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("OrthogonalInteractionBasis must be fitted before transform().")
        n_rows = len(df)
        if not self.specs_ or n_rows == 0:
            return np.zeros((n_rows, len(self.specs_)), dtype=np.float64)

        if self.apply_preprocess and self._all_input_cols:
            work, _ = _resolve_grid_and_clip_features(
                df,
                self._all_input_cols,
                fit_mode=False,
                has_grid_in_train=self._has_grid_in_train,
                quali_delta_clip=self.quali_delta_clip,
            )
        else:
            work = df

        cols_out: list[np.ndarray] = []
        for spec in self.specs_:
            z_a = self._standardize_col(work, spec.feat_a, n_rows)
            z_b = self._standardize_col(work, spec.feat_b, n_rows)
            if z_a is None or z_b is None:
                cols_out.append(np.zeros(n_rows, dtype=np.float64))
                continue
            prod = z_a * z_b
            pred = spec.proj_weights[0] + spec.proj_weights[1] * z_a + spec.proj_weights[2] * z_b
            resid = prod - pred
            z_int = np.clip((resid - spec.r_mean) / spec.r_std, -self.clip_z, self.clip_z)
            cols_out.append(z_int)

        return np.column_stack(cols_out).astype(np.float64)

    def fit_transform(
        self,
        train_df: pd.DataFrame,
        pairs: Sequence[tuple[str, str]],
        imputer_medians: Mapping[str, float] | pd.Series,
        col_means: Mapping[str, float] | pd.Series,
        col_stds: Mapping[str, float] | pd.Series,
        *,
        has_grid_in_train: bool | None = None,
    ) -> np.ndarray:
        self.fit(
            train_df,
            pairs,
            imputer_medians,
            col_means,
            col_stds,
            has_grid_in_train=has_grid_in_train,
        )
        return self.transform(train_df)


def _extract_basis_stats(
    basis: OrthogonalBSplineBasis,
    work_df: pd.DataFrame,
    pairs: Sequence[tuple[str, str]],
    *,
    quali_delta_clip: float,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Reuse train-only medians/means/stds from ``basis`` (computing any missing pair col on train)."""
    medians = {spec.col: spec.median for spec in basis.specs_}
    means = {spec.col: spec.mean for spec in basis.specs_}
    stds = {spec.col: spec.std for spec in basis.specs_}

    extra_cols: list[str] = []
    for a, b in pairs:
        if a not in medians and a not in extra_cols:
            extra_cols.append(a)
        if b not in medians and b not in extra_cols:
            extra_cols.append(b)
    if extra_cols:
        extra_work, _ = _resolve_grid_and_clip_features(
            work_df,
            extra_cols,
            fit_mode=False,
            has_grid_in_train=basis._has_grid_in_train,
            quali_delta_clip=quali_delta_clip,
        )
        for col in extra_cols:
            if col not in extra_work.columns:
                continue
            raw = pd.to_numeric(extra_work[col], errors="coerce").to_numpy(dtype=np.float64)
            finite = np.isfinite(raw)
            if not finite.any():
                continue
            med = float(np.nanmedian(raw))
            imp = np.where(finite, raw, med)
            std = float(np.std(imp))
            if not np.isfinite(std) or std <= 1e-10:
                continue
            medians[col] = med
            means[col] = float(np.mean(imp))
            stds[col] = std
    return medians, means, stds


def _add_regularized_horseshoe(
    *,
    p: int,
    n_eff: float,
    sigma_scale: Any,
    effective_p0: float = 5.0,
    slab_df: float = 4.0,
    slab_scale: float = 1.0,
    name_suffix: str = "",
) -> Any:
    """Add a non-centered Regularized (Finnish) Horseshoe prior (Piironen & Vehtari 2017).

    Uses the exact scale-mixture representation of ``HalfStudentT(nu=1, sigma=1)``:
    ``h = a * sqrt(b)`` with ``a ~ HalfNormal(1)`` and ``b ~ InverseGamma(0.5, 0.5)``,
    avoiding heavy-tail Cauchy funnel divergences in NUTS.
    """
    sfx = str(name_suffix)
    if p == 0:
        return pt.zeros((0,), dtype="float64")
    if p == 1 and not sfx:
        beta = pm.Normal(f"beta{sfx}", mu=0.0, sigma=slab_scale, shape=1)
        pm.Deterministic(f"tau{sfx}", pt.as_tensor_variable(slab_scale, dtype="float64"))
        pm.Deterministic(f"kappa{sfx}", pt.zeros((1,), dtype="float64"))
        return beta

    if float(p) <= float(effective_p0):
        # Conservative fallback when candidate count <= p0 (e.g., 1 interaction pair).
        tau0_factor = 0.5 / float(np.sqrt(max(float(n_eff), 1.0)))
    else:
        p0 = min(float(effective_p0), max(1.0, float(p) - 1.0))
        tau0_factor = (p0 / (float(p) - p0)) / float(np.sqrt(max(float(n_eff), 1.0)))

    tau_a = pm.HalfNormal(f"tau_a{sfx}", sigma=1.0)
    tau_b = pm.InverseGamma(f"tau_b{sfx}", alpha=0.5, beta=0.5)
    tau = pm.Deterministic(f"tau{sfx}", tau0_factor * sigma_scale * tau_a * pt.sqrt(tau_b))

    lam_a = pm.HalfNormal(f"lam_a{sfx}", sigma=1.0, shape=p)
    lam_b = pm.InverseGamma(f"lam_b{sfx}", alpha=0.5, beta=0.5, shape=p)
    lam = lam_a * pt.sqrt(lam_b)

    c2 = pm.InverseGamma(f"c2{sfx}", alpha=0.5 * slab_df, beta=0.5 * slab_df * (slab_scale**2))
    tau_sq_lam_sq = (tau**2) * (lam**2)
    lam_tilde_sq = (c2 * (lam**2)) / (c2 + tau_sq_lam_sq)

    z_beta = pm.Normal(f"z_beta{sfx}", mu=0.0, sigma=1.0, shape=p)
    beta = pm.Deterministic(f"beta{sfx}", z_beta * tau * pt.sqrt(lam_tilde_sq))

    # Effective shrinkage coefficient kappa_j in (0, 1): 1 = fully shrunk, 0 = unshrunk.
    denom = 1.0 + float(max(n_eff, 1.0)) * (tau**2) * lam_tilde_sq / (sigma_scale**2)
    pm.Deterministic(f"kappa{sfx}", 1.0 / denom)
    return beta


def reverse_pl_loglik_batch_pytensor(
    theta_flat: Any,
    race_idx: np.ndarray,
    pos_idx: np.ndarray,
    valid_mask: np.ndarray,
    race_weights: np.ndarray,
    upper_ones: np.ndarray,
) -> Any:
    """Differentiable Reverse Plackett-Luce weighted log-likelihood in pure BLAS PyTensor.

    Uses matrix multiplication ``e_shift @ upper_ones`` instead of ``cumsum`` / ``logaddexp``
    so ``nutpie`` compiles cleanly and rapidly on Windows with ``cxx=``.
    """
    n_races, n_max = valid_mask.shape
    valid_t = pt.as_tensor_variable(valid_mask.astype(np.float64))
    w_t = pt.as_tensor_variable(race_weights.astype(np.float64))
    u_t = pt.as_tensor_variable(upper_ones.astype(np.float64))

    eta = pt.zeros((n_races, n_max), dtype="float64")
    eta = pt.set_subtensor(eta[race_idx, pos_idx], -theta_flat)

    row_max = pt.max(pt.where(valid_t > 0.5, eta, -1e9), axis=1, keepdims=True)
    eta_shift = pt.where(valid_t > 0.5, eta - row_max, 0.0)
    e_shift = pt.exp(pt.maximum(eta_shift, -500.0)) * valid_t
    cum_exp = pt.dot(e_shift, u_t)
    log_cum = row_max + pt.log(pt.maximum(cum_exp, 1e-300))
    race_ll = pt.sum((eta - log_cum) * valid_t, axis=1)
    return pt.dot(w_t, race_ll)


def _extract_mcmc_diagnostics(idata: az.InferenceData, var_names: Sequence[str]) -> dict[str, Any]:
    """Compute convergence diagnostics (R-hat, bulk ESS, divergences) safely."""
    present = [v for v in var_names if v in idata.posterior]
    n_div = 0
    if hasattr(idata, "sample_stats") and "diverging" in idata.sample_stats:
        n_div = int(np.asarray(idata.sample_stats["diverging"].values).sum())
    n_chains = int(idata.posterior.sizes.get("chain", 1))
    n_draws = int(idata.posterior.sizes.get("draw", 0))

    max_rhat = float("nan")
    max_rhat_var = ""
    mean_rhat = float("nan")
    min_ess = float("nan")
    if present:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            summ = az.summary(idata, var_names=present)
        if "r_hat" in summ.columns and summ["r_hat"].notna().any():
            max_rhat = float(summ["r_hat"].max())
            max_rhat_var = str(summ["r_hat"].idxmax())
            mean_rhat = float(summ["r_hat"].mean())
        if "ess_bulk" in summ.columns and summ["ess_bulk"].notna().any():
            min_ess = float(summ["ess_bulk"].min())

    return {
        "n_chains": n_chains,
        "n_draws_per_chain": n_draws,
        "n_posterior_draws": n_chains * n_draws,
        "max_r_hat": max_rhat,
        "max_r_hat_var": max_rhat_var,
        "mean_r_hat": mean_rhat,
        "min_ess_bulk": min_ess,
        "n_divergences": n_div,
    }


def _summarize_horseshoe_posterior(
    idata: az.InferenceData,
    basis: OrthogonalBSplineBasis,
    *,
    nonzero_thresh: float = 0.02,
    spline_rms_thresh: float = 0.05,
) -> dict[str, Any]:
    """Summarize Regularized Horseshoe coefficients, shrinkage, and nonlinear spline mass."""
    if len(basis.col_names_) == 0 or "beta" not in idata.posterior:
        return {
            "n_columns": 0,
            "m_eff_mean": 0.0,
            "tau_mean": 0.0,
            "top_features": [],
            "spline_features": [],
        }

    beta_s = idata.posterior["beta"].values.reshape(-1, len(basis.col_names_))
    kappa_s = (
        idata.posterior["kappa"].values.reshape(-1, len(basis.col_names_))
        if "kappa" in idata.posterior
        else np.zeros_like(beta_s)
    )
    tau_s = (
        idata.posterior["tau"].values.reshape(-1)
        if "tau" in idata.posterior
        else np.zeros(beta_s.shape[0])
    )
    m_eff_mean = float(np.mean(np.sum(1.0 - kappa_s, axis=1)))
    hdi_lo, hdi_hi = compute_hdi(beta_s, cred_mass=0.6827)

    col_rows: list[dict[str, Any]] = []
    for j, name in enumerate(basis.col_names_):
        b = beta_s[:, j]
        col_rows.append(
            {
                "column": name,
                "feature": basis.col_groups_[j],
                "is_nonlinear": bool(basis.is_nonlinear_[j]),
                "mean": float(np.mean(b)),
                "sd": float(np.std(b)),
                "abs_mean": float(np.mean(np.abs(b))),
                "hdi68_low": float(hdi_lo[j]),
                "hdi68_high": float(hdi_hi[j]),
                "kappa_mean": float(np.mean(kappa_s[:, j])),
                "p_abs_gt_thresh": float(np.mean(np.abs(b) > nonzero_thresh)),
            }
        )
    col_rows.sort(key=lambda r: abs(r["mean"]), reverse=True)

    # Aggregate nonlinear spline posterior mass per base predictor.
    spline_rows: list[dict[str, Any]] = []
    grouped_nl: dict[str, list[int]] = {}
    grouped_lin: dict[str, int] = {}
    for j, (feat, is_nl) in enumerate(zip(basis.col_groups_, basis.is_nonlinear_)):
        if is_nl:
            grouped_nl.setdefault(feat, []).append(j)
        else:
            grouped_lin[feat] = j

    for feat, nl_idx in grouped_nl.items():
        b_nl = beta_s[:, nl_idx]
        nl_rms = np.sqrt(np.sum(b_nl * b_nl, axis=1))
        lin_idx = grouped_lin.get(feat)
        if lin_idx is not None:
            b_lin_abs = np.abs(beta_s[:, lin_idx])
            lin_mean = float(np.mean(beta_s[:, lin_idx]))
            nl_ratio = float(np.mean(nl_rms / np.maximum(nl_rms + b_lin_abs, 1e-8)))
        else:
            lin_mean = 0.0
            nl_ratio = 1.0
        spline_rows.append(
            {
                "feature": feat,
                "n_spline_cols": len(nl_idx),
                "linear_mean": lin_mean,
                "nl_l2_mean": float(np.mean(nl_rms)),
                "nl_l2_sd": float(np.std(nl_rms)),
                "p_nl_gt_thresh": float(np.mean(nl_rms > spline_rms_thresh)),
                "nl_share_of_effect": nl_ratio,
                "nl_kappa_mean": float(np.mean(kappa_s[:, nl_idx])),
            }
        )
    spline_rows.sort(key=lambda r: r["nl_l2_mean"], reverse=True)

    return {
        "n_columns": len(basis.col_names_),
        "m_eff_mean": m_eff_mean,
        "tau_mean": float(np.mean(tau_s)),
        "top_features": col_rows[:12],
        "all_features": col_rows,
        "spline_features": spline_rows,
    }


def _summarize_interaction_posterior(
    idata: az.InferenceData,
    int_basis: OrthogonalInteractionBasis | None,
    *,
    p0_int: float,
    nonzero_thresh: float = 0.02,
) -> dict[str, Any]:
    """Summarize the dedicated interaction Regularized Horseshoe posterior."""
    if int_basis is None or len(int_basis.specs_) == 0 or "beta_int" not in idata.posterior:
        return {
            "n_interactions": 0,
            "p0_int": float(p0_int),
            "m_eff_int_mean": 0.0,
            "tau_int_mean": 0.0,
            "c_int_mean": 0.0,
            "interactions": [],
        }

    p_int = len(int_basis.specs_)
    beta_s = idata.posterior["beta_int"].values.reshape(-1, p_int)
    kappa_s = (
        idata.posterior["kappa_int"].values.reshape(-1, p_int)
        if "kappa_int" in idata.posterior
        else np.zeros_like(beta_s)
    )
    tau_s = (
        idata.posterior["tau_int"].values.reshape(-1)
        if "tau_int" in idata.posterior
        else np.zeros(beta_s.shape[0])
    )
    c_int_mean = (
        float(np.mean(np.sqrt(idata.posterior["c2_int"].values.reshape(-1))))
        if "c2_int" in idata.posterior
        else 0.0
    )
    m_eff_int_mean = float(np.mean(np.sum(1.0 - kappa_s, axis=1)))
    hdi_lo, hdi_hi = compute_hdi(beta_s, cred_mass=0.6827)

    rows: list[dict[str, Any]] = []
    for j, spec in enumerate(int_basis.specs_):
        b = beta_s[:, j]
        p_gt = float(np.mean(np.abs(b) > nonzero_thresh))
        lo = float(hdi_lo[j])
        hi = float(hdi_hi[j])
        k_mean = float(np.mean(kappa_s[:, j]))
        rows.append(
            {
                "column": spec.name,
                "feature_a": spec.feat_a,
                "feature_b": spec.feat_b,
                "beta_mean": float(np.mean(b)),
                "beta_sd": float(np.std(b)),
                "abs_mean": float(np.mean(np.abs(b))),
                "hdi68_low": lo,
                "hdi68_high": hi,
                "hdi68_excludes_zero": bool(lo > 0.0 or hi < 0.0),
                "p_abs_gt_002": p_gt,
                "kappa_int_mean": k_mean,
            }
        )
    rows.sort(key=lambda r: abs(r["beta_mean"]), reverse=True)
    return {
        "n_interactions": int(p_int),
        "p0_int": float(p0_int),
        "m_eff_int_mean": m_eff_int_mean,
        "tau_int_mean": float(np.mean(tau_s)),
        "c_int_mean": c_int_mean,
        "interactions": rows,
    }


def _build_forecast_from_ranks(
    *,
    drivers: list[str],
    team_labels: list[str],
    lineages: list[str],
    theta_hat: np.ndarray,
    theta_se: np.ndarray,
    theta_draws: np.ndarray,
    sim_orders: np.ndarray,
    sim_ranks: np.ndarray,
    target_year: int | None,
    n_sims: int,
    extra_cols: dict[str, np.ndarray] | None = None,
) -> AttritionRaceForecast:
    n = len(drivers)
    k3 = min(3, n)
    k10 = min(10, n)
    k15 = min(15, n)

    p_win = (sim_ranks == 1).mean(axis=0)
    p_top3 = (sim_ranks <= k3).mean(axis=0)
    p_top10 = (sim_ranks <= k10).mean(axis=0)
    p_top15 = (sim_ranks <= k15).mean(axis=0)
    expected_rank = sim_ranks.mean(axis=0)
    hdi68_lo, hdi68_hi = compute_hdi(sim_ranks, cred_mass=0.6827)
    hdi90_lo, hdi90_hi = compute_hdi(sim_ranks, cred_mass=0.90)
    pcts = np.percentile(sim_ranks, [10, 25, 50, 75, 90], axis=0)

    data: dict[str, Any] = {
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
        "rank_hdi_low": hdi68_lo,
        "rank_hdi_high": hdi68_hi,
        "rank_hdi90_low": hdi90_lo,
        "rank_hdi90_high": hdi90_hi,
        "rank_p10": pcts[0],
        "rank_p25": pcts[1],
        "rank_p50": pcts[2],
        "rank_p75": pcts[3],
        "rank_p90": pcts[4],
    }
    if extra_cols:
        data.update(extra_cols)

    return AttritionRaceForecast(
        driver_probs=pd.DataFrame(data),
        sim_orders=sim_orders,
        sim_ranks=sim_ranks,
        theta_draws=theta_draws,
        target_year=target_year,
        n_sims=int(n_sims),
    )


def _student_t_logpdf(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray, nu: np.ndarray) -> np.ndarray:
    """Vectorized Student-t log density for posterior predictive scoring."""
    z = (y - mu) / sigma
    return (
        gammaln(0.5 * (nu + 1.0))
        - gammaln(0.5 * nu)
        - 0.5 * np.log(nu * np.pi)
        - np.log(sigma)
        - 0.5 * (nu + 1.0) * np.log1p((z * z) / nu)
    )


class BayesianQualiGAMM:
    """Student-t Hierarchical GAMM with B-splines & Regularized Horseshoe for Qualifying."""

    def __init__(
        self,
        *,
        spline_features: Sequence[str] | None = None,
        linear_features: Sequence[str] | None = None,
        extra_interaction_pairs: Sequence[tuple[str, str]] | None = None,
        p0_int: float = 1.5,
        slab_df_int: float = 4.0,
        slab_scale_int: float | None = None,
        spline_df: int = 4,
        target_clip: float = 3.5,
        effective_p0: float = 5.0,
        slab_df: float = 4.0,
        slab_scale: float = 1.0,
        draws: int = 400,
        tune: int = 400,
        chains: int = 2,
        cores: int = 1,
        target_accept: float = 0.92,
        predict_n_sims: int = 2000,
        random_state: int = 42,
    ) -> None:
        self.spline_features = (
            list(spline_features) if spline_features is not None else list(DEFAULT_QUALI_SPLINE_FEATURES)
        )
        if linear_features is not None:
            self.linear_features = list(linear_features)
        else:
            all_cand = (
                list(BASE_QUALI_FEATURES)
                + list(HIERARCHICAL_QUALI_PRIOR_FEATURES)
                + list(TRACK_LAYOUT_FEATURES)
            )
            sp_set = set(self.spline_features)
            self.linear_features = [c for c in dict.fromkeys(all_cand) if c not in sp_set]

        self.extra_interaction_pairs: list[tuple[str, str]] = (
            [(str(a), str(b)) for a, b in extra_interaction_pairs]
            if extra_interaction_pairs
            else []
        )
        self.p0_int = float(p0_int)
        self.slab_df_int = float(slab_df_int)
        self.slab_scale = float(slab_scale)
        self.slab_scale_int = (
            float(slab_scale_int) if slab_scale_int is not None else 0.5 * self.slab_scale
        )
        self.spline_df = int(spline_df)
        self.target_clip = float(target_clip)
        self.effective_p0 = float(effective_p0)
        self.slab_df = float(slab_df)
        self.draws = int(draws)
        self.tune = int(tune)
        self.chains = int(chains)
        self.cores = int(cores)
        self.target_accept = float(target_accept)
        self.predict_n_sims = int(predict_n_sims)
        self.random_state = int(random_state)

        self.fitted_: bool = False
        self.basis_: OrthogonalBSplineBasis | None = None
        self.int_basis_: OrthogonalInteractionBasis | None = None
        self.c_to_idx_: dict[str, int] = {}
        self.cs_to_idx_: dict[tuple[str, int], int] = {}
        self.d_to_idx_: dict[str, int] = {}
        self.reference_year_: int = 2022
        self.idata_: az.InferenceData | None = None
        self._post: dict[str, np.ndarray] = {}
        self.diagnostics_: dict[str, Any] = {}
        self.horseshoe_summary_: dict[str, Any] = {}
        self.interaction_summary_: dict[str, Any] = {}

    def fit(self, train_df: pd.DataFrame, target_col: str = "quali_time_delta") -> "BayesianQualiGAMM":
        work = train_df.copy()
        work["_y"] = pd.to_numeric(work[target_col], errors="coerce")
        work = work[np.isfinite(work["_y"])].copy().reset_index(drop=True)
        if len(work) < 10:
            raise ValueError(f"BayesianQualiGAMM requires >= 10 finite target rows; got {len(work)}.")

        y = np.clip(work["_y"].to_numpy(dtype=np.float64), -self.target_clip, self.target_clip)
        years = pd.to_numeric(work["year"], errors="coerce").fillna(2022).astype(int).to_numpy()
        self.reference_year_ = int(np.max(years))
        drivers = work["Driver"].fillna("UNK").astype(str).tolist()
        if "constructor_lineage_id" in work.columns and work["constructor_lineage_id"].notna().all():
            lineages = work["constructor_lineage_id"].astype(str).tolist()
        elif "Team" in work.columns:
            lineages = [resolve_lineage_safe(tm, drv) for tm, drv in zip(work["Team"], drivers)]
        else:
            lineages = [f"unknown_{drv}" for drv in drivers]

        c_vocab = sorted(set(lineages))
        cs_vocab = sorted(set(zip(lineages, years.tolist())))
        d_vocab = sorted(set(drivers))
        self.c_to_idx_ = {c: i for i, c in enumerate(c_vocab)}
        self.cs_to_idx_ = {cs: i for i, cs in enumerate(cs_vocab)}
        self.d_to_idx_ = {d: i for i, d in enumerate(d_vocab)}

        c_idx = np.array([self.c_to_idx_[lin] for lin in lineages], dtype=np.int64)
        cs_idx = np.array([self.cs_to_idx_[(lin, int(yr))] for lin, yr in zip(lineages, years)], dtype=np.int64)
        d_idx = np.array([self.d_to_idx_[d] for d in drivers], dtype=np.int64)

        self.basis_ = OrthogonalBSplineBasis(
            spline_features=self.spline_features,
            linear_features=self.linear_features,
            spline_df=self.spline_df,
            quali_delta_clip=self.target_clip,
        )
        X = self.basis_.fit_transform(work)
        n_obs, p = X.shape

        if self.extra_interaction_pairs:
            meds, means, stds = _extract_basis_stats(
                self.basis_,
                work,
                self.extra_interaction_pairs,
                quali_delta_clip=self.target_clip,
            )
            self.int_basis_ = OrthogonalInteractionBasis(
                clip_z=self.basis_.clip_z,
                quali_delta_clip=self.target_clip,
            )
            X_int = self.int_basis_.fit_transform(
                work,
                self.extra_interaction_pairs,
                meds,
                means,
                stds,
                has_grid_in_train=self.basis_._has_grid_in_train,
            )
        else:
            self.int_basis_ = None
            X_int = np.zeros((n_obs, 0), dtype=np.float64)
        p_int = X_int.shape[1]

        with pm.Model():
            mu0 = pm.Normal("mu0", mu=0.0, sigma=0.5)

            sigma_c = pm.HalfNormal("sigma_c", sigma=1.0)
            sigma_cs = pm.HalfNormal("sigma_cs", sigma=0.6)
            sigma_d = pm.HalfNormal("sigma_d", sigma=0.4)

            z_c = pm.Normal("z_c", mu=0.0, sigma=1.0, shape=len(c_vocab))
            z_cs = pm.Normal("z_cs", mu=0.0, sigma=1.0, shape=len(cs_vocab))
            z_d = pm.Normal("z_d", mu=0.0, sigma=1.0, shape=len(d_vocab))

            alpha_c = pm.Deterministic("alpha_c", z_c * sigma_c)
            alpha_cs = pm.Deterministic("alpha_cs", z_cs * sigma_cs)
            delta_d = pm.Deterministic("delta_d", z_d * sigma_d)

            nu_raw = pm.Gamma("nu_raw", alpha=2.0, beta=0.1)
            nu = pm.Deterministic("nu", nu_raw + 2.0)
            sigma = pm.HalfNormal("sigma", sigma=0.6)

            mu = mu0 + alpha_c[c_idx] + alpha_cs[cs_idx] + delta_d[d_idx]
            if p > 0:
                beta = _add_regularized_horseshoe(
                    p=p,
                    n_eff=float(n_obs),
                    sigma_scale=sigma,
                    effective_p0=self.effective_p0,
                    slab_df=self.slab_df,
                    slab_scale=self.slab_scale,
                )
                mu = mu + pt.dot(X, beta)
            if p_int > 0:
                beta_int = _add_regularized_horseshoe(
                    p=p_int,
                    n_eff=float(n_obs),
                    sigma_scale=sigma,
                    effective_p0=self.p0_int,
                    slab_df=self.slab_df_int,
                    slab_scale=self.slab_scale_int,
                    name_suffix="_int",
                )
                mu = mu + pt.dot(X_int, beta_int)

            pm.StudentT("y_obs", nu=nu, mu=mu, sigma=sigma, observed=y)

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

        self.idata_ = idata
        post = idata.posterior
        self._post = {
            "mu0": post["mu0"].values.reshape(-1),
            "sigma_c": post["sigma_c"].values.reshape(-1),
            "sigma_cs": post["sigma_cs"].values.reshape(-1),
            "sigma_d": post["sigma_d"].values.reshape(-1),
            "alpha_c": post["alpha_c"].values.reshape(-1, len(c_vocab)),
            "alpha_cs": post["alpha_cs"].values.reshape(-1, len(cs_vocab)),
            "delta_d": post["delta_d"].values.reshape(-1, len(d_vocab)),
            "nu": post["nu"].values.reshape(-1),
            "sigma": post["sigma"].values.reshape(-1),
            "beta": post["beta"].values.reshape(-1, p) if p > 0 else np.zeros((post["mu0"].size, 0)),
            "beta_int": (
                post["beta_int"].values.reshape(-1, p_int)
                if p_int > 0
                else np.zeros((post["mu0"].size, 0))
            ),
        }
        diag_vars = ["mu0", "sigma_c", "sigma_cs", "sigma_d", "nu", "sigma"]
        if p > 0:
            diag_vars.extend(["tau", "beta"])
        if p_int > 0:
            diag_vars.extend(["tau_int", "beta_int"])
        self.diagnostics_ = _extract_mcmc_diagnostics(idata, diag_vars)
        self.diagnostics_.update(
            {
                "sigma_c_mean": float(np.mean(self._post["sigma_c"])),
                "sigma_cs_mean": float(np.mean(self._post["sigma_cs"])),
                "sigma_d_mean": float(np.mean(self._post["sigma_d"])),
                "nu_mean": float(np.mean(self._post["nu"])),
                "sigma_mean": float(np.mean(self._post["sigma"])),
                "mu0_mean": float(np.mean(self._post["mu0"])),
            }
        )
        self.horseshoe_summary_ = _summarize_horseshoe_posterior(
            idata, self.basis_, nonzero_thresh=0.02, spline_rms_thresh=0.03
        )
        self.interaction_summary_ = _summarize_interaction_posterior(
            idata, self.int_basis_, p0_int=self.p0_int, nonzero_thresh=0.02
        )
        self.fitted_ = True
        return self

    def _draw_predictive_deltas(
        self,
        weekend_df: pd.DataFrame,
        *,
        target_year: int | None,
        n_sims: int,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], list[str], list[str]]:
        assert self.fitted_ and self.basis_ is not None
        n = len(weekend_df)
        m_post = len(self._post["mu0"])
        draw_idx = rng.integers(0, m_post, size=n_sims)

        mu0_s = self._post["mu0"][draw_idx]
        sigma_c_s = self._post["sigma_c"][draw_idx]
        sigma_cs_s = self._post["sigma_cs"][draw_idx]
        sigma_d_s = self._post["sigma_d"][draw_idx]
        nu_s = self._post["nu"][draw_idx]
        sigma_s = self._post["sigma"][draw_idx]

        X = self.basis_.transform(weekend_df)
        mu_draws = np.broadcast_to(mu0_s[:, None], (n_sims, n)).copy()
        if X.shape[1] > 0:
            beta_s = self._post["beta"][draw_idx]
            mu_draws += beta_s @ X.T
        if self.int_basis_ is not None and len(self.int_basis_.specs_) > 0:
            X_int = self.int_basis_.transform(weekend_df)
            if X_int.shape[1] > 0:
                beta_int_s = self._post["beta_int"][draw_idx]
                mu_draws += beta_int_s @ X_int.T

        drivers = weekend_df["Driver"].fillna("UNK").astype(str).tolist()
        raw_teams = weekend_df["Team"].tolist() if "Team" in weekend_df.columns else [""] * n
        if "constructor_lineage_id" in weekend_df.columns and weekend_df["constructor_lineage_id"].notna().all():
            lineages = weekend_df["constructor_lineage_id"].astype(str).tolist()
        else:
            lineages = [resolve_lineage_safe(tm, drv) for tm, drv in zip(raw_teams, drivers)]

        if target_year is not None:
            years = [int(target_year)] * n
        elif "year" in weekend_df.columns:
            years = (
                pd.to_numeric(weekend_df["year"], errors="coerce")
                .fillna(self.reference_year_)
                .astype(int)
                .tolist()
            )
        else:
            years = [self.reference_year_] * n

        unseen_c: dict[str, list[int]] = {}
        unseen_cs: dict[tuple[str, int], list[int]] = {}
        unseen_d: dict[str, list[int]] = {}

        for i, (drv, lin, yr) in enumerate(zip(drivers, lineages, years)):
            if lin in self.c_to_idx_:
                mu_draws[:, i] += self._post["alpha_c"][draw_idx, self.c_to_idx_[lin]]
            else:
                unseen_c.setdefault(lin, []).append(i)

            if (lin, yr) in self.cs_to_idx_:
                mu_draws[:, i] += self._post["alpha_cs"][draw_idx, self.cs_to_idx_[(lin, yr)]]
            else:
                unseen_cs.setdefault((lin, yr), []).append(i)

            if drv in self.d_to_idx_:
                mu_draws[:, i] += self._post["delta_d"][draw_idx, self.d_to_idx_[drv]]
            else:
                unseen_d.setdefault(drv, []).append(i)

        for idxs in unseen_c.values():
            mu_draws[:, idxs] += (rng.standard_normal((n_sims, 1)) * sigma_c_s[:, None])
        for idxs in unseen_cs.values():
            mu_draws[:, idxs] += (rng.standard_normal((n_sims, 1)) * sigma_cs_s[:, None])
        for idxs in unseen_d.values():
            mu_draws[:, idxs] += (rng.standard_normal((n_sims, 1)) * sigma_d_s[:, None])

        noise = rng.standard_t(df=nu_s[:, None], size=(n_sims, n)) * sigma_s[:, None]
        y_draws = mu_draws + noise
        team_labels = ["" if pd.isna(t) else str(t) for t in raw_teams]
        return y_draws, mu_draws, nu_s, sigma_s, drivers, team_labels, lineages

    def simulate_weekend(
        self,
        weekend_df: pd.DataFrame,
        *,
        target_year: int | None = None,
        n_sims: int | None = None,
        rng: np.random.Generator | int | None = None,
    ) -> AttritionRaceForecast:
        if not self.fitted_:
            raise RuntimeError("BayesianQualiGAMM must be fitted before simulate_weekend().")
        if len(weekend_df) == 0:
            raise ValueError("weekend_df must be non-empty.")

        m_sims = int(self.predict_n_sims if n_sims is None else n_sims)
        if rng is None:
            gen = np.random.default_rng(self.random_state)
        elif isinstance(rng, (int, np.integer)):
            gen = np.random.default_rng(int(rng))
        else:
            gen = rng

        y_draws, mu_draws, nu_s, sigma_s, drivers, team_labels, lineages = (
            self._draw_predictive_deltas(weekend_df, target_year=target_year, n_sims=m_sims, rng=gen)
        )
        n = len(drivers)

        # Lower quali_time_delta = faster = P1.
        sim_orders = np.argsort(y_draws, axis=1).astype(np.int16)
        sim_ranks = np.empty((m_sims, n), dtype=np.int16)
        pos_grid = np.broadcast_to(np.arange(1, n + 1, dtype=np.int16)[None, :], (m_sims, n))
        np.put_along_axis(sim_ranks, sim_orders, pos_grid, axis=1)

        # Dimensionless proxy strength (-mu / sigma) for optional PL-style scoring; exact
        # Student-t predictive log score is computed directly in benchmark helpers.
        theta_draws = -mu_draws / np.maximum(sigma_s[:, None], 0.1)
        theta_hat = theta_draws.mean(axis=0)
        theta_se = theta_draws.std(axis=0)

        return _build_forecast_from_ranks(
            drivers=drivers,
            team_labels=team_labels,
            lineages=lineages,
            theta_hat=theta_hat,
            theta_se=theta_se,
            theta_draws=theta_draws,
            sim_orders=sim_orders,
            sim_ranks=sim_ranks,
            target_year=target_year,
            n_sims=m_sims,
            extra_cols={
                "pred_quali_delta_mean": mu_draws.mean(axis=0),
                "pred_quali_delta_sd": y_draws.std(axis=0),
            },
        )

    def score_predictive_student_t(
        self,
        weekend_df: pd.DataFrame,
        *,
        target_col: str = "quali_time_delta",
        target_year: int | None = None,
        n_sims: int = 1000,
        rng: np.random.Generator | int | None = None,
    ) -> float:
        """Compute mean posterior predictive Student-t log density on clipped quali deltas."""
        if not self.fitted_:
            raise RuntimeError("BayesianQualiGAMM must be fitted first.")
        y_raw = pd.to_numeric(weekend_df[target_col], errors="coerce").to_numpy(dtype=np.float64)
        valid = np.isfinite(y_raw)
        if not valid.any():
            return float("nan")
        gen = (
            np.random.default_rng(self.random_state)
            if rng is None
            else (np.random.default_rng(int(rng)) if isinstance(rng, (int, np.integer)) else rng)
        )
        _, mu_draws, nu_s, sigma_s, _, _, _ = self._draw_predictive_deltas(
            weekend_df.iloc[valid], target_year=target_year, n_sims=n_sims, rng=gen
        )
        y_v = np.clip(y_raw[valid], -self.target_clip, self.target_clip)[None, :]
        lp = _student_t_logpdf(y_v, mu_draws, sigma_s[:, None], nu_s[:, None])
        # Log-mean-exp over draws per driver, averaged over valid drivers
        lmax = np.max(lp, axis=0)
        lpd = lmax + np.log(np.mean(np.exp(lp - lmax[None, :]), axis=0))
        return float(np.mean(lpd))

    def predict(self, test_df: pd.DataFrame) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("BayesianQualiGAMM must be fitted before predict().")
        if len(test_df) == 0:
            return np.empty(0, dtype=np.float64)
        preds = np.full(len(test_df), np.nan, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        gcols = [c for c in ("year", "round_num", "circuit_key") if c in test_df.columns]
        if not gcols:
            fc = self.simulate_weekend(test_df, n_sims=self.predict_n_sims, rng=rng)
            return fc.driver_probs["expected_rank"].to_numpy(dtype=np.float64)
        gb_key: str | list[str] = gcols[0] if len(gcols) == 1 else gcols
        for keys, idx in test_df.groupby(gb_key, sort=False).groups.items():
            sub = test_df.loc[idx]
            yr = int(keys[0]) if ("year" in gcols and isinstance(keys, tuple)) else (int(keys) if "year" in gcols else None)
            fc = self.simulate_weekend(sub, target_year=yr, n_sims=self.predict_n_sims, rng=rng)
            preds[test_df.index.get_indexer(idx)] = fc.driver_probs["expected_rank"].to_numpy(dtype=np.float64)
        return preds

    def get_diagnostics(self) -> dict[str, Any]:
        return dict(self.diagnostics_)

    def get_feature_summary(self) -> dict[str, Any]:
        return dict(self.horseshoe_summary_)

    def get_interaction_summary(self) -> dict[str, Any]:
        return dict(self.interaction_summary_)


class HorseshoeSplineAttritionModel:
    """Reverse Plackett-Luce ("Attrition") with B-splines & Regularized Horseshoe via PyMC + nutpie."""

    def __init__(
        self,
        target_kind: TargetKindRace = "race",
        *,
        spline_features: Sequence[str] | None = None,
        linear_features: Sequence[str] | None = None,
        extra_interaction_pairs: Sequence[tuple[str, str]] | None = None,
        p0_int: float = 1.5,
        slab_df_int: float = 4.0,
        slab_scale_int: float | None = None,
        spline_df: int = 4,
        xi: float = 0.9970,
        reg_break_discount: float = 0.20,
        regulation_break_years: Sequence[int] = REGULATION_BREAK_YEARS,
        effective_p0: float = 5.0,
        slab_df: float = 4.0,
        slab_scale: float = 1.5,
        quali_delta_clip: float = 3.5,
        draws: int = 400,
        tune: int = 400,
        chains: int = 2,
        cores: int = 1,
        target_accept: float = 0.92,
        predict_n_sims: int = 2000,
        random_state: int = 42,
    ) -> None:
        self.target_kind: TargetKindRace = target_kind
        if spline_features is not None:
            self.spline_features = list(spline_features)
        elif target_kind == "race_post_quali":
            self.spline_features = list(DEFAULT_POST_QUALI_SPLINE_FEATURES)
        else:
            self.spline_features = list(DEFAULT_RACE_SPLINE_FEATURES)

        if linear_features is not None:
            self.linear_features = list(linear_features)
        else:
            base = list(POST_QUALI_RACE_FEATURES) if target_kind == "race_post_quali" else list(BASE_RACE_FEATURES)
            all_cand = base + list(HIERARCHICAL_RACE_PRIOR_FEATURES) + list(TRACK_LAYOUT_FEATURES)
            sp_set = set(self.spline_features)
            self.linear_features = [c for c in dict.fromkeys(all_cand) if c not in sp_set]

        self.extra_interaction_pairs: list[tuple[str, str]] = (
            [(str(a), str(b)) for a, b in extra_interaction_pairs]
            if extra_interaction_pairs
            else []
        )
        self.p0_int = float(p0_int)
        self.slab_df_int = float(slab_df_int)
        self.slab_scale = float(slab_scale)
        self.slab_scale_int = (
            float(slab_scale_int) if slab_scale_int is not None else 0.5 * self.slab_scale
        )
        self.spline_df = int(spline_df)
        self.xi = float(xi)
        self.reg_break_discount = float(reg_break_discount)
        self.regulation_break_years = tuple(sorted({int(y) for y in regulation_break_years}))
        self.effective_p0 = float(effective_p0)
        self.slab_df = float(slab_df)
        self.quali_delta_clip = float(quali_delta_clip)
        self.draws = int(draws)
        self.tune = int(tune)
        self.chains = int(chains)
        self.cores = int(cores)
        self.target_accept = float(target_accept)
        self.predict_n_sims = int(predict_n_sims)
        self.random_state = int(random_state)

        self.fitted_: bool = False
        self.basis_: OrthogonalBSplineBasis | None = None
        self.int_basis_: OrthogonalInteractionBasis | None = None
        self.c_to_idx_: dict[str, int] = {}
        self.cs_to_idx_: dict[tuple[str, int], int] = {}
        self.d_to_idx_: dict[str, int] = {}
        self.reference_date_: pd.Timestamp | None = None
        self.reference_year_: int = 2022
        self.n_train_races_: int = 0
        self.effective_n_races_: float = 0.0
        self.idata_: az.InferenceData | None = None
        self._post: dict[str, np.ndarray] = {}
        self.diagnostics_: dict[str, Any] = {}
        self.horseshoe_summary_: dict[str, Any] = {}
        self.interaction_summary_: dict[str, Any] = {}

    def _crosses_reg_break(self, s_r: int, s_star: int) -> bool:
        lo, hi = (s_r, s_star) if s_r <= s_star else (s_star, s_r)
        return any(lo < b <= hi for b in self.regulation_break_years)

    def fit(
        self,
        train_df: pd.DataFrame,
        target_col: str = "race_position",
        reference_date: str | pd.Timestamp | None = None,
        *,
        reference_year: int | None = None,
    ) -> "HorseshoeSplineAttritionModel":
        work = train_df.copy()
        work["_target_pos"] = pd.to_numeric(work[target_col], errors="coerce")
        work = work[np.isfinite(work["_target_pos"])].copy()
        if len(work) < 4:
            raise ValueError(f"HorseshoeSplineAttritionModel requires >= 4 finite target rows; got {len(work)}.")

        work["_year"] = pd.to_numeric(work["year"], errors="coerce").fillna(2022).astype(int)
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

        work = work.sort_values(
            ["_year", "_round_num", "_target_pos", "_driver"], kind="mergesort"
        ).reset_index(drop=True)

        # Build spline + linear design on full training frame (matching train-only imputation/knots)
        self.basis_ = OrthogonalBSplineBasis(
            spline_features=self.spline_features,
            linear_features=self.linear_features,
            spline_df=self.spline_df,
            quali_delta_clip=self.quali_delta_clip,
        )
        X_all = self.basis_.fit_transform(work)
        if self.extra_interaction_pairs:
            meds, means, stds = _extract_basis_stats(
                self.basis_,
                work,
                self.extra_interaction_pairs,
                quali_delta_clip=self.quali_delta_clip,
            )
            self.int_basis_ = OrthogonalInteractionBasis(
                clip_z=self.basis_.clip_z,
                quali_delta_clip=self.quali_delta_clip,
            )
            X_int_all = self.int_basis_.fit_transform(
                work,
                self.extra_interaction_pairs,
                meds,
                means,
                stds,
                has_grid_in_train=self.basis_._has_grid_in_train,
            )
        else:
            self.int_basis_ = None
            X_int_all = np.zeros((len(work), 0), dtype=np.float64)

        race_groups: list[np.ndarray] = []
        race_weights: list[float] = []
        for (yr, _rn), idx in work.groupby(["_year", "_round_num"], sort=True).groups.items():
            idx_arr = np.asarray(list(idx), dtype=np.int64)
            if len(idx_arr) < 2:
                continue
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
            raise ValueError("No valid races with >= 2 starters found for HorseshoeSplineAttritionModel.")

        self.n_train_races_ = len(race_groups)
        w_arr = np.asarray(race_weights, dtype=np.float64)
        self.effective_n_races_ = float(np.sum(w_arr))
        eff_choices = float(np.sum([w * (len(g) - 1) for w, g in zip(race_weights, race_groups)]))

        used_idx = np.concatenate(race_groups)
        d_vocab = sorted(set(work["_driver"].iloc[used_idx]))
        c_vocab = sorted(set(work["_lineage"].iloc[used_idx]))
        cs_vocab = sorted(set(zip(work["_lineage"].iloc[used_idx], work["_year"].iloc[used_idx].astype(int))))
        self.d_to_idx_ = {d: i for i, d in enumerate(d_vocab)}
        self.c_to_idx_ = {c: i for i, c in enumerate(c_vocab)}
        self.cs_to_idx_ = {cs: i for i, cs in enumerate(cs_vocab)}

        d_flat = np.array([self.d_to_idx_[work["_driver"].iat[i]] for i in used_idx], dtype=np.int64)
        c_flat = np.array([self.c_to_idx_[work["_lineage"].iat[i]] for i in used_idx], dtype=np.int64)
        cs_flat = np.array(
            [self.cs_to_idx_[(work["_lineage"].iat[i], int(work["_year"].iat[i]))] for i in used_idx],
            dtype=np.int64,
        )
        X_flat = X_all[used_idx]
        p = X_flat.shape[1]
        X_int_flat = X_int_all[used_idx]
        p_int = X_int_flat.shape[1]

        n_races = len(race_groups)
        n_max = max(len(g) for g in race_groups)
        valid_mask = np.zeros((n_races, n_max), dtype=bool)
        race_idx_list: list[np.ndarray] = []
        pos_idx_list: list[np.ndarray] = []
        for r_i, g in enumerate(race_groups):
            ng = len(g)
            valid_mask[r_i, :ng] = True
            race_idx_list.append(np.full(ng, r_i, dtype=np.int64))
            pos_idx_list.append(np.arange(ng, dtype=np.int64))
        race_idx_flat = np.concatenate(race_idx_list)
        pos_idx_flat = np.concatenate(pos_idx_list)
        upper_ones = np.triu(np.ones((n_max, n_max), dtype=np.float64))

        with pm.Model():
            sigma_c = pm.HalfNormal("sigma_c", sigma=1.5)
            sigma_cs = pm.HalfNormal("sigma_cs", sigma=0.7)
            sigma_d = pm.HalfNormal("sigma_d", sigma=0.5)

            z_c = pm.Normal("z_c", mu=0.0, sigma=1.0, shape=len(c_vocab))
            z_cs = pm.Normal("z_cs", mu=0.0, sigma=1.0, shape=len(cs_vocab))
            z_d = pm.Normal("z_d", mu=0.0, sigma=1.0, shape=len(d_vocab))

            alpha_c = pm.Deterministic("alpha_c", z_c * sigma_c)
            alpha_cs = pm.Deterministic("alpha_cs", z_cs * sigma_cs)
            delta_d = pm.Deterministic("delta_d", z_d * sigma_d)

            theta_flat = alpha_c[c_flat] + alpha_cs[cs_flat] + delta_d[d_flat]
            if p > 0:
                # Reverse-PL logit has unit temperature; pseudo-sigma ~ 1.5 per pairwise comparison.
                beta = _add_regularized_horseshoe(
                    p=p,
                    n_eff=max(eff_choices, 1.0),
                    sigma_scale=1.5,
                    effective_p0=self.effective_p0,
                    slab_df=self.slab_df,
                    slab_scale=self.slab_scale,
                )
                theta_flat = theta_flat + pt.dot(X_flat, beta)
            if p_int > 0:
                beta_int = _add_regularized_horseshoe(
                    p=p_int,
                    n_eff=max(eff_choices, 1.0),
                    sigma_scale=1.5,
                    effective_p0=self.p0_int,
                    slab_df=self.slab_df_int,
                    slab_scale=self.slab_scale_int,
                    name_suffix="_int",
                )
                theta_flat = theta_flat + pt.dot(X_int_flat, beta_int)

            ll = reverse_pl_loglik_batch_pytensor(
                theta_flat=theta_flat,
                race_idx=race_idx_flat,
                pos_idx=pos_idx_flat,
                valid_mask=valid_mask,
                race_weights=w_arr,
                upper_ones=upper_ones,
            )
            pm.Potential("reverse_pl_loglik", ll)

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

        self.idata_ = idata
        post = idata.posterior
        self._post = {
            "sigma_c": post["sigma_c"].values.reshape(-1),
            "sigma_cs": post["sigma_cs"].values.reshape(-1),
            "sigma_d": post["sigma_d"].values.reshape(-1),
            "alpha_c": post["alpha_c"].values.reshape(-1, len(c_vocab)),
            "alpha_cs": post["alpha_cs"].values.reshape(-1, len(cs_vocab)),
            "delta_d": post["delta_d"].values.reshape(-1, len(d_vocab)),
            "beta": post["beta"].values.reshape(-1, p) if p > 0 else np.zeros((post["sigma_c"].size, 0)),
            "beta_int": (
                post["beta_int"].values.reshape(-1, p_int)
                if p_int > 0
                else np.zeros((post["sigma_c"].size, 0))
            ),
        }
        diag_vars = ["sigma_c", "sigma_cs", "sigma_d"]
        if p > 0:
            diag_vars.extend(["tau", "beta"])
        if p_int > 0:
            diag_vars.extend(["tau_int", "beta_int"])
        self.diagnostics_ = _extract_mcmc_diagnostics(idata, diag_vars)
        self.diagnostics_.update(
            {
                "n_train_races": int(self.n_train_races_),
                "effective_n_races": float(self.effective_n_races_),
                "effective_pl_choices": float(eff_choices),
                "sigma_c_mean": float(np.mean(self._post["sigma_c"])),
                "sigma_cs_mean": float(np.mean(self._post["sigma_cs"])),
                "sigma_d_mean": float(np.mean(self._post["sigma_d"])),
            }
        )
        self.horseshoe_summary_ = _summarize_horseshoe_posterior(
            idata, self.basis_, nonzero_thresh=0.05, spline_rms_thresh=0.05
        )
        self.interaction_summary_ = _summarize_interaction_posterior(
            idata, self.int_basis_, p0_int=self.p0_int, nonzero_thresh=0.02
        )
        self.fitted_ = True
        return self

    def sample_theta_draws(
        self,
        entry_df: pd.DataFrame,
        *,
        target_year: int | None = None,
        n_sims: int = 2000,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str], list[str]]:
        assert self.fitted_ and self.basis_ is not None
        gen = np.random.default_rng(self.random_state) if rng is None else rng
        n = len(entry_df)
        m_post = len(self._post["sigma_c"])
        draw_idx = gen.integers(0, m_post, size=n_sims)

        sigma_c_s = self._post["sigma_c"][draw_idx]
        sigma_cs_s = self._post["sigma_cs"][draw_idx]
        sigma_d_s = self._post["sigma_d"][draw_idx]

        X = self.basis_.transform(entry_df)
        if X.shape[1] > 0:
            beta_s = self._post["beta"][draw_idx]
            theta_draws = beta_s @ X.T
        else:
            theta_draws = np.zeros((n_sims, n), dtype=np.float64)
        if self.int_basis_ is not None and len(self.int_basis_.specs_) > 0:
            X_int = self.int_basis_.transform(entry_df)
            if X_int.shape[1] > 0:
                beta_int_s = self._post["beta_int"][draw_idx]
                theta_draws += beta_int_s @ X_int.T

        drivers = entry_df["Driver"].fillna("UNK").astype(str).tolist()
        raw_teams = entry_df["Team"].tolist() if "Team" in entry_df.columns else [""] * n
        if "constructor_lineage_id" in entry_df.columns and entry_df["constructor_lineage_id"].notna().all():
            lineages = entry_df["constructor_lineage_id"].astype(str).tolist()
        else:
            lineages = [resolve_lineage_safe(tm, drv) for tm, drv in zip(raw_teams, drivers)]

        if target_year is not None:
            years = [int(target_year)] * n
        elif "year" in entry_df.columns:
            years = (
                pd.to_numeric(entry_df["year"], errors="coerce")
                .fillna(self.reference_year_)
                .astype(int)
                .tolist()
            )
        else:
            years = [self.reference_year_] * n

        unseen_c: dict[str, list[int]] = {}
        unseen_cs: dict[tuple[str, int], list[int]] = {}
        unseen_d: dict[str, list[int]] = {}

        for i, (drv, lin, yr) in enumerate(zip(drivers, lineages, years)):
            if lin in self.c_to_idx_:
                theta_draws[:, i] += self._post["alpha_c"][draw_idx, self.c_to_idx_[lin]]
            else:
                unseen_c.setdefault(lin, []).append(i)

            if (lin, yr) in self.cs_to_idx_:
                theta_draws[:, i] += self._post["alpha_cs"][draw_idx, self.cs_to_idx_[(lin, yr)]]
            else:
                unseen_cs.setdefault((lin, yr), []).append(i)

            if drv in self.d_to_idx_:
                theta_draws[:, i] += self._post["delta_d"][draw_idx, self.d_to_idx_[drv]]
            else:
                unseen_d.setdefault(drv, []).append(i)

        for idxs in unseen_c.values():
            theta_draws[:, idxs] += (gen.standard_normal((n_sims, 1)) * sigma_c_s[:, None])
        for idxs in unseen_cs.values():
            theta_draws[:, idxs] += (gen.standard_normal((n_sims, 1)) * sigma_cs_s[:, None])
        for idxs in unseen_d.values():
            theta_draws[:, idxs] += (gen.standard_normal((n_sims, 1)) * sigma_d_s[:, None])

        theta_hat = theta_draws.mean(axis=0)
        theta_se = theta_draws.std(axis=0)
        team_labels = ["" if pd.isna(t) else str(t) for t in raw_teams]
        return theta_draws, theta_hat, theta_se, drivers, team_labels, lineages

    def simulate_weekend(
        self,
        weekend_df: pd.DataFrame,
        *,
        target_year: int | None = None,
        n_sims: int | None = None,
        rng: np.random.Generator | int | None = None,
    ) -> AttritionRaceForecast:
        """Simulate full-field race permutations via Exp(rate = exp(-theta^(m))) survival times."""
        if not self.fitted_:
            raise RuntimeError("HorseshoeSplineAttritionModel must be fitted before simulate_weekend().")
        if len(weekend_df) == 0:
            raise ValueError("weekend_df must be non-empty.")

        m_sims = int(self.predict_n_sims if n_sims is None else n_sims)
        if rng is None:
            gen = np.random.default_rng(self.random_state)
        elif isinstance(rng, (int, np.integer)):
            gen = np.random.default_rng(int(rng))
        else:
            gen = rng

        theta_draws, theta_hat, theta_se, drivers, team_labels, lineages = self.sample_theta_draws(
            weekend_df, target_year=target_year, n_sims=m_sims, rng=gen
        )
        n = len(drivers)

        # Exact exponential survival race: T_i ~ Exp(rate = exp(-theta_i)) => scale = exp(theta_i).
        # Longest survivor (largest T_i) finishes P1.
        scales = np.exp(np.clip(theta_draws, -20.0, 20.0))
        survival_times = gen.exponential(scale=scales)
        sim_orders = np.argsort(-survival_times, axis=1).astype(np.int16)

        sim_ranks = np.empty((m_sims, n), dtype=np.int16)
        pos_grid = np.broadcast_to(np.arange(1, n + 1, dtype=np.int16)[None, :], (m_sims, n))
        np.put_along_axis(sim_ranks, sim_orders, pos_grid, axis=1)

        return _build_forecast_from_ranks(
            drivers=drivers,
            team_labels=team_labels,
            lineages=lineages,
            theta_hat=theta_hat,
            theta_se=theta_se,
            theta_draws=theta_draws,
            sim_orders=sim_orders,
            sim_ranks=sim_ranks,
            target_year=target_year,
            n_sims=m_sims,
        )

    def predict(self, test_df: pd.DataFrame) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("HorseshoeSplineAttritionModel must be fitted before predict().")
        if len(test_df) == 0:
            return np.empty(0, dtype=np.float64)
        preds = np.full(len(test_df), np.nan, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        gcols = [c for c in ("year", "round_num", "circuit_key") if c in test_df.columns]
        if not gcols:
            fc = self.simulate_weekend(test_df, n_sims=self.predict_n_sims, rng=rng)
            return fc.driver_probs["expected_rank"].to_numpy(dtype=np.float64)
        gb_key: str | list[str] = gcols[0] if len(gcols) == 1 else gcols
        for keys, idx in test_df.groupby(gb_key, sort=False).groups.items():
            sub = test_df.loc[idx]
            yr = int(keys[0]) if ("year" in gcols and isinstance(keys, tuple)) else (int(keys) if "year" in gcols else None)
            fc = self.simulate_weekend(sub, target_year=yr, n_sims=self.predict_n_sims, rng=rng)
            preds[test_df.index.get_indexer(idx)] = fc.driver_probs["expected_rank"].to_numpy(dtype=np.float64)
        return preds

    def get_diagnostics(self) -> dict[str, Any]:
        return dict(self.diagnostics_)

    def get_feature_summary(self) -> dict[str, Any]:
        return dict(self.horseshoe_summary_)

    def get_interaction_summary(self) -> dict[str, Any]:
        return dict(self.interaction_summary_)
