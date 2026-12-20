"""Mixed-Effects GBDT (GPBoost) with nested F1 random effects and TreeSHAP auditing.

Separates crossed/nested linear random effects:
    b_i = b_{lineage} + b_{lineage x season} + b_{driver}
from heavily regularized shallow GBDT fixed effects f(X_i):
    y_i = f(X_i) + b_i + eps_i

Strict causality guarantees:
- Practice feature imputation borrows strictly from the contemporaneous same-weekend
  teammate via `apply_teammate_practice_imputation`, followed by median imputation fit
  strictly on `train_df`.
- Hyperparameter selection (`max_depth` in {2, 3}, early-stopped `num_boost_round`) uses
  strictly chronological inner validation inside `train_df` (most recent training year
  when >=2 years are available, else final chronological rounds of the single year).
- At predict time, unseen seasons (e.g., `mclaren_2025`) and new entrants (e.g.,
  `cadillac_2026`) shrink cleanly to zero random effect while retaining any known
  crossed random effects (legacy lineage or driver skill) and fixed-effect predictions.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import gpboost as gpb
import numpy as np
import pandas as pd
import shap

from f1_predictor.config import (
    BASE_QUALI_FEATURES,
    BASE_RACE_FEATURES,
    POST_QUALI_RACE_FEATURES,
    TRACK_LAYOUT_FEATURES,
)
from f1_predictor.features.hierarchical import (
    apply_teammate_practice_imputation,
    compute_hierarchical_features,
    ensure_round_num_column,
    resolve_constructor_lineage,
)
from f1_predictor.models.within_track import (
    TargetKind,
    TargetTransform,
    compute_rankit_targets,
    invert_rankit_predictions,
)

logger = logging.getLogger(__name__)

DEFAULT_QUALI_CLIP_SECONDS = 3.5

GROUP_COL_NAMES: tuple[str, str, str] = (
    "constructor_lineage_id",
    "constructor_lineage_season",
    "driver_id",
)


def _hierarchical_prior_features(target_kind: TargetKind) -> list[str]:
    prefix = "quali_" if target_kind == "quali" else "race_"
    return [
        f"{prefix}constructor_rolling_form",
        f"{prefix}driver_within_constructor_offset",
        f"{prefix}hierarchical_prior_score",
    ]


def default_gpboost_features(
    target_kind: TargetKind,
    *,
    include_rolling_priors: bool = True,
) -> list[str]:
    """Return canonical fixed-effect feature list for GPBoost."""
    if target_kind == "quali":
        base = list(BASE_QUALI_FEATURES)
    elif target_kind == "race_post_quali":
        base = list(POST_QUALI_RACE_FEATURES)
    else:
        base = list(BASE_RACE_FEATURES)
    cols = base + list(TRACK_LAYOUT_FEATURES)
    if include_rolling_priors:
        cols.extend(_hierarchical_prior_features(target_kind))
    # Preserve order while deduplicating
    return list(dict.fromkeys(cols))


def _resolve_race_classified_mask(df: pd.DataFrame) -> pd.Series:
    """Identify classified finishers robustly across FastF1/OpenF1 schemas."""
    pos_ok = (
        pd.to_numeric(df["race_position"], errors="coerce").notna()
        if "race_position" in df.columns
        else pd.Series(False, index=df.index, dtype=bool)
    )
    if "race_status" in df.columns:
        raw_status = df["race_status"]
        st = raw_status.fillna("").astype(str).str.strip().str.upper()
        has_status = raw_status.notna() & (st != "") & (st != "NAN") & (st != "NONE")
        is_dns = st.isin({"DNS", "DID NOT START", "WD", "WITHDRAWN"})
        status_cls = (
            st.isin({"FINISHED", "CLASSIFIED"})
            | st.str.startswith("+")
            | st.str.contains("LAP", na=False)
        )
        inferred_cls = pd.Series(np.where(has_status, status_cls, pos_ok), index=df.index, dtype=bool)
    else:
        is_dns = pd.Series(False, index=df.index, dtype=bool)
        inferred_cls = pos_ok.copy()

    if "race_classified" in df.columns:
        rc = df["race_classified"]
        has_rc = rc.notna()
        explicit_cls = rc.fillna(False).astype(bool)
        is_classified = pd.Series(np.where(has_rc, explicit_cls, inferred_cls), index=df.index, dtype=bool)
    else:
        is_classified = inferred_cls

    return is_classified & (~is_dns) & pos_ok


def build_group_data_matrix(
    df: pd.DataFrame,
    *,
    include_season: bool = True,
) -> np.ndarray:
    """Build `(n, 3)` (or `(n, 2)`) string array of crossed/nested random-effect group IDs.

    Columns: `[constructor_lineage_id, constructor_lineage_season, driver_id]` when
    `include_season=True`, or `[constructor_lineage_id, driver_id]` when `include_season=False`
    (used when training data spans only a single season, where lineage and lineage×season
    are mathematically identical/collinear).
    Missing teams receive unique per-driver `unknown_{driver}` IDs (never pooled).
    """
    n = len(df)
    n_cols = 3 if include_season else 2
    if n == 0:
        return np.empty((0, n_cols), dtype=object)

    teams = df["Team"].tolist() if "Team" in df.columns else [None] * n
    drivers = df["Driver"].tolist() if "Driver" in df.columns else [None] * n
    years = df["year"].tolist() if "year" in df.columns else [0] * n
    has_lineage_col = "constructor_lineage_id" in df.columns
    existing_lineages = df["constructor_lineage_id"].tolist() if has_lineage_col else [None] * n

    group_arr = np.empty((n, n_cols), dtype=object)
    for i in range(n):
        raw_drv = drivers[i]
        if raw_drv is None or pd.isna(raw_drv) or not str(raw_drv).strip():
            drv_id = f"unknown_driver_{i}"
        else:
            drv_id = str(raw_drv).strip()

        existing = existing_lineages[i]
        if existing is not None and not pd.isna(existing) and str(existing).strip():
            lin = str(existing).strip()
            if lin.lower() in {"nan", "none", "null", "unknown"}:
                lin, _ = resolve_constructor_lineage(teams[i], drv_id)
        else:
            lin, _ = resolve_constructor_lineage(teams[i], drv_id)

        if lin.startswith("unknown_") and len(lin) == len("unknown_"):
            lin = f"unknown_{drv_id}"

        group_arr[i, 0] = lin
        if include_season:
            raw_yr = years[i]
            try:
                yr_str = str(int(raw_yr)) if (raw_yr is not None and not pd.isna(raw_yr)) else "unknown_yr"
            except (TypeError, ValueError):
                yr_str = str(raw_yr).strip() or "unknown_yr"
            group_arr[i, 1] = f"{lin}_{yr_str}"
            group_arr[i, 2] = drv_id
        else:
            group_arr[i, 1] = drv_id

    return group_arr


def _extract_raw_feature_matrix(
    df: pd.DataFrame,
    cols: Sequence[str],
    *,
    allow_grid_fallback: bool,
) -> pd.DataFrame:
    mat = pd.DataFrame(index=df.index)
    for c in cols:
        if c == "grid_position":
            has_grid = (
                "grid_position" in df.columns
                and pd.to_numeric(df["grid_position"], errors="coerce").notna().any()
            )
            if has_grid:
                g = pd.to_numeric(df["grid_position"], errors="coerce")
                if "quali_position" in df.columns:
                    mat[c] = g.combine_first(pd.to_numeric(df["quali_position"], errors="coerce"))
                else:
                    mat[c] = g
            elif allow_grid_fallback and "quali_position" in df.columns:
                mat[c] = pd.to_numeric(df["quali_position"], errors="coerce")
            else:
                mat[c] = np.nan
        elif c in df.columns:
            mat[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            mat[c] = np.nan
    return mat


def _split_inner_chronological(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, str] | None:
    """Create strictly causal inner train/validation index split inside `train_df`."""
    n = len(df)
    if n < 30 or "year" not in df.columns:
        return None

    years = pd.to_numeric(df["year"], errors="coerce")
    uniq_years = sorted(int(y) for y in years.dropna().unique())
    if len(uniq_years) >= 2:
        val_year = uniq_years[-1]
        tr_idx = np.flatnonzero(years.to_numpy() < val_year)
        va_idx = np.flatnonzero(years.to_numpy() == val_year)
        if len(tr_idx) >= 15 and len(va_idx) >= 10:
            return tr_idx, va_idx, f"year<{val_year} -> val={val_year}"

    rounds = ensure_round_num_column(df).to_numpy(dtype=int)
    uniq_rounds = sorted(int(r) for r in np.unique(rounds))
    if len(uniq_rounds) >= 4:
        cut = max(2, int(round(0.70 * len(uniq_rounds))))
        cut = min(cut, len(uniq_rounds) - 1)
        val_start_round = uniq_rounds[cut]
        tr_idx = np.flatnonzero(rounds < val_start_round)
        va_idx = np.flatnonzero(rounds >= val_start_round)
        if len(tr_idx) >= 15 and len(va_idx) >= 10:
            yr_lbl = str(uniq_years[0]) if uniq_years else "single"
            return tr_idx, va_idx, f"{yr_lbl} round<{val_start_round} -> round>={val_start_round}"

    return None


@dataclass
class FoldShapData:
    """Aligned TreeSHAP arrays for a single causal evaluation fold."""

    year: int
    feature_names: list[str]
    shap_values: np.ndarray  # (n, p)
    shap_interaction_values: np.ndarray  # (n, p, p)
    X_values: np.ndarray  # (n, p) imputed values actually fed to booster
    observed_mask: np.ndarray  # (n, p) True where raw feature (post teammate borrow) was finite
    expected_value: float
    max_abs_additivity_error: float


class GPBoostMixedEffectsModel:
    """GPBoost linear mixed-effects + regularized shallow GBDT model for F1 rankings."""

    def __init__(
        self,
        target_kind: TargetKind = "quali",
        *,
        include_rolling_priors: bool = True,
        feature_cols: Sequence[str] | None = None,
        target_transform: TargetTransform | None = None,
        train_on_classified_only: bool = True,
        quali_clip_seconds: float = DEFAULT_QUALI_CLIP_SECONDS,
        max_depth_candidates: Sequence[int] = (2, 3),
        learning_rate: float = 0.03,
        min_data_in_leaf: int = 25,
        lambda_l2: float = 10.0,
        feature_fraction: float = 0.8,
        bagging_fraction: float = 1.0,
        bagging_freq: int = 0,
        max_boost_round: int = 400,
        early_stopping_rounds: int = 30,
        min_boost_round: int = 1,
        random_state: int = 42,
    ) -> None:
        self.target_kind: TargetKind = target_kind
        self.target_col = "quali_time_delta" if target_kind == "quali" else "race_position"
        self.include_rolling_priors = bool(include_rolling_priors)
        self.feature_cols_spec = (
            list(feature_cols)
            if feature_cols is not None
            else default_gpboost_features(target_kind, include_rolling_priors=include_rolling_priors)
        )
        if target_transform is None:
            self.target_transform: TargetTransform = "rankit" if target_kind != "quali" else "raw"
        else:
            self.target_transform = target_transform
        self.train_on_classified_only = bool(train_on_classified_only)
        self.quali_clip_seconds = float(quali_clip_seconds)
        self.max_depth_candidates = tuple(int(d) for d in max_depth_candidates)
        self.learning_rate = float(learning_rate)
        self.min_data_in_leaf = int(min_data_in_leaf)
        self.lambda_l2 = float(lambda_l2)
        self.feature_fraction = float(feature_fraction)
        self.bagging_fraction = float(bagging_fraction)
        self.bagging_freq = int(bagging_freq)
        self.max_boost_round = int(max_boost_round)
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.min_boost_round = int(min_boost_round)
        self.random_state = int(random_state)

        self.feature_cols_: list[str] = []
        self.medians_: pd.Series = pd.Series(dtype=float)
        self.use_season_group_: bool = True
        self.gp_model_: gpb.GPModel | None = None
        self.booster_: gpb.Booster | None = None
        self.selected_params_: dict[str, Any] = {}
        self.tuning_history_: list[dict[str, Any]] = []
        self.variance_components_: dict[str, float] = {}

    def _ensure_hierarchical_cols(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.include_rolling_priors:
            return df
        needed = _hierarchical_prior_features(self.target_kind)
        if all(c in df.columns for c in needed):
            return df
        return compute_hierarchical_features(df)

    def _effective_min_data_in_leaf(self, n_rows: int) -> int:
        if n_rows >= 100:
            return self.min_data_in_leaf
        return min(self.min_data_in_leaf, max(3, n_rows // 10))

    def _make_booster_params(self, *, max_depth: int, n_rows: int) -> dict[str, Any]:
        num_leaves = max(2, min(2 ** int(max_depth), max(2, n_rows // 4)))
        return {
            "objective": "regression_l2",
            "metric": "rmse",
            "learning_rate": self.learning_rate,
            "max_depth": int(max_depth),
            "num_leaves": int(num_leaves),
            "min_data_in_leaf": self._effective_min_data_in_leaf(n_rows),
            "lambda_l2": self.lambda_l2,
            "feature_fraction": self.feature_fraction,
            "bagging_fraction": 1.0,
            "bagging_freq": 0,
            "seed": self.random_state,
            "feature_fraction_seed": self.random_state + 1,
            "bagging_seed": self.random_state + 2,
            "deterministic": True,
            "force_col_wise": True,
            "num_threads": 1,
            "verbose": -1,
        }

    def _prepare_features(
        self,
        df: pd.DataFrame,
        cols: Sequence[str],
        *,
        medians: pd.Series | None,
        allow_grid_fallback: bool,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Run same-weekend teammate borrowing + train-only median imputation."""
        work = self._ensure_hierarchical_cols(df)
        work = apply_teammate_practice_imputation(work, cols)
        raw_mat = _extract_raw_feature_matrix(work, cols, allow_grid_fallback=allow_grid_fallback)
        obs_mask = raw_mat.notna() & np.isfinite(raw_mat.to_numpy(dtype=float))
        if medians is None:
            fit_medians = raw_mat.median(skipna=True).fillna(0.0)
        else:
            fit_medians = medians.reindex(cols).fillna(0.0)
        filled = raw_mat.fillna(fit_medians).astype(float)
        return filled, obs_mask

    def _extract_variance_components(
        self,
        gp_model: gpb.GPModel,
        *,
        include_season: bool,
    ) -> dict[str, float]:
        cov_df = gp_model.get_cov_pars()
        row = cov_df.iloc[0] if isinstance(cov_df, pd.DataFrame) else cov_df
        err_var = float(row.get("Error_var", np.nan))
        lin_var = float(row.get("Group_1", 0.0))
        if include_season:
            lin_yr_var = float(row.get("Group_2", 0.0))
            drv_var = float(row.get("Group_3", 0.0))
        else:
            lin_yr_var = 0.0
            drv_var = float(row.get("Group_2", 0.0))
        re_total = max(0.0, lin_var) + max(0.0, lin_yr_var) + max(0.0, drv_var)
        total = max(0.0, err_var) + re_total
        return {
            "error_var": round(err_var, 6),
            "constructor_lineage_id_var": round(lin_var, 6),
            "constructor_lineage_season_var": round(lin_yr_var, 6),
            "driver_var": round(drv_var, 6),
            "random_effect_total_var": round(re_total, 6),
            "total_residual_var": round(total, 6),
            "share_re_constructor_legacy": round(lin_var / re_total, 4) if re_total > 1e-12 else 0.0,
            "share_re_constructor_season": round(lin_yr_var / re_total, 4) if re_total > 1e-12 else 0.0,
            "share_re_driver": round(drv_var / re_total, 4) if re_total > 1e-12 else 0.0,
            "share_total_random_effects": round(re_total / total, 4) if total > 1e-12 else 0.0,
            "include_season_group": bool(include_season),
        }

    def fit(self, df: pd.DataFrame) -> "GPBoostMixedEffectsModel":
        work = self._ensure_hierarchical_cols(df).copy()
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
                train[self.target_col].to_numpy(dtype=float),
                -self.quali_clip_seconds,
                self.quali_clip_seconds,
            )
        elif self.target_transform == "rankit":
            y_all = compute_rankit_targets(train, self.target_col)
        else:
            y_all = train[self.target_col].to_numpy(dtype=float)

        valid_y = np.isfinite(y_all)
        train = train.loc[valid_y].copy().reset_index(drop=True)
        y_all = y_all[valid_y]

        # Teammate borrow strictly inside train_df before inspecting column availability
        train_imp = apply_teammate_practice_imputation(train, self.feature_cols_spec)
        raw_all = _extract_raw_feature_matrix(train_imp, self.feature_cols_spec, allow_grid_fallback=False)
        self.feature_cols_ = [c for c in self.feature_cols_spec if raw_all[c].notna().any()]
        if not self.feature_cols_:
            raise ValueError("No non-null fixed-effect features available to fit GPBoostMixedEffectsModel.")

        n_train_years = int(train["year"].nunique()) if "year" in train.columns else 1
        self.use_season_group_ = n_train_years >= 2
        group_all = build_group_data_matrix(train, include_season=self.use_season_group_)

        # Strict chronological inner validation inside train_df
        split = _split_inner_chronological(train)
        self.tuning_history_ = []
        best_choice: tuple[float, int, int] | None = None

        if split is not None:
            tr_idx, va_idx, split_desc = split
            tr_df = train.iloc[tr_idx]
            va_df = train.iloc[va_idx]
            X_tr_df, _ = self._prepare_features(tr_df, self.feature_cols_, medians=None, allow_grid_fallback=False)
            inner_med = X_tr_df.median(skipna=True).fillna(0.0)
            X_va_df, _ = self._prepare_features(va_df, self.feature_cols_, medians=inner_med, allow_grid_fallback=True)
            y_tr = y_all[tr_idx]
            y_va = y_all[va_idx]
            use_cv_season = bool(tr_df["year"].nunique() >= 2) if "year" in tr_df.columns else False
            g_tr = build_group_data_matrix(tr_df, include_season=use_cv_season)
            g_va = build_group_data_matrix(va_df, include_season=use_cv_season)
            # Only validate with GPModel random effects when inner_val is an unseen future season;
            # on single-year fallback splits, same-season REs absorb in-season signal and collapse trees to 1 round.
            is_cross_year_val = (
                "year" in tr_df.columns
                and "year" in va_df.columns
                and int(va_df["year"].min()) > int(tr_df["year"].max())
            )
            use_gp_val = bool(is_cross_year_val)

            for depth in self.max_depth_candidates:
                params = self._make_booster_params(max_depth=depth, n_rows=len(tr_idx))
                gp_cv = gpb.GPModel(group_data=g_tr, likelihood="gaussian")
                gp_cv.set_prediction_data(group_data_pred=g_va)
                dtr = gpb.Dataset(
                    X_tr_df.to_numpy(dtype=float),
                    label=y_tr,
                    feature_name=list(self.feature_cols_),
                    free_raw_data=False,
                )
                dva = gpb.Dataset(
                    X_va_df.to_numpy(dtype=float),
                    label=y_va,
                    reference=dtr,
                    free_raw_data=False,
                )
                bst_cv = gpb.train(
                    params=params,
                    train_set=dtr,
                    gp_model=gp_cv,
                    num_boost_round=self.max_boost_round,
                    valid_sets=[dva],
                    use_gp_model_for_validation=use_gp_val,
                    verbose_eval=False,
                    callbacks=[
                        gpb.early_stopping(self.early_stopping_rounds, verbose=False),
                    ],
                )
                val_rmse = float(bst_cv.best_score["valid_0"]["rmse"])
                best_iter = max(self.min_boost_round, int(bst_cv.best_iteration or self.min_boost_round))
                self.tuning_history_.append(
                    {
                        "max_depth": int(depth),
                        "num_leaves": int(params["num_leaves"]),
                        "best_iteration": best_iter,
                        "val_rmse": round(val_rmse, 6),
                        "split": split_desc,
                        "use_gp_model_for_validation": use_gp_val,
                        "include_season_group_cv": use_cv_season,
                    }
                )
                if best_choice is None or val_rmse < best_choice[0]:
                    best_choice = (val_rmse, int(depth), best_iter)

            assert best_choice is not None
            _, chosen_depth, chosen_rounds = best_choice
            chosen_split_desc = split_desc
            chosen_val_rmse: float | None = best_choice[0]
        else:
            chosen_depth = int(self.max_depth_candidates[0])
            chosen_rounds = min(60, self.max_boost_round)
            chosen_split_desc = "none_fallback"
            chosen_val_rmse = None

        # Final refit on all of train_df using train-only medians and selected hyperparams
        raw_final = raw_all[self.feature_cols_]
        self.medians_ = raw_final.median(skipna=True).fillna(0.0)
        X_all = raw_final.fillna(self.medians_).astype(float)

        final_params = self._make_booster_params(max_depth=chosen_depth, n_rows=len(train))
        self.gp_model_ = gpb.GPModel(group_data=group_all, likelihood="gaussian")
        dtrain = gpb.Dataset(
            X_all.to_numpy(dtype=float),
            label=y_all,
            feature_name=list(self.feature_cols_),
            free_raw_data=False,
        )
        self.booster_ = gpb.train(
            params=final_params,
            train_set=dtrain,
            gp_model=self.gp_model_,
            num_boost_round=chosen_rounds,
            verbose_eval=False,
        )
        self.selected_params_ = {
            "max_depth": chosen_depth,
            "num_leaves": int(final_params["num_leaves"]),
            "num_boost_round": chosen_rounds,
            "min_data_in_leaf": int(final_params["min_data_in_leaf"]),
            "learning_rate": self.learning_rate,
            "lambda_l2": self.lambda_l2,
            "feature_fraction": self.feature_fraction,
            "bagging_fraction": 1.0,
            "bagging_freq": 0,
            "include_season_group": bool(self.use_season_group_),
            "inner_val_split": chosen_split_desc,
            "inner_val_rmse": round(chosen_val_rmse, 6) if chosen_val_rmse is not None else None,
            "n_train_rows": int(len(train)),
            "n_features": int(len(self.feature_cols_)),
        }
        self.variance_components_ = self._extract_variance_components(
            self.gp_model_,
            include_season=self.use_season_group_,
        )
        return self

    def predict_components(self, df: pd.DataFrame) -> dict[str, Any]:
        """Return fixed-effect, random-effect, latent, response predictions, and imputed matrix."""
        if self.booster_ is None or self.gp_model_ is None:
            raise RuntimeError("GPBoostMixedEffectsModel must be fitted before predict().")
        if len(df) == 0:
            empty = np.array([], dtype=float)
            n_cols = 3 if self.use_season_group_ else 2
            return {
                "fixed_effect": empty,
                "random_effect_mean": empty,
                "latent_pred": empty,
                "response_pred": empty,
                "fixed_response_pred": empty,
                "X_imputed": pd.DataFrame(columns=self.feature_cols_),
                "observed_mask": pd.DataFrame(columns=self.feature_cols_, dtype=bool),
                "group_data": np.empty((0, n_cols), dtype=object),
            }

        work = self._ensure_hierarchical_cols(df)
        X_imp, obs_mask = self._prepare_features(
            work,
            self.feature_cols_,
            medians=self.medians_,
            allow_grid_fallback=True,
        )
        group_pred = build_group_data_matrix(work, include_season=self.use_season_group_)
        pred_dict = self.booster_.predict(
            data=X_imp.to_numpy(dtype=float),
            group_data_pred=group_pred,
            pred_latent=True,
        )
        fixed = np.asarray(pred_dict["fixed_effect"], dtype=float)
        rand = np.asarray(pred_dict["random_effect_mean"], dtype=float)
        latent = fixed + rand
        if self.target_transform == "rankit" and self.target_col == "race_position":
            response = invert_rankit_predictions(work, latent)
            fixed_response = invert_rankit_predictions(work, fixed)
        else:
            response = latent.copy()
            fixed_response = fixed.copy()

        return {
            "fixed_effect": fixed,
            "random_effect_mean": rand,
            "latent_pred": latent,
            "response_pred": response,
            "fixed_response_pred": fixed_response,
            "X_imputed": X_imp,
            "observed_mask": obs_mask,
            "group_data": group_pred,
        }

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.predict_components(df)["response_pred"]

    def explain_shap_fold(self, df: pd.DataFrame, *, year: int) -> FoldShapData:
        """Compute exact TreeSHAP main and pairwise interaction values on the GBDT component."""
        if self.booster_ is None:
            raise RuntimeError("GPBoostMixedEffectsModel must be fitted before explain_shap_fold().")
        comps = self.predict_components(df)
        X_imp: pd.DataFrame = comps["X_imputed"]
        obs_mask: pd.DataFrame = comps["observed_mask"]
        X_np = X_imp.to_numpy(dtype=float)
        fixed = comps["fixed_effect"]

        explainer = shap.TreeExplainer(self.booster_)
        sv = np.asarray(explainer.shap_values(X_np), dtype=float)
        siv = np.asarray(explainer.shap_interaction_values(X_np), dtype=float)
        ev = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        recon = sv.sum(axis=1) + ev
        max_err = float(np.max(np.abs(recon - fixed))) if len(recon) > 0 else 0.0

        return FoldShapData(
            year=int(year),
            feature_names=list(self.feature_cols_),
            shap_values=sv,
            shap_interaction_values=siv,
            X_values=X_np,
            observed_mask=obs_mask.to_numpy(dtype=bool),
            expected_value=ev,
            max_abs_additivity_error=max_err,
        )


def _linear_r2(x: np.ndarray, y: np.ndarray) -> float | None:
    """Compute linear OLS R^2 of `y` on `x`, clamped cleanly to [0, 1]."""
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 5:
        return None
    xv = x[mask]
    yv = y[mask]
    if float(np.std(xv)) < 1e-12:
        return None
    if float(np.std(yv)) < 1e-12:
        return 1.0
    corr = float(np.corrcoef(xv, yv)[0, 1])
    if not math.isfinite(corr):
        return None
    return float(np.clip(corr * corr, 0.0, 1.0))


def _direction_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 5:
        return None
    xv = x[mask]
    yv = y[mask]
    if float(np.std(xv)) < 1e-12 or float(np.std(yv)) < 1e-12:
        return None
    r = float(np.corrcoef(xv, yv)[0, 1])
    return round(r, 4) if math.isfinite(r) else None


def _binned_dependence(x: np.ndarray, y: np.ndarray, *, max_bins: int = 8) -> list[dict[str, float]]:
    mask = np.isfinite(x) & np.isfinite(y)
    xv = x[mask]
    yv = y[mask]
    if len(xv) < 12 or float(np.std(xv)) < 1e-12:
        return []
    quantiles = np.linspace(0.0, 1.0, max_bins + 1)
    edges = np.unique(np.quantile(xv, quantiles))
    if len(edges) < 3:
        return []
    bins: list[dict[str, float]] = []
    for k in range(len(edges) - 1):
        lo, hi = float(edges[k]), float(edges[k + 1])
        if k == len(edges) - 2:
            bm = (xv >= lo) & (xv <= hi)
        else:
            bm = (xv >= lo) & (xv < hi)
        if int(bm.sum()) == 0:
            continue
        bins.append(
            {
                "x_mean": round(float(np.mean(xv[bm])), 4),
                "shap_mean": round(float(np.mean(yv[bm])), 4),
                "n": int(bm.sum()),
            }
        )
    return bins


def compute_shap_audit(
    fold_shaps: Sequence[FoldShapData],
    *,
    top_main: int = 12,
    top_interactions: int = 10,
) -> dict[str, Any]:
    """Aggregate exact TreeSHAP main effects, pairwise interactions, and non-linearity metrics.

    Aligns feature columns across expanding-window folds (features absent in an early
    training fold — e.g., `sprint_quali_pos` in 2022 — contribute 0.0 SHAP for that fold).
    """
    if not fold_shaps:
        return {
            "years": [],
            "n_rows": 0,
            "n_features": 0,
            "max_abs_additivity_error": 0.0,
            "top_features": [],
            "top_interactions": [],
            "all_features": [],
        }

    # Union of feature names preserving first-seen order
    union_feats: list[str] = []
    for fd in fold_shaps:
        for f in fd.feature_names:
            if f not in union_feats:
                union_feats.append(f)
    feat_to_idx = {f: idx for idx, f in enumerate(union_feats)}
    p = len(union_feats)

    total_n = sum(fd.shap_values.shape[0] for fd in fold_shaps)
    sv_all = np.zeros((total_n, p), dtype=float)
    siv_all = np.zeros((total_n, p, p), dtype=float)
    X_all = np.full((total_n, p), np.nan, dtype=float)
    obs_all = np.zeros((total_n, p), dtype=bool)
    max_err = 0.0

    cursor = 0
    for fd in fold_shaps:
        n_f = fd.shap_values.shape[0]
        if n_f == 0:
            continue
        col_map = [feat_to_idx[f] for f in fd.feature_names]
        col_arr = np.asarray(col_map, dtype=int)
        sv_all[cursor : cursor + n_f, col_arr] = fd.shap_values
        siv_all[cursor : cursor + n_f, col_arr[:, None], col_arr[None, :]] = fd.shap_interaction_values
        X_all[cursor : cursor + n_f, col_arr] = fd.X_values
        obs_all[cursor : cursor + n_f, col_arr] = fd.observed_mask
        max_err = max(max_err, float(fd.max_abs_additivity_error))
        cursor += n_f

    mean_abs_main = np.mean(np.abs(sv_all), axis=0)
    total_abs_shap = float(np.sum(mean_abs_main))

    main_rows: list[dict[str, Any]] = []
    for j, fname in enumerate(union_feats):
        xj = X_all[:, j]
        svj = sv_all[:, j]
        om = obs_all[:, j]
        r2_all = _linear_r2(xj, svj)
        r2_obs = _linear_r2(xj[om], svj[om]) if int(om.sum()) >= 15 else r2_all
        # Report both all-row and observed-only linearity so median imputation doesn't mimic cliffs
        main_rows.append(
            {
                "feature": fname,
                "mean_abs_shap": round(float(mean_abs_main[j]), 5),
                "share_of_total_abs_shap": round(float(mean_abs_main[j] / total_abs_shap), 4)
                if total_abs_shap > 1e-12
                else 0.0,
                "std_shap": round(float(np.std(svj)), 5),
                "corr_x_shap": _direction_corr(xj, svj),
                "r2_linear": round(r2_all, 4) if r2_all is not None else None,
                "nonlinearity_score": round(1.0 - r2_all, 4) if r2_all is not None else None,
                "r2_linear_observed": round(r2_obs, 4) if r2_obs is not None else None,
                "nonlinearity_observed": round(1.0 - r2_obs, 4) if r2_obs is not None else None,
                "n_observed": int(om.sum()),
            }
        )

    main_rows.sort(key=lambda d: d["mean_abs_shap"], reverse=True)
    top_main_rows = main_rows[:top_main]
    for k, row in enumerate(top_main_rows[:5]):
        j = feat_to_idx[row["feature"]]
        row["dependence_bins"] = _binned_dependence(X_all[:, j], sv_all[:, j], max_bins=8)

    # Off-diagonal pairwise interaction strength: i < j
    inter_rows: list[dict[str, Any]] = []
    for i in range(p):
        for j in range(i + 1, p):
            vals = siv_all[:, i, j]
            m_abs = float(np.mean(np.abs(vals)))
            if m_abs <= 1e-12:
                continue
            xi = X_all[:, i]
            xj = X_all[:, j]
            # Standardized product correlation hints at synergy sign
            si = float(np.nanstd(xi))
            sj = float(np.nanstd(xj))
            if si > 1e-12 and sj > 1e-12:
                prod = ((xi - float(np.nanmean(xi))) / si) * ((xj - float(np.nanmean(xj))) / sj)
                inter_corr = _direction_corr(prod, vals)
            else:
                inter_corr = None
            inter_rows.append(
                {
                    "feature_a": union_feats[i],
                    "feature_b": union_feats[j],
                    "mean_abs_interaction": round(m_abs, 5),
                    "mean_abs_interaction_total": round(2.0 * m_abs, 5),
                    "share_of_total_abs_shap": round((2.0 * m_abs) / total_abs_shap, 4)
                    if total_abs_shap > 1e-12
                    else 0.0,
                    "corr_prod_interaction": inter_corr,
                }
            )

    inter_rows.sort(key=lambda d: d["mean_abs_interaction"], reverse=True)

    return {
        "years": [int(fd.year) for fd in fold_shaps],
        "n_rows": int(total_n),
        "n_features": int(p),
        "total_mean_abs_shap": round(total_abs_shap, 5),
        "max_abs_additivity_error": float(max_err),
        "top_features": top_main_rows,
        "top_interactions": inter_rows[:top_interactions],
        "all_features": main_rows,
    }
