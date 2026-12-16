"""Hierarchical / Interaction Pooled Models across circuits with track-layout interactions."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from f1_predictor.config import (
    BASE_QUALI_FEATURES,
    BASE_RACE_FEATURES,
    POST_QUALI_RACE_FEATURES,
)
from f1_predictor.features.hierarchical import apply_teammate_practice_imputation
from f1_predictor.models.within_track import (
    TargetTransform,
    compute_rankit_targets,
    invert_rankit_predictions,
)

RegularizerKind = Literal["ridge", "elasticnet"]
TargetKind = Literal["quali", "race", "race_post_quali"]

# Domain-grounded (track_layout_feature, driver_delta_feature) interaction pairs
INTERACTION_PAIRS_QUALI: list[tuple[str, str]] = [
    ("pct_slow_corners", "slow_corner_delta"),
    ("pct_medium_corners", "medium_corner_delta"),
    ("pct_fast_corners", "fast_corner_delta"),
    ("straight_fraction", "top_speed_delta"),
    ("straight_fraction", "speed_trap_delta"),
    ("corners_per_km", "quali_pace_delta"),
]

INTERACTION_PAIRS_RACE: list[tuple[str, str]] = [
    ("pct_slow_corners", "slow_corner_delta"),
    ("pct_medium_corners", "medium_corner_delta"),
    ("pct_fast_corners", "fast_corner_delta"),
    ("straight_fraction", "top_speed_delta"),
    ("straight_fraction", "speed_trap_delta"),
    ("corners_per_km", "long_run_pace_delta"),
    ("pct_fast_corners", "tire_deg_slope_delta"),
]

# Post-Qualifying Sunday Race: starting grid stickiness depends strongly on circuit layout
# (e.g., Monaco high corners_per_km / slow corners vs. Monza high straight_fraction overtaking).
INTERACTION_PAIRS_RACE_POST_QUALI: list[tuple[str, str]] = [
    ("corners_per_km", "grid_position"),
    ("pct_slow_corners", "grid_position"),
    ("straight_fraction", "top_speed_delta"),
    ("pct_fast_corners", "tire_deg_slope_delta"),
    ("corners_per_km", "long_run_pace_delta"),
    ("pct_slow_corners", "slow_corner_delta"),
    ("pct_fast_corners", "fast_corner_delta"),
]


def interaction_col_name(track_col: str, driver_col: str) -> str:
    return f"{track_col}__x__{driver_col}"


class PooledInteractionModel:
    """Unified model across all circuits incorporating track-layout × driver-delta interactions.

    Shares statistical strength across the full calendar while capturing circuit-specific
    sensitivity (e.g., slow_corner_delta weighted heavily when pct_slow_corners is high at
    Monaco; top_speed_delta weighted heavily when straight_fraction is high at Monza).
    """

    def __init__(
        self,
        target_kind: TargetKind = "quali",
        regularizer: RegularizerKind = "ridge",
        base_features: Sequence[str] | None = None,
        interaction_pairs: Sequence[tuple[str, str]] | None = None,
        target_transform: TargetTransform = "raw",
        random_state: int = 42,
    ) -> None:
        self.target_kind = target_kind
        self.regularizer = regularizer
        if base_features is not None:
            self.base_features = list(base_features)
        elif target_kind == "quali":
            self.base_features = list(BASE_QUALI_FEATURES)
        elif target_kind == "race_post_quali":
            self.base_features = list(POST_QUALI_RACE_FEATURES)
        else:
            self.base_features = list(BASE_RACE_FEATURES)

        if interaction_pairs is not None:
            self.interaction_pairs = list(interaction_pairs)
        elif target_kind == "quali":
            self.interaction_pairs = list(INTERACTION_PAIRS_QUALI)
        elif target_kind == "race_post_quali":
            self.interaction_pairs = list(INTERACTION_PAIRS_RACE_POST_QUALI)
        else:
            self.interaction_pairs = list(INTERACTION_PAIRS_RACE)
        self.target_col = "quali_time_delta" if target_kind == "quali" else "race_position"
        self.target_transform = target_transform
        self.random_state = random_state

        self.pipeline_: Pipeline | None = None
        self.design_cols_: list[str] = []
        self.track_means_: dict[str, float] = {}

    def _resolve_driver_series(
        self,
        df: pd.DataFrame,
        col: str,
        *,
        allow_grid_fallback: bool,
    ) -> pd.Series | None:
        if col == "grid_position":
            has_grid = (
                "grid_position" in df.columns
                and pd.to_numeric(df["grid_position"], errors="coerce").notna().any()
            )
            if has_grid:
                g = pd.to_numeric(df["grid_position"], errors="coerce")
                if "quali_position" in df.columns:
                    return g.combine_first(pd.to_numeric(df["quali_position"], errors="coerce"))
                return g
            if allow_grid_fallback and "quali_position" in df.columns:
                return pd.to_numeric(df["quali_position"], errors="coerce")
            return None

        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce")
        return None

    def _build_design_matrix(self, df: pd.DataFrame, *, fit_mode: bool = False) -> pd.DataFrame:
        mat = pd.DataFrame(index=df.index)
        for col in self.base_features:
            s = self._resolve_driver_series(df, col, allow_grid_fallback=not fit_mode)
            mat[col] = s if s is not None else np.nan

        for t_col, d_col in self.interaction_pairs:
            cname = interaction_col_name(t_col, d_col)
            d_vals = self._resolve_driver_series(df, d_col, allow_grid_fallback=True)
            if t_col in df.columns and d_vals is not None:
                t_vals = pd.to_numeric(df[t_col], errors="coerce")
                if fit_mode:
                    t_mean = float(t_vals.mean(skipna=True)) if t_vals.notna().any() else 0.0
                    self.track_means_[t_col] = t_mean
                else:
                    t_mean = self.track_means_.get(t_col, 0.0)
                # Center track layout feature so base weights represent average-track sensitivity
                # and interaction weights represent pure circuit-deviation sensitivity!
                mat[cname] = (t_vals - t_mean) * d_vals
            else:
                mat[cname] = np.nan
        return mat

    def fit(self, df: pd.DataFrame) -> "PooledInteractionModel":
        work = apply_teammate_practice_imputation(df, self.base_features)
        train = work.dropna(subset=[self.target_col]).copy()
        if len(train) == 0:
            raise ValueError(f"No training rows with non-null target '{self.target_col}'.")

        use_rankit = self.target_transform == "rankit" and self.target_col == "race_position"
        y_target = (
            compute_rankit_targets(train, self.target_col)
            if use_rankit
            else train[self.target_col].to_numpy(dtype=float)
        )
        train["_fit_target"] = y_target
        train = train.dropna(subset=["_fit_target"]).copy()

        X = self._build_design_matrix(train, fit_mode=True)
        valid_cols = [c for c in X.columns if X[c].notna().any()]
        if not valid_cols:
            raise ValueError("No valid features available to fit PooledInteractionModel.")
        self.design_cols_ = valid_cols

        if self.regularizer == "ridge":
            reg = RidgeCV(alphas=np.logspace(0.0, 4.0, 33))
        elif self.regularizer == "elasticnet":
            reg = ElasticNetCV(
                l1_ratio=[0.15, 0.35, 0.55, 0.75, 0.95],
                alphas=np.logspace(-1.5, 2.0, 25),
                cv=3,
                max_iter=20000,
                tol=1e-3,
                random_state=self.random_state,
            )
        else:
            raise ValueError(f"Unknown regularizer: {self.regularizer}")

        self.pipeline_ = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("regressor", reg),
            ]
        )
        self.pipeline_.fit(X[self.design_cols_], train["_fit_target"].to_numpy(dtype=float))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.pipeline_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        work = apply_teammate_practice_imputation(df, self.base_features)
        X = self._build_design_matrix(work, fit_mode=False)
        X = X.reindex(columns=self.design_cols_)
        preds = self.pipeline_.predict(X)
        if getattr(self, "target_transform", "raw") == "rankit" and self.target_col == "race_position":
            preds = invert_rankit_predictions(work, preds)
        return preds

    def predict_ranking(self, weekend_df: pd.DataFrame) -> pd.DataFrame:
        out = weekend_df[["Driver", "Team"]].copy() if "Team" in weekend_df.columns else weekend_df[["Driver"]].copy()
        scores = self.predict(weekend_df)
        score_col = "pred_quali_delta" if self.target_kind == "quali" else "pred_race_score"
        rank_col = "pred_quali_pos" if self.target_kind == "quali" else "pred_race_pos"
        out[score_col] = scores
        out = out.sort_values(score_col, ascending=True).reset_index(drop=True)
        out[rank_col] = np.arange(1, len(out) + 1)
        return out

    def get_coefficients(self) -> pd.Series:
        """Return standardized coefficients across base and interaction terms."""
        if self.pipeline_ is None:
            raise RuntimeError("Model is not fitted.")
        coef = self.pipeline_.named_steps["regressor"].coef_
        return pd.Series(coef, index=self.design_cols_, name="pooled_coef").sort_values(
            key=lambda s: s.abs(), ascending=False
        )

    def effective_circuit_weights(self, track_fingerprint: dict[str, float]) -> pd.Series:
        """Compute implied raw-unit sensitivity of each driver feature at a given circuit layout.

        For a driver feature d appearing in interaction (t, d):
            effective_slope(d | circuit) = beta_d / std_d + sum_t [beta_{t x d} / std_{t x d} * (t_circuit - mean_t)]
        """
        if self.pipeline_ is None:
            raise RuntimeError("Model is not fitted.")

        scaler: StandardScaler = self.pipeline_.named_steps["scaler"]
        reg = self.pipeline_.named_steps["regressor"]
        scales = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
        raw_coefs = dict(zip(self.design_cols_, reg.coef_ / scales))

        eff: dict[str, float] = {}
        for d_col in self.base_features:
            if d_col in raw_coefs:
                eff[d_col] = float(raw_coefs[d_col])

        for t_col, d_col in self.interaction_pairs:
            cname = interaction_col_name(t_col, d_col)
            if cname in raw_coefs and t_col in track_fingerprint and np.isfinite(track_fingerprint[t_col]):
                t_centered = float(track_fingerprint[t_col]) - self.track_means_.get(t_col, 0.0)
                eff[d_col] = eff.get(d_col, 0.0) + float(raw_coefs[cname]) * t_centered

        return pd.Series(eff, name="effective_slope").sort_values(
            key=lambda s: s.abs(), ascending=False
        )

    def save(self, path: Path | str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path | str) -> "PooledInteractionModel":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}")
        return obj
