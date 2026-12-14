"""Regularized Within-Track Models (Ridge / ElasticNet per circuit on normalized deltas)."""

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

RegularizerKind = Literal["ridge", "elasticnet"]
TargetKind = Literal["quali", "race", "race_post_quali"]


def _make_pipeline(regularizer: RegularizerKind, random_state: int = 42) -> Pipeline:
    if regularizer == "ridge":
        reg = RidgeCV(alphas=np.logspace(0.0, 4.0, 33))
    elif regularizer == "elasticnet":
        reg = ElasticNetCV(
            l1_ratio=[0.15, 0.35, 0.55, 0.75, 0.95],
            alphas=np.logspace(-1.5, 2.0, 25),
            cv=3,
            max_iter=20000,
            tol=1e-3,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unknown regularizer: {regularizer}")

    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("regressor", reg),
        ]
    )


class WithinTrackModel:
    """Fits an independent regularized linear model per circuit_key, with a global fallback.

    Because each circuit hosts only one Grand Prix per year (~8-9 modern seasons, ~160-180
    driver-weekend rows), strong L2/L1+L2 regularization prevents overfitting while cleanly
    isolating circuit-specific feature weights.
    """

    def __init__(
        self,
        target_kind: TargetKind = "quali",
        regularizer: RegularizerKind = "ridge",
        feature_cols: Sequence[str] | None = None,
        min_circuit_samples: int = 25,
        random_state: int = 42,
    ) -> None:
        self.target_kind = target_kind
        self.regularizer = regularizer
        if feature_cols is not None:
            self.feature_cols = list(feature_cols)
        elif target_kind == "quali":
            self.feature_cols = list(BASE_QUALI_FEATURES)
        elif target_kind == "race_post_quali":
            self.feature_cols = list(POST_QUALI_RACE_FEATURES)
        else:
            self.feature_cols = list(BASE_RACE_FEATURES)
        self.target_col = "quali_time_delta" if target_kind == "quali" else "race_position"
        self.min_circuit_samples = min_circuit_samples
        self.random_state = random_state

        self.circuit_models_: dict[str, Pipeline] = {}
        self.circuit_feature_cols_: dict[str, list[str]] = {}
        self.global_model_: Pipeline | None = None
        self.global_feature_cols_: list[str] = []

    def _select_available_features(self, df: pd.DataFrame) -> list[str]:
        cols = [c for c in self.feature_cols if c in df.columns and df[c].notna().any()]
        return cols

    def fit(self, df: pd.DataFrame) -> "WithinTrackModel":
        """Fit per-circuit models plus a global fallback model."""
        train = df.dropna(subset=[self.target_col]).copy()
        if len(train) == 0:
            raise ValueError(f"No training rows with non-null target '{self.target_col}'.")

        self.global_feature_cols_ = self._select_available_features(train)
        if not self.global_feature_cols_:
            raise ValueError("No valid feature columns present in training data.")

        self.global_model_ = _make_pipeline(self.regularizer, self.random_state)
        self.global_model_.fit(
            train[self.global_feature_cols_],
            train[self.target_col].to_numpy(dtype=float),
        )

        self.circuit_models_ = {}
        self.circuit_feature_cols_ = {}
        if "circuit_key" in train.columns:
            for ckey, grp in train.groupby("circuit_key"):
                if len(grp) < self.min_circuit_samples:
                    continue
                cols = self._select_available_features(grp)
                if not cols:
                    continue
                pipe = _make_pipeline(self.regularizer, self.random_state)
                pipe.fit(grp[cols], grp[self.target_col].to_numpy(dtype=float))
                self.circuit_models_[str(ckey)] = pipe
                self.circuit_feature_cols_[str(ckey)] = cols

        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict target values using the matching circuit model or global fallback."""
        if self.global_model_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")

        preds = np.full(len(df), np.nan, dtype=float)
        if "circuit_key" in df.columns:
            for ckey, idx in df.groupby("circuit_key").groups.items():
                ckey_str = str(ckey)
                sub = df.loc[idx]
                if ckey_str in self.circuit_models_:
                    cols = self.circuit_feature_cols_[ckey_str]
                    X = sub.reindex(columns=cols)
                    preds[df.index.get_indexer(idx)] = self.circuit_models_[ckey_str].predict(X)
                else:
                    X = sub.reindex(columns=self.global_feature_cols_)
                    preds[df.index.get_indexer(idx)] = self.global_model_.predict(X)
        else:
            X = df.reindex(columns=self.global_feature_cols_)
            preds[:] = self.global_model_.predict(X)
        return preds

    def predict_ranking(self, weekend_df: pd.DataFrame) -> pd.DataFrame:
        """Return a sorted prediction table with predicted score and projected grid/finish rank."""
        out = weekend_df[["Driver", "Team"]].copy() if "Team" in weekend_df.columns else weekend_df[["Driver"]].copy()
        scores = self.predict(weekend_df)
        score_col = "pred_quali_delta" if self.target_kind == "quali" else "pred_race_score"
        rank_col = "pred_quali_pos" if self.target_kind == "quali" else "pred_race_pos"
        out[score_col] = scores
        out = out.sort_values(score_col, ascending=True).reset_index(drop=True)
        out[rank_col] = np.arange(1, len(out) + 1)
        return out

    def get_circuit_weights(self, circuit_key: str | None = None) -> pd.Series:
        """Return standardized regression coefficients for a specific circuit (or global)."""
        if circuit_key and circuit_key in self.circuit_models_:
            pipe = self.circuit_models_[circuit_key]
            cols = self.circuit_feature_cols_[circuit_key]
        elif self.global_model_ is not None:
            pipe = self.global_model_
            cols = self.global_feature_cols_
        else:
            raise RuntimeError("Model is not fitted.")

        coef = pipe.named_steps["regressor"].coef_
        return pd.Series(coef, index=cols, name=circuit_key or "global").sort_values(
            key=lambda s: s.abs(), ascending=False
        )

    def get_all_circuit_weights(self) -> pd.DataFrame:
        """Return a DataFrame (features x circuits) comparing learned within-track weights."""
        cols = {}
        for ckey in sorted(self.circuit_models_.keys()):
            cols[ckey] = self.get_circuit_weights(ckey)
        if self.global_model_ is not None:
            cols["global_fallback"] = self.get_circuit_weights(None)
        return pd.DataFrame(cols)

    def save(self, path: Path | str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path | str) -> "WithinTrackModel":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}")
        return obj
