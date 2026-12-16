"""Central configuration and domain constants for f1_predictor."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def get_project_root() -> Path:
    """Resolve the repository root directory."""
    env_root = os.environ.get("F1_PREDICTOR_ROOT")
    if env_root:
        return Path(env_root)
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class CornerConfig:
    """Corner regime segmentation parameters."""

    window_mode: str = "bounded"  # "bounded" (entry-to-exit bounds) or "fixed" (±window_meters)
    window_meters: float = 50.0
    max_entry_lookback_m: float = 130.0
    max_exit_lookahead_m: float = 110.0
    min_half_width_m: float = 20.0
    slow_max_kmh: float = 130.0
    medium_max_kmh: float = 210.0
    min_samples_in_window: int = 3


@dataclass(frozen=True)
class StintConfig:
    """Stint filtering thresholds separating Qualifying vs. Race runs."""

    quali_min_laps: int = 1
    quali_max_laps: int = 3
    race_min_laps: int = 5
    race_max_cv: float = 0.03
    lap_outlier_pct: float = 1.07
    min_valid_lap_seconds: float = 50.0


@dataclass(frozen=True)
class WorkflowConfig:
    """Race weekend polling and execution parameters."""

    poll_start_after_min: int = 35
    telemetry_window_min: tuple[int, int] = (30, 120)
    poll_interval_seconds: int = 60
    max_poll_minutes: int = 85
    standard_session_weights: dict[str, float] = field(
        default_factory=lambda: {"FP3": 0.55, "FP2": 0.30, "FP1": 0.15}
    )
    sprint_early_weights: dict[str, float] = field(
        default_factory=lambda: {"FP1": 1.0}
    )
    sprint_gp_weights: dict[str, float] = field(
        default_factory=lambda: {"S": 0.45, "SQ": 0.35, "FP1": 0.20}
    )


@dataclass(frozen=True)
class PathsConfig:
    """Standard filesystem paths for cache, processed data, and artifacts."""

    root: Path = field(default_factory=get_project_root)

    @property
    def cache_dir(self) -> Path:
        env = os.environ.get("F1_CACHE_DIR")
        p = Path(env) if env else self.root / "data" / "cache"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def processed_dir(self) -> Path:
        p = self.root / "data" / "processed"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def models_dir(self) -> Path:
        p = self.root / "artifacts" / "models"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def plots_dir(self) -> Path:
        p = self.root / "artifacts" / "plots"
        p.mkdir(parents=True, exist_ok=True)
        return p


CORNER_CONFIG = CornerConfig()
STINT_CONFIG = StintConfig()
WORKFLOW_CONFIG = WorkflowConfig()
PATHS = PathsConfig()

# Core normalized driver delta features used across models
BASE_QUALI_FEATURES = [
    "quali_pace_delta",
    "best_lap_delta",
    "s1_delta",
    "s2_delta",
    "s3_delta",
    "theoretical_best_delta",
    "slow_corner_delta",
    "medium_corner_delta",
    "fast_corner_delta",
    "speed_trap_delta",
    "top_speed_delta",
    "full_throttle_pct_delta",
]

BASE_RACE_FEATURES = [
    "long_run_pace_delta",
    "tire_deg_slope_delta",
    "quali_pace_delta",
    "best_lap_delta",
    "s1_delta",
    "s2_delta",
    "s3_delta",
    "slow_corner_delta",
    "medium_corner_delta",
    "fast_corner_delta",
    "speed_trap_delta",
    "top_speed_delta",
    "long_run_consistency_delta",
    "sprint_race_pos",
    "sprint_quali_pos",
    "sprint_quali_pace_delta",
]

# Post-Qualifying Sunday Race features (available ~24h before Race once Q completes)
POST_QUALI_RACE_FEATURES = ["quali_time_delta", "quali_position"] + BASE_RACE_FEATURES

TRACK_LAYOUT_FEATURES = [
    "pct_slow_corners",
    "pct_medium_corners",
    "pct_fast_corners",
    "straight_fraction",
    "corners_per_km",
]

HIERARCHICAL_QUALI_PRIOR_FEATURES = [
    "quali_constructor_rolling_form",
    "quali_driver_within_constructor_offset",
]

HIERARCHICAL_RACE_PRIOR_FEATURES = [
    "race_constructor_rolling_form",
    "race_driver_within_constructor_offset",
]
