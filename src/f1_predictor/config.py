"""Central configuration and domain constants for f1_predictor."""

from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

REGULATION_BREAK_YEARS: frozenset[int] = frozenset({2026})
NIGHT_CIRCUITS: frozenset[str] = frozenset(
    {
        "bahrain",
        "jeddah",
        "lusail",
        "yas_marina_circuit",
        "singapore",
        "las_vegas",
    }
)

# Exact slug aliases -> canonical circuit key across all 26 modern F1 circuits
_EXACT_CIRCUIT_ALIASES: dict[str, str] = {
    "bahrain": "bahrain",
    "sakhir": "bahrain",
    "bahrain_international_circuit": "bahrain",
    "jeddah": "jeddah",
    "jeddah_corniche_circuit": "jeddah",
    "melbourne": "melbourne",
    "albert_park": "melbourne",
    "albert_park_circuit": "melbourne",
    "shanghai": "shanghai",
    "shanghai_international_circuit": "shanghai",
    "suzuka": "suzuka",
    "suzuka_international_racing_course": "suzuka",
    "baku": "baku",
    "baku_city_circuit": "baku",
    "miami": "miami",
    "miami_international_autodrome": "miami",
    "imola": "imola",
    "autodromo_enzo_e_dino_ferrari": "imola",
    "emilia_romagna": "imola",
    "monaco": "monaco",
    "monte_carlo": "monaco",
    "circuit_de_monaco": "monaco",
    "catalunya": "catalunya",
    "barcelona": "catalunya",
    "montmelo": "catalunya",
    "barcelona_catalunya": "catalunya",
    "circuit_de_barcelona_catalunya": "catalunya",
    "montreal": "montreal",
    "circuit_gilles_villeneuve": "montreal",
    "gilles_villeneuve": "montreal",
    "austria": "austria",
    "spielberg": "austria",
    "red_bull_ring": "austria",
    "silverstone": "silverstone",
    "silverstone_circuit": "silverstone",
    "hungaroring": "hungaroring",
    "budapest": "hungaroring",
    "mogyorod": "hungaroring",
    "spa_francorchamps": "spa_francorchamps",
    "spa": "spa_francorchamps",
    "circuit_de_spa_francorchamps": "spa_francorchamps",
    "stavelot": "spa_francorchamps",
    "zandvoort": "zandvoort",
    "circuit_zandvoort": "zandvoort",
    "monza": "monza",
    "autodromo_nazionale_monza": "monza",
    "madring": "madring",
    "madrid": "madring",
    "circuito_de_madring": "madring",
    "singapore": "singapore",
    "marina_bay": "singapore",
    "marina_bay_street_circuit": "singapore",
    "austin": "austin",
    "cota": "austin",
    "circuit_of_the_americas": "austin",
    "mexico_city": "mexico_city",
    "mexico": "mexico_city",
    "autodromo_hermanos_rodriguez": "mexico_city",
    "interlagos": "interlagos",
    "sao_paulo": "interlagos",
    "autodromo_jose_carlos_pace": "interlagos",
    "las_vegas": "las_vegas",
    "las_vegas_strip_circuit": "las_vegas",
    "lusail": "lusail",
    "losail": "lusail",
    "qatar": "lusail",
    "lusail_international_circuit": "lusail",
    "yas_marina_circuit": "yas_marina_circuit",
    "yas_marina": "yas_marina_circuit",
    "yas_island": "yas_marina_circuit",
    "abu_dhabi": "yas_marina_circuit",
    "kuala_lumpur": "kuala_lumpur",
    "sepang": "kuala_lumpur",
    "sepang_international_circuit": "kuala_lumpur",
    "paul_ricard": "paul_ricard",
    "le_castellet": "paul_ricard",
}

# Ordered longest-first token patterns for location/circuit strings, then event-name fallbacks
_CIRCUIT_TOKEN_PATTERNS: tuple[tuple[str, str], ...] = tuple(
    sorted(
        [
            ("yas_marina_circuit", "yas_marina_circuit"),
            ("spa_francorchamps", "spa_francorchamps"),
            ("barcelona_catalunya", "catalunya"),
            ("circuit_of_the_americas", "austin"),
            ("gilles_villeneuve", "montreal"),
            ("hermanos_rodriguez", "mexico_city"),
            ("jose_carlos_pace", "interlagos"),
            ("red_bull_ring", "austria"),
            ("emilia_romagna", "imola"),
            ("monte_carlo", "monaco"),
            ("mexico_city", "mexico_city"),
            ("kuala_lumpur", "kuala_lumpur"),
            ("paul_ricard", "paul_ricard"),
            ("le_castellet", "paul_ricard"),
            ("silverstone", "silverstone"),
            ("hungaroring", "hungaroring"),
            ("yas_marina", "yas_marina_circuit"),
            ("yas_island", "yas_marina_circuit"),
            ("interlagos", "interlagos"),
            ("francorchamps", "spa_francorchamps"),
            ("marina_bay", "singapore"),
            ("albert_park", "melbourne"),
            ("las_vegas", "las_vegas"),
            ("zandvoort", "zandvoort"),
            ("catalunya", "catalunya"),
            ("barcelona", "catalunya"),
            ("melbourne", "melbourne"),
            ("spielberg", "austria"),
            ("singapore", "singapore"),
            ("sao_paulo", "interlagos"),
            ("abu_dhabi", "yas_marina_circuit"),
            ("shanghai", "shanghai"),
            ("montreal", "montreal"),
            ("budapest", "hungaroring"),
            ("mogyorod", "hungaroring"),
            ("montmelo", "catalunya"),
            ("stavelot", "spa_francorchamps"),
            ("bahrain", "bahrain"),
            ("madring", "madring"),
            ("austria", "austria"),
            ("jeddah", "jeddah"),
            ("suzuka", "suzuka"),
            ("monaco", "monaco"),
            ("lusail", "lusail"),
            ("losail", "lusail"),
            ("sakhir", "bahrain"),
            ("austin", "austin"),
            ("mexico", "mexico_city"),
            ("madrid", "madring"),
            ("sepang", "kuala_lumpur"),
            ("imola", "imola"),
            ("miami", "miami"),
            ("monza", "monza"),
            ("qatar", "lusail"),
            ("baku", "baku"),
            ("cota", "austin"),
            ("spa", "spa_francorchamps"),
        ],
        key=lambda kv: len(kv[0]),
        reverse=True,
    )
)

_EVENT_COUNTRY_PATTERNS: tuple[tuple[str, str], ...] = tuple(
    sorted(
        [
            ("united_arab_emirates", "yas_marina_circuit"),
            ("saudi_arabian", "jeddah"),
            ("saudi_arabia", "jeddah"),
            ("great_britain", "silverstone"),
            ("united_kingdom", "silverstone"),
            ("united_states", "austin"),
            ("azerbaijan", "baku"),
            ("australian", "melbourne"),
            ("australia", "melbourne"),
            ("netherlands", "zandvoort"),
            ("brazilian", "interlagos"),
            ("hungarian", "hungaroring"),
            ("canadian", "montreal"),
            ("austrian", "austria"),
            ("malaysian", "kuala_lumpur"),
            ("malaysia", "kuala_lumpur"),
            ("japanese", "suzuka"),
            ("chinese", "shanghai"),
            ("belgian", "spa_francorchamps"),
            ("belgium", "spa_francorchamps"),
            ("british", "silverstone"),
            ("hungary", "hungaroring"),
            ("italian", "monza"),
            ("spanish", "catalunya"),
            ("brazil", "interlagos"),
            ("canada", "montreal"),
            ("french", "paul_ricard"),
            ("france", "paul_ricard"),
            ("japan", "suzuka"),
            ("china", "shanghai"),
            ("dutch", "zandvoort"),
            ("spain", "catalunya"),
            ("italy", "monza"),
            ("uae", "yas_marina_circuit"),
        ],
        key=lambda kv: len(kv[0]),
        reverse=True,
    )
)


def _slugify_circuit_text(text: object) -> str:
    if text is None:
        return ""
    s = str(text).strip()
    if not s or s.lower() in {"nan", "none", "null", "<na>"}:
        return ""
    norm = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", "_", norm).strip("_")


def _match_circuit_slug(slug: str, *, include_event_countries: bool = False) -> str | None:
    if not slug:
        return None
    if slug in _EXACT_CIRCUIT_ALIASES:
        return _EXACT_CIRCUIT_ALIASES[slug]
    for pat, target in _CIRCUIT_TOKEN_PATTERNS:
        if re.search(rf"(?:^|_){re.escape(pat)}(?:$|_)", slug):
            return target
    if include_event_countries:
        for pat, target in _EVENT_COUNTRY_PATTERNS:
            if re.search(rf"(?:^|_){re.escape(pat)}(?:$|_)", slug):
                return target
    return None


def canonicalize_circuit_key(raw_name: str, event_name: str = "") -> str:
    """Resolve any FastF1/OpenF1 location, circuit name, or GP title into a canonical circuit key."""
    raw_slug = _slugify_circuit_text(raw_name)
    matched = _match_circuit_slug(raw_slug, include_event_countries=False)
    if matched is not None:
        return matched

    ev_slug = _slugify_circuit_text(event_name)
    ev_matched = _match_circuit_slug(ev_slug, include_event_countries=True)
    if ev_matched is not None:
        return ev_matched

    if raw_slug:
        raw_country = _match_circuit_slug(raw_slug, include_event_countries=True)
        return raw_country if raw_country is not None else raw_slug
    return ev_slug or "unknown"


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
    regime_mode: str = "fixed_kmh"
    lateral_g_thresholds: tuple[float, float] = (2.5, 4.0)


@dataclass(frozen=True)
class StintConfig:
    """Stint filtering thresholds separating Qualifying vs. Race runs."""

    quali_min_laps: int = 1
    quali_max_laps: int = 3
    race_min_laps: int = 5
    race_max_cv: float = 0.03
    lap_outlier_pct: float = 1.07
    min_valid_lap_seconds: float = 50.0
    fuel_burn_s_per_lap: float = 0.059
    fuel_burn_2026_s_per_lap: float = 0.045
    compound_prior_pct: dict[str, float] = field(
        default_factory=lambda: {"SOFT": 0.0, "MEDIUM": 0.60, "HARD": 1.05}
    )
    steady_run_max_step_pct: float = 0.025
    deg_prior_tau_sq: float = 0.02 ** 2
    deg_min_lap_sigma_sq: float = 0.15 ** 2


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
    night_session_weights: dict[str, float] = field(
        default_factory=lambda: {"FP2": 0.50, "FP3": 0.35, "FP1": 0.15}
    )
    sprint_early_weights: dict[str, float] = field(
        default_factory=lambda: {"FP1": 1.0}
    )
    sprint_2022_2023_pre_quali_weights: dict[str, float] = field(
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
POST_QUALI_RACE_FEATURES = [
    "grid_position",
    "quali_time_delta",
    "grid_penalty_delta",
    "quali_position",
    "pit_lane_start_flag",
    "quali_no_time_flag",
] + BASE_RACE_FEATURES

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
