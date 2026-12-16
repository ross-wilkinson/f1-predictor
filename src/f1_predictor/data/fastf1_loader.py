"""FastF1 primary data acquisition engine with persistent caching and circuit parsing."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import fastf1
import numpy as np
import pandas as pd

from f1_predictor.config import PATHS

logger = logging.getLogger(__name__)


class SessionUnavailableError(RuntimeError):
    """Raised when a FastF1 session is not yet published or cannot be loaded."""


class WeekendFormat(str, Enum):
    """Formula 1 race weekend format."""

    STANDARD = "standard"
    SPRINT = "sprint"


@dataclass(frozen=True)
class WeekendInfo:
    """Normalized metadata describing a Formula 1 race weekend."""

    year: int
    round_number: int
    event_name: str
    country: str
    location: str
    circuit_key: str
    weekend_format: WeekendFormat
    sessions: dict[str, pd.Timestamp | None]


def canonicalize_circuit_key(location: str, event_name: str = "") -> str:
    """Create a stable lowercase circuit identifier (e.g., 'monza', 'monaco')."""
    raw = (location or event_name or "unknown").strip().lower()
    mapping = {
        "monza": "monza",
        "monte carlo": "monaco",
        "monaco": "monaco",
        "silverstone": "silverstone",
        "sakhir": "bahrain",
        "bahrain": "bahrain",
        "spielberg": "austria",
        "spa-francorchamps": "spa",
        "spa": "spa",
        "suzuka": "suzuka",
        "melbourne": "melbourne",
        "jeddah": "jeddah",
        "barcelona": "barcelona",
        "montreal": "montreal",
        "montréal": "montreal",
        "budapest": "budapest",
        "zandvoort": "zandvoort",
        "baku": "baku",
        "singapore": "singapore",
        "austin": "austin",
        "mexico city": "mexico",
        "são paulo": "interlagos",
        "sao paulo": "interlagos",
        "las vegas": "las_vegas",
        "lusail": "qatar",
        "yas island": "abu_dhabi",
        "yas marina": "abu_dhabi",
        "imola": "imola",
        "miami": "miami",
        "shanghai": "shanghai",
    }
    for k, v in mapping.items():
        if k in raw:
            return v
    return "".join(ch if ch.isalnum() else "_" for ch in raw).strip("_")


def detect_weekend_format(event_format: str | None) -> WeekendFormat:
    """Determine whether an event uses the Standard or Sprint weekend format."""
    if not event_format:
        return WeekendFormat.STANDARD
    fmt = str(event_format).strip().lower()
    if "sprint" in fmt:
        return WeekendFormat.SPRINT
    return WeekendFormat.STANDARD


def normalize_session_code(name: str) -> str:
    """Map FastF1 session names to short canonical codes."""
    lookup = {
        "practice 1": "FP1",
        "fp1": "FP1",
        "practice 2": "FP2",
        "fp2": "FP2",
        "practice 3": "FP3",
        "fp3": "FP3",
        "sprint shootout": "SQ",
        "sprint qualifying": "SQ",
        "sq": "SQ",
        "sprint": "S",
        "s": "S",
        "qualifying": "Q",
        "q": "Q",
        "race": "R",
        "r": "R",
    }
    return lookup.get(str(name).strip().lower(), str(name).strip().upper())


class FastF1Loader:
    """Cached FastF1 session loader and telemetry extractor."""

    def __init__(self, cache_dir: Path | str | None = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else PATHS.cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if hasattr(fastf1.Cache, "configure"):
            fastf1.Cache.configure(cache_dir=str(self.cache_dir))
        else:
            fastf1.Cache.enable_cache(str(self.cache_dir))
        # Suppress noisy FastF1 internal info logs unless caller elevates them
        logging.getLogger("fastf1").setLevel(logging.WARNING)

    def get_schedule(self, year: int) -> pd.DataFrame:
        """Fetch season event schedule via FastF1."""
        return fastf1.get_event_schedule(year, include_testing=False)

    def get_weekend_info(self, year: int, event: str | int) -> WeekendInfo:
        """Retrieve normalized weekend metadata and session timestamps."""
        ev = fastf1.get_event(year, event)
        fmt = detect_weekend_format(ev.get("EventFormat"))
        sessions: dict[str, pd.Timestamp | None] = {}
        for idx in range(1, 6):
            s_name = ev.get(f"Session{idx}")
            s_date = ev.get(f"Session{idx}DateUtc")
            if pd.notna(s_name) and str(s_name).strip():
                code = normalize_session_code(str(s_name))
                ts = pd.Timestamp(s_date) if pd.notna(s_date) else None
                sessions[code] = ts

        location = str(ev.get("Location", ""))
        event_name = str(ev.get("EventName", str(event)))
        return WeekendInfo(
            year=int(year),
            round_number=int(ev.get("RoundNumber", 0)),
            event_name=event_name,
            country=str(ev.get("Country", "")),
            location=location,
            circuit_key=canonicalize_circuit_key(location, event_name),
            weekend_format=fmt,
            sessions=sessions,
        )

    def load_session(
        self,
        year: int,
        event: str | int,
        session_code: str,
        *,
        telemetry: bool = True,
        weather: bool = False,
        messages: bool = False,
    ) -> Any:
        """Load a FastF1 session and validate that laps/telemetry are present."""
        code = normalize_session_code(session_code)
        # FastF1 uses "SS" or "SQ" depending on year (2023 Sprint Shootout vs 2024+ Sprint Qualifying)
        candidates = [code]
        if code == "SQ":
            candidates = ["SQ", "Sprint Qualifying", "Sprint Shootout", "SS"]
        elif code == "S":
            candidates = ["S", "Sprint"]

        last_err: Exception | None = None
        for cand in candidates:
            try:
                session = fastf1.get_session(year, event, cand)
                session.load(
                    laps=True,
                    telemetry=telemetry,
                    weather=weather,
                    messages=messages,
                )
                if session.laps is None or len(session.laps) == 0:
                    raise SessionUnavailableError(
                        f"Session {year} {event} {cand} loaded with 0 laps."
                    )
                if telemetry:
                    # Verify at least one driver has car data available
                    try:
                        sample_lap = session.laps.pick_quicklaps().iloc[0]
                    except Exception:
                        sample_lap = session.laps.iloc[0]
                    car_data = sample_lap.get_car_data()
                    if car_data is None or len(car_data) == 0:
                        raise SessionUnavailableError(
                            f"Session {year} {event} {cand} has no car telemetry yet."
                        )
                return session
            except SessionUnavailableError as exc:
                last_err = exc
            except Exception as exc:
                last_err = exc

        raise SessionUnavailableError(
            f"Unable to load FastF1 session {year} {event} {code}: {last_err}"
        )

    @staticmethod
    def extract_circuit_corners(session: Any) -> tuple[pd.DataFrame, float]:
        """Extract numbered corner apex markers and estimated track length (meters).

        Returns:
            (corners_df, track_length_m)
        """
        circuit_info = session.get_circuit_info()
        corners = circuit_info.corners.copy()
        if corners is None or len(corners) == 0:
            raise ValueError("CircuitInfo returned no corner definitions.")

        corners["Letter"] = corners["Letter"].fillna("").astype(str).str.strip()
        corners["CornerId"] = (
            corners["Number"].astype(int).astype(str) + corners["Letter"]
        )
        corners["Distance"] = pd.to_numeric(corners["Distance"], errors="coerce")
        corners = corners.dropna(subset=["Distance"]).sort_values("Distance").reset_index(drop=True)

        # Estimate lap length from fastest lap telemetry max distance
        track_length_m = float("nan")
        try:
            fastest = session.laps.pick_fastest()
            if fastest is not None:
                tel = fastest.get_car_data().add_distance()
                if len(tel) > 0 and "Distance" in tel.columns:
                    track_length_m = float(tel["Distance"].max())
        except Exception:
            pass

        if not np.isfinite(track_length_m) or track_length_m < 1000.0:
            track_length_m = float(corners["Distance"].max() + 300.0)

        return corners[["CornerId", "Number", "Letter", "Distance", "Angle", "X", "Y"]], track_length_m

    @staticmethod
    def extract_normalized_laps(session: Any) -> pd.DataFrame:
        """Convert FastF1 session.laps into a clean tabular schema."""
        laps = session.laps.copy()
        if laps is None or len(laps) == 0:
            return pd.DataFrame()

        def td_to_sec(series: pd.Series) -> pd.Series:
            return pd.to_timedelta(series, errors="coerce").dt.total_seconds()

        if "LapStartTime" in laps.columns:
            lap_start_seconds = td_to_sec(laps["LapStartTime"])
        elif "LapStartDate" in laps.columns:
            dt_start = pd.to_datetime(laps["LapStartDate"], format="ISO8601", utc=True, errors="coerce")
            lap_start_seconds = (
                (dt_start - dt_start.min()).dt.total_seconds()
                if dt_start.notna().any()
                else np.nan
            )
        else:
            lap_start_seconds = np.nan

        out = pd.DataFrame(
            {
                "Driver": laps["Driver"].astype(str),
                "DriverNumber": laps["DriverNumber"].astype(str),
                "Team": laps["Team"].astype(str) if "Team" in laps.columns else "",
                "LapNumber": pd.to_numeric(laps["LapNumber"], errors="coerce"),
                "Stint": pd.to_numeric(laps["Stint"], errors="coerce"),
                "Compound": laps["Compound"].astype(str).str.upper()
                if "Compound" in laps.columns
                else "UNKNOWN",
                "TyreLife": pd.to_numeric(laps["TyreLife"], errors="coerce")
                if "TyreLife" in laps.columns
                else np.nan,
                "LapStartSeconds": lap_start_seconds,
                "LapTimeSeconds": td_to_sec(laps["LapTime"]),
                "Sector1Seconds": td_to_sec(laps["Sector1Time"]),
                "Sector2Seconds": td_to_sec(laps["Sector2Time"]),
                "Sector3Seconds": td_to_sec(laps["Sector3Time"]),
                "SpeedST": pd.to_numeric(laps["SpeedST"], errors="coerce")
                if "SpeedST" in laps.columns
                else np.nan,
                "SpeedFL": pd.to_numeric(laps["SpeedFL"], errors="coerce")
                if "SpeedFL" in laps.columns
                else np.nan,
                "IsPitIn": laps["PitInTime"].notna() if "PitInTime" in laps.columns else False,
                "IsPitOut": laps["PitOutTime"].notna() if "PitOutTime" in laps.columns else False,
                "TrackStatus": laps["TrackStatus"].astype(str)
                if "TrackStatus" in laps.columns
                else "1",
                "IsAccurate": laps["IsAccurate"].astype("boolean").fillna(False).to_numpy(dtype=bool)
                if "IsAccurate" in laps.columns
                else True,
                "Deleted": laps["Deleted"].astype("boolean").fillna(False).to_numpy(dtype=bool)
                if "Deleted" in laps.columns
                else False,
                "Source": "fastf1",
            }
        )
        out["IsPitLap"] = out["IsPitIn"] | out["IsPitOut"]
        return out

    @staticmethod
    def extract_driver_representative_telemetry(
        session: Any,
        *,
        top_n_laps: int = 2,
    ) -> dict[str, list[pd.DataFrame]]:
        """Extract ~10 Hz telemetry with Distance for each driver's fastest clean laps.

        Extracting the fastest 1-2 clean laps per driver keeps telemetry processing
        fast (<1s per session) while capturing peak cornering and straight-line speed.
        """
        laps = session.laps
        if laps is None or len(laps) == 0:
            return {}

        driver_tel: dict[str, list[pd.DataFrame]] = {}
        for drv in laps["Driver"].dropna().unique():
            drv_str = str(drv)
            drv_laps = laps.pick_drivers(drv_str)
            # Filter out pit laps and missing lap times
            valid = drv_laps[
                drv_laps["LapTime"].notna()
                & drv_laps["PitInTime"].isna()
                & drv_laps["PitOutTime"].isna()
            ]
            if len(valid) == 0:
                continue
            if "Deleted" in valid.columns:
                del_mask = valid["Deleted"].astype("boolean").fillna(False).to_numpy(dtype=bool)
                non_del = valid[~del_mask]
                if len(non_del) > 0:
                    valid = non_del

            valid = valid.sort_values("LapTime").head(top_n_laps)
            tel_list: list[pd.DataFrame] = []
            for _, lap in valid.iterrows():
                try:
                    cd = lap.get_car_data()
                    if cd is None or len(cd) < 20:
                        continue
                    cd = cd.add_distance()
                    keep = [c for c in ["Distance", "Speed", "Throttle", "Brake", "RPM", "nGear"] if c in cd.columns]
                    df = cd[keep].copy()
                    df["Speed"] = pd.to_numeric(df["Speed"], errors="coerce")
                    df["Distance"] = pd.to_numeric(df["Distance"], errors="coerce")
                    df = df.dropna(subset=["Distance", "Speed"])
                    if len(df) >= 20:
                        tel_list.append(df)
                except Exception as exc:
                    logger.debug("Skipping telemetry lap for %s: %s", drv_str, exc)
            if tel_list:
                driver_tel[drv_str] = tel_list
        return driver_tel

    @staticmethod
    def extract_qualifying_targets(session: Any) -> pd.DataFrame:
        """Extract Qualifying outcomes: best Q time, delta to session median, and grid rank."""
        results = session.results
        laps = session.laps
        rows = []
        if results is not None and len(results) > 0:
            for _, row in results.iterrows():
                drv = str(row.get("Abbreviation", ""))
                if not drv:
                    continue
                q_times = []
                for col in ("Q3", "Q2", "Q1"):
                    val = row.get(col)
                    if pd.notna(val):
                        sec = pd.to_timedelta(val).total_seconds()
                        if np.isfinite(sec) and sec > 0:
                            q_times.append(sec)
                best_q = min(q_times) if q_times else np.nan
                pos = pd.to_numeric(row.get("Position"), errors="coerce")
                rows.append(
                    {
                        "Driver": drv,
                        "Team": str(row.get("TeamName", "")),
                        "quali_position": pos,
                        "quali_best_time": best_q,
                    }
                )
        df = pd.DataFrame(rows)
        if len(df) == 0 and laps is not None and len(laps) > 0:
            best = (
                laps.dropna(subset=["LapTime"])
                .groupby("Driver")["LapTime"]
                .min()
                .dt.total_seconds()
                .reset_index()
                .rename(columns={"LapTime": "quali_best_time"})
            )
            best["quali_position"] = best["quali_best_time"].rank(method="min")
            best["Team"] = ""
            df = best

        if len(df) > 0:
            # Fill missing best_q from session laps if driver set a lap
            if laps is not None and len(laps) > 0:
                lap_best = (
                    laps.dropna(subset=["LapTime"])
                    .groupby("Driver")["LapTime"]
                    .min()
                    .dt.total_seconds()
                )
                df["quali_best_time"] = df["quali_best_time"].fillna(df["Driver"].map(lap_best))
            med = df["quali_best_time"].median()
            df["quali_time_delta"] = df["quali_best_time"] - med
            df["quali_pct_delta"] = (df["quali_best_time"] - med) / med * 100.0
            df["quali_no_time_flag"] = df["quali_best_time"].isna()
        return df

    @staticmethod
    def _extract_session_date_iso(session: Any) -> str | None:
        """Extract ISO YYYY-MM-DD session date from a FastF1 session object."""
        candidates: list[Any] = [getattr(session, "date", None)]
        ev = getattr(session, "event", None)
        if ev is not None and hasattr(ev, "get"):
            candidates.extend([ev.get("EventDate"), ev.get("Session5DateUtc"), ev.get("Session5Date")])
        s_info = getattr(session, "session_info", None)
        if isinstance(s_info, dict):
            candidates.append(s_info.get("StartDate"))
        for val in candidates:
            if val is not None and pd.notna(val):
                try:
                    return pd.Timestamp(val).strftime("%Y-%m-%d")
                except Exception:
                    continue
        return None

    @staticmethod
    def extract_race_targets(
        session: Any,
        *,
        quali_targets: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Extract Grand Prix Race outcomes: finish position, grid/pit-lane flags, and median race pace delta."""
        results = session.results
        laps = session.laps
        started_drivers: set[str] = set()
        if laps is not None and len(laps) > 0 and "Driver" in laps.columns:
            started_drivers = {str(d) for d in laps["Driver"].dropna().unique()}

        rows = []
        if results is not None and len(results) > 0:
            for _, row in results.iterrows():
                drv = str(row.get("Abbreviation", ""))
                if not drv:
                    continue
                pos = pd.to_numeric(row.get("Position"), errors="coerce")
                grid = pd.to_numeric(row.get("GridPosition"), errors="coerce")
                points = pd.to_numeric(row.get("Points"), errors="coerce")
                status = str(row.get("Status", ""))
                status_lower = status.strip().lower()
                is_dns = (
                    "did not start" in status_lower
                    or status_lower == "dns"
                    or "withdrawn" in status_lower
                    or status_lower == "wd"
                )
                driver_started = (not is_dns) and (
                    drv in started_drivers or len(started_drivers) == 0 or pd.notna(pos)
                )
                pit_lane_start = bool(pd.notna(grid) and float(grid) == 0.0 and driver_started)
                if pd.notna(grid) and float(grid) == 0.0 and not driver_started:
                    grid = np.nan

                classified = pd.notna(pos) and (
                    "finished" in status_lower or "lap" in status_lower or status_lower.startswith("+")
                )
                row_dict: dict[str, Any] = {
                    "Driver": drv,
                    "Team": str(row.get("TeamName", "")),
                    "race_position": pos,
                    "grid_position": grid,
                    "pit_lane_start_flag": pit_lane_start,
                    "race_points": points,
                    "race_status": status,
                    "race_classified": bool(classified),
                }
                if "quali_position" in row.index and pd.notna(row.get("quali_position")):
                    row_dict["quali_position"] = pd.to_numeric(row.get("quali_position"), errors="coerce")
                rows.append(row_dict)
        df = pd.DataFrame(rows)
        if len(df) > 0:
            pos_grid = df.loc[df["grid_position"] > 0, "grid_position"]
            max_grid_pos = float(pos_grid.max()) if len(pos_grid) > 0 else float(len(df))
            if df["pit_lane_start_flag"].any():
                df.loc[df["pit_lane_start_flag"], "grid_position"] = max_grid_pos + 1.0

            if quali_targets is not None and "quali_position" in quali_targets.columns:
                q_map = (
                    quali_targets.dropna(subset=["Driver"])
                    .drop_duplicates("Driver")
                    .set_index("Driver")["quali_position"]
                )
                q_pos = pd.to_numeric(df["Driver"].map(q_map), errors="coerce")
                df["grid_penalty_delta"] = df["grid_position"] - q_pos
            elif "quali_position" in df.columns:
                df["grid_penalty_delta"] = df["grid_position"] - pd.to_numeric(df["quali_position"], errors="coerce")
            else:
                df["grid_penalty_delta"] = np.nan

            df["race_date"] = FastF1Loader._extract_session_date_iso(session)

        if len(df) > 0 and laps is not None and len(laps) > 0:
            clean = laps[
                laps["LapTime"].notna()
                & laps["PitInTime"].isna()
                & laps["PitOutTime"].isna()
            ].copy()
            clean["LapTimeSec"] = pd.to_timedelta(clean["LapTime"]).dt.total_seconds()
            overall_med = clean["LapTimeSec"].median()
            clean = clean[clean["LapTimeSec"] <= overall_med * 1.07]
            drv_pace = clean.groupby("Driver")["LapTimeSec"].median()
            df["race_median_pace"] = df["Driver"].map(drv_pace)
            pace_med = df["race_median_pace"].median()
            df["race_pace_delta"] = df["race_median_pace"] - pace_med
        return df
