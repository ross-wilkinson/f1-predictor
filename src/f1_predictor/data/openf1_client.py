"""OpenF1 REST API fallback data acquisition client (no auth required for historical sessions)."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from f1_predictor.config import PATHS

logger = logging.getLogger(__name__)

OPENF1_BASE_URL = "https://api.openf1.org/v1"


class OpenF1Error(RuntimeError):
    """Raised when an OpenF1 API request fails."""


class OpenF1Client:
    """Lightweight OpenF1 REST client with retry/backoff and FastF1-compatible schema output."""

    def __init__(
        self,
        base_url: str = OPENF1_BASE_URL,
        timeout: float = 20.0,
        max_retries: int = 5,
        min_interval: float = 0.45,
        cache_dir: Path | str | None = None,
        use_cache: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.use_cache = use_cache
        self.cache_dir = Path(cache_dir) if cache_dir else PATHS.root / "data" / "openf1_cache"
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._session = requests.Session()
        self._session.headers.update({"Accept": "application/json"})
        self._sessions_cache: dict[int, pd.DataFrame] = {}
        self._min_interval = min_interval
        self._last_req_ts = 0.0

    def _cache_path(self, endpoint: str, params: dict[str, Any] | None, raw_query: str | None) -> Path:
        key_payload = json.dumps(
            {"endpoint": endpoint.lstrip("/"), "params": params or {}, "raw_query": raw_query or ""},
            sort_keys=True,
        )
        digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:24]
        safe_ep = endpoint.lstrip("/").replace("/", "_")
        return self.cache_dir / f"{safe_ep}_{digest}.json"

    def _get(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
        *,
        raw_query: str | None = None,
    ) -> list[dict[str, Any]]:
        cpath = self._cache_path(endpoint, params, raw_query) if self.use_cache else None
        if cpath is not None and cpath.exists():
            try:
                with open(cpath, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                if isinstance(cached, list):
                    return cached
            except Exception:
                pass

        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        if raw_query:
            url = f"{url}?{raw_query}"
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                elapsed = time.monotonic() - self._last_req_ts
                if elapsed < self._min_interval:
                    time.sleep(self._min_interval - elapsed)
                self._last_req_ts = time.monotonic()
                resp = self._session.get(url, params=None if raw_query else params, timeout=self.timeout)
                if resp.status_code == 429:
                    retry_after = resp.headers.get("Retry-After")
                    wait = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else 1.5 * (2**attempt)
                    wait = min(wait, 20.0)
                    logger.warning("OpenF1 rate limited (429); retrying in %.1fs", wait)
                    time.sleep(wait)
                    continue
                if resp.status_code == 404:
                    return []
                resp.raise_for_status()
                data = resp.json()
                if not isinstance(data, list):
                    raise OpenF1Error(f"Unexpected OpenF1 response format from {url}")
                if cpath is not None:
                    try:
                        with open(cpath, "w", encoding="utf-8") as f:
                            json.dump(data, f)
                    except Exception:
                        pass
                return data
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries - 1:
                    time.sleep(0.8 * (2**attempt))
        raise OpenF1Error(f"OpenF1 GET {url} failed after {self.max_retries} attempts: {last_exc}")

    def get_sessions(
        self,
        year: int,
        *,
        country_name: str | None = None,
        circuit_short_name: str | None = None,
        session_name: str | None = None,
    ) -> pd.DataFrame:
        if country_name is None and circuit_short_name is None and session_name is None:
            if year in self._sessions_cache:
                return self._sessions_cache[year].copy()
            df = pd.DataFrame(self._get("sessions", {"year": year}))
            self._sessions_cache[year] = df
            return df.copy()
        params: dict[str, Any] = {"year": year}
        if country_name:
            params["country_name"] = country_name
        if circuit_short_name:
            params["circuit_short_name"] = circuit_short_name
        if session_name:
            params["session_name"] = session_name
        return pd.DataFrame(self._get("sessions", params))

    def get_drivers(self, session_key: int) -> pd.DataFrame:
        return pd.DataFrame(self._get("drivers", {"session_key": session_key}))

    def get_laps(self, session_key: int, driver_number: int | None = None) -> pd.DataFrame:
        params: dict[str, Any] = {"session_key": session_key}
        if driver_number is not None:
            params["driver_number"] = driver_number
        return pd.DataFrame(self._get("laps", params))

    def get_stints(self, session_key: int, driver_number: int | None = None) -> pd.DataFrame:
        params: dict[str, Any] = {"session_key": session_key}
        if driver_number is not None:
            params["driver_number"] = driver_number
        return pd.DataFrame(self._get("stints", params))

    def get_car_data(self, session_key: int, driver_number: int) -> pd.DataFrame:
        return pd.DataFrame(
            self._get("car_data", {"session_key": session_key, "driver_number": driver_number})
        )

    def resolve_session_key(
        self,
        year: int,
        event_query: str,
        session_code: str,
    ) -> int:
        """Find matching OpenF1 session_key from year, circuit/country name, and session code."""
        code_to_name = {
            "FP1": "Practice 1",
            "FP2": "Practice 2",
            "FP3": "Practice 3",
            "SQ": "Sprint Qualifying",
            "S": "Sprint",
            "Q": "Qualifying",
            "R": "Race",
        }
        target_name = code_to_name.get(session_code.upper(), session_code)
        sessions = self.get_sessions(year)
        if len(sessions) == 0:
            raise OpenF1Error(f"No OpenF1 sessions found for year {year}")

        q = event_query.strip().lower()
        name_mask = sessions["session_name"].astype(str).str.lower() == target_name.lower()
        if session_code.upper() == "SQ":
            name_mask = name_mask | (
                sessions["session_name"].astype(str).str.lower() == "sprint shootout"
            )

        loc_cols = [c for c in ("circuit_short_name", "location", "country_name") if c in sessions.columns]
        loc_mask = pd.Series(False, index=sessions.index)
        for col in loc_cols:
            loc_mask = loc_mask | sessions[col].astype(str).str.lower().str.contains(q, regex=False)

        matched = sessions[name_mask & loc_mask]
        if len(matched) == 0:
            raise OpenF1Error(
                f"No OpenF1 session matched year={year}, event='{event_query}', session='{session_code}'"
            )
        return int(matched.iloc[-1]["session_key"])

    def fetch_normalized_laps(
        self,
        year: int,
        event_query: str,
        session_code: str,
    ) -> pd.DataFrame:
        """Fetch laps + stints + drivers from OpenF1 and normalize to FastF1 schema."""
        session_key = self.resolve_session_key(year, event_query, session_code)
        drivers_df = self.get_drivers(session_key)
        laps_df = self.get_laps(session_key)
        stints_df = self.get_stints(session_key)

        if len(laps_df) == 0:
            return pd.DataFrame()

        drv_map = {}
        team_map = {}
        if len(drivers_df) > 0:
            for _, row in drivers_df.iterrows():
                num = str(row.get("driver_number", ""))
                drv_map[num] = str(row.get("name_acronym", num))
                team_map[num] = str(row.get("team_name", ""))

        # Map (driver_number, lap_number) -> (stint_number, compound)
        stint_lookup: dict[tuple[str, int], tuple[int, str]] = {}
        if len(stints_df) > 0:
            for _, srow in stints_df.iterrows():
                dnum = str(srow.get("driver_number", ""))
                snum = int(srow.get("stint_number", 1))
                comp = str(srow.get("compound", "UNKNOWN")).upper()
                l_start = srow.get("lap_start")
                l_end = srow.get("lap_end")
                if pd.notna(l_start) and pd.notna(l_end):
                    for lap_i in range(int(l_start), int(l_end) + 1):
                        stint_lookup[(dnum, lap_i)] = (snum, comp)

        dnums = laps_df["driver_number"].astype(str)
        lnums = pd.to_numeric(laps_df["lap_number"], errors="coerce")
        stint_vals = []
        comp_vals = []
        for dn, ln in zip(dnums, lnums):
            if pd.notna(ln) and (dn, int(ln)) in stint_lookup:
                sn, cp = stint_lookup[(dn, int(ln))]
                stint_vals.append(sn)
                comp_vals.append(cp)
            else:
                stint_vals.append(np.nan)
                comp_vals.append("UNKNOWN")

        out = pd.DataFrame(
            {
                "Driver": dnums.map(lambda x: drv_map.get(x, x)),
                "DriverNumber": dnums,
                "Team": dnums.map(lambda x: team_map.get(x, "")),
                "LapNumber": lnums,
                "Stint": pd.to_numeric(stint_vals, errors="coerce"),
                "Compound": comp_vals,
                "TyreLife": np.nan,
                "LapTimeSeconds": pd.to_numeric(laps_df.get("lap_duration"), errors="coerce"),
                "Sector1Seconds": pd.to_numeric(laps_df.get("duration_sector_1"), errors="coerce"),
                "Sector2Seconds": pd.to_numeric(laps_df.get("duration_sector_2"), errors="coerce"),
                "Sector3Seconds": pd.to_numeric(laps_df.get("duration_sector_3"), errors="coerce"),
                "SpeedST": pd.to_numeric(laps_df.get("st_speed"), errors="coerce"),
                "SpeedFL": pd.to_numeric(laps_df.get("i2_speed"), errors="coerce"),
                "IsPitIn": False,
                "IsPitOut": laps_df.get("is_pit_out_lap", pd.Series(False, index=laps_df.index))
                .fillna(False)
                .astype(bool),
                "TrackStatus": "1",
                "IsAccurate": True,
                "Deleted": False,
                "Source": "openf1",
            }
        )
        out["IsPitLap"] = out["IsPitIn"] | out["IsPitOut"]
        return out

    def fetch_fastest_lap_telemetry(
        self,
        year: int,
        event_query: str,
        session_code: str,
        *,
        track_length_m: float | None = None,
    ) -> dict[str, list[pd.DataFrame]]:
        """Fetch ~3.7 Hz car_data for each driver's fastest lap and integrate lap Distance."""
        session_key = self.resolve_session_key(year, event_query, session_code)
        drivers_df = self.get_drivers(session_key)
        laps_df = self.get_laps(session_key)
        if len(laps_df) == 0:
            return {}

        drv_map: dict[int, str] = {}
        if len(drivers_df) > 0:
            for _, row in drivers_df.iterrows():
                if pd.notna(row.get("driver_number")):
                    drv_map[int(row["driver_number"])] = str(
                        row.get("name_acronym", row["driver_number"])
                    )

        laps_df["lap_duration"] = pd.to_numeric(laps_df.get("lap_duration"), errors="coerce")
        valid = laps_df.dropna(subset=["lap_duration", "date_start", "driver_number"]).copy()
        if "is_pit_out_lap" in valid.columns:
            pit_out = valid["is_pit_out_lap"].astype("boolean").fillna(False).to_numpy(dtype=bool)
            valid = valid[~pit_out]
        if len(valid) == 0:
            return {}

        driver_tel: dict[str, list[pd.DataFrame]] = {}
        for dnum, grp in valid.groupby("driver_number"):
            dn = int(dnum)
            drv_code = drv_map.get(dn, str(dn))
            best = grp.sort_values("lap_duration").iloc[0]
            dur = float(best["lap_duration"])
            if dur < 50.0 or dur > 180.0:
                continue
            t0 = pd.Timestamp(best["date_start"])
            t1 = t0 + pd.Timedelta(seconds=dur)
            q = (
                f"session_key={session_key}&driver_number={dn}"
                f"&date>={t0.strftime('%Y-%m-%dT%H:%M:%S.%fZ')}"
                f"&date<={t1.strftime('%Y-%m-%dT%H:%M:%S.%fZ')}"
            )
            try:
                rows = self._get("car_data", raw_query=q)
            except OpenF1Error:
                continue
            if len(rows) < 25:
                continue
            cd = pd.DataFrame(rows)
            cd["ts"] = pd.to_datetime(cd["date"], utc=True, errors="coerce")
            cd["Speed"] = pd.to_numeric(cd["speed"], errors="coerce")
            cd["Throttle"] = pd.to_numeric(cd.get("throttle", np.nan), errors="coerce")
            cd["Brake"] = pd.to_numeric(cd.get("brake", np.nan), errors="coerce")
            cd = cd.dropna(subset=["ts", "Speed"]).sort_values("ts").reset_index(drop=True)
            if len(cd) < 25:
                continue
            dt = cd["ts"].diff().dt.total_seconds().fillna(0.0).clip(lower=0.0, upper=1.5).to_numpy()
            spd_mps = cd["Speed"].to_numpy(dtype=float) / 3.6
            dist = np.cumsum(spd_mps * dt)
            if track_length_m and np.isfinite(track_length_m) and dist[-1] > 1000.0:
                dist = dist * (float(track_length_m) / dist[-1])
            cd["Distance"] = dist
            driver_tel[drv_code] = [cd[["Distance", "Speed", "Throttle", "Brake"]]]
        return driver_tel

    def fetch_qualifying_targets(self, year: int, event_query: str) -> pd.DataFrame:
        """Fetch Qualifying results & deltas from OpenF1 session_result."""
        session_key = self.resolve_session_key(year, event_query, "Q")
        drivers_df = self.get_drivers(session_key)
        res = self._get("session_result", {"session_key": session_key})
        if not res:
            return pd.DataFrame()

        drv_map, team_map = {}, {}
        if len(drivers_df) > 0:
            for _, r in drivers_df.iterrows():
                dn = int(r["driver_number"])
                drv_map[dn] = str(r.get("name_acronym", dn))
                team_map[dn] = str(r.get("team_name", ""))

        rows = []
        for item in res:
            dn = int(item["driver_number"])
            dur = item.get("duration")
            best_q = np.nan
            if isinstance(dur, list):
                valid_t = [float(x) for x in dur if x is not None and np.isfinite(float(x)) and float(x) > 0]
                if valid_t:
                    best_q = min(valid_t)
            elif dur is not None and np.isfinite(float(dur)):
                best_q = float(dur)
            rows.append(
                {
                    "Driver": drv_map.get(dn, str(dn)),
                    "Team": team_map.get(dn, ""),
                    "quali_position": pd.to_numeric(item.get("position"), errors="coerce"),
                    "quali_best_time": best_q,
                }
            )
        df = pd.DataFrame(rows)
        if len(df) > 0 and df["quali_best_time"].notna().any():
            med = df["quali_best_time"].median()
            df["quali_time_delta"] = df["quali_best_time"] - med
            df["quali_pct_delta"] = (df["quali_best_time"] - med) / med * 100.0
        return df

    def fetch_race_targets(self, year: int, event_query: str) -> pd.DataFrame:
        """Fetch Grand Prix Race finish positions & points from OpenF1 session_result."""
        session_key = self.resolve_session_key(year, event_query, "R")
        drivers_df = self.get_drivers(session_key)
        res = self._get("session_result", {"session_key": session_key})
        if not res:
            return pd.DataFrame()

        drv_map, team_map = {}, {}
        if len(drivers_df) > 0:
            for _, r in drivers_df.iterrows():
                dn = int(r["driver_number"])
                drv_map[dn] = str(r.get("name_acronym", dn))
                team_map[dn] = str(r.get("team_name", ""))

        rows = []
        for item in res:
            dn = int(item["driver_number"])
            pos = pd.to_numeric(item.get("position"), errors="coerce")
            dnf = bool(item.get("dnf", False))
            dns = bool(item.get("dns", False))
            dsq = bool(item.get("dsq", False))
            rows.append(
                {
                    "Driver": drv_map.get(dn, str(dn)),
                    "Team": team_map.get(dn, ""),
                    "race_position": pos,
                    "race_points": pd.to_numeric(item.get("points"), errors="coerce"),
                    "race_status": "DNF" if dnf else ("DNS" if dns else ("DSQ" if dsq else "Finished")),
                    "race_classified": bool(pd.notna(pos) and not dnf and not dns and not dsq),
                }
            )
        df = pd.DataFrame(rows)
        # Fill unclassified DNF positions sequentially at back of grid if OpenF1 returns null position
        if len(df) > 0 and df["race_position"].isna().any():
            max_pos = int(df["race_position"].max(skipna=True)) if df["race_position"].notna().any() else 0
            na_idx = df[df["race_position"].isna()].index
            for offset, idx in enumerate(na_idx, start=1):
                df.loc[idx, "race_position"] = float(max_pos + offset)
        return df
