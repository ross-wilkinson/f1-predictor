"""End-to-end weekend feature builder and multi-season dataset assembler."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from f1_predictor.config import PATHS, WORKFLOW_CONFIG
from f1_predictor.data.fastf1_loader import (
    FastF1Loader,
    SessionUnavailableError,
    WeekendFormat,
    WeekendInfo,
)
from f1_predictor.data.openf1_client import OpenF1Client, OpenF1Error
from f1_predictor.features.corners import extract_corner_and_speed_features
from f1_predictor.features.normalize import aggregate_session_features, normalize_session_deltas
from f1_predictor.features.stints import extract_stint_features

logger = logging.getLogger(__name__)


def _load_stored_circuit_corners(circuit_key: str) -> tuple[pd.DataFrame, float]:
    """Load cached CircuitInfo corner coordinates for OpenF1 fallback corner slicing."""
    cat_path = PATHS.processed_dir / "circuit_corners.parquet"
    if not cat_path.exists():
        return pd.DataFrame(), float("nan")
    try:
        cat = pd.read_parquet(cat_path)
        sub = cat[cat["circuit_key"] == circuit_key].copy()
        if len(sub) == 0:
            return pd.DataFrame(), float("nan")
        track_len = float(sub["track_length_m"].iloc[0]) if "track_length_m" in sub.columns else float("nan")
        cols = [c for c in ("CornerId", "Number", "Letter", "Distance", "Angle", "X", "Y") if c in sub.columns]
        return sub[cols].reset_index(drop=True), track_len
    except Exception:
        return pd.DataFrame(), float("nan")


def _extract_single_session_features(
    loader: FastF1Loader,
    year: int,
    event: str | int,
    session_code: str,
    *,
    openf1_fallback: OpenF1Client | None = None,
    event_query: str = "",
    circuit_key: str = "",
    fetch_openf1_telemetry: bool = True,
) -> tuple[pd.DataFrame, dict[str, float], pd.DataFrame]:
    """Load one session (FastF1 primary, OpenF1 fallback) and extract normalized driver deltas."""
    # If year >= 2023 and no F1 account credentials are configured, FastF1 3.10+ live-timing
    # auth gate blocks unauthenticated downloads; route directly to OpenF1 fallback if provided.
    skip_fastf1 = (
        openf1_fallback is not None
        and int(year) >= 2023
        and not (os.environ.get("F1_USERNAME") and os.environ.get("F1_PASSWORD"))
    )

    try:
        if skip_fastf1:
            raise SessionUnavailableError(
                "Skipping unauthenticated FastF1 for 2023+; using OpenF1 fallback."
            )
        session = loader.load_session(year, event, session_code, telemetry=True)
        laps_df = loader.extract_normalized_laps(session)
        stint_df = extract_stint_features(laps_df)

        corners_df, track_len = loader.extract_circuit_corners(session)
        drv_tel = loader.extract_driver_representative_telemetry(session, top_n_laps=2)
        corner_res = extract_corner_and_speed_features(corners_df, drv_tel, track_len)

        merged = stint_df.merge(corner_res.driver_features, on="Driver", how="outer")
        norm = normalize_session_deltas(merged)
        return norm, corner_res.track_fingerprint, corner_res.corner_catalog
    except SessionUnavailableError as exc:
        if openf1_fallback is None:
            raise
        logger.info(
            "Using OpenF1 fallback for %s %s %s (%s)",
            year,
            event,
            session_code,
            exc,
        )
        try:
            q_str = event_query or str(event)
            laps_df = openf1_fallback.fetch_normalized_laps(year, q_str, session_code)
            if len(laps_df) == 0:
                raise SessionUnavailableError("OpenF1 returned 0 laps.")
            stint_df = extract_stint_features(laps_df)

            corners_df, track_len = _load_stored_circuit_corners(circuit_key)
            if fetch_openf1_telemetry and len(corners_df) > 0:
                drv_tel = openf1_fallback.fetch_fastest_lap_telemetry(
                    year, q_str, session_code, track_length_m=track_len
                )
                corner_res = extract_corner_and_speed_features(corners_df, drv_tel, track_len)
                merged = stint_df.merge(corner_res.driver_features, on="Driver", how="outer")
                norm = normalize_session_deltas(merged)
                return norm, corner_res.track_fingerprint, corner_res.corner_catalog

            norm = normalize_session_deltas(stint_df)
            return norm, {}, pd.DataFrame()
        except OpenF1Error as o_exc:
            raise SessionUnavailableError(
                f"Both FastF1 and OpenF1 failed for {year} {event} {session_code}: {o_exc}"
            ) from exc


def build_weekend_features(
    loader: FastF1Loader,
    year: int,
    event: str | int,
    *,
    practice_sessions: Sequence[str] | None = None,
    include_targets: bool = True,
    sprint_stage: str = "gp",
    openf1_fallback: OpenF1Client | None = None,
    fetch_openf1_telemetry: bool | None = None,
) -> tuple[pd.DataFrame, WeekendInfo, pd.DataFrame]:
    """Build aggregated weekend driver feature table (+ optional Q/R targets) and corner catalog.

    Args:
        loader: Configured FastF1Loader.
        year: Championship year.
        event: Grand Prix name, location, or round number.
        practice_sessions: Optional explicit list of sessions to use (e.g., ["FP1", "FP2"]).
        include_targets: If True, also fetch Qualifying (Q) and Race (R) outcomes.
        sprint_stage: For Sprint weekends, 'sprint' uses FP1 only; 'gp' uses FP1 + SQ + S.
        openf1_fallback: Optional OpenF1Client fallback.
    """
    info = loader.get_weekend_info(year, event)

    if practice_sessions is None:
        if info.weekend_format == WeekendFormat.SPRINT:
            if sprint_stage == "sprint":
                target_sessions = ["FP1"]
                weights = WORKFLOW_CONFIG.sprint_early_weights
            else:
                target_sessions = ["FP1", "SQ", "S"]
                weights = WORKFLOW_CONFIG.sprint_gp_weights
        else:
            target_sessions = ["FP1", "FP2", "FP3"]
            weights = WORKFLOW_CONFIG.standard_session_weights
    else:
        target_sessions = list(practice_sessions)
        if info.weekend_format == WeekendFormat.SPRINT:
            weights = WORKFLOW_CONFIG.sprint_gp_weights
        else:
            weights = WORKFLOW_CONFIG.standard_session_weights

    session_dfs: dict[str, pd.DataFrame] = {}
    fingerprints: list[dict[str, float]] = []
    corner_catalog = pd.DataFrame()

    if fetch_openf1_telemetry is None:
        fetch_openf1_telemetry = os.environ.get("F1_OPENF1_TELEMETRY", "1") != "0"

    for idx, code in enumerate(target_sessions):
        # For OpenF1 fallback, pull full per-driver car_data on the final (most representative)
        # session (e.g. FP3 or S/FP1) to keep API calls snappy while still getting full corner speeds!
        is_primary_tel_session = fetch_openf1_telemetry and (idx == len(target_sessions) - 1)
        try:
            norm_df, fp_dict, c_cat = _extract_single_session_features(
                loader,
                year,
                event,
                code,
                openf1_fallback=openf1_fallback,
                event_query=info.location or info.event_name,
                circuit_key=info.circuit_key,
                fetch_openf1_telemetry=is_primary_tel_session,
            )
            if len(norm_df) > 0:
                session_dfs[code] = norm_df
            if fp_dict:
                fingerprints.append(fp_dict)
            if len(c_cat) > 0:
                corner_catalog = c_cat
        except SessionUnavailableError as exc:
            logger.warning("Skipping unavailable session %s %s %s: %s", year, event, code, exc)

    if not session_dfs:
        raise SessionUnavailableError(
            f"No practice sessions could be loaded for {year} {info.event_name} ({target_sessions})."
        )

    agg = aggregate_session_features(session_dfs, weights)
    agg["year"] = info.year
    agg["round_number"] = info.round_number
    agg["event_name"] = info.event_name
    agg["circuit_key"] = info.circuit_key
    agg["weekend_format"] = info.weekend_format.value

    # Attach averaged track-layout fingerprint across sessions
    if fingerprints:
        fp_keys = fingerprints[0].keys()
        for k in fp_keys:
            vals = [d[k] for d in fingerprints if k in d and np.isfinite(d[k])]
            agg[k] = float(np.median(vals)) if vals else np.nan

    if include_targets:
        q_query = info.location or info.event_name
        skip_f1_targets = (
            openf1_fallback is not None
            and int(year) >= 2023
            and not (os.environ.get("F1_USERNAME") and os.environ.get("F1_PASSWORD"))
        )
        try:
            if skip_f1_targets:
                raise SessionUnavailableError("Routing 2023+ targets to OpenF1 fallback.")
            q_sess = loader.load_session(year, event, "Q", telemetry=False)
            q_targets = loader.extract_qualifying_targets(q_sess)
        except Exception as exc:
            q_targets = pd.DataFrame()
            if openf1_fallback is not None:
                try:
                    q_targets = openf1_fallback.fetch_qualifying_targets(year, q_query)
                except Exception as o_exc:
                    logger.warning("OpenF1 Qualifying target fallback failed for %s %s: %s", year, event, o_exc)
            else:
                logger.warning("Could not load Qualifying targets for %s %s: %s", year, event, exc)
        if len(q_targets) > 0:
            q_cols = [c for c in q_targets.columns if c != "Team"]
            agg = agg.merge(q_targets[q_cols], on="Driver", how="left")

        try:
            if skip_f1_targets:
                raise SessionUnavailableError("Routing 2023+ targets to OpenF1 fallback.")
            r_sess = loader.load_session(year, event, "R", telemetry=False)
            r_targets = loader.extract_race_targets(r_sess)
        except Exception as exc:
            r_targets = pd.DataFrame()
            if openf1_fallback is not None:
                try:
                    r_targets = openf1_fallback.fetch_race_targets(year, q_query)
                except Exception as o_exc:
                    logger.warning("OpenF1 Race target fallback failed for %s %s: %s", year, event, o_exc)
            else:
                logger.warning("Could not load Race targets for %s %s: %s", year, event, exc)
        if len(r_targets) > 0:
            r_cols = [c for c in r_targets.columns if c != "Team"]
            agg = agg.merge(r_targets[r_cols], on="Driver", how="left")

    return agg, info, corner_catalog


def build_multi_weekend_dataset(
    loader: FastF1Loader,
    weekends: Sequence[tuple[int, str | int]],
    *,
    output_path: Path | str | None = None,
    use_cache_file: bool = True,
) -> pd.DataFrame:
    """Build and persist a multi-year, multi-circuit modeling dataset."""
    frames: list[pd.DataFrame] = []
    out_file = Path(output_path) if output_path else PATHS.processed_dir / "f1_weekend_dataset.parquet"
    existing_keys: set[tuple[int, str]] = set()

    if use_cache_file and out_file.exists():
        try:
            prev = pd.read_parquet(out_file)
            frames.append(prev)
            for y, ck in zip(prev["year"], prev["circuit_key"]):
                existing_keys.add((int(y), str(ck)))
            logger.info("Loaded %d cached rows (%d weekends) from %s", len(prev), len(existing_keys), out_file)
        except Exception as exc:
            logger.warning("Could not read existing dataset %s: %s", out_file, exc)

    openf1 = OpenF1Client()
    for year, event in weekends:
        try:
            info = loader.get_weekend_info(year, event)
            if (info.year, info.circuit_key) in existing_keys:
                logger.info("Already cached: %d %s (%s)", info.year, info.event_name, info.circuit_key)
                continue
            logger.info("Processing %d %s (%s)...", info.year, info.event_name, info.circuit_key)
            df, _, _ = build_weekend_features(
                loader,
                year,
                event,
                include_targets=True,
                openf1_fallback=openf1,
                fetch_openf1_telemetry=os.environ.get("F1_OPENF1_TELEMETRY", "1") != "0",
            )
            frames.append(df)
            existing_keys.add((info.year, info.circuit_key))
            # Persist incrementally so partial progress is never lost
            combined = pd.concat(frames, ignore_index=True)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            combined.to_parquet(out_file, index=False)
        except Exception as exc:
            logger.error("Failed building weekend %s %s: %s", year, event, exc)

    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=["year", "circuit_key", "Driver"], keep="last"
    )
    # Backfill static circuit layout fingerprints from telemetry-enriched years of the same circuit
    for col in (
        "pct_slow_corners",
        "pct_medium_corners",
        "pct_fast_corners",
        "straight_fraction",
        "corners_per_km",
        "n_corners",
    ):
        if col in combined.columns and "circuit_key" in combined.columns:
            combined[col] = combined[col].fillna(
                combined.groupby("circuit_key")[col].transform("median")
            )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(out_file, index=False)
    return combined
