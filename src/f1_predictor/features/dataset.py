"""End-to-end weekend feature builder and multi-season dataset assembler."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from f1_predictor.config import PATHS, canonicalize_circuit_key
from f1_predictor.data.fastf1_loader import (
    FastF1Loader,
    SessionUnavailableError,
    WeekendFormat,
    WeekendInfo,
)
from f1_predictor.data.openf1_client import OpenF1Client, OpenF1Error
from f1_predictor.features.corners import extract_corner_and_speed_features
from f1_predictor.features.hierarchical import ensure_round_num_column
from f1_predictor.features.normalize import aggregate_session_features, normalize_session_deltas
from f1_predictor.features.stints import detect_rookie_fp1_drivers, extract_stint_features

logger = logging.getLogger(__name__)


def _load_stored_circuit_corners(circuit_key: str) -> tuple[pd.DataFrame, float]:
    """Load cached CircuitInfo corner coordinates for OpenF1 fallback corner slicing."""
    cat_path = PATHS.processed_dir / "circuit_corners.parquet"
    if not cat_path.exists():
        return pd.DataFrame(), float("nan")
    try:
        cat = pd.read_parquet(cat_path)
        canon = canonicalize_circuit_key(circuit_key)
        cat_keys = cat["circuit_key"].astype(str).map(canonicalize_circuit_key)
        sub = cat[cat_keys == canon].copy()
        if len(sub) == 0:
            return pd.DataFrame(), float("nan")
        track_len = float(sub["track_length_m"].iloc[0]) if "track_length_m" in sub.columns else float("nan")
        cols = [c for c in ("CornerId", "Number", "Letter", "Distance", "Angle", "X", "Y") if c in sub.columns]
        return sub[cols].reset_index(drop=True), track_len
    except Exception:
        return pd.DataFrame(), float("nan")


def _extract_raw_single_session_features(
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
    """Load one session (FastF1 primary, OpenF1 fallback) and extract raw stint + corner features."""
    skip_fastf1 = (
        openf1_fallback is not None
        and int(year) >= 2023
        and not (os.environ.get("F1_USERNAME") and os.environ.get("F1_PASSWORD"))
    )
    is_sprint_race = session_code.upper() == "S"

    try:
        if skip_fastf1:
            raise SessionUnavailableError(
                "Skipping unauthenticated FastF1 for 2023+; using OpenF1 fallback."
            )
        session = loader.load_session(year, event, session_code, telemetry=True)
        laps_df = loader.extract_normalized_laps(session)
        stint_df = extract_stint_features(laps_df, year=year, is_sprint_race=is_sprint_race)

        corners_df, track_len = loader.extract_circuit_corners(session)
        drv_tel = loader.extract_driver_representative_telemetry(session, top_n_laps=2)
        corner_res = extract_corner_and_speed_features(corners_df, drv_tel, track_len)

        merged = stint_df.merge(corner_res.driver_features, on="Driver", how="outer")
        return merged, corner_res.track_fingerprint, corner_res.corner_catalog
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
            stint_df = extract_stint_features(laps_df, year=year, is_sprint_race=is_sprint_race)

            corners_df, track_len = _load_stored_circuit_corners(circuit_key)
            if fetch_openf1_telemetry and len(corners_df) > 0:
                drv_tel = openf1_fallback.fetch_fastest_lap_telemetry(
                    year, q_str, session_code, track_length_m=track_len
                )
                corner_res = extract_corner_and_speed_features(corners_df, drv_tel, track_len)
                merged = stint_df.merge(corner_res.driver_features, on="Driver", how="outer")
                return merged, corner_res.track_fingerprint, corner_res.corner_catalog

            return stint_df, {}, pd.DataFrame()
        except OpenF1Error as o_exc:
            raise SessionUnavailableError(
                f"Both FastF1 and OpenF1 failed for {year} {event} {session_code}: {o_exc}"
            ) from exc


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
    raw_df, fp_dict, c_cat = _extract_raw_single_session_features(
        loader,
        year,
        event,
        session_code,
        openf1_fallback=openf1_fallback,
        event_query=event_query,
        circuit_key=circuit_key,
        fetch_openf1_telemetry=fetch_openf1_telemetry,
    )
    return normalize_session_deltas(raw_df), fp_dict, c_cat


def _extract_fastf1_sprint_targets(
    loader: FastF1Loader,
    year: int,
    event: str | int,
    info: WeekendInfo,
) -> pd.DataFrame:
    """Extract FastF1 Sprint Race (and Sprint Qualifying if present) positions & points."""
    rows_by_drv: dict[str, dict[str, Any]] = {}
    if "S" in info.sessions:
        try:
            s_sess = loader.load_session(year, event, "S", telemetry=False)
            res = getattr(s_sess, "results", None)
            if res is not None and len(res) > 0:
                for _, r in res.iterrows():
                    drv = str(r.get("Abbreviation", "")).strip()
                    if not drv:
                        continue
                    rows_by_drv.setdefault(drv, {"Driver": drv})
                    rows_by_drv[drv]["sprint_race_pos"] = pd.to_numeric(r.get("Position"), errors="coerce")
                    pts = pd.to_numeric(r.get("Points"), errors="coerce")
                    rows_by_drv[drv]["sprint_points"] = float(pts) if pd.notna(pts) else 0.0
        except Exception as exc:
            logger.debug("Could not extract Sprint targets for %s %s: %s", year, event, exc)

    if "SQ" in info.sessions:
        try:
            sq_sess = loader.load_session(year, event, "SQ", telemetry=False)
            res = getattr(sq_sess, "results", None)
            if res is not None and len(res) > 0:
                for _, r in res.iterrows():
                    drv = str(r.get("Abbreviation", "")).strip()
                    if not drv:
                        continue
                    rows_by_drv.setdefault(drv, {"Driver": drv})
                    rows_by_drv[drv]["sprint_quali_pos"] = pd.to_numeric(r.get("Position"), errors="coerce")
        except Exception as exc:
            logger.debug("Could not extract Sprint Qualifying targets for %s %s: %s", year, event, exc)

    return pd.DataFrame(list(rows_by_drv.values())) if rows_by_drv else pd.DataFrame()


def _coalesce_team_series(df: pd.DataFrame, col_a: str, col_b: str) -> pd.Series:
    sa = df[col_a] if col_a in df.columns else pd.Series("", index=df.index, dtype=object)
    sb = df[col_b] if col_b in df.columns else pd.Series("", index=df.index, dtype=object)
    sa_clean = sa.where(sa.notna() & (sa.astype(str).str.strip() != "") & (sa.astype(str).str.lower() != "nan"))
    sb_clean = sb.where(sb.notna() & (sb.astype(str).str.strip() != "") & (sb.astype(str).str.lower() != "nan"))
    return sa_clean.combine_first(sb_clean).fillna("")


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
        sprint_stage: For Sprint weekends, 'sprint' uses FP1 only; 'gp' uses FP1 + SQ + S (or FP1 + FP2 + S in 2022).
        openf1_fallback: Optional OpenF1Client fallback.
    """
    info = loader.get_weekend_info(year, event)
    canon_ckey = canonicalize_circuit_key(info.circuit_key or info.location, info.event_name)
    is_sprint = info.weekend_format == WeekendFormat.SPRINT

    explicit_weights: dict[str, float] | None = None
    if practice_sessions is None:
        if is_sprint:
            if sprint_stage == "sprint":
                target_sessions = ["FP1"]
            elif "SQ" not in info.sessions and "FP2" in info.sessions:
                # 2022 Sprint format: FP1 -> Q -> FP2 -> S -> R
                target_sessions = ["FP1", "FP2", "S"]
                explicit_weights = {"S": 0.45, "FP2": 0.35, "FP1": 0.20}
            else:
                target_sessions = ["FP1", "SQ", "S"]
        else:
            target_sessions = ["FP1", "FP2", "FP3"]
    else:
        target_sessions = list(practice_sessions)

    raw_session_dfs: dict[str, pd.DataFrame] = {}
    fingerprints: list[dict[str, float]] = []
    corner_catalog = pd.DataFrame()

    if fetch_openf1_telemetry is None:
        fetch_openf1_telemetry = os.environ.get("F1_OPENF1_TELEMETRY", "1") != "0"

    for idx, code in enumerate(target_sessions):
        is_primary_tel_session = fetch_openf1_telemetry and (idx == len(target_sessions) - 1)
        try:
            raw_df, fp_dict, c_cat = _extract_raw_single_session_features(
                loader,
                year,
                event,
                code,
                openf1_fallback=openf1_fallback,
                event_query=info.location or info.event_name,
                circuit_key=canon_ckey,
                fetch_openf1_telemetry=is_primary_tel_session,
            )
            if len(raw_df) > 0:
                raw_session_dfs[code] = raw_df
            if fp_dict:
                fingerprints.append(fp_dict)
            if len(c_cat) > 0:
                corner_catalog = c_cat
        except SessionUnavailableError as exc:
            logger.warning("Skipping unavailable session %s %s %s: %s", year, event, code, exc)

    if not raw_session_dfs:
        raise SessionUnavailableError(
            f"No practice sessions could be loaded for {year} {info.event_name} ({target_sessions})."
        )

    # Optionally load Q/R/Sprint targets first so rookie FP1 detection also sees Q/R race drivers
    q_targets = pd.DataFrame()
    r_targets = pd.DataFrame()
    s_targets = pd.DataFrame()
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
            if openf1_fallback is not None:
                try:
                    q_targets = openf1_fallback.fetch_qualifying_targets(year, q_query)
                except Exception as o_exc:
                    logger.warning("OpenF1 Qualifying target fallback failed for %s %s: %s", year, event, o_exc)
            else:
                logger.warning("Could not load Qualifying targets for %s %s: %s", year, event, exc)

        try:
            if skip_f1_targets:
                raise SessionUnavailableError("Routing 2023+ targets to OpenF1 fallback.")
            r_sess = loader.load_session(year, event, "R", telemetry=False)
            r_targets = loader.extract_race_targets(
                r_sess,
                quali_targets=q_targets if len(q_targets) > 0 else None,
            )
            if is_sprint:
                s_targets = _extract_fastf1_sprint_targets(loader, year, event, info)
        except Exception as exc:
            if openf1_fallback is not None:
                try:
                    r_targets = openf1_fallback.fetch_race_targets(year, q_query)
                except Exception as o_exc:
                    logger.warning("OpenF1 Race target fallback failed for %s %s: %s", year, event, o_exc)
            else:
                logger.warning("Could not load Race targets for %s %s: %s", year, event, exc)

    # Filter FP1-only rookie testers so they never skew FP1 medians or overwrite race baselines
    if "FP1" in raw_session_dfs:
        other_drivers: set[str] = set()
        for code, df in raw_session_dfs.items():
            if code != "FP1" and "Driver" in df.columns:
                other_drivers.update(str(d).strip() for d in df["Driver"].dropna() if str(d).strip())
        for tdf in (q_targets, r_targets):
            if len(tdf) > 0 and "Driver" in tdf.columns:
                other_drivers.update(str(d).strip() for d in tdf["Driver"].dropna() if str(d).strip())
        rookies = detect_rookie_fp1_drivers(raw_session_dfs["FP1"], other_drivers)
        if rookies:
            filtered_fp1 = raw_session_dfs["FP1"][~raw_session_dfs["FP1"]["Driver"].isin(rookies)].copy()
            if len(filtered_fp1) > 0:
                raw_session_dfs["FP1"] = filtered_fp1

    session_dfs = {code: normalize_session_deltas(rdf) for code, rdf in raw_session_dfs.items()}

    # On 2022-2023 Sprint weekends with include_targets=True, keep Qualifying features strictly pre-Q (FP1)
    # while aggregating race long-run features across all pre-Race sessions (including FP2/S).
    if include_targets and is_sprint and int(year) <= 2023 and sprint_stage == "gp":
        agg = aggregate_session_features(
            session_dfs,
            explicit_weights,
            circuit_key=canon_ckey,
            year=year,
            is_sprint=True,
            stage="gp",
        )
        if "FP1" in session_dfs:
            pq_agg = aggregate_session_features(
                {"FP1": session_dfs["FP1"]},
                None,
                circuit_key=canon_ckey,
                year=year,
                is_sprint=True,
                stage="pre_quali",
            )
            quali_feature_cols = [
                "quali_pace_delta",
                "best_lap_delta",
                "s1_delta",
                "s2_delta",
                "s3_delta",
                "theoretical_best_delta",
                "ideal_lap_gap_delta",
                "speed_trap_delta",
                "top_speed_delta",
                "full_throttle_pct_delta",
                "slow_corner_delta",
                "medium_corner_delta",
                "fast_corner_delta",
            ]
            pq_cols = [c for c in quali_feature_cols if c in pq_agg.columns]
            if pq_cols and len(pq_agg) > 0:
                pq_idx = pq_agg.drop_duplicates("Driver").set_index("Driver")
                for col in quali_feature_cols:
                    agg[col] = agg["Driver"].map(pq_idx[col]) if col in pq_idx.columns else np.nan
            else:
                for col in quali_feature_cols:
                    agg[col] = np.nan
        else:
            for col in (
                "quali_pace_delta",
                "best_lap_delta",
                "s1_delta",
                "s2_delta",
                "s3_delta",
                "theoretical_best_delta",
                "ideal_lap_gap_delta",
                "speed_trap_delta",
                "top_speed_delta",
                "full_throttle_pct_delta",
                "slow_corner_delta",
                "medium_corner_delta",
                "fast_corner_delta",
            ):
                agg[col] = np.nan
    else:
        agg = aggregate_session_features(
            session_dfs,
            explicit_weights,
            circuit_key=canon_ckey,
            year=year,
            is_sprint=is_sprint,
            stage=sprint_stage,
        )

    agg["year"] = info.year
    agg["round_number"] = info.round_number
    agg["event_name"] = info.event_name
    agg["circuit_key"] = canon_ckey
    agg["weekend_format"] = info.weekend_format.value

    if fingerprints:
        fp_keys = fingerprints[0].keys()
        for k in fp_keys:
            vals = [d[k] for d in fingerprints if k in d and np.isfinite(d[k])]
            agg[k] = float(np.median(vals)) if vals else np.nan

    if include_targets:
        if len(q_targets) > 0:
            q_work = q_targets.rename(columns={"Team": "_Team_q"})
            agg = agg.merge(q_work, on="Driver", how="outer")
            agg["Team"] = _coalesce_team_series(agg, "Team", "_Team_q")
            agg = agg.drop(columns=["_Team_q"], errors="ignore")

        if len(r_targets) > 0:
            r_work = r_targets.rename(columns={"Team": "_Team_r"})
            agg = agg.merge(r_work, on="Driver", how="outer")
            agg["Team"] = _coalesce_team_series(agg, "Team", "_Team_r")
            agg = agg.drop(columns=["_Team_r"], errors="ignore")

        if len(s_targets) > 0:
            agg = agg.merge(s_targets, on="Driver", how="left")
            if "S" in session_dfs and "long_run_pace_delta" in session_dfs["S"].columns:
                s_idx = session_dfs["S"].drop_duplicates("Driver").set_index("Driver")
                for col in ("long_run_pace_delta", "tire_deg_slope_delta", "long_run_consistency_delta"):
                    if col in s_idx.columns:
                        agg[col] = agg["Driver"].map(s_idx[col]).combine_first(agg[col])
            if "SQ" in session_dfs and "quali_pace_delta" in session_dfs["SQ"].columns:
                sq_idx = session_dfs["SQ"].drop_duplicates("Driver").set_index("Driver")
                agg["sprint_quali_pace_delta"] = agg["Driver"].map(sq_idx["quali_pace_delta"])

        # Keep weekend metadata populated for outer-merged drivers (e.g., mid-weekend substitutes)
        agg["year"] = info.year
        agg["round_number"] = info.round_number
        agg["event_name"] = info.event_name
        agg["circuit_key"] = canon_ckey
        agg["weekend_format"] = info.weekend_format.value
        for k in ("pct_slow_corners", "pct_medium_corners", "pct_fast_corners", "straight_fraction", "corners_per_km", "n_corners", "mean_apex_speed_kmh"):
            if k in agg.columns and agg[k].notna().any():
                agg[k] = agg[k].fillna(float(agg[k].dropna().iloc[0]))
        if "race_date" in agg.columns and agg["race_date"].notna().any():
            agg["race_date"] = agg["race_date"].fillna(str(agg["race_date"].dropna().iloc[0]))

        # Retain only genuine GP competitors when Q/R targets were fetched
        if len(q_targets) > 0 or len(r_targets) > 0:
            competitors: set[str] = set()
            if len(q_targets) > 0:
                competitors.update(q_targets["Driver"].dropna().astype(str))
            if len(r_targets) > 0:
                competitors.update(r_targets["Driver"].dropna().astype(str))
            agg = agg[agg["Driver"].astype(str).isin(competitors)].reset_index(drop=True)

        if "quali_best_time" in agg.columns:
            q_missing = agg["quali_best_time"].isna()
            if "quali_no_time_flag" in agg.columns:
                agg["quali_no_time_flag"] = agg["quali_no_time_flag"].fillna(q_missing).astype(bool)
            else:
                agg["quali_no_time_flag"] = q_missing.astype(bool)
        if "pit_lane_start_flag" in agg.columns:
            agg["pit_lane_start_flag"] = agg["pit_lane_start_flag"].fillna(False).astype(bool)
        if "sprint_points" not in agg.columns:
            agg["sprint_points"] = 0.0
        else:
            agg["sprint_points"] = pd.to_numeric(agg["sprint_points"], errors="coerce").fillna(0.0)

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
            if "circuit_key" in prev.columns:
                prev["circuit_key"] = prev["circuit_key"].astype(str).map(canonicalize_circuit_key)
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
            canon_ckey = canonicalize_circuit_key(info.circuit_key or info.location, info.event_name)
            if (info.year, canon_ckey) in existing_keys:
                logger.info("Already cached: %d %s (%s)", info.year, info.event_name, canon_ckey)
                continue
            logger.info("Processing %d %s (%s)...", info.year, info.event_name, canon_ckey)
            df, _, _ = build_weekend_features(
                loader,
                year,
                event,
                include_targets=True,
                openf1_fallback=openf1,
                fetch_openf1_telemetry=os.environ.get("F1_OPENF1_TELEMETRY", "1") != "0",
            )
            frames.append(df)
            existing_keys.add((info.year, canon_ckey))
            if output_path is not None:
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
    if "round_num" not in combined.columns or combined["round_num"].isna().any():
        combined["round_num"] = ensure_round_num_column(combined)
    combined = combined.sort_values(["year", "round_num", "circuit_key", "Driver"]).reset_index(drop=True)

    # Strictly causal chronological forward-fill for static circuit layout fingerprints
    for col in (
        "pct_slow_corners",
        "pct_medium_corners",
        "pct_fast_corners",
        "straight_fraction",
        "corners_per_km",
        "n_corners",
        "mean_apex_speed_kmh",
    ):
        if col in combined.columns and "circuit_key" in combined.columns:
            combined[col] = combined.groupby("circuit_key", sort=False)[col].ffill()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(out_file, index=False)
    return combined
