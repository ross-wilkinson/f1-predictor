"""Race weekend execution workflow: Standard (FP1-FP3) & Sprint (FP1->SQ->S) polling + fallback."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

import pandas as pd

from f1_predictor.config import WORKFLOW_CONFIG, WorkflowConfig
from f1_predictor.data.fastf1_loader import (
    FastF1Loader,
    SessionUnavailableError,
    WeekendFormat,
    WeekendInfo,
)
from f1_predictor.data.openf1_client import OpenF1Client
from f1_predictor.features.dataset import build_weekend_features
from f1_predictor.models.pooled_interaction import PooledInteractionModel
from f1_predictor.models.within_track import WithinTrackModel

logger = logging.getLogger(__name__)


@dataclass
class WeekendPredictionBundle:
    """Outputs of a live or historical race-weekend prediction run."""

    weekend_info: WeekendInfo
    stage: str
    sessions_used: list[str]
    used_fallback: bool
    features: pd.DataFrame
    corner_catalog: pd.DataFrame
    quali_predictions: pd.DataFrame
    race_predictions: pd.DataFrame
    notes: list[str]


class RaceWeekendWorkflow:
    """Orchestrates race-weekend data polling, fallback handling, and Q/R prediction.

    Implements the operational playbook:
      - Standard Weekend (FP1, FP2, FP3):
          Starts polling 35 minutes after FP3 concludes (30-120 min ingestion window);
          falls back to FP1 + FP2 if FP3 is still unavailable before Qualifying.
      - Sprint Weekend (FP1, SQ, Sprint, Quali, Race):
          Stage 'sprint': runs early Sprint predictions using FP1 telemetry.
          Stage 'gp': re-runs GP Qualifying & Race predictions incorporating FP1 + SQ + S
          once Sprint telemetry populates after parc fermé reopens.
    """

    def __init__(
        self,
        loader: FastF1Loader | None = None,
        openf1_client: OpenF1Client | None = None,
        cfg: WorkflowConfig = WORKFLOW_CONFIG,
        sleep_fn: Callable[[float], None] = time.sleep,
        now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self.loader = loader or FastF1Loader()
        self.openf1_client = openf1_client or OpenF1Client()
        self.cfg = cfg
        self._sleep = sleep_fn
        self._now = now_fn

    def determine_execution_plan(
        self,
        info: WeekendInfo,
        *,
        stage: str = "auto",
    ) -> tuple[str, list[str], list[str]]:
        """Return (resolved_stage, primary_sessions, fallback_sessions) for a weekend."""
        if info.weekend_format == WeekendFormat.STANDARD:
            return "gp", ["FP1", "FP2", "FP3"], ["FP1", "FP2"]

        # Sprint weekend
        if stage == "sprint":
            return "sprint", ["FP1"], ["FP1"]
        if stage == "gp":
            return "gp", ["FP1", "SQ", "S"], ["FP1", "SQ"]

        # Auto-detect stage based on current UTC clock vs session schedule
        now_ts = pd.Timestamp(self._now())
        sprint_ts = info.sessions.get("S")
        if sprint_ts is not None:
            if sprint_ts.tzinfo is None:
                sprint_ts = sprint_ts.tz_localize("UTC")
            # If Sprint has not started yet (or just started), run early Sprint stage off FP1
            if now_ts < sprint_ts + pd.Timedelta(minutes=self.cfg.poll_start_after_min):
                return "sprint", ["FP1"], ["FP1"]
        return "gp", ["FP1", "SQ", "S"], ["FP1", "SQ"]

    def _poll_for_latest_session(
        self,
        year: int,
        event: str | int,
        latest_session: str,
        *,
        max_wait_minutes: int,
        poll_interval_seconds: int,
    ) -> bool:
        """Poll FastF1 until `latest_session` telemetry is populated or timeout expires."""
        deadline = time.monotonic() + max_wait_minutes * 60.0
        attempt = 0
        while True:
            attempt += 1
            try:
                self.loader.load_session(year, event, latest_session, telemetry=True)
                logger.info(
                    "Session %s %s %s telemetry is ready (attempt %d).",
                    year,
                    event,
                    latest_session,
                    attempt,
                )
                return True
            except SessionUnavailableError as exc:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.warning(
                        "Timed out waiting for %s %s %s after %d attempts: %s",
                        year,
                        event,
                        latest_session,
                        attempt,
                        exc,
                    )
                    return False
                wait_s = min(float(poll_interval_seconds), remaining)
                logger.info(
                    "Waiting %.0fs for %s telemetry (%.1f min remaining)...",
                    wait_s,
                    latest_session,
                    remaining / 60.0,
                )
                self._sleep(wait_s)

    def run_weekend_prediction(
        self,
        year: int,
        event: str | int,
        quali_model: WithinTrackModel | PooledInteractionModel,
        race_model: WithinTrackModel | PooledInteractionModel,
        *,
        stage: str = "auto",
        poll: bool = False,
        max_wait_minutes: int | None = None,
        poll_interval_seconds: int | None = None,
        allow_openf1_fallback: bool = True,
        post_quali: bool = False,
    ) -> WeekendPredictionBundle:
        """Execute the complete race-weekend prediction pipeline with polling & fallback."""
        info = self.loader.get_weekend_info(year, event)
        resolved_stage, primary_sessions, fallback_sessions = self.determine_execution_plan(
            info, stage=stage
        )
        notes: list[str] = [
            f"Detected {info.weekend_format.value.upper()} weekend: {info.year} {info.event_name} ({info.circuit_key})",
            f"Execution stage='{resolved_stage}', target sessions={primary_sessions}",
        ]

        latest_session = primary_sessions[-1]
        used_fallback = False

        if poll:
            max_w = max_wait_minutes if max_wait_minutes is not None else self.cfg.max_poll_minutes
            interval = (
                poll_interval_seconds
                if poll_interval_seconds is not None
                else self.cfg.poll_interval_seconds
            )
            ready = self._poll_for_latest_session(
                year,
                event,
                latest_session,
                max_wait_minutes=max_w,
                poll_interval_seconds=interval,
            )
            if not ready and fallback_sessions != primary_sessions:
                used_fallback = True
                notes.append(
                    f"{latest_session} unavailable before deadline; falling back to {fallback_sessions}."
                )

        sessions_to_use = fallback_sessions if used_fallback else primary_sessions
        openf1 = self.openf1_client if allow_openf1_fallback else None

        features_df, _, corner_catalog = build_weekend_features(
            self.loader,
            year,
            event,
            practice_sessions=sessions_to_use,
            include_targets=post_quali,
            sprint_stage=resolved_stage,
            openf1_fallback=openf1,
        )
        if post_quali:
            # Drop race targets if they happened to exist for historical weekends so prediction stays strictly pre-Race
            for leak_col in ("race_position", "race_points", "race_status", "race_classified", "race_median_pace", "race_pace_delta"):
                if leak_col in features_df.columns:
                    features_df = features_df.drop(columns=[leak_col])
            notes.append("Post-Qualifying Race mode enabled: incorporating Saturday Qualifying grid & time deltas.")

        # Check whether the latest expected session actually loaded
        loaded_str = (
            str(features_df["sessions_used"].iloc[0])
            if "sessions_used" in features_df.columns and len(features_df) > 0
            else ""
        )
        loaded_sessions = [s for s in loaded_str.split(",") if s]
        if latest_session not in loaded_sessions and not used_fallback:
            used_fallback = True
            notes.append(
                f"{latest_session} missing from loaded sessions ({loaded_sessions}); proceeded with available practice fallback."
            )

        quali_preds = quali_model.predict_ranking(features_df)
        race_preds = race_model.predict_ranking(features_df)

        return WeekendPredictionBundle(
            weekend_info=info,
            stage=resolved_stage,
            sessions_used=loaded_sessions,
            used_fallback=used_fallback,
            features=features_df,
            corner_catalog=corner_catalog,
            quali_predictions=quali_preds,
            race_predictions=race_preds,
            notes=notes,
        )
