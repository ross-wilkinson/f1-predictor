"""Pull and build all 22 rounds of the 2022 F1 season from FastF1's free historical archive.

Resumable runner that:
  1. Uses FastF1's free historical cache under ``data/cache/`` (no F1TV credentials).
  2. Fetches all 22 rounds (19 standard + 3 Sprint weekends: Imola, Austria, Sao Paulo)
     with polite pacing (``--sleep 1.0`` seconds between session fetches).
  3. Enforces 2022 Sprint pre-Qualifying zero-leakage (``FP1`` ONLY for Quali features,
     ``FP1 + FP2 + S`` for Race features).
  4. Pre-warms ``Q`` telemetry (``telemetry=True``) for uniform Top-10 Qualifying
     Telemetry Theatre export across all 22 rounds.
  5. Merges 2022 FastF1 rows with existing 2023-2026 OpenF1 data into
     ``data/processed/f1_weekend_dataset.parquet``.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_full_openf1_dataset import (  # noqa: E402
    _CORNER_SPEED_COLS,
    _attach_causal_circuit_fingerprints,
    _merge_cached_corner_speeds,
)
from f1_predictor.config import PATHS, canonicalize_circuit_key  # noqa: E402
from f1_predictor.data.fastf1_loader import FastF1Loader  # noqa: E402
from f1_predictor.features.dataset import build_weekend_features  # noqa: E402
from f1_predictor.features.hierarchical import (  # noqa: E402
    DEFAULT_2022_CALENDAR_ROUNDS,
    DEFAULT_2022_ROUND_NUMS,
    compute_hierarchical_features,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


class PacedFastF1Loader(FastF1Loader):
    """FastF1Loader wrapper that sleeps politely between session loads."""

    def __init__(self, cache_dir: Path | str | None = None, sleep_sec: float = 1.0) -> None:
        super().__init__(cache_dir=cache_dir)
        self.sleep_sec = float(sleep_sec)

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
        res = super().load_session(
            year,
            event,
            session_code,
            telemetry=telemetry,
            weather=weather,
            messages=messages,
        )
        if self.sleep_sec > 0.0:
            time.sleep(self.sleep_sec)
        return res


def build_full_2022_dataset(
    *,
    rounds: list[int] | None = None,
    sleep_sec: float = 1.0,
    force: bool = False,
    warm_quali_telemetry: bool = True,
    merge_with_openf1: bool = True,
) -> pd.DataFrame:
    """Fetch/cache all 22 rounds of 2022 via FastF1 and merge with 2023-2026 OpenF1."""
    loader = PacedFastF1Loader(PATHS.cache_dir, sleep_sec=sleep_sec)
    schedule = loader.get_schedule(2022)
    schedule = schedule[pd.to_numeric(schedule["RoundNumber"], errors="coerce") > 0].sort_values("RoundNumber")

    ckpt_path = PATHS.processed_dir / "f1_fastf1_2022.parquet"
    frames: list[pd.DataFrame] = []
    cached_rounds: set[int] = set()

    target_rounds = set(rounds) if rounds else set(int(r) for r in schedule["RoundNumber"])

    if ckpt_path.exists():
        prev = pd.read_parquet(ckpt_path)
        if len(prev) > 0:
            prev["circuit_key"] = prev["circuit_key"].astype(str).map(canonicalize_circuit_key)
            if force and rounds is not None and "calendar_round" in prev.columns:
                keep_prev = prev[~pd.to_numeric(prev["calendar_round"], errors="coerce").isin(target_rounds)].copy()
                if len(keep_prev) > 0:
                    frames.append(keep_prev)
            elif not force:
                frames.append(prev)
                if "calendar_round" in prev.columns:
                    cached_rounds = {int(r) for r in pd.to_numeric(prev["calendar_round"], errors="coerce").dropna()}
                logger.info("Resuming 2022 build: %d rows across %d cached rounds.", len(prev), len(cached_rounds))

    for _, ev in schedule.iterrows():
        rnd = int(ev["RoundNumber"])
        if rnd not in target_rounds:
            continue
        ev_name = str(ev["EventName"])
        loc = str(ev["Location"])
        ckey = canonicalize_circuit_key(loc, ev_name)

        if rnd in cached_rounds and not force:
            logger.info("[2022 R%02d] %-24s (%s) already in checkpoint.", rnd, ev_name, ckey)
            if warm_quali_telemetry:
                try:
                    loader.load_session(2022, rnd, "Q", telemetry=True)
                except Exception as exc:
                    logger.warning("[2022 R%02d] Failed warming Q telemetry: %s", rnd, exc)
            continue

        logger.info("[2022 R%02d] Fetching & building %-24s (%s)...", rnd, ev_name, ckey)
        df_wk, info, _ = build_weekend_features(
            loader,
            2022,
            rnd,
            include_targets=True,
            openf1_fallback=None,
        )
        df_wk["circuit_key"] = df_wk["circuit_key"].astype(str).map(canonicalize_circuit_key)
        df_wk["calendar_round"] = df_wk["circuit_key"].map(DEFAULT_2022_CALENDAR_ROUNDS).fillna(rnd).astype(int)
        df_wk["round_num"] = df_wk["circuit_key"].map(DEFAULT_2022_ROUND_NUMS).fillna(rnd).astype(int)
        df_wk["round_number"] = df_wk["calendar_round"]

        if warm_quali_telemetry:
            try:
                loader.load_session(2022, rnd, "Q", telemetry=True)
            except Exception as exc:
                logger.warning("[2022 R%02d] Failed warming Q telemetry: %s", rnd, exc)

        frames.append(df_wk)
        combined_2022 = (
            pd.concat(frames, ignore_index=True, sort=False)
            .drop_duplicates(subset=["year", "circuit_key", "Driver"], keep="last")
            .sort_values(["round_num", "circuit_key", "Driver"])
            .reset_index(drop=True)
        )
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        combined_2022.to_parquet(ckpt_path, index=False)
        logger.info(
            "[2022 R%02d] Saved checkpoint: %d rows across %d rounds (%s -> %d drivers).",
            rnd,
            len(combined_2022),
            combined_2022["circuit_key"].nunique(),
            info.weekend_format.value,
            len(df_wk),
        )

    df_2022 = pd.read_parquet(ckpt_path) if ckpt_path.exists() else pd.DataFrame()
    if len(df_2022) == 0:
        raise RuntimeError("No 2022 FastF1 rows were built.")

    if not merge_with_openf1:
        return df_2022

    openf1_path = PATHS.processed_dir / "f1_openf1_2023_2026.parquet"
    weekend_path = PATHS.processed_dir / "f1_weekend_dataset.parquet"
    corner_speeds_path = PATHS.processed_dir / "openf1_driver_corner_speeds.parquet"
    openf1_cache_dir = PATHS.root / "data" / "openf1_cache"

    if openf1_path.exists():
        openf1_df = pd.read_parquet(openf1_path)
    elif weekend_path.exists():
        prev_all = pd.read_parquet(weekend_path)
        openf1_df = prev_all[prev_all["year"] >= 2023].copy()
    else:
        openf1_df = pd.DataFrame()

    frames_all = [f for f in (df_2022, openf1_df) if len(f) > 0]
    combined = pd.concat(frames_all, ignore_index=True, sort=False)
    combined["circuit_key"] = combined["circuit_key"].astype(str).map(canonicalize_circuit_key)
    combined = combined.drop_duplicates(subset=["year", "circuit_key", "Driver"], keep="last").reset_index(drop=True)

    for col in _CORNER_SPEED_COLS:
        if col not in combined.columns:
            combined[col] = np.nan

    combined = _merge_cached_corner_speeds(combined, corner_speeds_path)
    combined = _attach_causal_circuit_fingerprints(combined, openf1_cache_dir)
    combined = compute_hierarchical_features(combined)

    weekend_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(weekend_path, index=False)
    logger.info(
        "Merged full dataset saved -> %s (%d rows across %d weekends, 2022=%d rounds).",
        weekend_path,
        len(combined),
        combined.groupby(["year", "circuit_key"]).ngroups,
        combined[combined["year"] == 2022]["circuit_key"].nunique(),
    )
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch & build all 22 rounds of 2022 via FastF1")
    parser.add_argument("--rounds", nargs="+", type=int, default=None, help="Optional subset of 2022 round numbers (1..22)")
    parser.add_argument("--sleep", type=float, default=1.0, help="Polite sleep seconds between FastF1 session loads")
    parser.add_argument("--force", action="store_true", help="Rebuild rounds even if already checkpointed")
    parser.add_argument("--no-warm-quali", action="store_true", help="Skip warming Q telemetry=True cache")
    parser.add_argument("--no-merge", action="store_true", help="Skip merging into f1_weekend_dataset.parquet")
    args = parser.parse_args()

    build_full_2022_dataset(
        rounds=args.rounds,
        sleep_sec=args.sleep,
        force=args.force,
        warm_quali_telemetry=not args.no_warm_quali,
        merge_with_openf1=not args.no_merge,
    )


if __name__ == "__main__":
    main()
