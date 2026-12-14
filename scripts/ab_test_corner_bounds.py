"""Empirical A/B test comparing fixed ±50m corner slicing vs. entry-to-exit bounded corner windows."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from f1_predictor.config import CornerConfig
from f1_predictor.data import FastF1Loader
from f1_predictor.features.corners import extract_corner_and_speed_features


def run_ab_test() -> None:
    loader = FastF1Loader()
    events = [
        ("bahrain", 2022, "Bahrain", "FP3"),
        ("monaco", 2022, "Monaco", "FP3"),
        ("austria", 2022, "Austria", "FP1"),
        ("silverstone", 2022, "Silverstone", "FP3"),
        ("monza", 2022, "Monza", "FP3"),
    ]
    cfg_fixed = CornerConfig(window_mode="fixed", window_meters=50.0)
    cfg_bounded = CornerConfig(window_mode="bounded")

    rows = []
    for ckey, year, ev, sess_code in events:
        sess = loader.load_session(year, ev, sess_code, telemetry=True)
        q_sess = loader.load_session(year, ev, "Q", telemetry=False)
        q_targets = loader.extract_qualifying_targets(q_sess)[["Driver", "quali_time_delta"]]

        corners_df, track_len = loader.extract_circuit_corners(sess)
        drv_tel = loader.extract_driver_representative_telemetry(sess, top_n_laps=2)

        res_fixed = extract_corner_and_speed_features(corners_df, drv_tel, track_len, cfg=cfg_fixed)
        res_bound = extract_corner_and_speed_features(corners_df, drv_tel, track_len, cfg=cfg_bounded)

        # Count overlapping adjacent corner windows & duplicate adjacent speeds
        def count_overlaps(cat: pd.DataFrame) -> tuple[int, int]:
            c = cat.sort_values("Distance").reset_index(drop=True)
            overlaps = 0
            dup_speeds = 0
            for i in range(len(c) - 1):
                if float(c.loc[i, "exit_distance_m"]) > float(c.loc[i + 1, "entry_distance_m"]):
                    overlaps += 1
                if (
                    pd.notna(c.loc[i, "median_apex_speed_kmh"])
                    and pd.notna(c.loc[i + 1, "median_apex_speed_kmh"])
                    and abs(float(c.loc[i, "median_apex_speed_kmh"]) - float(c.loc[i + 1, "median_apex_speed_kmh"])) < 0.05
                ):
                    dup_speeds += 1
            return overlaps, dup_speeds

        ov_f, dup_f = count_overlaps(res_fixed.corner_catalog)
        ov_b, dup_b = count_overlaps(res_bound.corner_catalog)

        # Correlation of composite corner speed delta (average of available regimes) with actual Q time delta
        def corner_q_corr(drv_df: pd.DataFrame) -> float:
            m = drv_df.merge(q_targets, on="Driver", how="inner")
            cols = [c for c in ("slow_corner_delta", "medium_corner_delta", "fast_corner_delta") if c in m.columns]
            comp = m[cols].mean(axis=1)
            valid = comp.notna() & m["quali_time_delta"].notna()
            if int(valid.sum()) < 5:
                return float("nan")
            # Negative correlation expected (higher corner speed = lower Q time delta)
            return float(-spearmanr(comp[valid], m.loc[valid, "quali_time_delta"]).statistic)

        corr_f = corner_q_corr(res_fixed.driver_features)
        corr_b = corner_q_corr(res_bound.driver_features)
        mean_width_b = float((res_bound.corner_catalog["exit_distance_m"] - res_bound.corner_catalog["entry_distance_m"]).mean())

        rows.append(
            {
                "circuit": ckey,
                "n_corners": len(corners_df),
                "fixed_overlaps": ov_f,
                "bounded_overlaps": ov_b,
                "fixed_dup_speeds": dup_f,
                "bounded_dup_speeds": dup_b,
                "bounded_mean_width_m": round(mean_width_b, 1),
                "fixed_q_spearman": round(corr_f, 3),
                "bounded_q_spearman": round(corr_b, 3),
                "delta_spearman": round(corr_b - corr_f, 3),
            }
        )

    out = pd.DataFrame(rows)
    print("\n=== EMPIRICAL A/B TEST: FIXED ±50m vs. BOUNDED ENTRY-TO-EXIT CORNERS (2022 REAL TELEMETRY) ===")
    print(out.to_string(index=False))
    print(
        f"\nMean Q-Delta Spearman (-ρ): Fixed ±50m = {out['fixed_q_spearman'].mean():.4f} | "
        f"Bounded Entry-Exit = {out['bounded_q_spearman'].mean():.4f} "
        f"(Δ = {out['delta_spearman'].mean():+.4f})"
    )
    print(
        f"Total Overlapping Adjacent Windows: Fixed ±50m = {out['fixed_overlaps'].sum()} | "
        f"Bounded Entry-Exit = {out['bounded_overlaps'].sum()}"
    )


if __name__ == "__main__":
    run_ab_test()
