"""Merge year shards, run full LOYO backtest & diagnostics, and verify Standard + Sprint predictions."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from f1_predictor.cli import main as cli_main
from f1_predictor.config import PATHS
from f1_predictor.data import FastF1Loader
from f1_predictor.models import PooledInteractionModel, WithinTrackModel
from f1_predictor.workflow import RaceWeekendWorkflow


def run_all() -> None:
    proc = PATHS.processed_dir
    shards = sorted(proc.glob("y20*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No yearly parquet shards found in {proc}")

    frames = [pd.read_parquet(p) for p in shards]
    df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["year", "circuit_key", "Driver"])
    # Backfill static circuit layout fingerprints from FastF1 telemetry years where laps-only OpenF1 fallback ran
    fp_cols = ["pct_slow_corners", "pct_medium_corners", "pct_fast_corners", "straight_fraction", "corners_per_km", "n_corners"]
    for col in fp_cols:
        if col in df.columns:
            med_by_circuit = df.groupby("circuit_key")[col].transform("median")
            df[col] = df[col].fillna(med_by_circuit)
    merged_path = proc / "f1_weekend_dataset.parquet"
    df.to_parquet(merged_path, index=False)
    print(f"Merged {len(shards)} shards -> {merged_path} ({len(df)} driver-weekend rows)")
    print("Rows per circuit:", df["circuit_key"].value_counts().to_dict())
    print("Rows per year:", df["year"].value_counts().sort_index().to_dict())
    print("Weekend formats:", df.groupby("circuit_key")["weekend_format"].first().to_dict())

    # Print circuit layout fingerprints
    fp_cols = ["pct_slow_corners", "pct_medium_corners", "pct_fast_corners", "straight_fraction", "corners_per_km", "n_corners"]
    fp_table = df.groupby("circuit_key")[fp_cols].median()
    print("\n=== CIRCUIT CORNER REGIME FINGERPRINTS (MEDIAN 2022-2024) ===")
    print(fp_table.to_string(float_format=lambda x: f"{x:.3f}"))

    # Run full CLI training + LOYO CV + plots
    print("\n=== RUNNING CLI TRAIN (LOYO CV + FINAL MODELS + PLOTS) ===")
    cli_main(["train", "--dataset", str(merged_path), "--min-circuit-samples", "25"])

    # Inspect learned circuit-specific weights across circuits
    wt_q = WithinTrackModel.load(PATHS.models_dir / "within_track_quali.pkl")
    pi_q = PooledInteractionModel.load(PATHS.models_dir / "pooled_interaction_quali.pkl")
    pi_r = PooledInteractionModel.load(PATHS.models_dir / "pooled_interaction_race.pkl")

    print("\n=== CIRCUIT-SPECIFIC QUALIFYING RIDGE WEIGHTS (STANDARDIZED) ===")
    w_all = wt_q.get_all_circuit_weights()
    print(w_all.to_string(float_format=lambda x: f"{x:+.3f}"))

    print("\n=== POOLED INTERACTION MODEL TOP COEFFICIENTS (QUALIFYING) ===")
    print(pi_q.get_coefficients().head(12).to_string(float_format=lambda x: f"{x:+.3f}"))

    print("\n=== POOLED INTERACTION EFFECTIVE SLOPES: MONACO vs MONZA ===")
    fp_monaco = fp_table.loc["monaco"].to_dict() if "monaco" in fp_table.index else {}
    fp_monza = fp_table.loc["monza"].to_dict() if "monza" in fp_table.index else {}
    if fp_monaco and fp_monza:
        eff_df = pd.DataFrame(
            {
                "monaco_eff_slope": pi_q.effective_circuit_weights(fp_monaco),
                "monza_eff_slope": pi_q.effective_circuit_weights(fp_monza),
            }
        )
        print(eff_df.to_string(float_format=lambda x: f"{x:+.4f}"))

    # Verify RaceWeekendWorkflow on cached 2022 Standard (Monza) & Sprint (Austria) weekends
    # using models trained strictly on 2023 (true out-of-sample cross-year generalization!)
    loader = FastF1Loader(PATHS.cache_dir)
    wf = RaceWeekendWorkflow(loader=loader)

    train_2023 = df[df["year"] == 2023].copy()
    oos_q = PooledInteractionModel(target_kind="quali", regularizer="ridge").fit(train_2023)
    oos_r = PooledInteractionModel(target_kind="race", regularizer="ridge").fit(train_2023)

    print("\n=== OUT-OF-SAMPLE WORKFLOW VERIFICATION: 2022 MONZA (STANDARD WEEKEND, TRAINED ON 2023) ===")
    b_monza = wf.run_weekend_prediction(2022, "Monza", oos_q, oos_r, stage="auto", poll=False)
    actual_monza = df[(df["year"] == 2022) & (df["circuit_key"] == "monza")][
        ["Driver", "quali_position", "race_position"]
    ]
    q_comp = b_monza.quali_predictions.merge(actual_monza, on="Driver", how="left")
    print(f"Sessions used: {b_monza.sessions_used}")
    print(q_comp[["pred_quali_pos", "Driver", "Team", "pred_quali_delta", "quali_position"]].head(10).to_string(index=False))

    print("\n=== OUT-OF-SAMPLE WORKFLOW VERIFICATION: 2022 AUSTRIA (SPRINT WEEKEND - EARLY FP1 STAGE) ===")
    b_aut_sp = wf.run_weekend_prediction(2022, "Austria", oos_q, oos_r, stage="sprint", poll=False)
    print(f"Sessions used (stage={b_aut_sp.stage}): {b_aut_sp.sessions_used}")
    print(b_aut_sp.quali_predictions.head(5).to_string(index=False))

    print("\n=== OUT-OF-SAMPLE WORKFLOW VERIFICATION: 2022 AUSTRIA (SPRINT WEEKEND - POST-SPRINT GP STAGE) ===")
    b_aut_gp = wf.run_weekend_prediction(2022, "Austria", oos_q, oos_r, stage="gp", poll=False)
    actual_aut = df[(df["year"] == 2022) & (df["circuit_key"] == "austria")][
        ["Driver", "quali_position", "race_position"]
    ]
    r_comp = b_aut_gp.race_predictions.merge(actual_aut, on="Driver", how="left")
    print(f"Sessions used (stage={b_aut_gp.stage}): {b_aut_gp.sessions_used}")
    print(r_comp[["pred_race_pos", "Driver", "Team", "pred_race_score", "race_position"]].head(10).to_string(index=False))


if __name__ == "__main__":
    run_all()
