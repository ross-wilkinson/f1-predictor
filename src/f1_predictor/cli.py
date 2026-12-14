"""Command-line interface for building datasets, training/evaluating models, and predicting weekends."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from f1_predictor.config import PATHS
from f1_predictor.data.fastf1_loader import FastF1Loader
from f1_predictor.features.dataset import build_multi_weekend_dataset, build_weekend_features
from f1_predictor.models.evaluation import evaluate_models_loyo
from f1_predictor.models.pooled_interaction import PooledInteractionModel
from f1_predictor.models.within_track import WithinTrackModel
from f1_predictor.viz import (
    plot_backtest_comparison,
    plot_circuit_fingerprints,
    plot_within_track_weights_heatmap,
)
from f1_predictor.workflow import RaceWeekendWorkflow


def _cmd_build_dataset(args: argparse.Namespace) -> None:
    loader = FastF1Loader(args.cache_dir)
    weekends = [(y, ev) for y in args.years for ev in args.events]
    df = build_multi_weekend_dataset(
        loader,
        weekends,
        output_path=args.output,
        use_cache_file=not args.force,
    )
    if len(df) == 0:
        print(f"Warning: dataset at {args.output} is empty (0 rows).")
        return
    print(f"Dataset saved to {args.output}: {len(df)} driver-weekend rows across {df['circuit_key'].nunique()} circuits.")


def _cmd_train(args: argparse.Namespace) -> None:
    df = pd.read_parquet(args.dataset)
    print(f"Loaded {len(df)} rows across circuits={sorted(df['circuit_key'].unique())}, years={sorted(df['year'].unique())}")

    # 1. Leave-One-Year-Out cross-validation
    q_bt = evaluate_models_loyo(df, target_kind="quali", min_circuit_samples=args.min_circuit_samples)
    r_bt = evaluate_models_loyo(df, target_kind="race", min_circuit_samples=args.min_circuit_samples)
    rpq_bt = evaluate_models_loyo(df, target_kind="race_post_quali", min_circuit_samples=args.min_circuit_samples)

    print("\n=== QUALIFYING LOYO BACKTEST ===")
    print(q_bt.summary_table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== GRAND PRIX RACE (PRE-QUALI) LOYO BACKTEST ===")
    print(r_bt.summary_table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== GRAND PRIX RACE (POST-QUALI) LOYO BACKTEST ===")
    print(rpq_bt.summary_table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 2. Fit final models on full dataset & persist
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    wt_q = WithinTrackModel(target_kind="quali", regularizer="ridge", min_circuit_samples=args.min_circuit_samples).fit(df)
    wt_r = WithinTrackModel(target_kind="race", regularizer="ridge", min_circuit_samples=args.min_circuit_samples).fit(df)
    wt_rpq = WithinTrackModel(target_kind="race_post_quali", regularizer="ridge", min_circuit_samples=args.min_circuit_samples).fit(df)
    pi_q = PooledInteractionModel(target_kind="quali", regularizer="ridge").fit(df)
    pi_r = PooledInteractionModel(target_kind="race", regularizer="ridge").fit(df)
    pi_rpq = PooledInteractionModel(target_kind="race_post_quali", regularizer="ridge").fit(df)

    wt_q.save(models_dir / "within_track_quali.pkl")
    wt_r.save(models_dir / "within_track_race.pkl")
    wt_rpq.save(models_dir / "within_track_race_post_quali.pkl")
    pi_q.save(models_dir / "pooled_interaction_quali.pkl")
    pi_r.save(models_dir / "pooled_interaction_race.pkl")
    pi_rpq.save(models_dir / "pooled_interaction_race_post_quali.pkl")

    # Save backtest metrics
    q_bt.summary_table.to_csv(models_dir / "backtest_quali_summary.csv", index=False)
    r_bt.summary_table.to_csv(models_dir / "backtest_race_summary.csv", index=False)
    rpq_bt.summary_table.to_csv(models_dir / "backtest_race_post_quali_summary.csv", index=False)
    q_bt.per_weekend_metrics.to_csv(models_dir / "backtest_quali_per_weekend.csv", index=False)
    r_bt.per_weekend_metrics.to_csv(models_dir / "backtest_race_per_weekend.csv", index=False)
    rpq_bt.per_weekend_metrics.to_csv(models_dir / "backtest_race_post_quali_per_weekend.csv", index=False)

    # 3. Generate diagnostic plots
    plots_dir = Path(args.plots_dir)
    plot_circuit_fingerprints(df, plots_dir / "circuit_fingerprints.png")
    plot_within_track_weights_heatmap(
        wt_q,
        plots_dir / "within_track_quali_weights.png",
        title="Within-Track Qualifying Ridge Weights (Negative = Faster Q Delta)",
    )
    plot_within_track_weights_heatmap(
        wt_r,
        plots_dir / "within_track_race_weights.png",
        title="Within-Track Race Ridge Weights (Negative = Better Finish Position)",
    )
    plot_backtest_comparison(
        q_bt.summary_table,
        r_bt.summary_table,
        plots_dir / "loyo_backtest_comparison.png",
    )
    print(f"\nSaved models to {models_dir} and diagnostic plots to {plots_dir}.")


def _cmd_predict(args: argparse.Namespace) -> None:
    models_dir = Path(args.models_dir)
    race_suffix = "race_post_quali" if args.post_quali else "race"
    if args.model_type == "within_track":
        q_model = WithinTrackModel.load(models_dir / "within_track_quali.pkl")
        r_model = WithinTrackModel.load(models_dir / f"within_track_{race_suffix}.pkl")
    else:
        q_model = PooledInteractionModel.load(models_dir / "pooled_interaction_quali.pkl")
        r_model = PooledInteractionModel.load(models_dir / f"pooled_interaction_{race_suffix}.pkl")

    wf = RaceWeekendWorkflow(loader=FastF1Loader(args.cache_dir))
    bundle = wf.run_weekend_prediction(
        year=args.year,
        event=args.event,
        quali_model=q_model,
        race_model=r_model,
        stage=args.stage,
        poll=args.poll,
        max_wait_minutes=args.max_wait_minutes,
        post_quali=args.post_quali,
    )

    for note in bundle.notes:
        print(f"[INFO] {note}")
    print(f"Sessions used: {bundle.sessions_used} (fallback={bundle.used_fallback})\n")
    print("=== PREDICTED QUALIFYING ORDER ===")
    print(bundle.quali_predictions.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
    print("\n=== PREDICTED GRAND PRIX RACE ORDER ===")
    print(bundle.race_predictions.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


def _cmd_inspect_track(args: argparse.Namespace) -> None:
    loader = FastF1Loader(args.cache_dir)
    df, info, corners = build_weekend_features(
        loader,
        args.year,
        args.event,
        practice_sessions=[args.session],
        include_targets=False,
    )
    print(f"Circuit: {info.event_name} ({info.circuit_key}) | Format: {info.weekend_format.value}")
    for k in ("pct_slow_corners", "pct_medium_corners", "pct_fast_corners", "straight_fraction", "corners_per_km", "n_corners"):
        if k in df.columns:
            print(f"  {k}: {df[k].iloc[0]:.3f}")
    if len(corners) > 0:
        print("\nCorner Regime Map:")
        cols = [c for c in ("CornerId", "Distance", "median_apex_speed_kmh", "regime") if c in corners.columns]
        print(corners[cols].to_string(index=False, float_format=lambda x: f"{x:.1f}"))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="f1-predict",
        description="Within-Track Formula 1 Qualifying & Grand Prix Race Predictor",
    )
    p.add_argument("--cache-dir", default=str(PATHS.cache_dir), help="FastF1 cache directory")
    p.add_argument("--verbose", action="store_true", help="Enable INFO logging")
    sub = p.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-dataset", help="Fetch and featurize historical F1 weekends")
    p_build.add_argument("--years", nargs="+", type=int, default=[2022, 2023, 2024])
    p_build.add_argument(
        "--events",
        nargs="+",
        default=["Bahrain", "Monaco", "Austria", "Silverstone", "Monza"],
    )
    p_build.add_argument("--output", default=str(PATHS.processed_dir / "f1_weekend_dataset.parquet"))
    p_build.add_argument("--force", action="store_true", help="Rebuild even if already cached")
    p_build.set_defaults(func=_cmd_build_dataset)

    p_train = sub.add_parser("train", help="Run LOYO backtests, train final models, and plot diagnostics")
    p_train.add_argument("--dataset", default=str(PATHS.processed_dir / "f1_weekend_dataset.parquet"))
    p_train.add_argument("--models-dir", default=str(PATHS.models_dir))
    p_train.add_argument("--plots-dir", default=str(PATHS.plots_dir))
    p_train.add_argument("--min-circuit-samples", type=int, default=25)
    p_train.set_defaults(func=_cmd_train)

    p_pred = sub.add_parser("predict", help="Predict Qualifying & Race order for a race weekend")
    p_pred.add_argument("--year", type=int, required=True)
    p_pred.add_argument("--event", required=True)
    p_pred.add_argument("--model-type", choices=["pooled_interaction", "within_track"], default="pooled_interaction")
    p_pred.add_argument("--stage", choices=["auto", "sprint", "gp"], default="auto")
    p_pred.add_argument("--poll", action="store_true", help="Poll FastF1 for latest session telemetry")
    p_pred.add_argument("--post-quali", action="store_true", help="Incorporate Saturday Qualifying results into Sunday Race prediction")
    p_pred.add_argument("--max-wait-minutes", type=int, default=85)
    p_pred.add_argument("--models-dir", default=str(PATHS.models_dir))
    p_pred.set_defaults(func=_cmd_predict)

    p_insp = sub.add_parser("inspect-track", help="Inspect circuit corner regime segmentation")
    p_insp.add_argument("--year", type=int, default=2024)
    p_insp.add_argument("--event", default="Monza")
    p_insp.add_argument("--session", default="FP3")
    p_insp.set_defaults(func=_cmd_inspect_track)

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args.func(args)


if __name__ == "__main__":
    main()
