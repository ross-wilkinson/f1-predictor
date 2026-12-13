"""Tests for diagnostic visualizations and CLI end-to-end training workflow."""

from __future__ import annotations

import pandas as pd

from f1_predictor.cli import main
from f1_predictor.models.within_track import WithinTrackModel
from f1_predictor.viz import (
    plot_backtest_comparison,
    plot_circuit_fingerprints,
    plot_within_track_weights_heatmap,
)
from tests.test_models import _make_synthetic_f1_dataset


def test_cli_train_and_viz_outputs(tmp_path):
    df = _make_synthetic_f1_dataset(n_years=3, n_drivers=14)
    dataset_path = tmp_path / "dataset.parquet"
    models_dir = tmp_path / "models"
    plots_dir = tmp_path / "plots"
    df.to_parquet(dataset_path, index=False)

    main(
        [
            "train",
            "--dataset",
            str(dataset_path),
            "--models-dir",
            str(models_dir),
            "--plots-dir",
            str(plots_dir),
            "--min-circuit-samples",
            "15",
        ]
    )

    assert (models_dir / "within_track_quali.pkl").exists()
    assert (models_dir / "within_track_race.pkl").exists()
    assert (models_dir / "pooled_interaction_quali.pkl").exists()
    assert (models_dir / "pooled_interaction_race.pkl").exists()
    assert (models_dir / "backtest_quali_summary.csv").exists()
    assert (models_dir / "backtest_race_summary.csv").exists()

    assert (plots_dir / "circuit_fingerprints.png").exists()
    assert (plots_dir / "within_track_quali_weights.png").exists()
    assert (plots_dir / "within_track_race_weights.png").exists()
    assert (plots_dir / "loyo_backtest_comparison.png").exists()

    # Verify saved model loads and exposes circuit weights
    wt = WithinTrackModel.load(models_dir / "within_track_quali.pkl")
    wdf = wt.get_all_circuit_weights()
    assert "monaco" in wdf.columns and "monza" in wdf.columns
