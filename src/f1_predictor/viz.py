"""Diagnostic plotting utilities for track fingerprints, learned weights, and backtests."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from f1_predictor.models.within_track import WithinTrackModel


def plot_circuit_fingerprints(dataset: pd.DataFrame, output_path: Path | str) -> Path:
    """Plot Slow / Medium / Fast corner composition across circuits."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fp = (
        dataset.groupby("circuit_key", as_index=False)[
            ["pct_slow_corners", "pct_medium_corners", "pct_fast_corners", "straight_fraction"]
        ]
        .median()
        .sort_values("pct_slow_corners", ascending=False)
    )

    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(fp))
    slow = fp["pct_slow_corners"].to_numpy() * 100.0
    med = fp["pct_medium_corners"].to_numpy() * 100.0
    fast = fp["pct_fast_corners"].to_numpy() * 100.0

    ax.bar(x, slow, label="Slow (<130 km/h)", color="#d62728")
    ax.bar(x, med, bottom=slow, label="Medium (130–210 km/h)", color="#ff7f0e")
    ax.bar(x, fast, bottom=slow + med, label="Fast (>210 km/h)", color="#2ca02c")

    ax.set_xticks(x)
    ax.set_xticklabels([c.title() for c in fp["circuit_key"]], fontsize=11)
    ax.set_ylabel("Corner Regime Share (%)")
    ax.set_title("Circuit Corner Regime Fingerprints (FastF1 Telemetry Segmentation)", pad=28)
    ax.set_ylim(0, 110)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    for i, row in fp.reset_index(drop=True).iterrows():
        ax.text(
            i,
            102.0,
            f"Str: {row['straight_fraction']*100:.0f}%",
            ha="center",
            fontsize=9,
            color="#333333",
        )

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_within_track_weights_heatmap(
    model: WithinTrackModel,
    output_path: Path | str,
    title: str = "Learned Circuit-Specific Ridge Weights (Standardized)",
) -> Path:
    """Plot a heatmap of learned per-circuit feature weights to verify track-specific sensitivity."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    wdf = model.get_all_circuit_weights().fillna(0.0)
    # Drop global_fallback if multiple circuit models exist
    circuit_cols = [c for c in wdf.columns if c != "global_fallback"]
    if circuit_cols:
        wdf = wdf[circuit_cols]

    # Sort features by max absolute weight across circuits
    order = wdf.abs().max(axis=1).sort_values(ascending=False).index
    wdf = wdf.loc[order]

    fig, ax = plt.subplots(figsize=(max(7.5, 1.5 * len(wdf.columns) + 2.5), max(5.0, 0.45 * len(wdf) + 1.5)))
    vmax = max(float(np.abs(wdf.to_numpy()).max()), 0.05)
    im = ax.imshow(wdf.to_numpy(), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(np.arange(len(wdf.columns)))
    ax.set_xticklabels([c.title() for c in wdf.columns], fontsize=10)
    ax.set_yticks(np.arange(len(wdf.index)))
    ax.set_yticklabels(wdf.index, fontsize=9)
    ax.set_title(title)

    for r in range(len(wdf.index)):
        for c in range(len(wdf.columns)):
            val = wdf.iloc[r, c]
            ax.text(
                c,
                r,
                f"{val:+.3f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(val) > vmax * 0.55 else "black",
            )

    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Standardized Coefficient (Negative = Faster/Better Rank)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_backtest_comparison(
    quali_summary: pd.DataFrame,
    race_summary: pd.DataFrame,
    output_path: Path | str,
) -> Path:
    """Side-by-side comparison of Spearman rho and Mean Position Error for Quali & Race."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, df, title in (
        (axes[0], quali_summary, "Qualifying (LOYO CV)"),
        (axes[1], race_summary, "Grand Prix Race (LOYO CV)"),
    ):
        df_s = df.sort_values("spearman_rho", ascending=True)
        y = np.arange(len(df_s))
        bars = ax.barh(y, df_s["spearman_rho"], color="#1f77b4", alpha=0.88)
        ax.set_yticks(y)
        ax.set_yticklabels(df_s["model"], fontsize=9)
        ax.set_xlabel("Mean Spearman Rank Correlation (ρ)")
        ax.set_xlim(0.0, 1.18)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)
        for bar, (_, row) in zip(bars, df_s.iterrows()):
            ax.text(
                bar.get_width() + 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"ρ={row['spearman_rho']:.3f} | MPE={row['mean_pos_error']:.2f}",
                va="center",
                fontsize=8.5,
            )

    fig.suptitle("Leave-One-Year-Out Backtest: Baseline vs. Circuit-Specific vs. Pooled Interaction", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
