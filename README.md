# Within-Track Formula 1 Qualifying & Grand Prix Race Predictor

Predicts Formula 1 **Qualifying** and **Grand Prix Race** outcomes from earlier Free Practice telemetry in the same race weekend by modeling circuit-specific aerodynamic and mechanical car demands (slow, medium, and fast corner apex speeds, straight-line top speed, sector times, and long-run tire degradation).

## Architecture

```text
src/f1_predictor/
├── config.py                    # Domain thresholds, session weights, paths
├── data/
│   ├── fastf1_loader.py         # Cached FastF1 loader, CircuitInfo corner parser, Q/R targets
│   └── openf1_client.py         # Auth-free OpenF1 REST fallback client (retry + FastF1 schema)
├── features/
│   ├── corners.py               # ±50m apex slicing, Slow (<130) / Med (130–210) / Fast (>210 km/h)
│   ├── stints.py                # Low-fuel Quali short runs (1–3 laps) vs high-fuel Race long runs (5+ laps)
│   ├── normalize.py             # Cross-era & track-evolution session-median delta normalization
│   └── dataset.py               # Weekend & multi-season dataset builder (incremental Parquet cache)
├── models/
│   ├── within_track.py          # Regularized per-circuit RidgeCV / ElasticNetCV + global fallback
│   ├── pooled_interaction.py    # Pooled model with track-layout × driver-delta interaction terms
│   └── evaluation.py            # Leave-One-Year-Out (LOYO) backtester & motorsport rank metrics
├── workflow.py                  # Standard (FP1–FP3) & Sprint (FP1→SQ→S) polling & fallback engine
├── viz.py                       # Diagnostic charts (circuit fingerprints, weight heatmaps, backtests)
└── cli.py                       # `f1-predict` CLI (`build-dataset`, `train`, `predict`, `inspect-track`)
```

## Quick Start

```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Build multi-season dataset from FastF1 (cached incrementally to data/processed/)
python -m f1_predictor build-dataset --years 2022 2023 2024 --events Bahrain Monaco Austria Silverstone Monza

# 3. Run Leave-One-Year-Out backtests, train final models, and render diagnostic plots
python -m f1_predictor train

# 4. Inspect a circuit's telemetry-derived corner regime map
python -m f1_predictor inspect-track --year 2024 --event Monza --session FP3

# 5. Predict Qualifying & Grand Prix Race order (Standard or Sprint weekend, with optional polling)
python -m f1_predictor predict --year 2024 --event Monza --model-type pooled_interaction
python -m f1_predictor predict --year 2024 --event Austria --stage sprint   # Early Sprint prediction off FP1
python -m f1_predictor predict --year 2024 --event Austria --stage gp       # Post-Sprint GP Q/R prediction
```

## Race Weekend Operational Workflow

| Weekend Format | Primary Sessions | Fallback Behavior |
| :--- | :--- | :--- |
| **Standard** (`FP1, FP2, FP3`) | `FP1 + FP2 + FP3` (weighted `0.15 / 0.30 / 0.55`) | Polls starting 35 min post-FP3; falls back to `FP1 + FP2` (or OpenF1 REST) if FP3 is delayed before Q1 |
| **Sprint** (`FP1, SQ, Sprint, Q, R`) | Stage `sprint`: `FP1`; Stage `gp`: `FP1 + SQ + S` (`0.20 / 0.35 / 0.45`) | Auto-detects stage from UTC schedule; falls back to `FP1 + SQ` if Sprint telemetry lags |

## Interactive Web Workbench (`web/`)

A static React 19 + TypeScript + Vite + Tailwind CSS v4 + Recharts browser application styled to match the `exphys_portfolio` / `cycling-sim` design system (Light / Dark / System theme, tabular numerals, real FastF1 SVG track maps, synchronized `±50m` apex speed traces, live What-If track-demand sandbox, head-to-head driver telemetry duels, and Leave-One-Year-Out backtest explorer):

```powershell
# Re-export latest real telemetry, track outlines, weights & LOYO predictions to web/src/data/f1Data.json
.\.venv\Scripts\python.exe scripts\export_web_data.py

# Launch locally in the browser
cd web
npm install
npm run dev
```

## Running Tests

```powershell
# Python pipeline & model tests
pytest -v

# React web app typecheck & Vitest suite
cd web; npm run typecheck; npm test
```
