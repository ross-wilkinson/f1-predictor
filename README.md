<div align="center">

<h1>F1 Predictor</h1>

<p>Causal Bayesian Formula 1 Qualifying, Race &amp; Championship forecasting from Free Practice telemetry.</p>

<p>
  <a href="https://ross-wilkinson.github.io/f1-predictor/"><img src="https://img.shields.io/badge/Live_App-GitHub_Pages-0071E3?style=flat-square" alt="Live App" /></a>
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/React_%C2%B7_TypeScript-Vite-61DAFB?style=flat-square&logo=react&logoColor=black" alt="React · TypeScript" />
  <img src="https://img.shields.io/badge/Dataset-115_GPs_%C2%B7_2022%E2%80%932026-10B981?style=flat-square" alt="115 GPs · 2022–2026" />
</p>

<a href="https://ross-wilkinson.github.io/f1-predictor/">
  <img src="docs/assets/race-predictor.png" alt="F1 Predictor — Qualifying and Race Predictor in dark mode" width="100%" />
</a>

<table>
  <tr>
    <td width="50%">
      <a href="https://ross-wilkinson.github.io/f1-predictor/#/championship">
        <img src="docs/assets/championship.png" alt="Championship Tracker — 2026 Post-Testing R0+ standings and 50% IQR intervals" width="100%" />
      </a>
    </td>
    <td width="50%">
      <a href="https://ross-wilkinson.github.io/f1-predictor/#/beat-the-model">
        <img src="docs/assets/beat-the-model.png" alt="Beat the Model — 2026 Post-Testing R0+ 54-54 dead heat" width="100%" />
      </a>
    </td>
  </tr>
</table>

</div>

## What's Inside

| Page | Live Route | What It Does |
| :--- | :--- | :--- |
| **Race Predictor** | [`/#/`](https://ross-wilkinson.github.io/f1-predictor/#/) | Qualifying, Pre-Quali Race, and Post-Quali Race order with `68% HDI` intervals, FastF1 corner-regime track maps, and a What-If weight sandbox. |
| **Championship** | [`/#/championship`](https://ross-wilkinson.github.io/f1-predictor/#/championship) | Round-by-round (`R0` / `R0+` → Final) WDC &amp; WCC forecasts with `50% IQR` (`P25–P75`) point envelopes, title odds, and Bahrain testing priors. |
| **Telemetry** | [`/#/telemetry`](https://ross-wilkinson.github.io/f1-predictor/#/telemetry) | Interactive Telemetry Theatre comparing pole laps, corner speed traces, throttle/brake inputs, and G-force dynamics across circuits. |
| **Beat the Model** | [`/#/beat-the-model`](https://ross-wilkinson.github.io/f1-predictor/#/beat-the-model) | Head-to-head pre-season bracket scorer comparing your WDC (`1..22`) and WCC (`1..11`) picks against Dynamic Reverse-PL `R0` / `R0+`. |
| **Validation** | [`/#/validation`](https://ross-wilkinson.github.io/f1-predictor/#/validation) | Strict causal forward-chaining (`train_year < test_year`) ladder across 20 models, calibration diagnostics, and `2023–2025` vs. `2026` stress-test ablations. |

> **Circuit Lab** ([`/#/circuits`](https://ross-wilkinson.github.io/f1-predictor/#/circuits)) is accessible directly from the **Inspect →** link on the Race Predictor track map to explore corner regimes and learned per-circuit telemetry weights.

## 2026 Pre-Season Head-to-Head (`R0` &amp; `R0+`)

Apples-to-apples rank evaluation across matched 2026 round-zero entrants (`1..22` WDC, `1..11` WCC) using `Pos Sum Err` ($\sum |\Delta \text{rank}|$, lower is better) on the [**Beat the Model**](https://ross-wilkinson.github.io/f1-predictor/#/beat-the-model) benchmark:

| Snapshot | Championship | Dynamic Reverse-PL (`Pos Sum Err` / `ρ`) | Ross (`Pos Sum Err` / `ρ`) | Exact Hits (Model vs. Ross) | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Pre-Testing (`R0`)** | WDC (`1..22`) | `102` (`ρ = 0.526`, P1 `VER`) | `88` (`ρ = 0.712`, P1 `PIA`) | `2/22` vs. `2/22` | Ross `+14` |
| **Pre-Testing (`R0`)** | WCC (`1..11`) | `24` (`ρ = 0.655`, P1 `Red Bull`) | `24` (`ρ = 0.700`, P1 `McLaren`) | `2/11` vs. `0/11` | Tied (`0`) |
| **Post-Testing (`R0+`)** | WDC (`1..22`) | `54` (`ρ = 0.874`, P1 `VER`) | `54` (`ρ = 0.842`, P1 `RUS`) | `2/22` vs. `7/22` | Dead heat (`0`) |
| **Post-Testing (`R0+`)** | WCC (`1..11`) | `10` (`ρ = 0.882`, P1 `Red Bull`) | `10` (`ρ = 0.882`, P1 `Mercedes`) | `7/11` vs. `7/11` | Dead heat (`0`) |

*Note: `2026` is a single (`n = 1`) regulation-break season during which structural priors were refined; `2027` will serve as the blind out-of-sample test.*

## How It Works

- **Corner-Regime &amp; Stint Decomposition**: Slices FastF1 and OpenF1 practice telemetry (`FP1–FP3` or `FP1/SQ/S`) into Slow (`<130 km/h`), Medium (`130–210 km/h`), and Fast (`>210 km/h`) corner apex zones (`±50m`), straight-line speed traps (`>275 km/h`), low-fuel Qualifying runs, and high-fuel Race long runs normalized to session medians.
- **Strict Causal Forward-Chaining**: Trains strictly on prior seasons (`train_year < test_year`) across `115` Grands Prix (`2022–2026`, `2,345` driver-weekends)—evaluated on `2023–2025` (`70` GPs) and stress-tested on the `2026` regulation reset (`23` GPs).
- **Dynamic State-Space Reverse Plackett–Luce**: Tracks constructor and experience-weighted driver latent form across weekends and updates `R0` pre-season priors with raw Bahrain testing long-run pace (`R0+`) across `5,000` season simulations.
- **Calibrated Uncertainty &amp; Audit Trail**: Outputs `68% HDI` weekend finish bands, `50% IQR` (`P25–P75`) championship trajectories, and full modeling constraints and empirical audits in [`docs/DOMAIN_PRIORS.md`](docs/DOMAIN_PRIORS.md).

## Quick Start

### Python Pipeline &amp; Tests

```powershell
# Create & activate environment, then install package + dev tools
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Run Python unit & model tests
pytest -v

# Re-export latest telemetry, model weights & causal validation payload to web/src/data/f1Data.json
python scripts/export_web_data.py

# Run CLI dataset build, training, or weekend prediction
python -m f1_predictor predict --year 2026 --event "Abu Dhabi" --model-type pooled_interaction
```

### Interactive Web App (`web/`)

```powershell
cd web
npm install
npm run dev        # Start local Vite dev server
npm run typecheck  # TypeScript check
npm test           # Run Vitest suite
npm run build      # Production build to web/dist/
```

## Project Structure &amp; Data Sources

```text
├── src/f1_predictor/
│   ├── data/          # FastF1 session loader & auth-free OpenF1 REST fallback
│   ├── features/      # ±50m corner regimes, short/long stints, normalization, dataset builder
│   ├── models/        # Dynamic Reverse-PL, GPBoost, Bayesian GAMM, hierarchical & championship models
│   ├── telemetry/     # Telemetry Theatre trace & G-force exporter
│   ├── workflow.py    # Standard (FP1–FP3) & Sprint (FP1→SQ→S) weekend polling engine
│   └── cli.py         # `f1-predict` CLI entry point
├── scripts/           # Dataset backfills, Bahrain testing pipeline, benchmarks & web export
├── tests/             # Python test suite (95 tests)
├── docs/              # Domain priors, session logs & README assets
└── web/               # React 19 + TypeScript + Vite + Tailwind CSS v4 + Recharts workbench
```

- **Data Sources**: [FastF1](https://docs.fastf1.dev/) (official timing &amp; car telemetry), [OpenF1](https://openf1.org/) (live weekend REST fallback), and [Jolpica / Ergast](https://api.jolpi.ca/ergast/f1/) (pre-2022 driver career starts).
