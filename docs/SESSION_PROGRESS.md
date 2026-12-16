# F1 Track Predictor & Telemetry Theatre — Morning Handoff Summary

> **Last Updated:** 2026-12-16  
> **Repository:** `C:\repos\f1-track-predictor` (`master`)  
> **Milestone Commits:** `bc6c0d4` · `4fe2834` · `b6b4ada`  
> **Local Dev Server:** `http://127.0.0.1:5174/` (Telemetry Theatre: `http://127.0.0.1:5174/telemetry`)  
> **QA Screenshots (15 captures):** `C:\Users\wilki\.gemini\antigravity\brain\61f52093-90fe-45a2-9a63-30a61e51d081\scratch\qa_release\`

---

## 1. Dataset & All-Circuit Map Expansion (`2022–2026`)

- **Expanded Multi-Season Dataset (`data/processed/f1_weekend_dataset.parquet`, `web/src/data/f1Data.json`):**
  - **98 Grands Prix** across **2022–2026** (**73** standard weekends + **25** Sprint weekends), totaling **2,007 driver-weekend rows** (`2022`: 102 · `2023`: 440 · `2024`: 479 · `2025`: 480 · `2026`: 506).
  - **Sprint-Aware Zero-Leakage Pipeline (`src/f1_predictor/config.py`, `scripts/export_web_data.py`):** Standard weekends aggregate `FP1 + FP2 + FP3`; Sprint weekends integrate `FP1 + Sprint Qualifying + Sprint Race` (`sprint_race_pos`, `sprint_quali_pos`, `sprint_quali_pace_delta`) cleanly across both 2023 and 2024–2026 Sprint calendar formats with zero future leakage.
- **All 26 Circuits Mapped with 100% 4-Regime Coverage:**
  - **5 Core FastF1 Circuits:** Bahrain, Monaco, Austria, Silverstone, Monza (full multi-driver telemetry replay + bounded Voronoi corner corridors).
  - **21 OpenF1-Extracted Circuits:** Austin, Baku, Catalunya (Barcelona), Hungaroring, Imola, Interlagos, Jeddah, Kuala Lumpur, Las Vegas, Lusail, Madring (Madrid), Melbourne, Mexico City, Miami, Montreal, Shanghai, Singapore, Spa-Francorchamps, Suzuka, Yas Marina Circuit, Zandvoort — each extracted with 2D SVG track outlines, data-driven corner markers, and 100% 4-regime distance shares (Slow `<130 km/h`, Medium `130–210 km/h`, Fast `>210 km/h`, Straights).

---

## 2. 98-GP 10-Model LOYO Complexity Ladder Results

Strict Leave-One-Year-Out (LOYO) cross-validation across all **98 weekends** (`min_circuit_samples=25` for per-circuit models, falling back cleanly where per-circuit $n < 25$).

### A. Qualifying (`quali` — Predict Qualifying Time Delta / Grid Order)

| Tier | Model | Spearman ρ | Kendall τ | MAE (s) | Mean Pos Err | Top-3 Hit | Top-10 Hit | P1 Hit |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Tier 2** | **Pooled Track-Interaction ElasticNet** | **0.7168** | **0.5689** | **0.6080** | **3.125** | **56.5%** | **79.5%** | 38.8% |
| Tier 1 | Global Ridge (All Features) | 0.7145 | 0.5648 | 0.6337 | 3.150 | 56.1% | 78.9% | 37.8% |
| Tier 1 | Global Ridge (Pace Only) | 0.7141 | 0.5650 | 0.6273 | 3.131 | 55.8% | 78.4% | **42.9%** |
| Tier 2 | Pooled Track-Interaction Ridge | 0.7131 | 0.5644 | 0.6260 | 3.148 | 56.1% | 78.9% | 39.8% |
| Tier 2 | Gradient Boosted Trees | 0.7087 | 0.5552 | 0.6305 | 3.194 | 55.4% | 78.2% | 41.8% |
| Tier 2 | Within-Track Ridge (Per Circuit) | 0.6979 | 0.5491 | 0.6809 | 3.252 | 55.8% | 77.5% | 35.7% |
| Tier 2 | Within-Track ElasticNet | 0.6950 | 0.5498 | 0.6791 | 3.248 | 55.1% | 77.6% | 34.7% |
| Tier 0 | Raw Practice Pace Sort | 0.6933 | 0.5485 | 0.6203 | 3.229 | 54.8% | 77.1% | 40.8% |
| Tier 0 | Historical Team Prior | 0.5353 | 0.3696 | 0.7454 | 4.436 | 22.1% | 76.3% | 6.1% |
| Tier 0 | Random Guess (Shuffle) | 0.0052 | 0.0037 | 9.6045 | 6.687 | 14.9% | 49.8% | 4.9% |

### B. Pre-Quali Sunday Race (`race` — Predict Sunday Finish from Practice + Sprint Only)

| Tier | Model | Spearman ρ | Kendall τ | MAE (pos) | Mean Pos Err | Top-3 Hit | Top-10 Hit | P1 Hit |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Tier 2** | **Gradient Boosted Trees** | **0.5896** | **0.4539** | **3.8272** | **3.914** | 51.7% | **75.3%** | 27.6% |
| Tier 2 | Pooled Track-Interaction ElasticNet | 0.5894 | 0.4502 | 4.2500 | 3.959 | 52.0% | 74.2% | 29.6% |
| Tier 1 | Global Ridge (Pace Only) | 0.5820 | 0.4441 | 4.1684 | 4.005 | **53.1%** | 74.3% | 32.6% |
| Tier 2 | Pooled Track-Interaction Ridge | 0.5816 | 0.4483 | 4.1927 | 3.970 | 52.0% | 75.1% | **33.7%** |
| Tier 1 | Global Ridge (All Features) | 0.5734 | 0.4382 | 4.1929 | 4.022 | 51.7% | 74.0% | 30.6% |
| Tier 2 | Within-Track Ridge (Per Circuit) | 0.5577 | 0.4237 | 4.2441 | 4.057 | 50.3% | 73.6% | 24.5% |
| Tier 2 | Within-Track ElasticNet | 0.5532 | 0.4183 | 4.2196 | 4.133 | **53.1%** | 72.8% | 26.5% |
| Tier 0 | Raw Practice Pace Sort | 0.4877 | 0.3659 | 4.5167 | 4.517 | 39.1% | 70.5% | 16.3% |
| Tier 0 | Historical Team Prior | 0.4297 | 0.2911 | 4.1167 | 4.919 | 23.5% | 69.8% | 2.0% |
| Tier 0 | Random Guess (Shuffle) | 0.0001 | 0.0007 | 6.8352 | 6.786 | 15.0% | 49.2% | 4.8% |

### C. Post-Quali Sunday Race (`race_post_quali` — Includes Qualifying Grid + Time Delta)

| Tier | Model | Spearman ρ | Kendall τ | MAE (pos) | Mean Pos Err | Top-3 Hit | Top-10 Hit | P1 Hit |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Tier 2** | **Gradient Boosted Trees** | **0.6791** | **0.5410** | 3.3596 | 3.342 | **65.6%** | 78.5% | 56.1% |
| Tier 2 | Pooled Track-Interaction ElasticNet | 0.6726 | 0.5366 | 3.3530 | 3.320 | 64.6% | 78.9% | 56.1% |
| Tier 1 | Global Ridge (Pace Only) | 0.6705 | 0.5340 | 3.2982 | 3.341 | 64.6% | 78.4% | 51.0% |
| Tier 0 | Qualifying Grid Order | 0.6701 | 0.5376 | **3.2895** | **3.318** | 63.6% | 78.3% | **58.2%** |
| Tier 2 | Pooled Track-Interaction Ridge | 0.6699 | 0.5328 | 3.3516 | 3.374 | 63.3% | 78.8% | 50.0% |
| Tier 1 | Global Ridge (All Features) | 0.6669 | 0.5292 | 3.3584 | 3.380 | 62.9% | 78.6% | 50.0% |
| Tier 2 | Within-Track ElasticNet | 0.6630 | 0.5253 | 3.6633 | 3.434 | 61.6% | **79.1%** | 50.0% |
| Tier 2 | Within-Track Ridge (Per Circuit) | 0.6420 | 0.5052 | 3.8052 | 3.573 | 57.8% | 76.9% | 45.9% |
| Tier 0 | Historical Team Prior | 0.4297 | 0.2911 | 4.1167 | 4.919 | 23.5% | 69.8% | 2.0% |
| Tier 0 | Random Guess (Shuffle) | 0.0001 | 0.0007 | 6.8352 | 6.786 | 15.0% | 49.2% | 4.8% |

### Honest Empirical Verdict
- **Pooled Track-Aware & Non-Linear Models Win All 3 Targets on Spearman ρ:** `Pooled Track-Interaction ElasticNet` leads Qualifying (`ρ = 0.7168`) and finishes 2nd on both Pre-Quali Race (`ρ = 0.5894`) and Post-Quali Race (`ρ = 0.6726`), while `Gradient Boosted Trees` leads Pre-Quali Race (`ρ = 0.5896`) and Post-Quali Race (`ρ = 0.6791`). Both tiers consistently outperform naive baselines (`Raw Practice Pace Sort`, `Historical Team Prior`, `Random Guess`) and beat separate per-circuit fits (`Within-Track Ridge / ElasticNet`), showing that pooling across circuits with track-fingerprint interactions avoids small-$n$ variance traps.
- **Post-Quali Reality Check:** Once Qualifying completes, `Gradient Boosted Trees` (`ρ = 0.6791`, Top-3 `65.6%`) and `Pooled Track-Interaction ElasticNet` (`ρ = 0.6726`) slightly beat `Qualifying Grid Order` (`ρ = 0.6701`) on overall rank correlation, yet raw **Qualifying Grid Order still holds the lowest Mean Position Error (`3.318` vs `3.342` GBR / `3.320` ElasticNet)**, lowest MAE (`3.290`), and **highest P1 Hit rate (`58.2%` vs `56.1%`)**. Strategy variance, weather shifts, and lap-1 incidents create an irreducible ceiling until tire-compound/weather/braking covariates are added.

---

## 3. Integrated `+ Compare` Head-to-Head Ghost Battle in Telemetry Theatre

- **Generator Single Source of Truth:** `scripts/generate_telemetry_overlay.py` regenerates `artifacts/leclerc_bahrain_overlay.html`, `web/public/leclerc_bahrain_overlay.html`, and `web/public/telemetry-theatre.html`.
- **Compare Mode Features (`4fe2834` + `b6b4ada`):**
  - Collapsible `+ Compare` ghost selector on the same circuit (defaults cleanly to teammate or closest rival; distinct cyan fallback when comparing teammates).
  - FIA-anchored distance-aligned **`DELTA` (`±s`)** fourth trace panel with green/red area shading, ghost speed trace, dual animated track dots, live `vs <DRV> ±0.000s` delta pill, and dual 2-D G-force radar modes (`A` / `Both` / `B`).
  - **`F1V6Synth` v4 Ferrari 066/7 Web Audio DSP engine remained 100% untouched.**

---

## 4. Verification & 15-Screenshot Puppeteer Visual QA

### Automated Checks (All Passing After Final Generator Sync & Build)
- `.\.venv\Scripts\python.exe -m pytest -q`: **14/14 passed**
- `npm run typecheck` (`tsc -b --noEmit`): **exit 0**
- `npm test -- --run` (`vitest`): **3/3 passed** (`App.test.tsx`)
- `npm run build` (`tsc -b && vite build`): **exit 0** (`web/dist/` current)

### Visual QA Summary (`qa_summary.json`)
- **15 Puppeteer screenshots** captured across `2560×1440` (QHD), `1440×900` (Desktop), and `390×844` (Mobile) in Dark & Light modes covering Race Predictor, Telemetry Theatre (Solo & `+ Compare` H2H), Circuit Lab, and Validation (`http://127.0.0.1:5174/`).
- **Result:** **0 console errors, 0 page errors, 0 broken images, 0 px horizontal overflow** on all 15 views.
- **6 Visual Polish Fixes Applied & Synced:**
  1. **Mobile Telemetry Height Auto-Sync:** Added `ResizeObserver` + `f1-telemetry-height` `postMessage` handshake and aligned `@media (max-width: 1023px)` breakpoint with Tailwind `lg:` (`TelemetryPage.tsx` & `generate_telemetry_overlay.py`).
  2. **G-Force Radar Header Alignment:** Centered `.g-head` / `.g-vec-summary` alignment and tuned `.g-mag-val` to `20px` so the header never clips or crowds on narrow panels.
  3. **Ghost Gap Formatting:** Added `text-transform:none` on `#ghost-lap-diff` to preserve mixed-case gap labels.
  4. **H2H `DELTA` Trace Padding:** Expanded left margin (`TP.l: 80`) and shifted `DELTA` panel vertically (`viewBox="0 0 960 286"`, `0.0s` at `y=247`) to eliminate y-axis text clipping.
  5. **Mobile Selector & Contrast Polish (`RacePredictorPage.tsx`):** Added `min-w-0` and `w-full max-w-full sm:w-auto` on selector controls, higher-contrast Driver `B` badge (`#B45309`), improved opacity on missing-data waterfall/sandbox rows (`opacity-85` / `opacity-65`), and `TELEMETRY_THEATRE_TRACKS` link gating.
  6. **Deterministic Validation & Circuit Selector (`BacktestPage.tsx`, `CircuitLabPage.tsx`):** Disabled Recharts bar entry animation (`isAnimationActive={false}`) for deterministic renders and updated circuit filters (`All Circuits` + `formatCircuitLabel`).

---

## 5. Quick Resume Commands

```powershell
# Start local Vite dev server
cd C:\repos\f1-track-predictor\web; npx vite --port 5174 --host 127.0.0.1

# Regenerate Telemetry Theatre HTML from single source of truth
cd C:\repos\f1-track-predictor; .\.venv\Scripts\python.exe scripts\generate_telemetry_overlay.py

# Run full verification suite
cd C:\repos\f1-track-predictor; .\.venv\Scripts\python.exe -m pytest -q
cd C:\repos\f1-track-predictor\web; npm run typecheck; npm test -- --run; npm run build
```
