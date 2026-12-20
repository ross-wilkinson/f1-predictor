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
cd C:\repos\f1-track-predictor; .\.venv\Scripts\python.exe -m pytest -v
cd C:\repos\f1-track-predictor\web; npm run typecheck; npm test -- --run; npm run build
```

---

## 6. Phases 1–4 Completion: Domain Priors Alignment, 100% Corner Coverage, Attrition `a.tw` & Championship UI (2026-12-16)

### A. Domain Authority & 12 Pipeline Conflicts Resolved (`DOMAIN_PRIORS.md`, `AGENTS.md`)
- **Governance & Priors Locked:** `docs/DOMAIN_PRIORS.md` (reviewed by Ross, 2026-12-16) and `AGENTS.md` establish the 5 locked estimands (`quali`, `race`, `race_post_quali`, `wdc`, `wcc`), strict causal forward-chaining (`train_year < test_year` + online prior-round updates), `F1V6Synth` v4 audio invariance, and cache/artifact hygiene rules.
- **12 Domain/Pipeline Conflicts Resolved:**
  1. **Unified Fuel-Corrected Stint Physics (`src/f1_predictor/features/stints.py`, `config.py`):** Fuel-burn correction (`0.059 s/lap` 2022–2025; `0.045 s/lap` 2026), compound offsets (`SOFT/MEDIUM/HARD`), push–cool–push & Sprint Lap-1 guards, within-session track-evolution detrending with rain-reset detection, and Empirical-Bayes stint-length precision weighting (`deg_prior_tau_sq`, `deg_min_lap_sigma_sq`).
  2. **Cross-Era Normalization & Subsample Guard (`src/f1_predictor/features/normalize.py`):** Lap/sector/deg deltas expressed as `%` of session median `best_lap`, sparse-subset anchoring (`<85%` coverage anchored to full-grid `best_lap`), night-circuit session weighting (`NIGHT_CIRCUITS`), and FP1-only rookie tester detection (`detect_rookie_fp1_drivers`).
  3. **Unified Corner & Straight Geometry (`src/f1_predictor/features/corners.py`, `config.py`):** Bounded entry-to-exit corner windows, distance-weighted `straight_fraction`, and support for `fixed_kmh` (`<130 / 130–210 / >210`), `era_quantile`, and Pirelli-style `lateral_g` (`<2.5g / 2.5–4.0g / >4.0g`) regimes.
  4. **Zero-Leakage Sprint & Circuit Provenance (`scripts/build_full_openf1_dataset.py`, `scripts/export_web_data.py`, `scripts/cache_openf1_corner_speeds.py`):** Strictly forbids `SQ`/`S` fallback into 2022–2023 Qualifying, builds circuit maps/corners from Practice telemetry only (never future/Qualifying laps), canonicalizes `circuit_key` aliases across FastF1 & OpenF1 (`canonicalize_circuit_key`), coalesces `Team`, fetches official `grid_position` + `grid_penalty_delta` + `pit_lane_start_flag` + `quali_no_time_flag`, retains Q1 non-qualifiers at tail, separates DNF/DNS/DSQ ordering, and repairs 10 missing 2023 Top-10 `race_points` rows deterministically.
  5. **Causal Lineages & Teammate Imputation (`src/f1_predictor/features/hierarchical.py`):** Canonical `constructor_lineage_id` across rebrands (`AlphaTauri → RB → Racing Bulls`, `Alfa Romeo → Kick Sauber → Audi`, `Renault → Alpine`), 2026 regulation-break carryover discount (`0.15` constructor / `0.20` driver), `cadillac_2026` cold-start prior, and same-weekend teammate practice imputation.

### B. 100% 2022–2026 Corner-Speed Coverage & Full Dataset (`f1_weekend_dataset.parquet`)
- **OpenF1 Corner-Speed Cache Complete (`70/70`):** Merged all **`1,897` OpenF1 rows** (`93` 2023–2026 weekends in `openf1_driver_corner_speeds.parquet`) + **`100` 2022 FastF1 rows** (`5` weekends) into **`2,005` driver-weekend rows across `98` GPs (`26` circuits)** (`2022`: 100 · `2023`: 440 · `2024`: 479 · `2025`: 480 · `2026`: 506).
- **Verified Non-Null Coverage (`data/processed/f1_weekend_dataset.parquet`):**
  - `slow_corner_delta` & `top_speed_delta`: **`1,997 / 2,005` (`99.6%`)** (only 8 drivers lacking clean Practice telemetry remain null: 2023 Spa `GAS/STR/VER`, 2024 Shanghai `HUL`, 2025 Austin `RUS`, 2026 Shanghai `PER`, 2026 Montreal `COL`, 2026 Zandvoort `RUS`)
  - `full_throttle_pct_delta`: **`1,996 / 2,005` (`99.6%`)**
  - `medium_corner_delta`: **`1,915 / 2,005`** · `fast_corner_delta`: **`1,254 / 2,005`** (circuit speed-profile dependent)
  - `grid_position`, `Team`, `race_date`: **`2,005 / 2,005` (`100.0%`)**

### C. Full Corner-Regime A/B (`97` Practice Bundles, `885` Corners)
- Evaluated `fixed_kmh`, `era_quantile`, and `lateral_g` across all **97** cached Practice telemetry bundles (`885` classified corners, median apex `2.69g`):
  - `fixed_kmh` (`52.8%` S / `30.7%` M / `16.5%` F): mean Primary ρ = `0.6526`, MPE = `3.464`, 2025 ρ = `0.6400`, 2026 ρ = `0.7662` (`MPE 2.918`).
  - `era_quantile` (`53.6%` S / `30.9%` M / `15.6%` F): mean Primary ρ = `0.6532`, MPE = `3.462`, 2025 ρ = `0.6397`, 2026 ρ = `0.7657` (`MPE 2.918`).
  - **`lateral_g` (`42.2%` S / `37.0%` M / `20.9%` F):** mean Primary ρ = **`0.6556`** (`+0.0030` vs. `fixed_kmh`), MPE = **`3.440`**, 2025 ρ = **`0.6421`**, 2026 ρ = `0.7651` (**`MPE 2.909`**) → **automatically selected (`defaultRetained: lateral_g`)** in `artifacts/corner_regime_ab_results.json` and exported into `web/src/data/f1Data.json`.

### D. Strictly Causal 14-Model Forward-Chaining & Dual Evaluation (`2023–2025` Primary + `2026` Stress Test)
- **Qualifying (`quali`):** `pooled_hierarchical_elasticnet` leads `2023–2025` (`70` GPs: **ρ = `0.7178`**, τ = `0.5585`, MPE `3.189`, Top-3 `61.0%`, P1 `44.3%`) over `hierarchical_prior_baseline` (`0.6950`), `attrition_pure_history` (`0.6856`, Win Brier `0.0371`, Order Log Score `-35.72`), `global_all_ridge` (`0.6730`), and `fp_pace_baseline` (`0.6490`). On `2026` (`23` GPs), `pooled_hierarchical_elasticnet` reaches **ρ = `0.8786`** (MPE `2.111`).
- **Pre-Quali Race (`race`):** `pooled_hierarchical_elasticnet` leads `2023–2025` `all_starters` (**ρ = `0.6241`**, MPE `3.603`, Top-3 `57.1%`, P1 `44.3%`) over `hierarchical_prior_baseline` (`0.6118`), `attrition_pure_history` (`0.6080`, Win Brier `0.0340`, Order Log Score `-35.59`), and `fp_pace_baseline` (`0.4559`); on `classified_finishers` it rises to **ρ = `0.7490`** (MPE `2.586`). On `2026`, it reaches **ρ = `0.7155`** (`all_starters`) / **`0.8403`** (`classified_finishers`).
- **Post-Quali Race (`race_post_quali`):** `pooled_hierarchical_elasticnet` leads `2023–2025` `all_starters` (**ρ = `0.6951`**, MPE `3.081`, Top-3 `67.1%`, P1 `54.3%`) over `pooled_interaction_elasticnet` (`0.6862`), `quali_grid_baseline` (`0.6624`, P1 `58.6%`), and `attrition_covariate` (`0.6470`, Win Brier `0.0380`, Order Log Score `-35.03`). On `classified_finishers`, `pooled_hierarchical_elasticnet` hits **ρ = `0.8127`** (MPE `2.109`, P1 `60.0%`) vs. `quali_grid_baseline` (`0.7597`). On `2026`, `pooled_hierarchical_elasticnet` hits **ρ = `0.7336`** (`all_starters`) / `0.8554` (`classified_finishers`; `global_gbr` `0.8564`).

### E. Hierarchical Time-Weighted Attrition (`a.tw`) & WDC/WCC Championship Simulator (`n_sims = 1500`)
- Implemented `HierarchicalAttritionModel` (`src/f1_predictor/models/attrition.py`) with Reverse Plackett–Luce likelihood, geometric day-decay power priors, analytical L-BFGS-B gradients, and Laplace posterior simulation, plus era-aware `simulate_remaining_championship` / `evaluate_championship_backtest` (`src/f1_predictor/models/championship.py`: Main + Sprint scoring, 2022–2024 vs. 2025+ Fastest Lap rules, Art. 7.2 countback, WDC driver-follows-points vs. WCC constructor-retains-points).
- **2023–2025 Primary Championship Backtest:**
  - **WDC:** `attrition_hierarchical_correlated` (`Brier Champ = 0.0098`, `LogLoss = 0.0301`, `Champ NLL = 0.3414`, `Brier Top-3 = 0.0217`, ρ = `0.9168`, `MAE = 24.08 pts`) beats `naive_ytd_pace` (`0.0163`, `0.0470`, `0.5148`, `0.0286`, `0.9084`, `26.10 pts`).
  - **WCC:** `attrition_hierarchical_correlated` (`Brier Champ = 0.0437`, `LogLoss = 0.2083`, `Champ NLL = 1.4044`, `Brier Top-3 = 0.0445`, ρ = `0.8992`, `MAE = 42.62 pts`) beats both `naive_ytd_pace` (`0.0462`, `0.3466`, `2.3529`, `0.0568`, `48.17 pts`) and `attrition_pure_history_iid` (`0.0507`, `0.4338`, `2.7336`, `0.0456`, `44.24 pts`).
- **2026 Stress Test:** `attrition_hierarchical_correlated` achieves WDC `Brier = 0.0061` / `LogLoss = 0.0228` / ρ = `0.9514` / `MAE = 19.90` and WCC `Brier = 0.0041` / `LogLoss = 0.0172` / `Brier Top-3 = 0.0988` / ρ = `0.9585` / `MAE = 37.58`.

### F. Phase 4 Web UI (`ChampionshipPage`, Causal Validation UI, Visual QA & Verification)
- **UI & Data Export (`web/src/pages/ChampionshipPage.tsx`, `ValidationPage.tsx`, `RacePredictorPage.tsx`, `CircuitLabPage.tsx`, `NavBar.tsx`):** Added `#/championship` WDC/WCC tracker with season selector (`2023–2026`), checkpoint scrubber (`R0`–`Final`), title/top-3 calibration curves, and backtest tables; upgraded `#/validation` to the 14-model causal ladder, `All Starters` vs. `Classified Finishers`, `2026 Stress Test`, Corner-Regime A/B table, and Order Effect / Lawson Seat-Swap Reality Check; upgraded `#/` with Attrition Win/Podium/Pts probabilities, `P10–P90` intervals, starting-grid penalty badges, pit-lane (`PL`) and DNF tags.
- **Final Verification (All Passing After Final Data & UI Sync):**
  - Strict JSON validation (`parse_constant` rejecting NaN/Infinity): **pass** (`web/src/data/f1Data.json`, `7,625.5 KB`).
  - `.\.venv\Scripts\python.exe -m pytest -v`: **49/49 passed**.
  - `npm run typecheck`: **exit 0** · `npm test -- --run`: **5/5 passed** · `npm run build`: **exit 0**.
  - Headless Chromium smoke check against `http://127.0.0.1:5174/` (`#/`, `#/championship`, `#/circuits`, `#/validation` at `1440×900` & `390×844`): **0 console errors, 0 page errors, 0 horizontal overflow** across all 8 views (`Default Retained: lateral_g`, `97 weekends recomputed · 885 corners classified`), alongside 34 Phase 4 QA captures in `artifacts/qa_phase4/` (local-only, uncommitted).

---

## 7. Phase 6 Polish & Telemetry Bug-Fix Pass (2026-12-17)
- **Parked Audio Synth Clips (Next Quota Cycle):** The 4 uploaded Ferrari onboard audio clips (`2023–2026`) are parked for the next quota cycle; `F1V6Synth` v4 DSP in `scripts/generate_telemetry_overlay.py` remained 100% untouched.
- **Race Predictor & Championship UI (`RacePredictorPage.tsx`, `ChampionshipPage.tsx`):** Verified default model `pooled_hierarchical_elasticnet` with subtle `Recommended` pills and added the **Whole-Grid Season Evolution (`R0 → Final`)** card with `Title Probability (%)` contender filtering + `Projected Final Position` Bump Chart (`Top 10`/`Full Grid` & WCC focus).
- **Telemetry Theatre Bugs Resolved (`exporter.py`, `generate_telemetry_overlay.py`, `telemetry-theatre.html`):** Removed the `6.0G` lateral clip and hardcoded `5.5G` radar/trace cap in favor of dynamic per-lap `G_LIMIT` scaling, repaired dropped/frozen OpenF1 `car_data` segments (`throttle/brake=104`, e.g., `2026_suzuka_Q_ANT_SOFT`) via `location` velocity + normalized H2H distance alignment, and fixed `<label>`/`<button>` nesting, async request races, and Driver A/B swap sync in baseline selection.
- **2023–2025 Qualifying Telemetry Backfill (`scripts/cache_openf1_corner_speeds.py --quali-only`, `generate_telemetry_overlay.py`):** Extended `quali_laps` caching & catalog ingestion to `2023–2026` with `(year, track, session, driver)` deduplication (`138` new top-3 Qualifying laps cached across `2023` & `2024`; `2025` Baku Qualifying returns HTTP 404 upstream on OpenF1 `laps`/`car_data`), expanding `web/public/telemetry/index.json` to **371 laps across 5 years (`2022–2026`) & 26 circuits** (`2022`: 87 · `2023`: 72 · `2024`: 74 · `2025`: 69 · `2026`: 69) with `F1V6Synth` v4 DSP 100% untouched.
- **Two-Stage Spatial Quartic Spline ($k=4$) + 1D Total Variation + Firm/SCAD $L_1$ G-Force Pipeline (`src/f1_predictor/telemetry/exporter.py`, `tests/test_telemetry_gforce.py`):** Replaced `gaussian_filter1d` + causal EMA G-force smoothing in `estimate_gforces_spatial_tv` with true-meter calibrated `UnivariateSpline(..., k=4, s=0.25*N_pos)` on raw GPS arc-length $s$ (with noise-free calibration, stalled/reversed GPS cleanup, and `make_smoothing_spline` knot-spike guard), `UnivariateSpline(..., k=3, s=0.05*N_v)` on raw speed timestamps, exact pure-NumPy Condat $O(N)$ 1D TV (`lam_tv=0.32`), and unbiased Firm/SCAD $L_1$ thresholding (`lam_l1_lat=0.22`, `lam_l1_long=0.08`, `gamma=2.5`) prior to $G_{\text{res}} = \sqrt{G_{\text{lat}}^2 + G_{\text{long}}^2}$. Regenerated all **371** Telemetry Theatre laps + HTML overlays (leaving only the 4 parked 2023–2026 Ferrari audio clips for the next cycle); `pytest -q` **54/54 passed**, Visual QA (`1440×900` on `2022 Bahrain LEC`, `2025 Suzuka VER`, `2026 Suzuka RUS`) confirmed flat `0g` straights, sharp braking sync, unclipped Suzuka peaks, preserved 2026 MGU-K clipping, and `0` console errors, with `F1V6Synth` v4 DSP 100% untouched.
- **Uniform Top-10 Qualifying (`Q` P1–P10) Telemetry Theatre Standardization (`2022–2026`):** Generalized `scripts/cache_openf1_corner_speeds.py` with `--quali-top-n` (`top_n: int = 3` default, `10` for this backfill) and cached **644** missing P4–P10 Qualifying laps (`276` existing P1–P3 cache hits) across `2023–2026`; standardized `src/f1_predictor/telemetry/exporter.py` (`2022` FastF1 Top-10 `Q` across Bahrain, Monaco, Austria, Silverstone, and Monza, removing extra FP1/FP2/FP3/Sprint practice laps) and `scripts/generate_telemetry_overlay.py` (capping `2023–2026` OpenF1 ingestion at Top-10 `Q` per circuit and pruning stale non-`Q` / >P10 lap JSONs). Regenerated `web/public/telemetry/index.json` (**970** laps across **5** seasons & **26** circuits — `2022`: 50 across 5 circuits · `2023`: 220 across 22 circuits · `2024`: 240 across 24 circuits · `2025`: 230 across 23 circuits · `2026`: 230 across 23 circuits, `min=10, max=10` per circuit, `globalGLimit=10.5`, `defaultLapId=2026_abu_dhabi_Q_HAD_SOFT`, `0` NaN/Inf, `0` duplicates), `pytest -q` **54/54 passed**, headless Chromium verified `10` drivers in `#sel-driver` across `2022–2026` with `0` console/page/HTTP errors, and `F1V6Synth` v4 audio DSP remained 100% untouched.
- **Full 22-Round `2022` FastF1 Backfill (`115`-GP Dataset & `1,140` Uniform Top-10 `Q` Telemetry Laps):**
  - **2022 Historical Cache & Dataset (`scripts/build_full_2022_fastf1.py`, `fastf1_loader.py`, `dataset.py`, `hierarchical.py`):** Pulled all remaining 17 rounds of `2022` from FastF1's free historical archive (`data/cache/`, no F1TV credentials), unified `fastf1_loader.canonicalize_circuit_key` with `config.canonicalize_circuit_key`, fixed early-session `car_data` gap checking so `2022 R21 Interlagos FP1` loads all 572 laps cleanly, and hardened the `year <= 2023` Sprint pre-Quali `FP1`-only guard (`Imola`, `Austria`, `Interlagos`). Merged `440` `2022` rows (`22` GPs) with `2023–2026` OpenF1 (`93` GPs) into **`2,345` rows across `115` GPs & `27` circuits** (adding **Circuit Paul Ricard**, `5.842 km`, extracted Practice-only via FastF1), with `100.0%` `2022` coverage on `Team`, `race_date`, `slow/medium/fast_corner_delta`, `top_speed_delta`, `full_throttle_pct_delta`, `race_points`, `sprint_points`, `race_classified`, `quali_pace_delta`, and `439/440` `grid_position` (only `2022 R02` Jeddah `MSC` `Withdrew`).
  - **Telemetry Theatre (`1,140` Laps):** Expanded `src/f1_predictor/telemetry/exporter.py` and `_TELEMETRY_CIRCUIT_META` (`paul_ricard`) to export Top-10 `Q` (`P1–P10`) across all `22/22` rounds of `2022` (`220` laps, `min=10, max=10` per circuit), bringing `web/public/telemetry/index.json` to **`1,140` laps across `5` seasons & `27` circuits** (`2022`: 220 · `2023`: 220 · `2024`: 240 · `2025`: 230 · `2026`: 230) with `F1V6Synth` v4 audio DSP 100% untouched.
  - **Updated 115-GP Causal, Corner A/B & Championship Metrics (`web/src/data/f1Data.json`):** Re-ran `ab_test_corner_regimes.py` (`114` Practice bundles, `1,803` corners, `defaultRetained: fixed_kmh` as `lateral_g` led by `+0.0002` primary ρ) and `export_web_data.py` (`9,798.2 KB`, strict JSON): `2023–2025` Qualifying led by `hierarchical_prior_baseline` (`0.6982`) over `pooled_hierarchical_elasticnet` (`0.6900`, `2026` `0.8759`); Pre-Q Race led by `pooled_hierarchical_elasticnet` (`0.6328`, classified `0.7664`, `2026` `0.7134`); Post-Q Race led by `pooled_hierarchical_elasticnet` (`0.6985`, classified `0.8207`, `2026` `0.7317`; `attrition_covariate` `0.6780`); WDC `attrition_hierarchical_correlated` improved to `Brier 0.0089` / `LogLoss 0.0272` / `MAE 23.44 pts`, and `2023` R0 WDC/WCC forecasts are now trained on all `22` `2022` GPs (`VER 383.0 pts / 54.5%`, `Red Bull Racing 646.5 pts / 51.1%`).
- **Dynamic Per-Weekend Pole Lap YouTube Links (`2022–2026`, `114/114` Verified `@Formula1`):**
  - Added `src/f1_predictor/telemetry/pole_youtube_links.json` containing **114 unique oEmbed-verified official `@Formula1` YouTube video IDs** (`2022`: 22 · `2023`: 22 · `2024`: 24 · `2025`: 23 · `2026`: 23; **0** fallbacks; `2022_Bahrain -> jSIAT0UYotQ`, `2026_Abu Dhabi -> gyPX2bBwQQU`, `2026_Barcelona -> uMDxwGVbEfQ`, `2026_Madrid -> c54YIyy1r7w`, `2026_Sepang -> q7iVFMM0XQA`, `2026_Las Vegas -> WILHYHpbOy4` verified `publishDate 2026-11-20`).
  - Wired `poleYoutubeByWeekend` into `web/public/telemetry/index.json`, `poleYoutubeUrl`/`poleYoutubeDirect`/`poleDriverName`/`poleYoutubeTitle` into `INITIAL_DATA.meta`, and dynamic `#yt-pole-link` updates (label, tooltip, `href`, plus automatic YouTube search fallback for unverified future rounds) in `scripts/generate_telemetry_overlay.py`, keeping `F1V6Synth` v4 audio DSP 100% untouched.
  - Regenerated `web/public/telemetry/index.json`, `web/public/telemetry-theatre.html`, `web/public/leclerc_bahrain_overlay.html`, and `artifacts/leclerc_bahrain_overlay.html`; `pytest -q` **54/54 passed** and headless Chromium verified `#yt-pole-link` across 15 weekends (`2022–2026`) with `0` console/page errors and zero layout overflow.

---

## 8. Completed Next-Cycle Roadmap (2026-12-20)

All items previously parked for the next cycle are now completed, benchmarked on the strict causal **115-GP (`2,345` rows)** forward-chaining harness (`2023–2025` primary + `2026` active-aero / 22-car stress test), and surfaced in the Validation UI:

### A. GPBoost Mixed-Effects GBDT + TreeSHAP Interaction Audit (Honest Null Result)
- **Implementation & Artifacts:** `src/f1_predictor/models/gpboost_model.py`, `scripts/benchmark_gpboost.py`, `tests/test_gpboost_model.py`, `artifacts/gpboost_benchmark.json` (`301.6s` total).
- **Causal Forward-Chaining Verdict (`GPBoost vs Pooled Hierarchical EN`):**
  - **Qualifying:** `2023–2025` `Δρ = -0.0348` (`p = 0.00075`, win rate `28.6%`); `2026` `Δρ = -0.0321` (`p = 0.0019`, win rate `21.7%`).
  - **Pre-Quali Race:** `2023–2025` `Δρ = -0.0605` (`p < 0.0001`, win rate `30.0%`); `2026` `Δρ = -0.0391` (`p = 0.0214`, win rate `30.4%`).
  - **Post-Quali Race:** `2023–2025` `Δρ = -0.0389` (`p < 0.0001`, win rate `25.7%`); `2026` `Δρ = -0.0181` (`p = 0.196`, win rate `43.5%`).
- **TreeSHAP Linearity & Interaction Audit:** Confirms dominant signal is predominantly linear (`grid_position` `R² = 0.92`, `quali_position` `R² = 0.83–0.93`, `s2_delta` `R² = 0.87`), with top pairwise interactions (`2×|SHAP_ij|`) accounting for only `1.4%–3.6%` of total `|SHAP|` — explaining why shallow mixed-effects trees add variance without systematic out-of-sample lift over Pooled Hierarchical ElasticNet.

### B. Bayesian Quali GAMM & Horseshoe-Spline Attrition (`nutpie` MCMC + `68% HDI` Calibration)
- **Implementation & Artifacts:** `src/f1_predictor/models/bayesian_gamm.py`, `scripts/benchmark_bayesian_gamm.py`, `tests/test_bayesian_gamm.py`, `artifacts/bayesian_gamm_benchmark.json` (`nutpie`, `draws=600`, `tune=600`, `chains=2`, `target_accept=0.95`, `535.9s`).
- **Rank Accuracy & Proper-Scoring Sweep:**
  - **Qualifying (`bayesian_quali_gamm`, Student-t + Horseshoe):** **#1** on `2023–2025` (`ρ = 0.7062`, `MPE = 3.26`, `P1 = 44.3%`, `Win Brier = 0.0398`, `OLS = -35.05`), ahead of `hierarchical_prior_baseline` (`0.6982`) and `pooled_hierarchical_elasticnet` (`0.6900`). On `2026`: `ρ = 0.8675` (`3rd`, behind `pooled_hierarchical_elasticnet` `0.8759`).
  - **Pre-Quali Race (`horseshoe_spline_attrition`, Reverse-PL + B-Splines):** Resolves isotropic `sigma_beta` collapse (`ρ` `0.5716 → 0.6276`, `2nd` behind `pooled_hierarchical_elasticnet` `0.6328`; `2026` `0.7085`).
  - **Post-Quali Race (`horseshoe_spline_attrition`):** Sweeps **2023–2025 proper scoring** (`P1 = 62.9%`, `Win Brier = 0.0302`, `Top-3 Brier = 0.0701`, `Win LogLoss = 0.0999`, `OLS = -33.19`, `ρ = 0.6933`) ahead of `attrition_covariate` (`0.6780`, `OLS = -34.36`) and Starting Grid (`0.6624`), and ranks **#1 on `2026` Post-Quali (`ρ = 0.7318`, `P1 = 60.9%`)**.
- **Uncertainty Calibration & Posterior Diagnostics (`68% HDI` Target = `68.3%`):**
  - `2023–2025` empirical `68% HDI` coverage: Quali `76.6%` (`7.7 pos`), Pre-Quali `74.5%` (`7.4 pos`), Post-Quali `74.8%` (`6.6 pos`); `2026`: `85.6%` / `80.1%` / `79.9%`; `Top-3 Actual`: `92.9%–94.8%`; `Backmarkers P15+`: `68.0%` / `56.5%` / `60.0%`.
  - Heavy tails confirmed on Qualifying (`Student-t ν = 2.05–2.17`). Horseshoe effective active dimensions: `8.6–17.2 / 39` (Quali), `3.7–6.4 / 33` (Pre-Quali), `5.1–9.2 / 45` (Post-Quali). Top nonlinear B-splines: `grid_position` (4/4 folds), `quali_time_delta` (3/4), `s2_delta` (3/4).
  - **MCMC `R̂` Transparency Note:** The 2024 2-season fold showed minor ridge lag (max `R̂ = 1.08–1.14` with `chains=2, tune=600`); addressable by scaling to `chains=4, tune=1000`.

### C. `2022–2026` Ferrari Era Synth Presets (`F1V6Synth` v4 Baseline Preserved)
- **Profile & Scripts:** `scripts/analyze_ferrari_era_fft.py`, `artifacts/ferrari_2023_2026_fft_profiles.json`, synced into `scripts/generate_telemetry_overlay.py`, `artifacts/leclerc_bahrain_overlay.html`, `web/public/leclerc_bahrain_overlay.html`, and `web/public/telemetry-theatre.html`.
- **Governance Updated (`AGENTS.md`):** `F1V6Synth` v4 `2022` baseline audio DSP remains mathematically identical (`0` diff); year presets `2023–2026` derive directly from `artifacts/ferrari_2023_2026_fft_profiles.json` (`2023` deeper scoop lift / softer MGU-K, `2024` brighter grit +4.3 kHz LP / faster blips, `2025` bassier `o05`/`o15` thump, `2026` restored electric whine `elec_level_scale=1.021`).

### D. Validation UI Integration (`web/src/types/f1.ts`, `web/src/pages/ValidationPage.tsx`)
- Upgraded **Model Ladder** to **16 models across Tiers 0–3** with Tier 3 styling/legend (`Bayesian Quali GAMM`, `Horseshoe-Spline Attrition`, `GPBoost Mixed-Effects`), dynamic Hero Verdict Strip synced to `causalValidation.verdict`, and zero horizontal scroll clipping.
- Added **Bayesian Uncertainty Calibration (`68% HDI`) & Posterior Diagnostics** (8 cohorts, `ν`, `m_eff`, B-splines, `R̂` note) and **GPBoost Mixed-Effects & TreeSHAP Interaction Audit** (honest Wilcoxon pill, Main Effects linearity bars `R²`, Pairwise `2×|SHAP_ij|` share table) cards to **Ablations & Reality Checks**, and fixed the Corner-Regime A/B summary text to match retained `fixed_kmh` (`114` bundles / `1,803` corners).

---

## 9. Phase 8: Dynamic State-Space Reverse-PL UI & Data Promotion (2026-12-20)

- **Promoted Causal Engine (`web/src/data/f1Data.json`, `scripts/export_web_data.py`):**
  - Exported **20 causal models** (`+dynamic_rpl_linear_s1`, `dynamic_rpl_gpboost_s1`, `dynamic_rpl_pure`, `dual_gpboost_gamm`) and **`dynamic_rpl_championship`** as `championship.primaryModel` (`meta.probEngine = "dynamic_rpl"`, `recommendedModels = { quali: "dynamic_rpl_linear_s1", race: "pooled_hierarchical_elasticnet", race_post_quali: "dynamic_rpl_gpboost_s1" }`).
  - **2023–2025 Primary Headline Wins:** `Dynamic Reverse-PL (Linear S1)` leads Qualifying (**ρ = `0.7219`**, `MPE = 3.15`, `Win Brier = 0.0345`, `OLS = -34.54`); `Pooled Hierarchical EN` leads Pre-Q/Post-Q point `ρ` (`0.6328` / `0.6985`); `Dynamic Reverse-PL (GPBoost S1)` leads Post-Q Win Brier (**`0.0279`**, `LogLoss = 0.094`, `P1 = 61.4%`) and `2026` Post-Q Classified (`ρ = 0.8572`); `Dual GPB → GAMM` leads Post-Q `OLS` (**`-33.0986`**, `ρ = 0.6966`) and `2026` Post-Q All (`ρ = 0.7321`).
  - **Championship Backtest:** `Dynamic Reverse-PL` cuts `2023–2025` WDC Title Brier by **54%** (`0.0041` vs `0.0089` Hier. Correlated, `0.0158` Naive YTD; `Pts MAE 22.9` vs `23.4`) and WCC Title LogLoss by **42%** (`0.1355` vs `0.2354`; `Brier 0.0364` vs `0.0444`), while sweeping `#1` **2026 Top-3 Brier & LogLoss** on both WDC (`0.0321` / `0.1024`) and WCC (`0.0729` / `0.2172`) despite honest runaway-leader champion-odds conservatism (`0.0190` / `0.0055`).
- **React UI Promotion (`f1.ts`, `RacePredictorPage.tsx`, `ChampionshipPage.tsx`, `ValidationPage.tsx`, `App.test.tsx`):**
  - **`RacePredictorPage.tsx`:** Defaults to `dynamic_rpl_linear_s1` in Qualifying, smoothly switches across `recommendedModels[mode]` (`quali -> dynamic_rpl_linear_s1`, `race -> pooled_hierarchical_elasticnet`, `race_post_quali -> dynamic_rpl_gpboost_s1`), surfaces `Recommended` badges, adds a **2022 training-seed fallback guard** (`pooled_hierarchical_elasticnet` + pace/grid seed so 2022 ranks are never empty), and documents `Dynamic State-Space Reverse-PL` `68% HDI` (`72.8%–74.2%` coverage).
  - **`ChampionshipPage.tsx`:** Promotes **`Dynamic State-Space Reverse-PL`** (`#0071E3` lead stroke) across standings, `68% HDI` bars, trajectories, **4-model calibration curve**, **4-model backtest summaries**, **phase-by-phase breakdown**, and updated Executive Summary narrative.
  - **`ValidationPage.tsx`:** Expands **Model Ladder** to **20 models** with matched BarChart/table height, updates dynamic Hero Verdict Strip, adds **`Dynamic 68% Cov (Width)`** to Bayesian Uncertainty Calibration, and adds the **Dynamic State-Space Verification Card** (`Reverse-PL vs. Forward-PL`, `7`-checkpoint `PyMC nutpie` vs. Sparse Laplace equivalence, and Two-Stage `GPBoost → GAMM` ablation).

