# F1 Track Predictor & Telemetry Theatre — Progress & Next Steps

> **Last Updated:** 2026-12-14  
> **Repository:** `C:\repos\f1-track-predictor` (`master`, clean working tree)  
> **Latest Telemetry Theatre Commit:** `090e383`

---

## 1. Completed & Verified Work

### A. Core Python ML & Telemetry Pipeline (`src/f1_predictor/`)
- **Data Ingestion (`data/fastf1_loader.py`, `data/openf1_client.py`):**
  - Auth-free FastF1 loader (cached in `data/cache/`) for 2022–2024 sessions + corner metadata.
  - Auth-free OpenF1 REST client (`data/openf1_cache/`) with persistent disk JSON cache, `0.45 s` polite pacing, `Retry-After`, and exponential 429 backoff (no paid F1TV subscription required).
  - Multi-season dataset (`data/processed/f1_weekend_dataset.parquet`, 244 rows across 12 GPs, 2022–2024: Bahrain, Monaco, Austria [Sprint], Silverstone, Monza).
- **Bounded Corner Corridor Features (`features/corners.py`):**
  - Data-driven non-overlapping entry-to-exit corner corridors (`compute_corner_bounds`), empirically validated via `scripts/ab_test_corner_bounds.py` (0 chicane overlaps vs 15 for fixed `±50 m`; Silverstone corner-to-Q correlation improved `0.659 → 0.842`).
- **Modeling & Post-Qualifying Mode (`models/`, `workflow.py`, `cli.py`):**
  - Within-track Ridge & pooled interaction models with Leave-One-Year-Out (LOYO) CV.
  - Full **Post-Qualifying Sunday Race mode (`race_post_quali`)** evaluated against `quali_grid_baseline`.
  - Test suite: `pytest -v` (**14/14 passing**).

### B. Main React Web App (`web/`)
- React 19 + TypeScript + Vite + Tailwind CSS v4 + Recharts (`RacePredictorPage`, `CircuitLabPage`, `BacktestPage`, `MethodologyPage`, 3-state Light/Dark/System theme toggle, 3-way target toggles including Post-Quali).
- Visual QA harness (`web/scripts/visual_capture.mjs`, `puppeteer-core`) verified clean across desktop (`1440×900`) and mobile (`390×844`) with 0 console/page errors and 0 horizontal overflow.

### C. 10/10 Interactive F1 Telemetry Theatre & Ferrari 066/7 V6-Hybrid Audio Synth
- **Generator:** `scripts/generate_telemetry_overlay.py`
- **Outputs:** `artifacts/leclerc_bahrain_overlay.html` & `web/public/leclerc_bahrain_overlay.html`
- **Acoustic Engine (v4, commit `c24267b`):**
  - Calibrated via STFT/FFT (`scripts/analyze_f1_audio_fft.py` -> `artifacts/ferrari_066_7_fft_profile.json`) against real onboard audio (`videoplayback.m4a`, gitignored).
  - 25 Hz de-aliased sequential gear reconstruction (`8→7→6→5→4→3→2` into Turn 1 at `10,310–10,559 rpm`), additive crank-order bank (`0.5×–9×`), 6-stage measured formant EQ, combustion micro-jitter, `0.33×` MGU-K overrun flutter, off-throttle crackle, `2.4 ms` exhaust comb resonator, aero wind, `14 ms` upshift pop, and raised-cosine downshift rev-match swells.
  - Exposed via a clean `Sound: ON / OFF` toggle (no mixer sliders).
- **10/10 Apple HIG UI (commits `5e1c2dc` → `090e383`):**
  - **Unified Single-Rectangle Fluid Window:** Scales smoothly from `1440×900` laptops to `2560×1440` 27" monitors and `390×844` mobile with equal side/main panel heights.
  - **5-Dropdown Future-Ready Selector Header (Left Panel Top):** `Year` (`2022`), `Track` (`Bahrain`), `Session` (`Qualifying`), `Driver` (`LEC · Charles Leclerc (Ferrari)`), and `Tyre` (`SOFT` with Pirelli red ring).
  - **Minimal Cockpit Cluster:** 15 horizontal shift LEDs (`Green → Red → Blue`), clean single hero Throttle (left emerald) & Brake (right crimson) circular ring framing Speed, shift-coordinated digital RPM, and live FastF1 `DRS` pill, plus bare `1–8` gear ladder.
  - **2-D 360° Reaction G-Force Radar (`G-FORCE (REACTION)`):**
    - Scale-invariant lateral acceleration ($a_y = -v\dot{\psi}/g_0$) via `CubicSpline` + Gaussian smoothing (`σ = 0.24 s`), plotted in driver reaction-force frame ($\vec{g}_{\text{felt}} = (-a_x, -a_y)$: `BRK` up, `ACC` down, `L` left, `R` right).
    - Smooth 2-D Gaussian KDE "galaxy" residence-time track heat signature clipped inside the `240 px` radar circle, framed by slim `6 px` axis-aligned `LON` & `LAT` marginal bars.
  - **Circuit Map & Unified Lap/Sector Timing:**
    - Speed-zone-colored racing line, animated Ferrari comet trail, clickable turn badges with frosted hover tooltips, and matching white bordered pills for `S1`, `S2`, and `S/F · S3`.
    - Unified top-right timing block: hero lap clock + subtle grey distance (`3,986 / 5,362 m`), `S1 / S2 / S3` FIA-colored sector pebbles (`29.115` Green / `38.702` Purple / `22.741` Yellow), and permanent matching delta pebbles underneath (`SAI` provisional pole deltas + `PB` personal best deltas).
  - **Full-Width Time-Series Traces & Bottom Transport:**
    - Map-matched speed-zone `KM/H` trace (`275 / 210 / 130 / 0`) with 1:1 braking bands (`T1, T4, T6, T8, T10, T11, T13, T14`), `PEDAL` trace, and crisp white `TOTAL G` curve over squared-energy stacked physical contribution fills (Braking red, Accel green, Lateral violet).
    - Interactive hover crosshair + frosted readout popover, click-to-seek, and keyboard shortcuts (`Space`, `←/→`, `Shift+←/→`, `M`, `R`, `1/2/3`).

---

## 2. Prioritized Next Steps for Tomorrow

1. **Wire the 5 Selector Dropdowns to Multi-Lap / Multi-Track Data:**
   - Export a compact multi-driver / multi-track JSON telemetry index (e.g., Bahrain, Silverstone, Monaco, Austria, Monza across top qualifiers & compounds using cached FastF1 + OpenF1 free tier) so switching `Year`, `Track`, `Session`, `Driver`, or `Tyre` dynamically reloads the circuit map, track heat signature, traces, sector deltas, and V6 synth live!
   - Embed the Telemetry Theatre directly as a first-class route/tab inside the main React app (`web/`) alongside the Predictor, Circuit Lab, and Backtest pages.
2. **Head-to-Head Qualifying Ghost Battle (H2H Mode):**
   - Compare two laps simultaneously (starting with **Leclerc P1 `1:30.558` vs Sainz P3 `1:30.687` or Verstappen P2 `1:30.681`** at Bahrain 2022 Q):
     - Dual animated dots on the circuit map + overlaid Ghost Speed/Total-G traces.
     - Dedicated **Live Time Delta (`±0.000 s`) curve** showing exactly where time is won/lost corner-by-corner (e.g. Leclerc's `-0.140 s` Sector 2 surge).
     - Side-by-side or overlaid G-Force heat signatures comparing driving styles / car setups.
3. **Braking & Acceleration Capability Analysis Across a Season:**
   - Integrate corner-entry braking deceleration (`a_brake_g`), corner-exit acceleration (`a_exit_g`), and peak lateral load (`peak_lat_g`) into the `f1_predictor` feature pipeline and Circuit Lab.
   - Run the **Qualifying-as-Max-Capability sanity check** (checking how often drivers exceed their Qualifying braking, cornering, or acceleration upper bounds during Practice or Race sessions) and track team/driver capability ceilings across a season.
4. **Deployment Readiness:**
   - Final cross-route Visual QA pass (`1440×900`, `2560×1440`, `390×844`), static production build (`npm run build`), and deployment setup (e.g., linking cleanly from `exphys_portfolio`).

---

## 3. Quick Resume Commands

```powershell
# Start local Vite dev server (if not already running)
cd C:\repos\f1-track-predictor\web; npx vite --port 5174 --host 127.0.0.1

# Regenerate Telemetry Theatre HTML
cd C:\repos\f1-track-predictor; .\.venv\Scripts\python.exe scripts\generate_telemetry_overlay.py

# Run Python tests
cd C:\repos\f1-track-predictor; .\.venv\Scripts\pytest.exe -v
```

- **Telemetry Theatre URL:** `http://127.0.0.1:5174/leclerc_bahrain_overlay.html`
- **Main Predictor App URL:** `http://127.0.0.1:5174/`
