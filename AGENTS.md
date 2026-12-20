# AGENTS.md — `f1-track-predictor` Governance

Read DOMAIN_PRIORS.md before modeling decisions. When data contradict a prior, record it there and flag it; do not silently override.

See [`docs/DOMAIN_PRIORS.md`](docs/DOMAIN_PRIORS.md).

## Core Project Rules

- **Primary Domain Authority:** [`docs/DOMAIN_PRIORS.md`](docs/DOMAIN_PRIORS.md) (Reviewed by Ross, 2026-12-16). All modeling, feature engineering, evaluation, and championship simulation decisions must align with the locked estimands, causal rules, and resolved decisions therein.
- **Strict Causal Evaluation & Zero Future Leakage:** Enforce strictly causal forward-chaining (`train_year < test_year`, plus within-season updates strictly for prior rounds $r' < r$). Guard against target/time leakage, especially 2022–2023 vs. 2024–2026 Sprint weekend session ordering and circuit-map extraction (never extract circuit profiles from held-out or Qualifying laps).
- **Data Sourcing & Caching:** Never require F1TV credentials. Use free-tier OpenF1 endpoints politely paced and cached under `data/openf1_cache/`.
- **Repository Hygiene:** Never commit `data/openf1_cache/`, `videoplayback.m4a`, `.parquet` data artifacts (unless explicitly requested), or temporary local dumps.
- **Model Routing Constraints:** Do not use Hydrogen (`flash` / `flash_lite`) for UI implementation or Visual QA.
- **Audio DSP Invariant:** Keep `F1V6Synth` v4 `2022` baseline audio DSP mathematically identical (`0` diff); year presets `2023–2026` derive from `artifacts/ferrari_2023_2026_fft_profiles.json`.
