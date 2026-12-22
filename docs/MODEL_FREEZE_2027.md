# 2027 Blind Out-of-Sample Model Freeze (`v1.0-pre-2027`)

> **Status**: FROZEN prior to `2027` Bahrain Pre-Season Testing.
> No model hyperparameters, priors, feature definitions, or post-testing update maps may be retuned on `main` / `v1.0-pre-2027` during the `2027` Formula 1 season.

---

## 1. Frozen Reference State & Checksums

| Item | Value |
|---|---|
| **Frozen Model Commit SHA** | `ac4f495c53d1873c046f85da3e9a297dd09f9fe3` (`ac4f495`, immediately prior to freeze docs/runner/tests) |
| **Expansion-Entrant Prior Commit** | `f4a3714` (`model: add N(-1.0, 0.75^2) expansion-team prior for clean-sheet entrants`) |
| **Live Championship Promotion Commit** | `f46ea8c` (`feat: promote uncensored experience_decay + raw_lr_pct into live championship forecasts`) |
| **Freeze Tag** | `v1.0-pre-2027` |
| **Historical Data Window** | `2022–2026` (`2,345` driver-weekend rows, `115` weekends, `27` circuits) |
| **SHA-256 (`data/reference/driver_career_starts_pre_2022.json`)** | `ad0e6c6d1b10b8c0b059b318d28e182ec2ae32a84fdd5dfd8e9e5579d2aeec5e` |
| **SHA-256 (`web/src/data/f1Data.json`)** | `33c662359864162383d9357af91a4e7af99a05f9c8432b4980e380ab5179e948` |

---

## 2. Exact Frozen Model Specification

Source of truth: [dynamic_pl.py](file:///C:/repos/f1-track-predictor/src/f1_predictor/models/dynamic_pl.py), [attrition.py](file:///C:/repos/f1-track-predictor/src/f1_predictor/models/attrition.py), [export_web_data.py](file:///C:/repos/f1-track-predictor/scripts/export_web_data.py), [benchmark_experience_driver_and_raw_testing.py](file:///C:/repos/f1-track-predictor/scripts/benchmark_experience_driver_and_raw_testing.py), and [benchmark_preseason_testing.py](file:///C:/repos/f1-track-predictor/scripts/benchmark_preseason_testing.py).

### 2.1 Core State-Space Likelihood & Inference

| Parameter | Frozen Value | Notes |
|---|---|---|
| `likelihood` | `"reverse_pl"` | Exact Reverse Plackett-Luce ("Attrition") likelihood |
| `backend` | `"laplace"` | Analytical gradient L-BFGS-B MAP + sparse Hessian (`splu`) |
| `regulation_break_years` | `(2026,)` | Defined in `attrition.py` (`REGULATION_BREAK_YEARS`) |
| `sigma_beta` | `2.00` | Optional Stage-1 covariate slope prior SD |
| `n_sims` (live championship export) | `5000` | `scripts/export_web_data.py` (`_build_championship_payload(..., n_sims=5000)`) |
| `n_sims` (race-level OOF / `champ_bt`) | `1500` | `scripts/export_web_data.py` (`_compute_dynamic_rpl_oof`, `evaluate_championship_backtest`) |
| `n_sims` (benchmark artifact) | `2000` | `artifacts/exp_driver_raw_test_benchmark.json` |
| `seed` | `42` | Deterministic seed base (`seed + yr`, `seed + yr * 1000 + cp_r * 10`, etc.) |

### 2.2 Constructor State-Space Priors

| Parameter | Frozen Value | Transition / Meaning |
|---|---|---|
| `rho_in` | `0.99` | Within-season AR(1) persistence |
| `rho_off` | `0.72` | Standard off-season AR(1) persistence |
| `rho_reg` | `0.30` | Regulation-break off-season AR(1) persistence (`year in (2026,)`) |
| `sigma_c0` | `1.50` | Initial-season grid anchor SD (`year == min_year`, mean `0.0`) |
| `sigma_off` | `0.60` | Standard off-season innovation SD |
| `sigma_reg` | `1.15` | Regulation-break off-season innovation SD |
| `sigma_rw` (default) | `0.14` | Fallback within-season innovation SD when `eb_sigma_rw=False` |
| `eb_sigma_rw` | `True` (at `R0` seed) | Causal Empirical-Bayes Laplace LML selection over `DEFAULT_SIGMA_RW_GRID` |
| `DEFAULT_SIGMA_RW_GRID` | `(0.04, 0.07, 0.10, 0.13, 0.16, 0.20, 0.25, 0.32)` | Stores selected value in `effective_sigma_rw_` (reused across `R0..Final`) |
| `mu_new_entrant` | `-1.0` | Clean-sheet expansion entrant debut mean (`year > min_year`, e.g. `cadillac_2026`) |
| `sigma_new_entrant` | `0.75` | Clean-sheet expansion entrant debut SD (`year > min_year`) |

Historically selected causal `effective_sigma_rw_` values (`artifacts/exp_driver_raw_test_benchmark.json`, `experience_decay`, fit strictly on `year < test_year`):

| Test Season | Training Years | `effective_sigma_rw_` |
|---|---|---|
| `2023` | `2022` | `0.10` |
| `2024` | `2022–2023` | `0.13` |
| `2025` | `2022–2024` | `0.16` |
| `2026` | `2022–2025` | `0.16` |
| `2027` | `2022–2026` | Selected automatically at `2027` `R0` from `2022–2026` only |

### 2.3 Driver Priors & Experience-Decay Dynamic Form

| Parameter | Frozen Value | Notes |
|---|---|---|
| `sigma_d` | `0.55` | Driver debut prior SD |
| `dynamic_driver_form` | `True` | Per-season AR(1) driver latent state nodes |
| `driver_experience_mode` | `"experience_decay"` | Step-function transition variance by uncensored career starts |
| `veteran_min_starts` | `35` | `prior_career_starts` (`driver_career_starts_pre_2022.json`) + causal starts (`year < s_k`) |
| `rho_d_vet` | `0.96` | Veteran off-season AR(1) persistence (`n_prior_starts >= 35`) |
| `sigma_d_off_vet` | `0.10` | Veteran off-season innovation SD (`n_prior_starts >= 35`) |
| `rho_d_rookie` | `0.70` | Developing/rookie off-season AR(1) persistence (`n_prior_starts < 35`) |
| `sigma_d_off_rookie` | `0.35` | Developing/rookie off-season innovation SD (`n_prior_starts < 35`) |
| `rookie_prior_sd_mult` | `1.0` | Multiplier on `sigma_d_off_rookie` |
| `eb_sigma_d_off` | `False` | Disabled under `experience_decay` (fallback defaults: `rho_d_off=0.80`, `sigma_d_off=0.35`) |

### 2.4 Post-Testing (`R0+`) Causal Ridge Testing Update (`raw_lr_pct`)

- **Constructor testing observation** (`fit_causal_raw_lr_testing_prior_map` in `scripts/benchmark_experience_driver_and_raw_testing.py`):
  - Feature: unstandardized field-median-relative fuel-corrected Bahrain long-run pace
    `raw_lr_pct = -(test_long_run_pace_pct_delta - median(test_long_run_pace_pct_delta))` (higher = faster).
  - Target: centered single-season constructor latent strength `alpha_{c} - mean(alpha)` from `DynamicReversePLModel(sigma_rw=0.14, eb_sigma_rw=False)` fit independently on each prior year `yr < test_year`.
  - Estimator: zero-intercept Ridge regression with `ridge_penalty = 5.0`, slope clipped to `[0.0, 2.0]`, residual SD `tau` (`ddof=1`) clipped to `[0.35, 2.00]`.
  - Conditioning: exact Gaussian observation `alpha_{c, 1} | y_test ~ N(y_test[c], tau_test[c]^2)` on the `test_year` Round-1 constructor state node (naturally superseded by race results as `r` increases).
- **Within-team driver testing observation** (`fit_causal_driver_testing_map` in `scripts/benchmark_preseason_testing.py`):
  - Feature: teammate long-run pace difference `-(lr_i - lr_j)` (cancels car speed identically).
  - Estimator: zero-intercept Ridge regression with `ridge_penalty = 5.0`, `tau_floor = 0.35`, fit strictly on `yr < test_year`.

Historical causal testing-map parameters (`artifacts/exp_driver_raw_test_benchmark.json`):

| Test Year | `n_train` (team-years) | `raw_lr_pct` slope | `tau` (`lr_tau`) | Pearson `r` | `y_test_std` | `drv_lr_slope` (`n_pairs`) | `drv_lr_tau` |
|---|---|---|---|---|---|---|---|
| `2023` | `10` | `0.4945` | `1.0824` | `0.6055` | `0.3242` | `0.2037` (`9`) | `0.4013` |
| `2024` | `20` | `0.6478` | `0.9212` | `0.6454` | `0.3682` | `0.2140` (`18`) | `0.5654` |
| `2025` | `30` | `0.6834` | `0.9370` | `0.5972` | `0.5034` | `0.3210` (`28`) | `0.5455` |
| `2026` | `40` | `0.6141` | `0.9072` | `0.5553` | `0.9322` | `0.3526` (`38`) | `0.5841` |

---

## 3. Baseline Performance (`2023–2025` Primary & `2026` Stress Test)

### 3.1 Championship Benchmark (`artifacts/exp_driver_raw_test_benchmark.json`, `n_sims=2000`)

#### Pre-Testing All Rounds (`R0..Final`, Mean Across Checkpoints)

| Window | Estimand | Model | Pos Err Sum | Pos MAE | Spearman `rho` | Brier Champ | LogLoss Champ | Points MAE |
|---|---|---|---|---|---|---|---|---|
| `2023–2025` | WDC | `experience_decay` (frozen) | `35.9143` | `1.6066` | `0.9272` | `0.0060` | `0.0215` | `22.9410` |
| `2023–2025` | WDC | `static` (ref) | `35.7714` | `1.6003` | `0.9285` | `0.0042` | `0.0172` | `22.8977` |
| `2023–2025` | WCC | `experience_decay` (frozen) | `7.4571` | `0.7457` | `0.9138` | `0.0362` | `0.1338` | `41.1377` |
| `2023–2025` | WCC | `static` (ref) | `7.4000` | `0.7400` | `0.9148` | `0.0366` | `0.1363` | `41.1526` |
| `2026` | WDC | `experience_decay` (frozen) | `40.8696` | `1.6348` | `0.9382` | `0.0112` | `0.0394` | `22.2541` |
| `2026` | WDC | `static` (ref) | `41.1304` | `1.6452` | `0.9399` | `0.0189` | `0.0664` | `22.9665` |
| `2026` | WCC | `experience_decay` (frozen) | `5.3913` | `0.4901` | `0.9557` | `0.0053` | `0.0259` | `42.0083` |
| `2026` | WCC | `static` (ref) | `5.3913` | `0.4901` | `0.9557` | `0.0055` | `0.0267` | `41.4300` |

#### Pre-Testing `R0` vs. Post-Testing `R0+`

| Window | Estimand | Spec | Pos Err Sum | Pos MAE | Spearman `rho` | Brier Champ | LogLoss Champ | Points MAE |
|---|---|---|---|---|---|---|---|---|
| `2023–2025` | WDC | `R0` (`experience_decay`) | `70.0000` | `3.1548` | `0.7894` | `0.0139` | `0.0544` | `53.6999` |
| `2023–2025` | WDC | `R0+` (`experience_decay + raw_lr_pct`, frozen) | `62.6667` | `2.8207` | `0.8188` | `0.0141` | `0.0556` | `53.4066` |
| `2023–2025` | WDC | `R0+` (`static + z_lr`, ref) | `62.0000` | `2.7839` | `0.8229` | `0.0117` | `0.0482` | `50.9240` |
| `2023–2025` | WCC | `R0` (`experience_decay`) | `12.6667` | `1.2667` | `0.7939` | `0.0708` | `0.2175` | `106.7517` |
| `2023–2025` | WCC | `R0+` (`experience_decay + raw_lr_pct`, frozen) | `12.6667` | `1.2667` | `0.8101` | `0.0632` | `0.2007` | `101.6066` |
| `2023–2025` | WCC | `R0+` (`static + z_lr`, ref) | `12.6667` | `1.2667` | `0.8020` | `0.0649` | `0.2105` | `97.1918` |
| `2026` | WDC | `R0` (`experience_decay`) | `146.0000` | `5.8400` | `0.4657` | `0.0467` | `0.2268` | `81.0800` |
| `2026` | WDC | `R0+` (`experience_decay + raw_lr_pct`, frozen) | `66.0000` | `2.6400` | `0.8999` | `0.0518` | `0.1954` | `57.2893` |
| `2026` | WDC | `R0+` (`static + z_lr`, ref) | `74.0000` | `2.9600` | `0.8214` | `0.0559` | `0.2701` | `67.2354` |
| `2026` | WCC | `R0` (`experience_decay`) | `30.0000` | `2.7273` | `0.4818` | `0.0875` | `0.3133` | `182.9779` |
| `2026` | WCC | `R0+` (`experience_decay + raw_lr_pct`, frozen) | `10.0000` | `0.9091` | `0.8818` | `0.0923` | `0.2761` | `124.0362` |
| `2026` | WCC | `R0+` (`static + z_lr`, ref) | `16.0000` | `1.4545` | `0.8364` | `0.1041` | `0.3441` | `148.7438` |

#### Post-Testing Rolling `R0–R5` Mean

| Window | Estimand | Spec | Pos Err Sum | Pos MAE | Spearman `rho` | Brier Champ | LogLoss Champ | Points MAE |
|---|---|---|---|---|---|---|---|---|
| `2023–2025` | WDC | `experience_decay + raw_lr_pct` | `56.3333` | `2.5244` | `0.8600` | `0.0060` | `0.0283` | `42.6847` |
| `2023–2025` | WDC | `static + z_lr` | `56.3333` | `2.5231` | `0.8575` | `0.0047` | `0.0239` | `41.9806` |
| `2023–2025` | WCC | `experience_decay + raw_lr_pct` | `10.7778` | `1.0778` | `0.8505` | `0.0614` | `0.2359` | `75.2128` |
| `2023–2025` | WCC | `static + z_lr` | `10.8889` | `1.0889` | `0.8458` | `0.0624` | `0.2491` | `73.8820` |
| `2026` | WDC | `experience_decay + raw_lr_pct` | `59.3333` | `2.3733` | `0.9228` | `0.0310` | `0.0991` | `42.0571` |
| `2026` | WDC | `static + z_lr` | `63.3333` | `2.5333` | `0.9006` | `0.0446` | `0.1506` | `46.5638` |
| `2026` | WCC | `experience_decay + raw_lr_pct` | `9.0000` | `0.8182` | `0.9288` | `0.0198` | `0.0739` | `81.0012` |
| `2026` | WCC | `static + z_lr` | `9.6667` | `0.8788` | `0.9273` | `0.0237` | `0.0920` | `89.4675` |

### 3.2 Live Export Summary (`web/src/data/f1Data.json`, `n_sims=5000` for Championship)

- `championship.postTesting.method`: `experience_decay_raw_lr_pct_causal`
- `championship.backtestSummary` (`dynamic_rpl_championship`, Pre-Testing all rounds):
  - `primary_2023_2025` WDC: Pos Err Sum `35.89`, Pos MAE `1.6056`, Spearman `0.9276`, Brier Champ `0.006`, LogLoss Champ `0.0214`, Points MAE `22.9`
  - `primary_2023_2025` WCC: Pos Err Sum `7.51`, Pos MAE `0.7514`, Spearman `0.9138`, Brier Champ `0.0363`, LogLoss Champ `0.1327`, Points MAE `41.1`
  - `stress_2026` WDC: Pos Err Sum `40.09`, Pos MAE `1.6035`, Spearman `0.9446`, Brier Champ `0.0112`, LogLoss Champ `0.0398`, Points MAE `22.11`
  - `stress_2026` WCC: Pos Err Sum `5.48`, Pos MAE `0.498`, Spearman `0.9601`, Brier Champ `0.0054`, LogLoss Champ `0.0262`, Points MAE `41.59`
- `meta.recommendedModels` (single-weekend):
  - `quali`: `dynamic_rpl_linear_s1` (`2023–2025` leader: Spearman `0.7219`, Mean Pos Err `3.15`, Brier Win `0.0345`)
  - `race`: `pooled_hierarchical_elasticnet` (`2023–2025` leader: Spearman `0.6328`, Mean Pos Err `3.5431`; `2026` leader: Spearman `0.7134`, Mean Pos Err `3.2347`)
  - `race_post_quali`: `dynamic_rpl_gpboost_s1` (`2023–2025` leader `pooled_hierarchical_elasticnet`: Spearman `0.6985`, Mean Pos Err `3.0494`; `2026` leader `dual_gpboost_gamm`: Spearman `0.7321`, Mean Pos Err `3.0839`)

---

## 4. `2027` Pre-Registration & Blind Evaluation Protocol

1. **Snapshot timing (strictly pre-result)**:
   - **Pre-Season Post-Testing (`R0+`)**: run `scripts/update_2027_season.py --year 2027 --mode testing` and commit + push the resulting immutable JSON manifest `artifacts/forecasts_2027/2027_testing_<UTC_YYYYMMDDTHHMMSSZ>.json` **before** Bahrain testing concludes / before Round 1 FP1 begins.
   - **Each `2027` race weekend (`R1..RN`)**: run `scripts/update_2027_season.py --year 2027 --mode weekend` (or `--mode full`) and commit + push `artifacts/forecasts_2027/2027_<mode>_<UTC_YYYYMMDDTHHMMSSZ>.json` **before** qualifying and race start times.
2. **Provable provenance**:
   - Every manifest records `generated_at_utc` (ISO-8601 UTC), `git_sha`, `git_dirty`, `mode`, `f1_data_sha256`, `driver_starts_sha256`, `commands_executed`, and extracted `2027` `R0` / `R0+` / latest-round WDC & WCC summaries.
   - Manifests are created with exclusive write (`"x"`) mode so existing snapshots cannot be overwritten.
3. **Zero mid-season retuning rule**:
   - Hyperparameters, priors, feature transformations, and causal ridge testing updates documented in Section 2 are **locked** for the entire `2027` season on `main` / `v1.0-pre-2027`.
   - Any model experiment, bug-free redesign, or hyperparameter change during `2027` **MUST** be developed on a separately named `v2` branch/tag (e.g., `v2/...`), never overwriting `v1.0-pre-2027` predictions.
4. **Historical data protection**:
   - Cached raw JSON/FastF1 files in `data/openf1_cache/` and `data/cache/` and reference data in `data/reference/driver_career_starts_pre_2022.json` are strictly read-only for `2027` updates and must never be deleted or overwritten.
   - `scripts/update_2027_season.py` always passes the full cumulative year range (`2022..year` for testing, `2023..year` for OpenF1 weekends) so processed parquet tables retain `2022–2026` history alongside `2027`.
5. **Known `2027` ingestion prerequisites (no model changes required)**:
   - `scripts/build_preseason_testing.py` stores per-year Bahrain session keys in `OPENF1_TEST_MANIFEST`; once OpenF1 publishes `2027` testing session keys, append the `2027` entry before running `--mode testing` or `--mode full`.
   - `scripts/export_web_data.py` currently lists `eval_years=(2023, 2024, 2025)` and `stress_test_years=(2026,)`; extending export tuples to surface `2027` in `web/src/data/f1Data.json` is pure plumbing and must preserve all Section 2 model parameters verbatim.
