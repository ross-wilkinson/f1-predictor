import { fireEvent, render, screen, within } from '@testing-library/react';
import { beforeEach, describe, expect, it } from 'vitest';
import { f1Data } from '../data/loadData';
import { buildRosterFromR0, parsePredictionLines } from '../lib/comparePredictions';
import { App } from './App';

describe('F1 Predictor Web App', () => {
  beforeEach(() => {
    window.location.hash = '#/';
  });

  it('defaults to latest 2026 GP, shows clean 7-col table by default, and reveals model/telemetry/sandbox Under the Hood', () => {
    render(<App />);
    expect(screen.getByText(/Qualifying & Race Predictor/i)).toBeInTheDocument();

    // Latest race (2026 R23 Abu Dhabi) is selected by default
    const weekendSelect = screen.getByLabelText(/Grand Prix Weekend/i) as HTMLSelectElement;
    expect(weekendSelect.value).toBe('2026-yas_marina_circuit');

    // Clean default state: Under the Hood drawer is collapsed (no model dropdown / sandbox / raw telemetry table on main page)
    const underHoodToggle = screen.getByRole('button', {
      name: /Under the Hood · Model, Telemetry Inputs & Sandbox/i,
    });
    expect(underHoodToggle).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByLabelText(/Prediction Model/i)).not.toBeInTheDocument();
    expect(screen.queryByLabelText(/Raw telemetry feature deltas/i)).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Straight-Speed Bias/i })).not.toBeInTheDocument();

    // Qualifying mode clean main table: 7 columns (Pred, Driver, Actual, Pole %, Q3 %, Q2 %, 68% HDI)
    const table = screen.getByRole('table');
    expect(within(table).getAllByRole('columnheader')).toHaveLength(7);
    expect(within(table).getByRole('columnheader', { name: /Pole %/i })).toBeInTheDocument();
    expect(within(table).getByRole('columnheader', { name: /Q3 %/i })).toBeInTheDocument();
    expect(within(table).getByRole('columnheader', { name: /Q2 %/i })).toBeInTheDocument();
    expect(within(table).getByRole('columnheader', { name: /68% HDI/i })).toBeInTheDocument();
    expect(within(table).queryByRole('columnheader', { name: /Win %/i })).not.toBeInTheDocument();
    expect(within(table).queryByRole('columnheader', { name: /Top-3 %/i })).not.toBeInTheDocument();
    expect(within(table).queryByRole('columnheader', { name: /Pts %/i })).not.toBeInTheDocument();
    expect(screen.getByText(/Top-3 Hits/i)).toBeInTheDocument();

    // Expand Under the Hood drawer to verify model selector, raw telemetry, evidence waterfall, and sandbox
    fireEvent.click(underHoodToggle);
    expect(underHoodToggle).toHaveAttribute('aria-expanded', 'true');

    const modelSelect = screen.getByLabelText(/Prediction Model/i) as HTMLSelectElement;
    expect(modelSelect.value).toBe('dynamic_rpl_linear_s1');
    expect(screen.getByText('Recommended')).toBeInTheDocument();
    expect(
      screen.getByText(/Probabilities & 68% HDI: Dynamic State-Space Reverse-PL/i)
    ).toBeInTheDocument();
    expect(
      within(modelSelect).getByRole('option', { name: 'Dynamic Reverse-PL (Linear S1)' })
    ).toBeInTheDocument();
    expect(
      within(modelSelect).getByRole('option', { name: 'Dynamic Reverse-PL (GPBoost S1)' })
    ).toBeInTheDocument();
    expect(
      within(modelSelect).getByRole('option', { name: 'Pooled Hierarchical EN' })
    ).toBeInTheDocument();
    expect(
      within(modelSelect).getByRole('option', { name: 'Online Nested Prior' })
    ).toBeInTheDocument();
    expect(
      within(modelSelect).getByRole('option', { name: 'Hierarchical Attrition + Covariates' })
    ).toBeInTheDocument();
    expect(
      within(modelSelect).getByRole('option', { name: 'Attrition Pure History (a.tw)' })
    ).toBeInTheDocument();

    // Auto-switch between recommended models across modes
    fireEvent.click(screen.getByRole('radio', { name: /Race \(Pre-Quali\)/i }));
    expect(modelSelect.value).toBe('pooled_hierarchical_elasticnet');
    expect(screen.getByText('Recommended')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('radio', { name: /Qualifying Grid/i }));
    expect(modelSelect.value).toBe('dynamic_rpl_linear_s1');

    // Activate What-If Sandbox preset
    const monzaPreset = screen.getByRole('button', { name: /Straight-Speed Bias/i });
    fireEvent.click(monzaPreset);
    expect(screen.getByRole('button', { name: /What-If Sandbox Active/i })).toBeInTheDocument();

    // Switch to Post-Qualifying Race mode -> auto-switches to dynamic_rpl_gpboost_s1 + Win %, Top-3 %, Pts %, 68% HDI on main table; Grid column inside Raw Telemetry table
    fireEvent.click(screen.getByRole('radio', { name: /Race \(Post-Quali\)/i }));
    expect(modelSelect.value).toBe('dynamic_rpl_gpboost_s1');
    expect(
      screen.getByText(/Projected vs\. Actual Race Finish \(Post-Qualifying\)/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/Starting Grid Weight \(Q\)/i)).toBeInTheDocument();
    expect(within(table).getAllByRole('columnheader')).toHaveLength(7);
    expect(within(table).getByRole('columnheader', { name: /Win %/i })).toBeInTheDocument();
    expect(within(table).getByRole('columnheader', { name: /Top-3 %/i })).toBeInTheDocument();
    expect(within(table).getByRole('columnheader', { name: /Pts %/i })).toBeInTheDocument();
    expect(within(table).getByRole('columnheader', { name: /68% HDI/i })).toBeInTheDocument();

    const rawTelemetryTable = within(
      screen.getByLabelText(/Raw telemetry feature deltas/i)
    ).getByRole('table');
    expect(within(rawTelemetryTable).getByRole('columnheader', { name: /^Grid$/i })).toBeInTheDocument();

    // Verify 2023-monaco +3 pen (LEC) in raw telemetry table & DNF badges in main table
    fireEvent.change(weekendSelect, { target: { value: '2023-monaco' } });
    expect(within(rawTelemetryTable).getByText(/\+3 pen/i)).toBeInTheDocument();
    expect(within(table).getAllByText('DNF').length).toBeGreaterThanOrEqual(1);

    // Switch to 2023-melbourne to verify PL pit-lane badge in raw telemetry table
    fireEvent.change(weekendSelect, { target: { value: '2023-melbourne' } });
    expect(within(rawTelemetryTable).getAllByText('PL').length).toBeGreaterThanOrEqual(1);

    // Switch to 2022-bahrain -> causal probabilities are null and show '—'; fallback badge prevents empty ranks
    fireEvent.change(weekendSelect, { target: { value: '2022-bahrain' } });
    expect(screen.getByText(/2022 Training Seed/i)).toBeInTheDocument();
    expect(within(table).getAllByText('—').length).toBeGreaterThanOrEqual(20);
    // Turn off sandbox to confirm 2022 seed fallback pill
    fireEvent.click(screen.getByRole('button', { name: /What-If Sandbox Active/i }));
    expect(screen.getByText(/2022 Seed Fallback · Pooled Hier EN/i)).toBeInTheDocument();
  });

  it('renders Championship every-round slider, clean Ranking Error KPI, collapsed drawers, and full Under the Hood details', () => {
    render(<App />);
    fireEvent.click(screen.getByRole('link', { name: /Championship/i }));

    expect(screen.getByText(/Championship Tracker/i)).toBeInTheDocument();
    expect(screen.getByText(/6 sprints · No FL/i)).toBeInTheDocument();
    expect(screen.getByText(/Ranking Error/i)).toBeInTheDocument();
    expect(screen.queryByText(/Dynamic RPL Title Brier/i)).not.toBeInTheDocument();

    // Under the Hood starts collapsed; Friends' League accordion is replaced by compact Beat the Model card
    expect(screen.queryByText(/Friends' League/i)).not.toBeInTheDocument();
    const challengeSection = screen.getByLabelText(/Beat the Model challenge/i);
    expect(within(challengeSection).getByText(/Can You Beat the Model\?/i)).toBeInTheDocument();
    expect(
      within(challengeSection).getByRole('link', { name: /Beat the Model/i })
    ).toHaveAttribute('href', '#/beat-the-model');
    const underHoodToggle = screen.getByRole('button', {
      name: /Under the Hood · Calibration, Testing Impact & Summary/i,
    });
    expect(underHoodToggle).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByText(/Primary Evaluation \(2023–2025\)/i)).not.toBeInTheDocument();
    expect(screen.queryByLabelText(/Bahrain Pre-Season Testing Impact/i)).not.toBeInTheDocument();

    const projPosHeader = screen.getByRole('columnheader', { name: /Proj\. Pos/i });
    expect(projPosHeader).toHaveAttribute('aria-sort', 'ascending');
    expect(screen.queryByRole('columnheader', { name: /Proj\. Rank/i })).not.toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: /Proj\. Pts · 50% IQR/i })).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: /^YTD$/i })).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: /^Actual$/i })).toBeInTheDocument();
    expect(screen.getByText(/Proj .+ pts · IQR \d+–\d+/i)).toBeInTheDocument();

    // Verify streamlined 7-column layout and 2026 R0 WDC ordering by expectedFinalRank
    // (RUS P4 / avg 9.64 directly above PIA P5 / avg 9.85 despite lower mean pts)
    const standingsTable = screen.getAllByRole('table')[0];
    expect(within(standingsTable).getAllByRole('columnheader')).toHaveLength(7);
    const standingsRows = within(standingsTable).getAllByRole('row').slice(1);
    const rusR0Idx = standingsRows.findIndex(
      (r) =>
        within(r).queryByText('RUS') &&
        within(r).queryByText('P4') &&
        within(r).queryByText('avg 9.64')
    );
    const piaR0Idx = standingsRows.findIndex(
      (r) =>
        within(r).queryByText('PIA') &&
        within(r).queryByText('P5') &&
        within(r).queryByText('avg 9.85')
    );
    expect(rusR0Idx).toBeGreaterThanOrEqual(0);
    expect(piaR0Idx).toBe(rusR0Idx + 1);

    const seasonGroup = screen.getByRole('radiogroup', { name: /Championship season/i });
    // Defaults to latest season (2026) and R0 Pre-Season prediction
    expect(within(seasonGroup).getByRole('radio', { name: /^2026$/i })).toHaveAttribute('aria-checked', 'true');
    expect(screen.getByText(/R0 Pre-Season · Pre-Season \(Round 0\)/i)).toBeInTheDocument();

    const initialSlider = screen.getByLabelText(/Round checkpoint scrubber/i) as HTMLInputElement;
    expect(initialSlider.value).toBe('0');
    expect(initialSlider.max).toBe('23');

    // Switch to 2023 -> FL +1 active and resets cleanly to R0
    fireEvent.click(within(seasonGroup).getByRole('radio', { name: /^2023$/i }));
    expect(screen.getByText(/6 sprints · FL \+1/i)).toBeInTheDocument();
    expect(screen.getByText(/R0 Pre-Season · Pre-Season \(Round 0\)/i)).toBeInTheDocument();

    // Switch back to 2026 -> No FL active
    fireEvent.click(within(seasonGroup).getByRole('radio', { name: /^2026$/i }));
    expect(screen.getByText(/6 sprints · No FL/i)).toBeInTheDocument();

    // Every-round slider + Prev/Next steppers + Quick-jump pills
    const slider = screen.getByLabelText(/Round checkpoint scrubber/i) as HTMLInputElement;
    expect(slider.min).toBe('0');
    expect(slider.max).toBe('23');
    fireEvent.change(slider, { target: { value: '10' } });
    expect(screen.getByText(/R10 · Belgian Grand Prix/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /Next round/i }));
    expect(screen.getByText(/R11 ·/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /Previous round/i }));
    expect(screen.getByText(/R10 · Belgian Grand Prix/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'R0' }));
    expect(screen.getByText(/R0 Pre-Season · Pre-Season \(Round 0\)/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Mid' }));
    expect(screen.getByText(/R11 ·/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Final' }));
    expect(screen.getByText(/Season Complete · 0 rounds remaining/i)).toBeInTheDocument();

    // Clickable driver/constructor trajectory panel + mode toggle
    expect(
      screen.getByText(/Round-by-Round Forecast Progression \(R0 → Final\)/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/Shaded 50% IQR \(P25–P75\) uncertainty fan/i)).toBeInTheDocument();
    expect(screen.getByRole('radio', { name: /Points & 50% IQR/i })).toHaveAttribute(
      'aria-checked',
      'true'
    );
    expect(screen.getAllByText(/50% IQR \(P25–P75\)/i).length).toBeGreaterThanOrEqual(2);
    const traceSelect = screen.getByLabelText(/Trace driver or constructor/i) as HTMLSelectElement;
    const secondOption = traceSelect.options[1]?.value;
    if (secondOption) {
      fireEvent.change(traceSelect, { target: { value: secondOption } });
      expect(traceSelect.value).toBe(secondOption);
    }
    fireEvent.click(screen.getByRole('radio', { name: /Title & Top-3 %/i }));
    expect(screen.getByText(/Sequential championship win \(%\) and top-3 \(%\)/i)).toBeInTheDocument();

    // Whole-Grid Season Evolution (R0 -> Final) card: Title Probability (%) + Projected Final Position Bump Chart
    expect(
      screen.getByText(/Whole-Grid Season Evolution \(R0 → Final\)/i)
    ).toBeInTheDocument();
    const evoModeGroup = screen.getByRole('radiogroup', { name: /Whole-grid evolution mode/i });
    expect(
      within(evoModeGroup).getByRole('radio', { name: /Title Probability \(%\)/i })
    ).toHaveAttribute('aria-checked', 'true');
    expect(screen.getByText(/title contenders \(/i)).toBeInTheDocument();

    fireEvent.click(within(evoModeGroup).getByRole('radio', { name: /Projected Final Position/i }));
    const scopeGroup = screen.getByRole('radiogroup', { name: /Whole-grid scope/i });
    expect(within(scopeGroup).getByRole('radio', { name: /Top 10/i })).toHaveAttribute('aria-checked', 'true');
    fireEvent.click(within(scopeGroup).getByRole('radio', { name: /Full Grid/i }));
    expect(screen.getByText(/Full grid drivers' projected final standing trajectories/i)).toBeInTheDocument();

    // Switch WDC -> WCC (Whole-grid scope toggle hides and shows all constructors)
    fireEvent.click(screen.getByRole('radio', { name: /Constructors \(WCC\)/i }));
    expect(
      screen.getByText(/Projected Final Constructors’ \(WCC\) Standings/i)
    ).toBeInTheDocument();
    expect(screen.queryByRole('radiogroup', { name: /Whole-grid scope/i })).not.toBeInTheDocument();
    expect(screen.getByText(/constructors' projected final standing trajectories/i)).toBeInTheDocument();

    // Expand Under the Hood drawer to inspect calibration curves, backtest summary, and executive summary
    fireEvent.click(underHoodToggle);
    expect(underHoodToggle).toHaveAttribute('aria-expanded', 'true');

    // Calibration curve toggle includes Pos Sum Err
    fireEvent.click(screen.getByRole('radio', { name: /Pos Sum Err/i }));
    expect(screen.getByText(/Position Sum Error Σ\|Δrank\| \(0 = perfect\)/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('radio', { name: /Title Log Loss/i }));
    expect(screen.getByText(/Binary Log Loss \(lower is better\)/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('radio', { name: /Final Points MAE/i }));
    expect(screen.getByText(/Final Points MAE \(lower is better\)/i)).toBeInTheDocument();

    // Backtest summary & Pos Sum Err / Pos MAE columns (4 models including Dynamic Reverse-PL)
    expect(screen.getByText(/Primary Evaluation \(2023–2025\)/i)).toBeInTheDocument();
    expect(screen.getByText(/2026 Reg-Break Stress Test/i)).toBeInTheDocument();
    expect(screen.getAllByText(/Dynamic Reverse-PL/i).length).toBeGreaterThanOrEqual(4);
    expect(screen.getAllByText(/Dynamic State-Space Reverse-PL/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByRole('columnheader', { name: /Pos Sum Err/i }).length).toBeGreaterThanOrEqual(2);
    expect(screen.getAllByRole('columnheader', { name: /Pos MAE/i }).length).toBeGreaterThanOrEqual(2);

    // Executive Summary & Key Takeaways + Pre-Season R0 Callout
    expect(
      screen.getByText(/Does Dynamic State-Space Reverse-PL Outperform Static Attrition & Naive YTD\?/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/Phase-by-Phase Breakdown/i)).toBeInTheDocument();
    expect(screen.getByText(/Pre-Season R0 Benchmark/i)).toBeInTheDocument();
    expect(screen.queryByText(/Friends' League/i)).not.toBeInTheDocument();
  });

  it('keeps 5 top-level nav tabs with Beat the Model replacing Circuit Lab, while /circuits stays routed via Inspect link', () => {
    render(<App />);

    const nav = screen.getByRole('navigation', { name: /Primary navigation/i });
    const navLinks = within(nav)
      .getAllByRole('link')
      .filter((el) => el.getAttribute('href') !== '#/' || !el.textContent?.includes('F1 Predictor'));
    expect(navLinks.map((el) => el.textContent?.trim())).toEqual([
      'Race Predictor',
      'Championship',
      'Telemetry',
      'Beat the Model',
      'Validation',
    ]);
    expect(within(nav).queryByRole('link', { name: /Circuit Lab/i })).not.toBeInTheDocument();

    // /circuits still works cleanly via Race Predictor's "Inspect" link on the track map
    fireEvent.click(screen.getByRole('link', { name: /Inspect/i }));
    expect(screen.getByText(/Circuit Lab & Corner Regime Explorer/i)).toBeInTheDocument();
    expect(screen.getByText(/Learned Feature Weights Across Circuits/i)).toBeInTheDocument();
    expect(screen.getByText(/Practice-only/i)).toBeInTheDocument();

    const circuitSelect = screen.getByLabelText(/Select F1 Circuit/i) as HTMLSelectElement;
    expect(circuitSelect.value).toBe('monaco');
    expect(screen.queryByRole('button', { name: /Monaco 19T/i })).not.toBeInTheDocument();

    const table = screen.getByRole('table');
    let headers = within(table).getAllByRole('columnheader');
    expect(headers[0]).toHaveTextContent(/Feature/i);
    expect(headers[1]).toHaveTextContent(/Monaco/i);
    expect(headers[1]).toHaveTextContent(/Selected/i);
    expect(headers[1]).toHaveTextContent(/\|w\| ↓/);
    expect(headers[2]).toHaveTextContent(/Global/i);

    fireEvent.click(within(headers[1]).getByRole('button'));
    expect(within(table).getAllByRole('columnheader')[1]).toHaveTextContent(/\+ ↓/);
    fireEvent.click(within(table).getAllByRole('columnheader')[1].querySelector('button')!);
    expect(within(table).getAllByRole('columnheader')[1]).toHaveTextContent(/− ↑/);

    fireEvent.change(circuitSelect, { target: { value: 'monza' } });
    headers = within(table).getAllByRole('columnheader');
    expect(headers[1]).toHaveTextContent(/Monza/i);
    expect(headers[1]).toHaveTextContent(/Selected/i);
    expect(headers[1]).toHaveTextContent(/\|w\| ↓/);
    expect(headers[2]).toHaveTextContent(/Global/i);
  });

  it('renders executive Validation KPIs and 3 progressive-disclosure tabs (Model Ladder, Diagnostics, Ablations)', () => {
    render(<App />);

    fireEvent.click(screen.getByRole('link', { name: /^Validation$/i }));
    expect(screen.getByText(/Model Validation & Complexity Ladder/i)).toBeInTheDocument();
    expect(screen.getByText(/Strict Causal Forward-Chaining \(train_year < test_year\)/i)).toBeInTheDocument();

    // Executive KPI strip
    const kpiSection = screen.getByLabelText(/Executive causal validation summary/i);
    expect(within(kpiSection).getByText('Qualifying')).toBeInTheDocument();
    expect(within(kpiSection).getByText('Pre-Quali Race')).toBeInTheDocument();
    expect(within(kpiSection).getByText('Post-Quali Race')).toBeInTheDocument();

    // Tab 1: Model Ladder (default — 20 models, Tiers 0–3)
    expect(screen.getByRole('tab', { name: 'Model Ladder', selected: true })).toBeInTheDocument();
    expect(screen.getByText(/20-Model Causal Ladder \(Primary 2023–2025/i)).toBeInTheDocument();
    expect(screen.getAllByText(/Dynamic Reverse-PL \(Linear S1\)/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/Dynamic Reverse-PL \(GPBoost S1\)/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/Dynamic Reverse-PL \(Pure State-Space\)/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/Dual GPBoost-SHAP → Bayesian GAMM\/Attrition/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/Bayesian Quali GAMM \(Student-t \+ Horseshoe\)/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/GPBoost Mixed-Effects GBDT/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/Tier 3 · Bayesian \/ Mixed-Effects/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/Pooled Hierarchical EN/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/Online Nested Prior/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/Attrition Pure History \(a\.tw\)/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/Hierarchical Attrition \+ Covariates/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByRole('columnheader', { name: /Win Brier/i })).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: /Top-3 Brier/i })).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: /Order Log/i })).toBeInTheDocument();

    // Scope control hidden in Qualifying, visible in Post-Quali Race
    expect(screen.queryByRole('radiogroup', { name: /Race scope/i })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('radio', { name: /Race \(Post-Quali\)/i }));
    expect(screen.getByRole('radiogroup', { name: /Race scope/i })).toBeInTheDocument();
    expect(screen.getByText(/Post-Pen Grid/i)).toBeInTheDocument();
    expect(screen.getAllByText(/Horseshoe-Spline Attrition \(Reverse-PL\)/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/GPBoost Mixed-Effects GBDT/i).length).toBeGreaterThanOrEqual(1);

    fireEvent.click(screen.getByRole('radio', { name: /Classified Finishers/i }));
    expect(screen.getAllByText(/0\.821/).length).toBeGreaterThanOrEqual(1);

    fireEvent.click(screen.getByRole('radio', { name: /2026 Reg Break/i }));
    expect(screen.getByText(/20-Model Causal Ladder \(2026 Reg Break \(23 GPs\)\)/i)).toBeInTheDocument();

    // Tab 2: Diagnostics & Learning
    fireEvent.click(screen.getByRole('tab', { name: /Diagnostics & Learning/i }));
    expect(
      screen.getByText(/Within-Season Order Effect \(Round 1 → Round 24\)/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/Out-of-Sample Predicted vs\. Actual/i)).toBeInTheDocument();
    expect(screen.getByText(/Per-Weekend Breakdown/i)).toBeInTheDocument();

    // Tab 3: Ablations & Reality Checks
    fireEvent.click(screen.getByRole('tab', { name: /Ablations & Reality Checks/i }));
    expect(
      screen.getByText(/Bayesian Uncertainty Calibration/i)
    ).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: /Dynamic 68% Cov \(Width\)/i })).toBeInTheDocument();
    expect(
      screen.getByText(/Dynamic State-Space Verification: Likelihood Proof, NUTS Equivalence & Dual Ablation/i)
    ).toBeInTheDocument();
    expect(
      screen.getByRole('heading', { name: /1\. Reverse-PL vs\. Forward-PL Order Log Score Proof/i })
    ).toBeInTheDocument();
    expect(
      screen.getByRole('heading', { name: /2\. PyMC nutpie NUTS vs\. Sparse Laplace Posterior Equivalence/i })
    ).toBeInTheDocument();
    expect(
      screen.getByRole('heading', { name: /3\. Two-Stage GPBoost → GAMM Ablation/i })
    ).toBeInTheDocument();
    expect(screen.getByText(/2026 Madring Debut/i)).toBeInTheDocument();
    expect(screen.getByText(/2026 Cadillac R1/i)).toBeInTheDocument();
    expect(screen.getByText(/Backmarkers P15\+/i)).toBeInTheDocument();
    expect(screen.getByText(/Student-t/i)).toBeInTheDocument();
    expect(screen.getByText(/GPBoost Mixed-Effects & TreeSHAP Interaction Audit/i)).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: /Top Main Effects & Linearity/i })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: /Top Pairwise Interactions/i })).toBeInTheDocument();
    expect(screen.getByText(/GPBoost vs EN:/i)).toBeInTheDocument();
    expect(
      screen.getByText(/Fixed km\/h vs\. Era-Quantile vs\. Lateral-G Corner Thresholds/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/Default Retained: fixed_kmh/i)).toBeInTheDocument();
    expect(screen.getByText(/Seat-Swap Reality Check — Liam Lawson/i)).toBeInTheDocument();
    expect(screen.getByText(/R3 Suzuka Switch/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Under the Hood/i }));
    expect(screen.getByText(/Open Telemetry Pipeline/i)).toBeInTheDocument();
  });

  it('parses driver/constructor aliases and scores Beat the Model 2026 presets accurately', () => {
    const r0 = f1Data.championship.seasons['2026'].checkpoints[0];
    const wccRoster = buildRosterFromR0(r0.wcc, 'wcc');
    const wdcRoster = buildRosterFromR0(r0.wdc, 'wdc');

    const parsedWcc = parsePredictionLines('1. rb\nAUDI\naston\ncadillac\nunknown_team', wccRoster, 'wcc');
    expect(parsedWcc.matchedEntries.map((e) => e.lineageId)).toEqual([
      'rb_faenza',
      'sauber_hinwil',
      'aston_silverstone',
      'cadillac_2026',
    ]);
    expect(parsedWcc.unmatchedLines).toHaveLength(1);
    expect(parsedWcc.unmatchedLines[0].raw).toBe('unknown_team');

    const parsedWdc = parsePredictionLines('verstappen\nVER\nP3 norris', wdcRoster, 'wdc');
    expect(parsedWdc.matchedEntries.map((e) => e.key)).toEqual(['VER', 'NOR']);
    expect(parsedWdc.duplicateLines).toHaveLength(1);
    expect(parsedWdc.unmatchedLines).toHaveLength(0);

    // Navigate to Beat the Model via top NavBar (defaults to 2026 WDC & Pre-Testing R0)
    render(<App />);
    const nav = screen.getByRole('navigation', { name: /Primary navigation/i });
    fireEvent.click(within(nav).getByRole('link', { name: /Beat the Model/i }));

    expect(screen.getByText(/HEAD-TO-HEAD CHALLENGE/i)).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: /Can You Beat the Model\?/i })).toBeInTheDocument();
    expect(screen.queryByText(/Friends' League/i)).not.toBeInTheDocument();

    const compareTargetGroup = screen.getByRole('radiogroup', {
      name: /Compare vs\. model snapshot/i,
    });
    expect(
      within(compareTargetGroup).getByRole('radio', { name: 'Pre-Testing (R0)' })
    ).toHaveAttribute('aria-checked', 'true');

    // WCC Ross (Post-Testing) -> auto-switches to Post-Testing (R0+), exact Pos Sum Err = 10, 7/11 exact hits, 3/3 Top-3 hits
    fireEvent.click(screen.getByRole('radio', { name: /Constructors \(WCC\)/i }));
    fireEvent.click(screen.getByRole('button', { name: /^Ross \(Post-Testing\)$/i }));
    expect(
      within(compareTargetGroup).getByRole('radio', { name: 'Post-Testing (R0+)' })
    ).toHaveAttribute('aria-checked', 'true');
    expect(screen.getByText(/Head-to-Head vs\./i)).toBeInTheDocument();
    expect(screen.getByText('11/11 matched')).toBeInTheDocument();
    expect(screen.getByTestId('beat-you-pos-sum-err')).toHaveTextContent('10');
    expect(screen.getByTestId('beat-model-pos-sum-err')).toHaveTextContent('10');
    expect(screen.getByTestId('beat-you-exact-hits')).toHaveTextContent('7/11');
    expect(screen.getByTestId('beat-you-top3-hits')).toHaveTextContent('3/3');
    expect(screen.getByTestId('beat-verdict-badge')).toHaveTextContent(/Dead heat/i);

    // Side-by-side table columns
    const compareTable = screen.getByRole('table', {
      name: /Side-by-side prediction comparison table/i,
    });
    expect(within(compareTable).getAllByRole('columnheader')).toHaveLength(7);

    // Switch back to Pre-Testing (R0) cleanly
    fireEvent.click(within(compareTargetGroup).getByRole('radio', { name: 'Pre-Testing (R0)' }));
    expect(screen.getByTestId('beat-model-pos-sum-err')).toHaveTextContent('30');
    expect(screen.getByTestId('beat-verdict-badge')).toHaveTextContent(/You beat the model by 20/i);

    // Clicking Ross (Pre-Testing) stays on R0 and loads Pre-Testing preset; clicking Ross (Post-Testing) switches to R0+
    fireEvent.click(screen.getByRole('button', { name: /^Ross \(Pre-Testing\)$/i }));
    expect(
      within(compareTargetGroup).getByRole('radio', { name: 'Pre-Testing (R0)' })
    ).toHaveAttribute('aria-checked', 'true');
    expect(screen.getByText('11/11 matched')).toBeInTheDocument();

    // Switching to WDC preserves separate draft; click Ross (Post-Testing) -> auto-switches to R0+, Pos Sum Err = 54, 7/22 exact hits
    fireEvent.click(screen.getByRole('radio', { name: /Drivers \(WDC\)/i }));
    fireEvent.click(screen.getByRole('button', { name: /^Ross \(Post-Testing\)$/i }));
    expect(
      within(compareTargetGroup).getByRole('radio', { name: 'Post-Testing (R0+)' })
    ).toHaveAttribute('aria-checked', 'true');
    expect(screen.getByText('22/22 matched')).toBeInTheDocument();
    expect(screen.getByTestId('beat-you-pos-sum-err')).toHaveTextContent('54');
    expect(screen.getByTestId('beat-you-exact-hits')).toHaveTextContent('7/22');

    // Copy Model R0+ Order seeds a dead-heat tie against the model
    fireEvent.click(screen.getByRole('button', { name: /Copy Model R0\+ Order/i }));
    expect(screen.getByTestId('beat-verdict-badge')).toHaveTextContent(/Dead heat/i);
  });

  it('persists Light / Dark / System theme choices on documentElement', () => {
    render(<App />);
    fireEvent.click(screen.getByRole('radio', { name: /Dark theme/i }));
    expect(document.documentElement.getAttribute('data-theme')).toBe('dark');

    fireEvent.click(screen.getByRole('radio', { name: /Light theme/i }));
    expect(document.documentElement.getAttribute('data-theme')).toBe('light');

    fireEvent.click(screen.getByRole('radio', { name: /System theme/i }));
    expect(document.documentElement.getAttribute('data-theme')).toBeNull();
  });

  it('toggles Pre-Testing (R0) vs Post-Testing (R0+) and renders Bahrain Testing Impact card', () => {
    window.location.hash = '#/championship';
    render(<App />);

    // Default prior is Pre-Testing
    const priorGroup = screen.getByRole('radiogroup', { name: /Testing prior mode/i });
    expect(within(priorGroup).getByRole('radio', { name: 'Pre-Testing' })).toHaveAttribute(
      'aria-checked',
      'true'
    );
    expect(screen.getByText(/2026 · Pre-Testing \(R0\)/i)).toBeInTheDocument();

    // Expand Under the Hood accordion to verify R0 vs R0+ impact tables
    fireEvent.click(
      screen.getByRole('button', {
        name: /Under the Hood · Calibration, Testing Impact & Summary/i,
      })
    );

    // Bahrain Pre-Season Testing Impact card & 2026 testing table rendered
    const impactSection = screen.getByLabelText(/Bahrain Pre-Season Testing Impact/i);
    expect(
      within(impactSection).getByText(/Bahrain Pre-Season Testing Impact \(R0 vs\. R0\+\)/i)
    ).toBeInTheDocument();
    expect(
      within(impactSection).getByText(/experience_decay \+ raw_lr_pct/i)
    ).toBeInTheDocument();
    expect(within(impactSection).getByText(/static \+ raw_lr_pct/i)).toBeInTheDocument();
    expect(within(impactSection).getByText(/ρ = \+0\.909/i)).toBeInTheDocument();
    expect(within(impactSection).getByText(/2026 Bahrain Testing Ranking vs\. Actual WCC/i)).toBeInTheDocument();
    expect(within(impactSection).getAllByText(/319/).length).toBeGreaterThanOrEqual(1);
    expect(within(impactSection).getByText('-15.4 km/h')).toBeInTheDocument();

    // Switch to WCC under Pre-Testing R0
    fireEvent.click(screen.getByRole('radio', { name: /Constructors \(WCC\)/i }));

    // Toggle to Post-Testing R0+ -> subtitle updates, Aston Martin -> P10, Cadillac -> P11 (both exact!)
    fireEvent.click(within(priorGroup).getByRole('radio', { name: 'Post-Testing' }));
    expect(screen.getByText(/2026 · Post-Testing \(R0\+\)/i)).toBeInTheDocument();

    const standingsTable = screen.getAllByRole('table')[0];
    const bodyRows = within(standingsTable).getAllByRole('row').slice(1);
    const cadillacRow = bodyRows.find((r) => within(r).queryByText('Cadillac'));
    const astonRow = bodyRows.find((r) => within(r).queryByText('Aston Martin'));
    expect(cadillacRow).toBeDefined();
    expect(astonRow).toBeDefined();
    expect(within(astonRow!).getByTitle(/Projected P10/i)).toBeInTheDocument();
    expect(within(cadillacRow!).getByTitle(/Projected P11/i)).toBeInTheDocument();

    // Switch back to WDC under Post-Testing R0+ -> verify VER P1, LEC P2, RUS P3, HAM P6, ANT P7 (75–223), PIA P5 (72–209), ALO P19
    fireEvent.click(screen.getByRole('radio', { name: /Drivers \(WDC\)/i }));
    const wdcTable = screen.getAllByRole('table')[0];
    const wdcRows = within(wdcTable).getAllByRole('row').slice(1);
    const verRow = wdcRows.find((r) => within(r).queryByText('VER'));
    const lecRow = wdcRows.find((r) => within(r).queryByText('LEC'));
    const rusRow = wdcRows.find((r) => within(r).queryByText('RUS'));
    const piaRow = wdcRows.find((r) => within(r).queryByText('PIA'));
    const hamRow = wdcRows.find((r) => within(r).queryByText('HAM'));
    const antRow = wdcRows.find((r) => within(r).queryByText('ANT'));
    const aloRow = wdcRows.find((r) => within(r).queryByText('ALO'));
    expect(verRow && within(verRow).getByTitle(/Projected P1/i)).toBeTruthy();
    expect(lecRow && within(lecRow).getByTitle(/Projected P2/i)).toBeTruthy();
    expect(rusRow && within(rusRow).getByTitle(/Projected P3/i)).toBeTruthy();
    expect(piaRow && within(piaRow).getByText('72–209')).toBeTruthy();
    expect(hamRow && within(hamRow).getByTitle(/Projected P6/i)).toBeTruthy();
    expect(antRow && within(antRow).getByTitle(/Projected P7/i)).toBeTruthy();
    expect(antRow && within(antRow).getByText('75–223')).toBeTruthy();
    expect(aloRow && within(aloRow).getByTitle(/Projected P19/i)).toBeTruthy();
  });
});
