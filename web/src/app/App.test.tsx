import { fireEvent, render, screen, within } from '@testing-library/react';
import { beforeEach, describe, expect, it } from 'vitest';
import { App } from './App';

describe('Within-Track F1 Predictor Web App', () => {
  beforeEach(() => {
    window.location.hash = '#/';
  });

  it('renders Race Predictor cockpit with Attrition probs, grid penalties, DNFs, and What-If sandbox', () => {
    render(<App />);
    expect(screen.getByText(/Qualifying & Race Outcome Predictor/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/Grand Prix Weekend/i)).toBeInTheDocument();

    const modelSelect = screen.getByLabelText(/Prediction Model/i) as HTMLSelectElement;
    expect(modelSelect.value).toBe('pooled_hierarchical_elasticnet');
    expect(within(modelSelect).getByRole('option', { name: 'Pooled Hierarchical EN' })).toBeInTheDocument();
    expect(within(modelSelect).getByRole('option', { name: 'Online Nested Prior' })).toBeInTheDocument();
    expect(
      within(modelSelect).getByRole('option', { name: 'Hierarchical Attrition + Covariates' })
    ).toBeInTheDocument();
    expect(
      within(modelSelect).getByRole('option', { name: 'Attrition Pure History (a.tw)' })
    ).toBeInTheDocument();

    // Calibrated Attrition probability columns present
    const table = screen.getByRole('table');
    expect(within(table).getByRole('columnheader', { name: /Win %/i })).toBeInTheDocument();
    expect(within(table).getByRole('columnheader', { name: /Podium %/i })).toBeInTheDocument();
    expect(within(table).getByRole('columnheader', { name: /Pts %/i })).toBeInTheDocument();
    expect(within(table).getByRole('columnheader', { name: /P10–P90/i })).toBeInTheDocument();

    // Activate What-If Sandbox preset
    const monzaPreset = screen.getByRole('button', { name: /Straight-Speed Bias/i });
    fireEvent.click(monzaPreset);
    expect(screen.getByRole('button', { name: /What-If Sandbox Active/i })).toBeInTheDocument();

    // Switch to Post-Qualifying Race mode on 2023-monaco -> verify Grid column, +3 pen (LEC), and DNF badges
    fireEvent.click(screen.getByRole('radio', { name: /Race \(Post-Quali\)/i }));
    expect(screen.getByText(/Projected vs\. Actual Race Finish \(Post-Qualifying\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Starting Grid Weight \(Q\)/i)).toBeInTheDocument();
    expect(within(table).getByRole('columnheader', { name: /^Grid$/i })).toBeInTheDocument();
    expect(within(table).getByText(/\+3 pen/i)).toBeInTheDocument();
    expect(within(table).getAllByText('DNF').length).toBeGreaterThanOrEqual(1);

    // Switch to 2023-melbourne to verify PL pit-lane badge
    const weekendSelect = screen.getByLabelText(/Grand Prix Weekend/i) as HTMLSelectElement;
    fireEvent.change(weekendSelect, { target: { value: '2023-melbourne' } });
    expect(within(table).getAllByText('PL').length).toBeGreaterThanOrEqual(1);

    // Switch to 2022-bahrain -> causal probabilities are null and show '—'
    fireEvent.change(weekendSelect, { target: { value: '2022-bahrain' } });
    expect(screen.getByText(/2022 Training Seed/i)).toBeInTheDocument();
    expect(within(table).getAllByText('—').length).toBeGreaterThanOrEqual(20);
  });

  it('renders Championship WDC/WCC tracker with season rules, checkpoint scrubber, and backtest summary', () => {
    render(<App />);
    fireEvent.click(screen.getByRole('link', { name: /Championship/i }));

    expect(screen.getByText(/Championship Standings & Title Tracker/i)).toBeInTheDocument();
    // Default 2025 season has 6 Sprints & No FL bonus
    expect(screen.getByText(/Sprint rounds: 6 · No FL bonus/i)).toBeInTheDocument();

    // Switch to 2023 -> FL +1 active
    fireEvent.click(screen.getByRole('radio', { name: /^2023$/i }));
    expect(screen.getByText(/Sprint rounds: 6 · FL \+1/i)).toBeInTheDocument();

    // Switch to 2026 -> 2026 Reg Break pill displayed
    fireEvent.click(screen.getByRole('radio', { name: /2026/i }));
    expect(screen.getByText(/Sprint rounds: 6 · No FL bonus/i)).toBeInTheDocument();
    expect(screen.getAllByText(/2026 Reg Break/i).length).toBeGreaterThanOrEqual(1);

    // Scrub checkpoints: R0 Pre-Season -> R10 -> Final
    fireEvent.click(screen.getByRole('button', { name: 'R0 Pre-Season' }));
    expect(screen.getByText(/R0 Pre-Season · Pre-Season \(Round 0\)/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'R10' }));
    expect(screen.getByText(/R10 · Belgian Grand Prix/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Final' }));
    expect(screen.getByText(/Season Complete · 0 rounds remaining/i)).toBeInTheDocument();

    // Switch WDC -> WCC
    fireEvent.click(screen.getByRole('radio', { name: /Constructors \(WCC\)/i }));
    expect(screen.getByText(/Projected Final Constructors’ \(WCC\) Standings/i)).toBeInTheDocument();

    // Toggle calibration curve metric & verify backtest summary strip
    fireEvent.click(screen.getByRole('radio', { name: /Title Log Loss/i }));
    expect(screen.getByText(/Binary Log Loss \(lower is better\)/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('radio', { name: /Final Points MAE/i }));
    expect(screen.getByText(/Final Points MAE \(lower is better\)/i)).toBeInTheDocument();

    expect(screen.getByText(/Primary Evaluation \(2023–2025\)/i)).toBeInTheDocument();
    expect(screen.getByText(/2026 Reg-Break Stress Test/i)).toBeInTheDocument();
  });

  it('supports Circuit Lab single selector, Practice-only provenance pill, pinned columns, and sortable headers', () => {
    render(<App />);

    fireEvent.click(screen.getByRole('link', { name: /Circuit Lab/i }));
    expect(screen.getByText(/Circuit Lab & Corner Regime Explorer/i)).toBeInTheDocument();
    expect(screen.getByText(/Learned Within-Track Feature Weights Across Circuits/i)).toBeInTheDocument();
    expect(screen.getByText(/Practice-only/i)).toBeInTheDocument();

    // Single prominent circuit selector without redundant pebble buttons
    const circuitSelect = screen.getByLabelText(/Select F1 Circuit/i) as HTMLSelectElement;
    expect(circuitSelect.value).toBe('monaco');
    expect(screen.queryByRole('button', { name: /Monaco 19T/i })).not.toBeInTheDocument();

    // Check pinned columns: Feature (0), Selected Circuit Monaco (1), Global (2)
    const table = screen.getByRole('table');
    let headers = within(table).getAllByRole('columnheader');
    expect(headers[0]).toHaveTextContent(/Feature/i);
    expect(headers[1]).toHaveTextContent(/Monaco/i);
    expect(headers[1]).toHaveTextContent(/Selected/i);
    expect(headers[1]).toHaveTextContent(/\|w\| ↓/);
    expect(headers[2]).toHaveTextContent(/Global/i);

    // Click active header cycles |w| ↓ -> + ↓ -> − ↑ -> |w| ↓
    fireEvent.click(within(headers[1]).getByRole('button'));
    expect(within(table).getAllByRole('columnheader')[1]).toHaveTextContent(/\+ ↓/);
    fireEvent.click(within(table).getAllByRole('columnheader')[1].querySelector('button')!);
    expect(within(table).getAllByRole('columnheader')[1]).toHaveTextContent(/− ↑/);

    // Switch circuit to Monza -> Monza pinned leftmost next to Global & sorted by |w| ↓
    fireEvent.change(circuitSelect, { target: { value: 'monza' } });
    headers = within(table).getAllByRole('columnheader');
    expect(headers[1]).toHaveTextContent(/Monza/i);
    expect(headers[1]).toHaveTextContent(/Selected/i);
    expect(headers[1]).toHaveTextContent(/\|w\| ↓/);
    expect(headers[2]).toHaveTextContent(/Global/i);
  });

  it('renders 14-model Causal Forward-Chaining Validation, Split/Scope toggles, Corner-Regime A/B, and Lawson swap', () => {
    render(<App />);

    fireEvent.click(screen.getByRole('link', { name: /Validation/i }));
    expect(screen.getByText(/Model Validation & Complexity Ladder/i)).toBeInTheDocument();
    expect(screen.getByText(/Strict Causal Forward-Chaining \(train_year < test_year\)/i)).toBeInTheDocument();
    expect(screen.queryByText(/Leave-One-Year-Out/i)).not.toBeInTheDocument();
    expect(screen.getByText(/Empirical Verdict/i)).toBeInTheDocument();

    // 14-model labels, primary baseline badges & probabilistic columns
    expect(screen.getAllByText(/Pooled Hierarchical EN/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/Online Nested Prior/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/Attrition Pure History \(a\.tw\)/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/Hierarchical Attrition \+ Covariates/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/Primary · Hierarchical Prior/i)).toBeInTheDocument();
    expect(screen.getByText(/Primary · Attrition Pure History/i)).toBeInTheDocument();
    expect(screen.getByText(/50 random permutations per GP/i)).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: /Win Brier/i })).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: /Top-3 Brier/i })).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: /Order Log/i })).toBeInTheDocument();

    // Race Scope toggle hidden in Qualifying, visible in Post-Quali Race along with Post-Penalty Grid baseline
    expect(screen.queryByRole('radiogroup', { name: /Race scope/i })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('radio', { name: /Race \(Post-Quali\)/i }));
    expect(screen.getByRole('radiogroup', { name: /Race scope/i })).toBeInTheDocument();
    expect(screen.getByText(/Primary · Post-Penalty Grid/i)).toBeInTheDocument();

    // Toggle Race Scope -> Classified Finishers Only
    fireEvent.click(screen.getByRole('radio', { name: /Classified Finishers Only/i }));
    expect(screen.getAllByText(/0\.813/).length).toBeGreaterThanOrEqual(2);

    // Toggle Split -> 2026 Reg-Break Stress Test (23 GPs)
    fireEvent.click(screen.getByRole('radio', { name: /2026 Reg-Break Stress Test/i }));
    expect(screen.getByText(/Full 14-Model Causal Ladder \(2026 Stress Test \(23 GPs\)\)/i)).toBeInTheDocument();

    // Corner-Regime A/B comparison card
    expect(
      screen.getByText(/Fixed km\/h vs\. Era-Quantile vs\. Lateral-G Corner Thresholds/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/Default Retained: lateral_g/i)).toBeInTheDocument();

    // Within-Season Order Effect & Seat-Swap Reality Check section
    expect(
      screen.getByText(/Within-Season Order Effect & Driver-in-Constructor Nesting/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/Season Progression \(Round 1 → Round 24\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Seat-Swap Reality Check — Liam Lawson/i)).toBeInTheDocument();
    expect(screen.getByText(/R3 Suzuka Switch/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Under the Hood/i }));
    expect(screen.getByText(/Open Telemetry Pipeline/i)).toBeInTheDocument();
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
});
