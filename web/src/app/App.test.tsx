import { fireEvent, render, screen, within } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { App } from './App';

describe('Within-Track F1 Predictor Web App', () => {
  it('renders Race Predictor cockpit with 12-model selector and interactive What-If sandbox', () => {
    render(<App />);
    expect(screen.getByText(/Qualifying & Race Outcome Predictor/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/Grand Prix Weekend/i)).toBeInTheDocument();

    const modelSelect = screen.getByLabelText(/Prediction Model/i) as HTMLSelectElement;
    expect(modelSelect.value).toBe('pooled_hierarchical_elasticnet');
    expect(within(modelSelect).getByRole('option', { name: 'Pooled Hierarchical EN' })).toBeInTheDocument();
    expect(within(modelSelect).getByRole('option', { name: 'Online Nested Prior' })).toBeInTheDocument();

    // Activate What-If Sandbox preset
    const monzaPreset = screen.getByRole('button', { name: /Straight-Speed Bias/i });
    fireEvent.click(monzaPreset);
    expect(screen.getByRole('button', { name: /What-If Sandbox Active/i })).toBeInTheDocument();

    // Switch to Post-Qualifying Race mode and verify Grid column & Starting Grid slider appear
    fireEvent.click(screen.getByRole('radio', { name: /Race \(Post-Quali\)/i }));
    expect(screen.getByText(/Projected vs\. Actual Race Finish \(Post-Qualifying\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Starting Grid Weight \(Q\)/i)).toBeInTheDocument();
  });

  it('supports Circuit Lab single selector, pinned Selected+Global columns, and sortable headers', () => {
    render(<App />);

    fireEvent.click(screen.getByRole('link', { name: /Circuit Lab/i }));
    expect(screen.getByText(/Circuit Lab & Corner Regime Explorer/i)).toBeInTheDocument();
    expect(screen.getByText(/Learned Within-Track Feature Weights Across Circuits/i)).toBeInTheDocument();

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

  it('renders 12-model Validation ladder, Order Effect progression, and Liam Lawson seat-swap table', () => {
    render(<App />);

    fireEvent.click(screen.getByRole('link', { name: /Validation/i }));
    expect(screen.getByText(/Model Validation & Complexity Ladder/i)).toBeInTheDocument();
    expect(screen.getByText(/Empirical Verdict/i)).toBeInTheDocument();

    // 12-model labels & 50 random permutations subtitle
    expect(screen.getAllByText(/Pooled Hierarchical EN/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/Online Nested Prior/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/50 random permutations per GP/i)).toBeInTheDocument();
    expect(screen.queryByText(/200 random permutations/i)).not.toBeInTheDocument();

    // New Within-Season Order Effect & Seat-Swap Reality Check section
    expect(screen.getByText(/Within-Season Order Effect & Driver-in-Constructor Nesting/i)).toBeInTheDocument();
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
