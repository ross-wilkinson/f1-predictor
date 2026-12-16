import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { App } from './App';

describe('Within-Track F1 Predictor Web App', () => {
  it('renders Race Predictor cockpit with real GP weekends and interactive What-If sandbox', () => {
    render(<App />);
    expect(screen.getByText(/Qualifying & Race Outcome Predictor/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/Grand Prix Weekend/i)).toBeInTheDocument();

    // Activate What-If Sandbox preset
    const monzaPreset = screen.getByRole('button', { name: /Straight-Speed Bias/i });
    fireEvent.click(monzaPreset);
    expect(screen.getByRole('button', { name: /What-If Sandbox Active/i })).toBeInTheDocument();

    // Switch to Post-Qualifying Race mode and verify Grid column & Starting Grid slider appear
    fireEvent.click(screen.getByRole('radio', { name: /Race \(Post-Quali\)/i }));
    expect(screen.getByText(/Projected vs\. Actual Race Finish \(Post-Qualifying\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Starting Grid Weight \(Q\)/i)).toBeInTheDocument();
  });

  it('navigates across Circuit Lab and Validation (including collapsible Under the Hood drawer) cleanly', () => {
    render(<App />);

    fireEvent.click(screen.getByRole('link', { name: /Circuit Lab/i }));
    expect(screen.getByText(/Circuit Lab & Corner Regime Explorer/i)).toBeInTheDocument();
    expect(screen.getByText(/Learned Within-Track Feature Weights Across Circuits/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('link', { name: /Validation/i }));
    expect(screen.getByText(/Model Validation & Complexity Ladder/i)).toBeInTheDocument();
    expect(screen.getByText(/Empirical Verdict/i)).toBeInTheDocument();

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
