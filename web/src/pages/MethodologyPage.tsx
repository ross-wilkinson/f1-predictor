import { Clock, Cpu, Database, GitBranch, Layers } from 'lucide-react';

export function MethodologyPage() {
  return (
    <div className="mx-auto max-w-4xl space-y-10 px-4 py-10 sm:px-6">
      <header className="space-y-3">
        <p className="text-[11px] font-bold tracking-[0.14em] text-accent uppercase">
          Architecture &amp; Modeling Specification
        </p>
        <h1 className="text-[30px] leading-[1.12] font-bold tracking-[-0.025em] text-ink-primary sm:text-[38px]">
          Under the Hood
        </h1>
        <p className="editorial-measure text-[16px] leading-relaxed text-ink-secondary">
          Formula 1 circuits reward fundamentally different aerodynamic and mechanical qualities:
          Monaco is decided by low-speed mechanical grip and high downforce, whereas Monza rewards
          low-drag straight-line efficiency and Silverstone rewards high-speed aero balance.
        </p>
      </header>

      {/* 1. Data Architecture */}
      <section className="space-y-3 rounded-2xl border border-hairline bg-surface p-6">
        <div className="flex items-center gap-2.5 text-accent">
          <Database size={18} aria-hidden="true" />
          <h2 className="text-[18px] font-bold text-ink-primary">
            1. Hybrid Data Acquisition (FastF1 + OpenF1)
          </h2>
        </div>
        <p className="editorial-measure text-[14px] leading-relaxed text-ink-secondary">
          <strong className="text-ink-primary">FastF1</strong> serves as the primary engine,
          providing ~10 Hz interpolated car telemetry (speed, distance, throttle, brake), sector
          splits, speed traps, and exact corner distance coordinates via{' '}
          <code className="font-mono text-[12px]">session.get_circuit_info()</code>. When live
          sessions lag or unauthenticated FastF1 access is gated (2023+ without F1 credentials), the
          pipeline automatically falls back to the authentication-free{' '}
          <strong className="text-ink-primary">OpenF1 REST API</strong>, integrating{' '}
          <code className="font-mono text-[12px]">car_data</code> speed over time to reconstruct
          lap distance and slicing against cached CircuitInfo corner catalogs.
        </p>
      </section>

      {/* 2. Feature Engineering */}
      <section className="space-y-4 rounded-2xl border border-hairline bg-surface p-6">
        <div className="flex items-center gap-2.5 text-accent">
          <Layers size={18} aria-hidden="true" />
          <h2 className="text-[18px] font-bold text-ink-primary">
            2. Feature Engineering Pipeline
          </h2>
        </div>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          <div className="rounded-xl border border-hairline bg-surface-subtle p-4">
            <h3 className="text-[13px] font-bold text-ink-primary">Corner Regime Segmentation</h3>
            <p className="mt-1.5 text-[13px] leading-relaxed text-ink-secondary">
              Slices ±50m around each numbered apex and classifies corners into{' '}
              <span className="font-semibold text-regime-slow">Slow (&lt;130 km/h)</span>,{' '}
              <span className="font-semibold text-regime-medium">Medium (130–210)</span>, and{' '}
              <span className="font-semibold text-regime-fast">Fast (&gt;210 km/h)</span> using
              session-median minimum apex speeds.
            </p>
          </div>
          <div className="rounded-xl border border-hairline bg-surface-subtle p-4">
            <h3 className="text-[13px] font-bold text-ink-primary">Stint Filtering</h3>
            <p className="mt-1.5 text-[13px] leading-relaxed text-ink-secondary">
              Separates low-fuel Qualifying simulations (1–3 clean timed laps, prioritizing SOFT
              compounds) from high-fuel Race long runs (5+ consecutive low-variance laps, extracting
              median pace &amp; robust tire degradation slope).
            </p>
          </div>
          <div className="rounded-xl border border-hairline bg-surface-subtle p-4">
            <h3 className="text-[13px] font-bold text-ink-primary">Cross-Era Normalization</h3>
            <p className="mt-1.5 text-[13px] leading-relaxed text-ink-secondary">
              All times, sectors, speed traps, and corner speeds are expressed as deltas relative to
              the session median—neutralizing track evolution, weather shifts, and multi-year
              regulation changes.
            </p>
          </div>
        </div>
      </section>

      {/* 3. Modeling Strategy */}
      <section className="space-y-4 rounded-2xl border border-hairline bg-surface p-6">
        <div className="flex items-center gap-2.5 text-accent">
          <Cpu size={18} aria-hidden="true" />
          <h2 className="text-[18px] font-bold text-ink-primary">
            3. Regularized Within-Track vs. Pooled Interaction Models
          </h2>
        </div>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div className="rounded-xl border border-hairline bg-surface-subtle p-4">
            <p className="text-[11px] font-bold tracking-wider text-accent uppercase">Approach A</p>
            <h3 className="mt-1 text-[15px] font-bold text-ink-primary">
              Regularized Within-Track Models
            </h3>
            <p className="mt-1.5 text-[13px] leading-relaxed text-ink-secondary">
              Fits independent <code className="font-mono text-[12px]">RidgeCV</code> and{' '}
              <code className="font-mono text-[12px]">ElasticNetCV</code> pipelines per circuit on
              normalized deltas, isolating circuit-specific feature weights while strong L1/L2
              shrinkage prevents overfitting on ~20 drivers/year. Falls back to a global model on
              unseen tracks.
            </p>
          </div>
          <div className="rounded-xl border border-hairline bg-surface-subtle p-4">
            <p className="text-[11px] font-bold tracking-wider text-accent uppercase">Approach B</p>
            <h3 className="mt-1 text-[15px] font-bold text-ink-primary">
              Pooled Track-Interaction Model
            </h3>
            <p className="mt-1.5 text-[13px] leading-relaxed text-ink-secondary">
              Trains one unified model across all circuits with centered layout interactions (e.g.,{' '}
              <code className="font-mono text-[12px]">pct_slow_corners × slow_corner_delta</code>{' '}
              and{' '}
              <code className="font-mono text-[12px]">straight_fraction × top_speed_delta</code>),
              sharing statistical strength across the calendar while preserving track sensitivity.
            </p>
          </div>
        </div>
      </section>

      {/* 4. Race Weekend Execution Workflow */}
      <section className="space-y-4 rounded-2xl border border-hairline bg-surface p-6">
        <div className="flex items-center gap-2.5 text-accent">
          <Clock size={18} aria-hidden="true" />
          <h2 className="text-[18px] font-bold text-ink-primary">
            4. Race Weekend Execution Workflow
          </h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-[13px]">
            <thead>
              <tr className="border-b border-hairline text-[11px] font-bold tracking-wider text-ink-tertiary uppercase">
                <th className="px-3 py-2.5">Weekend Format</th>
                <th className="px-3 py-2.5">Data Availability Window</th>
                <th className="px-3 py-2.5">Execution Strategy</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline/60">
              <tr>
                <td className="px-3 py-3 font-semibold text-ink-primary">
                  Standard Weekend <span className="text-ink-tertiary">(FP1, FP2, FP3)</span>
                </td>
                <td className="px-3 py-3 text-ink-secondary">
                  30–120 min post-session (~1.5–2.5h before Qualifying after FP3; ~24h before Race)
                </td>
                <td className="px-3 py-3 text-ink-secondary">
                  Poll starting 35 min after FP3 ends; automatically fall back to FP1 + FP2 (or
                  OpenF1 REST) if FP3 ingestion lags before Q1.
                </td>
              </tr>
              <tr>
                <td className="px-3 py-3 font-semibold text-ink-primary">
                  Sprint Weekend <span className="text-ink-tertiary">(FP1, SQ, Sprint, Q, R)</span>
                </td>
                <td className="px-3 py-3 text-ink-secondary">
                  FP1 drops ~1.5–2.5h before Sprint Quali; SQ &amp; Sprint telemetry ready hours
                  before GP Quali
                </td>
                <td className="px-3 py-3 text-ink-secondary">
                  Run initial Sprint predictions off FP1; re-run GP Qualifying and Race predictions
                  incorporating FP1 + SQ + Sprint telemetry after parc fermé reopens.
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section className="flex items-center gap-2 rounded-2xl border border-hairline bg-surface-subtle p-4 text-[13px] text-ink-secondary">
        <GitBranch size={15} className="shrink-0 text-accent" aria-hidden="true" />
        <p>
          All interactive predictions, track maps, and backtest tables in this browser app are
          exported directly from the Python <code className="font-mono text-[12px]">f1_predictor</code>{' '}
          package via <code className="font-mono text-[12px]">scripts/export_web_data.py</code>.
        </p>
      </section>
    </div>
  );
}
