import { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts';
import { f1Data } from '../data/loadData';
import {
  MODEL_LABELS,
  MODEL_SHORT_LABELS,
  type ModelKey,
  type TargetMode,
} from '../types/f1';

const CIRCUIT_COLORS: Record<string, string> = {
  monaco: '#E11D48',
  monza: '#0071E3',
  silverstone: '#059669',
  bahrain: '#D97706',
  austria: '#7C3AED',
};

export function BacktestPage() {
  const [targetMode, setTargetMode] = useState<TargetMode>('quali');
  const [scatterModel, setScatterModel] = useState<ModelKey>('within_track_elasticnet');
  const [circuitFilter, setCircuitFilter] = useState<string>('all');

  const summaryRows =
    targetMode === 'quali'
      ? f1Data.backtest.qualiSummary
      : targetMode === 'race_post_quali'
        ? f1Data.backtest.racePostQualiSummary
        : f1Data.backtest.raceSummary;
  const perWeekendRows =
    targetMode === 'quali'
      ? f1Data.backtest.qualiPerWeekend
      : targetMode === 'race_post_quali'
        ? f1Data.backtest.racePostQualiPerWeekend
        : f1Data.backtest.racePerWeekend;

  const effectiveScatterModel: ModelKey = summaryRows.some((r) => r.model === scatterModel)
    ? scatterModel
    : (summaryRows[0]?.model ?? 'within_track_elasticnet');

  const barData = useMemo(
    () =>
      summaryRows.map((r) => ({
        model: MODEL_SHORT_LABELS[r.model] ?? r.model,
        modelKey: r.model,
        rho: Number((r.spearman_rho ?? 0).toFixed(3)),
        p1: Math.round((r.p1_hit ?? 0) * 100),
        mpe: Number((r.mean_pos_error ?? 0).toFixed(2)),
      })),
    [summaryRows]
  );

  // Out-of-fold scatter points (Predicted vs Actual Qualifying Delta or Race Position)
  const scatterPoints = useMemo(() => {
    const pts: Array<{
      x: number;
      y: number;
      driver: string;
      weekend: string;
      circuitKey: string;
    }> = [];
    for (const w of f1Data.weekends) {
      if (circuitFilter !== 'all' && w.circuitKey !== circuitFilter) continue;
      for (const d of w.drivers) {
        const predMap =
          targetMode === 'quali'
            ? d.qualiPreds
            : targetMode === 'race_post_quali'
              ? d.racePostQualiPreds
              : d.racePreds;
        const pred = predMap?.[effectiveScatterModel] ?? null;
        const actual = targetMode === 'quali' ? d.actualQualiTimeDelta : d.actualRacePos;
        const maxAbs = targetMode === 'quali' ? 4.5 : 25;
        if (
          pred !== null &&
          actual !== null &&
          Number.isFinite(pred) &&
          Number.isFinite(actual) &&
          Math.abs(actual) < maxAbs
        ) {
          pts.push({
            x: Number(pred.toFixed(3)),
            y: Number(actual.toFixed(3)),
            driver: d.driver,
            weekend: `${w.year} ${w.circuitKey.toUpperCase()}`,
            circuitKey: w.circuitKey,
          });
        }
      }
    }
    return pts;
  }, [targetMode, effectiveScatterModel, circuitFilter]);

  const filteredWeekendMetrics = useMemo(
    () =>
      perWeekendRows
        .filter(
          (r) =>
            r.model === effectiveScatterModel &&
            (circuitFilter === 'all' || r.circuit_key === circuitFilter)
        )
        .sort((a, b) => b.year - a.year || a.circuit_key.localeCompare(b.circuit_key)),
    [perWeekendRows, effectiveScatterModel, circuitFilter]
  );

  return (
    <div className="mx-auto max-w-7xl space-y-8 px-4 py-8 sm:px-6">
      {/* Header */}
      <section className="flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-1.5">
          <p className="text-[11px] font-bold tracking-[0.14em] text-accent uppercase">
            Leave-One-Year-Out Cross-Validation · {f1Data.meta.totalRows} Driver-Weekends
          </p>
          <h1 className="text-[28px] leading-[1.12] font-bold tracking-[-0.025em] text-ink-primary sm:text-[36px]">
            Model Backtest &amp; Calibration Explorer
          </h1>
          <p className="editorial-measure text-[15px] leading-relaxed text-ink-secondary">
            Every season is held out completely during training so all metrics reflect strict
            out-of-year generalization across 12 real Grands Prix (2022–2024).
          </p>
        </div>

        <div
          role="radiogroup"
          aria-label="Backtest target"
          className="grid w-full grid-cols-3 rounded-full border border-hairline bg-surface-subtle p-1 sm:inline-flex sm:w-auto"
        >
          {(
            [
              ['quali', 'Qualifying', 'Qualifying'],
              ['race', 'Race (Pre-Quali)', 'Pre-Q Race'],
              ['race_post_quali', 'Race (Post-Quali)', 'Post-Q Race'],
            ] as const
          ).map(([mode, fullLabel, mobileLabel]) => (
            <button
              key={mode}
              type="button"
              role="radio"
              aria-checked={targetMode === mode}
              aria-label={fullLabel}
              onClick={() => setTargetMode(mode)}
              className={`rounded-full px-2.5 py-1.5 text-center text-[12px] font-semibold whitespace-nowrap transition-colors sm:px-4 sm:text-[13px] ${
                targetMode === mode
                  ? 'bg-accent-fill text-white'
                  : 'text-ink-secondary hover:text-ink-primary'
              }`}
            >
              <span className="sm:hidden">{mobileLabel}</span>
              <span className="hidden sm:inline">{fullLabel}</span>
            </button>
          ))}
        </div>
      </section>

      {/* Benchmark Summary Table */}
      <section className="overflow-hidden rounded-2xl border border-hairline bg-surface">
        <div className="border-b border-hairline px-5 py-3.5">
          <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
            Aggregate LOYO Benchmark (
            {targetMode === 'quali'
              ? 'Qualifying'
              : targetMode === 'race_post_quali'
                ? 'Grand Prix Race — Post-Qualifying'
                : 'Grand Prix Race — Pre-Qualifying'}
            )
          </h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-[13px]">
            <thead>
              <tr className="border-b border-hairline bg-surface-subtle/60 text-[11px] font-bold tracking-wider text-ink-tertiary uppercase">
                <th className="px-4 py-2.5">Model</th>
                <th className="px-3 py-2.5 text-right">
                  Spearman <span className="normal-case">ρ</span>
                </th>
                <th className="px-3 py-2.5 text-right">
                  Kendall <span className="normal-case">τ</span>
                </th>
                <th className="px-3 py-2.5 text-right">
                  {targetMode === 'quali' ? 'MAE (s)' : 'MAE (pos)'}
                </th>
                <th className="px-3 py-2.5 text-right">Mean Pos Err</th>
                <th className="px-3 py-2.5 text-right">Top-3 Hit</th>
                <th className="px-3 py-2.5 text-right">Top-10 Hit</th>
                <th className="px-4 py-2.5 text-right">P1 Hit</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline/60 tabular-nums">
              {summaryRows.map((row, idx) => (
                <tr
                  key={row.model}
                  onClick={() => setScatterModel(row.model)}
                  className={`cursor-pointer transition-colors hover:bg-surface-subtle/70 ${
                    effectiveScatterModel === row.model ? 'bg-accent/6' : ''
                  }`}
                >
                  <td className="px-4 py-2.5 font-semibold text-ink-primary">
                    {MODEL_LABELS[row.model] ?? row.model}
                    {idx === 0 && (
                      <span className="ml-2 rounded-full bg-regime-fast-bg px-2 py-0.5 text-[10px] font-bold text-regime-fast">
                        Best ρ
                      </span>
                    )}
                  </td>
                  <td className="px-3 py-2.5 text-right font-bold text-ink-primary">
                    {row.spearman_rho?.toFixed(3) ?? '—'}
                  </td>
                  <td className="px-3 py-2.5 text-right text-ink-secondary">
                    {row.kendall_tau?.toFixed(3) ?? '—'}
                  </td>
                  <td className="px-3 py-2.5 text-right text-ink-secondary">
                    {row.mae?.toFixed(3) ?? '—'}
                  </td>
                  <td className="px-3 py-2.5 text-right text-ink-secondary">
                    {row.mean_pos_error?.toFixed(2) ?? '—'}
                  </td>
                  <td className="px-3 py-2.5 text-right text-ink-secondary">
                    {row.top3_hits !== null ? `${Math.round(row.top3_hits * 100)}%` : '—'}
                  </td>
                  <td className="px-3 py-2.5 text-right text-ink-secondary">
                    {row.top10_hits !== null ? `${Math.round(row.top10_hits * 100)}%` : '—'}
                  </td>
                  <td className="px-4 py-2.5 text-right font-semibold text-accent">
                    {row.p1_hit !== null ? `${Math.round(row.p1_hit * 100)}%` : '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Charts Row: Model Rank Correlation Bar + OOF Predicted vs Actual Scatter */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <section className="rounded-2xl border border-hairline bg-surface p-5 lg:col-span-5">
          <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
            Spearman Rank Correlation (ρ)
          </h2>
          <p className="mb-4 text-[12px] text-ink-secondary">
            Click a table row above to switch the scatter plot on the right.
          </p>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={barData}
                layout="vertical"
                margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="var(--color-hairline)" opacity={0.45} />
                <XAxis
                  type="number"
                  domain={[0, 0.85]}
                  tick={{ fontSize: 11, fill: 'var(--color-ink-secondary)' }}
                />
                <YAxis
                  dataKey="model"
                  type="category"
                  width={118}
                  tick={{ fontSize: 11, fill: 'var(--color-ink-primary)' }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: 'var(--color-surface)',
                    borderColor: 'var(--color-hairline)',
                    borderRadius: '12px',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="rho" name="Spearman ρ" radius={[0, 6, 6, 0]} isAnimationActive={false}>
                  {barData.map((entry) => (
                    <Cell
                      key={entry.modelKey}
                      fill={entry.modelKey === effectiveScatterModel ? '#0071E3' : '#8E8E93'}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="rounded-2xl border border-hairline bg-surface p-5 lg:col-span-7">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
                Out-of-Fold Calibration: {MODEL_LABELS[effectiveScatterModel]}
              </h2>
              <p className="text-[12px] text-ink-secondary">
                Predicted vs. actual{' '}
                {targetMode === 'quali' ? 'Qualifying delta (s)' : 'Race finish position'} across
                held-out years.
              </p>
            </div>
            <select
              aria-label="Filter circuit"
              value={circuitFilter}
              onChange={(e) => setCircuitFilter(e.target.value)}
              className="rounded-lg border border-hairline bg-surface-subtle px-2.5 py-1 text-[12px] font-semibold text-ink-primary"
            >
              <option value="all">All Circuits</option>
              {f1Data.meta.circuits.map((ck) => (
                <option key={ck} value={ck}>
                  {ck.charAt(0).toUpperCase() + ck.slice(1)}
                </option>
              ))}
            </select>
          </div>

          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 16, left: 4, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--color-hairline)" opacity={0.45} />
                <XAxis
                  type="number"
                  dataKey="x"
                  name={targetMode === 'quali' ? 'Predicted Δ (s)' : 'Predicted Score'}
                  tick={{ fontSize: 11, fill: 'var(--color-ink-secondary)' }}
                />
                <YAxis
                  type="number"
                  dataKey="y"
                  name={targetMode === 'quali' ? 'Actual Δ (s)' : 'Actual Pos'}
                  tick={{ fontSize: 11, fill: 'var(--color-ink-secondary)' }}
                />
                <ZAxis range={[36, 36]} />
                {targetMode === 'quali' && (
                  <>
                    <ReferenceLine x={0} stroke="var(--color-hairline)" />
                    <ReferenceLine y={0} stroke="var(--color-hairline)" />
                  </>
                )}
                <Tooltip
                  cursor={{ strokeDasharray: '3 3' }}
                  content={({ payload }) => {
                    if (!payload || !payload.length) return null;
                    const p = payload[0].payload as {
                      driver: string;
                      weekend: string;
                      x: number;
                      y: number;
                    };
                    return (
                      <div className="rounded-xl border border-hairline bg-surface px-3 py-2 text-[12px] shadow-md">
                        <p className="font-bold text-ink-primary">
                          {p.driver} · {p.weekend}
                        </p>
                        <p className="tabular-nums text-ink-secondary">
                          Pred: {p.x} | Actual: {p.y}
                        </p>
                      </div>
                    );
                  }}
                />
                <Scatter data={scatterPoints} isAnimationActive={false}>
                  {scatterPoints.map((pt, idx) => (
                    <Cell
                      key={idx}
                      fill={CIRCUIT_COLORS[pt.circuitKey] ?? '#0071E3'}
                      fillOpacity={0.78}
                    />
                  ))}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Per-Weekend Breakdown Table */}
      <section className="overflow-hidden rounded-2xl border border-hairline bg-surface">
        <div className="border-b border-hairline px-5 py-3.5">
          <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
            Per-Weekend Breakdown — {MODEL_LABELS[effectiveScatterModel]}
          </h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-[13px]">
            <thead>
              <tr className="border-b border-hairline bg-surface-subtle/60 text-[11px] font-bold tracking-wider text-ink-tertiary uppercase">
                <th className="px-4 py-2.5">Season</th>
                <th className="px-3 py-2.5">Circuit</th>
                <th className="px-3 py-2.5 text-right">
                  Spearman <span className="normal-case">ρ</span>
                </th>
                <th className="px-3 py-2.5 text-right">MAE</th>
                <th className="px-3 py-2.5 text-right">Mean Pos Err</th>
                <th className="px-3 py-2.5 text-right">Top-3</th>
                <th className="px-4 py-2.5 text-right">P1 Hit</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline/60 tabular-nums">
              {filteredWeekendMetrics.map((row) => (
                <tr key={`${row.year}-${row.circuit_key}`}>
                  <td className="px-4 py-2 font-semibold text-ink-primary">{row.year}</td>
                  <td className="px-3 py-2">
                    <span className="inline-flex items-center gap-2 font-medium text-ink-primary">
                      <span
                        className="h-2.5 w-2.5 rounded-full"
                        style={{ backgroundColor: CIRCUIT_COLORS[row.circuit_key] ?? '#0071E3' }}
                      />
                      {row.circuit_key.charAt(0).toUpperCase() + row.circuit_key.slice(1)}
                    </span>
                  </td>
                  <td className="px-3 py-2 text-right font-bold text-ink-primary">
                    {row.spearman_rho?.toFixed(3) ?? '—'}
                  </td>
                  <td className="px-3 py-2 text-right text-ink-secondary">
                    {row.mae?.toFixed(3) ?? '—'}
                  </td>
                  <td className="px-3 py-2 text-right text-ink-secondary">
                    {row.mean_pos_error?.toFixed(2) ?? '—'}
                  </td>
                  <td className="px-3 py-2 text-right text-ink-secondary">
                    {row.top3_hits !== null ? `${Math.round(row.top3_hits * 100)}%` : '—'}
                  </td>
                  <td className="px-4 py-2 text-right">
                    {row.p1_hit === 1 ? (
                      <span className="rounded-full bg-regime-fast-bg px-2 py-0.5 text-[11px] font-bold text-regime-fast">
                        Hit
                      </span>
                    ) : (
                      <span className="text-ink-tertiary">—</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
