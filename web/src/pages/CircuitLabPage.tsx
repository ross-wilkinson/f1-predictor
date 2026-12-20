import { Activity } from 'lucide-react';
import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { CircuitFingerprintBar } from '../components/circuit/CircuitFingerprintBar';
import { TrackMapSvg } from '../components/circuit/TrackMapSvg';
import { f1Data } from '../data/loadData';
import {
  FEATURE_LABELS,
  TELEMETRY_THEATRE_TRACKS,
  formatCircuitLabel,
  type CircuitData,
  type CornerMarker,
  type CornerRegime,
} from '../types/f1';

type SortDirection = 'abs-desc' | 'desc' | 'asc';

const SORT_BADGE: Record<SortDirection, string> = {
  'abs-desc': '|w| ↓',
  desc: '+ ↓',
  asc: '− ↑',
};

function formatCircuitOptionLabel(c: CircuitData): string {
  const baseName = c.shortName === 'Spa' ? 'Spa-Francorchamps' : c.shortName;
  const cleanGp = (c.gpName ?? '')
    .replace(/\s*\([^)]*\)\s*$/, '')
    .replace(/Grand Prix$/i, 'GP')
    .trim();
  const title =
    cleanGp && !cleanGp.toLowerCase().startsWith(c.shortName.toLowerCase())
      ? `${baseName} · ${cleanGp}`
      : cleanGp || baseName;
  return `${title} (${c.corners.length}T · ${(c.trackLengthM / 1000).toFixed(2)} km)`;
}

const REGIME_BADGE: Record<CornerRegime, string> = {
  slow: 'bg-regime-slow-bg text-regime-slow',
  medium: 'bg-regime-medium-bg text-regime-medium',
  fast: 'bg-regime-fast-bg text-regime-fast',
};

type WeightView =
  | 'withinTrackQualiRidge'
  | 'withinTrackQualiElasticNet'
  | 'withinTrackRaceRidge'
  | 'withinTrackRacePostQualiRidge';

export function CircuitLabPage() {
  const [circuitKey, setCircuitKey] = useState<string>('monaco');
  const [selectedCorner, setSelectedCorner] = useState<CornerMarker | null>(null);
  const [weightView, setWeightView] = useState<WeightView>('withinTrackQualiRidge');
  const [sortCol, setSortCol] = useState<string>('monaco');
  const [sortDir, setSortDir] = useState<SortDirection>('abs-desc');

  const allCircuitKeys = useMemo(
    () =>
      Object.keys(f1Data.circuits).sort((a, b) => {
        const labelA = f1Data.circuits[a]?.shortName === 'Spa' ? 'Spa-Francorchamps' : (f1Data.circuits[a]?.shortName ?? a);
        const labelB = f1Data.circuits[b]?.shortName === 'Spa' ? 'Spa-Francorchamps' : (f1Data.circuits[b]?.shortName ?? b);
        return labelA.localeCompare(labelB);
      }),
    []
  );

  const circuit = f1Data.circuits[circuitKey] ?? f1Data.circuits[allCircuitKeys[0]];

  const activeCorner = useMemo(() => {
    if (selectedCorner && circuit.corners.some((c) => c.id === selectedCorner.id)) {
      return selectedCorner;
    }
    return circuit.corners[0] ?? null;
  }, [selectedCorner, circuit]);

  const weightRows = f1Data.weights[weightView];
  const hasSelectedWeightCol = useMemo(
    () => Boolean(weightRows.length && Object.prototype.hasOwnProperty.call(weightRows[0], circuitKey)),
    [weightRows, circuitKey]
  );

  const weightColumns = useMemo(() => {
    if (!weightRows.length) return [];
    const keys = Object.keys(weightRows[0]).filter((k) => k !== 'feature');
    const ordered: string[] = [];
    if (keys.includes(circuitKey)) ordered.push(circuitKey);
    if (keys.includes('global_fallback')) ordered.push('global_fallback');
    const rest = keys
      .filter((k) => k !== 'global_fallback' && k !== circuitKey)
      .sort((a, b) =>
        formatCircuitLabel(a, f1Data.circuits).localeCompare(
          formatCircuitLabel(b, f1Data.circuits)
        )
      );
    return [...ordered, ...rest];
  }, [weightRows, circuitKey]);

  const effectiveSortCol = useMemo(() => {
    if (weightColumns.includes(sortCol)) return sortCol;
    if (weightColumns.includes(circuitKey)) return circuitKey;
    if (weightColumns.includes('global_fallback')) return 'global_fallback';
    return weightColumns[0] ?? 'global_fallback';
  }, [weightColumns, sortCol, circuitKey]);

  const sortedWeightRows = useMemo(() => {
    if (!weightRows.length) return [];
    return [...weightRows].sort((a, b) => {
      const ra = a[effectiveSortCol];
      const rb = b[effectiveSortCol];
      const va = typeof ra === 'number' && Number.isFinite(ra) ? ra : null;
      const vb = typeof rb === 'number' && Number.isFinite(rb) ? rb : null;
      if (va === null && vb === null) return 0;
      if (va === null) return 1;
      if (vb === null) return -1;
      if (sortDir === 'abs-desc') return Math.abs(vb) - Math.abs(va);
      if (sortDir === 'desc') return vb - va;
      return va - vb;
    });
  }, [weightRows, effectiveSortCol, sortDir]);

  const handleSelectCircuit = (nextKey: string) => {
    setCircuitKey(nextKey);
    setSelectedCorner(null);
    setSortCol(nextKey);
    setSortDir('abs-desc');
  };

  const handleSortHeaderClick = (colKey: string) => {
    if (effectiveSortCol === colKey) {
      setSortDir((prev) =>
        prev === 'abs-desc' ? 'desc' : prev === 'desc' ? 'asc' : 'abs-desc'
      );
    } else {
      setSortCol(colKey);
      setSortDir('abs-desc');
    }
  };

  const maxAbsWeight = useMemo(() => {
    let m = 0.05;
    for (const row of weightRows) {
      for (const ck of weightColumns) {
        const v = row[ck];
        if (typeof v === 'number' && Math.abs(v) > m) m = Math.abs(v);
      }
    }
    return m;
  }, [weightRows, weightColumns]);

  return (
    <div className="mx-auto max-w-7xl space-y-8 px-4 py-8 sm:px-6">
      {/* Header */}
      <section className="space-y-4">
        <div className="space-y-1.5">
          <p className="text-[11px] font-bold tracking-[0.14em] text-accent uppercase">
            Bounded Entry-to-Exit Corner Corridors · Line-Independent Min Speed
          </p>
          <h1 className="text-[28px] leading-[1.12] font-bold tracking-[-0.025em] text-ink-primary sm:text-[36px]">
            Circuit Lab &amp; Corner Regime Explorer
          </h1>
          <p className="editorial-measure text-[15px] leading-relaxed text-ink-secondary">
            Every numbered turn is bounded from braking entry to acceleration exit (clamped at
            non-overlapping Voronoi midpoints between adjacent turns) so minimum corner speed is
            captured regardless of early- or late-apex racing lines, then classified into Slow
            (&lt;130 km/h), Medium (130–210 km/h), or Fast (&gt;210 km/h).
          </p>
        </div>

        {/* Single Clean Circuit Selector + Telemetry Theatre Shortcut */}
        <div className="flex flex-col gap-3 rounded-2xl border border-hairline bg-surface p-3.5 sm:flex-row sm:items-center sm:justify-between">
          <label className="flex min-w-0 flex-1 flex-col gap-1 sm:max-w-md">
            <span className="text-[11px] font-semibold tracking-wider text-ink-tertiary uppercase">
              Circuit ({allCircuitKeys.length} Tracks)
            </span>
            <select
              aria-label="Select F1 Circuit"
              value={circuitKey}
              onChange={(e) => handleSelectCircuit(e.target.value)}
              className="w-full max-w-full min-w-0 rounded-xl border border-hairline bg-surface-subtle px-3.5 py-2 text-[14px] font-semibold text-ink-primary transition-colors hover:border-accent"
            >
              {allCircuitKeys.map((k) => {
                const c = f1Data.circuits[k];
                return (
                  <option key={k} value={k}>
                    {formatCircuitOptionLabel(c)}
                  </option>
                );
              })}
            </select>
          </label>

          {TELEMETRY_THEATRE_TRACKS.has(circuit.circuitKey) ? (
            <Link
              to={`/telemetry?track=${encodeURIComponent(circuit.shortName)}`}
              className="inline-flex shrink-0 items-center justify-center gap-1.5 rounded-full border border-hairline bg-surface-subtle px-4 py-2 text-[13px] font-semibold text-ink-primary transition-colors hover:border-accent hover:text-accent"
            >
              <Activity size={14} aria-hidden="true" />
              Launch {circuit.shortName} Telemetry →
            </Link>
          ) : (
            <Link
              to="/telemetry"
              title={`Audio-telemetry replay laps are available across ${TELEMETRY_THEATRE_TRACKS.size} circuits (2022–2026)`}
              className="inline-flex shrink-0 items-center justify-center gap-1.5 rounded-full border border-hairline bg-surface-subtle px-4 py-2 text-[13px] font-semibold text-ink-secondary transition-colors hover:border-accent hover:text-accent"
            >
              <Activity size={14} aria-hidden="true" />
              Open Telemetry Theatre
              <span className="hidden text-[11px] font-normal text-ink-tertiary md:inline">
                ({TELEMETRY_THEATRE_TRACKS.size} circuits)
              </span>
              <span aria-hidden="true">→</span>
            </Link>
          )}
        </div>
      </section>

      {/* Main Split: Track Map SVG + Synchronized Speed Trace */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <section className="min-w-0 space-y-4 rounded-2xl border border-hairline bg-surface p-5 lg:col-span-6">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div className="space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-[18px] font-bold tracking-tight text-ink-primary">
                  {circuit.name}
                </h2>
                {circuit.sourceYear && circuit.sourceSessionName && (
                  <span
                    title="Circuit fingerprint & corner corridors extracted strictly from Practice telemetry (zero Qualifying leakage)"
                    className="inline-flex items-center rounded-full border border-hairline bg-surface-subtle px-2.5 py-0.5 text-[11px] font-semibold text-ink-secondary tabular-nums"
                  >
                    {circuit.sourceYear} · {circuit.sourceSessionName} · Practice-only
                  </span>
                )}
              </div>
              <p className="text-[13px] text-ink-secondary">
                {circuit.location} · Reference lap: <strong className="text-ink-primary">{circuit.fastestLapDriver}</strong>
              </p>
            </div>
            {activeCorner && (
              <div className="rounded-xl border border-hairline bg-surface-subtle px-3 py-1.5 text-right">
                <p className="text-[11px] font-bold tracking-wider text-ink-tertiary uppercase">
                  Turn {activeCorner.id} · {Math.round(activeCorner.entryDistance)}–
                  {Math.round(activeCorner.exitDistance)} <span className="normal-case">m</span> (
                  {Math.round(activeCorner.exitDistance - activeCorner.entryDistance)}
                  <span className="normal-case">m</span>)
                </p>
                <p className="text-[14px] font-bold tabular-nums text-ink-primary">
                  {activeCorner.medianApexSpeed.toFixed(1)} km/h{' '}
                  <span
                    className={`ml-1 rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ${REGIME_BADGE[activeCorner.regime]}`}
                  >
                    {activeCorner.regime}
                  </span>
                </p>
              </div>
            )}
          </div>

          <TrackMapSvg
            circuit={circuit}
            selectedCornerId={activeCorner?.id ?? null}
            onSelectCorner={(c) => c && setSelectedCorner(c)}
          />

          <CircuitFingerprintBar fingerprint={circuit.fingerprint} />
        </section>

        {/* Distance vs Speed Trace + Corner Catalog */}
        <section className="flex min-w-0 flex-col justify-between gap-4 rounded-2xl border border-hairline bg-surface p-5 lg:col-span-6">
          <div>
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
                  Lap Speed Trace &amp; Entry-to-Exit Corner Bounds
                </h2>
                <p className="text-[12px] text-ink-secondary">
                  Shaded corridor shows the data-driven entry-to-exit zone; dashed lines mark Slow
                  (130) &amp; Fast (210 km/h).
                </p>
              </div>
            </div>

            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart
                  data={circuit.speedTrace}
                  margin={{ top: 10, right: 14, left: 0, bottom: 4 }}
                >
                  <defs>
                    <linearGradient id="speedFill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#0071E3" stopOpacity={0.32} />
                      <stop offset="95%" stopColor="#0071E3" stopOpacity={0.02} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--color-hairline)" opacity={0.45} />
                  <XAxis
                    dataKey="distance"
                    type="number"
                    domain={[0, circuit.trackLengthM]}
                    tickFormatter={(v) => `${Math.round(v)}m`}
                    tick={{ fontSize: 11, fill: 'var(--color-ink-secondary)' }}
                  />
                  <YAxis
                    domain={[0, 355]}
                    unit=" km/h"
                    width={68}
                    tick={{ fontSize: 11, fill: 'var(--color-ink-secondary)' }}
                  />
                  <Tooltip
                    labelFormatter={(v) => `Distance: ${Math.round(Number(v))} m`}
                    contentStyle={{
                      backgroundColor: 'var(--color-surface)',
                      borderColor: 'var(--color-hairline)',
                      borderRadius: '12px',
                      fontSize: '12px',
                      color: 'var(--color-ink-primary)',
                    }}
                    itemStyle={{ color: 'var(--color-ink-primary)' }}
                    labelStyle={{ color: 'var(--color-ink-primary)', fontWeight: 700 }}
                  />
                  <ReferenceLine
                    y={130}
                    stroke="#E11D48"
                    strokeDasharray="4 4"
                    label={{
                      value: '130 km/h (Slow)',
                      position: 'insideTopRight',
                      fill: '#E11D48',
                      fontSize: 10,
                      fontWeight: 600,
                      stroke: 'var(--color-surface)',
                      strokeWidth: 4,
                      paintOrder: 'stroke',
                    }}
                  />
                  <ReferenceLine
                    y={210}
                    stroke="#059669"
                    strokeDasharray="4 4"
                    label={{
                      value: '210 km/h (Fast)',
                      position: 'insideTopRight',
                      fill: '#059669',
                      fontSize: 10,
                      fontWeight: 600,
                      stroke: 'var(--color-surface)',
                      strokeWidth: 4,
                      paintOrder: 'stroke',
                    }}
                  />
                  {activeCorner && (
                    <ReferenceArea
                      x1={Math.max(0, activeCorner.entryDistance)}
                      x2={Math.min(circuit.trackLengthM, activeCorner.exitDistance)}
                      fill="#0071E3"
                      fillOpacity={0.22}
                      stroke="#0071E3"
                      strokeOpacity={0.6}
                    />
                  )}
                  <Area
                    type="monotone"
                    dataKey="speed"
                    name="Speed (km/h)"
                    stroke="#0071E3"
                    strokeWidth={2}
                    fill="url(#speedFill)"
                    isAnimationActive={false}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Interactive Corner Chips */}
          <div className="space-y-2">
            <p className="text-[11px] font-bold tracking-wider text-ink-tertiary uppercase">
              Classified Corners (Click to highlight entry–exit corridor)
            </p>
            <div className="flex max-h-40 flex-wrap gap-1.5 overflow-y-auto pr-1">
              {circuit.corners.map((c) => {
                const isSelected = activeCorner?.id === c.id;
                return (
                  <button
                    key={c.id}
                    type="button"
                    onClick={() => setSelectedCorner(c)}
                    className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[12px] font-semibold tabular-nums transition-colors ${
                      isSelected
                        ? 'border-accent bg-accent/10 text-ink-primary'
                        : 'border-hairline bg-surface-subtle text-ink-secondary hover:text-ink-primary'
                    }`}
                  >
                    <span>T{c.id}</span>
                    <span className={`rounded px-1.5 py-0.2 text-[10px] font-bold ${REGIME_BADGE[c.regime]}`}>
                      {Math.round(c.medianApexSpeed)}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        </section>
      </div>

      {/* All-Circuits Fingerprint Matrix + Within-Track Learned Weights Heatmap */}
      <section className="min-w-0 rounded-2xl border border-hairline bg-surface p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div className="space-y-1">
            <h2 className="text-[18px] font-bold tracking-tight text-ink-primary">
              Learned Within-Track Feature Weights Across Circuits
            </h2>
            <p className="text-[13px] text-ink-secondary">
              Standardized coefficients learned independently per circuit ({weightColumns.length}{' '}
              columns). Negative values (blue) reduce qualifying lap-time delta or race finish rank.{' '}
              <span className="font-medium text-ink-primary">
                Click any circuit header to sort features by weight.
              </span>
              {!hasSelectedWeightCol && (
                <span className="ml-1.5 inline-block rounded-full bg-surface-subtle px-2 py-0.5 text-[11px] font-semibold text-ink-secondary">
                  {circuit.shortName} uses Global fallback
                </span>
              )}
            </p>
          </div>

          <div className="inline-flex max-w-full flex-wrap rounded-2xl border border-hairline bg-surface-subtle p-0.5 text-[12px] sm:rounded-full">
            {(
              [
                ['withinTrackQualiRidge', 'Quali Ridge'],
                ['withinTrackQualiElasticNet', 'Quali ElasticNet'],
                ['withinTrackRaceRidge', 'Race (Pre-Q)'],
                ['withinTrackRacePostQualiRidge', 'Race (Post-Q)'],
              ] as const
            ).map(([view, label]) => (
              <button
                key={view}
                type="button"
                onClick={() => setWeightView(view)}
                className={`rounded-full px-3 py-1 font-semibold transition-colors ${
                  weightView === view
                    ? 'bg-accent-fill text-white'
                    : 'text-ink-secondary hover:text-ink-primary'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="w-full max-w-full overflow-x-auto rounded-xl border border-hairline/60">
          <table className="w-full border-collapse text-left text-[13px]">
            <thead>
              <tr className="border-b border-hairline text-[11px] font-bold tracking-wider whitespace-nowrap text-ink-tertiary uppercase">
                <th className="sticky left-0 z-10 min-w-[165px] border-r border-hairline bg-surface px-3 py-2.5 sm:min-w-[185px]">
                  Feature
                </th>
                {weightColumns.map((ck) => {
                  const isSelected = ck === circuitKey;
                  const isGlobal = ck === 'global_fallback';
                  const isSorted = ck === effectiveSortCol;
                  const colLabel = isGlobal
                    ? 'Global'
                    : formatCircuitLabel(ck, f1Data.circuits);
                  return (
                    <th
                      key={ck}
                      aria-sort={
                        isSorted
                          ? sortDir === 'asc'
                            ? 'ascending'
                            : 'descending'
                          : 'none'
                      }
                      className={`p-0 text-center ${
                        isSelected
                          ? 'border-x border-accent/40 bg-accent/10 text-ink-primary'
                          : isGlobal
                            ? 'border-r-2 border-hairline bg-surface-subtle/60 text-ink-primary'
                            : ''
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => handleSortHeaderClick(ck)}
                        title={`Sort features by ${colLabel} weight`}
                        className="inline-flex w-full cursor-pointer items-center justify-center gap-1.5 px-3 py-2.5 text-[11px] font-bold tracking-wider whitespace-nowrap uppercase transition-colors hover:bg-surface-subtle/80 hover:text-ink-primary"
                      >
                        <span>{colLabel}</span>
                        {isSelected && (
                          <span className="rounded-full bg-accent-fill px-1.5 py-0.5 text-[9px] font-bold tracking-normal text-white normal-case">
                            Selected
                          </span>
                        )}
                        {isSorted && (
                          <span className="rounded bg-surface-subtle px-1 py-0.5 font-mono text-[10px] font-bold tracking-normal text-accent normal-case">
                            {SORT_BADGE[sortDir]}
                          </span>
                        )}
                      </button>
                    </th>
                  );
                })}
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline/50 tabular-nums">
              {sortedWeightRows.map((row) => (
                <tr key={row.feature}>
                  <td className="sticky left-0 z-10 min-w-[165px] border-r border-hairline bg-surface px-3 py-2 font-medium whitespace-nowrap text-ink-primary sm:min-w-[185px]">
                    {FEATURE_LABELS[row.feature] ?? row.feature}
                  </td>
                  {weightColumns.map((ck) => {
                    const isSelected = ck === circuitKey;
                    const isGlobal = ck === 'global_fallback';
                    const raw = row[ck];
                    const hasVal = typeof raw === 'number' && Number.isFinite(raw);
                    const val = hasVal ? raw : 0;
                    const intensity = hasVal
                      ? Math.min(0.42, (Math.abs(val) / maxAbsWeight) * 0.42)
                      : 0;
                    const bg = !hasVal
                      ? undefined
                      : val < -0.001
                        ? `rgba(0, 113, 227, ${intensity})`
                        : val > 0.001
                          ? `rgba(225, 29, 72, ${intensity})`
                          : undefined;
                    return (
                      <td
                        key={ck}
                        style={bg ? { backgroundColor: bg } : undefined}
                        className={`px-3 py-2 text-center font-mono text-[12px] whitespace-nowrap ${
                          hasVal ? 'font-semibold text-ink-primary' : 'text-ink-tertiary'
                        } ${
                          isSelected
                            ? `border-x border-accent/25 ${!bg ? 'bg-accent/[0.04]' : ''}`
                            : isGlobal
                              ? `border-r-2 border-hairline ${!bg ? 'bg-surface-subtle/30' : ''}`
                              : ''
                        }`}
                      >
                        {!hasVal
                          ? '—'
                          : Math.abs(val) < 0.0005
                            ? '0.000'
                            : `${val > 0 ? '+' : ''}${val.toFixed(3)}`}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
