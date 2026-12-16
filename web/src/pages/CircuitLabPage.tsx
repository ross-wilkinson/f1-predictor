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
  type CornerMarker,
  type CornerRegime,
} from '../types/f1';

const FEATURED_CIRCUITS = ['monaco', 'bahrain', 'monza', 'austria', 'silverstone'];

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

  const allCircuitKeys = useMemo(() => {
    const keys = Object.keys(f1Data.circuits);
    const featured = FEATURED_CIRCUITS.filter((k) => keys.includes(k));
    const rest = keys
      .filter((k) => !FEATURED_CIRCUITS.includes(k))
      .sort((a, b) => (f1Data.circuits[a]?.shortName ?? a).localeCompare(f1Data.circuits[b]?.shortName ?? b));
    return [...featured, ...rest];
  }, []);

  const circuit = f1Data.circuits[circuitKey] ?? f1Data.circuits[allCircuitKeys[0]];

  const activeCorner = useMemo(() => {
    if (selectedCorner && circuit.corners.some((c) => c.id === selectedCorner.id)) {
      return selectedCorner;
    }
    return circuit.corners[0] ?? null;
  }, [selectedCorner, circuit]);

  const weightRows = f1Data.weights[weightView];
  const weightColumns = useMemo(() => {
    if (!weightRows.length) return [];
    const keys = Object.keys(weightRows[0]).filter((k) => k !== 'feature');
    const featured = FEATURED_CIRCUITS.filter((k) => keys.includes(k));
    const rest = keys
      .filter((k) => k !== 'global_fallback' && !FEATURED_CIRCUITS.includes(k))
      .sort((a, b) =>
        formatCircuitLabel(a, f1Data.circuits).localeCompare(
          formatCircuitLabel(b, f1Data.circuits)
        )
      );
    const ordered = [...featured, ...rest];
    if (keys.includes('global_fallback')) ordered.push('global_fallback');
    return ordered;
  }, [weightRows]);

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

        {/* Circuit Selector: Quick Featured Pills + Full Calendar Dropdown (scales cleanly to 24+ circuits) */}
        <div className="flex flex-wrap items-center gap-2">
          {FEATURED_CIRCUITS.filter((k) => f1Data.circuits[k]).map((k) => {
            const c = f1Data.circuits[k];
            const active = k === circuitKey;
            return (
              <button
                key={k}
                type="button"
                onClick={() => {
                  setCircuitKey(k);
                  setSelectedCorner(null);
                }}
                className={`rounded-full border px-3.5 py-1.5 text-[13px] font-semibold transition-colors ${
                  active
                    ? 'border-accent bg-accent-fill text-white'
                    : 'border-hairline bg-surface text-ink-primary hover:border-accent'
                }`}
              >
                {c.shortName}
                <span className={`ml-1.5 text-[11px] ${active ? 'text-white/80' : 'text-ink-tertiary'}`}>
                  {c.corners.length}T
                </span>
              </button>
            );
          })}
          {allCircuitKeys.length > FEATURED_CIRCUITS.length && (
            <select
              aria-label="All F1 Circuits"
              value={circuitKey}
              onChange={(e) => {
                setCircuitKey(e.target.value);
                setSelectedCorner(null);
              }}
              className="max-w-full min-w-0 rounded-full border border-hairline bg-surface px-3.5 py-1.5 text-[13px] font-semibold text-ink-primary hover:border-accent"
            >
              {allCircuitKeys.map((k) => {
                const c = f1Data.circuits[k];
                return (
                  <option key={k} value={k}>
                    {c.shortName} ({c.corners.length}T · {(c.trackLengthM / 1000).toFixed(2)} km)
                  </option>
                );
              })}
            </select>
          )}
          {TELEMETRY_THEATRE_TRACKS.has(circuit.circuitKey) ? (
            <Link
              to={`/telemetry?track=${encodeURIComponent(circuit.shortName)}`}
              className="inline-flex items-center gap-1.5 rounded-full border border-hairline bg-surface-subtle px-3.5 py-1.5 text-[13px] font-semibold text-ink-primary transition-colors hover:border-accent hover:text-accent sm:ml-auto"
            >
              <Activity size={14} aria-hidden="true" />
              Launch {circuit.shortName} Telemetry →
            </Link>
          ) : (
            <Link
              to="/telemetry"
              title="Audio-telemetry replay laps are available for Bahrain, Monaco, Monza, Austria & Silverstone"
              className="inline-flex items-center gap-1.5 rounded-full border border-hairline bg-surface-subtle px-3.5 py-1.5 text-[13px] font-semibold text-ink-secondary transition-colors hover:border-accent hover:text-accent sm:ml-auto"
            >
              <Activity size={14} aria-hidden="true" />
              Open Telemetry Theatre
              <span className="hidden text-[11px] font-normal text-ink-tertiary md:inline">
                (5 core tracks)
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
            <div>
              <h2 className="text-[18px] font-bold tracking-tight text-ink-primary">
                {circuit.name}
              </h2>
              <p className="text-[13px] text-ink-secondary">
                {circuit.location} · Reference lap: <strong className="text-ink-primary">{circuit.fastestLapDriver}</strong>
              </p>
            </div>
            {activeCorner && (
              <div className="rounded-xl border border-hairline bg-surface-subtle px-3 py-1.5 text-right">
                <p className="text-[11px] font-bold tracking-wider text-ink-tertiary uppercase">
                  Turn {activeCorner.id} · {Math.round(activeCorner.entryDistance)}–
                  {Math.round(activeCorner.exitDistance)} m (
                  {Math.round(activeCorner.exitDistance - activeCorner.entryDistance)}m)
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
                    label={{ value: '130 km/h (Slow)', position: 'insideTopRight', fill: '#E11D48', fontSize: 10 }}
                  />
                  <ReferenceLine
                    y={210}
                    stroke="#059669"
                    strokeDasharray="4 4"
                    label={{ value: '210 km/h (Fast)', position: 'insideTopRight', fill: '#059669', fontSize: 10 }}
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
          <div>
            <h2 className="text-[18px] font-bold tracking-tight text-ink-primary">
              Learned Within-Track Feature Weights Across Circuits
            </h2>
            <p className="text-[13px] text-ink-secondary">
              Standardized coefficients learned independently per circuit ({weightColumns.length}{' '}
              columns; scroll horizontally to inspect all tracks). Negative values (blue) reduce
              qualifying lap-time delta or race finish rank.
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
                <th className="sticky left-0 z-10 min-w-[170px] border-r border-hairline bg-surface px-3 py-2.5">
                  Feature
                </th>
                {weightColumns.map((ck) => (
                  <th
                    key={ck}
                    className={`px-3 py-2.5 text-center ${
                      ck === 'global_fallback' ? 'border-l border-hairline bg-surface-subtle/60' : ''
                    }`}
                  >
                    {ck === 'global_fallback' ? 'Global' : formatCircuitLabel(ck, f1Data.circuits)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline/50 tabular-nums">
              {weightRows.map((row) => (
                <tr key={row.feature}>
                  <td className="sticky left-0 z-10 min-w-[170px] border-r border-hairline bg-surface px-3 py-2 font-medium whitespace-nowrap text-ink-primary">
                    {FEATURE_LABELS[row.feature] ?? row.feature}
                  </td>
                  {weightColumns.map((ck) => {
                    const raw = row[ck];
                    const hasVal = typeof raw === 'number' && Number.isFinite(raw);
                    const val = hasVal ? raw : 0;
                    const intensity = hasVal
                      ? Math.min(0.42, (Math.abs(val) / maxAbsWeight) * 0.42)
                      : 0;
                    const bg = !hasVal
                      ? 'transparent'
                      : val < -0.001
                        ? `rgba(0, 113, 227, ${intensity})`
                        : val > 0.001
                          ? `rgba(225, 29, 72, ${intensity})`
                          : 'transparent';
                    return (
                      <td
                        key={ck}
                        style={{ backgroundColor: bg }}
                        className={`px-3 py-2 text-center font-mono text-[12px] whitespace-nowrap ${
                          hasVal ? 'font-semibold text-ink-primary' : 'text-ink-tertiary'
                        } ${ck === 'global_fallback' ? 'border-l border-hairline' : ''}`}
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
