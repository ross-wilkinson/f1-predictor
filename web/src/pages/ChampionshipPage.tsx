import { useMemo, useState } from 'react';
import { Award, Calendar, Layers, ShieldAlert, TrendingUp, Trophy } from 'lucide-react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { f1Data } from '../data/loadData';
import {
  getTeamColor,
  type ChampionshipMetricRow,
  type ChampionshipModelKey,
  type ChampionshipStandingsForecastRow,
} from '../types/f1';

type ChampionshipMode = 'wdc' | 'wcc';
type CurveMetricKey = 'brierChampion' | 'loglossChampion' | 'pointsMae';

const CURVE_MODEL_META: Record<
  ChampionshipModelKey,
  { label: string; shortLabel: string; color: string; dash?: string; width: number }
> = {
  attrition_hierarchical_correlated: {
    label: 'Hierarchical Correlated Attrition',
    shortLabel: 'Hier. Correlated Attrition',
    color: '#0071E3',
    width: 2.5,
  },
  attrition_pure_history_iid: {
    label: 'Pure-History i.i.d. Attrition',
    shortLabel: 'Pure-History i.i.d.',
    color: '#059669',
    width: 2,
  },
  naive_ytd_pace: {
    label: 'Naive YTD Pace',
    shortLabel: 'Naive YTD Pace',
    color: '#86868B',
    dash: '4 3',
    width: 2,
  },
};

const CURVE_MODELS: ChampionshipModelKey[] = [
  'attrition_hierarchical_correlated',
  'attrition_pure_history_iid',
  'naive_ytd_pace',
];

const CURVE_METRIC_META: Record<
  CurveMetricKey,
  { label: string; yLabel: string; decimals: number; unit?: string }
> = {
  brierChampion: {
    label: 'Title Brier',
    yLabel: 'Brier Score (lower is better)',
    decimals: 4,
  },
  loglossChampion: {
    label: 'Title Log Loss',
    yLabel: 'Binary Log Loss (lower is better)',
    decimals: 3,
  },
  pointsMae: {
    label: 'Final Points MAE',
    yLabel: 'Final Points MAE (lower is better)',
    decimals: 1,
    unit: ' pts',
  },
};

function formatPct(p: number): string {
  if (!Number.isFinite(p) || p <= 0) return '0.0%';
  if (p < 0.001) return '<0.1%';
  return `${(p * 100).toFixed(1)}%`;
}

function formatCheckpointLabel(round: number, totalRounds: number): string {
  if (round === 0) return 'R0 Pre-Season';
  if (round === totalRounds) return 'Final';
  return `R${round}`;
}

function SummaryMetricTable({
  title,
  badge,
  rows,
}: {
  title: string;
  badge: string;
  rows: ChampionshipMetricRow[];
}) {
  const ordered = useMemo(
    () =>
      [...rows].sort(
        (a, b) =>
          CURVE_MODELS.indexOf(a.model) - CURVE_MODELS.indexOf(b.model)
      ),
    [rows]
  );

  const bestBrier = Math.min(...ordered.map((r) => r.brierChampion));
  const bestLogLoss = Math.min(...ordered.map((r) => r.loglossChampion));
  const bestTop3 = Math.min(...ordered.map((r) => r.brierTop3));
  const bestRho = Math.max(...ordered.map((r) => r.spearman));
  const bestMae = Math.min(...ordered.map((r) => r.pointsMae));

  return (
    <div className="min-w-0 overflow-hidden rounded-xl border border-hairline bg-surface-subtle/40">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline bg-surface-subtle px-4 py-2.5">
        <h3 className="text-[13px] font-bold tracking-tight text-ink-primary">{title}</h3>
        <span className="rounded-full border border-hairline bg-surface px-2 py-0.5 text-[10.5px] font-semibold text-ink-secondary">
          {badge}
        </span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left text-[12px] tabular-nums">
          <thead>
            <tr className="border-b border-hairline text-[10px] font-semibold tracking-wider whitespace-nowrap text-ink-tertiary uppercase">
              <th className="px-3 py-2">Model</th>
              <th className="px-2 py-2 text-right">Title Brier</th>
              <th className="px-2 py-2 text-right">Title LogLoss</th>
              <th className="px-2 py-2 text-right">Top-3 Brier</th>
              <th className="px-2 py-2 text-right normal-case">ρ</th>
              <th className="px-3 py-2 text-right">Pts MAE</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-hairline/60 whitespace-nowrap">
            {ordered.map((r) => {
              const meta = CURVE_MODEL_META[r.model];
              return (
                <tr key={r.model} className="hover:bg-surface/70">
                  <td className="px-3 py-2 font-semibold text-ink-primary">
                    <span className="inline-flex items-center gap-1.5">
                      <span
                        className="h-2 w-2 shrink-0 rounded-full"
                        style={{ backgroundColor: meta?.color ?? '#86868B' }}
                        aria-hidden="true"
                      />
                      <span>{meta?.shortLabel ?? r.label}</span>
                    </span>
                  </td>
                  <td
                    className={`px-2 py-2 text-right ${
                      Math.abs(r.brierChampion - bestBrier) < 1e-6
                        ? 'font-bold text-ink-primary'
                        : 'text-ink-secondary'
                    }`}
                  >
                    {r.brierChampion.toFixed(4)}
                  </td>
                  <td
                    className={`px-2 py-2 text-right ${
                      Math.abs(r.loglossChampion - bestLogLoss) < 1e-6
                        ? 'font-bold text-ink-primary'
                        : 'text-ink-secondary'
                    }`}
                  >
                    {r.loglossChampion.toFixed(4)}
                  </td>
                  <td
                    className={`px-2 py-2 text-right ${
                      Math.abs(r.brierTop3 - bestTop3) < 1e-6
                        ? 'font-bold text-ink-primary'
                        : 'text-ink-secondary'
                    }`}
                  >
                    {r.brierTop3.toFixed(4)}
                  </td>
                  <td
                    className={`px-2 py-2 text-right ${
                      Math.abs(r.spearman - bestRho) < 1e-6
                        ? 'font-bold text-ink-primary'
                        : 'text-ink-secondary'
                    }`}
                  >
                    {r.spearman.toFixed(3)}
                  </td>
                  <td
                    className={`px-3 py-2 text-right ${
                      Math.abs(r.pointsMae - bestMae) < 1e-6
                        ? 'font-bold text-ink-primary'
                        : 'text-ink-secondary'
                    }`}
                  >
                    {r.pointsMae.toFixed(1)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function ChampionshipPage() {
  const seasonsMap = f1Data.championship.seasons;
  const availableYears = useMemo(
    () =>
      Object.keys(seasonsMap)
        .map(Number)
        .sort((a, b) => a - b),
    [seasonsMap]
  );

  const [selectedYear, setSelectedYear] = useState<number>(() =>
    availableYears.includes(2025) ? 2025 : availableYears[availableYears.length - 1]
  );
  const [mode, setMode] = useState<ChampionshipMode>('wdc');
  const [selectedRound, setSelectedRound] = useState<number>(5);
  const [curveMetric, setCurveMetric] = useState<CurveMetricKey>('brierChampion');

  const season = seasonsMap[String(selectedYear)] ?? seasonsMap[String(availableYears[0])];
  const checkpoints = season.checkpoints;

  const activeCheckpointIndex = useMemo(() => {
    const exactIdx = checkpoints.findIndex((c) => c.round === selectedRound);
    if (exactIdx >= 0) return exactIdx;
    // Closest checkpoint when switching across seasons with different totalRounds (22 vs 23 vs 24)
    if (selectedRound >= season.totalRounds) return checkpoints.length - 1;
    let bestIdx = 0;
    let bestDiff = Infinity;
    checkpoints.forEach((c, idx) => {
      const diff = Math.abs(c.round - selectedRound);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestIdx = idx;
      }
    });
    return bestIdx;
  }, [checkpoints, selectedRound, season.totalRounds]);

  const activeCheckpoint = checkpoints[activeCheckpointIndex] ?? checkpoints[0];
  const remainingRounds = Math.max(0, season.totalRounds - activeCheckpoint.round);
  const isFinal = activeCheckpoint.round >= season.totalRounds;

  const standingsRows: ChampionshipStandingsForecastRow[] = useMemo(() => {
    const raw = mode === 'wdc' ? activeCheckpoint.wdc : activeCheckpoint.wcc;
    return [...raw].sort(
      (a, b) =>
        a.expectedFinalRank - b.expectedFinalRank ||
        b.expectedFinalPoints - a.expectedFinalPoints ||
        a.actualFinalRank - b.actualFinalRank
    );
  }, [activeCheckpoint, mode]);

  const pointsScaleMax = useMemo(() => {
    const maxVal = standingsRows.reduce(
      (acc, r) => Math.max(acc, r.pointsP90, r.actualFinalPoints, r.expectedFinalPoints),
      100
    );
    return Math.ceil(maxVal / 50) * 50;
  }, [standingsRows]);

  const topContender = standingsRows[0];
  const actualChampion = useMemo(
    () => [...standingsRows].sort((a, b) => a.actualFinalRank - b.actualFinalRank)[0],
    [standingsRows]
  );

  // Round-by-round calibration curve data for active season & mode
  const curveRows = useMemo(() => {
    const list = f1Data.championship.checkpointCurves[String(selectedYear)]?.[mode] ?? [];
    const byRound = new Map<number, Record<string, number>>();
    for (const pt of list) {
      let entry = byRound.get(pt.round);
      if (!entry) {
        entry = { round: pt.round, nRemainingRounds: pt.nRemainingRounds };
        byRound.set(pt.round, entry);
      }
      entry[pt.model] = pt[curveMetric];
    }
    return Array.from(byRound.values()).sort((a, b) => a.round - b.round);
  }, [selectedYear, mode, curveMetric]);

  const activeRoundCurveSnapshot = useMemo(() => {
    const list = f1Data.championship.checkpointCurves[String(selectedYear)]?.[mode] ?? [];
    const targetRound = isFinal ? season.totalRounds - 1 : activeCheckpoint.round;
    const rows = list.filter((p) => p.round === targetRound);
    const hier = rows.find((r) => r.model === 'attrition_hierarchical_correlated');
    const naive = rows.find((r) => r.model === 'naive_ytd_pace');
    return { targetRound, hier, naive };
  }, [selectedYear, mode, activeCheckpoint.round, isFinal, season.totalRounds]);

  const calibrationTicks = useMemo(() => {
    const lastRound = Math.max(0, season.totalRounds - 1);
    return [0, 5, 10, 15, 20, lastRound].filter(
      (v, idx, arr) => v <= lastRound && arr.indexOf(v) === idx
    );
  }, [season.totalRounds]);

  const summaryData = f1Data.championship.backtestSummary;
  const metricMeta = CURVE_METRIC_META[curveMetric];

  const contenderName = (r: ChampionshipStandingsForecastRow | undefined) => {
    if (!r) return '—';
    return mode === 'wdc' ? (r.driver ?? r.team) : r.team;
  };

  return (
    <div className="mx-auto max-w-7xl space-y-8 px-4 py-8 sm:px-6">
      {/* Header & Hero */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center gap-2">
              <p className="text-[11px] font-bold tracking-[0.14em] text-accent uppercase">
                Estimands 4 &amp; 5 · Sequential WDC &amp; WCC Monte Carlo
              </p>
              {selectedYear === 2026 && (
                <span className="inline-flex items-center gap-1 rounded-full bg-regime-medium-bg px-2.5 py-0.5 text-[11px] font-bold text-regime-medium">
                  <ShieldAlert size={12} aria-hidden="true" />
                  2026 Reg Break
                </span>
              )}
            </div>
            <h1 className="text-[28px] leading-[1.12] font-bold tracking-[-0.025em] text-ink-primary sm:text-[36px]">
              Championship Standings &amp; Title Tracker
            </h1>
            <p className="editorial-measure text-[15px] leading-relaxed text-ink-secondary">
              Causal round-by-round Monte Carlo season simulations combining realized YTD points
              with Time-Weighted Reverse Plackett–Luce (a.tw) correlated team dynamics and exact
              historical FIA scoring rules.
            </p>
          </div>

          {/* Drivers (WDC) / Constructors (WCC) Segmented Toggle */}
          <div
            role="radiogroup"
            aria-label="Championship mode"
            className="grid w-full grid-cols-2 rounded-full border border-hairline bg-surface-subtle p-1 sm:inline-flex sm:w-auto"
          >
            {(
              [
                ['wdc', 'Drivers (WDC)'],
                ['wcc', 'Constructors (WCC)'],
              ] as const
            ).map(([mKey, label]) => (
              <button
                key={mKey}
                type="button"
                role="radio"
                aria-checked={mode === mKey}
                onClick={() => setMode(mKey)}
                className={`rounded-full px-3.5 py-1.5 text-center text-[13px] font-semibold whitespace-nowrap transition-colors ${
                  mode === mKey
                    ? 'bg-accent-fill text-white shadow-xs'
                    : 'text-ink-secondary hover:text-ink-primary'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {/* Control Bar: Season Selector, Era Rule Metadata & Checkpoint Scrubber */}
        <div className="space-y-4 rounded-2xl border border-hairline bg-surface p-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-[11px] font-semibold tracking-wider text-ink-tertiary uppercase">
                Season
              </span>
              <div
                role="radiogroup"
                aria-label="Championship season"
                className="inline-flex flex-wrap items-center gap-1 rounded-2xl border border-hairline bg-surface-subtle p-1 sm:rounded-full"
              >
                {availableYears.map((yr) => {
                  const active = yr === selectedYear;
                  return (
                    <button
                      key={yr}
                      type="button"
                      role="radio"
                      aria-checked={active}
                      onClick={() => setSelectedYear(yr)}
                      className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-[12.5px] font-semibold tabular-nums transition-colors ${
                        active
                          ? 'bg-accent-fill text-white shadow-xs'
                          : 'text-ink-secondary hover:text-ink-primary'
                      }`}
                    >
                      <span>{yr}</span>
                      {yr === 2026 && (
                        <span
                          className={`rounded-full px-1.5 py-0.2 text-[9.5px] font-bold ${
                            active
                              ? 'bg-white/20 text-white'
                              : 'bg-regime-medium-bg text-regime-medium'
                          }`}
                        >
                          Reg Break
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2 text-[12px] text-ink-secondary tabular-nums">
              <span className="inline-flex items-center gap-1.5 rounded-full border border-hairline bg-surface-subtle px-3 py-1 font-medium">
                <Calendar size={13} aria-hidden="true" />
                Sprint rounds: {season.sprintRounds.length} ·{' '}
                {season.hasFastestLapPoint ? 'FL +1' : 'No FL bonus'}
              </span>
              <span className="inline-flex items-center gap-1.5 rounded-full border border-hairline bg-surface-subtle px-3 py-1 font-medium">
                {season.totalRounds} GPs · {standingsRows.length}{' '}
                {mode === 'wdc' ? 'Drivers' : 'Constructors'}
              </span>
            </div>
          </div>

          {/* Interactive Round Checkpoint Scrubber */}
          <div className="space-y-2.5 border-t border-hairline/70 pt-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-[11px] font-semibold tracking-wider text-ink-tertiary uppercase">
                  Checkpoint
                </span>
                <span className="text-[14px] font-bold text-ink-primary">
                  {formatCheckpointLabel(activeCheckpoint.round, season.totalRounds)} ·{' '}
                  {activeCheckpoint.afterEvent}
                </span>
              </div>
              <span className="text-[12px] font-medium text-ink-secondary tabular-nums">
                {isFinal
                  ? 'Season Complete · 0 rounds remaining'
                  : `${remainingRounds} ${remainingRounds === 1 ? 'round' : 'rounds'} remaining`}
              </span>
            </div>

            <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center">
              <div className="flex flex-wrap items-center gap-1.5">
                {checkpoints.map((cp, idx) => {
                  const isActive = idx === activeCheckpointIndex;
                  const cpLabel = formatCheckpointLabel(cp.round, season.totalRounds);
                  return (
                    <button
                      key={cp.round}
                      type="button"
                      onClick={() => setSelectedRound(cp.round)}
                      aria-pressed={isActive}
                      className={`rounded-full border px-2.5 py-1 text-[11.5px] font-semibold tabular-nums transition-colors ${
                        isActive
                          ? 'border-accent bg-accent-fill text-white'
                          : 'border-hairline bg-surface-subtle text-ink-secondary hover:text-ink-primary'
                      }`}
                    >
                      {cpLabel}
                    </button>
                  );
                })}
              </div>

              <label className="flex min-w-0 flex-1 items-center gap-2 sm:pl-2">
                <span className="sr-only">Round checkpoint scrubber</span>
                <input
                  type="range"
                  aria-label="Round checkpoint scrubber"
                  min={0}
                  max={checkpoints.length - 1}
                  step={1}
                  value={activeCheckpointIndex}
                  onChange={(e) => {
                    const nextCp = checkpoints[Number(e.target.value)];
                    if (nextCp) setSelectedRound(nextCp.round);
                  }}
                  className="h-1.5 w-full cursor-pointer"
                />
              </label>
            </div>
          </div>
        </div>
      </section>

      {/* KPI Strip */}
      <section aria-label="Championship checkpoint summary" className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <div className="rounded-2xl border border-hairline bg-surface p-4">
          <div className="flex items-center justify-between text-[12px] font-medium text-ink-secondary">
            <span>Projected {mode === 'wdc' ? 'WDC' : 'WCC'} Favorite</span>
            <Trophy size={15} className="text-accent" aria-hidden="true" />
          </div>
          <div className="mt-2 flex flex-wrap items-baseline gap-2 tabular-nums">
            <span className="text-[22px] font-bold tracking-tight text-ink-primary">
              {contenderName(topContender)}
            </span>
            {topContender && (
              <span className="rounded-full bg-accent/10 px-2 py-0.5 text-[11.5px] font-bold text-accent">
                {formatPct(topContender.pChampion)} Title
              </span>
            )}
          </div>
          <p className="mt-1 text-[12px] text-ink-tertiary tabular-nums">
            Proj {topContender?.expectedFinalPoints.toFixed(1) ?? '—'} pts (P10–P90:{' '}
            {topContender
              ? `${Math.round(topContender.pointsP10)}–${Math.round(topContender.pointsP90)}`
              : '—'}
            )
          </p>
        </div>

        <div className="rounded-2xl border border-hairline bg-surface p-4">
          <div className="flex items-center justify-between text-[12px] font-medium text-ink-secondary">
            <span>Actual Season Champion</span>
            <Award size={15} className="text-regime-fast" aria-hidden="true" />
          </div>
          <div className="mt-2 flex flex-wrap items-baseline gap-2 tabular-nums">
            <span className="text-[22px] font-bold tracking-tight text-ink-primary">
              {contenderName(actualChampion)}
            </span>
            {actualChampion && topContender && actualChampion.lineageId === topContender.lineageId && (
              mode === 'wcc' || actualChampion.driver === topContender.driver
            ) && (
              <span className="rounded-full bg-regime-fast-bg px-2 py-0.5 text-[11px] font-semibold text-regime-fast">
                Matches Proj #1
              </span>
            )}
          </div>
          <p className="mt-1 text-[12px] text-ink-tertiary tabular-nums">
            Realized {actualChampion ? `${Math.round(actualChampion.actualFinalPoints)} pts` : '—'} ·{' '}
            {actualChampion ? `Title odds at checkpoint: ${formatPct(actualChampion.pChampion)}` : ''}
          </p>
        </div>

        <div className="rounded-2xl border border-hairline bg-surface p-4">
          <div className="flex items-center justify-between text-[12px] font-medium text-ink-secondary">
            <span>Checkpoint Calibration (r={activeRoundCurveSnapshot.targetRound})</span>
            <TrendingUp size={15} className="text-ink-secondary" aria-hidden="true" />
          </div>
          <div className="mt-2 flex flex-wrap items-baseline gap-2 tabular-nums">
            <span className="text-[22px] font-bold tracking-tight text-ink-primary">
              {activeRoundCurveSnapshot.hier
                ? activeRoundCurveSnapshot.hier.brierChampion.toFixed(4)
                : '—'}
            </span>
            <span className="text-[11.5px] font-medium text-ink-secondary">Title Brier</span>
          </div>
          <p className="mt-1 text-[12px] text-ink-tertiary tabular-nums">
            {activeRoundCurveSnapshot.hier && activeRoundCurveSnapshot.naive ? (
              <>
                vs Naive YTD {activeRoundCurveSnapshot.naive.brierChampion.toFixed(4)} · Pts MAE{' '}
                {activeRoundCurveSnapshot.hier.pointsMae.toFixed(1)} vs{' '}
                {activeRoundCurveSnapshot.naive.pointsMae.toFixed(1)}
              </>
            ) : (
              'Sequential round-by-round Brier & MAE'
            )}
          </p>
        </div>
      </section>

      {/* Projected Final Standings Table with P10–P50–P90 Monte Carlo Range Bars */}
      <section className="overflow-hidden rounded-2xl border border-hairline bg-surface">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-5 py-3.5">
          <div>
            <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
              Projected Final {mode === 'wdc' ? 'Drivers’ (WDC)' : 'Constructors’ (WCC)'}{' '}
              Standings
            </h2>
            <p className="text-[12px] text-ink-secondary">
              {selectedYear} · {activeCheckpoint.afterEvent} · Horizontal bars span Monte Carlo
              P10–P90 points with P50 median tick; Actual Final column provides transparent
              hindsight calibration.
            </p>
          </div>
          <span className="rounded-full bg-surface-subtle px-2.5 py-1 text-[11px] font-semibold text-ink-secondary">
            Hierarchical Correlated Attrition (a.tw)
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-[12.5px]">
            <thead>
              <tr className="border-b border-hairline bg-surface-subtle/60 text-[10.5px] font-semibold tracking-wider whitespace-nowrap text-ink-tertiary uppercase">
                <th className="px-3.5 py-2.5">Rank</th>
                <th className="px-2.5 py-2.5">
                  {mode === 'wdc' ? 'Driver' : 'Constructor'}
                </th>
                <th className="px-2.5 py-2.5 text-right">YTD Pts</th>
                <th className="min-w-[230px] px-3 py-2.5">Projected Final (P10–P50–P90)</th>
                <th className="px-2.5 py-2.5 text-right">Title %</th>
                <th className="px-2.5 py-2.5 text-right">Top-3 %</th>
                <th className="px-3.5 py-2.5 text-right">Actual Final</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline/60 whitespace-nowrap tabular-nums">
              {standingsRows.map((row, idx) => {
                const projRank = idx + 1;
                const ytdPct = Math.min(100, Math.max(0, (row.ytdPoints / pointsScaleMax) * 100));
                const p10Pct = Math.min(100, Math.max(0, (row.pointsP10 / pointsScaleMax) * 100));
                const p50Pct = Math.min(100, Math.max(0, (row.pointsP50 / pointsScaleMax) * 100));
                const p90Pct = Math.min(100, Math.max(0, (row.pointsP90 / pointsScaleMax) * 100));
                const bandWidth = Math.max(1.5, p90Pct - p10Pct);
                const rankDelta = projRank - row.actualFinalRank;
                const isTitleContender = row.pChampion >= 0.01;
                const rowKey =
                  mode === 'wdc' ? `${row.driver ?? row.team}-${row.lineageId}` : row.lineageId;

                return (
                  <tr key={rowKey} className="hover:bg-surface-subtle/70">
                    <td className="px-3.5 py-2.5 font-bold text-ink-primary">P{projRank}</td>
                    <td className="px-2.5 py-2.5">
                      <div className="flex items-center gap-2">
                        <span
                          className="h-4 w-1 shrink-0 rounded-full"
                          style={{ backgroundColor: getTeamColor(row.team) }}
                          aria-hidden="true"
                        />
                        {mode === 'wdc' ? (
                          <div className="flex items-baseline gap-1.5">
                            <span className="font-bold text-ink-primary">{row.driver}</span>
                            <span className="text-[11.5px] text-ink-tertiary">{row.team}</span>
                          </div>
                        ) : (
                          <span className="font-bold text-ink-primary">{row.team}</span>
                        )}
                      </div>
                    </td>
                    <td className="px-2.5 py-2.5 text-right font-medium text-ink-secondary">
                      {Math.round(row.ytdPoints)}
                    </td>
                    <td className="px-3 py-2.5">
                      <div
                        className="space-y-1"
                        title={`Expected: ${row.expectedFinalPoints.toFixed(1)} · P10: ${Math.round(row.pointsP10)} · P50: ${Math.round(row.pointsP50)} · P90: ${Math.round(row.pointsP90)}`}
                      >
                        <div className="flex items-baseline justify-between gap-2">
                          <span className="font-bold text-ink-primary">
                            {row.expectedFinalPoints.toFixed(1)}
                          </span>
                          <span className="text-[10.5px] text-ink-tertiary">
                            {Math.round(row.pointsP10)}–{Math.round(row.pointsP90)}
                          </span>
                        </div>
                        <div className="relative h-2 w-full overflow-hidden rounded-full bg-surface-subtle">
                          {/* Realized YTD baseline */}
                          {ytdPct > 0 && (
                            <div
                              style={{ width: `${ytdPct.toFixed(1)}%` }}
                              className="absolute inset-y-0 left-0 bg-ink-tertiary/25"
                            />
                          )}
                          {/* Monte Carlo P10–P90 spread */}
                          <div
                            style={{
                              left: `${p10Pct.toFixed(1)}%`,
                              width: `${bandWidth.toFixed(1)}%`,
                            }}
                            className={`absolute inset-y-0 rounded-full ${
                              projRank === 1 ? 'bg-accent/45' : 'bg-ink-secondary/35'
                            }`}
                          />
                          {/* P50 Median tick */}
                          <div
                            style={{ left: `${p50Pct.toFixed(1)}%` }}
                            className="absolute inset-y-0 w-0.5 -translate-x-1/2 bg-ink-primary"
                          />
                        </div>
                      </div>
                    </td>
                    <td className="px-2.5 py-2.5 text-right">
                      <div className="inline-flex flex-col items-end gap-1">
                        <span
                          className={`font-semibold ${
                            isTitleContender ? 'text-ink-primary' : 'text-ink-tertiary'
                          }`}
                        >
                          {formatPct(row.pChampion)}
                        </span>
                        <div className="h-1 w-14 overflow-hidden rounded-full bg-surface-subtle">
                          <div
                            style={{ width: `${Math.min(100, row.pChampion * 100).toFixed(1)}%` }}
                            className={`h-full rounded-full ${
                              projRank === 1 || row.pChampion >= 0.05
                                ? 'bg-accent-fill'
                                : 'bg-ink-tertiary/50'
                            }`}
                          />
                        </div>
                      </div>
                    </td>
                    <td className="px-2.5 py-2.5 text-right text-ink-secondary">
                      {formatPct(row.pTop3)}
                    </td>
                    <td className="px-3.5 py-2.5 text-right">
                      <span className="inline-flex items-center gap-1.5">
                        <span className="font-semibold text-ink-primary">
                          {Math.round(row.actualFinalPoints)}
                        </span>
                        <span className="text-[11px] text-ink-secondary">
                          P{row.actualFinalRank}
                        </span>
                        <span
                          className={`rounded-full px-1.5 py-0.5 text-[10px] font-bold ${
                            rankDelta === 0
                              ? 'bg-regime-fast-bg text-regime-fast'
                              : Math.abs(rankDelta) <= 1
                                ? 'bg-surface-subtle text-ink-secondary'
                                : 'bg-regime-slow-bg text-regime-slow'
                          }`}
                        >
                          {rankDelta === 0 ? '✓' : rankDelta > 0 ? `+${rankDelta}` : rankDelta}
                        </span>
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Round-by-Round Calibration Curves + Backtest Summary Strip */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <section className="min-w-0 rounded-2xl border border-hairline bg-surface p-5 lg:col-span-6">
          <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
            <div className="space-y-1">
              <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
                Round-by-Round Calibration ({selectedYear} {mode.toUpperCase()})
              </h2>
              <p className="text-[12px] text-ink-secondary">
                {metricMeta.yLabel} across rounds r = 0…{season.totalRounds - 1}.
              </p>
            </div>

            <div
              role="radiogroup"
              aria-label="Calibration curve metric"
              className="inline-flex flex-wrap rounded-2xl border border-hairline bg-surface-subtle p-0.5 text-[11.5px] font-semibold sm:rounded-full"
            >
              {(Object.entries(CURVE_METRIC_META) as Array<[CurveMetricKey, (typeof CURVE_METRIC_META)[CurveMetricKey]]>).map(
                ([key, info]) => (
                  <button
                    key={key}
                    type="button"
                    role="radio"
                    aria-checked={curveMetric === key}
                    onClick={() => setCurveMetric(key)}
                    className={`rounded-full px-2.5 py-1 transition-colors ${
                      curveMetric === key
                        ? 'bg-accent-fill text-white'
                        : 'text-ink-secondary hover:text-ink-primary'
                    }`}
                  >
                    {info.label}
                  </button>
                )
              )}
            </div>
          </div>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={curveRows} margin={{ top: 8, right: 16, left: -6, bottom: 4 }}>
                <CartesianGrid
                  strokeDasharray="3 3"
                  stroke="var(--color-hairline)"
                  opacity={0.45}
                />
                <XAxis
                  dataKey="round"
                  ticks={calibrationTicks}
                  tickFormatter={(v) => `R${v}`}
                  tick={{ fontSize: 11, fill: 'var(--color-ink-secondary)' }}
                />
                <YAxis
                  tickFormatter={(v) => Number(v).toFixed(curveMetric === 'pointsMae' ? 0 : 2)}
                  tick={{ fontSize: 11, fill: 'var(--color-ink-secondary)' }}
                />
                {!isFinal && (
                  <ReferenceLine
                    x={activeCheckpoint.round}
                    stroke="var(--color-accent)"
                    strokeDasharray="3 3"
                    strokeOpacity={0.7}
                  />
                )}
                <Tooltip
                  labelFormatter={(r) => `After Round ${r}`}
                  formatter={(value: number, name: string) => [
                    `${Number(value).toFixed(metricMeta.decimals)}${metricMeta.unit ?? ''}`,
                    name,
                  ]}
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
                <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '6px' }} iconType="line" />
                {CURVE_MODELS.map((mk) => {
                  const meta = CURVE_MODEL_META[mk];
                  return (
                    <Line
                      key={mk}
                      type="monotone"
                      dataKey={mk}
                      name={meta.label}
                      stroke={meta.color}
                      strokeWidth={meta.width}
                      strokeDasharray={meta.dash}
                      dot={false}
                      activeDot={{ r: 4 }}
                      isAnimationActive={false}
                    />
                  );
                })}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        {/* Backtest Summary Strip (Primary 2023–2025 vs 2026 Stress Test) */}
        <section className="min-w-0 space-y-4 rounded-2xl border border-hairline bg-surface p-5 lg:col-span-6">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div className="space-y-1">
              <div className="inline-flex items-center gap-1.5 text-[11px] font-bold tracking-wider text-accent uppercase">
                <Layers size={13} aria-hidden="true" />
                Aggregate Causal Backtest ({mode.toUpperCase()})
              </div>
              <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
                Primary 2023–2025 vs. 2026 Stress Test
              </h2>
              <p className="text-[12px] text-ink-secondary">
                Mean calibration across all rounds r = 0…R−1; lower Brier, LogLoss, and Pts MAE
                are better.
              </p>
            </div>
          </div>

          <div className="space-y-4">
            <SummaryMetricTable
              title="Primary Evaluation (2023–2025)"
              badge="3 Seasons · All Checkpoints"
              rows={summaryData.primary_2023_2025[mode]}
            />
            <SummaryMetricTable
              title="2026 Reg-Break Stress Test"
              badge="11 Teams · 22 Cars"
              rows={summaryData.stress_2026[mode]}
            />
          </div>
        </section>
      </div>
    </div>
  );
}
