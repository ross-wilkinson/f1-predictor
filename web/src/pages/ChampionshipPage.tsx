import { useMemo, useState } from 'react';
import {
  ArrowRight,
  Award,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  ClipboardList,
  Gauge,
  Layers,
  RotateCcw,
  TrendingUp,
  Trophy,
  Users,
} from 'lucide-react';
import { Link } from 'react-router-dom';
import {
  Area,
  CartesianGrid,
  ComposedChart,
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
  ROSS_2026_PRESETS,
  buildRosterFromR0,
  formatModelOrderText,
  parsePredictionLines,
  scoreHeadToHead,
} from '../lib/comparePredictions';
import {
  getTeamColor,
  type ChampionshipMetricRow,
  type ChampionshipModelKey,
  type ChampionshipPhaseSummary,
  type ChampionshipStandingsForecastRow,
  type PostTestingSummaryRow,
} from '../types/f1';

type ChampionshipMode = 'wdc' | 'wcc';
type TestingMode = 'pre' | 'post';
type CurveMetricKey = 'brierChampion' | 'loglossChampion' | 'posErrorSum' | 'pointsMae';
type TrajectoryMode = 'points' | 'odds';
type GridEvolutionMode = 'title_odds' | 'position';
type GridScopeMode = 'top10' | 'full';
type ExecutiveSplitKey = 'primary_2023_2025' | 'stress_2026';

const CURVE_MODEL_META: Record<
  ChampionshipModelKey,
  { label: string; shortLabel: string; color: string; dash?: string; width: number }
> = {
  dynamic_rpl_championship: {
    label: 'Dynamic State-Space Reverse-PL',
    shortLabel: 'Dynamic Reverse-PL',
    color: '#0071E3',
    width: 2.8,
  },
  attrition_hierarchical_correlated: {
    label: 'Hierarchical Correlated Attrition',
    shortLabel: 'Hier. Correlated',
    color: '#7C3AED',
    width: 2.0,
  },
  attrition_pure_history_iid: {
    label: 'Pure-History i.i.d. Attrition',
    shortLabel: 'Pure-History i.i.d.',
    color: '#059669',
    dash: '5 3',
    width: 1.9,
  },
  naive_ytd_pace: {
    label: 'Naive YTD Pace',
    shortLabel: 'Naive YTD',
    color: '#86868B',
    dash: '3 3',
    width: 1.8,
  },
};

const CURVE_MODELS: ChampionshipModelKey[] = [
  'dynamic_rpl_championship',
  'attrition_hierarchical_correlated',
  'attrition_pure_history_iid',
  'naive_ytd_pace',
];

const PRIMARY_CHAMPIONSHIP_MODEL: ChampionshipModelKey =
  f1Data.championship.primaryModel ?? 'dynamic_rpl_championship';

const CURVE_METRIC_META: Record<
  CurveMetricKey,
  { label: string; yLabel: string; decimals: number; yAxisDecimals: number; unit?: string }
> = {
  brierChampion: {
    label: 'Title Brier',
    yLabel: 'Brier Score (lower is better)',
    decimals: 4,
    yAxisDecimals: 2,
  },
  loglossChampion: {
    label: 'Title Log Loss',
    yLabel: 'Binary Log Loss (lower is better)',
    decimals: 3,
    yAxisDecimals: 2,
  },
  posErrorSum: {
    label: 'Pos Sum Err',
    yLabel: "Friends' League Σ|Δrank| (0 = perfect)",
    decimals: 1,
    yAxisDecimals: 0,
  },
  pointsMae: {
    label: 'Final Points MAE',
    yLabel: 'Final Points MAE (lower is better)',
    decimals: 1,
    yAxisDecimals: 0,
    unit: ' pts',
  },
};

const PHASE_SPECS: Array<{
  key: keyof ChampionshipPhaseSummary;
  label: string;
  sublabel: string;
}> = [
  { key: 'r0', label: 'R0 Pre-Season', sublabel: 'Round 0' },
  { key: 'early_r1_r5', label: 'Early R1–R5', sublabel: 'Rounds 1–5' },
  { key: 'mid_r6_r15', label: 'Mid R6–R15', sublabel: 'Rounds 6–15' },
  { key: 'late_r16_plus', label: 'Late R16+', sublabel: 'Round 16+' },
];

function formatPct(p: number): string {
  if (!Number.isFinite(p) || p <= 0) return '0.0%';
  if (p < 0.001) return '<0.1%';
  return `${(p * 100).toFixed(1)}%`;
}

function formatCheckpointLabel(round: number, totalRounds: number, isPostTesting = false): string {
  if (round === 0) return isPostTesting ? 'R0+ Post-Testing' : 'R0 Pre-Season';
  if (round === totalRounds) return `R${round} Final`;
  return `R${round}`;
}

function formatSigned(value: number, decimals: number, suffix = ''): string {
  if (!Number.isFinite(value)) return '—';
  const rounded = Number(value.toFixed(decimals));
  if (Object.is(rounded, -0) || rounded === 0) return `${(0).toFixed(decimals)}${suffix}`;
  return `${rounded > 0 ? '+' : ''}${rounded.toFixed(decimals)}${suffix}`;
}

function formatPostTestingModeLabel(row: PostTestingSummaryRow): string {
  if (row.mode === 'pre_testing_r0') return 'Pre-Testing R0';
  if (row.mode === 'post_testing_lr_only_causal') return 'Post-Testing (Exp-Decay + Raw LR %)';
  if (row.mode === 'post_testing_ridge_causal') return 'Post-Testing (Ridge, static)';
  return row.label;
}

function formatHits(value: number): string {
  return Number.isInteger(value) ? String(value) : value.toFixed(2);
}

function PostTestingImpactTable({
  title,
  badge,
  rows,
  isPostTestingActive,
}: {
  title: string;
  badge: string;
  rows: PostTestingSummaryRow[];
  isPostTestingActive: boolean;
}) {
  const bestPosSum = Math.min(...rows.map((r) => r.posErrorSum));
  const bestRho = Math.max(...rows.map((r) => r.spearman));
  const bestPtsMae = Math.min(...rows.map((r) => r.pointsMae));
  const bestBrierTop3 = Math.min(...rows.map((r) => r.brierTop3));
  const bestTop3Hits = Math.max(...rows.map((r) => r.top3Hits));

  return (
    <div className="min-w-0 overflow-hidden rounded-xl border border-hairline bg-surface-subtle/35">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline bg-surface-subtle px-3.5 py-2.5">
        <h3 className="text-[12.5px] font-bold tracking-tight text-ink-primary">{title}</h3>
        <span className="rounded-full border border-hairline bg-surface px-2 py-0.5 text-[10px] font-semibold text-ink-secondary">
          {badge}
        </span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left text-[11.5px] tabular-nums">
          <thead>
            <tr className="border-b border-hairline text-[10px] font-semibold tracking-wider whitespace-nowrap text-ink-tertiary uppercase">
              <th className="px-3 py-2">Mode</th>
              <th
                className="px-2 py-2 text-right"
                title="Friends' League position sum error Σ|Δrank| (0 = perfect)"
              >
                Pos Sum Err
              </th>
              <th className="px-2 py-2 text-right normal-case">ρ</th>
              <th className="px-2 py-2 text-right">Pts MAE</th>
              <th className="px-2 py-2 text-right">Brier Top-3</th>
              <th className="px-3 py-2 text-right">Top-3 Hits</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-hairline/60 whitespace-nowrap">
            {rows.map((r) => {
              const isSelectedPrior =
                (isPostTestingActive && r.mode === 'post_testing_lr_only_causal') ||
                (!isPostTestingActive && r.mode === 'pre_testing_r0');
              return (
                <tr
                  key={r.mode}
                  className={
                    isSelectedPrior
                      ? 'bg-accent/[0.05] hover:bg-surface/80'
                      : 'hover:bg-surface/70'
                  }
                >
                  <td className="px-3 py-2 font-semibold text-ink-primary">
                    <span className="inline-flex items-center gap-1.5">
                      <span>{formatPostTestingModeLabel(r)}</span>
                      {r.mode === 'post_testing_lr_only_causal' && (
                        <span className="rounded-full bg-accent/12 px-1.5 py-0.2 text-[9px] font-bold text-accent">
                          R0+
                        </span>
                      )}
                    </span>
                  </td>
                  <td
                    className={`px-2 py-2 text-right ${
                      Math.abs(r.posErrorSum - bestPosSum) < 1e-6
                        ? 'font-bold text-regime-fast'
                        : 'text-ink-secondary'
                    }`}
                  >
                    {Number.isInteger(r.posErrorSum)
                      ? r.posErrorSum
                      : r.posErrorSum.toFixed(2)}
                  </td>
                  <td
                    className={`px-2 py-2 text-right ${
                      Math.abs(r.spearman - bestRho) < 1e-6
                        ? 'font-bold text-ink-primary'
                        : 'text-ink-secondary'
                    }`}
                  >
                    {formatSigned(r.spearman, 3)}
                  </td>
                  <td
                    className={`px-2 py-2 text-right ${
                      Math.abs(r.pointsMae - bestPtsMae) < 1e-6
                        ? 'font-bold text-ink-primary'
                        : 'text-ink-secondary'
                    }`}
                  >
                    {r.pointsMae.toFixed(1)}
                  </td>
                  <td
                    className={`px-2 py-2 text-right ${
                      Math.abs(r.brierTop3 - bestBrierTop3) < 1e-6
                        ? 'font-bold text-ink-primary'
                        : 'text-ink-secondary'
                    }`}
                  >
                    {r.brierTop3.toFixed(4)}
                  </td>
                  <td
                    className={`px-3 py-2 text-right ${
                      Math.abs(r.top3Hits - bestTop3Hits) < 1e-6
                        ? 'font-bold text-regime-fast'
                        : 'text-ink-secondary'
                    }`}
                  >
                    {formatHits(r.top3Hits)}/3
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

function getEntityKey(row: ChampionshipStandingsForecastRow, mode: ChampionshipMode): string {
  return mode === 'wdc' ? (row.driver ?? row.lineageId) : row.lineageId;
}

function getShortConstructorLabel(team: string): string {
  return team
    .replace(/\s+F1 Team$/i, '')
    .replace(/\s+Racing$/i, '')
    .replace(/^Kick\s+/i, '');
}

interface EvolutionEntityMeta {
  key: string;
  label: string;
  shortLabel: string;
  team: string;
  lineageId: string;
  color: string;
  dash?: string;
  peakPChampion: number;
  finalRank: number;
  bestProjRank: number;
  activeRank: number;
  activePChampionPct: number;
  lastRound: number;
  lastPct: number;
  lastRank: number;
}

interface EvolutionRoundSnapshot {
  projRank: number;
  expectedFinalRank: number;
  expectedFinalPoints: number;
  pChampionPct: number;
  ytdPoints: number;
}

function EvolutionTooltip({
  active,
  payload,
  evolutionMode,
  entities,
  snapshotsByRound,
  focusedKey,
}: {
  active?: boolean;
  payload?: Array<{ payload?: { round: number; afterEvent: string } }>;
  evolutionMode: GridEvolutionMode;
  entities: EvolutionEntityMeta[];
  snapshotsByRound: Map<number, Map<string, EvolutionRoundSnapshot>>;
  focusedKey: string | null;
}) {
  const row = payload?.[0]?.payload;
  if (!active || !row) return null;
  const roundMap = snapshotsByRound.get(row.round);
  if (!roundMap) return null;

  const present = entities
    .map((ent) => ({ ent, snap: roundMap.get(ent.key) }))
    .filter((x): x is { ent: EvolutionEntityMeta; snap: EvolutionRoundSnapshot } => Boolean(x.snap));

  present.sort((a, b) => {
    if (focusedKey) {
      if (a.ent.key === focusedKey) return -1;
      if (b.ent.key === focusedKey) return 1;
    }
    return evolutionMode === 'title_odds'
      ? b.snap.pChampionPct - a.snap.pChampionPct || a.snap.projRank - b.snap.projRank
      : a.snap.projRank - b.snap.projRank;
  });

  const shown = present.slice(0, 7);

  return (
    <div className="min-w-[225px] rounded-xl border border-hairline bg-surface px-3 py-2.5 text-[12px] text-ink-primary shadow-lg tabular-nums">
      <div className="border-b border-hairline/70 pb-1.5 font-bold text-ink-primary">
        R{row.round} · {row.afterEvent}
      </div>
      <div className="mt-1.5 space-y-1 text-[11.5px]">
        {shown.map(({ ent, snap }) => {
          const isFocused = focusedKey === ent.key;
          return (
            <div
              key={ent.key}
              className={`flex items-center justify-between gap-3 ${
                isFocused ? 'font-bold text-ink-primary' : 'text-ink-secondary'
              }`}
            >
              <span className="inline-flex items-center gap-1.5">
                <svg width="14" height="4" aria-hidden="true">
                  <line
                    x1="0"
                    y1="2"
                    x2="14"
                    y2="2"
                    stroke={ent.color}
                    strokeWidth="2.5"
                    strokeDasharray={ent.dash}
                  />
                </svg>
                <span>{ent.shortLabel}</span>
              </span>
              <span className="font-semibold text-ink-primary">
                {evolutionMode === 'title_odds'
                  ? `${snap.pChampionPct.toFixed(1)}% · P${snap.projRank}`
                  : `P${snap.projRank} (${snap.expectedFinalRank.toFixed(1)}) · ${Math.round(snap.expectedFinalPoints)} pts`}
              </span>
            </div>
          );
        })}
        {present.length > shown.length && (
          <div className="pt-0.5 text-[10.5px] text-ink-tertiary">
            +{present.length - shown.length} more on grid
          </div>
        )}
      </div>
    </div>
  );
}

interface TrajectoryPoint {
  round: number;
  afterEvent: string;
  ytdPoints: number | null;
  pointsP50: number | null;
  pointsHdiLow: number | null;
  pointsHdiHigh: number | null;
  pointsP25: number | null;
  pointsP75: number | null;
  hdiRange: [number, number] | [null, null];
  pChampionPct: number | null;
  pTop3Pct: number | null;
  expectedFinalRank: number | null;
  actualFinalPoints: number | null;
}

function TrajectoryTooltip({
  active,
  payload,
  trajMode,
}: {
  active?: boolean;
  payload?: Array<{ payload?: TrajectoryPoint }>;
  trajMode: TrajectoryMode;
}) {
  const pt = payload?.[0]?.payload;
  if (!active || !pt) return null;

  return (
    <div className="min-w-[205px] rounded-xl border border-hairline bg-surface px-3 py-2.5 text-[12px] text-ink-primary shadow-lg tabular-nums">
      <div className="border-b border-hairline/70 pb-1.5 font-bold text-ink-primary">
        R{pt.round} · {pt.afterEvent}
      </div>
      {pt.pointsP50 === null ? (
        <p className="mt-1.5 text-[11.5px] text-ink-tertiary">Not yet on active season grid</p>
      ) : trajMode === 'points' ? (
        <div className="mt-1.5 space-y-1 text-[11.5px]">
          <div className="flex items-center justify-between gap-4">
            <span className="text-ink-secondary">Projected P50</span>
            <span className="font-bold text-accent">{Math.round(pt.pointsP50)} pts</span>
          </div>
          <div className="flex items-center justify-between gap-4">
            <span className="text-ink-secondary">68% HDI (±1σ)</span>
            <span className="font-semibold text-ink-primary">
              {Math.round(pt.pointsHdiLow ?? 0)}–{Math.round(pt.pointsHdiHigh ?? 0)} pts
            </span>
          </div>
          <div className="flex items-center justify-between gap-4">
            <span className="text-ink-secondary">IQR (P25–P75)</span>
            <span className="text-ink-secondary">
              {Math.round(pt.pointsP25 ?? 0)}–{Math.round(pt.pointsP75 ?? 0)} pts
            </span>
          </div>
          <div className="flex items-center justify-between gap-4">
            <span className="text-ink-secondary">Realized YTD</span>
            <span className="font-semibold text-regime-fast">
              {Math.round(pt.ytdPoints ?? 0)} pts
            </span>
          </div>
          {pt.actualFinalPoints !== null && (
            <div className="flex items-center justify-between gap-4 border-t border-hairline/60 pt-1">
              <span className="text-ink-secondary">Actual Final</span>
              <span className="font-bold text-regime-medium">
                {Math.round(pt.actualFinalPoints)} pts
              </span>
            </div>
          )}
        </div>
      ) : (
        <div className="mt-1.5 space-y-1 text-[11.5px]">
          <div className="flex items-center justify-between gap-4">
            <span className="text-ink-secondary">Title Odds</span>
            <span className="font-bold text-accent">{(pt.pChampionPct ?? 0).toFixed(1)}%</span>
          </div>
          <div className="flex items-center justify-between gap-4">
            <span className="text-ink-secondary">Top-3 Odds</span>
            <span className="font-bold text-regime-fast">{(pt.pTop3Pct ?? 0).toFixed(1)}%</span>
          </div>
          <div className="flex items-center justify-between gap-4">
            <span className="text-ink-secondary">Realized YTD</span>
            <span className="font-medium text-ink-primary">
              {Math.round(pt.ytdPoints ?? 0)} pts
            </span>
          </div>
          {pt.expectedFinalRank !== null && (
            <div className="flex items-center justify-between gap-4">
              <span className="text-ink-secondary">Exp. Final Rank</span>
              <span className="font-medium text-ink-secondary">
                P{pt.expectedFinalRank.toFixed(1)}
              </span>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function CalibrationTooltip({
  active,
  payload,
  label,
  metricMeta,
}: {
  active?: boolean;
  payload?: Array<{ name?: string; value?: number; color?: string }>;
  label?: number | string;
  metricMeta: (typeof CURVE_METRIC_META)[CurveMetricKey];
}) {
  if (!active || !payload?.length) return null;
  return (
    <div className="min-w-[205px] rounded-xl border border-hairline bg-surface px-3 py-2.5 text-[12px] text-ink-primary shadow-lg tabular-nums">
      <div className="border-b border-hairline/70 pb-1.5 font-bold text-ink-primary">
        After Round {label}
      </div>
      <div className="mt-1.5 space-y-1 text-[11.5px]">
        {payload.map((entry) => (
          <div key={entry.name} className="flex items-center justify-between gap-3">
            <span className="inline-flex items-center gap-1.5 text-ink-secondary">
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: entry.color ?? '#86868B' }}
              />
              <span>{entry.name}</span>
            </span>
            <span className="font-semibold text-ink-primary">
              {Number(entry.value ?? 0).toFixed(metricMeta.decimals)}
              {metricMeta.unit ?? ''}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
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
        (a, b) => CURVE_MODELS.indexOf(a.model) - CURVE_MODELS.indexOf(b.model)
      ),
    [rows]
  );

  const bestBrier = Math.min(...ordered.map((r) => r.brierChampion));
  const bestLogLoss = Math.min(...ordered.map((r) => r.loglossChampion));
  const bestTop3 = Math.min(...ordered.map((r) => r.brierTop3));
  const bestRho = Math.max(...ordered.map((r) => r.spearman));
  const bestPosSum = Math.min(...ordered.map((r) => r.posErrorSum));
  const bestPosMae = Math.min(...ordered.map((r) => r.posMae));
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
        <table className="w-full border-collapse text-left text-[11.5px] tabular-nums">
          <thead>
            <tr className="border-b border-hairline text-[10px] font-semibold tracking-wider whitespace-nowrap text-ink-tertiary uppercase">
              <th className="px-3 py-2">Model</th>
              <th className="px-1.5 py-2 text-right">Title Brier</th>
              <th className="px-1.5 py-2 text-right">LogLoss</th>
              <th className="px-1.5 py-2 text-right">Top-3 Brier</th>
              <th className="px-1.5 py-2 text-right normal-case">ρ</th>
              <th
                className="px-1.5 py-2 text-right"
                title="Friends' League position sum error Σ|Δrank| (0 = perfect)"
              >
                Pos Sum Err
              </th>
              <th
                className="px-1.5 py-2 text-right"
                title="Mean absolute final rank error |Δrank|"
              >
                Pos MAE
              </th>
              <th className="px-3 py-2 text-right">Pts MAE</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-hairline/60 whitespace-nowrap">
            {ordered.map((r) => {
              const meta = CURVE_MODEL_META[r.model];
              const isPrimary = r.model === PRIMARY_CHAMPIONSHIP_MODEL;
              return (
                <tr
                  key={r.model}
                  className={isPrimary ? 'bg-accent/[0.04] hover:bg-surface/80' : 'hover:bg-surface/70'}
                >
                  <td className="px-3 py-2 font-semibold text-ink-primary">
                    <span className="inline-flex items-center gap-1.5">
                      <span
                        className="h-2 w-2 shrink-0 rounded-full"
                        style={{ backgroundColor: meta?.color ?? '#86868B' }}
                        aria-hidden="true"
                      />
                      <span>{meta?.shortLabel ?? r.label}</span>
                      {isPrimary && (
                        <span className="rounded-full bg-accent/12 px-1.5 py-0.2 text-[9px] font-bold text-accent">
                          Primary
                        </span>
                      )}
                    </span>
                  </td>
                  <td
                    className={`px-1.5 py-2 text-right ${
                      Math.abs(r.brierChampion - bestBrier) < 1e-6
                        ? 'font-bold text-ink-primary'
                        : 'text-ink-secondary'
                    }`}
                  >
                    {r.brierChampion.toFixed(4)}
                  </td>
                  <td
                    className={`px-1.5 py-2 text-right ${
                      Math.abs(r.loglossChampion - bestLogLoss) < 1e-6
                        ? 'font-bold text-ink-primary'
                        : 'text-ink-secondary'
                    }`}
                  >
                    {r.loglossChampion.toFixed(4)}
                  </td>
                  <td
                    className={`px-1.5 py-2 text-right ${
                      Math.abs(r.brierTop3 - bestTop3) < 1e-6
                        ? 'font-bold text-ink-primary'
                        : 'text-ink-secondary'
                    }`}
                  >
                    {r.brierTop3.toFixed(4)}
                  </td>
                  <td
                    className={`px-1.5 py-2 text-right ${
                      Math.abs(r.spearman - bestRho) < 1e-6
                        ? 'font-bold text-ink-primary'
                        : 'text-ink-secondary'
                    }`}
                  >
                    {r.spearman.toFixed(3)}
                  </td>
                  <td
                    className={`px-1.5 py-2 text-right ${
                      Math.abs(r.posErrorSum - bestPosSum) < 1e-6
                        ? 'font-bold text-regime-fast'
                        : 'text-ink-secondary'
                    }`}
                  >
                    {r.posErrorSum.toFixed(1)}
                  </td>
                  <td
                    className={`px-1.5 py-2 text-right ${
                      Math.abs(r.posMae - bestPosMae) < 1e-6
                        ? 'font-bold text-regime-fast'
                        : 'text-ink-secondary'
                    }`}
                  >
                    {r.posMae.toFixed(2)}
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

  const latestYear = availableYears.length > 0 ? Math.max(...availableYears) : 2026;

  const [selectedYear, setSelectedYear] = useState<number>(latestYear);
  const [mode, setMode] = useState<ChampionshipMode>('wdc');
  const [testingMode, setTestingMode] = useState<TestingMode>('pre');
  const [selectedRound, setSelectedRound] = useState<number>(0);
  const [curveMetric, setCurveMetric] = useState<CurveMetricKey>('brierChampion');
  const [selectedEntityId, setSelectedEntityId] = useState<string | null>(null);
  const [trajMode, setTrajMode] = useState<TrajectoryMode>('points');
  const [gridEvolutionMode, setGridEvolutionMode] = useState<GridEvolutionMode>('title_odds');
  const [gridScope, setGridScope] = useState<GridScopeMode>('top10');
  const [hoveredEvolutionKey, setHoveredEvolutionKey] = useState<string | null>(null);
  const [execSplit, setExecSplit] = useState<ExecutiveSplitKey>(() =>
    latestYear === 2026 ? 'stress_2026' : 'primary_2023_2025'
  );
  const [compareExpanded, setCompareExpanded] = useState<boolean>(false);
  const [underHoodOpen, setUnderHoodOpen] = useState<boolean>(false);
  const [breakdownExpanded, setBreakdownExpanded] = useState<boolean>(true);
  const [compareDraftByKey, setCompareDraftByKey] = useState<Record<string, string>>({});

  const season = seasonsMap[String(selectedYear)] ?? seasonsMap[String(availableYears[0])];
  const hasPostTestingCheckpoints = Boolean(season.postTestingCheckpoints?.length);
  const isPostTestingActive = testingMode === 'post' && hasPostTestingCheckpoints;
  const activeCheckpoints = isPostTestingActive
    ? season.postTestingCheckpoints!
    : season.checkpoints;
  const r0Badge = isPostTestingActive ? 'R0+' : 'R0';
  const r0Checkpoint = useMemo(
    () => activeCheckpoints.find((c) => c.round === 0) ?? activeCheckpoints[0],
    [activeCheckpoints]
  );
  const midRound = Math.floor(season.totalRounds / 2);

  const activeCheckpointIndex = useMemo(() => {
    const exactIdx = activeCheckpoints.findIndex((c) => c.round === selectedRound);
    if (exactIdx >= 0) return exactIdx;
    if (selectedRound >= season.totalRounds) return activeCheckpoints.length - 1;
    let bestIdx = 0;
    let bestDiff = Infinity;
    activeCheckpoints.forEach((c, idx) => {
      const diff = Math.abs(c.round - selectedRound);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestIdx = idx;
      }
    });
    return bestIdx;
  }, [activeCheckpoints, selectedRound, season.totalRounds]);

  const activeCheckpoint = activeCheckpoints[activeCheckpointIndex] ?? activeCheckpoints[0];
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
      (acc, r) => Math.max(acc, r.pointsHdiHigh, r.actualFinalPoints, r.expectedFinalPoints),
      100
    );
    return Math.ceil(maxVal / 50) * 50;
  }, [standingsRows]);

  const topContender = standingsRows[0];
  const actualChampion = useMemo(
    () => [...standingsRows].sort((a, b) => a.actualFinalRank - b.actualFinalRank)[0],
    [standingsRows]
  );

  const standingsRankMetrics = useMemo(() => {
    const n = standingsRows.length;
    if (n === 0) return { posSumErr: 0, posMae: 0, exactHits: 0, n: 0 };
    let posSumErr = 0;
    let exactHits = 0;
    standingsRows.forEach((row, idx) => {
      const diff = Math.abs(idx + 1 - row.actualFinalRank);
      posSumErr += diff;
      if (diff === 0) exactHits += 1;
    });
    return { posSumErr, posMae: posSumErr / n, exactHits, n };
  }, [standingsRows]);

  // Active traced entity defaults to P1 leader whenever season or WDC/WCC changes
  const activeEntityRow = useMemo(() => {
    if (!standingsRows.length) return undefined;
    if (selectedEntityId) {
      const found = standingsRows.find((r) => getEntityKey(r, mode) === selectedEntityId);
      if (found) return found;
    }
    return standingsRows[0];
  }, [standingsRows, selectedEntityId, mode]);

  const activeEntityKey = activeEntityRow ? getEntityKey(activeEntityRow, mode) : '';

  // Whole-Grid Season Evolution (R0 -> Final) dataset for Title Probability (%) & Bump Chart
  const evolution = useMemo(() => {
    const snapshotsByRound = new Map<number, Map<string, EvolutionRoundSnapshot>>();
    const metaAcc = new Map<
      string,
      {
        key: string;
        label: string;
        shortLabel: string;
        team: string;
        lineageId: string;
        peakPChampion: number;
        finalRank: number;
        bestProjRank: number;
        activeRank: number;
        activePChampionPct: number;
        lastRound: number;
        lastPct: number;
        lastRank: number;
      }
    >();

    let maxGridSize = 10;
    const chartRows = activeCheckpoints.map((cp) => {
      const raw = mode === 'wdc' ? cp.wdc : cp.wcc;
      const sorted = [...raw].sort(
        (a, b) =>
          a.expectedFinalRank - b.expectedFinalRank ||
          b.expectedFinalPoints - a.expectedFinalPoints ||
          a.actualFinalRank - b.actualFinalRank
      );
      maxGridSize = Math.max(maxGridSize, sorted.length);
      const rMap = new Map<string, EvolutionRoundSnapshot>();
      const rowObj: Record<string, number | string | null> & {
        round: number;
        afterEvent: string;
      } = {
        round: cp.round,
        afterEvent: cp.afterEvent,
      };

      sorted.forEach((r, idx) => {
        const key = getEntityKey(r, mode);
        const projRank = idx + 1;
        const pct = Number((r.pChampion * 100).toFixed(1));
        rMap.set(key, {
          projRank,
          expectedFinalRank: r.expectedFinalRank,
          expectedFinalPoints: r.expectedFinalPoints,
          pChampionPct: pct,
          ytdPoints: r.ytdPoints,
        });
        rowObj[`odds_${key}`] = pct;
        rowObj[`rank_${key}`] = projRank;

        const existing = metaAcc.get(key);
        const label = mode === 'wdc' ? (r.driver ?? r.team) : r.team;
        const shortLabel = mode === 'wdc' ? (r.driver ?? r.team) : getShortConstructorLabel(r.team);
        if (!existing) {
          metaAcc.set(key, {
            key,
            label,
            shortLabel,
            team: r.team,
            lineageId: r.lineageId,
            peakPChampion: r.pChampion,
            finalRank: r.actualFinalRank,
            bestProjRank: projRank,
            activeRank: cp.round === activeCheckpoint.round ? projRank : 99,
            activePChampionPct: cp.round === activeCheckpoint.round ? pct : 0,
            lastRound: cp.round,
            lastPct: pct,
            lastRank: projRank,
          });
        } else {
          existing.peakPChampion = Math.max(existing.peakPChampion, r.pChampion);
          existing.bestProjRank = Math.min(existing.bestProjRank, projRank);
          existing.finalRank = r.actualFinalRank;
          existing.team = r.team;
          existing.lineageId = r.lineageId;
          if (cp.round === activeCheckpoint.round) {
            existing.activeRank = projRank;
            existing.activePChampionPct = pct;
          }
          if (cp.round >= existing.lastRound) {
            existing.lastRound = cp.round;
            existing.lastPct = pct;
            existing.lastRank = projRank;
          }
        }
      });

      snapshotsByRound.set(cp.round, rMap);
      return rowObj;
    });

    // Assign solid vs dashed strokes for teammates sharing the same constructor lineage in WDC
    const byLineage = new Map<string, string[]>();
    const allSorted = Array.from(metaAcc.values()).sort(
      (a, b) => a.finalRank - b.finalRank || b.peakPChampion - a.peakPChampion || a.key.localeCompare(b.key)
    );
    allSorted.forEach((m) => {
      const list = byLineage.get(m.lineageId) ?? [];
      list.push(m.key);
      byLineage.set(m.lineageId, list);
    });

    const allEntities: EvolutionEntityMeta[] = allSorted.map((m) => {
      const mates = byLineage.get(m.lineageId) ?? [];
      const mateIdx = mode === 'wdc' ? mates.indexOf(m.key) : 0;
      return {
        ...m,
        color: getTeamColor(m.team),
        dash: mateIdx === 1 ? '6 3' : mateIdx >= 2 ? '2 3' : undefined,
      };
    });

    // Mode A: Title Contenders (peak pChampion >= 2%, or top 4 if fewer than 2 cross 2%)
    const ge2Pct = allEntities.filter((e) => e.peakPChampion >= 0.02);
    const titleContenders = (
      ge2Pct.length >= 2
        ? ge2Pct
        : [...allEntities].sort((a, b) => b.peakPChampion - a.peakPChampion).slice(0, 4)
    ).sort((a, b) => b.lastPct - a.lastPct || b.peakPChampion - a.peakPChampion || a.finalRank - b.finalRank);

    // Mode B: Bump Chart entities (WCC = all teams; WDC = Top 10 default + selectedEntityId, or Full Grid)
    const bumpEntities =
      mode === 'wcc' || gridScope === 'full'
        ? allEntities
        : allEntities.filter((e, idx) => idx < 10 || e.key === selectedEntityId);

    const visibleBumpKeys = new Set(bumpEntities.map((e) => e.key));
    let bumpMaxRank = mode === 'wcc' ? allEntities.length : 10;
    if (mode === 'wdc') {
      if (gridScope === 'full') {
        bumpMaxRank = maxGridSize;
      } else {
        let maxR = 10;
        chartRows.forEach((row) => {
          visibleBumpKeys.forEach((k) => {
            const v = row[`rank_${k}`];
            if (typeof v === 'number' && v > maxR) maxR = v;
          });
        });
        bumpMaxRank = maxR;
      }
    }

    const top5Keys = new Set(allEntities.slice(0, 5).map((e) => e.key));
    const directLabelTitleKeys = new Set(
      titleContenders
        .filter((e, idx) => e.lastPct >= 1.5 || idx === 0 || e.key === selectedEntityId || e.key === hoveredEvolutionKey)
        .map((e) => e.key)
    );

    const bumpTicks =
      bumpMaxRank <= 12
        ? Array.from({ length: bumpMaxRank }, (_, i) => i + 1)
        : [1, 5, 10, 15, 20, bumpMaxRank].filter((v, i, arr) => v <= bumpMaxRank && arr.indexOf(v) === i);

    const roundTicks = [0, 5, 10, 15, 20, season.totalRounds].filter(
      (v, idx, arr) => v <= season.totalRounds && arr.indexOf(v) === idx
    );

    return {
      chartRows,
      snapshotsByRound,
      allEntities,
      titleContenders,
      bumpEntities,
      bumpMaxRank,
      bumpTicks,
      top5Keys,
      directLabelTitleKeys,
      roundTicks,
    };
  }, [activeCheckpoints, mode, activeCheckpoint.round, gridScope, selectedEntityId, hoveredEvolutionKey, season.totalRounds]);

  // Round-by-round trajectory R0 -> Final for clicked driver / constructor
  const { trajectoryData, trajectoryYMax, trajectoryTicks } = useMemo(() => {
    if (!activeEntityKey) {
      return {
        trajectoryData: [] as TrajectoryPoint[],
        trajectoryYMax: 100,
        trajectoryTicks: [0, 5, 10, 15, 20],
      };
    }
    let maxY = 50;
    const pts: TrajectoryPoint[] = activeCheckpoints.map((cp) => {
      const list = mode === 'wdc' ? cp.wdc : cp.wcc;
      const match = list.find((r) => getEntityKey(r, mode) === activeEntityKey);
      if (!match) {
        return {
          round: cp.round,
          afterEvent: cp.afterEvent,
          ytdPoints: null,
          pointsP50: null,
          pointsHdiLow: null,
          pointsHdiHigh: null,
          pointsP25: null,
          pointsP75: null,
          hdiRange: [null, null],
          pChampionPct: null,
          pTop3Pct: null,
          expectedFinalRank: null,
          actualFinalPoints: activeEntityRow?.actualFinalPoints ?? null,
        };
      }
      maxY = Math.max(maxY, match.pointsHdiHigh, match.actualFinalPoints, match.pointsP50);
      return {
        round: cp.round,
        afterEvent: cp.afterEvent,
        ytdPoints: match.ytdPoints,
        pointsP50: match.pointsP50,
        pointsHdiLow: match.pointsHdiLow,
        pointsHdiHigh: match.pointsHdiHigh,
        pointsP25: match.pointsP25,
        pointsP75: match.pointsP75,
        hdiRange: [match.pointsHdiLow, match.pointsHdiHigh],
        pChampionPct: Number((match.pChampion * 100).toFixed(1)),
        pTop3Pct: Number((match.pTop3 * 100).toFixed(1)),
        expectedFinalRank: match.expectedFinalRank,
        actualFinalPoints: match.actualFinalPoints,
      };
    });

    const ticks = [0, 5, 10, 15, 20, season.totalRounds].filter(
      (v, idx, arr) => v <= season.totalRounds && arr.indexOf(v) === idx
    );
    return {
      trajectoryData: pts,
      trajectoryYMax: Math.ceil(maxY / 50) * 50,
      trajectoryTicks: ticks,
    };
  }, [activeCheckpoints, mode, activeEntityKey, activeEntityRow, season.totalRounds]);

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
    const primary = rows.find((r) => r.model === PRIMARY_CHAMPIONSHIP_MODEL);
    const hier = rows.find((r) => r.model === 'attrition_hierarchical_correlated');
    const naive = rows.find((r) => r.model === 'naive_ytd_pace');
    return { targetRound, primary, hier, naive };
  }, [selectedYear, mode, activeCheckpoint.round, isFinal, season.totalRounds]);

  const calibrationTicks = useMemo(() => {
    const lastRound = Math.max(0, season.totalRounds - 1);
    return [0, 5, 10, 15, 20, lastRound].filter(
      (v, idx, arr) => v <= lastRound && arr.indexOf(v) === idx
    );
  }, [season.totalRounds]);

  const summaryData = f1Data.championship.backtestSummary;
  const execSummary = f1Data.championship.executiveSummary;
  const postTesting = f1Data.championship.postTesting;
  const selectedYearTestingRows = useMemo(
    () => postTesting?.testingByYear[String(selectedYear)] ?? [],
    [postTesting, selectedYear]
  );
  const testingExactRankCount = useMemo(
    () => selectedYearTestingRows.filter((r) => r.rank === r.actualWccRank).length,
    [selectedYearTestingRows]
  );
  const metricMeta = CURVE_METRIC_META[curveMetric];

  const wdcPrimaryDyn = summaryData.primary_2023_2025.wdc.find(
    (r) => r.model === 'dynamic_rpl_championship'
  );
  const wdcPrimaryHier = summaryData.primary_2023_2025.wdc.find(
    (r) => r.model === 'attrition_hierarchical_correlated'
  );
  const wdcPrimaryNaive = summaryData.primary_2023_2025.wdc.find(
    (r) => r.model === 'naive_ytd_pace'
  );
  const wccPrimaryDyn = summaryData.primary_2023_2025.wcc.find(
    (r) => r.model === 'dynamic_rpl_championship'
  );
  const wccPrimaryHier = summaryData.primary_2023_2025.wcc.find(
    (r) => r.model === 'attrition_hierarchical_correlated'
  );
  const wccPrimaryNaive = summaryData.primary_2023_2025.wcc.find(
    (r) => r.model === 'naive_ytd_pace'
  );
  const wdc26Dyn = summaryData.stress_2026.wdc.find(
    (r) => r.model === 'dynamic_rpl_championship'
  );
  const wdc26Hier = summaryData.stress_2026.wdc.find(
    (r) => r.model === 'attrition_hierarchical_correlated'
  );
  const wcc26Dyn = summaryData.stress_2026.wcc.find(
    (r) => r.model === 'dynamic_rpl_championship'
  );
  const wcc26Hier = summaryData.stress_2026.wcc.find(
    (r) => r.model === 'attrition_hierarchical_correlated'
  );
  const wdcBrierCutPct =
    wdcPrimaryDyn && wdcPrimaryHier && wdcPrimaryHier.brierChampion > 0
      ? Math.round((1 - wdcPrimaryDyn.brierChampion / wdcPrimaryHier.brierChampion) * 100)
      : 54;
  const wccLogLossCutPct =
    wccPrimaryDyn && wccPrimaryHier && wccPrimaryHier.loglossChampion > 0
      ? Math.round((1 - wccPrimaryDyn.loglossChampion / wccPrimaryHier.loglossChampion) * 100)
      : 42;

  const activePhaseBreakdown = useMemo(
    () =>
      mode === 'wdc'
        ? execSummary.wdcByPhase[execSplit]
        : execSummary.wccByPhase[execSplit],
    [execSummary, mode, execSplit]
  );

  const r0CalloutRows = useMemo(() => {
    const sortByOrder = (rows: ChampionshipMetricRow[]) =>
      [...rows].sort(
        (a, b) => CURVE_MODELS.indexOf(a.model) - CURVE_MODELS.indexOf(b.model)
      );
    if (execSplit === 'primary_2023_2025') {
      return {
        wdc: sortByOrder(execSummary.wdcPrimaryR0),
        wcc: sortByOrder(execSummary.wccPrimaryR0),
      };
    }
    return {
      wdc: sortByOrder(execSummary.wdcByPhase.stress_2026.r0),
      wcc: sortByOrder(execSummary.wccByPhase.stress_2026.r0),
    };
  }, [execSummary, execSplit]);

  const contenderName = (r: ChampionshipStandingsForecastRow | undefined) => {
    if (!r) return '—';
    return mode === 'wdc' ? (r.driver ?? r.team) : r.team;
  };

  // Interactive Friends' League R0 comparison state
  const compareKey = `${selectedYear}:${mode}`;
  const compareDraft = compareDraftByKey[compareKey] ?? '';
  const setCompareDraft = (next: string) => {
    setCompareDraftByKey((prev) => ({ ...prev, [compareKey]: next }));
  };

  const compareRoster = useMemo(
    () => buildRosterFromR0(mode === 'wdc' ? r0Checkpoint.wdc : r0Checkpoint.wcc, mode),
    [r0Checkpoint, mode]
  );
  const parsedCompare = useMemo(
    () => parsePredictionLines(compareDraft, compareRoster, mode),
    [compareDraft, compareRoster, mode]
  );
  const fuzzyMatches = useMemo(
    () => parsedCompare.lines.filter((l) => l.status === 'matched' && l.matchKind === 'fuzzy'),
    [parsedCompare.lines]
  );
  const compareResult = useMemo(
    () => scoreHeadToHead(parsedCompare.matchedEntries, compareRoster.length),
    [parsedCompare.matchedEntries, compareRoster.length]
  );
  const compareComplete =
    parsedCompare.matchedEntries.length === compareRoster.length &&
    parsedCompare.unmatchedLines.length === 0 &&
    parsedCompare.duplicateLines.length === 0;
  const hasCompareIssues =
    parsedCompare.unmatchedLines.length > 0 || parsedCompare.duplicateLines.length > 0;
  const modelR0Champion = useMemo(
    () =>
      compareRoster.find((e) => e.modelR0Rank === 1) ?? compareRoster[0],
    [compareRoster]
  );
  const handleCopyModelR0 = () => {
    const text = formatModelOrderText(compareRoster, mode);
    setCompareDraft(text);
    try {
      if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
        void navigator.clipboard.writeText(text).catch(() => {});
      }
    } catch {
      // Clipboard optional in non-HTTPS / jsdom environments
    }
  };

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6">
      {/* Editorial Hero Header */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="space-y-1.5">
            <p className="text-[11px] font-bold tracking-[0.14em] text-accent uppercase">
              {availableYears[0]}–{availableYears[availableYears.length - 1]} · Season Forecasts
            </p>
            <h1 className="text-[28px] leading-[1.12] font-bold tracking-[-0.025em] text-ink-primary sm:text-[36px]">
              Championship Tracker
            </h1>
            <p className="editorial-measure text-[15px] leading-relaxed text-ink-secondary">
              Projected final standings from round-by-round Bayesian season simulations, compared
              against actual results.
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
                onClick={() => {
                  setMode(mKey);
                  setSelectedEntityId(null);
                  setHoveredEvolutionKey(null);
                }}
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

        {/* Clean Control Bar: Season Pills, Prior Toggle & Checkpoint Scrubber */}
        <div className="space-y-3 rounded-2xl border border-hairline bg-surface px-4 py-3.5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
              <div className="flex items-center gap-2">
                <span className="text-[11px] font-semibold tracking-wider text-ink-tertiary uppercase">
                  Season
                </span>
                <div
                  role="radiogroup"
                  aria-label="Championship season"
                  className="inline-flex items-center gap-0.5 rounded-full border border-hairline bg-surface-subtle p-1"
                >
                  {availableYears.map((yr) => {
                    const active = yr === selectedYear;
                    return (
                      <button
                        key={yr}
                        type="button"
                        role="radio"
                        aria-checked={active}
                        onClick={() => {
                          setSelectedYear(yr);
                          setSelectedRound(0);
                          setSelectedEntityId(null);
                          setHoveredEvolutionKey(null);
                          setExecSplit(yr === 2026 ? 'stress_2026' : 'primary_2023_2025');
                        }}
                        className={`rounded-full px-3 py-1 text-[12.5px] font-semibold tabular-nums transition-colors ${
                          active
                            ? 'bg-accent-fill text-white shadow-xs'
                            : 'text-ink-secondary hover:text-ink-primary'
                        }`}
                      >
                        {yr}
                      </button>
                    );
                  })}
                </div>
              </div>

              {hasPostTestingCheckpoints && (
                <div className="flex items-center gap-2">
                  <span className="text-[11px] font-semibold tracking-wider text-ink-tertiary uppercase">
                    Prior
                  </span>
                  <div
                    role="radiogroup"
                    aria-label="Testing prior mode"
                    className="inline-flex items-center gap-0.5 rounded-full border border-hairline bg-surface-subtle p-1"
                  >
                    {(
                      [
                        ['pre', 'Pre-Testing'],
                        ['post', 'Post-Testing'],
                      ] as const
                    ).map(([tKey, label]) => {
                      const active = testingMode === tKey;
                      return (
                        <button
                          key={tKey}
                          type="button"
                          role="radio"
                          aria-checked={active}
                          onClick={() => setTestingMode(tKey)}
                          className={`rounded-full px-3 py-1 text-[12.5px] font-semibold whitespace-nowrap transition-colors ${
                            active
                              ? 'bg-accent-fill text-white shadow-xs'
                              : 'text-ink-secondary hover:text-ink-primary'
                          }`}
                        >
                          {label}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>

            <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5 tabular-nums">
              <span className="text-[13.5px] font-bold text-ink-primary">
                {formatCheckpointLabel(
                  activeCheckpoint.round,
                  season.totalRounds,
                  isPostTestingActive
                )}{' '}
                · {activeCheckpoint.afterEvent}
              </span>
              <span className="text-[11.5px] text-ink-tertiary">
                {isFinal
                  ? 'Season Complete · 0 rounds remaining'
                  : `${remainingRounds} ${remainingRounds === 1 ? 'round' : 'rounds'} remaining`}{' '}
                · {season.sprintRounds.length} sprints ·{' '}
                {season.hasFastestLapPoint ? 'FL +1' : 'No FL'}
              </span>
            </div>
          </div>

          {/* Every-Round Checkpoint Slider (r = 0..totalRounds) + Steppers + Quick Jumps */}
          <div className="flex flex-col gap-2.5 border-t border-hairline/70 pt-2.5 sm:flex-row sm:items-center">
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                aria-label="Previous round"
                disabled={activeCheckpoint.round <= 0}
                onClick={() => setSelectedRound(Math.max(0, activeCheckpoint.round - 1))}
                className="inline-flex items-center gap-1 rounded-full border border-hairline bg-surface-subtle px-2.5 py-1 text-[11.5px] font-semibold text-ink-primary transition-colors hover:border-accent disabled:cursor-not-allowed disabled:opacity-40"
              >
                <ChevronLeft size={13} aria-hidden="true" />
                Prev
              </button>
              <button
                type="button"
                aria-label="Next round"
                disabled={activeCheckpoint.round >= season.totalRounds}
                onClick={() =>
                  setSelectedRound(Math.min(season.totalRounds, activeCheckpoint.round + 1))
                }
                className="inline-flex items-center gap-1 rounded-full border border-hairline bg-surface-subtle px-2.5 py-1 text-[11.5px] font-semibold text-ink-primary transition-colors hover:border-accent disabled:cursor-not-allowed disabled:opacity-40"
              >
                Next
                <ChevronRight size={13} aria-hidden="true" />
              </button>
            </div>

            <label className="flex min-w-0 flex-1 items-center gap-2.5">
              <span className="sr-only">Round checkpoint scrubber</span>
              <span className="text-[11px] font-semibold text-ink-tertiary tabular-nums">
                {r0Badge}
              </span>
              <input
                type="range"
                aria-label="Round checkpoint scrubber"
                min={0}
                max={season.totalRounds}
                step={1}
                value={activeCheckpoint.round}
                onChange={(e) => setSelectedRound(Number(e.target.value))}
                className="h-1.5 w-full cursor-pointer"
              />
              <span className="text-[11px] font-semibold text-ink-tertiary tabular-nums">
                R{season.totalRounds}
              </span>
            </label>

            <div className="flex items-center gap-1.5">
              {(
                [
                  [isPostTestingActive ? 'R0+' : 'R0', 0],
                  ['Mid', midRound],
                  ['Final', season.totalRounds],
                ] as const
              ).map(([pillLabel, targetRound]) => {
                const isActive = activeCheckpoint.round === targetRound;
                return (
                  <button
                    key={pillLabel}
                    type="button"
                    onClick={() => setSelectedRound(targetRound)}
                    aria-pressed={isActive}
                    className={`rounded-full border px-2.5 py-1 text-[11.5px] font-semibold tabular-nums transition-colors ${
                      isActive
                        ? 'border-accent bg-accent-fill text-white'
                        : 'border-hairline bg-surface-subtle text-ink-secondary hover:text-ink-primary'
                    }`}
                  >
                    {pillLabel}
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </section>

      {/* KPI Strip: Predictions vs. Truth & Error */}
      <section aria-label="Championship checkpoint summary" className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <div className="rounded-2xl border border-hairline bg-surface p-4">
          <div className="flex items-center justify-between text-[12px] font-medium text-ink-secondary">
            <span>Projected Favorite</span>
            <Trophy size={15} className="text-accent" aria-hidden="true" />
          </div>
          <div className="mt-2 flex flex-wrap items-baseline gap-2 tabular-nums">
            <span className="text-[24px] font-bold tracking-tight text-ink-primary">
              {contenderName(topContender)}
            </span>
            {topContender && (
              <span className="rounded-full bg-accent/10 px-2 py-0.5 text-[11.5px] font-bold text-accent">
                {formatPct(topContender.pChampion)} Title
              </span>
            )}
          </div>
          <p className="mt-1 text-[12px] text-ink-tertiary tabular-nums">
            Proj {topContender?.expectedFinalPoints.toFixed(1) ?? '—'} pts · 68% HDI{' '}
            {topContender
              ? `${Math.round(topContender.pointsHdiLow)}–${Math.round(topContender.pointsHdiHigh)}`
              : '—'}
          </p>
        </div>

        <div className="rounded-2xl border border-hairline bg-surface p-4">
          <div className="flex items-center justify-between text-[12px] font-medium text-ink-secondary">
            <span>Actual Champion</span>
            <Award size={15} className="text-regime-fast" aria-hidden="true" />
          </div>
          <div className="mt-2 flex flex-wrap items-baseline gap-2 tabular-nums">
            <span className="text-[24px] font-bold tracking-tight text-ink-primary">
              {contenderName(actualChampion)}
            </span>
            {actualChampion &&
              topContender &&
              actualChampion.lineageId === topContender.lineageId &&
              (mode === 'wcc' || actualChampion.driver === topContender.driver) && (
                <span className="rounded-full bg-regime-fast-bg px-2 py-0.5 text-[11px] font-semibold text-regime-fast">
                  Exact Hit
                </span>
              )}
          </div>
          <p className="mt-1 text-[12px] text-ink-tertiary tabular-nums">
            Realized {actualChampion ? `${Math.round(actualChampion.actualFinalPoints)} pts` : '—'} ·{' '}
            {actualChampion ? `${formatPct(actualChampion.pChampion)} odds at checkpoint` : ''}
          </p>
        </div>

        <div className="rounded-2xl border border-hairline bg-surface p-4">
          <div className="flex items-center justify-between text-[12px] font-medium text-ink-secondary">
            <span>Ranking Error</span>
            <TrendingUp size={15} className="text-ink-secondary" aria-hidden="true" />
          </div>
          <div className="mt-2 flex flex-wrap items-baseline gap-2 tabular-nums">
            <span className="text-[24px] font-bold tracking-tight text-ink-primary">
              {standingsRankMetrics.posSumErr}
            </span>
            <span className="text-[12px] font-medium text-ink-secondary">Pos Sum Err</span>
          </div>
          <p className="mt-1 text-[12px] text-ink-tertiary tabular-nums">
            MAE {standingsRankMetrics.posMae.toFixed(2)} · {standingsRankMetrics.exactHits}/
            {standingsRankMetrics.n} exact
            {!isFinal && activeRoundCurveSnapshot.naive
              ? ` · vs Naive ${activeRoundCurveSnapshot.naive.posErrorSum.toFixed(0)}`
              : ''}
          </p>
        </div>
      </section>

      {/* Projected Final Standings Table */}
      <section className="overflow-hidden rounded-2xl border border-hairline bg-surface">
        <div className="border-b border-hairline px-5 py-3.5">
          <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
            Projected Final {mode === 'wdc' ? 'Drivers’ (WDC)' : 'Constructors’ (WCC)'} Standings
          </h2>
          <p className="mt-0.5 text-[12.5px] text-ink-secondary">
            {selectedYear} ·{' '}
            {activeCheckpoint.round === 0
              ? isPostTestingActive
                ? 'Post-Testing (R0+)'
                : 'Pre-Testing (R0)'
              : `${formatCheckpointLabel(activeCheckpoint.round, season.totalRounds, isPostTestingActive)} (${activeCheckpoint.afterEvent})`}{' '}
            · Click any row to trace season progression.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-[12.5px]">
            <thead>
              <tr className="border-b border-hairline bg-surface-subtle/60 text-[10.5px] font-semibold tracking-wider whitespace-nowrap text-ink-tertiary uppercase">
                <th
                  aria-sort="ascending"
                  className="min-w-[92px] bg-accent/[0.045] px-4 py-2.5 text-ink-primary"
                  title="Projected finishing position ordered by simulated mean rank (shown muted below)"
                >
                  <span className="inline-flex items-center gap-1">
                    <span>Proj. Pos</span>
                    <span className="text-[11px] leading-none text-accent" aria-hidden="true">
                      ↑
                    </span>
                  </span>
                </th>
                <th className="px-3 py-2.5">{mode === 'wdc' ? 'Driver' : 'Constructor'}</th>
                <th
                  className="min-w-[200px] px-3 py-2.5 font-medium"
                  title="Secondary context: simulated mean final points & 68% Highest Density Interval (≈ ±1σ) around P50 median · Hover cells for IQR (P25–P75). High-variance contenders can hold higher mean points with a worse mean rank."
                >
                  Proj. Pts · 68% HDI
                </th>
                <th className="px-3 py-2.5 text-right">YTD</th>
                <th className="px-3 py-2.5 text-right">Title %</th>
                <th className="px-3 py-2.5 text-right">Top-3 %</th>
                <th className="px-4 py-2.5 text-right">Actual</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline/60 whitespace-nowrap tabular-nums">
              {standingsRows.map((row, idx) => {
                const projRank = idx + 1;
                const ytdPct = Math.min(100, Math.max(0, (row.ytdPoints / pointsScaleMax) * 100));
                const hdiLowPct = Math.min(
                  100,
                  Math.max(0, (row.pointsHdiLow / pointsScaleMax) * 100)
                );
                const p50Pct = Math.min(100, Math.max(0, (row.pointsP50 / pointsScaleMax) * 100));
                const hdiHighPct = Math.min(
                  100,
                  Math.max(0, (row.pointsHdiHigh / pointsScaleMax) * 100)
                );
                const bandWidth = Math.max(1.5, hdiHighPct - hdiLowPct);
                const rankDelta = projRank - row.actualFinalRank;
                const isTitleContender = row.pChampion >= 0.01;
                const entityKey = getEntityKey(row, mode);
                const isTraced = entityKey === activeEntityKey;
                const posAccentClass =
                  projRank === 1
                    ? 'bg-regime-medium-bg text-regime-medium'
                    : projRank === 2
                      ? 'bg-ink-secondary/14 text-ink-primary'
                      : projRank === 3
                        ? 'bg-[#8A4E24]/10 text-[#8A4E24] dark:bg-[#E2A16F]/14 dark:text-[#E2A16F]'
                        : 'text-ink-primary';

                return (
                  <tr
                    key={`${entityKey}-${row.lineageId}`}
                    onClick={() => setSelectedEntityId(entityKey)}
                    className={`cursor-pointer transition-colors hover:bg-surface-subtle/80 ${
                      isTraced ? 'bg-accent/8' : ''
                    }`}
                  >
                    <td
                      className={`px-4 py-2.5 ${isTraced ? '' : 'bg-accent/[0.025]'}`}
                      title={`Projected P${projRank} · Simulated mean rank ${row.expectedFinalRank.toFixed(2)} (primary sort key, ascending)`}
                    >
                      <div className="flex flex-col items-start gap-0.5 leading-none">
                        <span
                          className={`inline-flex items-center rounded-md px-1.5 py-0.5 text-[15px] font-bold tracking-tight tabular-nums ${posAccentClass}`}
                        >
                          P{projRank}
                        </span>
                        <span className="px-1.5 font-mono text-[10.5px] leading-tight text-ink-tertiary tabular-nums">
                          avg {row.expectedFinalRank.toFixed(2)}
                        </span>
                      </div>
                    </td>
                    <td className="px-3 py-2.5">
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
                        {isTraced && (
                          <span className="rounded-full bg-accent-fill px-1.5 py-0.2 text-[9.5px] font-bold text-white">
                            Tracing
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-3 py-2.5">
                      <div
                        className="space-y-1 transition-opacity"
                        title={`Expected: ${row.expectedFinalPoints.toFixed(1)} pts · P50: ${Math.round(row.pointsP50)} pts · 68% HDI (±1σ): ${Math.round(row.pointsHdiLow)}–${Math.round(row.pointsHdiHigh)} · IQR (P25–P75): ${Math.round(row.pointsP25)}–${Math.round(row.pointsP75)}`}
                      >
                        <div className="flex items-baseline justify-between gap-2 tabular-nums">
                          <span className="text-[12px] font-normal text-ink-secondary">
                            {row.expectedFinalPoints.toFixed(1)}{' '}
                            <span className="text-[10px] text-ink-tertiary">pts</span>
                          </span>
                          <span className="text-[10.5px] text-ink-tertiary">
                            {Math.round(row.pointsHdiLow)}–{Math.round(row.pointsHdiHigh)}
                          </span>
                        </div>
                        <div className="relative flex h-1.5 w-full items-center rounded-full bg-surface-subtle opacity-70">
                          {ytdPct > 0 && (
                            <div
                              style={{ width: `${ytdPct.toFixed(1)}%` }}
                              className="absolute inset-y-0 left-0 rounded-l-full bg-ink-tertiary/18"
                            />
                          )}
                          <div
                            style={{
                              left: `${hdiLowPct.toFixed(1)}%`,
                              width: `${bandWidth.toFixed(1)}%`,
                            }}
                            className={`absolute inset-y-0 rounded-full ${
                              isTraced || projRank === 1
                                ? 'bg-accent/42'
                                : 'bg-ink-secondary/30'
                            }`}
                          />
                          <div
                            style={{ left: `${p50Pct.toFixed(1)}%` }}
                            className="absolute h-2 w-2 -translate-x-1/2 rounded-full border border-surface bg-ink-secondary"
                          />
                        </div>
                      </div>
                    </td>
                    <td className="px-3 py-2.5 text-right text-[12px] font-normal text-ink-secondary tabular-nums">
                      {Math.round(row.ytdPoints)}
                    </td>
                    <td className="px-3 py-2.5 text-right">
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
                    <td className="px-3 py-2.5 text-right text-ink-secondary">
                      {formatPct(row.pTop3)}
                    </td>
                    <td
                      className="px-4 py-2.5 text-right"
                      title={`Actual final: ${Math.round(row.actualFinalPoints)} pts (P${row.actualFinalRank}) · Δ vs Proj. Pos P${projRank}: ${rankDelta === 0 ? 'exact match' : rankDelta > 0 ? `+${rankDelta}` : rankDelta}`}
                    >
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

      {/* Whole-Grid Season Evolution (R0 -> Final): Title Odds (%) vs Projected Final Position Bump Chart */}
      <section className="min-w-0 rounded-2xl border border-hairline bg-surface p-5">
        <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
          <div className="space-y-1">
            <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
              Whole-Grid Season Evolution ({r0Badge} → Final)
            </h2>
            <p className="text-[12px] text-ink-secondary">
              {gridEvolutionMode === 'title_odds'
                ? `${selectedYear} ${mode.toUpperCase()} title contenders (${evolution.titleContenders.length} with peak ≥ 2% odds) across all ${season.totalRounds} rounds. Click any contender to focus.`
                : mode === 'wcc'
                  ? `All ${evolution.bumpEntities.length} constructors' projected final standing trajectories from R0 to Final. Hover or click any team to focus.`
                  : `${gridScope === 'top10' ? 'Top 10' : 'Full grid'} drivers' projected final standing trajectories (Top 5 + selected highlighted). Click any line or chip to focus.`}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {gridEvolutionMode === 'position' && mode === 'wdc' && (
              <div
                role="radiogroup"
                aria-label="Whole-grid scope"
                className="inline-flex rounded-full border border-hairline bg-surface-subtle p-0.5 text-[11.5px] font-semibold"
              >
                {(
                  [
                    ['top10', 'Top 10'],
                    ['full', 'Full Grid'],
                  ] as const
                ).map(([sKey, label]) => (
                  <button
                    key={sKey}
                    type="button"
                    role="radio"
                    aria-checked={gridScope === sKey}
                    onClick={() => setGridScope(sKey)}
                    className={`rounded-full px-2.5 py-1 transition-colors ${
                      gridScope === sKey
                        ? 'bg-accent-fill text-white'
                        : 'text-ink-secondary hover:text-ink-primary'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            )}

            <div
              role="radiogroup"
              aria-label="Whole-grid evolution mode"
              className="inline-flex rounded-full border border-hairline bg-surface-subtle p-0.5 text-[11.5px] font-semibold"
            >
              {(
                [
                  ['title_odds', 'Title Probability (%)'],
                  ['position', 'Projected Final Position'],
                ] as const
              ).map(([eKey, label]) => (
                <button
                  key={eKey}
                  type="button"
                  role="radio"
                  aria-checked={gridEvolutionMode === eKey}
                  onClick={() => setGridEvolutionMode(eKey)}
                  className={`rounded-full px-3 py-1 transition-colors ${
                    gridEvolutionMode === eKey
                      ? 'bg-accent-fill text-white'
                      : 'text-ink-secondary hover:text-ink-primary'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="h-72 w-full sm:h-80">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart
              data={evolution.chartRows}
              margin={{ top: 18, right: 92, left: -6, bottom: 4 }}
            >
              <CartesianGrid
                strokeDasharray="3 3"
                stroke="var(--color-hairline)"
                opacity={0.45}
              />
              <XAxis
                dataKey="round"
                ticks={evolution.roundTicks}
                tickFormatter={(v) => `R${v}`}
                tick={{ fontSize: 11, fill: 'var(--color-ink-secondary)' }}
              />
              {gridEvolutionMode === 'title_odds' ? (
                <YAxis
                  domain={[0, 100]}
                  tickFormatter={(v) => `${v}%`}
                  tick={{ fontSize: 11, fill: 'var(--color-ink-secondary)' }}
                />
              ) : (
                <YAxis
                  reversed
                  domain={[1, evolution.bumpMaxRank]}
                  allowDecimals={false}
                  ticks={evolution.bumpTicks}
                  tickFormatter={(v) => `P${v}`}
                  tick={{ fontSize: 11, fill: 'var(--color-ink-secondary)' }}
                />
              )}
              <Tooltip
                content={
                  <EvolutionTooltip
                    evolutionMode={gridEvolutionMode}
                    entities={
                      gridEvolutionMode === 'title_odds'
                        ? evolution.titleContenders
                        : evolution.bumpEntities
                    }
                    snapshotsByRound={evolution.snapshotsByRound}
                    focusedKey={hoveredEvolutionKey ?? selectedEntityId}
                  />
                }
              />
              <ReferenceLine
                x={activeCheckpoint.round}
                stroke="var(--color-ink-secondary)"
                strokeDasharray="3 3"
                strokeWidth={1.5}
                label={{
                  value: `R${activeCheckpoint.round}`,
                  position: 'top',
                  fontSize: 11,
                  fill: 'var(--color-ink-primary)',
                  fontWeight: 700,
                }}
              />
              {(gridEvolutionMode === 'title_odds'
                ? evolution.titleContenders
                : evolution.bumpEntities
              ).map((ent) => {
                const focusTarget = hoveredEvolutionKey ?? selectedEntityId;
                const isExplicitFocus = focusTarget === ent.key;
                const isTop5 = evolution.top5Keys.has(ent.key);

                let strokeOpacity = 1;
                let strokeWidth = 2;

                if (gridEvolutionMode === 'title_odds') {
                  if (focusTarget) {
                    strokeOpacity = isExplicitFocus ? 1 : 0.25;
                    strokeWidth = isExplicitFocus ? 3 : 1.75;
                  } else {
                    strokeOpacity = ent.lastPct >= 1 || ent.peakPChampion >= 0.08 ? 0.95 : 0.65;
                    strokeWidth = ent.lastPct >= 1 ? 2.5 : 1.9;
                  }
                } else if (mode === 'wcc') {
                  if (focusTarget) {
                    strokeOpacity = isExplicitFocus ? 1 : 0.2;
                    strokeWidth = isExplicitFocus ? 3 : 1.75;
                  } else {
                    strokeOpacity = 0.9;
                    strokeWidth = 2.1;
                  }
                } else {
                  if (hoveredEvolutionKey) {
                    strokeOpacity = isExplicitFocus ? 1 : isTop5 ? 0.4 : 0.22;
                    strokeWidth = isExplicitFocus ? 3 : 1.6;
                  } else if (selectedEntityId) {
                    strokeOpacity = isExplicitFocus ? 1 : isTop5 ? 0.85 : 0.35;
                    strokeWidth = isExplicitFocus ? 3 : isTop5 ? 2.1 : 1.5;
                  } else {
                    strokeOpacity = isTop5 ? 0.95 : 0.35;
                    strokeWidth = isTop5 ? 2.3 : 1.5;
                  }
                }

                const showRightLabel =
                  gridEvolutionMode === 'title_odds'
                    ? evolution.directLabelTitleKeys.has(ent.key)
                    : mode === 'wcc' || gridScope === 'top10'
                      ? true
                      : isTop5 || isExplicitFocus;

                const dataKey =
                  gridEvolutionMode === 'title_odds' ? `odds_${ent.key}` : `rank_${ent.key}`;

                return (
                  <Line
                    key={`${gridEvolutionMode}-${ent.key}`}
                    type="monotone"
                    dataKey={dataKey}
                    name={ent.shortLabel}
                    stroke={ent.color}
                    strokeWidth={strokeWidth}
                    strokeOpacity={strokeOpacity}
                    strokeDasharray={ent.dash}
                    connectNulls={false}
                    isAnimationActive={false}
                    activeDot={{
                      r: 4.5,
                      fill: ent.color,
                      stroke: 'var(--color-surface)',
                      strokeWidth: 1.5,
                      onClick: () => setSelectedEntityId(ent.key),
                    }}
                    dot={(dotProps) => {
                      const { cx, cy, payload } = dotProps;
                      if (
                        !showRightLabel ||
                        typeof cx !== 'number' ||
                        typeof cy !== 'number' ||
                        !payload ||
                        payload.round !== ent.lastRound
                      ) {
                        return <g key={`empty-${ent.key}-${payload?.round ?? 'x'}`} />;
                      }
                      const rightText =
                        gridEvolutionMode === 'title_odds'
                          ? `${ent.shortLabel} ${ent.lastPct.toFixed(0)}%`
                          : `P${ent.lastRank} ${ent.shortLabel}`;
                      return (
                        <g
                          key={`end-${ent.key}`}
                          style={{ cursor: 'pointer' }}
                          onClick={() => setSelectedEntityId(ent.key)}
                        >
                          <circle
                            cx={cx}
                            cy={cy}
                            r={isExplicitFocus ? 3.8 : 2.8}
                            fill={ent.color}
                            opacity={Math.max(0.7, strokeOpacity)}
                          />
                          <text
                            x={cx + 7}
                            y={cy + 3.5}
                            fontSize={isExplicitFocus ? 11 : 10}
                            fontWeight={isExplicitFocus || isTop5 ? 700 : 600}
                            fill="var(--color-ink-primary)"
                            opacity={Math.max(0.65, strokeOpacity)}
                          >
                            {rightText}
                          </text>
                        </g>
                      );
                    }}
                    onMouseEnter={() => setHoveredEvolutionKey(ent.key)}
                    onMouseLeave={() => setHoveredEvolutionKey(null)}
                    onClick={() => setSelectedEntityId(ent.key)}
                  />
                );
              })}
            </LineChart>
          </ResponsiveContainer>
        </div>

        {/* Interactive Legend Strip Synced with Standings & Trajectory */}
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-hairline/70 pt-3">
          <div className="flex flex-wrap items-center gap-1.5">
            {(gridEvolutionMode === 'title_odds'
              ? evolution.titleContenders
              : evolution.bumpEntities
            ).map((ent) => {
              const isSelected = selectedEntityId === ent.key;
              const isHovered = hoveredEvolutionKey === ent.key;
              return (
                <button
                  key={`leg-${ent.key}`}
                  type="button"
                  onMouseEnter={() => setHoveredEvolutionKey(ent.key)}
                  onMouseLeave={() => setHoveredEvolutionKey(null)}
                  onClick={() => setSelectedEntityId(isSelected ? null : ent.key)}
                  className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold tabular-nums transition-colors ${
                    isSelected
                      ? 'border-accent bg-accent/12 text-ink-primary'
                      : isHovered
                        ? 'border-ink-tertiary bg-surface-subtle text-ink-primary'
                        : 'border-hairline bg-surface-subtle/60 text-ink-secondary hover:text-ink-primary'
                  }`}
                >
                  <svg width="14" height="4" aria-hidden="true">
                    <line
                      x1="0"
                      y1="2"
                      x2="14"
                      y2="2"
                      stroke={ent.color}
                      strokeWidth="2.5"
                      strokeDasharray={ent.dash}
                    />
                  </svg>
                  <span>{ent.shortLabel}</span>
                  <span className="text-ink-tertiary">
                    {gridEvolutionMode === 'title_odds'
                      ? `${ent.activePChampionPct.toFixed(0)}%`
                      : ent.activeRank < 99
                        ? `P${ent.activeRank}`
                        : `P${ent.lastRank}`}
                  </span>
                </button>
              );
            })}
          </div>
          {selectedEntityId && (
            <button
              type="button"
              onClick={() => setSelectedEntityId(null)}
              className="rounded-full border border-hairline bg-surface-subtle px-2.5 py-0.5 text-[11px] font-semibold text-ink-secondary hover:border-accent hover:text-ink-primary"
            >
              Clear focus
            </button>
          )}
        </div>
      </section>

      {/* Clickable Driver / Constructor Round-by-Round Progression Panel */}
      {activeEntityRow && (
        <section className="rounded-2xl border border-hairline bg-surface p-5">
          <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
            <div className="space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className="h-3.5 w-1.5 rounded-full"
                  style={{ backgroundColor: getTeamColor(activeEntityRow.team) }}
                  aria-hidden="true"
                />
                <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
                  Round-by-Round Forecast Progression ({r0Badge} → Final) ·{' '}
                  {contenderName(activeEntityRow)}
                </h2>
                {mode === 'wdc' && (
                  <span className="rounded-full border border-hairline bg-surface-subtle px-2.5 py-0.5 text-[11px] font-semibold text-ink-secondary">
                    {activeEntityRow.team}
                  </span>
                )}
              </div>
              <p className="text-[12px] text-ink-secondary">
                {trajMode === 'points'
                  ? `Shaded 68% HDI (≈ ±1σ) uncertainty fan narrowing around Projected P50 as realized YTD points accumulate toward Actual Final (${Math.round(activeEntityRow.actualFinalPoints)} pts).`
                  : `Sequential championship win (%) and top-3 (%) odds across all ${season.totalRounds} rounds (${selectedYear}).`}
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <select
                aria-label="Trace driver or constructor"
                value={activeEntityKey}
                onChange={(e) => setSelectedEntityId(e.target.value)}
                className="rounded-full border border-hairline bg-surface-subtle px-3 py-1 text-[12px] font-semibold text-ink-primary"
              >
                {standingsRows.map((r, i) => {
                  const key = getEntityKey(r, mode);
                  return (
                    <option key={key} value={key}>
                      P{i + 1} · {contenderName(r)}
                      {mode === 'wdc' ? ` (${r.team})` : ''}
                    </option>
                  );
                })}
              </select>

              <div
                role="radiogroup"
                aria-label="Progression chart mode"
                className="inline-flex rounded-full border border-hairline bg-surface-subtle p-0.5 text-[11.5px] font-semibold"
              >
                {(
                  [
                    ['points', 'Points & 68% HDI'],
                    ['odds', 'Title & Top-3 %'],
                  ] as const
                ).map(([mKey, label]) => (
                  <button
                    key={mKey}
                    type="button"
                    role="radio"
                    aria-checked={trajMode === mKey}
                    onClick={() => setTrajMode(mKey)}
                    className={`rounded-full px-3 py-1 transition-colors ${
                      trajMode === mKey
                        ? 'bg-accent-fill text-white'
                        : 'text-ink-secondary hover:text-ink-primary'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              {trajMode === 'points' ? (
                <ComposedChart
                  data={trajectoryData}
                  margin={{ top: 18, right: 16, left: -4, bottom: 4 }}
                >
                  <CartesianGrid
                    strokeDasharray="3 3"
                    stroke="var(--color-hairline)"
                    opacity={0.45}
                  />
                  <XAxis
                    dataKey="round"
                    ticks={trajectoryTicks}
                    tickFormatter={(v) => `R${v}`}
                    tick={{ fontSize: 11, fill: 'var(--color-ink-secondary)' }}
                  />
                  <YAxis
                    domain={[0, trajectoryYMax]}
                    tick={{ fontSize: 11, fill: 'var(--color-ink-secondary)' }}
                  />
                  <Tooltip content={<TrajectoryTooltip trajMode="points" />} />
                  <Area
                    type="monotone"
                    dataKey="hdiRange"
                    name="68% HDI (≈ ±1σ)"
                    stroke="none"
                    fill="#0071E3"
                    fillOpacity={0.2}
                    connectNulls={false}
                    isAnimationActive={false}
                  />
                  <ReferenceLine
                    y={activeEntityRow.actualFinalPoints}
                    stroke="#D97706"
                    strokeDasharray="5 4"
                    strokeWidth={1.5}
                  />
                  <ReferenceLine
                    x={activeCheckpoint.round}
                    stroke="var(--color-ink-secondary)"
                    strokeDasharray="3 3"
                    strokeWidth={1.5}
                    label={{
                      value: `R${activeCheckpoint.round}`,
                      position: 'top',
                      fontSize: 11,
                      fill: 'var(--color-ink-primary)',
                      fontWeight: 700,
                    }}
                  />
                  <Line
                    type="monotone"
                    dataKey="pointsP50"
                    name="Projected P50"
                    stroke="#0071E3"
                    strokeWidth={2.5}
                    dot={{ r: 2, fill: '#0071E3' }}
                    activeDot={{ r: 4 }}
                    connectNulls={false}
                    isAnimationActive={false}
                  />
                  <Line
                    type="stepAfter"
                    dataKey="ytdPoints"
                    name="Realized YTD Pts"
                    stroke="#059669"
                    strokeWidth={2}
                    strokeDasharray="4 2"
                    dot={false}
                    activeDot={{ r: 4 }}
                    connectNulls={false}
                    isAnimationActive={false}
                  />
                </ComposedChart>
              ) : (
                <LineChart
                  data={trajectoryData}
                  margin={{ top: 18, right: 16, left: -4, bottom: 4 }}
                >
                  <CartesianGrid
                    strokeDasharray="3 3"
                    stroke="var(--color-hairline)"
                    opacity={0.45}
                  />
                  <XAxis
                    dataKey="round"
                    ticks={trajectoryTicks}
                    tickFormatter={(v) => `R${v}`}
                    tick={{ fontSize: 11, fill: 'var(--color-ink-secondary)' }}
                  />
                  <YAxis
                    domain={[0, 100]}
                    tickFormatter={(v) => `${v}%`}
                    tick={{ fontSize: 11, fill: 'var(--color-ink-secondary)' }}
                  />
                  <Tooltip content={<TrajectoryTooltip trajMode="odds" />} />
                  <ReferenceLine
                    x={activeCheckpoint.round}
                    stroke="var(--color-ink-secondary)"
                    strokeDasharray="3 3"
                    strokeWidth={1.5}
                    label={{
                      value: `R${activeCheckpoint.round}`,
                      position: 'top',
                      fontSize: 11,
                      fill: 'var(--color-ink-primary)',
                      fontWeight: 700,
                    }}
                  />
                  <Line
                    type="monotone"
                    dataKey="pChampionPct"
                    name="Title %"
                    stroke="#0071E3"
                    strokeWidth={2.5}
                    dot={{ r: 2, fill: '#0071E3' }}
                    activeDot={{ r: 4 }}
                    connectNulls={false}
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="pTop3Pct"
                    name="Top-3 %"
                    stroke="#059669"
                    strokeWidth={2}
                    dot={false}
                    activeDot={{ r: 4 }}
                    connectNulls={false}
                    isAnimationActive={false}
                  />
                </LineChart>
              )}
            </ResponsiveContainer>
          </div>

          <div className="mt-2.5 flex flex-wrap items-center justify-center gap-x-5 gap-y-1.5 text-[11.5px] text-ink-secondary tabular-nums">
            {trajMode === 'points' ? (
              <>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-4 rounded-xs bg-[#0071E3]/25 border border-[#0071E3]/50" />
                  68% HDI (≈ ±1σ)
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-0.5 w-4 bg-[#0071E3]" />
                  Projected P50
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-0.5 w-4 border-t-2 border-dashed border-[#059669]" />
                  Realized YTD Pts
                </span>
                <span className="inline-flex items-center gap-1.5 font-semibold text-regime-medium">
                  <span className="h-0.5 w-4 border-t-2 border-dashed border-[#D97706]" />
                  Actual Final ({Math.round(activeEntityRow.actualFinalPoints)} pts)
                </span>
              </>
            ) : (
              <>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-0.5 w-4 bg-[#0071E3]" />
                  Title %
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-0.5 w-4 bg-[#059669]" />
                  Top-3 %
                </span>
              </>
            )}
            <span className="inline-flex items-center gap-1.5 text-ink-tertiary">
              <span className="h-3 w-0 border-l-2 border-dashed border-ink-secondary" />
              Selected R{activeCheckpoint.round}
            </span>
          </div>
        </section>
      )}

      {/* Collapsed-by-default "Friends' League · Compare Your Predictions" Accordion */}
      <section
        aria-label="Friends' League prediction comparison"
        className="min-w-0 scroll-mt-20 overflow-hidden rounded-2xl border border-hairline bg-surface"
      >
        <button
          type="button"
          onClick={() => setCompareExpanded((v) => !v)}
          aria-expanded={compareExpanded}
          className="flex w-full items-center justify-between gap-3 px-5 py-3.5 text-left transition-colors hover:bg-surface-subtle/40"
        >
          <div className="min-w-0 space-y-0.5">
            <div className="flex flex-wrap items-center gap-2">
              <p className="inline-flex items-center gap-1.5 text-[10.5px] font-bold tracking-[0.12em] text-accent uppercase">
                <Users size={12} className="shrink-0" aria-hidden="true" />
                Friends&apos; League · Compare Your Predictions
              </p>
              <span className="rounded-full border border-hairline bg-surface-subtle px-2 py-0.5 text-[10.5px] font-semibold text-ink-secondary tabular-nums">
                {selectedYear} · {mode.toUpperCase()} · {r0Badge}
              </span>
            </div>
            <h2 className="text-[15px] font-bold tracking-tight text-ink-primary">
              Head-to-Head vs. Dynamic Reverse-PL {r0Badge}
            </h2>
            <p className="text-[12px] text-ink-secondary">
              Paste or load a pre-season order to score head-to-head against the model and actual
              results
            </p>
          </div>

          <span className="inline-flex shrink-0 items-center gap-1 rounded-full border border-hairline bg-surface-subtle px-3 py-1 text-[12px] font-semibold whitespace-nowrap text-ink-secondary">
            {compareExpanded ? (
              <>
                Hide <ChevronDown size={14} aria-hidden="true" />
              </>
            ) : (
              <>
                Expand <ChevronRight size={14} aria-hidden="true" />
              </>
            )}
          </span>
        </button>

        {compareExpanded && (
          <div className="grid grid-cols-1 gap-5 border-t border-hairline px-5 py-4 lg:grid-cols-12">
            {/* Left Column: Comparison Target + Presets + Paste Box + Live Matcher Status */}
            <div className="min-w-0 space-y-3 lg:col-span-5">
              {hasPostTestingCheckpoints && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-hairline bg-surface-subtle/50 px-3 py-2">
                  <span className="text-[11px] font-semibold tracking-wider text-ink-tertiary uppercase">
                    Compare vs.
                  </span>
                  <div
                    role="radiogroup"
                    aria-label="Friends' League comparison target"
                    className="inline-flex items-center gap-0.5 rounded-full border border-hairline bg-surface p-0.5"
                  >
                    {(
                      [
                        ['pre', 'Pre-Testing (R0)'],
                        ['post', 'Post-Testing (R0+)'],
                      ] as const
                    ).map(([tKey, label]) => {
                      const active = testingMode === tKey;
                      return (
                        <button
                          key={tKey}
                          type="button"
                          role="radio"
                          aria-checked={active}
                          onClick={() => setTestingMode(tKey)}
                          className={`rounded-full px-2.5 py-1 text-[11.5px] font-semibold whitespace-nowrap transition-colors ${
                            active
                              ? 'bg-accent-fill text-white shadow-xs'
                              : 'text-ink-secondary hover:text-ink-primary'
                          }`}
                        >
                          {label}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              <div className="flex flex-wrap items-center gap-1.5">
                {selectedYear === 2026 &&
                  ROSS_2026_PRESETS.map((preset) => (
                    <button
                      key={preset.id}
                      type="button"
                      title={preset.shortNote}
                      onClick={() => {
                        setTestingMode(preset.testingMode);
                        setCompareDraft((mode === 'wdc' ? preset.wdc : preset.wcc).join('\n'));
                      }}
                      className={`rounded-full border px-2.5 py-1 text-[11.5px] font-semibold transition-colors ${
                        preset.id === 'list_b'
                          ? 'border-accent/40 bg-accent/10 text-accent hover:bg-accent/15'
                          : 'border-hairline bg-surface-subtle text-ink-primary hover:border-accent'
                      }`}
                    >
                      {preset.label}
                    </button>
                  ))}
                <button
                  type="button"
                  onClick={handleCopyModelR0}
                  className="inline-flex items-center gap-1 rounded-full border border-hairline bg-surface-subtle px-2.5 py-1 text-[11.5px] font-semibold text-ink-secondary transition-colors hover:border-accent hover:text-ink-primary"
                >
                  <ClipboardList size={12} aria-hidden="true" />
                  Copy Model {r0Badge} Order
                </button>
                {compareDraft.trim().length > 0 && (
                  <button
                    type="button"
                    onClick={() => setCompareDraft('')}
                    className="inline-flex items-center gap-1 rounded-full border border-hairline bg-surface px-2.5 py-1 text-[11.5px] font-semibold text-ink-tertiary transition-colors hover:border-ink-tertiary hover:text-ink-primary"
                  >
                    <RotateCcw size={11} aria-hidden="true" />
                    Clear
                  </button>
                )}
              </div>

              <div className="space-y-1.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <label
                    htmlFor="compare-predictions-input"
                    className="text-[11px] font-semibold tracking-wider text-ink-tertiary uppercase"
                  >
                    Your {selectedYear} {mode.toUpperCase()} Order (1 per line)
                  </label>
                  <span
                    aria-live="polite"
                    className={`rounded-full px-2 py-0.5 text-[11px] font-bold tabular-nums ${
                      compareComplete
                        ? 'bg-regime-fast-bg text-regime-fast'
                        : parsedCompare.matchedEntries.length > 0 && !hasCompareIssues
                          ? 'bg-accent/12 text-accent'
                          : hasCompareIssues
                            ? 'bg-regime-medium-bg text-regime-medium'
                            : 'bg-surface-subtle text-ink-tertiary'
                    }`}
                  >
                    {parsedCompare.matchedEntries.length}/{parsedCompare.totalRoster} matched
                  </span>
                </div>

                <textarea
                  id="compare-predictions-input"
                  aria-label="Your prediction order, one name per line"
                  rows={mode === 'wcc' ? 12 : 22}
                  spellCheck={false}
                  value={compareDraft}
                  onChange={(e) => setCompareDraft(e.target.value)}
                  placeholder={
                    mode === 'wdc'
                      ? compareRoster
                          .slice(0, 5)
                          .map((r) => r.key)
                          .concat(['... (codes or last names, e.g. verstappen, VER)'])
                          .join('\n')
                      : compareRoster
                          .slice(0, 5)
                          .map((r) => r.team)
                          .concat(['... (e.g. red bull, rb, audi, aston, cadillac)'])
                          .join('\n')
                  }
                  className="max-h-[540px] w-full resize-y rounded-xl border border-hairline bg-surface-subtle/60 px-3.5 py-2.5 font-mono text-[12.5px] leading-[1.55] text-ink-primary placeholder:text-ink-tertiary/75 focus:border-accent focus:outline-none focus:ring-2 focus:ring-accent/20"
                />

                <p className="text-[11px] text-ink-tertiary">
                  Accepts codes (<span className="font-mono">VER</span>), last names (
                  <span className="font-mono">verstappen</span>), numbered lists (
                  <span className="font-mono">1.</span>), and aliases (
                  <span className="font-mono">rb</span>, <span className="font-mono">audi</span>,{' '}
                  <span className="font-mono">aston</span>,{' '}
                  <span className="font-mono">cadillac</span>) — case-insensitive.
                </p>
              </div>

              {/* Live Match Feedback: Unrecognized, Duplicates, Fuzzy, Missing */}
              {parsedCompare.unmatchedLines.length > 0 && (
                <div
                  role="alert"
                  className="rounded-xl border border-regime-slow/30 bg-regime-slow-bg px-3 py-2 text-[11.5px] text-regime-slow"
                >
                  <span className="font-bold">Unrecognized:</span>{' '}
                  {parsedCompare.unmatchedLines
                    .map((l) => `L${l.lineNumber} "${l.raw}"`)
                    .join(', ')}
                </div>
              )}

              {parsedCompare.duplicateLines.length > 0 && (
                <div className="rounded-xl border border-regime-medium/30 bg-regime-medium-bg px-3 py-2 text-[11.5px] text-regime-medium">
                  <span className="font-bold">Duplicate ignored:</span>{' '}
                  {parsedCompare.duplicateLines
                    .map(
                      (l) =>
                        `L${l.lineNumber} "${l.raw}" (${l.entry?.label} already on L${l.duplicateOfLine})`
                    )
                    .join(', ')}
                </div>
              )}

              {fuzzyMatches.length > 0 && (
                <div className="rounded-xl border border-hairline bg-surface-subtle/60 px-3 py-1.5 text-[11px] text-ink-secondary">
                  <span className="font-semibold text-ink-primary">Auto-matched:</span>{' '}
                  {fuzzyMatches
                    .map((l) => `"${l.cleaned}" → ${l.entry?.label}`)
                    .join(', ')}
                </div>
              )}

              {parsedCompare.matchedEntries.length > 0 &&
                parsedCompare.missingEntries.length > 0 && (
                  <p className="text-[11px] text-ink-tertiary">
                    Missing {parsedCompare.missingEntries.length}:{' '}
                    {parsedCompare.missingEntries
                      .slice(0, 6)
                      .map((e) => (mode === 'wdc' ? e.key : getShortConstructorLabel(e.team)))
                      .join(', ')}
                    {parsedCompare.missingEntries.length > 6
                      ? ` +${parsedCompare.missingEntries.length - 6} more`
                      : ''}
                  </p>
                )}
            </div>

            {/* Right Column: Instant Head-to-Head Scorecard + Breakdown Table */}
            <div className="min-w-0 space-y-4 lg:col-span-7">
              {!compareResult ? (
                <div className="flex h-full min-h-[240px] flex-col items-center justify-center rounded-xl border border-dashed border-hairline bg-surface-subtle/35 px-5 py-8 text-center">
                  <Users size={24} className="text-ink-tertiary" aria-hidden="true" />
                  <p className="mt-2.5 text-[14px] font-bold text-ink-primary">
                    Ready to score your {selectedYear} {mode.toUpperCase()} bracket
                  </p>
                  <p className="mt-1 max-w-md text-[12px] text-ink-secondary">
                    {selectedYear === 2026
                      ? `Pick one of Ross’s 2026 presets, seed the model’s ${r0Badge} order to tweak, or paste your own picks on the left.`
                      : `Paste your ${selectedYear} pre-season order or click "Copy Model ${r0Badge} Order" to tweak and compare against ${modelR0Champion?.label ?? `Dynamic Reverse-PL ${r0Badge}`}.`}
                  </p>
                </div>
              ) : (
                <>
                  {/* Verdict Banner + Hero Pos Sum Err Comparison */}
                  <div className="overflow-hidden rounded-xl border border-hairline bg-surface-subtle/40">
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline bg-surface-subtle px-4 py-2.5">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-[12.5px] font-bold text-ink-primary">
                          Scorecard · You vs. Dynamic Reverse-PL {r0Badge}
                        </span>
                        {!compareResult.isCompleteGrid && (
                          <span className="rounded-full bg-regime-medium-bg px-2 py-0.5 text-[10.5px] font-semibold text-regime-medium tabular-nums">
                            Partial {compareResult.n}/{compareRoster.length}
                          </span>
                        )}
                      </div>
                      <span
                        data-testid="compare-verdict-badge"
                        className={`rounded-full px-2.5 py-0.5 text-[11px] font-bold tabular-nums ${
                          compareResult.sumErrMargin > 0
                            ? 'bg-regime-fast-bg text-regime-fast'
                            : compareResult.sumErrMargin < 0
                              ? 'bg-surface text-ink-secondary border border-hairline'
                              : 'bg-accent/12 text-accent'
                        }`}
                      >
                        {compareResult.sumErrMargin > 0
                          ? `You beat the model by ${compareResult.sumErrMargin} pts`
                          : compareResult.sumErrMargin < 0
                            ? `Model leads by ${Math.abs(compareResult.sumErrMargin)} pts`
                            : 'Dead heat · Tied on Pos Sum Err'}
                      </span>
                    </div>

                    {/* Hero Pos Sum Err Strip */}
                    <div className="grid grid-cols-2 divide-x divide-hairline border-b border-hairline bg-surface tabular-nums">
                      <div className="flex min-w-0 flex-col px-4 py-3">
                        <div className="flex items-center justify-between gap-1 text-[11px] font-semibold tracking-wider text-ink-tertiary uppercase">
                          <span>You</span>
                          <span className="font-mono text-[10px] normal-case">Σ|Δ|</span>
                        </div>
                        <div
                          data-testid="compare-you-pos-sum-err"
                          className={`mt-1 text-[28px] leading-none font-bold tracking-tight ${
                            compareResult.you.posErrorSum <= compareResult.model.posErrorSum
                              ? 'text-regime-fast'
                              : 'text-ink-primary'
                          }`}
                        >
                          {compareResult.you.posErrorSum}
                        </div>
                        <p className="mt-1.5 text-[11px] text-ink-tertiary">
                          Pos Sum Err · 0 = perfect
                        </p>
                      </div>
                      <div className="flex min-w-0 flex-col px-4 py-3">
                        <div className="flex items-center justify-between gap-1 text-[11px] font-semibold tracking-wider text-ink-tertiary uppercase">
                          <span>Model {r0Badge}</span>
                          <span className="font-mono text-[10px] normal-case">Σ|Δ|</span>
                        </div>
                        <div
                          data-testid="compare-model-pos-sum-err"
                          className={`mt-1 text-[28px] leading-none font-bold tracking-tight ${
                            compareResult.model.posErrorSum < compareResult.you.posErrorSum
                              ? 'text-accent'
                              : 'text-ink-secondary'
                          }`}
                        >
                          {compareResult.model.posErrorSum}
                        </div>
                        <p className="mt-1.5 text-[11px] text-ink-tertiary">
                          Pos Sum Err · Reverse-PL
                        </p>
                      </div>
                    </div>

                    {/* Detailed Head-to-Head Metric Grid */}
                    <div className="grid grid-cols-2 gap-px bg-hairline sm:grid-cols-3 lg:grid-cols-5 tabular-nums">
                      <div className="min-w-0 bg-surface px-3 py-2.5">
                        <div className="text-[10.5px] font-semibold tracking-wider text-ink-tertiary uppercase">
                          Pos MAE
                        </div>
                        <div className="mt-1 flex items-baseline gap-1.5">
                          <span
                            data-testid="compare-you-pos-mae"
                            className={`text-[15px] font-bold ${
                              compareResult.you.posMae <= compareResult.model.posMae
                                ? 'text-regime-fast'
                                : 'text-ink-primary'
                            }`}
                          >
                            {compareResult.you.posMae.toFixed(2)}
                          </span>
                          <span className="text-[11px] text-ink-tertiary">
                            vs {compareResult.model.posMae.toFixed(2)}
                          </span>
                        </div>
                      </div>

                      <div className="min-w-0 bg-surface px-3 py-2.5">
                        <div className="text-[10.5px] font-semibold tracking-wider text-ink-tertiary">
                          <span className="uppercase">Spearman </span>ρ
                        </div>
                        <div className="mt-1 flex items-baseline gap-1.5">
                          <span
                            data-testid="compare-you-spearman"
                            className={`text-[15px] font-bold ${
                              compareResult.you.spearman !== null &&
                              compareResult.model.spearman !== null &&
                              compareResult.you.spearman >= compareResult.model.spearman
                                ? 'text-regime-fast'
                                : 'text-ink-primary'
                            }`}
                          >
                            {compareResult.you.spearman !== null
                              ? compareResult.you.spearman.toFixed(3)
                              : '—'}
                          </span>
                          <span className="text-[11px] text-ink-tertiary">
                            vs{' '}
                            {compareResult.model.spearman !== null
                              ? compareResult.model.spearman.toFixed(3)
                              : '—'}
                          </span>
                        </div>
                      </div>

                      <div className="min-w-0 bg-surface px-3 py-2.5">
                        <div className="text-[10.5px] font-semibold tracking-wider text-ink-tertiary uppercase">
                          Exact Hits
                        </div>
                        <div className="mt-1 flex items-baseline gap-1.5">
                          <span
                            data-testid="compare-you-exact-hits"
                            className={`text-[15px] font-bold ${
                              compareResult.you.exactHits >= compareResult.model.exactHits
                                ? 'text-regime-fast'
                                : 'text-ink-primary'
                            }`}
                          >
                            {compareResult.you.exactHits}/{compareResult.n}
                          </span>
                          <span className="text-[11px] text-ink-tertiary">
                            vs {compareResult.model.exactHits}/{compareResult.n}
                          </span>
                        </div>
                      </div>

                      <div className="min-w-0 bg-surface px-3 py-2.5">
                        <div className="text-[10.5px] font-semibold tracking-wider text-ink-tertiary uppercase">
                          Top-3 Hits
                        </div>
                        <div className="mt-1 flex items-baseline gap-1.5">
                          <span
                            data-testid="compare-you-top3-hits"
                            className={`text-[15px] font-bold ${
                              compareResult.you.top3Hits >= compareResult.model.top3Hits
                                ? 'text-regime-fast'
                                : 'text-ink-primary'
                            }`}
                          >
                            {compareResult.you.top3Hits}/{compareResult.you.top3Total}
                          </span>
                          <span className="text-[11px] text-ink-tertiary">
                            vs {compareResult.model.top3Hits}/{compareResult.model.top3Total}
                          </span>
                        </div>
                      </div>

                      <div className="col-span-2 min-w-0 bg-surface px-3 py-2.5 sm:col-span-2 lg:col-span-1">
                        <div className="text-[10.5px] font-semibold tracking-wider text-ink-tertiary uppercase">
                          Champion Pick
                        </div>
                        <div
                          data-testid="compare-you-champ-pick"
                          className="mt-1 truncate text-[12.5px] font-bold text-ink-primary"
                          title={`Your pick: ${compareResult.you.championPick.label} (Actual P${compareResult.you.championPick.actualRank}) · Model R0: ${compareResult.model.championPick.label} (Actual P${compareResult.model.championPick.actualRank})`}
                        >
                          <span
                            className={
                              compareResult.you.championPick.isExact ? 'text-regime-fast' : ''
                            }
                          >
                            {mode === 'wdc'
                              ? compareResult.you.championPick.label
                              : getShortConstructorLabel(compareResult.you.championPick.label)}
                          </span>{' '}
                          <span className="font-normal text-ink-tertiary">
                            (P{compareResult.you.championPick.actualRank})
                          </span>
                        </div>
                        <div className="truncate text-[10.5px] text-ink-tertiary">
                          Model:{' '}
                          {mode === 'wdc'
                            ? compareResult.model.championPick.label
                            : getShortConstructorLabel(compareResult.model.championPick.label)}{' '}
                          (P{compareResult.model.championPick.actualRank})
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Row-by-Row Breakdown Table */}
                  <div className="min-w-0 overflow-hidden rounded-xl border border-hairline bg-surface">
                    <div className="flex items-center justify-between gap-2 border-b border-hairline bg-surface-subtle px-3.5 py-2">
                      <span className="min-w-0 truncate text-[12px] font-bold text-ink-primary">
                        <span className="sm:hidden">Breakdown · P1–P{compareResult.n}</span>
                        <span className="hidden sm:inline">
                          Row-by-Row Breakdown · Actual P1–P{compareResult.n}
                        </span>
                      </span>
                      <button
                        type="button"
                        onClick={() => setBreakdownExpanded((v) => !v)}
                        aria-expanded={breakdownExpanded}
                        className="inline-flex shrink-0 items-center gap-1 rounded-full border border-hairline bg-surface px-2.5 py-0.5 text-[11px] font-semibold text-ink-secondary whitespace-nowrap hover:border-accent hover:text-ink-primary"
                      >
                        {breakdownExpanded ? (
                          <>
                            <ChevronUp size={12} aria-hidden="true" />
                            Hide
                          </>
                        ) : (
                          <>
                            <ChevronDown size={12} aria-hidden="true" />
                            Show
                          </>
                        )}
                      </button>
                    </div>

                    {breakdownExpanded && (
                      <div className="max-h-[420px] overflow-auto">
                        <table className="w-full border-collapse text-left text-[12px] tabular-nums">
                          <thead className="sticky top-0 z-10 bg-surface-subtle">
                            <tr className="border-b border-hairline text-[10px] font-semibold tracking-wider whitespace-nowrap text-ink-tertiary uppercase">
                              <th className="px-3 py-2">Actual</th>
                              <th className="px-2.5 py-2">
                                {mode === 'wdc' ? 'Driver' : 'Constructor'}
                              </th>
                              <th className="px-2 py-2 text-right">Your Pred</th>
                              <th className="px-2 py-2 text-right">Model {r0Badge}</th>
                              <th className="px-2 py-2 text-right">Your Err</th>
                              <th className="px-2 py-2 text-right">Model Err</th>
                              <th className="px-3 py-2 text-right">Edge</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-hairline/60 whitespace-nowrap">
                            {compareResult.rows.map((row) => (
                              <tr key={row.key} className="hover:bg-surface-subtle/60">
                                <td
                                  className="px-3 py-1.5 font-bold text-ink-primary"
                                  title={
                                    row.rawActualRank !== row.actualRank
                                      ? `Re-ranked P${row.actualRank} among R0 entrants (raw final rank P${row.rawActualRank} incl. mid-season subs)`
                                      : `Actual final rank P${row.actualRank} (${Math.round(row.actualPoints)} pts)`
                                  }
                                >
                                  <span>P{row.actualRank}</span>
                                  {row.rawActualRank !== row.actualRank && (
                                    <span className="ml-1 text-[10px] font-normal text-ink-tertiary">
                                      (r{row.rawActualRank})
                                    </span>
                                  )}
                                </td>
                                <td className="px-2.5 py-1.5">
                                  <span className="inline-flex items-center gap-1.5">
                                    <span
                                      className="h-3.5 w-1 shrink-0 rounded-full"
                                      style={{ backgroundColor: getTeamColor(row.team) }}
                                      aria-hidden="true"
                                    />
                                    <span className="font-bold text-ink-primary">{row.label}</span>
                                    {row.sublabel && (
                                      <span className="hidden text-[11px] text-ink-tertiary sm:inline">
                                        {getShortConstructorLabel(row.sublabel)}
                                      </span>
                                    )}
                                  </span>
                                </td>
                                <td className="px-2 py-1.5 text-right font-medium text-ink-primary">
                                  P{row.yourRank}
                                </td>
                                <td className="px-2 py-1.5 text-right text-ink-secondary">
                                  P{row.modelRank}
                                </td>
                                <td
                                  className={`px-2 py-1.5 text-right ${
                                    row.yourErr === 0
                                      ? 'font-bold text-regime-fast'
                                      : 'text-ink-primary'
                                  }`}
                                >
                                  {row.yourErr === 0 ? '0 ✓' : row.yourErr}
                                </td>
                                <td
                                  className={`px-2 py-1.5 text-right ${
                                    row.modelErr === 0
                                      ? 'font-semibold text-accent'
                                      : 'text-ink-secondary'
                                  }`}
                                >
                                  {row.modelErr === 0 ? '0 ✓' : row.modelErr}
                                </td>
                                <td className="px-3 py-1.5 text-right">
                                  {row.edge > 0 ? (
                                    <span className="rounded-full bg-regime-fast-bg px-2 py-0.5 text-[10.5px] font-bold text-regime-fast">
                                      You +{row.edge}
                                    </span>
                                  ) : row.edge < 0 ? (
                                    <span className="rounded-full bg-surface-subtle px-2 py-0.5 text-[10.5px] font-semibold text-ink-tertiary">
                                      Model +{Math.abs(row.edge)}
                                    </span>
                                  ) : (
                                    <span className="text-[10.5px] font-medium text-ink-tertiary">
                                      Tie
                                    </span>
                                  )}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                </>
              )}
            </div>
          </div>
        )}
      </section>

      {/* Collapsed-by-default "Under the Hood" Accordion */}
      <section
        id="under-the-hood"
        className="scroll-mt-20 overflow-hidden rounded-2xl border border-hairline bg-surface"
      >
        <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3.5 transition-colors hover:bg-surface-subtle/40">
          <button
            type="button"
            onClick={() => setUnderHoodOpen((v) => !v)}
            aria-expanded={underHoodOpen}
            className="flex min-w-0 flex-1 items-center justify-between gap-3 text-left"
          >
            <div className="min-w-0">
              <p className="text-[10.5px] font-bold tracking-[0.12em] text-accent uppercase">
                Appendix · Optional Deep Dive
              </p>
              <h2 className="text-[15px] font-bold tracking-tight text-ink-primary">
                Under the Hood · Calibration, Testing Impact &amp; Summary
              </h2>
              <p className="text-[12px] text-ink-secondary">
                Round-by-round curves, aggregate backtests, phase tables &amp; Bahrain pre-season
                testing impact
              </p>
            </div>
            <span className="inline-flex shrink-0 items-center gap-1 rounded-full border border-hairline bg-surface-subtle px-3 py-1 text-[12px] font-semibold whitespace-nowrap text-ink-secondary">
              {underHoodOpen ? (
                <>
                  Hide <ChevronDown size={14} aria-hidden="true" />
                </>
              ) : (
                <>
                  Expand <ChevronRight size={14} aria-hidden="true" />
                </>
              )}
            </span>
          </button>

          <Link
            to="/validation"
            className="inline-flex shrink-0 items-center gap-1 rounded-full bg-surface-subtle px-3 py-1 text-[12px] font-semibold whitespace-nowrap text-accent transition-colors hover:underline"
          >
            Full Validation <ArrowRight size={12} aria-hidden="true" />
          </Link>
        </div>

        {underHoodOpen && (
          <div className="space-y-6 border-t border-hairline p-5">
            {/* 1. Round-by-Round Calibration Curves + Aggregate Causal Backtest */}
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
              <section className="min-w-0 rounded-xl border border-hairline bg-surface-subtle/20 p-5 lg:col-span-5">
                <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
                  <div className="space-y-1">
                    <h3 className="text-[15px] font-bold tracking-tight text-ink-primary">
                      Round-by-Round Calibration ({selectedYear} {mode.toUpperCase()})
                    </h3>
                    <p className="text-[12px] text-ink-secondary">
                      {metricMeta.yLabel} across rounds r = 0…{season.totalRounds - 1}.
                    </p>
                  </div>

                  <div
                    role="radiogroup"
                    aria-label="Calibration curve metric"
                    className="inline-flex flex-wrap rounded-2xl border border-hairline bg-surface-subtle p-0.5 text-[11px] font-semibold sm:rounded-full"
                  >
                    {(
                      Object.entries(CURVE_METRIC_META) as Array<
                        [CurveMetricKey, (typeof CURVE_METRIC_META)[CurveMetricKey]]
                      >
                    ).map(([key, info]) => (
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
                    ))}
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
                        tickFormatter={(v) => Number(v).toFixed(metricMeta.yAxisDecimals)}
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
                      <Tooltip content={<CalibrationTooltip metricMeta={metricMeta} />} />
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

              <section className="min-w-0 space-y-4 rounded-xl border border-hairline bg-surface-subtle/20 p-5 lg:col-span-7">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div className="space-y-1">
                    <div className="inline-flex items-center gap-1.5 text-[11px] font-bold tracking-wider text-accent uppercase">
                      <Layers size={13} aria-hidden="true" />
                      Aggregate Causal Backtest ({mode.toUpperCase()})
                    </div>
                    <h3 className="text-[15px] font-bold tracking-tight text-ink-primary">
                      Primary 2023–2025 vs. 2026 Stress Test
                    </h3>
                    <p className="text-[12px] text-ink-secondary">
                      Mean calibration across rounds r = 0…R−1; lower Brier, LogLoss, Pos Sum Err
                      (Σ|Δrank|), and Pts MAE are better.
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

            {/* 2. Executive Summary & Key Takeaways Card */}
            <section className="space-y-5 rounded-xl border border-hairline bg-surface-subtle/20 p-5">
        <div className="space-y-2.5">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="space-y-1">
              <p className="text-[11px] font-bold tracking-[0.14em] text-accent uppercase">
                Executive Summary &amp; Key Takeaways
              </p>
              <h2 className="text-[18px] font-bold tracking-tight text-ink-primary">
                Does Dynamic State-Space Reverse-PL Outperform Static Attrition &amp; Naive YTD?
              </h2>
            </div>

            <div
              role="radiogroup"
              aria-label="Executive summary split"
              className="inline-flex rounded-full border border-hairline bg-surface-subtle p-0.5 text-[12px] font-semibold"
            >
              {(
                [
                  ['primary_2023_2025', 'Primary 2023–2025'],
                  ['stress_2026', '2026 Stress Test'],
                ] as const
              ).map(([sKey, label]) => (
                <button
                  key={sKey}
                  type="button"
                  role="radio"
                  aria-checked={execSplit === sKey}
                  onClick={() => setExecSplit(sKey)}
                  className={`rounded-full px-3 py-1 transition-colors ${
                    execSplit === sKey
                      ? 'bg-accent-fill text-white'
                      : 'text-ink-secondary hover:text-ink-primary'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <p className="max-w-5xl text-[13px] leading-relaxed text-ink-secondary">
            <strong className="text-ink-primary">
              Decisive 2023–2025 probability win ({wdcBrierCutPct}% lower WDC Title Brier ·{' '}
              {wccLogLossCutPct}% lower WCC LogLoss):
            </strong>{' '}
            Dynamic State-Space Reverse-PL cuts <strong className="text-ink-primary">2023–2025 WDC</strong>{' '}
            Title Brier to{' '}
            <span className="font-semibold text-ink-primary tabular-nums">
              {wdcPrimaryDyn ? wdcPrimaryDyn.brierChampion.toFixed(4) : '0.0041'}
            </span>{' '}
            (vs.{' '}
            <span className="tabular-nums">
              {wdcPrimaryHier ? wdcPrimaryHier.brierChampion.toFixed(4) : '0.0089'}
            </span>{' '}
            Hier. Correlated,{' '}
            <span className="tabular-nums">
              {wdcPrimaryNaive ? wdcPrimaryNaive.brierChampion.toFixed(4) : '0.0158'}
            </span>{' '}
            Naive YTD) and trims Points MAE (
            <span className="tabular-nums">
              {wdcPrimaryDyn ? wdcPrimaryDyn.pointsMae.toFixed(1) : '22.9'}
            </span>{' '}
            vs.{' '}
            <span className="tabular-nums">
              {wdcPrimaryHier ? wdcPrimaryHier.pointsMae.toFixed(1) : '23.4'}
            </span>{' '}
            / <span className="tabular-nums">
              {wdcPrimaryNaive ? wdcPrimaryNaive.pointsMae.toFixed(1) : '25.8'}
            </span>{' '}
            pts), while slashing <strong className="text-ink-primary">2023–2025 WCC</strong> Title
            LogLoss to{' '}
            <span className="font-semibold text-ink-primary tabular-nums">
              {wccPrimaryDyn ? wccPrimaryDyn.loglossChampion.toFixed(4) : '0.1355'}
            </span>{' '}
            (vs.{' '}
            <span className="tabular-nums">
              {wccPrimaryHier ? wccPrimaryHier.loglossChampion.toFixed(4) : '0.2354'}
            </span>{' '}
            Hier. Correlated,{' '}
            <span className="tabular-nums">
              {wccPrimaryNaive ? wccPrimaryNaive.loglossChampion.toFixed(4) : '0.3440'}
            </span>{' '}
            Naive YTD; Brier{' '}
            <span className="tabular-nums">
              {wccPrimaryDyn ? wccPrimaryDyn.brierChampion.toFixed(4) : '0.0364'}
            </span>{' '}
            vs.{' '}
            <span className="tabular-nums">
              {wccPrimaryHier ? wccPrimaryHier.brierChampion.toFixed(4) : '0.0444'}
            </span>
            ).{' '}
            <strong className="text-ink-primary">Honest 2026 runaway-leader nuance:</strong> On{' '}
            <strong className="text-ink-primary">2026</strong>, the learned random-walk drift keeps
            champion odds slightly less aggressive behind a wire-to-wire leader (WDC Brier{' '}
            <span className="tabular-nums">
              {wdc26Dyn ? wdc26Dyn.brierChampion.toFixed(4) : '0.0190'}
            </span>{' '}
            vs.{' '}
            <span className="tabular-nums">
              {wdc26Hier ? wdc26Hier.brierChampion.toFixed(4) : '0.0060'}
            </span>{' '}
            Hier. Correlated; WCC Brier{' '}
            <span className="tabular-nums">
              {wcc26Dyn ? wcc26Dyn.brierChampion.toFixed(4) : '0.0055'}
            </span>{' '}
            vs.{' '}
            <span className="tabular-nums">
              {wcc26Hier ? wcc26Hier.brierChampion.toFixed(4) : '0.0041'}
            </span>
            ), yet Dynamic Reverse-PL still achieves{' '}
            <strong className="text-ink-primary">#1 Top-3 Brier &amp; LogLoss on both 2026 WDC</strong>{' '}
            (
            <span className="tabular-nums">
              {wdc26Dyn ? wdc26Dyn.brierTop3.toFixed(4) : '0.0321'}
            </span>{' '}
            /{' '}
            <span className="tabular-nums">
              {wdc26Dyn ? wdc26Dyn.loglossTop3.toFixed(4) : '0.1024'}
            </span>
            ) and <strong className="text-ink-primary">2026 WCC</strong> (
            <span className="tabular-nums">
              {wcc26Dyn ? wcc26Dyn.brierTop3.toFixed(4) : '0.0729'}
            </span>{' '}
            /{' '}
            <span className="tabular-nums">
              {wcc26Dyn ? wcc26Dyn.loglossTop3.toFixed(4) : '0.2172'}
            </span>
            ).
          </p>
        </div>

        {/* Phase-by-Phase Table (R0, Early R1–R5, Mid R6–R15, Late R16+) */}
        <div className="overflow-hidden rounded-xl border border-hairline bg-surface-subtle/30">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline bg-surface-subtle px-4 py-2.5">
            <h3 className="text-[13px] font-bold text-ink-primary">
              Phase-by-Phase Breakdown · {mode.toUpperCase()} (
              {execSplit === 'primary_2023_2025' ? 'Primary 2023–2025' : '2026 Stress Test'})
            </h3>
            <span className="text-[11px] font-medium text-ink-tertiary">
              Best model per phase bolded
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-[12px] tabular-nums">
              <thead>
                <tr className="border-b border-hairline bg-surface-subtle/60 text-[10px] font-semibold tracking-wider whitespace-nowrap text-ink-tertiary uppercase">
                  <th className="px-3.5 py-2">Season Phase</th>
                  <th className="px-2.5 py-2">Model</th>
                  <th className="px-2 py-2 text-right">Title Brier</th>
                  <th className="px-2 py-2 text-right">Title LogLoss</th>
                  <th className="px-2 py-2 text-right">Pos Sum Err</th>
                  <th className="px-2 py-2 text-right">Pos MAE</th>
                  <th className="px-3.5 py-2 text-right">Pts MAE</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline/60 whitespace-nowrap">
                {PHASE_SPECS.flatMap((phase) => {
                  const phaseRows = [...(activePhaseBreakdown[phase.key] ?? [])].sort(
                    (a, b) => CURVE_MODELS.indexOf(a.model) - CURVE_MODELS.indexOf(b.model)
                  );
                  if (!phaseRows.length) return [];
                  const bestBrier = Math.min(...phaseRows.map((r) => r.brierChampion));
                  const bestLogLoss = Math.min(...phaseRows.map((r) => r.loglossChampion));
                  const bestPosSum = Math.min(...phaseRows.map((r) => r.posErrorSum));
                  const bestPosMae = Math.min(...phaseRows.map((r) => r.posMae));
                  const bestPtsMae = Math.min(...phaseRows.map((r) => r.pointsMae));

                  return phaseRows.map((r, rIdx) => {
                    const meta = CURVE_MODEL_META[r.model];
                    const isPrimary = r.model === PRIMARY_CHAMPIONSHIP_MODEL;
                    return (
                      <tr
                        key={`${phase.key}-${r.model}`}
                        className={`${
                          rIdx === 0 && phase.key !== 'r0' ? 'border-t-2 border-hairline' : ''
                        } ${isPrimary ? 'bg-accent/[0.04]' : ''} hover:bg-surface/70`}
                      >
                        {rIdx === 0 && (
                          <td
                            rowSpan={phaseRows.length}
                            className="bg-surface-subtle/40 px-3.5 py-2 align-top font-bold text-ink-primary"
                          >
                            <div>{phase.label}</div>
                            <div className="text-[10.5px] font-medium text-ink-tertiary">
                              {phase.sublabel} · n={r.nCheckpoints ?? '—'}
                            </div>
                          </td>
                        )}
                        <td className="px-2.5 py-2 font-semibold text-ink-primary">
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
                            Math.abs(r.posErrorSum - bestPosSum) < 1e-6
                              ? 'font-bold text-regime-fast'
                              : 'text-ink-secondary'
                          }`}
                        >
                          {r.posErrorSum.toFixed(1)}
                        </td>
                        <td
                          className={`px-2 py-2 text-right ${
                            Math.abs(r.posMae - bestPosMae) < 1e-6
                              ? 'font-bold text-regime-fast'
                              : 'text-ink-secondary'
                          }`}
                        >
                          {r.posMae.toFixed(2)}
                        </td>
                        <td
                          className={`px-3.5 py-2 text-right ${
                            Math.abs(r.pointsMae - bestPtsMae) < 1e-6
                              ? 'font-bold text-ink-primary'
                              : 'text-ink-secondary'
                          }`}
                        >
                          {r.pointsMae.toFixed(1)}
                        </td>
                      </tr>
                    );
                  });
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Explicit Pre-Season Friends' League (R0) Callout */}
        <div className="rounded-xl border border-hairline bg-surface-subtle/50 p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <p className="text-[11px] font-bold tracking-wider text-accent uppercase">
                Pre-Season Friends&apos; League (R0) Callout ·{' '}
                {execSplit === 'primary_2023_2025' ? '2023–2025 Mean' : '2026 Reg-Break'}
              </p>
              <p className="mt-0.5 text-[12px] text-ink-secondary">
                Round-0 full-grid prediction error (<span className="font-semibold text-ink-primary">Σ |Δrank|</span>{' '}
                = 0 is a perfect pre-season bracket; lower Pos Sum Err &amp; Pos MAE win).
              </p>
            </div>
          </div>

          <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2 tabular-nums">
            {(
              [
                ['Drivers’ Championship (WDC R0)', r0CalloutRows.wdc],
                ['Constructors’ Championship (WCC R0)', r0CalloutRows.wcc],
              ] as const
            ).map(([heading, rows]) => {
              const bestSum = Math.min(...rows.map((r) => r.posErrorSum));
              return (
                <div
                  key={heading}
                  className="rounded-lg border border-hairline bg-surface p-3"
                >
                  <h4 className="text-[12px] font-bold text-ink-primary">{heading}</h4>
                  <div className="mt-2 space-y-1.5 text-[12px]">
                    {rows.map((r) => {
                      const meta = CURVE_MODEL_META[r.model];
                      const isBest = Math.abs(r.posErrorSum - bestSum) < 1e-6;
                      return (
                        <div
                          key={r.model}
                          className="flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5"
                        >
                          <span className="inline-flex items-center gap-1.5 font-medium text-ink-secondary">
                            <span
                              className="h-2 w-2 shrink-0 rounded-full"
                              style={{ backgroundColor: meta?.color ?? '#86868B' }}
                            />
                            <span>{meta?.shortLabel ?? r.label}</span>
                          </span>
                          <span
                            className={`whitespace-nowrap ${
                              isBest ? 'font-bold text-regime-fast' : 'text-ink-primary'
                            }`}
                          >
                            Σ |Δ| {r.posErrorSum.toFixed(1)} · MAE {r.posMae.toFixed(2)} pos
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </section>

            {/* 3. Bahrain Pre-Season Testing Impact (R0 vs. R0+) */}
            {postTesting && (
              <section
                aria-label="Bahrain Pre-Season Testing Impact"
                className="min-w-0 scroll-mt-20 space-y-5 rounded-xl border border-hairline bg-surface-subtle/20 p-5"
              >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <p className="inline-flex items-center gap-1.5 text-[11px] font-bold tracking-[0.14em] text-accent uppercase">
                  <Gauge size={13} className="shrink-0" aria-hidden="true" />
                  Bahrain Pre-Season Testing Impact (R0 vs. R0+)
                </p>
                <span className="rounded-full border border-hairline bg-surface-subtle px-2 py-0.5 text-[10.5px] font-semibold text-ink-secondary tabular-nums">
                  {mode.toUpperCase()} · {selectedYear}
                </span>
              </div>
              <h2 className="text-[18px] font-bold tracking-tight text-ink-primary">
                Causal Bahrain Testing Prior: Experience-Decay + Raw Long-Run Pace %
              </h2>
              <p className="max-w-4xl text-[12.5px] leading-relaxed text-ink-secondary">
                Adding unstandardized fuel-corrected Bahrain pre-season testing pace (fit strictly
                on prior seasons) onto uncensored{' '}
                <span className="font-mono text-[11.5px] text-ink-primary">experience_decay</span>{' '}
                driver form (pre-2022 Jolpica/Ergast career starts) shifts pre-season{' '}
                <span className="font-semibold text-ink-primary">R0</span> rankings into{' '}
                <span className="font-semibold text-ink-primary">R0+</span>. Under the 2026
                regulation reset,{' '}
                <span className="font-mono text-[11.5px] text-ink-primary">
                  experience_decay + raw_lr_pct
                </span>{' '}
                cuts WCC Position Sum Error by 67% (30 → 10; 7/11 exact, 3/3 Top-3) and full-field
                WDC error by 55% (146 → 66; active 22-driver grid 132 → 54 re-normalized).{' '}
                <strong className="text-ink-primary">Trade-off:</strong>{' '}
                <span className="font-mono text-[11.5px]">static + raw_lr_pct</span> still slightly
                edges <span className="font-mono text-[11.5px]">experience_decay</span> on
                2023–2025 WDC (Pos MAE 2.494 vs. 2.524 at R0..R5; Pre-Testing BrCh 0.0042 vs.
                0.0060), while <span className="font-mono text-[11.5px]">experience_decay</span>{' '}
                ties/improves WCC everywhere (2023–2025 R0+: 12.67 vs. 13.33; 2026 R0+: 10 vs. 12)
                and sharpens 2026 WDC calibration and sophomore/rookie responsiveness (ANT: P8 → P7).
              </p>
            </div>

            {hasPostTestingCheckpoints && (
              <button
                type="button"
                onClick={() => setTestingMode(isPostTestingActive ? 'pre' : 'post')}
                className={`inline-flex shrink-0 items-center gap-1.5 rounded-full border px-3 py-1.5 text-[12px] font-semibold whitespace-nowrap transition-colors ${
                  isPostTestingActive
                    ? 'border-accent/40 bg-accent/10 text-accent hover:bg-accent/15'
                    : 'border-hairline bg-surface-subtle text-ink-primary hover:border-accent hover:text-accent'
                }`}
              >
                <Gauge size={13} aria-hidden="true" />
                {isPostTestingActive ? 'Viewing Post-Testing R0+' : 'Switch to Post-Testing R0+'}
              </button>
            )}
          </div>

          {/* Raw Testing Correlations Strip */}
          <div className="flex flex-wrap items-center gap-2 text-[11.5px] tabular-nums">
            <span className="text-[10.5px] font-semibold tracking-wider text-ink-tertiary uppercase">
              Raw Pace Correlations
            </span>
            <span className="inline-flex flex-wrap items-center gap-1.5 rounded-2xl border border-regime-fast/30 bg-regime-fast-bg px-3 py-1 text-ink-primary sm:rounded-full">
              <span className="font-bold text-regime-fast">2026 Long-Run Pace</span>
              <span className="font-bold normal-case">
                ρ = {formatSigned(postTesting.rawCorrelations.longRunPace.stress2026.finalWcc, 3)}
              </span>
              <span className="text-ink-secondary">
                Final WCC ({formatSigned(postTesting.rawCorrelations.longRunPace.stress2026.r1Quali, 3)}{' '}
                R1 Quali)
              </span>
            </span>
            <span className="inline-flex flex-wrap items-center gap-1.5 rounded-full border border-hairline bg-surface-subtle px-3 py-1 text-ink-primary">
              <span className="font-semibold text-ink-secondary">2026 Best Lap</span>
              <span className="font-bold normal-case">
                ρ = {formatSigned(postTesting.rawCorrelations.bestLap.stress2026.finalWcc, 3)}
              </span>
              <span className="text-ink-tertiary">
                Final WCC ({formatSigned(postTesting.rawCorrelations.bestLap.stress2026.r1Quali, 3)}{' '}
                R1 Quali)
              </span>
            </span>
            <span className="inline-flex flex-wrap items-center gap-1.5 rounded-full border border-hairline bg-surface-subtle px-3 py-1 text-ink-primary">
              <span className="font-semibold text-ink-secondary">2022–2025 Mean</span>
              <span className="font-bold normal-case">
                ρ = {formatSigned(postTesting.rawCorrelations.longRunPace.mean2022_2025.finalWcc, 3)}
              </span>
              <span className="text-ink-tertiary">LR</span>
              <span className="text-ink-tertiary">/</span>
              <span className="font-bold normal-case">
                {formatSigned(postTesting.rawCorrelations.bestLap.mean2022_2025.finalWcc, 3)}
              </span>
              <span className="text-ink-tertiary">Best Lap</span>
            </span>
          </div>

          {/* Impact Summary Tables (Primary 2023–2025 & 2026 Reg Break) */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <PostTestingImpactTable
              title="Primary 2023–2025"
              badge={`${mode.toUpperCase()} · 3-Season Mean`}
              rows={postTesting.summary.primary_2023_2025[mode]}
              isPostTestingActive={isPostTestingActive}
            />
            <PostTestingImpactTable
              title="2026 Reg Break"
              badge={`${mode.toUpperCase()} · Out-of-Era Reset`}
              rows={postTesting.summary.stress_2026[mode]}
              isPostTestingActive={isPostTestingActive}
            />
          </div>

          {/* Selected Season Bahrain Testing Ranking Table */}
          {selectedYearTestingRows.length > 0 && (
            <div className="min-w-0 overflow-hidden rounded-xl border border-hairline bg-surface-subtle/30">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline bg-surface-subtle px-4 py-2.5">
                <div className="flex flex-wrap items-center gap-2">
                  <h3 className="text-[13px] font-bold tracking-tight text-ink-primary">
                    {selectedYear} Bahrain Testing Ranking vs. Actual WCC
                  </h3>
                  <span className="rounded-full border border-hairline bg-surface px-2 py-0.5 text-[10.5px] font-semibold text-ink-secondary tabular-nums">
                    {testingExactRankCount}/{selectedYearTestingRows.length} exact ranks
                  </span>
                </div>
                <span className="text-[11px] font-medium text-ink-tertiary">
                  Ordered by causal long-run pace Δ% vs. field median (negative = faster)
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-[12px] tabular-nums">
                  <thead>
                    <tr className="border-b border-hairline bg-surface-subtle/60 text-[10px] font-semibold tracking-wider whitespace-nowrap text-ink-tertiary uppercase">
                      <th className="px-3.5 py-2">Test Rank</th>
                      <th className="px-3 py-2">Constructor</th>
                      <th className="px-2.5 py-2 text-right">Long-Run %</th>
                      <th className="px-2.5 py-2 text-right">Best Lap %</th>
                      <th className="px-2.5 py-2 text-right">Speed Trap</th>
                      <th className="px-2.5 py-2 text-right">Laps</th>
                      <th className="px-3.5 py-2 text-right">Actual WCC</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-hairline/60 whitespace-nowrap">
                    {selectedYearTestingRows.map((row) => {
                      const isExact = row.rank === row.actualWccRank;
                      const delta = row.rank - row.actualWccRank;
                      const isLowMileage = row.totalLapsZ <= -2.0;
                      const isSpeedDeficit = row.speedTrapDelta <= -10;
                      const isKey2026Highlight =
                        selectedYear === 2026 &&
                        (row.rank <= 4 || row.rank === 9 || row.lineageId === 'aston_silverstone');

                      return (
                        <tr
                          key={row.lineageId}
                          className={
                            isLowMileage || isSpeedDeficit
                              ? 'bg-regime-slow-bg/35 hover:bg-regime-slow-bg/55'
                              : isKey2026Highlight && isExact
                                ? 'bg-regime-fast-bg/35 hover:bg-regime-fast-bg/55'
                                : 'hover:bg-surface/70'
                          }
                        >
                          <td className="px-3.5 py-2 font-bold text-ink-primary">
                            <span className="inline-flex items-center gap-1.5">
                              <span>P{row.rank}</span>
                              {selectedYear === 2026 && isExact && (row.rank <= 4 || row.rank === 9) && (
                                <span className="rounded-full bg-regime-fast-bg px-1.5 py-0.2 text-[9.5px] font-bold text-regime-fast">
                                  Exact
                                </span>
                              )}
                            </span>
                          </td>
                          <td className="px-3 py-2">
                            <span className="inline-flex items-center gap-2">
                              <span
                                className="h-3.5 w-1 shrink-0 rounded-full"
                                style={{ backgroundColor: getTeamColor(row.team) }}
                                aria-hidden="true"
                              />
                              <span className="font-semibold text-ink-primary">{row.team}</span>
                              {isLowMileage && (
                                <span className="rounded-full bg-regime-slow-bg px-1.5 py-0.2 text-[9.5px] font-bold text-regime-slow">
                                  Low Mileage
                                </span>
                              )}
                            </span>
                          </td>
                          <td
                            className={`px-2.5 py-2 text-right font-semibold ${
                              row.longRunPctDelta < -0.5
                                ? 'text-regime-fast'
                                : row.longRunPctDelta > 1.5
                                  ? 'text-regime-slow'
                                  : 'text-ink-primary'
                            }`}
                          >
                            {formatSigned(row.longRunPctDelta, 2, '%')}
                          </td>
                          <td
                            className={`px-2.5 py-2 text-right ${
                              row.bestLapPctDelta < -0.5
                                ? 'font-medium text-regime-fast'
                                : row.bestLapPctDelta > 1.5
                                  ? 'text-regime-slow'
                                  : 'text-ink-secondary'
                            }`}
                          >
                            {formatSigned(row.bestLapPctDelta, 2, '%')}
                          </td>
                          <td
                            className={`px-2.5 py-2 text-right ${
                              isSpeedDeficit
                                ? 'font-bold text-regime-slow'
                                : 'text-ink-secondary'
                            }`}
                          >
                            {formatSigned(row.speedTrapDelta, 1, ' km/h')}
                          </td>
                          <td
                            className={`px-2.5 py-2 text-right ${
                              isLowMileage ? 'font-bold text-regime-slow' : 'text-ink-secondary'
                            }`}
                            title={`Mileage z-score: ${formatSigned(row.totalLapsZ, 2)}σ vs. ${selectedYear} field`}
                          >
                            <span>{row.totalLaps}</span>
                            {isLowMileage && (
                              <span className="ml-1 text-[10.5px] font-semibold">
                                ({formatSigned(row.totalLapsZ, 1)}σ)
                              </span>
                            )}
                          </td>
                          <td className="px-3.5 py-2 text-right">
                            <span className="inline-flex items-center gap-1.5">
                              <span className="font-semibold text-ink-primary">
                                P{row.actualWccRank}
                              </span>
                              <span className="text-[11px] text-ink-tertiary">
                                {row.actualWccPoints} pts
                              </span>
                              <span
                                className={`rounded-full px-1.5 py-0.5 text-[10px] font-bold ${
                                  isExact
                                    ? 'bg-regime-fast-bg text-regime-fast'
                                    : Math.abs(delta) <= 1
                                      ? 'bg-surface-subtle text-ink-secondary'
                                      : 'bg-regime-slow-bg text-regime-slow'
                                }`}
                              >
                                {isExact ? '✓' : delta > 0 ? `+${delta}` : delta}
                              </span>
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <div className="border-t border-hairline/70 bg-surface-subtle/40 px-4 py-2 text-[11.5px] text-ink-secondary">
                {selectedYear === 2026 ? (
                  <>
                    <strong className="text-ink-primary">2026 Regulation Reset Signal:</strong>{' '}
                    Bahrain long-run pace nailed exact <span className="font-semibold text-regime-fast">P1–P4</span>{' '}
                    (Mercedes, Ferrari, Red Bull, McLaren) plus <span className="font-semibold text-regime-fast">P9</span>{' '}
                    (Williams) and flagged Aston Martin&apos;s severe testing deficit (
                    <span className="font-semibold text-regime-slow">319 laps · −15.4 km/h</span>{' '}
                    speed trap).
                  </>
                ) : (
                  <>
                    <strong className="text-ink-primary">{selectedYear} Testing Readout:</strong>{' '}
                    {testingExactRankCount} of {selectedYearTestingRows.length} constructors matched
                    their final WCC position from Bahrain long-run pace alone (negative Δ% = faster
                    than field median; speed trap in km/h vs. median).
                  </>
                )}
              </div>
            </div>
          )}
              </section>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
