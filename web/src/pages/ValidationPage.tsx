import { useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  Database,
  Layers,
  Scale,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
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
  formatCircuitLabel,
  getTeamColor,
  type ModelKey,
  type ModelMetricRow,
  type OrderEffectModelKey,
  type TargetMode,
} from '../types/f1';

const CIRCUIT_PALETTE = [
  '#E11D48',
  '#0071E3',
  '#059669',
  '#D97706',
  '#7C3AED',
  '#0EA5E9',
  '#EC4899',
  '#14B8A6',
  '#F97316',
  '#6366F1',
];

const CIRCUIT_COLORS: Record<string, string> = {
  monaco: '#E11D48',
  monza: '#0071E3',
  silverstone: '#059669',
  bahrain: '#D97706',
  austria: '#7C3AED',
};

function getCircuitColor(ckey: string): string {
  if (CIRCUIT_COLORS[ckey]) return CIRCUIT_COLORS[ckey];
  let hash = 0;
  for (let i = 0; i < ckey.length; i++) hash = (hash * 31 + ckey.charCodeAt(i)) >>> 0;
  return CIRCUIT_PALETTE[hash % CIRCUIT_PALETTE.length];
}

function tierBadgeStyle(tier: number | undefined): string {
  if (tier === 0) return 'bg-surface-subtle text-ink-secondary border-hairline';
  if (tier === 1) return 'bg-accent/10 text-accent border-accent/30';
  return 'bg-regime-fast-bg text-regime-fast border-regime-fast/30';
}

function tierBarColor(row: ModelMetricRow): string {
  if (row.model === 'random_shuffle') return '#86868B';
  if (row.tier === 0) return '#D97706';
  if (row.tier === 1) return '#0071E3';
  if (row.model === 'global_gbr') return '#E11D48';
  return '#059669';
}

const ORDER_SERIES_META: Record<
  OrderEffectModelKey,
  { label: string; color: string; dash?: string; width: number }
> = {
  hierarchical_prior_baseline: {
    label: 'Online Nested Prior',
    color: '#D97706',
    dash: '5 4',
    width: 2,
  },
  pooled_interaction_elasticnet: {
    label: 'Frozen FP Telemetry',
    color: '#0071E3',
    width: 2,
  },
  pooled_hierarchical_elasticnet: {
    label: 'Pooled Hierarchical EN',
    color: '#059669',
    width: 2.5,
  },
  online_expanding_pooled_en: {
    label: 'Online Expanding Refit',
    color: '#7C3AED',
    dash: '4 3',
    width: 2,
  },
};

function formatHypothesis(row: ModelMetricRow): string | undefined {
  if (row.model === 'random_shuffle') {
    return 'Zero-skill reference floor (50 random permutations per GP).';
  }
  return row.hypothesis;
}

export function ValidationPage() {
  const [targetMode, setTargetMode] = useState<TargetMode>('quali');
  const [scatterModel, setScatterModel] = useState<ModelKey>('pooled_hierarchical_elasticnet');
  const [circuitFilter, setCircuitFilter] = useState<string>('all');
  const [yearFilter, setYearFilter] = useState<string>('all');
  const [underHoodOpen, setUnderHoodOpen] = useState<boolean>(false);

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

  // Exclude random_shuffle from scatter dropdown (it has no single OOF prediction column)
  const selectableModels = useMemo(
    () => summaryRows.filter((r) => r.model !== 'random_shuffle'),
    [summaryRows]
  );

  const effectiveScatterModel: ModelKey = selectableModels.some((r) => r.model === scatterModel)
    ? scatterModel
    : (selectableModels[0]?.model ?? 'within_track_elasticnet');

  // Honest Empirical Verdict adapting dynamically to ANY winner across the 12-model Complexity Ladder
  const verdict = useMemo(() => {
    const ranked = [...summaryRows].sort(
      (a, b) => (b.spearman_rho ?? -99) - (a.spearman_rho ?? -99)
    );
    const bestOverall = ranked[0];
    const runnerUp = ranked[1];
    const bestTier0 = ranked.find((r) => r.tier === 0);
    const bestTier1 = ranked.find((r) => r.tier === 1);
    const bestTrackAware = ranked.find(
      (r) =>
        r.model === 'pooled_hierarchical_elasticnet' ||
        r.model === 'within_track_elasticnet' ||
        r.model === 'within_track_ridge' ||
        r.model === 'pooled_interaction_elasticnet' ||
        r.model === 'pooled_interaction_ridge'
    );
    const gbr = ranked.find((r) => r.model === 'global_gbr');

    const rhoWin = bestOverall?.spearman_rho ?? 0;
    const rho0 = bestTier0?.spearman_rho ?? 0;
    const rho1 = bestTier1?.spearman_rho ?? 0;
    const rhoTrack = bestTrackAware?.spearman_rho ?? 0;
    const rhoGbr = gbr?.spearman_rho ?? 0;
    const margin = 0.005;

    const trackBeatsNaive = rhoTrack > rho0 + margin;
    const trackBeatsGlobal = rhoTrack > rho1 + margin;
    const globalBeatsNaive = rho1 > rho0 + margin;
    const nW = f1Data.meta.totalWeekends;

    const targetLabel =
      targetMode === 'quali'
        ? 'Qualifying'
        : targetMode === 'race_post_quali'
          ? 'Post-Quali Race'
          : 'Pre-Quali Race';

    const winName = bestOverall ? (MODEL_LABELS[bestOverall.model] ?? bestOverall.model) : 'Model';
    const t0Name = bestTier0 ? (MODEL_LABELS[bestTier0.model] ?? bestTier0.model) : 'Baseline';
    const t1Name = bestTier1 ? (MODEL_LABELS[bestTier1.model] ?? bestTier1.model) : 'Global Ridge';
    const trackName = bestTrackAware
      ? (MODEL_LABELS[bestTrackAware.model] ?? bestTrackAware.model)
      : 'Track-Aware Model';

    const isPooledWinner =
      bestOverall?.model === 'pooled_hierarchical_elasticnet' ||
      bestOverall?.model === 'pooled_interaction_ridge' ||
      bestOverall?.model === 'pooled_interaction_elasticnet';
    const isWithinWinner =
      bestOverall?.model === 'within_track_ridge' ||
      bestOverall?.model === 'within_track_elasticnet';
    const isGbrWinner = bestOverall?.model === 'global_gbr';
    const isTier1Winner = bestOverall?.tier === 1;
    const isTier0Winner = bestOverall?.tier === 0;

    const gridRow =
      targetMode === 'race_post_quali'
        ? summaryRows.find((r) => r.model === 'quali_grid_baseline')
        : undefined;
    let gridCaveat = '';
    let sweepsGrid = false;
    if (gridRow && bestOverall && bestOverall.model !== 'quali_grid_baseline') {
      const gridMpe = gridRow.mean_pos_error ?? 99;
      const winMpe = bestOverall.mean_pos_error ?? 99;
      const gridP1 = gridRow.p1_hit ?? 0;
      const winP1 = bestOverall.p1_hit ?? 0;
      const gridRho = gridRow.spearman_rho ?? 0;
      const gridTau = gridRow.kendall_tau ?? 0;
      const winTau = bestOverall.kendall_tau ?? 0;
      const gridTop3 = gridRow.top3_hits ?? 0;
      const winTop3 = bestOverall.top3_hits ?? 0;

      const hasLowerMpe = gridMpe < winMpe;
      const hasHigherP1 = gridP1 > winP1;
      if (hasLowerMpe || hasHigherP1) {
        const parts: string[] = [];
        if (hasLowerMpe) {
          parts.push(`lower MPE (${gridMpe.toFixed(2)} vs ${winMpe.toFixed(2)} pos)`);
        }
        if (hasHigherP1) {
          parts.push(
            `higher P1 hit rate (${Math.round(gridP1 * 100)}% vs ${Math.round(winP1 * 100)}%)`
          );
        }
        gridCaveat = ` (Note: zero-ML Qualifying Grid Order still achieves ${parts.join(' and ')}.)`;
      } else if (rhoWin > gridRho && winTau > gridTau && winTop3 > gridTop3) {
        sweepsGrid = true;
        gridCaveat =
          ` (Sweeps Qualifying Grid Order across all 5 metrics: ρ ${rhoWin.toFixed(3)} vs ${gridRho.toFixed(3)}, ` +
          `τ ${winTau.toFixed(3)} vs ${gridTau.toFixed(3)}, MPE ${winMpe.toFixed(2)} vs ${gridMpe.toFixed(2)} pos, ` +
          `Top-3 ${(winTop3 * 3).toFixed(2)} vs ${(gridTop3 * 3).toFixed(2)}/3, and ${Math.round(winP1 * 100)}% vs ${Math.round(gridP1 * 100)}% P1 hit.)`;
      }
    }

    let headline: string;
    let statusTone: 'track' | 'global' | 'baseline' = 'baseline';

    if (isGbrWinner) {
      statusTone = rhoGbr > Math.max(rho0, rho1) + margin ? 'track' : 'global';
      headline =
        rhoGbr > Math.max(rho0, rho1, rhoTrack) + margin
          ? `Non-linear ${winName} leads ${targetLabel} across ${nW} GPs (ρ = ${rhoGbr.toFixed(3)}).`
          : `${winName} edges ${targetLabel} across ${nW} GPs in a near-tie with linear models.`;
    } else if (isWithinWinner) {
      if (trackBeatsGlobal && trackBeatsNaive) {
        statusTone = 'track';
        headline = `Per-circuit ${winName} beats both Global Ridge and naive baselines on ${targetLabel} across ${nW} GPs.`;
      } else {
        statusTone = trackBeatsNaive ? 'global' : 'baseline';
        headline = `${winName} tops ${targetLabel} across ${nW} GPs, within ±0.005 ρ of simpler tiers.`;
      }
    } else if (isPooledWinner) {
      if (trackBeatsGlobal && trackBeatsNaive) {
        statusTone = 'track';
        headline = sweepsGrid
          ? `${winName} sweeps ${targetLabel} across ${nW} GPs (ρ = ${rhoWin.toFixed(3)}), beating Qualifying Grid Order on ρ, τ, MPE, Top-3, and P1 hit.`
          : `Track-aware ${winName} leads ${targetLabel} across ${nW} GPs (ρ = ${rhoWin.toFixed(3)}), beating ${t0Name} and Global Ridge.`;
      } else {
        statusTone = trackBeatsNaive ? 'global' : 'baseline';
        headline = `${winName} edges ${targetLabel} across ${nW} GPs (narrow margin over simpler tiers).`;
      }
    } else if (isTier1Winner) {
      if (globalBeatsNaive) {
        statusTone = 'global';
        headline = `Track-agnostic ${winName} leads ${targetLabel} across ${nW} GPs — per-circuit splits add no extra lift.`;
      } else {
        statusTone = 'baseline';
        headline = `${winName} matches zero-ML ${t0Name} on ${targetLabel} across ${nW} GPs (no clear ML separation).`;
      }
    } else if (isTier0Winner) {
      statusTone = 'baseline';
      headline = `Zero-ML ${winName} still leads ${targetLabel} across ${nW} GPs — added complexity does not beat the baseline.`;
    } else {
      headline = `${winName} leads ${targetLabel} across ${nW} GPs (ρ = ${rhoWin.toFixed(3)}).`;
    }

    const fmtMargin = (a: number, b: number) => `${a - b >= 0 ? '+' : ''}${(a - b).toFixed(3)}`;
    const runnerLabel = runnerUp ? `${MODEL_LABELS[runnerUp.model] ?? runnerUp.model} (ρ = ${(runnerUp.spearman_rho ?? 0).toFixed(3)})` : 'runner-up';
    const explanation =
      `#1 ${winName} achieves ρ = ${rhoWin.toFixed(3)} (MPE ${(bestOverall?.mean_pos_error ?? 0).toFixed(2)} pos, ${Math.round((bestOverall?.p1_hit ?? 0) * 100)}% P1 hit rate) ahead of ${runnerLabel}.${gridCaveat} ` +
      `By complexity tier: best Tier 0 ${t0Name} = ${rho0.toFixed(3)}, best Tier 1 ${t1Name} = ${rho1.toFixed(3)} (${fmtMargin(rho1, rho0)} vs T0), best Tier 2 track-aware ${trackName} = ${rhoTrack.toFixed(3)} (${fmtMargin(rhoTrack, rho1)} vs T1), and Gradient Boosted Trees = ${rhoGbr.toFixed(3)}.`;

    return {
      bestOverall,
      bestTier0,
      bestTier1,
      bestTrackSpec: bestTrackAware,
      trackBeatsNaive,
      trackBeatsGlobal,
      statusTone,
      headline,
      explanation,
    };
  }, [summaryRows, targetMode]);

  const teamPriorQualiRho =
    f1Data.backtest.qualiSummary.find((r) => r.model === 'team_prior_baseline')?.spearman_rho ?? 0;
  const teamPriorRaceRho =
    f1Data.backtest.raceSummary.find((r) => r.model === 'team_prior_baseline')?.spearman_rho ?? 0;

  const ladderChartData = useMemo(
    () =>
      summaryRows.map((r) => {
        const rawRho = Number((r.spearman_rho ?? 0).toFixed(3));
        return {
          model: MODEL_SHORT_LABELS[r.model] ?? r.model,
          fullName: MODEL_LABELS[r.model] ?? r.label ?? r.model,
          tierLabel: r.tier_label ?? `Tier ${r.tier ?? 2}`,
          rho: Math.max(0, rawRho),
          rawRho,
          mpe: Number((r.mean_pos_error ?? 0).toFixed(2)),
          row: r,
        };
      }),
    [summaryRows]
  );

  const orderEffect = f1Data.orderEffect?.[targetMode];
  const { orderChartData, orderDomain } = useMemo(() => {
    if (!orderEffect?.models.length) {
      return {
        orderChartData: [] as Array<Record<string, string | number | null>>,
        orderDomain: [0.45, 0.9] as [number, number],
      };
    }
    const stages = orderEffect.models[0].bins.map((b) => b.stage);
    let minVal = 1;
    let maxVal = 0;
    const rows = stages.map((stage, idx) => {
      const pt: Record<string, string | number | null> = { stage };
      for (const m of orderEffect.models) {
        const v = m.bins[idx]?.spearmanRho ?? null;
        pt[m.model] = v !== null ? Number(v.toFixed(3)) : null;
        if (v !== null) {
          if (v < minVal) minVal = v;
          if (v > maxVal) maxVal = v;
        }
      }
      return pt;
    });
    const lo = Math.max(0, Math.floor(minVal * 20) / 20 - 0.05);
    const hi = Math.min(1, Math.ceil(maxVal * 20) / 20 + 0.05);
    return {
      orderChartData: rows,
      orderDomain: [Number(lo.toFixed(2)), Number(hi.toFixed(2))] as [number, number],
    };
  }, [orderEffect]);

  const seatSwap = f1Data.seatSwapCheck;
  const seatSwapNarrative = useMemo(() => {
    if (!seatSwap?.rows.length) return null;
    const r2 = seatSwap.rows.find((r) => r.roundNum === seatSwap.switchRound - 1);
    const r3 = seatSwap.rows.find((r) => r.roundNum === seatSwap.switchRound);
    const rLast = seatSwap.rows[seatSwap.rows.length - 1];
    const fmt = (v: number | null | undefined, isQuali: boolean) => {
      if (v === null || v === undefined || !Number.isFinite(v)) return '—';
      return `${v >= 0 ? '+' : ''}${v.toFixed(isQuali ? 3 : 2)}${isQuali ? 's' : ''}`;
    };
    const isQuali = targetMode === 'quali';
    const r2Car = fmt(isQuali ? r2?.qualiConstructorRollingForm : r2?.raceConstructorRollingForm, isQuali);
    const r3Car = fmt(isQuali ? r3?.qualiConstructorRollingForm : r3?.raceConstructorRollingForm, isQuali);
    const r3Off = fmt(
      isQuali ? r3?.qualiDriverWithinConstructorOffset : r3?.raceDriverWithinConstructorOffset,
      isQuali
    );
    const rLastOff = fmt(
      isQuali ? rLast?.qualiDriverWithinConstructorOffset : rLast?.raceDriverWithinConstructorOffset,
      isQuali
    );
    return { r2Car, r3Car, r3Off, rLastOff, rLastRound: rLast?.roundNum ?? 17 };
  }, [seatSwap, targetMode]);

  const ladderMaxRho = useMemo(
    () => Math.max(0.85, ...ladderChartData.map((d) => d.rho)),
    [ladderChartData]
  );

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
      if (yearFilter !== 'all' && String(w.year) !== yearFilter) continue;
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
            weekend: `${w.year} ${formatCircuitLabel(w.circuitKey, f1Data.circuits)}`,
            circuitKey: w.circuitKey,
          });
        }
      }
    }
    return pts;
  }, [targetMode, effectiveScatterModel, circuitFilter, yearFilter]);

  const filteredWeekendMetrics = useMemo(
    () =>
      perWeekendRows
        .filter(
          (r) =>
            r.model === effectiveScatterModel &&
            (circuitFilter === 'all' || r.circuit_key === circuitFilter) &&
            (yearFilter === 'all' || String(r.year) === yearFilter)
        )
        .sort((a, b) => b.year - a.year || a.circuit_key.localeCompare(b.circuit_key)),
    [perWeekendRows, effectiveScatterModel, circuitFilter, yearFilter]
  );

  const totalModelWeekends = useMemo(
    () => perWeekendRows.filter((r) => r.model === effectiveScatterModel).length,
    [perWeekendRows, effectiveScatterModel]
  );

  return (
    <div className="mx-auto max-w-7xl space-y-8 px-4 py-8 sm:px-6">
      {/* Header + Target Switch */}
      <section className="flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-1.5">
          <p className="text-[11px] font-bold tracking-[0.14em] text-accent uppercase">
            Strict Leave-One-Year-Out Cross-Validation · {f1Data.meta.totalWeekends} GPs (
            {f1Data.meta.years[0]}–{f1Data.meta.years[f1Data.meta.years.length - 1]})
          </p>
          <h1 className="text-[28px] leading-[1.12] font-bold tracking-[-0.025em] text-ink-primary sm:text-[36px]">
            Model Validation &amp; Complexity Ladder
          </h1>
          <p className="editorial-measure text-[15px] leading-relaxed text-ink-secondary">
            Before trusting a track-specific model, test it against simpler alternatives. Every
            model below is evaluated out-of-sample from zero-skill guessing baselines up through
            global linear models, track-specific regressions, and non-linear trees.
          </p>
        </div>

        <div
          role="radiogroup"
          aria-label="Validation target"
          className="grid w-full grid-cols-3 rounded-full border border-hairline bg-surface-subtle p-1 sm:inline-flex sm:w-auto"
        >
          {(
            [
              ['quali', 'Qualifying Grid', 'Qualifying'],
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
              className={`rounded-full px-2.5 py-1.5 text-center text-[12px] font-semibold whitespace-nowrap transition-colors sm:px-3.5 sm:text-[13px] ${
                targetMode === mode
                  ? 'bg-accent-fill text-white shadow-xs'
                  : 'text-ink-secondary hover:text-ink-primary'
              }`}
            >
              <span className="sm:hidden">{mobileLabel}</span>
              <span className="hidden sm:inline">{fullLabel}</span>
            </button>
          ))}
        </div>
      </section>

      {/* Honest Empirical Hypothesis Verdict */}
      <section className="rounded-2xl border border-hairline bg-surface p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="max-w-3xl space-y-1.5">
            <div className="inline-flex items-center gap-1.5 text-[11px] font-bold tracking-wider uppercase text-ink-secondary">
              {verdict.statusTone === 'track' ? (
                <CheckCircle2 size={14} className="text-regime-fast" aria-hidden="true" />
              ) : verdict.statusTone === 'global' ? (
                <Scale size={14} className="text-accent" aria-hidden="true" />
              ) : (
                <AlertTriangle size={14} className="text-regime-medium" aria-hidden="true" />
              )}
              Empirical Verdict · Does Added Model Complexity Beat Simpler Baselines?
            </div>
            <h2 className="text-[18px] font-bold tracking-tight text-ink-primary">
              {verdict.headline}
            </h2>
            <p className="text-[13.5px] leading-relaxed text-ink-secondary">
              {verdict.explanation}
            </p>
          </div>

          {/* 3-Tier Quick Compare Cards */}
          <div className="grid grid-cols-3 gap-2 tabular-nums sm:min-w-[330px] sm:gap-2.5">
            <div className="rounded-xl border border-hairline bg-surface-subtle p-2.5 sm:p-3">
              <p className="text-[10px] font-bold tracking-wider text-regime-medium uppercase">
                Best Tier 0
              </p>
              <p className="mt-1 text-[20px] font-bold text-ink-primary">
                {(verdict.bestTier0?.spearman_rho ?? 0).toFixed(3)}
              </p>
              <p className="text-[10.5px] leading-tight text-ink-secondary sm:text-[11px]">
                {verdict.bestTier0 ? MODEL_SHORT_LABELS[verdict.bestTier0.model] : '—'}
              </p>
            </div>
            <div className="rounded-xl border border-hairline bg-surface-subtle p-2.5 sm:p-3">
              <p className="text-[10px] font-bold tracking-wider text-accent uppercase">
                Best Global
              </p>
              <p className="mt-1 text-[20px] font-bold text-ink-primary">
                {(verdict.bestTier1?.spearman_rho ?? 0).toFixed(3)}
              </p>
              <p className="text-[10.5px] leading-tight text-ink-secondary sm:text-[11px]">
                {verdict.bestTier1 ? MODEL_SHORT_LABELS[verdict.bestTier1.model] : '—'}
              </p>
            </div>
            <div className="rounded-xl border border-hairline bg-surface-subtle p-2.5 sm:p-3">
              <p className="text-[10px] font-bold tracking-wider text-regime-fast uppercase">
                Best Track
              </p>
              <p className="mt-1 text-[20px] font-bold text-ink-primary">
                {(verdict.bestTrackSpec?.spearman_rho ?? 0).toFixed(3)}
              </p>
              <p className="text-[10.5px] leading-tight text-ink-secondary sm:text-[11px]">
                {verdict.bestTrackSpec ? MODEL_SHORT_LABELS[verdict.bestTrackSpec.model] : '—'}
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* L1: Complexity Ladder Visual Bar Chart + Full Metrics Table */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <section className="min-w-0 rounded-2xl border border-hairline bg-surface p-5 lg:col-span-5">
          <div className="mb-3 space-y-1">
            <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
              Complexity Ladder (Spearman ρ)
            </h2>
            <p className="text-[12px] text-ink-secondary">
              Higher is better (0.00 = random shuffle, 1.00 = exact grid order).
            </p>
          </div>
          <div className="h-[390px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={ladderChartData}
                layout="vertical"
                margin={{ top: 4, right: 24, left: 6, bottom: 4 }}
              >
                <CartesianGrid
                  strokeDasharray="3 3"
                  stroke="var(--color-hairline)"
                  opacity={0.45}
                  horizontal={false}
                />
                <XAxis
                  type="number"
                  domain={[0, ladderMaxRho > 0.85 ? 1.0 : 0.85]}
                  ticks={ladderMaxRho > 0.85 ? [0, 0.25, 0.5, 0.75, 1.0] : [0, 0.2, 0.4, 0.6, 0.8]}
                  tick={{ fontSize: 11, fill: 'var(--color-ink-secondary)' }}
                />
                <YAxis
                  type="category"
                  dataKey="model"
                  width={102}
                  tick={{ fontSize: 11, fill: 'var(--color-ink-primary)', fontWeight: 600 }}
                />
                <ReferenceLine x={0} stroke="var(--color-ink-tertiary)" />
                <Tooltip
                  labelFormatter={(_, payload) => {
                    const p = payload?.[0]?.payload as
                      | { fullName?: string; tierLabel?: string }
                      | undefined;
                    return p ? `${p.fullName} · ${p.tierLabel}` : '';
                  }}
                  formatter={(
                    _v: number,
                    _name: string,
                    props: { payload?: { rawRho: number; mpe: number } }
                  ) => [
                    `ρ = ${(props.payload?.rawRho ?? 0).toFixed(3)} (MPE ${(props.payload?.mpe ?? 0).toFixed(2)} pos)`,
                    'LOYO',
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
                <Bar dataKey="rho" radius={[0, 6, 6, 0]} isAnimationActive={false}>
                  {ladderChartData.map((entry) => (
                    <Cell key={entry.model} fill={tierBarColor(entry.row)} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-2 flex flex-wrap items-center gap-3 text-[11px] text-ink-secondary">
            <span className="inline-flex items-center gap-1">
              <span className="h-2 w-2 rounded-full bg-[#D97706]" />
              Tier 0 Guessing / Sort
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="h-2 w-2 rounded-full bg-[#0071E3]" />
              Tier 1 Global Ridge
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="h-2 w-2 rounded-full bg-[#059669]" />
              Tier 2 Track-Specific
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="h-2 w-2 rounded-full bg-[#E11D48]" />
              Tree Check
            </span>
          </div>
        </section>

        <section className="min-w-0 overflow-hidden rounded-2xl border border-hairline bg-surface lg:col-span-7">
          <div className="border-b border-hairline px-5 py-3.5">
            <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
              Full Out-of-Sample Ladder ({f1Data.meta.totalWeekends} Weekends, Mean LOYO Metrics)
            </h2>
            <p className="text-[12px] text-ink-secondary">
              Sorted by Spearman rank correlation (ρ). Click any non-random row to inspect its
              predicted-vs-actual scatter below.
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-[12px] tabular-nums">
              <thead>
                <tr className="border-b border-hairline bg-surface-subtle/60 text-[10px] font-semibold tracking-wider whitespace-nowrap text-ink-tertiary uppercase">
                  <th className="px-2 py-2.5 sm:px-3">Tier</th>
                  <th className="px-2 py-2.5">Model</th>
                  <th className="px-2 py-2.5 text-right normal-case">ρ</th>
                  <th className="px-2 py-2.5 text-right normal-case">τ</th>
                  <th className="px-2 py-2.5 text-right">MPE</th>
                  <th className="px-2 py-2.5 text-right">Top-3</th>
                  <th className="px-2 py-2.5 text-right sm:px-3">P1</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline/60">
                {summaryRows.map((row, idx) => {
                  const isSelected = row.model === effectiveScatterModel;
                  const canInspect = row.model !== 'random_shuffle';
                  return (
                    <tr
                      key={row.model}
                      onClick={() => canInspect && setScatterModel(row.model)}
                      className={`${canInspect ? 'cursor-pointer hover:bg-surface-subtle/80' : 'opacity-75'} ${
                        isSelected ? 'bg-accent/6' : ''
                      }`}
                    >
                      <td className="px-2 py-2 whitespace-nowrap sm:px-3">
                        <span
                          className={`inline-block rounded-full border px-2 py-0.5 text-[10px] font-bold ${tierBadgeStyle(row.tier)}`}
                        >
                          T{row.tier ?? 2}
                        </span>
                      </td>
                      <td className="px-2 py-2">
                        <div className="font-semibold text-ink-primary">
                          {MODEL_LABELS[row.model] ?? row.label ?? row.model}
                          {idx === 0 && (
                            <span className="ml-1.5 inline-block whitespace-nowrap rounded-full bg-regime-fast-bg px-1.5 py-0.5 text-[10px] font-bold text-regime-fast">
                              Top ρ
                            </span>
                          )}
                        </div>
                        {formatHypothesis(row) && (
                          <div className="max-w-[165px] truncate text-[10.5px] text-ink-tertiary sm:max-w-[260px]">
                            {formatHypothesis(row)}
                          </div>
                        )}
                      </td>
                      <td className="px-2 py-2 text-right font-bold text-ink-primary">
                        {row.spearman_rho !== null ? row.spearman_rho.toFixed(3) : '—'}
                      </td>
                      <td className="px-2 py-2 text-right text-ink-secondary">
                        {row.kendall_tau !== null ? row.kendall_tau.toFixed(3) : '—'}
                      </td>
                      <td className="px-2 py-2 text-right text-ink-secondary">
                        {row.mean_pos_error !== null ? `${row.mean_pos_error.toFixed(2)}` : '—'}
                      </td>
                      <td className="px-2 py-2 text-right text-ink-secondary">
                        {row.top3_hits !== null ? (
                          row.top3_hits >= 0.999 ? (
                            <span className="rounded-full bg-regime-fast-bg px-2 py-0.5 text-[10.5px] font-bold text-regime-fast">
                              3/3
                            </span>
                          ) : (
                            `${(row.top3_hits * 3).toFixed(1)}/3`
                          )
                        ) : (
                          '—'
                        )}
                      </td>
                      <td className="px-3 py-2 text-right text-ink-secondary">
                        {row.p1_hit !== null ? `${Math.round(row.p1_hit * 100)}%` : '—'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {/* L2: Predicted vs. Actual Scatter + Per-Weekend Diagnostics */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <section className="min-w-0 rounded-2xl border border-hairline bg-surface p-5 lg:col-span-6">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
                Out-of-Fold Predicted vs. Actual
              </h2>
              <p className="text-[12px] text-ink-secondary">
                {MODEL_LABELS[effectiveScatterModel]} ·{' '}
                {targetMode === 'quali' ? 'Qualifying Δ vs. median (s)' : 'Sunday finish position'}
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-[12px]">
              <select
                aria-label="Inspect model"
                value={effectiveScatterModel}
                onChange={(e) => setScatterModel(e.target.value as ModelKey)}
                className="max-w-full min-w-0 rounded-lg border border-hairline bg-surface-subtle px-2.5 py-1 font-semibold text-ink-primary"
              >
                {selectableModels.map((r) => (
                  <option key={r.model} value={r.model}>
                    {MODEL_SHORT_LABELS[r.model] ?? r.model}
                  </option>
                ))}
              </select>
              <select
                aria-label="Filter year"
                value={yearFilter}
                onChange={(e) => setYearFilter(e.target.value)}
                className="max-w-full min-w-0 rounded-lg border border-hairline bg-surface-subtle px-2.5 py-1 font-semibold text-ink-primary"
              >
                <option value="all">All Years</option>
                {[...f1Data.meta.years]
                  .sort((a, b) => b - a)
                  .map((yr) => (
                    <option key={yr} value={String(yr)}>
                      {yr}
                    </option>
                  ))}
              </select>
              <select
                aria-label="Filter circuit"
                value={circuitFilter}
                onChange={(e) => setCircuitFilter(e.target.value)}
                className="max-w-full min-w-0 rounded-lg border border-hairline bg-surface-subtle px-2.5 py-1 font-semibold text-ink-primary"
              >
                <option value="all">All Circuits ({f1Data.meta.circuits.length})</option>
                {[...f1Data.meta.circuits]
                  .sort((a, b) =>
                    formatCircuitLabel(a, f1Data.circuits).localeCompare(
                      formatCircuitLabel(b, f1Data.circuits)
                    )
                  )
                  .map((ck) => (
                    <option key={ck} value={ck}>
                      {formatCircuitLabel(ck, f1Data.circuits)}
                    </option>
                  ))}
              </select>
            </div>
          </div>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 8, right: 16, bottom: 16, left: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--color-hairline)" opacity={0.45} />
                <XAxis
                  type="number"
                  dataKey="x"
                  name="Predicted"
                  tick={{ fontSize: 11, fill: 'var(--color-ink-secondary)' }}
                  label={{
                    value: targetMode === 'quali' ? 'Predicted Δ (s)' : 'Predicted Score',
                    position: 'insideBottom',
                    offset: -8,
                    fontSize: 11,
                    fill: 'var(--color-ink-tertiary)',
                  }}
                />
                <YAxis
                  type="number"
                  dataKey="y"
                  name="Actual"
                  tick={{ fontSize: 11, fill: 'var(--color-ink-secondary)' }}
                  label={{
                    value: targetMode === 'quali' ? 'Actual Δ (s)' : 'Actual Pos',
                    angle: -90,
                    position: 'insideLeft',
                    fontSize: 11,
                    fill: 'var(--color-ink-tertiary)',
                  }}
                />
                <ZAxis range={[36, 36]} />
                <Tooltip
                  cursor={{ strokeDasharray: '3 3' }}
                  formatter={(v: number, name: string) => [Number(v).toFixed(2), name]}
                  labelFormatter={(_, payload) => {
                    const p = payload?.[0]?.payload as { driver?: string; weekend?: string } | undefined;
                    return p ? `${p.driver} · ${p.weekend}` : '';
                  }}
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
                <Scatter data={scatterPoints} isAnimationActive={false}>
                  {scatterPoints.map((pt, i) => (
                    <Cell key={i} fill={getCircuitColor(pt.circuitKey)} fillOpacity={0.82} />
                  ))}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="min-w-0 overflow-hidden rounded-2xl border border-hairline bg-surface lg:col-span-6">
          <div className="flex flex-wrap items-start justify-between gap-2 border-b border-hairline px-5 py-3.5">
            <div>
              <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
                Per-Weekend Breakdown · {MODEL_SHORT_LABELS[effectiveScatterModel]}
              </h2>
              <p className="text-[12px] text-ink-secondary">
                Showing {filteredWeekendMetrics.length} of {totalModelWeekends} weekends — scroll to
                inspect circuits disrupted by rain, crashes, or strategy.
              </p>
            </div>
          </div>
          <div className="max-h-80 overflow-auto">
            <table className="w-full border-collapse text-left text-[12px] tabular-nums">
              <thead className="sticky top-0 z-10 bg-surface-subtle">
                <tr className="border-b border-hairline text-[10.5px] font-semibold tracking-wider whitespace-nowrap text-ink-tertiary uppercase">
                  <th className="px-4 py-2">Weekend</th>
                  <th className="px-2.5 py-2 text-right">
                    Spearman <span className="normal-case">ρ</span>
                  </th>
                  <th className="px-2.5 py-2 text-right">Mean Pos Err</th>
                  <th className="px-2.5 py-2 text-right">Top-3</th>
                  <th className="px-4 py-2 text-right">P1</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline/60">
                {filteredWeekendMetrics.map((w) => (
                  <tr key={`${w.year}-${w.circuit_key}`} className="hover:bg-surface-subtle/60">
                    <td className="px-4 py-2 font-semibold whitespace-nowrap text-ink-primary">
                      <span
                        className="mr-2 inline-block h-2 w-2 rounded-full"
                        style={{ backgroundColor: getCircuitColor(w.circuit_key) }}
                      />
                      {w.year} {formatCircuitLabel(w.circuit_key, f1Data.circuits)}
                    </td>
                    <td className="px-2.5 py-2 text-right font-bold text-ink-primary">
                      {w.spearman_rho !== null ? w.spearman_rho.toFixed(3) : '—'}
                    </td>
                    <td className="px-2.5 py-2 text-right text-ink-secondary">
                      {w.mean_pos_error !== null ? `${w.mean_pos_error.toFixed(2)} pos` : '—'}
                    </td>
                    <td className="px-2.5 py-2 text-right text-ink-secondary">
                      {w.top3_hits !== null ? (
                        Math.round(w.top3_hits * 3) === 3 ? (
                          <span className="rounded-full bg-regime-fast-bg px-2 py-0.5 text-[10px] font-bold text-regime-fast">
                            3/3
                          </span>
                        ) : (
                          `${Math.round(w.top3_hits * 3)}/3`
                        )
                      ) : (
                        '—'
                      )}
                    </td>
                    <td className="px-4 py-2 text-right">
                      {w.p1_hit === 1 ? (
                        <span className="rounded-full bg-regime-fast-bg px-2 py-0.5 text-[10px] font-bold text-regime-fast">
                          Hit
                        </span>
                      ) : (
                        <span className="text-ink-tertiary">Miss</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {/* Within-Season Order Effect & Driver-in-Constructor Nesting */}
      {(orderEffect || seatSwap) && (
        <section className="space-y-4">
          <div className="space-y-1">
            <p className="text-[11px] font-bold tracking-[0.14em] text-accent uppercase">
              Round 1 → Round 24 Dynamics · Driver-in-Constructor Nesting
            </p>
            <h2 className="text-[20px] font-bold tracking-tight text-ink-primary sm:text-[24px]">
              Within-Season Order Effect &amp; Driver-in-Constructor Nesting
            </h2>
            <p className="editorial-measure text-[13.5px] leading-relaxed text-ink-secondary">
              Tracks how predictive accuracy evolves across full 24-race calendars (2023–2026) and
              verifies that decomposing rolling form into{' '}
              <strong className="text-ink-primary">Car Prior + Driver|Car Offset</strong> transfers
              cleanly across mid-season seat swaps.
            </p>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* Left Card: Season Progression LineChart + Early vs Late Pills */}
            {orderEffect && (
              <section className="flex min-w-0 flex-col justify-between gap-4 rounded-2xl border border-hairline bg-surface p-5 lg:col-span-5">
                <div className="space-y-1">
                  <h3 className="text-[16px] font-bold tracking-tight text-ink-primary">
                    Season Progression (Round 1 → Round 24)
                  </h3>
                  <p className="text-[12px] text-ink-secondary">
                    Mean Spearman ρ across 6 calendar stages ({orderEffect.years.join(', ')}).
                  </p>
                </div>

                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart
                      data={orderChartData}
                      margin={{ top: 8, right: 16, left: -10, bottom: 4 }}
                    >
                      <CartesianGrid
                        strokeDasharray="3 3"
                        stroke="var(--color-hairline)"
                        opacity={0.45}
                      />
                      <XAxis
                        dataKey="stage"
                        interval={0}
                        padding={{ left: 8, right: 8 }}
                        tick={{ fontSize: 10, fill: 'var(--color-ink-secondary)' }}
                      />
                      <YAxis
                        domain={orderDomain}
                        tickFormatter={(v) => Number(v).toFixed(2)}
                        tick={{ fontSize: 11, fill: 'var(--color-ink-secondary)' }}
                      />
                      <Tooltip
                        formatter={(value: number, name: string) => [
                          `ρ = ${Number(value).toFixed(3)}`,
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
                      <Legend
                        wrapperStyle={{ fontSize: '11px', paddingTop: '6px' }}
                        iconType="line"
                      />
                      {orderEffect.models.map((m) => {
                        const meta = ORDER_SERIES_META[m.model];
                        return (
                          <Line
                            key={m.model}
                            type="monotone"
                            dataKey={m.model}
                            name={meta.label}
                            stroke={meta.color}
                            strokeWidth={meta.width}
                            strokeDasharray={meta.dash}
                            dot={{ r: 3, fill: meta.color }}
                            activeDot={{ r: 5 }}
                            isAnimationActive={false}
                          />
                        );
                      })}
                    </LineChart>
                  </ResponsiveContainer>
                </div>

                {/* Early (R1–8) vs Late (R17–24) Δρ & p-value pills */}
                <div className="grid grid-cols-1 gap-2 tabular-nums sm:grid-cols-2">
                  {orderEffect.models.map((m) => {
                    const meta = ORDER_SERIES_META[m.model];
                    const delta = m.deltaLateMinusEarly;
                    const pVal = m.pValue;
                    return (
                      <div
                        key={m.model}
                        className="rounded-xl border border-hairline bg-surface-subtle/70 px-2.5 py-2"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-1">
                          <span className="inline-flex min-w-0 items-center gap-1.5 text-[10.5px] leading-tight font-bold text-ink-primary sm:text-[11px]">
                            <span
                              className="h-2 w-2 shrink-0 rounded-full"
                              style={{ backgroundColor: meta.color }}
                              aria-hidden="true"
                            />
                            <span>{meta.label}</span>
                          </span>
                          <span
                            className={`shrink-0 rounded-full px-1.5 py-0.5 text-[9.5px] font-bold ${
                              delta !== null && delta >= 0
                                ? 'bg-regime-fast-bg text-regime-fast'
                                : 'bg-surface text-ink-secondary'
                            }`}
                          >
                            {delta !== null
                              ? `Δρ ${delta >= 0 ? '+' : ''}${delta.toFixed(3)}`
                              : '—'}
                          </span>
                        </div>
                        <div className="mt-1 flex items-center justify-between text-[11px] text-ink-secondary">
                          <span>
                            R1–8 <strong className="text-ink-primary">{m.earlyRho?.toFixed(3) ?? '—'}</strong>{' '}
                            → R17–24 <strong className="text-ink-primary">{m.lateRho?.toFixed(3) ?? '—'}</strong>
                          </span>
                          <span className="text-ink-tertiary">
                            {pVal !== null ? (pVal < 0.001 ? 'p < .001' : `p = ${pVal.toFixed(3)}`) : ''}
                          </span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </section>
            )}

            {/* Right Card: Seat-Swap Reality Check — Liam Lawson */}
            {seatSwap && (
              <section className="flex min-w-0 flex-col justify-between gap-3 overflow-hidden rounded-2xl border border-hairline bg-surface lg:col-span-7">
                <div className="border-b border-hairline px-5 py-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="text-[16px] font-bold tracking-tight text-ink-primary">
                      Seat-Swap Reality Check — Liam Lawson ({seatSwap.year}{' '}
                      <span className="text-ink-secondary">Red Bull → Racing Bulls</span>)
                    </h3>
                    <span className="rounded-full bg-accent/10 px-2.5 py-0.5 text-[11px] font-bold text-accent">
                      R{seatSwap.switchRound} Suzuka Switch
                    </span>
                  </div>
                  <p className="mt-1 text-[12px] text-ink-secondary">
                    Causal out-of-sample decomposition entering each weekend (prior rounds only,
                    zero leakage).
                  </p>
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full border-collapse text-left text-[12px] tabular-nums">
                    <thead>
                      <tr className="border-b border-hairline bg-surface-subtle/60 text-[10px] font-semibold tracking-wider whitespace-nowrap text-ink-tertiary uppercase">
                        <th className="px-3 py-2">Rd</th>
                        <th className="px-2.5 py-2">GP</th>
                        <th className="px-2.5 py-2">Team</th>
                        <th className="px-2.5 py-2 text-right">Car Prior</th>
                        <th className="px-2.5 py-2 text-right">Driver Offset</th>
                        <th className="px-2.5 py-2 text-right">Hier. Prior</th>
                        <th className="px-2.5 py-2 text-right">Pooled Hier.</th>
                        <th className="px-3 py-2 text-right">Actual</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-hairline/60 whitespace-nowrap">
                      {seatSwap.rows.map((row) => {
                        const isSwitch = row.roundNum === seatSwap.switchRound;
                        const isQuali = targetMode === 'quali';
                        const carPrior = isQuali
                          ? row.qualiConstructorRollingForm
                          : row.raceConstructorRollingForm;
                        const driverOffset = isQuali
                          ? row.qualiDriverWithinConstructorOffset
                          : row.raceDriverWithinConstructorOffset;
                        const hierRank = isQuali
                          ? row.qualiHierarchicalPriorPredRank
                          : row.raceHierarchicalPriorPredRank;
                        const pooledRank = isQuali
                          ? row.qualiPooledHierarchicalPredRank
                          : targetMode === 'race_post_quali'
                            ? row.racePostQualiHierarchicalPredRank
                            : row.racePooledHierarchicalPredRank;
                        const actualPos = isQuali ? row.actualQualiPos : row.actualRacePos;

                        const fmtPrior = (v: number | null) => {
                          if (v === null || !Number.isFinite(v)) return '—';
                          return `${v >= 0 ? '+' : ''}${v.toFixed(isQuali ? 3 : 2)}${isQuali ? 's' : ''}`;
                        };

                        return (
                          <tr
                            key={`${row.year}-${row.roundNum}-${row.circuitKey}`}
                            className={
                              isSwitch
                                ? 'bg-accent/[0.08] font-medium'
                                : 'hover:bg-surface-subtle/60'
                            }
                          >
                            <td className="px-3 py-2 font-bold text-ink-primary">
                              R{row.roundNum}
                            </td>
                            <td className="px-2.5 py-2 text-ink-primary">
                              <span title={row.eventName}>
                                {formatCircuitLabel(row.circuitKey, f1Data.circuits)}
                              </span>
                              {isSwitch && (
                                <span className="ml-1.5 rounded-full bg-accent-fill px-1.5 py-0.5 text-[9.5px] font-bold text-white uppercase">
                                  Swap
                                </span>
                              )}
                            </td>
                            <td className="px-2.5 py-2">
                              <span className="inline-flex items-center gap-1.5 text-ink-primary">
                                <span
                                  className="h-2.5 w-2.5 shrink-0 rounded-full"
                                  style={{ backgroundColor: getTeamColor(row.team) }}
                                  aria-hidden="true"
                                />
                                <span>{row.team}</span>
                              </span>
                            </td>
                            <td
                              className={`px-2.5 py-2 text-right font-mono text-[11.5px] ${
                                carPrior !== null && carPrior < -0.01
                                  ? 'font-semibold text-regime-fast'
                                  : 'text-ink-secondary'
                              }`}
                            >
                              {fmtPrior(carPrior)}
                            </td>
                            <td className="px-2.5 py-2 text-right font-mono text-[11.5px] text-ink-secondary">
                              {fmtPrior(driverOffset)}
                            </td>
                            <td className="px-2.5 py-2 text-right font-semibold text-ink-secondary">
                              {hierRank !== null ? `P${hierRank}` : '—'}
                            </td>
                            <td className="px-2.5 py-2 text-right font-bold text-accent">
                              {pooledRank !== null ? `P${pooledRank}` : '—'}
                            </td>
                            <td className="px-3 py-2 text-right font-bold text-ink-primary">
                              {actualPos !== null ? `P${actualPos}` : '—'}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                {seatSwapNarrative && (
                  <p className="border-t border-hairline/70 bg-surface-subtle/40 px-5 py-3 text-[12.5px] leading-relaxed text-ink-secondary">
                    At <strong className="text-ink-primary">R{seatSwap.switchRound} Suzuka</strong>,{' '}
                    <code className="font-mono text-[11.5px] text-ink-primary">Car Prior</code>{' '}
                    immediately inherits Racing Bulls&apos; rolling baseline ({seatSwapNarrative.r2Car} at
                    Red Bull → {seatSwapNarrative.r3Car} at Racing Bulls) instead of carrying stale
                    chassis history. Meanwhile,{' '}
                    <code className="font-mono text-[11.5px] text-ink-primary">Driver Offset</code>{' '}
                    keeps tracking driver-vs-teammate form ({seatSwapNarrative.r3Off} at R{seatSwap.switchRound}{' '}
                    → {seatSwapNarrative.rLastOff} by R{seatSwapNarrative.rLastRound}).
                  </p>
                )}
              </section>
            )}
          </div>
        </section>
      )}

      {/* Beat 3: Honest Limits ("What It Shows, and What It Doesn't") */}
      <section className="grid grid-cols-1 gap-4 rounded-2xl border border-hairline bg-surface p-6 md:grid-cols-2">
        <div className="space-y-2">
          <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
            What This Validation Shows
          </h2>
          <ul className="space-y-1.5 text-[13.5px] leading-relaxed text-ink-secondary">
            <li>
              • <strong className="text-ink-primary">Real practice telemetry carries strong signal</strong>{' '}
              over random guessing (ρ = 0.00) and static team priors (ρ = {teamPriorQualiRho.toFixed(2)}{' '}
              Quali / {teamPriorRaceRho.toFixed(2)} Race).
            </li>
            <li>
              • <strong className="text-ink-primary">Bias-variance discipline matters:</strong>{' '}
              regularized linear models vs. trees and per-circuit splits are tested strictly
              out-of-sample across {f1Data.meta.totalRows.toLocaleString()} driver-weekends ({f1Data.meta.totalWeekends} GPs).
            </li>
            <li>
              • <strong className="text-ink-primary">Simpler baselines set the real bar:</strong>{' '}
              every added layer of complexity (global weights → circuit interactions → per-track
              models → non-linear trees) must earn its keep above naive sorting and Saturday&apos;s grid.
            </li>
          </ul>
        </div>
        <div className="space-y-2">
          <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
            What It Doesn&apos;t Show (and the Next Test)
          </h2>
          <ul className="space-y-1.5 text-[13.5px] leading-relaxed text-ink-secondary">
            <li>
              • <strong className="text-ink-primary">Unobserved car &amp; fuel state:</strong>{' '}
              mid-season upgrades, practice fuel loads, and engine modes are not published in open
              telemetry.
            </li>
            <li>
              • <strong className="text-ink-primary">Sunday stochasticity:</strong> safety cars,
              pit timing, weather shifts, and lap-1 incidents create hard ceilings on Race R².
            </li>
            <li>
              • <strong className="text-ink-primary">Next empirical test:</strong> incorporate
              high-frequency per-driver corner braking/exit-accel telemetry and weather/compound
              covariates to test whether explicit physics features beat Saturday&apos;s grid on
              high-degradation Sunday races.
            </li>
          </ul>
        </div>
      </section>

      {/* L3: Collapsible "Under the Hood" Technical Methods Drawer */}
      <section className="overflow-hidden rounded-2xl border border-hairline bg-surface">
        <button
          type="button"
          onClick={() => setUnderHoodOpen((v) => !v)}
          aria-expanded={underHoodOpen}
          className="flex w-full items-center justify-between px-5 py-4 text-left transition-colors hover:bg-surface-subtle/60"
        >
          <div>
            <p className="text-[11px] font-bold tracking-[0.12em] text-accent uppercase">
              Optional Deep Dive · L3 Methods
            </p>
            <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
              Under the Hood: Feature Pipeline, Stint Filtering &amp; Regularization
            </h2>
          </div>
          <span className="inline-flex items-center gap-1 rounded-full border border-hairline bg-surface-subtle px-3 py-1 text-[12px] font-semibold text-ink-secondary">
            {underHoodOpen ? (
              <>
                Hide <ChevronDown size={14} />
              </>
            ) : (
              <>
                Expand <ChevronRight size={14} />
              </>
            )}
          </span>
        </button>

        {underHoodOpen && (
          <div className="grid grid-cols-1 gap-4 border-t border-hairline p-5 md:grid-cols-2">
            <article className="space-y-2 rounded-xl border border-hairline bg-surface-subtle/50 p-4">
              <div className="flex items-center gap-2 text-accent">
                <Database size={16} aria-hidden="true" />
                <h3 className="text-[14px] font-bold text-ink-primary">
                  1. Open Telemetry Pipeline (No F1TV Required)
                </h3>
              </div>
              <p className="text-[13px] leading-relaxed text-ink-secondary">
                Combines locally cached 2022 FastF1 sessions with OpenF1&apos;s free-tier REST API
                (2023–2026, cached on disk with polite rate pacing). Standard weekends aggregate
                FP1+FP2+FP3; Sprint weekends integrate FP1 + Sprint Qualifying + Sprint Race without
                future leakage.
              </p>
            </article>

            <article className="space-y-2 rounded-xl border border-hairline bg-surface-subtle/50 p-4">
              <div className="flex items-center gap-2 text-regime-medium">
                <Layers size={16} aria-hidden="true" />
                <h3 className="text-[14px] font-bold text-ink-primary">
                  2. Entry-to-Exit Bounded Corner Corridors
                </h3>
              </div>
              <p className="text-[13px] leading-relaxed text-ink-secondary">
                Each corner spans braking onset to acceleration exit, clamped at non-overlapping
                Voronoi midpoints between consecutive turns. Taking minimum speed across the full
                corridor stays invariant to early- vs. late-apex lines and eliminated 15 chicane
                overlaps across the 5 core FastF1 circuits (plus 21 OpenF1-mapped circuits).
              </p>
            </article>

            <article className="space-y-2 rounded-xl border border-hairline bg-surface-subtle/50 p-4">
              <div className="flex items-center gap-2 text-regime-fast">
                <Scale size={16} aria-hidden="true" />
                <h3 className="text-[14px] font-bold text-ink-primary">
                  3. Stint Filtering &amp; Cross-Era Normalization
                </h3>
              </div>
              <p className="text-[13px] leading-relaxed text-ink-secondary">
                Quali-sim stints isolate 1–3 clean soft-tyre push laps; long-run race stints require
                5+ consecutive timed laps (fitting linear tyre-deg slopes in s/lap). Every feature
                is centered against that session&apos;s field median so regulation/tyre shifts across
                years cancel out.
              </p>
            </article>

            <article className="space-y-2 rounded-xl border border-hairline bg-surface-subtle/50 p-4">
              <div className="flex items-center gap-2 text-regime-slow">
                <Cpu size={16} aria-hidden="true" />
                <h3 className="text-[14px] font-bold text-ink-primary">
                  4. Strict LOYO Evaluation &amp; Regularization
                </h3>
              </div>
              <p className="text-[13px] leading-relaxed text-ink-secondary">
                Every model is trained strictly on other seasons (Leave-One-Year-Out) using nested
                RidgeCV (L2) and ElasticNetCV (L1+L2) with median imputation and z-score scaling
                fit exclusively inside each training fold.
              </p>
            </article>
          </div>
        )}
      </section>
    </div>
  );
}
