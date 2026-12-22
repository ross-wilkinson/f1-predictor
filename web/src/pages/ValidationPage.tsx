import { useMemo, useState } from 'react';
import {
  Activity,
  ArrowRight,
  ArrowUpRight,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  Database,
  Layers,
  Scale,
  ShieldCheck,
  SlidersHorizontal,
} from 'lucide-react';
import { Link } from 'react-router-dom';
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
  FEATURE_LABELS,
  MODEL_LABELS,
  MODEL_SHORT_LABELS,
  formatCircuitLabel,
  getTeamColor,
  type CausalModelMetricRow,
  type CornerRegimeMode,
  type ModelKey,
  type OrderEffectModelKey,
  type TargetMode,
} from '../types/f1';

type EvalSplit = 'primary' | 'stress2026';
type RaceScope = 'all' | 'classified';
type ValidationTab = 'ladder' | 'diagnostics' | 'ablations';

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
  if (tier === 3) {
    return 'bg-[#7C3AED]/10 text-[#6D28D9] dark:text-[#C4B5FD] border-[#7C3AED]/35 dark:border-[#A78BFA]/40';
  }
  return 'bg-regime-fast-bg text-regime-fast border-regime-fast/30';
}

function tierBarColor(row: CausalModelMetricRow): string {
  if (row.model === 'random_shuffle') return '#86868B';
  if (row.tier === 0) return '#D97706';
  if (row.tier === 1) return '#0071E3';
  if (row.tier === 3) return '#7C3AED';
  if (row.model === 'global_gbr') return '#E11D48';
  return '#059669';
}

function formatFeatureName(feature: string): string {
  if (FEATURE_LABELS[feature]) return FEATURE_LABELS[feature];
  return feature
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

function targetShortLabel(target: TargetMode): string {
  if (target === 'quali') return 'Quali';
  if (target === 'race_post_quali') return 'Post-Quali';
  return 'Pre-Quali';
}

function formatCoveragePct(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return `${(v * 100).toFixed(1)}%`;
}

function formatPValue(p: number | null | undefined): string {
  if (p === null || p === undefined || !Number.isFinite(p)) return '—';
  if (p < 1e-10) return 'p < 1e-10';
  if (p < 0.0001) return `p = ${p.toExponential(1)}`;
  if (p < 0.001) return `p = ${p.toFixed(5)}`;
  return `p = ${p.toFixed(3)}`;
}

function coverageDeltaTone(cov: number, nRows: number): string {
  if (nRows < 15) return 'text-ink-secondary';
  const diff = Math.abs(cov - 0.683);
  if (diff <= 0.08) return 'text-regime-fast';
  if (diff <= 0.16) return 'text-ink-primary';
  return 'text-regime-medium';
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

const REGIME_MODE_LABELS: Record<CornerRegimeMode, { title: string; desc: string }> = {
  fixed_kmh: {
    title: 'Fixed km/h (<130 / 130–210 / >210)',
    desc: 'Default physical speed thresholds',
  },
  era_quantile: {
    title: 'Era-Relative Quantiles',
    desc: 'Per-era apex speed quantiles',
  },
  lateral_g: {
    title: 'Lateral-G (v²κ)',
    desc: 'Pirelli-style corner load (<2.5g / 2.5–4.0g / >4.0g)',
  },
};

function getPrimaryBaselineBadge(row: CausalModelMetricRow): string | null {
  if (row.model === 'hierarchical_prior_baseline') return 'Hier. Prior';
  if (row.model === 'attrition_pure_history') return 'Attrition';
  if (row.model === 'quali_grid_baseline') return 'Post-Pen Grid';
  if (row.isPrimaryBaseline) return 'Baseline';
  return null;
}

function pickBestAndBaseline(rows: CausalModelMetricRow[]) {
  const ranked = [...rows].sort((a, b) => (b.spearman ?? -99) - (a.spearman ?? -99));
  const best = ranked[0];
  const baselines = rows
    .filter((r) => r.isPrimaryBaseline || r.model === 'quali_grid_baseline')
    .sort((a, b) => (b.spearman ?? -99) - (a.spearman ?? -99));
  const baseline = baselines[0] ?? ranked.find((r) => r.tier === 0);
  const deltaRho =
    best?.spearman != null && baseline?.spearman != null
      ? best.spearman - baseline.spearman
      : null;
  return { best, baseline, deltaRho };
}

export function ValidationPage() {
  const [targetMode, setTargetMode] = useState<TargetMode>('quali');
  const [evalSplit, setEvalSplit] = useState<EvalSplit>('primary');
  const [raceScope, setRaceScope] = useState<RaceScope>('all');
  const [activeTab, setActiveTab] = useState<ValidationTab>('ladder');
  const [scatterModel, setScatterModel] = useState<ModelKey>('pooled_hierarchical_elasticnet');
  const [circuitFilter, setCircuitFilter] = useState<string>('all');
  const [yearFilter, setYearFilter] = useState<string>('all');
  const [underHoodOpen, setUnderHoodOpen] = useState<boolean>(false);

  const causal = f1Data.causalValidation;

  const getRowsFor = (t: TargetMode): CausalModelMetricRow[] => {
    if (t === 'quali') {
      return evalSplit === 'primary' ? causal.quali.primary_2023_2025 : causal.quali.stress_2026;
    }
    const block = t === 'race_post_quali' ? causal.race_post_quali : causal.race;
    if (evalSplit === 'primary') {
      return raceScope === 'classified' ? block.classified_2023_2025 : block.primary_2023_2025;
    }
    return raceScope === 'classified' ? block.classified_stress_2026 : block.stress_2026;
  };

  const summaryRows = useMemo(
    () => getRowsFor(targetMode),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [causal, targetMode, evalSplit, raceScope]
  );

  const heroKpis = useMemo(
    () =>
      (
        [
          { key: 'quali' as const, title: 'Qualifying' },
          { key: 'race' as const, title: 'Pre-Quali Race' },
          { key: 'race_post_quali' as const, title: 'Post-Quali Race' },
        ] as const
      ).map((item) => ({
        ...item,
        ...pickBestAndBaseline(getRowsFor(item.key)),
      })),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [causal, evalSplit, raceScope]
  );

  const splitYears = useMemo(
    () =>
      evalSplit === 'primary'
        ? (f1Data.meta.primaryEvalYears ?? [2023, 2024, 2025])
        : (f1Data.meta.stressTestYears ?? [2026]),
    [evalSplit]
  );

  const perWeekendRows = useMemo(() => {
    const raw =
      targetMode === 'quali'
        ? f1Data.backtest.qualiPerWeekend
        : targetMode === 'race_post_quali'
          ? f1Data.backtest.racePostQualiPerWeekend
          : f1Data.backtest.racePerWeekend;
    const yrSet = new Set(splitYears);
    return raw.filter((r) => yrSet.has(r.year));
  }, [targetMode, splitYears]);

  const selectableModels = useMemo(
    () => summaryRows.filter((r) => r.model !== 'random_shuffle'),
    [summaryRows]
  );

  const effectiveScatterModel: ModelKey = selectableModels.some((r) => r.model === scatterModel)
    ? scatterModel
    : (selectableModels[0]?.model ?? 'pooled_hierarchical_elasticnet');

  const ladderChartData = useMemo(
    () =>
      summaryRows.map((r) => {
        const rawRho = Number((r.spearman ?? 0).toFixed(3));
        return {
          model: MODEL_SHORT_LABELS[r.model] ?? r.model,
          fullName: MODEL_LABELS[r.model] ?? r.label ?? r.model,
          tierLabel: r.tierLabel ?? `Tier ${r.tier ?? 2}`,
          rho: Math.max(0, rawRho),
          rawRho,
          mpe: Number((r.meanPosError ?? 0).toFixed(2)),
          row: r,
        };
      }),
    [summaryRows]
  );

  const ladderMaxRho = useMemo(
    () => Math.max(0.85, ...ladderChartData.map((d) => d.rho)),
    [ladderChartData]
  );

  const orderEffect = f1Data.orderEffect?.[targetMode];
  const { orderChartData, orderDomain, orderTicks } = useMemo(() => {
    if (!orderEffect?.models.length) {
      return {
        orderChartData: [] as Array<Record<string, string | number | null>>,
        orderDomain: [0.5, 0.9] as [number, number],
        orderTicks: [0.5, 0.6, 0.7, 0.8, 0.9],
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
    const lo = Math.max(0, Math.floor(minVal * 10) / 10 - 0.1);
    const hi = Math.min(1, Math.ceil(maxVal * 10) / 10);
    const ticks: number[] = [];
    for (let t = Math.round(lo * 10); t <= Math.round(hi * 10); t += 1) {
      ticks.push(Number((t / 10).toFixed(1)));
    }
    return {
      orderChartData: rows,
      orderDomain: [Number(lo.toFixed(2)), Number(hi.toFixed(2))] as [number, number],
      orderTicks: ticks,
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
    const r2Car = fmt(
      isQuali ? r2?.qualiConstructorRollingForm : r2?.raceConstructorRollingForm,
      isQuali
    );
    const r3Car = fmt(
      isQuali ? r3?.qualiConstructorRollingForm : r3?.raceConstructorRollingForm,
      isQuali
    );
    const r3Off = fmt(
      isQuali ? r3?.qualiDriverWithinConstructorOffset : r3?.raceDriverWithinConstructorOffset,
      isQuali
    );
    const rLastOff = fmt(
      isQuali
        ? rLast?.qualiDriverWithinConstructorOffset
        : rLast?.raceDriverWithinConstructorOffset,
      isQuali
    );
    return { r2Car, r3Car, r3Off, rLastOff, rLastRound: rLast?.roundNum ?? 17 };
  }, [seatSwap, targetMode]);

  const effectiveYearFilter =
    yearFilter === 'all' || splitYears.includes(Number(yearFilter)) ? yearFilter : 'all';

  const scatterPoints = useMemo(() => {
    const yrSet = new Set(splitYears);
    const pts: Array<{
      x: number;
      y: number;
      driver: string;
      weekend: string;
      circuitKey: string;
    }> = [];
    for (const w of f1Data.weekends) {
      if (!yrSet.has(w.year)) continue;
      if (circuitFilter !== 'all' && w.circuitKey !== circuitFilter) continue;
      if (effectiveYearFilter !== 'all' && String(w.year) !== effectiveYearFilter) continue;
      for (const d of w.drivers) {
        if (targetMode !== 'quali' && raceScope === 'classified' && d.raceClassified === false) {
          continue;
        }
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
  }, [
    splitYears,
    targetMode,
    raceScope,
    effectiveScatterModel,
    circuitFilter,
    effectiveYearFilter,
  ]);

  const filteredWeekendMetrics = useMemo(
    () =>
      perWeekendRows
        .filter(
          (r) =>
            r.model === effectiveScatterModel &&
            (circuitFilter === 'all' || r.circuit_key === circuitFilter) &&
            (effectiveYearFilter === 'all' || String(r.year) === effectiveYearFilter)
        )
        .sort((a, b) => b.year - a.year || a.circuit_key.localeCompare(b.circuit_key)),
    [perWeekendRows, effectiveScatterModel, circuitFilter, effectiveYearFilter]
  );

  const totalModelWeekends = useMemo(
    () => perWeekendRows.filter((r) => r.model === effectiveScatterModel).length,
    [perWeekendRows, effectiveScatterModel]
  );

  const cornerAB = causal.cornerRegimeAB;
  const targetCornerABRows = useMemo(
    () =>
      cornerAB.rows.filter(
        (r) => r.target === targetMode && r.model === 'pooled_hierarchical_elasticnet'
      ),
    [cornerAB.rows, targetMode]
  );

  const retainedCornerArm =
    cornerAB.arms.find((a) => a.regimeMode === cornerAB.defaultRetained) ?? cornerAB.arms[0];
  const fixedCornerArm = cornerAB.arms.find((a) => a.regimeMode === 'fixed_kmh');
  const lateralCornerArm = cornerAB.arms.find((a) => a.regimeMode === 'lateral_g');
  const eraCornerArm = cornerAB.arms.find((a) => a.regimeMode === 'era_quantile');

  const advancedDiag = causal.advancedDiagnostics;
  const bayesianCal = advancedDiag?.bayesianCalibration;
  const dynamicSS = advancedDiag?.dynamicStateSpace;
  const filteredCoverageRows = useMemo(
    () => (bayesianCal?.coverageTable ?? []).filter((r) => r.target === targetMode),
    [bayesianCal, targetMode]
  );
  const posteriorHighlights = bayesianCal?.posteriorHighlights;
  const activeMeff = posteriorHighlights?.horseshoeMeffByTarget[targetMode];
  const activeSplineFindings = useMemo(
    () =>
      (posteriorHighlights?.nonlinearSplineFindings ?? []).filter((f) => f.target === targetMode),
    [posteriorHighlights, targetMode]
  );
  const activeShapAudit =
    advancedDiag?.shapAudit[targetMode][evalSplit === 'primary' ? 'primary_2023_2025' : 'stress_2026'];

  const teamPriorQualiRho =
    causal.quali.primary_2023_2025.find((r) => r.model === 'team_prior_baseline')?.spearman ?? 0;
  const teamPriorRaceRho =
    causal.race.primary_2023_2025.find((r) => r.model === 'team_prior_baseline')?.spearman ?? 0;

  const qualiLeader = causal.verdict.qualiLeader;
  const preRaceLeader = causal.verdict.racePreQualiLeader;
  const postRaceLeader = causal.verdict.racePostQualiLeader;
  const postProperLeader = causal.verdict.racePostQualiProperScoringLeader;
  const post2026Leader = causal.verdict.racePostQuali2026Leader;
  const post2026ClassifiedLeader = useMemo(() => {
    const ranked = [...causal.race_post_quali.classified_stress_2026].sort(
      (a, b) => (b.spearman ?? -99) - (a.spearman ?? -99)
    );
    return ranked[0];
  }, [causal.race_post_quali.classified_stress_2026]);
  const dualGammPostQ = useMemo(
    () => causal.race_post_quali.primary_2023_2025.find((r) => r.model === 'dual_gpboost_gamm'),
    [causal.race_post_quali.primary_2023_2025]
  );

  const splitBadgeLabel =
    evalSplit === 'primary'
      ? `Primary 2023–2025 (${summaryRows[0]?.nWeekends ?? 70} GPs)`
      : `2026 Reg Break (${summaryRows[0]?.nWeekends ?? 23} GPs)`;

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-8 sm:px-6">
      {/* Header */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="space-y-1.5">
            <p className="text-[11px] font-bold tracking-[0.14em] text-accent uppercase">
              Strict Causal Forward-Chaining (train_year &lt; test_year) ·{' '}
              {f1Data.meta.totalWeekends} GPs ({f1Data.meta.years[0]}–
              {f1Data.meta.years[f1Data.meta.years.length - 1]})
            </p>
            <h1 className="text-[28px] leading-[1.12] font-bold tracking-[-0.025em] text-ink-primary sm:text-[36px]">
              Model Validation &amp; Complexity Ladder
            </h1>
            <p className="editorial-measure text-[15px] leading-relaxed text-ink-secondary">
              Strictly out-of-sample forward-chaining across 2023–2025 and the 2026 active-aero
              22-car regulation reset — zero future leakage.
            </p>
          </div>
          <Link
            to="/circuits"
            className="inline-flex shrink-0 items-center gap-1.5 rounded-full border border-hairline bg-surface-subtle px-3.5 py-1.5 text-[12.5px] font-semibold whitespace-nowrap text-accent transition-colors hover:border-accent"
          >
            Circuit Lab <ArrowRight size={13} aria-hidden="true" />
          </Link>
        </div>

        {/* Clean Top Control Strip: Target, Split, Race Scope */}
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-hairline bg-surface p-3.5">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[11px] font-semibold tracking-wider text-ink-tertiary uppercase">
              Target
            </span>
            <div
              role="radiogroup"
              aria-label="Validation target"
              className="inline-flex flex-wrap rounded-2xl border border-hairline bg-surface-subtle p-0.5 text-[12px] font-semibold sm:rounded-full"
            >
              {(
                [
                  ['quali', 'Qualifying'],
                  ['race', 'Race (Pre-Quali)'],
                  ['race_post_quali', 'Race (Post-Quali)'],
                ] as const
              ).map(([mode, label]) => (
                <button
                  key={mode}
                  type="button"
                  role="radio"
                  aria-checked={targetMode === mode}
                  onClick={() => setTargetMode(mode)}
                  className={`rounded-full px-3 py-1 whitespace-nowrap transition-colors ${
                    targetMode === mode
                      ? 'bg-accent-fill text-white shadow-xs'
                      : 'text-ink-secondary hover:text-ink-primary'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-[11px] font-semibold tracking-wider text-ink-tertiary uppercase">
                Split
              </span>
              <div
                role="radiogroup"
                aria-label="Evaluation split"
                className="inline-flex flex-wrap rounded-2xl border border-hairline bg-surface-subtle p-0.5 text-[12px] font-semibold sm:rounded-full"
              >
                <button
                  type="button"
                  role="radio"
                  aria-checked={evalSplit === 'primary'}
                  onClick={() => setEvalSplit('primary')}
                  className={`rounded-full px-3 py-1 whitespace-nowrap transition-colors ${
                    evalSplit === 'primary'
                      ? 'bg-accent-fill text-white shadow-xs'
                      : 'text-ink-secondary hover:text-ink-primary'
                  }`}
                >
                  Primary 2023–2025
                </button>
                <button
                  type="button"
                  role="radio"
                  aria-checked={evalSplit === 'stress2026'}
                  onClick={() => setEvalSplit('stress2026')}
                  className={`rounded-full px-3 py-1 whitespace-nowrap transition-colors ${
                    evalSplit === 'stress2026'
                      ? 'bg-accent-fill text-white shadow-xs'
                      : 'text-ink-secondary hover:text-ink-primary'
                  }`}
                >
                  2026 Reg Break
                </button>
              </div>
            </div>

            {targetMode !== 'quali' && (
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-[11px] font-semibold tracking-wider text-ink-tertiary uppercase">
                  Scope
                </span>
                <div
                  role="radiogroup"
                  aria-label="Race scope"
                  className="inline-flex flex-wrap rounded-2xl border border-hairline bg-surface-subtle p-0.5 text-[12px] font-semibold sm:rounded-full"
                >
                  <button
                    type="button"
                    role="radio"
                    aria-checked={raceScope === 'all'}
                    onClick={() => setRaceScope('all')}
                    className={`rounded-full px-3 py-1 whitespace-nowrap transition-colors ${
                      raceScope === 'all'
                        ? 'bg-accent-fill text-white shadow-xs'
                        : 'text-ink-secondary hover:text-ink-primary'
                    }`}
                  >
                    All Starters
                  </button>
                  <button
                    type="button"
                    role="radio"
                    aria-checked={raceScope === 'classified'}
                    onClick={() => setRaceScope('classified')}
                    className={`rounded-full px-3 py-1 whitespace-nowrap transition-colors ${
                      raceScope === 'classified'
                        ? 'bg-accent-fill text-white shadow-xs'
                        : 'text-ink-secondary hover:text-ink-primary'
                    }`}
                  >
                    Classified Finishers
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Executive Hero KPI Strip + Crisp 2-Line Verdict */}
      <section aria-label="Executive causal validation summary" className="space-y-3">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-3 tabular-nums">
          {heroKpis.map((kpi) => {
            const isSelected = targetMode === kpi.key;
            const rhoVal = kpi.best?.spearman ?? 0;
            const mpeVal = kpi.best?.meanPosError ?? 0;
            const baseLabel = kpi.baseline
              ? (MODEL_SHORT_LABELS[kpi.baseline.model] ?? kpi.baseline.label)
              : 'Baseline';
            const topLabel = kpi.best
              ? (MODEL_SHORT_LABELS[kpi.best.model] ?? kpi.best.label)
              : '—';
            const positiveDelta = kpi.deltaRho !== null && kpi.deltaRho >= 0;

            return (
              <button
                key={kpi.key}
                type="button"
                onClick={() => setTargetMode(kpi.key)}
                className={`rounded-2xl border p-4 text-left transition-colors ${
                  isSelected
                    ? 'border-accent bg-surface ring-1 ring-accent/35'
                    : 'border-hairline bg-surface hover:border-ink-tertiary/50'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[12px] font-bold tracking-tight text-ink-primary">
                    {kpi.title}
                  </span>
                  {kpi.deltaRho !== null && (
                    <span
                      className={`rounded-full px-2 py-0.5 text-[11px] font-bold ${
                        positiveDelta
                          ? 'bg-regime-fast-bg text-regime-fast'
                          : 'bg-surface-subtle text-ink-secondary'
                      }`}
                    >
                      <span className="normal-case">Δρ</span>{' '}
                      {positiveDelta ? '+' : ''}
                      {kpi.deltaRho.toFixed(3)} vs {baseLabel}
                    </span>
                  )}
                </div>

                <div className="mt-2.5 flex items-baseline justify-between gap-2">
                  <div>
                    <span className="text-[26px] font-bold tracking-tight text-ink-primary">
                      {rhoVal.toFixed(3)}
                    </span>
                    <span className="ml-1.5 text-[11.5px] font-medium text-ink-tertiary normal-case">
                      Spearman ρ
                    </span>
                  </div>
                  <div className="text-right">
                    <span className="text-[14px] font-bold text-ink-primary">
                      {mpeVal.toFixed(2)} pos
                    </span>
                    <span className="block text-[10.5px] text-ink-tertiary">Mean Pos Error</span>
                  </div>
                </div>

                <p className="mt-2 truncate border-t border-hairline/60 pt-2 text-[11.5px] text-ink-secondary">
                  Top: <strong className="text-ink-primary">{topLabel}</strong> · Base:{' '}
                  {kpi.baseline?.spearman?.toFixed(3) ?? '—'} (
                  {kpi.baseline?.meanPosError?.toFixed(2) ?? '—'} pos)
                </p>
              </button>
            );
          })}
        </div>

        {/* Crisp 2-Line Empirical Verdict */}
        <div className="flex items-start gap-2.5 rounded-2xl border border-hairline bg-surface px-4 py-3">
          <CheckCircle2 size={16} className="mt-0.5 shrink-0 text-regime-fast" aria-hidden="true" />
          <div className="min-w-0 space-y-0.5">
            <p className="text-[13px] font-bold text-ink-primary">
              {evalSplit === 'stress2026' ? (
                <>
                  2026 22-car / active-aero reset:{' '}
                  {post2026Leader
                    ? `${MODEL_SHORT_LABELS[post2026Leader.model] ?? post2026Leader.label} leads Post-Q All (ρ = ${post2026Leader.spearman.toFixed(3)})`
                    : 'Dual GPB → GAMM leads Post-Q All'}
                  {post2026ClassifiedLeader
                    ? ` & ${MODEL_SHORT_LABELS[post2026ClassifiedLeader.model] ?? post2026ClassifiedLeader.label} leads Post-Q Cls (ρ = ${post2026ClassifiedLeader.spearman?.toFixed(3)})`
                    : ''}{' '}
                  while Pooled Hier EN leads Quali ({heroKpis[0]?.best?.spearman?.toFixed(3) ?? '0.876'})
                  &amp; Pre-Q ({heroKpis[1]?.best?.spearman?.toFixed(3) ?? '0.713'}).
                </>
              ) : (
                <>
                  Causal Forward-Chaining (2023–2025):{' '}
                  {MODEL_SHORT_LABELS[qualiLeader.model] ?? qualiLeader.label} leads Qualifying (
                  <span className="normal-case">ρ</span> = {qualiLeader.spearman.toFixed(3)}) ·{' '}
                  {MODEL_SHORT_LABELS[preRaceLeader.model] ?? preRaceLeader.label} leads Pre-Quali (
                  {preRaceLeader.spearman.toFixed(3)}) &amp; Post-Quali point{' '}
                  <span className="normal-case">ρ</span> ({postRaceLeader.spearman.toFixed(3)}).
                </>
              )}
            </p>
            <p className="text-[12.5px] leading-snug text-ink-secondary">
              {evalSplit === 'stress2026' ? (
                causal.verdict.regBreak2026Note
              ) : (
                <>
                  {postProperLeader ? (
                    <>
                      {MODEL_SHORT_LABELS[postProperLeader.model] ?? postProperLeader.label} leads
                      Post-Q Win Brier ({postProperLeader.brierWin.toFixed(4)}, LogLoss{' '}
                      {postProperLeader.logLossWin.toFixed(3)}, P1{' '}
                      {(postProperLeader.p1HitRate * 100).toFixed(1)}%)
                      {post2026ClassifiedLeader
                        ? ` & 2026 Cls (${post2026ClassifiedLeader.spearman?.toFixed(3)})`
                        : ''}
                      {dualGammPostQ?.orderLogScore != null
                        ? `; Dual GPB → GAMM leads Post-Q OLS (${dualGammPostQ.orderLogScore.toFixed(2)}, ρ = ${dualGammPostQ.spearman?.toFixed(3)})`
                        : ''}
                      {post2026Leader
                        ? ` & 2026 All (${post2026Leader.spearman.toFixed(3)})`
                        : ''}
                      ; excluding DNFs lifts 2023–2025 classified peak to{' '}
                      <span className="normal-case">ρ</span> ={' '}
                      {causal.verdict.racePostQualiClassifiedLeader.spearman.toFixed(3)}.
                    </>
                  ) : (
                    causal.verdict.attritionVsRegressionNote
                  )}
                </>
              )}
            </p>
          </div>
        </div>
      </section>

      {/* 3 Progressive-Disclosure Sub-Tabs */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline pb-3">
        <div
          role="tablist"
          aria-label="Validation views"
          className="inline-flex flex-wrap gap-1 rounded-2xl border border-hairline bg-surface-subtle p-1 sm:rounded-full"
        >
          {(
            [
              ['ladder', 'Model Ladder'],
              ['diagnostics', 'Diagnostics & Learning'],
              ['ablations', 'Ablations & Reality Checks'],
            ] as const
          ).map(([tabKey, label]) => {
            const active = activeTab === tabKey;
            return (
              <button
                key={tabKey}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setActiveTab(tabKey)}
                className={`rounded-full px-3.5 py-1.5 text-[12.5px] font-semibold whitespace-nowrap transition-colors ${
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

        <span className="text-[12px] font-medium text-ink-tertiary tabular-nums">
          {splitBadgeLabel}
          {targetMode !== 'quali' &&
            ` · ${raceScope === 'classified' ? 'Classified Finishers' : 'All Starters'}`}
        </span>
      </div>

      {/* TAB 1: Model Ladder (Default) */}
      {activeTab === 'ladder' && (
        <div
          role="tabpanel"
          className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(0,4.2fr)_minmax(0,7.8fr)] lg:items-stretch"
        >
          <section className="flex min-w-0 flex-col rounded-2xl border border-hairline bg-surface p-5">
            <div className="mb-3 space-y-1">
              <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
                Complexity Ladder (Spearman <span className="normal-case">ρ</span>)
              </h2>
              <p className="text-[12px] text-ink-secondary">
                {splitBadgeLabel} · {summaryRows.length} models · Higher{' '}
                <span className="normal-case">ρ</span> is better.
              </p>
            </div>
            <div className="min-h-[700px] flex-1 w-full">
              <ResponsiveContainer width="100%" height="100%" minHeight={700}>
                <BarChart
                  data={ladderChartData}
                  layout="vertical"
                  barCategoryGap="16%"
                  margin={{ top: 4, right: 14, left: 2, bottom: 4 }}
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
                    ticks={
                      ladderMaxRho > 0.85 ? [0, 0.25, 0.5, 0.75, 1.0] : [0, 0.2, 0.4, 0.6, 0.8]
                    }
                    tick={{ fontSize: 11, fill: 'var(--color-ink-secondary)' }}
                  />
                  <YAxis
                    type="category"
                    dataKey="model"
                    width={136}
                    tick={{ fontSize: 10, fill: 'var(--color-ink-primary)', fontWeight: 600 }}
                  />
                  <ReferenceLine x={0} stroke="var(--color-ink-tertiary)" />
                  <Tooltip
                    cursor={{ fill: 'var(--color-ink-tertiary)', fillOpacity: 0.14 }}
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
                      evalSplit === 'stress2026' ? '2026 Reg Break' : 'Causal Primary',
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
            <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1.5 border-t border-hairline/60 pt-2.5 text-[11px] text-ink-secondary">
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-[#D97706]" />
                Tier 0 · Baselines / Prior
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-[#0071E3]" />
                Tier 1 · Global Ridge
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-[#059669]" />
                Tier 2 · Track / Attrition
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-[#7C3AED]" />
                Tier 3 · Bayesian / Mixed-Effects
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-[#E11D48]" />
                Tree Check
              </span>
            </div>
          </section>

          <section className="flex min-w-0 flex-col overflow-hidden rounded-2xl border border-hairline bg-surface">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-5 py-3.5">
              <div>
                <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
                  {summaryRows.length}-Model Causal Ladder ({splitBadgeLabel})
                </h2>
                <p className="text-[12px] text-ink-secondary">
                  Ranked by Spearman <span className="normal-case">ρ</span> · Click any model row
                  to inspect scatter &amp; weekend diagnostics.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setActiveTab('diagnostics')}
                className="inline-flex items-center gap-1 rounded-full border border-hairline bg-surface-subtle px-2.5 py-1 text-[11px] font-semibold text-accent hover:border-accent"
              >
                Inspect {MODEL_SHORT_LABELS[effectiveScatterModel]}
                <ArrowUpRight size={12} aria-hidden="true" />
              </button>
            </div>
            <div className="flex-1 overflow-x-auto lg:overflow-x-visible">
              <table className="w-full border-collapse text-left text-[11px] tabular-nums">
                <thead>
                  <tr className="border-b border-hairline bg-surface-subtle/60 text-[9.5px] font-semibold tracking-[0.02em] whitespace-nowrap text-ink-tertiary uppercase">
                    <th className="py-2 pr-1 pl-3">Tier</th>
                    <th className="px-1.5 py-2">Model</th>
                    <th className="px-1 py-2 text-right normal-case">ρ</th>
                    <th className="px-1 py-2 text-right normal-case">τ</th>
                    <th className="px-1 py-2 text-right">MPE</th>
                    <th className="px-1 py-2 text-right">Top-3</th>
                    <th className="px-1 py-2 text-right">P1</th>
                    <th
                      className="px-1 py-2 text-right"
                      title="Winner Brier score (lower is better)"
                    >
                      Win Brier
                    </th>
                    <th
                      className="px-1 py-2 text-right"
                      title="Top-3 Brier score (lower is better)"
                    >
                      Top-3 Brier
                    </th>
                    <th
                      className="py-2 pr-3 pl-1 text-right"
                      title="Full-order log score (higher is better)"
                    >
                      Order Log
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-hairline/60 whitespace-nowrap">
                  {summaryRows.map((row, idx) => {
                    const isSelected = row.model === effectiveScatterModel;
                    const canInspect = row.model !== 'random_shuffle';
                    const baselineBadge = getPrimaryBaselineBadge(row);
                    return (
                      <tr
                        key={row.model}
                        title={row.hypothesis || undefined}
                        onClick={() => canInspect && setScatterModel(row.model)}
                        className={`${
                          canInspect ? 'cursor-pointer hover:bg-surface-subtle/80' : 'opacity-75'
                        } ${isSelected ? 'bg-accent/6' : ''}`}
                      >
                        <td className="py-2 pr-1 pl-3">
                          <span
                            className={`inline-block rounded-full border px-1.5 py-0.5 text-[9.5px] font-bold ${tierBadgeStyle(row.tier)}`}
                          >
                            T{row.tier ?? 2}
                          </span>
                        </td>
                        <td className="max-w-[248px] px-1.5 py-2">
                          <div className="flex items-center gap-1.5 font-semibold text-ink-primary">
                            <span
                              className="truncate"
                              title={MODEL_LABELS[row.model] ?? row.label ?? row.model}
                            >
                              {MODEL_LABELS[row.model] ?? row.label ?? row.model}
                            </span>
                            {idx === 0 && (
                              <span className="shrink-0 rounded-full bg-regime-fast-bg px-1.5 py-0.5 text-[9px] font-bold text-regime-fast">
                                Top <span className="normal-case">ρ</span>
                              </span>
                            )}
                            {baselineBadge && (
                              <span className="shrink-0 rounded-full border border-hairline bg-surface-subtle px-1.5 py-0.5 text-[9px] font-semibold text-ink-secondary">
                                {baselineBadge}
                              </span>
                            )}
                          </div>
                        </td>
                        <td className="px-1 py-2 text-right font-bold text-ink-primary">
                          {row.spearman !== null ? row.spearman.toFixed(3) : '—'}
                        </td>
                        <td className="px-1 py-2 text-right text-ink-secondary">
                          {row.kendall !== null
                            ? (Math.abs(row.kendall) < 0.0005 ? 0 : row.kendall).toFixed(3)
                            : '—'}
                        </td>
                        <td className="px-1 py-2 text-right text-ink-secondary">
                          {row.meanPosError !== null ? `${row.meanPosError.toFixed(2)}` : '—'}
                        </td>
                        <td className="px-1 py-2 text-right text-ink-secondary">
                          {row.top3Hits !== null ? (
                            row.top3Hits >= 0.999 ? (
                              <span className="rounded-full bg-regime-fast-bg px-1.5 py-0.5 text-[9.5px] font-bold text-regime-fast">
                                3/3
                              </span>
                            ) : (
                              `${(row.top3Hits * 3).toFixed(1)}/3`
                            )
                          ) : (
                            '—'
                          )}
                        </td>
                        <td className="px-1 py-2 text-right text-ink-secondary">
                          {row.p1HitRate !== null ? `${Math.round(row.p1HitRate * 100)}%` : '—'}
                        </td>
                        <td className="px-1 py-2 text-right text-ink-secondary">
                          {row.brierWin !== null ? row.brierWin.toFixed(4) : '—'}
                        </td>
                        <td className="px-1 py-2 text-right text-ink-secondary">
                          {row.brierTop3 !== null ? row.brierTop3.toFixed(4) : '—'}
                        </td>
                        <td className="py-2 pr-3 pl-1 text-right text-ink-secondary">
                          {row.orderLogScore !== null ? row.orderLogScore.toFixed(2) : '—'}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}

      {/* TAB 2: Diagnostics & Learning */}
      {activeTab === 'diagnostics' && (
        <div role="tabpanel" className="space-y-6">
          {/* Within-Season Order Effect Learning Curve */}
          {orderEffect && (
            <section className="rounded-2xl border border-hairline bg-surface p-5">
              <div className="mb-4 flex flex-wrap items-start justify-between gap-2">
                <div>
                  <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
                    Within-Season Order Effect (Round 1 → Round 24)
                  </h2>
                  <p className="text-[12px] text-ink-secondary">
                    Mean Spearman <span className="normal-case">ρ</span> across 6 calendar stages (
                    {orderEffect.years.join(', ')}) comparing frozen telemetry against online nested
                    priors.
                  </p>
                </div>
              </div>

              <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
                <div className="h-64 min-w-0 lg:col-span-7">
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
                        ticks={orderTicks}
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

                <div className="grid grid-cols-1 content-start gap-2.5 sm:grid-cols-2 lg:col-span-5 lg:grid-cols-1 tabular-nums">
                  {orderEffect.models.map((m) => {
                    const meta = ORDER_SERIES_META[m.model];
                    const delta = m.deltaLateMinusEarly;
                    const pVal = m.pValue;
                    return (
                      <div
                        key={m.model}
                        className="rounded-xl border border-hairline bg-surface-subtle/60 px-3 py-2.5"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="inline-flex min-w-0 items-center gap-1.5 text-[12px] font-bold text-ink-primary">
                            <span
                              className="h-2 w-2 shrink-0 rounded-full"
                              style={{ backgroundColor: meta.color }}
                              aria-hidden="true"
                            />
                            <span className="truncate">{meta.label}</span>
                          </span>
                          <span
                            className={`shrink-0 rounded-full px-2 py-0.5 text-[10px] font-bold ${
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
                        <div className="mt-1 flex items-center justify-between text-[11.5px] text-ink-secondary">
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
              </div>
            </section>
          )}

          {/* Predicted vs. Actual Scatter + Per-Weekend Breakdown */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <section className="min-w-0 rounded-2xl border border-hairline bg-surface p-5 lg:col-span-6">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
                    Out-of-Sample Predicted vs. Actual
                  </h2>
                  <p className="text-[12px] text-ink-secondary">
                    {MODEL_LABELS[effectiveScatterModel]} ·{' '}
                    {targetMode === 'quali'
                      ? 'Qualifying Δ vs. median (s)'
                      : 'Sunday finish position'}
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
                    value={effectiveYearFilter}
                    onChange={(e) => setYearFilter(e.target.value)}
                    className="max-w-full min-w-0 rounded-lg border border-hairline bg-surface-subtle px-2.5 py-1 font-semibold text-ink-primary"
                  >
                    <option value="all">All Split Years</option>
                    {[...splitYears]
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
                    <CartesianGrid
                      strokeDasharray="3 3"
                      stroke="var(--color-hairline)"
                      opacity={0.45}
                    />
                    <XAxis
                      type="number"
                      dataKey="x"
                      name="Predicted"
                      tick={{ fontSize: 11, fill: 'var(--color-ink-secondary)' }}
                      label={{
                        value: targetMode === 'quali' ? 'Predicted Δ / Rank' : 'Predicted Score',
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
                        const p = payload?.[0]?.payload as
                          | { driver?: string; weekend?: string }
                          | undefined;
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
              <div className="border-b border-hairline px-5 py-3.5">
                <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
                  Per-Weekend Breakdown · {MODEL_SHORT_LABELS[effectiveScatterModel]}
                </h2>
                <p className="text-[12px] text-ink-secondary">
                  Showing {filteredWeekendMetrics.length} of {totalModelWeekends} weekends in{' '}
                  {evalSplit === 'primary' ? '2023–2025' : '2026'}.
                </p>
              </div>
              <div className="max-h-72 overflow-auto">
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
        </div>
      )}

      {/* TAB 3: Ablations & Reality Checks */}
      {activeTab === 'ablations' && (
        <div role="tabpanel" className="space-y-6">
          {/* Bayesian Uncertainty Calibration & Posterior Diagnostics */}
          {bayesianCal && posteriorHighlights && (
            <section className="overflow-hidden rounded-2xl border border-hairline bg-surface">
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-hairline px-5 py-4">
                <div className="space-y-1">
                  <div className="inline-flex items-center gap-1.5 text-[11px] font-bold tracking-wider text-[#6D28D9] uppercase dark:text-[#C4B5FD]">
                    <ShieldCheck size={13} className="shrink-0" aria-hidden="true" />
                    <span>
                      Tier 3 Posterior Diagnostics ·{' '}
                      {targetMode === 'quali'
                        ? 'Bayesian Quali GAMM'
                        : 'Horseshoe-Spline Attrition'}
                    </span>
                  </div>
                  <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
                    Bayesian Uncertainty Calibration (<span className="normal-case">68% HDI</span>{' '}
                    Target = 68.3%) &amp; Posterior Diagnostics
                  </h2>
                  <p className="text-[12px] text-ink-secondary">
                    Out-of-sample rank interval coverage across 8 evaluation cohorts for{' '}
                    <strong className="text-ink-primary">{targetShortLabel(targetMode)}</strong>:
                    Dynamic State-Space Reverse-PL vs. Static Batch Bayesian GAMM, Pure-History
                    Attrition, and Covariate Attrition baselines.
                  </p>
                </div>
                <span className="inline-flex items-center gap-1.5 rounded-full border border-[#7C3AED]/30 bg-[#7C3AED]/10 px-3 py-1 text-[11.5px] font-bold text-[#6D28D9] dark:border-[#A78BFA]/40 dark:text-[#C4B5FD]">
                  Nominal 68.3% / 90.0%
                </span>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-[11.5px] tabular-nums">
                  <thead>
                    <tr className="border-b border-hairline bg-surface-subtle/60 text-[10px] font-semibold tracking-wider whitespace-nowrap text-ink-tertiary uppercase">
                      <th className="px-3.5 py-2.5">Cohort</th>
                      <th className="px-2 py-2.5 text-right">N</th>
                      <th className="px-2 py-2.5 text-right text-accent">
                        Dynamic 68% Cov (Width)
                      </th>
                      <th className="px-2 py-2.5 text-right">Bayesian 68% Cov (Width)</th>
                      <th className="px-2 py-2.5 text-right">Pure-Hist 68%</th>
                      <th className="px-2 py-2.5 text-right">Cov-Attr 68%</th>
                      <th className="px-3.5 py-2.5 text-right">Dynamic / Batch 90%</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-hairline/60 whitespace-nowrap">
                    {filteredCoverageRows.map((row) => (
                      <tr
                        key={`${row.target}-${row.cohortKey}`}
                        className={
                          row.cohortKey === 'eval_2023_2025' || row.cohortKey === 'stress_2026'
                            ? 'bg-accent/[0.03] hover:bg-surface-subtle/60'
                            : 'hover:bg-surface-subtle/60'
                        }
                      >
                        <td className="px-3.5 py-2.5 font-semibold text-ink-primary">
                          <span>{row.cohort}</span>
                          {row.nRows <= 5 && (
                            <span className="ml-1.5 rounded-full border border-hairline bg-surface-subtle px-1.5 py-0.5 text-[9.5px] font-semibold text-ink-tertiary">
                              tiny n
                            </span>
                          )}
                        </td>
                        <td className="px-2 py-2.5 text-right text-ink-secondary">
                          {row.nRows.toLocaleString()}
                        </td>
                        <td
                          className="px-2 py-2.5 text-right"
                          title={
                            row.dynamicModel
                              ? `Model: ${MODEL_LABELS[row.dynamicModel] ?? row.dynamicModel} · 90% HDI coverage: ${formatCoveragePct(row.dynamicCoverage90)}`
                              : undefined
                          }
                        >
                          {row.dynamicCoverage68 != null ? (
                            <>
                              <span
                                className={`font-bold ${coverageDeltaTone(row.dynamicCoverage68, row.nRows)}`}
                              >
                                {formatCoveragePct(row.dynamicCoverage68)}
                              </span>{' '}
                              <span className="text-[11px] text-ink-tertiary">
                                ({row.dynamicWidth68 != null ? row.dynamicWidth68.toFixed(1) : '—'} pos)
                              </span>
                            </>
                          ) : (
                            <span className="text-ink-tertiary">—</span>
                          )}
                        </td>
                        <td className="px-2 py-2.5 text-right">
                          <span
                            className={`font-bold ${coverageDeltaTone(row.bayesianCoverage68, row.nRows)}`}
                          >
                            {formatCoveragePct(row.bayesianCoverage68)}
                          </span>{' '}
                          <span className="text-[11px] text-ink-tertiary">
                            ({row.bayesianWidth68.toFixed(1)} pos)
                          </span>
                        </td>
                        <td className="px-2 py-2.5 text-right text-ink-secondary">
                          {formatCoveragePct(row.pureHistoryCoverage68)}
                        </td>
                        <td className="px-2 py-2.5 text-right text-ink-secondary">
                          {formatCoveragePct(row.covariateAttritionCoverage68)}
                        </td>
                        <td className="px-3.5 py-2.5 text-right font-semibold text-ink-primary">
                          <span>{formatCoveragePct(row.dynamicCoverage90)}</span>
                          <span className="mx-1 text-ink-tertiary">/</span>
                          <span className="text-ink-secondary">
                            {formatCoveragePct(row.bayesianCoverage90)}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Posterior Highlight Pills + MCMC R-hat note */}
              <div className="space-y-3 border-t border-hairline/70 bg-surface-subtle/40 px-5 py-3.5">
                <div className="grid grid-cols-1 gap-2.5 md:grid-cols-3 tabular-nums">
                  <div className="rounded-xl border border-hairline bg-surface px-3.5 py-2.5">
                    <p className="text-[10px] font-bold tracking-wider text-ink-tertiary uppercase">
                      Student-t <span className="normal-case">ν</span> (Quali Heavy Tails)
                    </p>
                    <p className="mt-0.5 text-[14px] font-bold text-ink-primary normal-case">
                      ν = {posteriorHighlights.studentTNuRange.min.toFixed(2)}–
                      {posteriorHighlights.studentTNuRange.max.toFixed(2)}
                    </p>
                    <p className="mt-0.5 text-[11px] text-ink-secondary">
                      {Object.entries(posteriorHighlights.studentTNuRange.byFold)
                        .map(([yr, v]) => `${yr}: ${v.toFixed(2)}`)
                        .join(' · ')}
                    </p>
                  </div>

                  <div className="rounded-xl border border-hairline bg-surface px-3.5 py-2.5">
                    <p className="text-[10px] font-bold tracking-wider text-ink-tertiary uppercase">
                      Horseshoe <span className="normal-case">m_eff</span> Active Features
                    </p>
                    <p className="mt-0.5 text-[14px] font-bold text-ink-primary">
                      {activeMeff
                        ? `${targetShortLabel(targetMode)}: ${activeMeff.min.toFixed(1)}–${activeMeff.max.toFixed(1)} / ${activeMeff.nDesignCols}`
                        : '—'}
                    </p>
                    <p className="mt-0.5 text-[11px] text-ink-secondary">
                      Q {posteriorHighlights.horseshoeMeffByTarget.quali.min.toFixed(1)}–
                      {posteriorHighlights.horseshoeMeffByTarget.quali.max.toFixed(1)}/
                      {posteriorHighlights.horseshoeMeffByTarget.quali.nDesignCols} · Race{' '}
                      {posteriorHighlights.horseshoeMeffByTarget.race.min.toFixed(1)}–
                      {posteriorHighlights.horseshoeMeffByTarget.race.max.toFixed(1)}/
                      {posteriorHighlights.horseshoeMeffByTarget.race.nDesignCols} · Post-Q{' '}
                      {posteriorHighlights.horseshoeMeffByTarget.race_post_quali.min.toFixed(1)}–
                      {posteriorHighlights.horseshoeMeffByTarget.race_post_quali.max.toFixed(1)}/
                      {posteriorHighlights.horseshoeMeffByTarget.race_post_quali.nDesignCols}
                    </p>
                  </div>

                  <div className="rounded-xl border border-hairline bg-surface px-3.5 py-2.5">
                    <p className="text-[10px] font-bold tracking-wider text-ink-tertiary uppercase">
                      Key Nonlinear B-Splines ({targetShortLabel(targetMode)})
                    </p>
                    <div className="mt-1 flex flex-wrap gap-1.5">
                      {activeSplineFindings.map((sp) => (
                        <span
                          key={`${sp.target}-${sp.feature}`}
                          className="rounded-full border border-[#7C3AED]/25 bg-[#7C3AED]/8 px-2 py-0.5 text-[10.5px] font-semibold text-[#6D28D9] dark:text-[#C4B5FD]"
                          title={`max |mean spline| = ${sp.maxAbsMean.toFixed(3)}, active in ${sp.foldsActive}/4 folds`}
                        >
                          {formatFeatureName(sp.feature)} · {sp.foldsActive}/4
                        </span>
                      ))}
                    </div>
                    <p className="mt-1 text-[10.5px] text-ink-tertiary">
                      Cross-target leads: Official Starting Grid, Qualifying Time Δ, Sector 2 Δ
                    </p>
                  </div>
                </div>

                <p className="rounded-lg border border-regime-medium/30 bg-regime-medium-bg px-3 py-2 text-[11.5px] leading-snug text-regime-medium">
                  <strong className="font-bold">MCMC R&#x0302; Note:</strong>{' '}
                  {posteriorHighlights.mcmcRhatNote}
                </p>
              </div>
            </section>
          )}

          {/* Dynamic State-Space Verification Card */}
          {dynamicSS && (
            <section className="overflow-hidden rounded-2xl border border-hairline bg-surface">
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-hairline px-5 py-4">
                <div className="space-y-1">
                  <div className="inline-flex items-center gap-1.5 text-[11px] font-bold tracking-wider text-accent uppercase">
                    <Cpu size={13} className="shrink-0" aria-hidden="true" />
                    <span>Dynamic State-Space Reverse-PL · Formal Verification Suite</span>
                  </div>
                  <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
                    Dynamic State-Space Verification: Likelihood Proof, NUTS Equivalence &amp; Dual Ablation
                  </h2>
                  <p className="text-[12px] text-ink-secondary">
                    Validates Reverse-PL order-statistics against Forward-PL, certifies sparse
                    Laplace posteriors against full <code className="font-mono text-[11px]">PyMC nutpie</code>{' '}
                    NUTS MCMC, and audits two-stage <code className="font-mono text-[11px]">GPBoost → GAMM</code>{' '}
                    paired significance.
                  </p>
                </div>
                <span className="inline-flex items-center gap-1.5 rounded-full bg-regime-fast-bg px-3 py-1 text-[11.5px] font-bold text-regime-fast tabular-nums">
                  <CheckCircle2 size={13} className="shrink-0" aria-hidden="true" />
                  {dynamicSS.nutpieVsLaplace.nCheckpoints} Checkpoints · max R&#x0302; ={' '}
                  {dynamicSS.nutpieVsLaplace.maxRhat.toFixed(2)} ·{' '}
                  {dynamicSS.nutpieVsLaplace.totalDivergences} Div
                </span>
              </div>

              <div className="grid grid-cols-1 gap-0 divide-y divide-hairline">
                {/* 1. Reverse-PL vs Forward-PL Proof + 3. Two-Stage GPBoost -> GAMM Ablation */}
                <div className="grid grid-cols-1 divide-y divide-hairline lg:grid-cols-2 lg:divide-x lg:divide-y-0">
                  <div className="min-w-0">
                    <div className="border-b border-hairline/70 bg-surface-subtle/40 px-4 py-2.5">
                      <h3 className="text-[12.5px] font-bold text-ink-primary">
                        1. Reverse-PL vs. Forward-PL Order Log Score Proof
                      </h3>
                      <p className="text-[11px] text-ink-tertiary">
                        ΔOLS in nats/race (paired Wilcoxon test; positive favors Reverse-PL).
                      </p>
                    </div>
                    <div className="overflow-x-auto">
                      <table className="w-full border-collapse text-left text-[11.5px] tabular-nums">
                        <thead>
                          <tr className="border-b border-hairline text-[9.5px] font-semibold tracking-wider whitespace-nowrap text-ink-tertiary uppercase">
                            <th className="px-4 py-2">Target</th>
                            <th className="px-2 py-2 text-right">2023–2025 ΔOLS</th>
                            <th className="px-2 py-2 text-right">p-value</th>
                            <th className="px-2 py-2 text-right">2026 ΔOLS</th>
                            <th className="px-4 py-2 text-right">p-value</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-hairline/60 whitespace-nowrap">
                          {(['quali', 'race', 'race_post_quali'] as TargetMode[]).map((t) => {
                            const pRow = dynamicSS.forwardVsReversePl[t].primary_2023_2025;
                            const sRow = dynamicSS.forwardVsReversePl[t].stress_2026;
                            return (
                              <tr key={t} className="hover:bg-surface-subtle/60">
                                <td className="px-4 py-2 font-semibold text-ink-primary">
                                  {targetShortLabel(t)}
                                </td>
                                <td
                                  className="px-2 py-2 text-right font-bold text-regime-fast"
                                  title={`Rev ${pRow.reversePlOls.toFixed(2)} vs Fwd ${pRow.forwardPlOls.toFixed(2)} (n=${pRow.n})`}
                                >
                                  +{pRow.deltaOls.toFixed(2)}
                                </td>
                                <td className="px-2 py-2 text-right font-mono text-[10.5px] text-ink-secondary">
                                  {formatPValue(pRow.pValue).replace(/^p\s*(=\s*)?/, '')}
                                </td>
                                <td
                                  className="px-2 py-2 text-right font-bold text-regime-fast"
                                  title={`Rev ${sRow.reversePlOls.toFixed(2)} vs Fwd ${sRow.forwardPlOls.toFixed(2)} (n=${sRow.n})`}
                                >
                                  +{sRow.deltaOls.toFixed(2)}
                                </td>
                                <td className="px-4 py-2 text-right font-mono text-[10.5px] text-ink-secondary">
                                  {formatPValue(sRow.pValue).replace(/^p\s*(=\s*)?/, '')}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>

                  <div className="min-w-0">
                    <div className="border-b border-hairline/70 bg-surface-subtle/40 px-4 py-2.5">
                      <h3 className="text-[12.5px] font-bold text-ink-primary">
                        3. Two-Stage GPBoost → GAMM Ablation (2023–2025)
                      </h3>
                      <p className="text-[11px] text-ink-tertiary">
                        Adding GPBoost RE-debiased fixed effect to standalone Bayesian GAMM / Attrition.
                      </p>
                    </div>
                    <div className="overflow-x-auto">
                      <table className="w-full border-collapse text-left text-[11.5px] tabular-nums">
                        <thead>
                          <tr className="border-b border-hairline text-[9.5px] font-semibold tracking-wider whitespace-nowrap text-ink-tertiary uppercase">
                            <th className="px-4 py-2">Target</th>
                            <th className="px-2 py-2 text-right normal-case">Δρ (p)</th>
                            <th className="px-2 py-2 text-right">ΔOLS (p)</th>
                            <th className="px-4 py-2 text-right">Verdict</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-hairline/60 whitespace-nowrap">
                          {(['quali', 'race', 'race_post_quali'] as TargetMode[]).map((t) => {
                            const row = dynamicSS.dualGammAblation[t];
                            return (
                              <tr key={t} className="hover:bg-surface-subtle/60">
                                <td
                                  className="px-4 py-2 font-semibold text-ink-primary"
                                  title={`vs ${MODEL_LABELS[row.standaloneModel] ?? row.standaloneModel}`}
                                >
                                  {targetShortLabel(t)}
                                </td>
                                <td className="px-2 py-2 text-right">
                                  <span
                                    className={
                                      row.significant && row.deltaRho > 0
                                        ? 'font-bold text-regime-fast'
                                        : 'text-ink-secondary'
                                    }
                                  >
                                    {row.deltaRho >= 0 ? '+' : ''}
                                    {row.deltaRho.toFixed(4)}
                                  </span>{' '}
                                  <span className="text-[10.5px] text-ink-tertiary">
                                    ({formatPValue(row.pValueRho).replace(/^p\s*(=\s*)?/, '')})
                                  </span>
                                </td>
                                <td className="px-2 py-2 text-right">
                                  <span
                                    className={
                                      row.significant && row.deltaOls > 0
                                        ? 'font-bold text-regime-fast'
                                        : 'text-ink-secondary'
                                    }
                                  >
                                    {row.deltaOls >= 0 ? '+' : ''}
                                    {row.deltaOls.toFixed(3)}
                                  </span>{' '}
                                  <span className="text-[10.5px] text-ink-tertiary">
                                    ({formatPValue(row.pValueOls).replace(/^p\s*(=\s*)?/, '')})
                                  </span>
                                </td>
                                <td className="px-4 py-2 text-right">
                                  <span
                                    className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                                      row.significant
                                        ? 'bg-regime-fast-bg text-regime-fast'
                                        : 'border border-hairline bg-surface-subtle text-ink-secondary'
                                    }`}
                                  >
                                    {row.significant ? 'Sig. Lift' : 'Stat. Tie'}
                                  </span>
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>

                {/* 2. PyMC nutpie NUTS vs Sparse Laplace Equivalence */}
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline/70 bg-surface-subtle/40 px-4 py-2.5">
                    <div>
                      <h3 className="text-[12.5px] font-bold text-ink-primary">
                        2. PyMC nutpie NUTS vs. Sparse Laplace Posterior Equivalence
                      </h3>
                      <p className="text-[11px] text-ink-tertiary">
                        Learned random-walk drift <span className="normal-case">σ_rw</span> ∈ [
                        {dynamicSS.nutpieVsLaplace.learnedSigmaRwRange[0].toFixed(3)},{' '}
                        {dynamicSS.nutpieVsLaplace.learnedSigmaRwRange[1].toFixed(3)}] ·{' '}
                        r(mean) {dynamicSS.nutpieVsLaplace.minMeanCorr.toFixed(4)}–
                        {dynamicSS.nutpieVsLaplace.maxMeanCorr.toFixed(4)} · r(SD){' '}
                        {dynamicSS.nutpieVsLaplace.minSdCorr.toFixed(3)}–
                        {dynamicSS.nutpieVsLaplace.maxSdCorr.toFixed(3)}.
                      </p>
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5 text-[10.5px] font-bold tabular-nums">
                      <span className="rounded-full border border-accent/25 bg-accent/10 px-2 py-0.5 text-accent">
                        r(mean) ≥ {dynamicSS.nutpieVsLaplace.minMeanCorr.toFixed(4)}
                      </span>
                      <span className="rounded-full border border-hairline bg-surface px-2 py-0.5 text-ink-primary">
                        r(SD) ≥ {dynamicSS.nutpieVsLaplace.minSdCorr.toFixed(3)}
                      </span>
                    </div>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full border-collapse text-left text-[11.5px] tabular-nums">
                      <thead>
                        <tr className="border-b border-hairline text-[9.5px] font-semibold tracking-wider whitespace-nowrap text-ink-tertiary uppercase">
                          <th className="px-4 py-2">Checkpoint</th>
                          <th className="px-2 py-2 text-right">Races</th>
                          <th className="px-2 py-2 text-right">max R&#x0302;</th>
                          <th className="px-2 py-2 text-right">Div</th>
                          <th className="px-2 py-2 text-right">Min ESS</th>
                          <th className="px-2 py-2 text-right normal-case">r(mean)</th>
                          <th className="px-2 py-2 text-right normal-case">r(SD)</th>
                          <th className="px-4 py-2 text-right normal-case">σ_rw (NUTS / EB)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-hairline/60 whitespace-nowrap">
                        {dynamicSS.nutpieVsLaplace.checkpoints.map((cp) => (
                          <tr key={cp.checkpoint} className="hover:bg-surface-subtle/60">
                            <td className="px-4 py-2 font-mono text-[11px] font-semibold text-ink-primary">
                              {cp.checkpoint}
                            </td>
                            <td className="px-2 py-2 text-right text-ink-secondary">{cp.nRaces}</td>
                            <td className="px-2 py-2 text-right font-semibold text-regime-fast">
                              {cp.maxRhat.toFixed(2)}
                            </td>
                            <td className="px-2 py-2 text-right text-ink-secondary">
                              {cp.nDivergences}
                            </td>
                            <td className="px-2 py-2 text-right text-ink-secondary">
                              {cp.minEssBulk}
                            </td>
                            <td className="px-2 py-2 text-right font-bold text-ink-primary">
                              {cp.meanCorr.toFixed(4)}
                            </td>
                            <td className="px-2 py-2 text-right text-ink-primary">
                              {cp.sdCorr.toFixed(4)}
                            </td>
                            <td className="px-4 py-2 text-right text-ink-secondary">
                              {cp.sigmaRwMean.toFixed(3)} / {cp.laplaceEbSigmaRw.toFixed(3)}
                              {cp.betaS1Mean != null && cp.laplaceBetaS1 != null && (
                                <span
                                  className="ml-1.5 text-[10px] text-ink-tertiary"
                                  title="Stage-1 GPBoost slope β_S1 (NUTS mean / Laplace)"
                                >
                                  (β={cp.betaS1Mean.toFixed(2)}/{cp.laplaceBetaS1.toFixed(2)})
                                </span>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            </section>
          )}

          {/* GPBoost Mixed-Effects & TreeSHAP Interaction Audit */}
          {activeShapAudit && (
            <section className="overflow-hidden rounded-2xl border border-hairline bg-surface">
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-hairline px-5 py-4">
                <div className="space-y-1">
                  <div className="inline-flex items-center gap-1.5 text-[11px] font-bold tracking-wider text-accent uppercase">
                    <Activity size={13} className="shrink-0" aria-hidden="true" />
                    <span>
                      Non-Linearity &amp; Interaction Check ·{' '}
                      {evalSplit === 'primary' ? 'Primary 2023–2025' : '2026 Stress Test'}
                    </span>
                  </div>
                  <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
                    GPBoost Mixed-Effects &amp; TreeSHAP Interaction Audit (
                    {targetShortLabel(targetMode)})
                  </h2>
                  <p className="text-[12px] text-ink-secondary">
                    {causal.verdict.gpboostNullResultNote ??
                      'Tests whether shallow mixed-effects trees capture higher-order interaction cliffs beyond Pooled Hierarchical ElasticNet.'}
                  </p>
                </div>

                <span
                  className={`inline-flex flex-wrap items-center gap-1.5 rounded-full border px-3 py-1 text-[11.5px] font-bold tabular-nums ${
                    activeShapAudit.gpboostVsElasticNet.pValue < 0.05 &&
                    activeShapAudit.gpboostVsElasticNet.deltaRho < 0
                      ? 'border-regime-slow/30 bg-regime-slow-bg text-regime-slow'
                      : 'border-hairline bg-surface-subtle text-ink-secondary'
                  }`}
                >
                  <span>GPBoost vs EN:</span>
                  <span className="normal-case">
                    Δρ {activeShapAudit.gpboostVsElasticNet.deltaRho >= 0 ? '+' : ''}
                    {activeShapAudit.gpboostVsElasticNet.deltaRho.toFixed(4)}
                  </span>
                  <span>·</span>
                  <span>
                    {activeShapAudit.gpboostVsElasticNet.pValue < 0.001
                      ? 'p < 0.001'
                      : `p = ${activeShapAudit.gpboostVsElasticNet.pValue.toFixed(3)}`}
                  </span>
                  <span>·</span>
                  <span>
                    Win {Math.round(activeShapAudit.gpboostVsElasticNet.winRate * 100)}%
                  </span>
                </span>
              </div>

              <div className="grid grid-cols-1 gap-0 divide-y divide-hairline lg:grid-cols-2 lg:divide-x lg:divide-y-0">
                {/* Left: Top Main Effects & Linearity (R²) */}
                <div className="min-w-0">
                  <div className="border-b border-hairline/70 bg-surface-subtle/40 px-4 py-2.5">
                    <h3 className="text-[12.5px] font-bold text-ink-primary">
                      Top Main Effects &amp; Linearity (R²)
                    </h3>
                    <p className="text-[11px] text-ink-tertiary">
                      Share of main-effect SHAP variance explained by a straight line.
                    </p>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full border-collapse text-left text-[11.5px] tabular-nums">
                      <thead>
                        <tr className="border-b border-hairline text-[9.5px] font-semibold tracking-wider whitespace-nowrap text-ink-tertiary uppercase">
                          <th className="px-4 py-2">Feature</th>
                          <th className="px-2 py-2 text-right">|SHAP|</th>
                          <th className="px-4 py-2 text-right">Linearity (R²)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-hairline/60">
                        {activeShapAudit.topMainEffects.map((row) => {
                          const linPct = Math.round(Math.max(0, Math.min(1, row.r2Linear)) * 100);
                          return (
                            <tr key={row.feature} className="hover:bg-surface-subtle/60">
                              <td className="px-4 py-2 font-medium text-ink-primary">
                                {formatFeatureName(row.feature)}
                              </td>
                              <td className="px-2 py-2 text-right font-mono text-[11px] text-ink-secondary">
                                {row.meanAbsShap.toFixed(3)}
                              </td>
                              <td className="px-4 py-2 text-right">
                                <div className="inline-flex items-center justify-end gap-2">
                                  <div
                                    className="h-1.5 w-16 overflow-hidden rounded-full bg-surface-subtle"
                                    aria-hidden="true"
                                  >
                                    <div
                                      className={`h-full rounded-full ${
                                        linPct >= 75
                                          ? 'bg-accent'
                                          : linPct >= 45
                                            ? 'bg-regime-medium'
                                            : 'bg-[#7C3AED]'
                                      }`}
                                      style={{ width: `${linPct}%` }}
                                    />
                                  </div>
                                  <span className="w-8 text-right font-bold text-ink-primary">
                                    {linPct}%
                                  </span>
                                </div>
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Right: Top Pairwise Interactions */}
                <div className="min-w-0">
                  <div className="border-b border-hairline/70 bg-surface-subtle/40 px-4 py-2.5">
                    <h3 className="text-[12.5px] font-bold text-ink-primary">
                      Top Pairwise Interactions
                    </h3>
                    <p className="text-[11px] text-ink-tertiary">
                      Off-diagonal TreeSHAP total weight (<span className="normal-case">2×|SHAP_ij|</span>) as share of total |SHAP|.
                    </p>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full border-collapse text-left text-[11.5px] tabular-nums">
                      <thead>
                        <tr className="border-b border-hairline text-[9.5px] font-semibold tracking-wider whitespace-nowrap text-ink-tertiary uppercase">
                          <th className="px-4 py-2">Feature A × Feature B</th>
                          <th className="px-2 py-2 text-right normal-case">2×|SHAP_ij|</th>
                          <th className="px-4 py-2 text-right">% Share</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-hairline/60">
                        {activeShapAudit.topInteractions.map((row) => (
                          <tr
                            key={`${row.featureA}-${row.featureB}`}
                            className="hover:bg-surface-subtle/60"
                          >
                            <td className="px-4 py-2 font-medium text-ink-primary">
                              <span>{formatFeatureName(row.featureA)}</span>
                              <span className="mx-1.5 text-ink-tertiary">×</span>
                              <span>{formatFeatureName(row.featureB)}</span>
                            </td>
                            <td
                              className="px-2 py-2 text-right font-mono text-[11px] text-ink-secondary"
                              title={`Symmetric off-diagonal |SHAP_ij| = ${row.meanAbsInteraction.toFixed(5)}`}
                            >
                              {(2 * row.meanAbsInteraction).toFixed(4)}
                            </td>
                            <td className="px-4 py-2 text-right">
                              <span className="rounded-full bg-surface-subtle px-2 py-0.5 text-[10.5px] font-bold text-ink-primary">
                                {row.sharePct.toFixed(1)}%
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            </section>
          )}

          {/* Corner-Regime A/B Verification Card */}
          <section className="overflow-hidden rounded-2xl border border-hairline bg-surface">
            <div className="flex flex-wrap items-start justify-between gap-3 border-b border-hairline px-5 py-4">
              <div className="space-y-1">
                <div className="inline-flex items-center gap-1.5 text-[11px] font-bold tracking-wider text-accent uppercase">
                  <SlidersHorizontal size={13} className="shrink-0" aria-hidden="true" />
                  <span>Corner-Regime A/B Verification · Practice-Only Fingerprints</span>
                </div>
                <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
                  Fixed km/h vs. Era-Quantile vs. Lateral-G Corner Thresholds
                </h2>
                <p className="text-[12px] text-ink-secondary">
                  {cornerAB.arms[0]?.weekendsRecomputed ?? 114} practice bundles ·{' '}
                  {(cornerAB.arms[0]?.totalCornersClassified ?? 1803).toLocaleString()} corners
                  classified (median apex{' '}
                  {cornerAB.arms[0]?.medianApexLateralG.toFixed(2) ?? '2.81'}g).{' '}
                  {causal.verdict.cornerRegimeNote}
                </p>
              </div>
              <span className="inline-flex items-center gap-1.5 rounded-full bg-regime-fast-bg px-3 py-1 text-[11.5px] font-bold text-regime-fast">
                <CheckCircle2 size={13} className="shrink-0" aria-hidden="true" />
                Default Retained: {cornerAB.defaultRetained}
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-[12px] tabular-nums">
                <thead>
                  <tr className="border-b border-hairline bg-surface-subtle/60 text-[10px] font-semibold tracking-wider whitespace-nowrap text-ink-tertiary uppercase">
                    <th className="px-4 py-2.5">Regime Arm</th>
                    <th className="px-2.5 py-2.5 text-right">Corner Mix (S / M / F)</th>
                    <th className="px-2.5 py-2.5 text-right">
                      Mean Primary <span className="normal-case">ρ</span>
                    </th>
                    <th className="px-2.5 py-2.5 text-right">Primary MPE</th>
                    <th className="px-2.5 py-2.5 text-right">
                      2025 <span className="normal-case">ρ</span>
                    </th>
                    <th className="px-2.5 py-2.5 text-right">
                      2026 <span className="normal-case">ρ</span>
                    </th>
                    <th className="px-4 py-2.5 text-right">
                      Pooled Hier EN (
                      {targetMode === 'quali'
                        ? 'Q'
                        : targetMode === 'race_post_quali'
                          ? 'Post-Q'
                          : 'Pre-Q'}
                      )
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-hairline/60 whitespace-nowrap">
                  {cornerAB.arms.map((arm) => {
                    const isRetained = arm.regimeMode === cornerAB.defaultRetained;
                    const info = REGIME_MODE_LABELS[arm.regimeMode];
                    const targetRow = targetCornerABRows.find((r) => r.regimeMode === arm.regimeMode);
                    return (
                      <tr
                        key={arm.regimeMode}
                        className={isRetained ? 'bg-accent/[0.04]' : 'hover:bg-surface-subtle/60'}
                      >
                        <td className="px-4 py-2.5">
                          <div className="flex flex-wrap items-center gap-2 font-semibold text-ink-primary">
                            <span>{info?.title ?? arm.regimeMode}</span>
                            {isRetained && (
                              <span className="rounded-full bg-accent-fill px-2 py-0.5 text-[10px] font-bold text-white">
                                Retained Default
                              </span>
                            )}
                          </div>
                          <p className="text-[11px] text-ink-tertiary">{info?.desc}</p>
                        </td>
                        <td className="px-2.5 py-2.5 text-right text-ink-secondary">
                          {Math.round(arm.pctSlow * 100)}% / {Math.round(arm.pctMedium * 100)}% /{' '}
                          {Math.round(arm.pctFast * 100)}%
                        </td>
                        <td className="px-2.5 py-2.5 text-right font-bold text-ink-primary">
                          {arm.meanPrimarySpearman.toFixed(4)}
                        </td>
                        <td className="px-2.5 py-2.5 text-right text-ink-secondary">
                          {arm.meanPrimaryMpe.toFixed(2)} pos
                        </td>
                        <td className="px-2.5 py-2.5 text-right text-ink-secondary">
                          {arm.mean2025Spearman.toFixed(4)}
                        </td>
                        <td className="px-2.5 py-2.5 text-right font-semibold text-ink-primary">
                          {arm.mean2026Spearman.toFixed(4)}
                        </td>
                        <td className="px-4 py-2.5 text-right text-ink-secondary">
                          {targetRow
                            ? `Primary ${targetRow.primary2023_2025_spearman.toFixed(3)} · 2026 ${targetRow.stress2026_spearman.toFixed(3)}`
                            : '—'}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <p className="border-t border-hairline/70 bg-surface-subtle/40 px-5 py-2.5 text-[12px] leading-relaxed text-ink-secondary">
              <strong className="text-ink-primary">
                Why {cornerAB.defaultRetained} was retained:
              </strong>{' '}
              Across {retainedCornerArm?.weekendsRecomputed ?? 114} Practice bundles (
              {retainedCornerArm?.totalCornersClassified.toLocaleString() ?? '1,803'} corners),{' '}
              <span className="normal-case">fixed_kmh</span> (mean Primary{' '}
              <span className="normal-case">ρ</span> ={' '}
              {fixedCornerArm?.meanPrimarySpearman.toFixed(4) ?? '0.6438'}, MPE ={' '}
              {fixedCornerArm?.meanPrimaryMpe.toFixed(2) ?? '3.51'} pos) essentially tied{' '}
              <span className="normal-case">lateral_g</span> (
              {lateralCornerArm?.meanPrimarySpearman.toFixed(4) ?? '0.6440'}, MPE ={' '}
              {lateralCornerArm?.meanPrimaryMpe.toFixed(2) ?? '3.51'} pos) and edged{' '}
              <span className="normal-case">era_quantile</span> (
              {eraCornerArm?.meanPrimarySpearman.toFixed(4) ?? '0.6426'}), so the simpler physical
              speed thresholds (<span className="normal-case">&lt;130 / 130–210 / &gt;210 km/h</span>
              ) remain default.
            </p>
          </section>

          {/* Liam Lawson 2025 Seat-Swap Reality Check */}
          {seatSwap && (
            <section className="overflow-hidden rounded-2xl border border-hairline bg-surface">
              <div className="border-b border-hairline px-5 py-3.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
                    Seat-Swap Reality Check — Liam Lawson ({seatSwap.year}{' '}
                    <span className="text-ink-secondary">Red Bull → Racing Bulls</span>)
                  </h2>
                  <span className="rounded-full bg-accent/10 px-2.5 py-0.5 text-[11px] font-bold text-accent">
                    R{seatSwap.switchRound} Suzuka Switch
                  </span>
                </div>
                <p className="mt-1 text-[12px] text-ink-secondary">
                  Verifies that decomposing rolling form into{' '}
                  <strong className="text-ink-primary">Car Prior + Driver|Car Offset</strong>{' '}
                  transfers cleanly across mid-season seat swaps (prior rounds only, zero leakage).
                </p>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-[12px] tabular-nums">
                  <thead>
                    <tr className="border-b border-hairline bg-surface-subtle/60 text-[10px] font-semibold tracking-wider whitespace-nowrap text-ink-tertiary uppercase">
                      <th className="px-4 py-2">Rd</th>
                      <th className="px-2.5 py-2">GP</th>
                      <th className="px-2.5 py-2">Team</th>
                      <th className="px-2.5 py-2 text-right">Car Prior</th>
                      <th className="px-2.5 py-2 text-right">Driver Offset</th>
                      <th className="px-2.5 py-2 text-right">Hier. Prior</th>
                      <th className="px-2.5 py-2 text-right">Pooled Hier.</th>
                      <th className="px-4 py-2 text-right">Actual</th>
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
                            isSwitch ? 'bg-accent/[0.08] font-medium' : 'hover:bg-surface-subtle/60'
                          }
                        >
                          <td className="px-4 py-2 font-bold text-ink-primary">R{row.roundNum}</td>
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
                          <td className="px-4 py-2 text-right font-bold text-ink-primary">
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
                  chassis history, while{' '}
                  <code className="font-mono text-[11.5px] text-ink-primary">Driver Offset</code>{' '}
                  tracks driver-vs-teammate form ({seatSwapNarrative.r3Off} at R{seatSwap.switchRound}{' '}
                  → {seatSwapNarrative.rLastOff} by R{seatSwapNarrative.rLastRound}).
                </p>
              )}
            </section>
          )}

          {/* Honest Scope & Limits */}
          <section className="grid grid-cols-1 gap-4 rounded-2xl border border-hairline bg-surface p-5 md:grid-cols-2">
            <div className="space-y-1.5">
              <h3 className="text-[14px] font-bold text-ink-primary">What This Validation Shows</h3>
              <ul className="space-y-1 text-[12.5px] leading-relaxed text-ink-secondary">
                <li>
                  • Practice &amp; hierarchical priors beat static team priors (Primary{' '}
                  <span className="normal-case">ρ</span> = {teamPriorQualiRho.toFixed(2)} Quali /{' '}
                  {teamPriorRaceRho.toFixed(2)} Race) under{' '}
                  <code className="font-mono text-[11.5px]">train_year &lt; test_year</code> across{' '}
                  {f1Data.meta.totalRows.toLocaleString()} driver-weekends.
                </li>
                <li>
                  • Separating DNFs lifts Post-Quali classified peak to{' '}
                  <span className="normal-case">ρ</span> ={' '}
                  {causal.verdict.racePostQualiClassifiedLeader.spearman.toFixed(3)}, while the 2026
                  22-car reset stress-tests cross-era transfer.
                </li>
              </ul>
            </div>
            <div className="space-y-1.5">
              <h3 className="text-[14px] font-bold text-ink-primary">
                What It Doesn&apos;t Show (and Next Test)
              </h3>
              <ul className="space-y-1 text-[12.5px] leading-relaxed text-ink-secondary">
                <li>
                  • Unobserved fuel loads, engine modes, and mid-season upgrades aren&apos;t published
                  in open telemetry.
                </li>
                <li>
                  • Safety cars, weather shifts, and lap-1 incidents create hard ceilings on Sunday
                  point-rank R², motivating calibrated Attrition intervals.
                </li>
              </ul>
            </div>
          </section>
        </div>
      )}

      {/* Collapsible L3 Under the Hood Drawer */}
      <section className="overflow-hidden rounded-2xl border border-hairline bg-surface">
        <button
          type="button"
          onClick={() => setUnderHoodOpen((v) => !v)}
          aria-expanded={underHoodOpen}
          className="flex w-full items-center justify-between px-5 py-3.5 text-left transition-colors hover:bg-surface-subtle/60"
        >
          <div>
            <p className="text-[10.5px] font-bold tracking-[0.12em] text-accent uppercase">
              Optional Deep Dive · L3 Methods
            </p>
            <h2 className="text-[14.5px] font-bold tracking-tight text-ink-primary">
              Under the Hood: Feature Pipeline, Stint Filtering &amp; Causal Forward-Chaining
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
                Combines 2022 FastF1 sessions with OpenF1&apos;s free-tier REST API (2023–2026).
                Standard weekends aggregate FP1+FP2+FP3; 2022–2023 Sprint weekends restrict Pre-Q
                inputs to FP1, while 2024–2026 Sprint weekends integrate FP1 + SQ + S without future
                leakage.
              </p>
            </article>

            <article className="space-y-2 rounded-xl border border-hairline bg-surface-subtle/50 p-4">
              <div className="flex items-center gap-2 text-regime-medium">
                <Layers size={16} aria-hidden="true" />
                <h3 className="text-[14px] font-bold text-ink-primary">
                  2. Practice-Only Entry-to-Exit Corner Corridors
                </h3>
              </div>
              <p className="text-[13px] leading-relaxed text-ink-secondary">
                Each corner spans braking onset to acceleration exit, clamped at Voronoi midpoints
                between consecutive turns and extracted exclusively from Practice sessions (zero
                Qualifying leakage). Verified via A/B sweep retaining fixed km/h cutoffs.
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
                Quali-sim stints isolate 1–3 clean soft-tyre push laps; long-run race stints apply
                fuel-burn correction (0.059 s/lap 2022–2025; 0.045 s/lap 2026) and stint-length
                precision weighting centered against session medians.
              </p>
            </article>

            <article className="space-y-2 rounded-xl border border-hairline bg-surface-subtle/50 p-4">
              <div className="flex items-center gap-2 text-regime-slow">
                <Cpu size={16} aria-hidden="true" />
                <h3 className="text-[14px] font-bold text-ink-primary">
                  4. Strict Causal Forward-Chaining &amp; Attrition
                </h3>
              </div>
              <p className="text-[13px] leading-relaxed text-ink-secondary">
                Every model fits strictly on past seasons (train_year &lt; test_year) plus prior
                completed rounds (r&apos; &lt; r), pairing nested Ridge/ElasticNet with
                Time-Weighted Reverse Plackett–Luce (a.tw) survival probabilities.
              </p>
            </article>
          </div>
        )}
      </section>
    </div>
  );
}
