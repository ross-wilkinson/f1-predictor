import { useMemo, useState } from 'react';
import {
  Activity,
  ArrowRight,
  Award,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Gauge,
  RotateCcw,
  Sliders,
  Sparkles,
  TrendingUp,
} from 'lucide-react';
import { Link } from 'react-router-dom';
import { CircuitFingerprintBar } from '../components/circuit/CircuitFingerprintBar';
import { TrackMapSvg } from '../components/circuit/TrackMapSvg';
import { f1Data } from '../data/loadData';
import {
  MODEL_LABELS,
  TELEMETRY_THEATRE_TRACKS,
  computeSpearmanRankMetrics,
  fmtDeltaSeconds,
  fmtDeltaSpeed,
  getTeamColor,
  type DriverWeekendRow,
  type ModelKey,
  type TargetMode,
} from '../types/f1';

interface SandboxWeights {
  pace: number;
  grid: number;
  slow: number;
  medium: number;
  fast: number;
  straight: number;
  longRun: number;
}

const PRESET_PROFILES: Record<string, { label: string; desc: string; weights: SandboxWeights }> = {
  monaco: {
    label: 'Slow-Corner Bias',
    desc: 'Monaco-style: slow corners & grid dominate',
    weights: { pace: 0.7, grid: 1.4, slow: 1.5, medium: 0.5, fast: 0.1, straight: 0.05, longRun: 0.4 },
  },
  monza: {
    label: 'Straight-Speed Bias',
    desc: 'Monza-style: emphasizes straight-line speed trap',
    weights: { pace: 0.7, grid: 0.7, slow: 0.15, medium: 0.4, fast: 0.75, straight: 1.5, longRun: 0.6 },
  },
  silverstone: {
    label: 'High-Speed Aero Bias',
    desc: 'Silverstone-style: high-speed corners dominate',
    weights: { pace: 0.7, grid: 0.85, slow: 0.2, medium: 0.6, fast: 1.5, straight: 0.45, longRun: 0.7 },
  },
  balanced: {
    label: 'Balanced',
    desc: 'Even mix of pace, corners & straights',
    weights: { pace: 1.0, grid: 0.9, slow: 0.7, medium: 0.7, fast: 0.7, straight: 0.7, longRun: 0.8 },
  },
};

function computeCustomScore(
  d: DriverWeekendRow,
  target: TargetMode,
  w: SandboxWeights
): number {
  const paceBase =
    target === 'quali'
      ? (d.qualiPaceDelta ?? d.bestLapDelta ?? 0)
      : (d.longRunPaceDelta ?? d.qualiPaceDelta ?? 0);
  const longRun = d.longRunPaceDelta ?? d.qualiPaceDelta ?? 0;
  // Speed deltas are +km/h = faster, so subtract them to make lower score = faster/better rank
  const slow = (d.slowCornerDelta ?? 0) * 0.035;
  const med = (d.mediumCornerDelta ?? 0) * 0.035;
  const fast = (d.fastCornerDelta ?? 0) * 0.035;
  const straight = ((d.topSpeedDelta ?? d.speedTrapDelta ?? 0) / 1.5) * 0.035;
  const gridPos = d.gridPosition ?? d.actualQualiPos;
  const gridTerm =
    target === 'race_post_quali' && gridPos !== null
      ? w.grid * ((gridPos - 10.5) * 0.14)
      : 0;

  const baseTerm =
    gridTerm + w.pace * paceBase + (target !== 'quali' ? w.longRun * longRun : 0);
  return baseTerm - w.slow * slow - w.medium * med - w.fast * fast - w.straight * straight;
}

interface ContributionBar {
  feature: string;
  rawLabel: string;
  hasData: boolean;
  /** Positive = helps driver move forward (faster / better rank); Negative = hurts driver */
  gain: number;
  weightLabel: string;
  unusedByModel?: boolean;
}

interface FactorGroupSpec {
  label: string;
  keys: string[];
  lowerIsBetter: boolean;
  unit: 's' | 'pos' | 'km/h' | 's/lap';
  getNumeric: (d: DriverWeekendRow) => number | null;
  getRaw: (d: DriverWeekendRow) => string;
  hasAnyData: (d: DriverWeekendRow) => boolean;
}

const FEATURE_ACCESSORS: Record<string, (d: DriverWeekendRow) => number | null> = {
  grid_position: (d) => d.gridPosition ?? d.actualQualiPos,
  grid_penalty_delta: (d) => d.gridPenaltyDelta ?? null,
  pit_lane_start_flag: (d) => (d.pitLaneStartFlag ? 1 : 0),
  quali_no_time_flag: (d) => (d.qualiNoTimeFlag ? 1 : 0),
  quali_position: (d) => d.actualQualiPos,
  quali_time_delta: (d) => d.actualQualiTimeDelta,
  quali_pace_delta: (d) => d.qualiPaceDelta,
  best_lap_delta: (d) => d.bestLapDelta,
  theoretical_best_delta: (d) => d.theoreticalBestDelta,
  s1_delta: (d) => d.s1Delta,
  s2_delta: (d) => d.s2Delta,
  s3_delta: (d) => d.s3Delta,
  slow_corner_delta: (d) => d.slowCornerDelta,
  medium_corner_delta: (d) => d.mediumCornerDelta,
  fast_corner_delta: (d) => d.fastCornerDelta,
  top_speed_delta: (d) => d.topSpeedDelta,
  speed_trap_delta: (d) => d.speedTrapDelta,
  full_throttle_pct_delta: (d) => d.fullThrottleDelta,
  long_run_pace_delta: (d) => d.longRunPaceDelta,
  tire_deg_slope_delta: (d) => d.tireDegSlopeDelta,
  long_run_consistency_delta: (d) => d.longRunConsistencyDelta,
  sprint_race_pos: (d) => d.sprintRacePos ?? null,
  sprint_quali_pos: (d) => d.sprintQualiPos ?? null,
  sprint_quali_pace_delta: (d) => d.sprintQualiPaceDelta ?? null,
};

function getCanonicalFactorGroups(target: TargetMode, isSprint: boolean = false): FactorGroupSpec[] {
  const baseGroups: FactorGroupSpec[] = [
    ...(target === 'race_post_quali'
      ? [
          {
            label: 'Starting Grid (Q)',
            keys: [
              'grid_position',
              'grid_penalty_delta',
              'quali_position',
              'quali_time_delta',
              'pit_lane_start_flag',
              'quali_no_time_flag',
            ],
            lowerIsBetter: true,
            unit: 'pos' as const,
            getNumeric: (d: DriverWeekendRow) => d.gridPosition ?? d.actualQualiPos,
            getRaw: (d: DriverWeekendRow) => {
              const grid = d.gridPosition ?? d.actualQualiPos;
              if (grid === null) return 'No data';
              const pen = d.gridPenaltyDelta ?? 0;
              const penTag = pen > 0 ? ` +${Math.round(pen)} pen` : pen < 0 ? ` ↑${Math.abs(Math.round(pen))}` : '';
              const plTag = d.pitLaneStartFlag ? ' PL' : '';
              const timeTag = d.actualQualiTimeDelta !== null ? ` (${fmtDeltaSeconds(d.actualQualiTimeDelta)})` : '';
              return `P${Math.round(grid)}${penTag}${plTag}${timeTag}`;
            },
            hasAnyData: (d: DriverWeekendRow) =>
              d.gridPosition !== null || d.actualQualiPos !== null || d.actualQualiTimeDelta !== null,
          },
        ]
      : []),
    ...(target !== 'quali' && isSprint
      ? [
          {
            label: 'Sprint Race Finish',
            keys: ['sprint_race_pos'],
            lowerIsBetter: true,
            unit: 'pos' as const,
            getNumeric: (d: DriverWeekendRow) => d.sprintRacePos ?? null,
            getRaw: (d: DriverWeekendRow) =>
              d.sprintRacePos !== null && d.sprintRacePos !== undefined
                ? `P${Math.round(d.sprintRacePos)}`
                : 'No data',
            hasAnyData: (d: DriverWeekendRow) =>
              d.sprintRacePos !== null && d.sprintRacePos !== undefined,
          },
          {
            label: 'Sprint Qualifying',
            keys: ['sprint_quali_pos', 'sprint_quali_pace_delta'],
            lowerIsBetter: true,
            unit: 'pos' as const,
            getNumeric: (d: DriverWeekendRow) => d.sprintQualiPos ?? null,
            getRaw: (d: DriverWeekendRow) =>
              d.sprintQualiPos !== null && d.sprintQualiPos !== undefined
                ? `P${Math.round(d.sprintQualiPos)}`
                : d.sprintQualiPaceDelta !== null && d.sprintQualiPaceDelta !== undefined
                  ? fmtDeltaSeconds(d.sprintQualiPaceDelta)
                  : 'No data',
            hasAnyData: (d: DriverWeekendRow) =>
              (d.sprintQualiPos !== null && d.sprintQualiPos !== undefined) ||
              (d.sprintQualiPaceDelta !== null && d.sprintQualiPaceDelta !== undefined),
          },
        ]
      : []),
    ...(target !== 'quali'
      ? [
          {
            label: 'Long-Run Race Pace',
            keys: ['long_run_pace_delta'],
            lowerIsBetter: true,
            unit: 's' as const,
            getNumeric: (d: DriverWeekendRow) => d.longRunPaceDelta,
            getRaw: (d: DriverWeekendRow) =>
              d.longRunPaceDelta !== null ? fmtDeltaSeconds(d.longRunPaceDelta) : 'No data',
            hasAnyData: (d: DriverWeekendRow) => d.longRunPaceDelta !== null,
          },
          {
            label: 'Tyre Deg & Consistency',
            keys: ['tire_deg_slope_delta', 'long_run_consistency_delta'],
            lowerIsBetter: true,
            unit: 's/lap' as const,
            getNumeric: (d: DriverWeekendRow) => d.tireDegSlopeDelta ?? d.longRunConsistencyDelta,
            getRaw: (d: DriverWeekendRow) =>
              d.tireDegSlopeDelta !== null
                ? `${d.tireDegSlopeDelta >= 0 ? '+' : ''}${d.tireDegSlopeDelta.toFixed(3)}s/lap`
                : d.longRunConsistencyDelta !== null
                  ? `σ ${d.longRunConsistencyDelta >= 0 ? '+' : ''}${d.longRunConsistencyDelta.toFixed(2)}s`
                  : 'No data',
            hasAnyData: (d: DriverWeekendRow) =>
              d.tireDegSlopeDelta !== null || d.longRunConsistencyDelta !== null,
          },
        ]
      : []),
    {
      label: 'FP Pace (Best & Quali Sim)',
      keys: ['quali_pace_delta', 'best_lap_delta', 'theoretical_best_delta'],
      lowerIsBetter: true,
      unit: 's',
      getNumeric: (d) => d.qualiPaceDelta ?? d.bestLapDelta ?? d.theoreticalBestDelta,
      getRaw: (d) => {
        const v = d.qualiPaceDelta ?? d.bestLapDelta ?? d.theoreticalBestDelta;
        return v !== null ? fmtDeltaSeconds(v) : 'No data';
      },
      hasAnyData: (d) =>
        d.qualiPaceDelta !== null || d.bestLapDelta !== null || d.theoreticalBestDelta !== null,
    },
    {
      label: 'Sector 1',
      keys: ['s1_delta'],
      lowerIsBetter: true,
      unit: 's',
      getNumeric: (d) => d.s1Delta,
      getRaw: (d) => (d.s1Delta !== null ? fmtDeltaSeconds(d.s1Delta) : 'No data'),
      hasAnyData: (d) => d.s1Delta !== null,
    },
    {
      label: 'Sector 2',
      keys: ['s2_delta'],
      lowerIsBetter: true,
      unit: 's',
      getNumeric: (d) => d.s2Delta,
      getRaw: (d) => (d.s2Delta !== null ? fmtDeltaSeconds(d.s2Delta) : 'No data'),
      hasAnyData: (d) => d.s2Delta !== null,
    },
    {
      label: 'Sector 3',
      keys: ['s3_delta'],
      lowerIsBetter: true,
      unit: 's',
      getNumeric: (d) => d.s3Delta,
      getRaw: (d) => (d.s3Delta !== null ? fmtDeltaSeconds(d.s3Delta) : 'No data'),
      hasAnyData: (d) => d.s3Delta !== null,
    },
    {
      label: 'Slow Corners (<130 km/h)',
      keys: ['slow_corner_delta'],
      lowerIsBetter: false,
      unit: 'km/h',
      getNumeric: (d) => d.slowCornerDelta,
      getRaw: (d) => (d.slowCornerDelta !== null ? fmtDeltaSpeed(d.slowCornerDelta) : 'No data'),
      hasAnyData: (d) => d.slowCornerDelta !== null,
    },
    {
      label: 'Med Corners (130–210)',
      keys: ['medium_corner_delta'],
      lowerIsBetter: false,
      unit: 'km/h',
      getNumeric: (d) => d.mediumCornerDelta,
      getRaw: (d) => (d.mediumCornerDelta !== null ? fmtDeltaSpeed(d.mediumCornerDelta) : 'No data'),
      hasAnyData: (d) => d.mediumCornerDelta !== null,
    },
    {
      label: 'Fast Corners (>210 km/h)',
      keys: ['fast_corner_delta'],
      lowerIsBetter: false,
      unit: 'km/h',
      getNumeric: (d) => d.fastCornerDelta,
      getRaw: (d) => (d.fastCornerDelta !== null ? fmtDeltaSpeed(d.fastCornerDelta) : 'No data'),
      hasAnyData: (d) => d.fastCornerDelta !== null,
    },
    {
      label: 'Straight / Top Speed',
      keys: ['top_speed_delta', 'speed_trap_delta', 'full_throttle_pct_delta'],
      lowerIsBetter: false,
      unit: 'km/h',
      getNumeric: (d) => d.topSpeedDelta ?? d.speedTrapDelta,
      getRaw: (d) => {
        const v = d.topSpeedDelta ?? d.speedTrapDelta;
        if (v !== null) return fmtDeltaSpeed(v);
        if (d.fullThrottleDelta !== null) {
          return `${d.fullThrottleDelta >= 0 ? '+' : ''}${d.fullThrottleDelta.toFixed(1)}% FT`;
        }
        return 'No data';
      },
      hasAnyData: (d) =>
        d.topSpeedDelta !== null || d.speedTrapDelta !== null || d.fullThrottleDelta !== null,
    },
  ];
  return baseGroups;
}

const RECOMMENDED_MODEL_DEFAULTS: Record<TargetMode, ModelKey> = {
  quali: 'dynamic_rpl_linear_s1',
  race: 'pooled_hierarchical_elasticnet',
  race_post_quali: 'dynamic_rpl_gpboost_s1',
};

function getRecommendedModel(target: TargetMode): ModelKey {
  return f1Data.meta.recommendedModels?.[target] ?? RECOMMENDED_MODEL_DEFAULTS[target];
}

function resolveModelWeights(
  target: TargetMode,
  modelKey: ModelKey,
  circuitKey: string
): Map<string, number> {
  const map = new Map<string, number>();

  if (modelKey === 'quali_grid_baseline') {
    map.set('quali_position', 1.0);
    return map;
  }
  if (modelKey === 'fp_pace_baseline') {
    map.set(target === 'quali' ? 'quali_pace_delta' : 'long_run_pace_delta', 1.0);
    return map;
  }
  if (modelKey === 'hierarchical_prior_baseline' || modelKey === 'team_prior_baseline') {
    return map;
  }

  const useGlobalOnly =
    modelKey === 'global_all_ridge' ||
    modelKey === 'global_pace_ridge' ||
    modelKey === 'global_gbr';

  const weightTable =
    target === 'quali'
      ? modelKey === 'within_track_elasticnet' ||
        modelKey === 'pooled_interaction_elasticnet' ||
        modelKey === 'pooled_hierarchical_elasticnet' ||
        modelKey === 'dynamic_rpl_linear_s1' ||
        modelKey === 'dynamic_rpl_gpboost_s1'
        ? f1Data.weights.withinTrackQualiElasticNet
        : f1Data.weights.withinTrackQualiRidge
      : target === 'race_post_quali'
        ? f1Data.weights.withinTrackRacePostQualiRidge
        : f1Data.weights.withinTrackRaceRidge;

  const paceOnlyKeys = new Set([
    'quali_position',
    'quali_time_delta',
    'quali_pace_delta',
    'best_lap_delta',
    'theoretical_best_delta',
    'long_run_pace_delta',
    'tire_deg_slope_delta',
  ]);

  for (const row of weightTable) {
    if (modelKey === 'global_pace_ridge' && !paceOnlyKeys.has(row.feature)) continue;
    const rawW = useGlobalOnly
      ? row.global_fallback
      : (row[circuitKey] ?? row.global_fallback);
    if (typeof rawW === 'number' && Number.isFinite(rawW)) {
      map.set(row.feature, rawW);
    }
  }
  return map;
}

function computeDriverWaterfall(
  driver: DriverWeekendRow,
  allDrivers: DriverWeekendRow[],
  circuitKey: string,
  target: TargetMode,
  modelKey: ModelKey,
  sandboxEnabled: boolean,
  w: SandboxWeights,
  isSprint: boolean = false
): ContributionBar[] {
  const groups = getCanonicalFactorGroups(target, isSprint);

  if (sandboxEnabled) {
    return groups.map((g) => {
      const hasData = g.hasAnyData(driver);
      const rawLabel = g.getRaw(driver);
      if (!hasData) {
        return { feature: g.label, rawLabel: 'No data', hasData: false, gain: 0, weightLabel: '—' };
      }
      if (g.label === 'Starting Grid (Q)') {
        const grid = driver.gridPosition ?? driver.actualQualiPos;
        const gain =
          grid !== null ? -w.grid * ((grid - 10.5) * 0.14) : 0;
        return { feature: g.label, rawLabel, hasData: true, gain: Number(gain.toFixed(3)), weightLabel: `${w.grid.toFixed(2)}×` };
      }
      if (g.label === 'Long-Run Race Pace') {
        const gain = -(w.longRun * (driver.longRunPaceDelta ?? 0));
        return { feature: g.label, rawLabel, hasData: true, gain: Number(gain.toFixed(3)), weightLabel: `${w.longRun.toFixed(2)}×` };
      }
      if (g.label === 'FP Pace (Best & Quali Sim)') {
        const paceVal =
          target === 'quali'
            ? (driver.qualiPaceDelta ?? driver.bestLapDelta ?? 0)
            : (driver.longRunPaceDelta ?? driver.qualiPaceDelta ?? 0);
        const gain = -(w.pace * paceVal);
        return { feature: g.label, rawLabel, hasData: true, gain: Number(gain.toFixed(3)), weightLabel: `${w.pace.toFixed(2)}×` };
      }
      if (g.label === 'Slow Corners (<130 km/h)') {
        const gain = w.slow * (driver.slowCornerDelta ?? 0) * 0.035;
        return { feature: g.label, rawLabel, hasData: true, gain: Number(gain.toFixed(3)), weightLabel: `${w.slow.toFixed(2)}×` };
      }
      if (g.label === 'Med Corners (130–210)') {
        const gain = w.medium * (driver.mediumCornerDelta ?? 0) * 0.035;
        return { feature: g.label, rawLabel, hasData: true, gain: Number(gain.toFixed(3)), weightLabel: `${w.medium.toFixed(2)}×` };
      }
      if (g.label === 'Fast Corners (>210 km/h)') {
        const gain = w.fast * (driver.fastCornerDelta ?? 0) * 0.035;
        return { feature: g.label, rawLabel, hasData: true, gain: Number(gain.toFixed(3)), weightLabel: `${w.fast.toFixed(2)}×` };
      }
      if (g.label === 'Straight / Top Speed') {
        const spd = driver.topSpeedDelta ?? driver.speedTrapDelta ?? 0;
        const gain = w.straight * ((spd / 1.5) * 0.035);
        return { feature: g.label, rawLabel, hasData: true, gain: Number(gain.toFixed(3)), weightLabel: `${w.straight.toFixed(2)}×` };
      }
      return {
        feature: g.label,
        rawLabel,
        hasData: true,
        gain: 0,
        weightLabel: '0.00×',
        unusedByModel: true,
      };
    });
  }

  // Precompute per-feature mean & SD across all drivers in this weekend for exact z-scoring
  const stats = new Map<string, { mean: number; sd: number }>();
  for (const [key, getter] of Object.entries(FEATURE_ACCESSORS)) {
    const vals = allDrivers.map(getter).filter((x): x is number => x !== null && Number.isFinite(x));
    if (vals.length >= 3) {
      const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
      const variance = vals.reduce((a, b) => a + (b - mean) ** 2, 0) / vals.length;
      stats.set(key, { mean, sd: Math.sqrt(variance) || 1 });
    }
  }

  const weightByFeat = resolveModelWeights(target, modelKey, circuitKey);

  return groups.map((g) => {
    const hasData = g.hasAnyData(driver);
    const rawLabel = g.getRaw(driver);
    if (!hasData) {
      return { feature: g.label, rawLabel: 'No data', hasData: false, gain: 0, weightLabel: '—' };
    }

    let gainSum = 0;
    let absWeightSum = 0;
    for (const key of g.keys) {
      const coef = weightByFeat.get(key);
      const st = stats.get(key);
      const val = FEATURE_ACCESSORS[key]?.(driver) ?? null;
      if (coef === undefined || Math.abs(coef) < 1e-4) continue;
      absWeightSum += Math.abs(coef);
      if (val !== null && st) {
        const z = (val - st.mean) / st.sd;
        // Target is lower-is-better (delta s or finish pos), so -(coef * z) > 0 means pushes driver FORWARD
        gainSum += -(coef * z);
      }
    }

    return {
      feature: g.label,
      rawLabel,
      hasData: true,
      gain: Number(gainSum.toFixed(3)),
      weightLabel: absWeightSum > 1e-4 ? `|β|=${absWeightSum.toFixed(2)}` : 'Unused',
      unusedByModel: absWeightSum <= 1e-4,
    };
  });
}

export function RacePredictorPage() {
  // Sort newest season and highest round first so the latest Grand Prix opens by default
  const sortedWeekends = useMemo(
    () =>
      [...f1Data.weekends].sort(
        (a, b) =>
          b.year - a.year ||
          (b.roundNum ?? b.calendarRound ?? 0) - (a.roundNum ?? a.calendarRound ?? 0) ||
          a.eventName.localeCompare(b.eventName)
      ),
    []
  );

  const weekendsByYear = useMemo(() => {
    const groups = new Map<number, typeof sortedWeekends>();
    for (const w of sortedWeekends) {
      const list = groups.get(w.year) ?? [];
      list.push(w);
      groups.set(w.year, list);
    }
    return Array.from(groups.entries()).sort((a, b) => b[0] - a[0]);
  }, [sortedWeekends]);

  const [selectedWeekendId, setSelectedWeekendId] = useState<string>(() => sortedWeekends[0].id);
  const [targetMode, setTargetMode] = useState<TargetMode>('quali');
  const [modelKey, setModelKey] = useState<ModelKey>(() => getRecommendedModel('quali'));
  const [sandboxEnabled, setSandboxEnabled] = useState<boolean>(false);
  const [weights, setWeights] = useState<SandboxWeights>(
    () => PRESET_PROFILES[sortedWeekends[0]?.circuitKey]?.weights ?? PRESET_PROFILES.balanced.weights
  );
  const [compareDrivers, setCompareDrivers] = useState<[string, string]>(['', '']);
  const [evidenceTab, setEvidenceTab] = useState<'waterfall' | 'h2h'>('waterfall');
  const [underHoodOpen, setUnderHoodOpen] = useState<boolean>(false);
  const [inspectedDriver, setInspectedDriver] = useState<string | null>(null);

  const weekend = useMemo(
    () => sortedWeekends.find((w) => w.id === selectedWeekendId) ?? sortedWeekends[0],
    [selectedWeekendId, sortedWeekends]
  );

  const circuit = f1Data.circuits[weekend.circuitKey];

  const recommendedModel = getRecommendedModel(targetMode);

  const availableModels: ModelKey[] = useMemo(
    () =>
      targetMode === 'race_post_quali'
        ? [
            'dynamic_rpl_gpboost_s1',
            'dynamic_rpl_linear_s1',
            'pooled_hierarchical_elasticnet',
            'attrition_covariate',
            'quali_grid_baseline',
            'pooled_interaction_elasticnet',
            'global_gbr',
            'global_pace_ridge',
            'global_all_ridge',
            'pooled_interaction_ridge',
            'within_track_elasticnet',
            'within_track_ridge',
            'hierarchical_prior_baseline',
            'attrition_pure_history',
            'team_prior_baseline',
          ]
        : targetMode === 'race'
          ? [
              'pooled_hierarchical_elasticnet',
              'dynamic_rpl_linear_s1',
              'dynamic_rpl_gpboost_s1',
              'attrition_covariate',
              'pooled_interaction_elasticnet',
              'within_track_elasticnet',
              'within_track_ridge',
              'pooled_interaction_ridge',
              'global_all_ridge',
              'fp_pace_baseline',
              'global_pace_ridge',
              'global_gbr',
              'hierarchical_prior_baseline',
              'attrition_pure_history',
              'team_prior_baseline',
            ]
          : [
              'dynamic_rpl_linear_s1',
              'dynamic_rpl_gpboost_s1',
              'pooled_hierarchical_elasticnet',
              'attrition_covariate',
              'pooled_interaction_elasticnet',
              'within_track_elasticnet',
              'within_track_ridge',
              'pooled_interaction_ridge',
              'global_all_ridge',
              'fp_pace_baseline',
              'global_pace_ridge',
              'global_gbr',
              'hierarchical_prior_baseline',
              'attrition_pure_history',
              'team_prior_baseline',
            ],
    [targetMode]
  );

  const effectiveModelKey: ModelKey = availableModels.includes(modelKey)
    ? modelKey
    : availableModels[0];

  const handleTargetModeChange = (nextMode: TargetMode) => {
    if (nextMode === targetMode) return;
    const prevRecommended = getRecommendedModel(targetMode);
    const nextRecommended = getRecommendedModel(nextMode);
    setTargetMode(nextMode);
    if (modelKey === prevRecommended || effectiveModelKey === prevRecommended) {
      setModelKey(nextRecommended);
    }
  };

  // 2022 causal seed guard: when dynamic_rpl_* has null predictions, fall back to pooled_hierarchical_elasticnet (and pace/grid seed) so ranks never go empty.
  const used2022SeedFallback = useMemo(() => {
    if (sandboxEnabled || weekend.year !== 2022) return false;
    if (!effectiveModelKey.startsWith('dynamic_rpl_')) return false;
    return weekend.drivers.every((d) => {
      const predMap =
        targetMode === 'quali'
          ? d.qualiPreds
          : targetMode === 'race_post_quali'
            ? d.racePostQualiPreds
            : d.racePreds;
      return predMap?.[effectiveModelKey] == null;
    });
  }, [sandboxEnabled, weekend, targetMode, effectiveModelKey]);

  const effectiveScoringModelKey: ModelKey = used2022SeedFallback
    ? 'pooled_hierarchical_elasticnet'
    : effectiveModelKey;

  // Rank drivers according to either the trained out-of-sample model OR the live what-if sandbox
  const rankedRows = useMemo(() => {
    const scored = weekend.drivers
      .map((d) => {
        const predMap =
          targetMode === 'quali'
            ? d.qualiPreds
            : targetMode === 'race_post_quali'
              ? d.racePostQualiPreds
              : d.racePreds;
        const modelScore =
          predMap?.[effectiveModelKey] ??
          (used2022SeedFallback ? predMap?.pooled_hierarchical_elasticnet ?? null : null);
        const seedFallbackScore =
          targetMode === 'quali'
            ? d.qualiPaceDelta
            : targetMode === 'race_post_quali'
              ? (d.gridPosition ?? d.actualQualiPos ?? d.longRunPaceDelta ?? d.qualiPaceDelta)
              : (d.longRunPaceDelta ?? d.qualiPaceDelta);
        const score = sandboxEnabled
          ? computeCustomScore(d, targetMode, weights)
          : (modelScore ?? seedFallbackScore ?? 99);
        const actualPos = targetMode === 'quali' ? d.actualQualiPos : d.actualRacePos;
        return { ...d, score, actualPos };
      })
      .sort((a, b) => a.score - b.score);

    return scored.map((row, idx) => ({
      ...row,
      predPos: idx + 1,
      posDiff: row.actualPos !== null ? idx + 1 - row.actualPos : null,
      deltaVsGrid:
        row.actualQualiPos !== null ? Math.round(row.actualQualiPos) - (idx + 1) : null,
    }));
  }, [weekend, targetMode, effectiveModelKey, used2022SeedFallback, sandboxEnabled, weights]);

  // Ensure compareDrivers default to P1 & P2 of the active weekend
  const [drvA, drvB] = useMemo(() => {
    const codes = new Set(rankedRows.map((r) => r.driver));
    const a = codes.has(compareDrivers[0]) ? compareDrivers[0] : (rankedRows[0]?.driver ?? '');
    const b =
      codes.has(compareDrivers[1]) && compareDrivers[1] !== a
        ? compareDrivers[1]
        : (rankedRows[1]?.driver ?? rankedRows[0]?.driver ?? '');
    return [a, b];
  }, [compareDrivers, rankedRows]);

  const rowA = rankedRows.find((r) => r.driver === drvA);
  const rowB = rankedRows.find((r) => r.driver === drvB);

  const metrics = useMemo(() => {
    const valid = rankedRows
      .filter((r) => r.actualPos !== null && Number.isFinite(r.score))
      .map((r) => ({ predScore: r.score, actualPos: r.actualPos as number }));
    return computeSpearmanRankMetrics(valid);
  }, [rankedRows]);

  const trainedMetrics = useMemo(() => {
    const valid = weekend.drivers
      .map((d) => {
        const predMap =
          targetMode === 'quali'
            ? d.qualiPreds
            : targetMode === 'race_post_quali'
              ? d.racePostQualiPreds
              : d.racePreds;
        const modelScore =
          predMap?.[effectiveModelKey] ??
          (used2022SeedFallback ? predMap?.pooled_hierarchical_elasticnet ?? null : null);
        const actualPos = targetMode === 'quali' ? d.actualQualiPos : d.actualRacePos;
        return modelScore !== null && actualPos !== null
          ? { predScore: modelScore, actualPos }
          : null;
      })
      .filter((x): x is { predScore: number; actualPos: number } => x !== null);
    return computeSpearmanRankMetrics(valid);
  }, [weekend.drivers, targetMode, effectiveModelKey, used2022SeedFallback]);

  const sliderAvailability = useMemo(
    () => ({
      grid: weekend.drivers.some((d) => (d.gridPosition ?? d.actualQualiPos) !== null),
      pace: weekend.drivers.some((d) => d.qualiPaceDelta !== null || d.bestLapDelta !== null),
      slow: weekend.drivers.some((d) => d.slowCornerDelta !== null),
      medium: weekend.drivers.some((d) => d.mediumCornerDelta !== null),
      fast: weekend.drivers.some((d) => d.fastCornerDelta !== null),
      straight: weekend.drivers.some((d) => d.topSpeedDelta !== null || d.speedTrapDelta !== null),
      longRun: weekend.drivers.some((d) => d.longRunPaceDelta !== null),
    }),
    [weekend.drivers]
  );

  const actualWinner = useMemo(() => {
    const valid = rankedRows.filter((r) => r.actualPos !== null);
    if (valid.length === 0) return null;
    return [...valid].sort((a, b) => (a.actualPos as number) - (b.actualPos as number))[0];
  }, [rankedRows]);

  const h2hSpreadRows = useMemo(() => {
    if (!rowA || !rowB) return [];
    const groups = getCanonicalFactorGroups(targetMode, weekend.weekendFormat === 'sprint');
    return groups.map((g) => {
      const valA = g.getNumeric(rowA);
      const valB = g.getNumeric(rowB);
      const hasBoth = valA !== null && valB !== null;
      const advA = hasBoth ? (g.lowerIsBetter ? valB - valA : valA - valB) : 0;
      const fieldVals = weekend.drivers
        .map(g.getNumeric)
        .filter((x): x is number => x !== null && Number.isFinite(x));
      const mean = fieldVals.length ? fieldVals.reduce((a, b) => a + b, 0) / fieldVals.length : 0;
      const sd =
        fieldVals.length >= 3
          ? Math.sqrt(fieldVals.reduce((a, b) => a + (b - mean) ** 2, 0) / fieldVals.length) || 1
          : 1;
      const barPct = hasBoth ? Math.min(100, (Math.abs(advA) / (2.5 * sd)) * 100) : 0;
      const fmtSpread = () => {
        if (!hasBoth) return 'No data';
        if (Math.abs(advA) < 1e-4) return 'Even';
        const winner = advA > 0 ? rowA.driver : rowB.driver;
        const mag = Math.abs(advA);
        if (g.unit === 'pos') {
          return `${winner} +${Math.round(mag)} ${g.label.includes('Grid') ? 'grid' : 'pos'}`;
        }
        if (g.unit === 's') return `${winner} −${mag.toFixed(3)}s`;
        if (g.unit === 's/lap') return `${winner} −${mag.toFixed(3)}s/l`;
        return `${winner} +${mag.toFixed(1)} km/h`;
      };
      return {
        label: g.label,
        rawA: g.getRaw(rowA),
        rawB: g.getRaw(rowB),
        hasA: g.hasAnyData(rowA),
        hasB: g.hasAnyData(rowB),
        hasBoth,
        advA,
        barPct,
        spreadText: fmtSpread(),
      };
    });
  }, [rowA, rowB, targetMode, weekend.drivers, weekend.weekendFormat]);

  // Compute field-wide waterfall scale across ALL drivers in the active weekend so bars are strictly comparable across drivers!
  const { waterfallData, waterfallFieldMax } = useMemo(() => {
    if (!rowA) return { waterfallData: [] as ContributionBar[], waterfallFieldMax: 1.0 };
    let maxAbs = 0.25;
    let activeBars: ContributionBar[] = [];
    for (const drv of weekend.drivers) {
      const bars = computeDriverWaterfall(
        drv,
        weekend.drivers,
        weekend.circuitKey,
        targetMode,
        effectiveScoringModelKey,
        sandboxEnabled,
        weights,
        weekend.weekendFormat === 'sprint'
      );
      for (const b of bars) {
        if (b.hasData && Math.abs(b.gain) > maxAbs) {
          maxAbs = Math.abs(b.gain);
        }
      }
      if (drv.driver === rowA.driver) {
        activeBars = bars;
      }
    }
    const roundedMax = Math.max(0.3, Math.ceil(maxAbs * 10) / 10);
    return { waterfallData: activeBars, waterfallFieldMax: roundedMax };
  }, [
    rowA,
    weekend.drivers,
    weekend.circuitKey,
    weekend.weekendFormat,
    targetMode,
    effectiveScoringModelKey,
    sandboxEnabled,
    weights,
  ]);

  const scrollToUnderHood = () => {
    setUnderHoodOpen(true);
    window.setTimeout(() => {
      document.getElementById('under-the-hood')?.scrollIntoView({
        behavior: 'smooth',
        block: 'start',
      });
    }, 60);
  };

  const handleRowClick = (driverCode: string, revealDrawer = true) => {
    setInspectedDriver(driverCode);
    if (evidenceTab === 'waterfall') {
      setCompareDrivers([driverCode, drvB === driverCode ? drvA : drvB]);
    } else if (driverCode !== drvA) {
      setCompareDrivers([drvA, driverCode]);
    }
    if (revealDrawer && !underHoodOpen) {
      scrollToUnderHood();
    }
  };

  const weekendFormatLabel =
    weekend.weekendFormat === 'sprint'
      ? `Sprint · ${weekend.sessionsUsed.join(' + ')}`
      : weekend.sessionsUsed.join(',') === 'FP1,FP2,FP3'
        ? 'Standard · FP1–FP3'
        : `Standard · ${weekend.sessionsUsed.join(' + ')}`;

  const top3HitsCount =
    metrics.top3HitRate !== null ? Math.round(metrics.top3HitRate * 3) : null;

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6">
      {/* Editorial Hero Header */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="space-y-1.5">
            <p className="text-[11px] font-bold tracking-[0.14em] text-accent uppercase">
              {f1Data.meta.years[0]}–{f1Data.meta.years[f1Data.meta.years.length - 1]} ·{' '}
              {f1Data.meta.totalWeekends} Grands Prix
            </p>
            <h1 className="text-[28px] leading-[1.12] font-bold tracking-[-0.025em] text-ink-primary sm:text-[36px]">
              Qualifying &amp; Race Predictor
            </h1>
            <p className="editorial-measure text-[15px] leading-relaxed text-ink-secondary">
              Predicts qualifying and race order from practice corner speeds, straight-line pace,
              and long-run stints using a causal Bayesian model trained strictly on prior seasons.
            </p>
          </div>

          {/* Target Toggle (Qualifying vs Pre-Quali Race vs Post-Quali Race) */}
          <div
            role="radiogroup"
            aria-label="Prediction target"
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
                onClick={() => handleTargetModeChange(mode)}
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
        </div>

        {/* Clean Single-Row Control Strip */}
        <div className="flex flex-col gap-3 rounded-2xl border border-hairline bg-surface px-4 py-3 sm:flex-row sm:items-center sm:justify-between">
          <label className="flex min-w-0 flex-col gap-1 sm:flex-row sm:items-center sm:gap-3">
            <span className="shrink-0 text-[11px] font-semibold tracking-wider text-ink-tertiary uppercase">
              Grand Prix Weekend
            </span>
            <select
              aria-label="Grand Prix Weekend"
              value={weekend.id}
              onChange={(e) => {
                const nextId = e.target.value;
                setSelectedWeekendId(nextId);
                setInspectedDriver(null);
                const nextW = sortedWeekends.find((w) => w.id === nextId);
                if (nextW && PRESET_PROFILES[nextW.circuitKey]) {
                  setWeights(PRESET_PROFILES[nextW.circuitKey].weights);
                }
              }}
              className="w-full max-w-full min-w-0 rounded-xl border border-hairline bg-surface-subtle px-3 py-1.5 text-[14px] font-semibold text-ink-primary sm:w-auto"
            >
              {weekendsByYear.map(([yr, list]) => (
                <optgroup key={yr} label={`${yr} Season (${list.length} GPs)`}>
                  {list.map((w) => (
                    <option key={w.id} value={w.id}>
                      {w.year} R{w.roundNum ?? w.calendarRound ?? ''} · {w.eventName}{' '}
                      {w.weekendFormat === 'sprint' ? '(Sprint)' : ''}
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          </label>

          <div className="flex flex-wrap items-center gap-2">
            {weekend.year === 2022 && (
              <span className="inline-flex items-center rounded-full border border-hairline bg-surface-subtle px-2.5 py-1 text-[11px] font-semibold text-ink-secondary">
                2022 Training Seed
              </span>
            )}
            <span
              className={`inline-flex items-center rounded-full px-3 py-1 text-[12px] font-semibold whitespace-nowrap ${
                weekend.weekendFormat === 'sprint'
                  ? 'bg-regime-medium-bg text-regime-medium'
                  : 'bg-surface-subtle text-ink-secondary'
              }`}
            >
              {weekendFormatLabel}
            </span>
            <button
              type="button"
              onClick={scrollToUnderHood}
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-[12px] font-semibold whitespace-nowrap transition-colors ${
                underHoodOpen || sandboxEnabled
                  ? 'border-accent/40 bg-accent/10 text-accent'
                  : 'border-hairline bg-surface-subtle text-ink-primary hover:border-accent hover:text-accent'
              }`}
            >
              <Sliders size={13} aria-hidden="true" />
              <span>{sandboxEnabled ? 'Under the Hood · What-If' : 'Under the Hood'}</span>
            </button>
          </div>
        </div>
      </section>

      {/* KPI Summary Strip: Predictions vs. Truth & Error */}
      <section aria-label="Weekend prediction metrics" className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded-2xl border border-hairline bg-surface p-4">
          <div className="flex items-center justify-between text-[12px] font-medium text-ink-secondary">
            <span>Projected {targetMode === 'quali' ? 'Pole' : 'Winner'}</span>
            <Award size={15} className="text-accent" aria-hidden="true" />
          </div>
          <div className="mt-2 flex flex-wrap items-baseline gap-2">
            <span className="text-[24px] font-bold tracking-tight text-ink-primary">
              {rankedRows[0]?.driver ?? '—'}
            </span>
            {metrics.p1Hit && (
              <span className="inline-flex items-center gap-1 rounded-full bg-regime-fast-bg px-2 py-0.5 text-[11px] font-semibold text-regime-fast">
                <CheckCircle2 size={11} /> Exact Hit
              </span>
            )}
          </div>
          <p className="mt-1 text-[12px] text-ink-tertiary" title={actualWinner?.team ?? ''}>
            Actual P1: <strong className="text-ink-secondary">{actualWinner?.driver ?? '—'}</strong>
          </p>
        </div>

        <div className="rounded-2xl border border-hairline bg-surface p-4">
          <div className="flex items-center justify-between text-[12px] font-medium text-ink-secondary">
            <span>Spearman Rank (ρ)</span>
            <TrendingUp size={15} className="text-regime-fast" aria-hidden="true" />
          </div>
          <div className="mt-2 flex flex-wrap items-baseline gap-2 tabular-nums">
            <span className="text-[24px] font-bold tracking-tight text-ink-primary">
              {metrics.spearmanRho !== null ? metrics.spearmanRho.toFixed(3) : '—'}
            </span>
            {sandboxEnabled &&
              metrics.spearmanRho !== null &&
              trainedMetrics.spearmanRho !== null && (
                <span
                  className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                    metrics.spearmanRho - trainedMetrics.spearmanRho >= 0.005
                      ? 'bg-regime-fast-bg text-regime-fast'
                      : metrics.spearmanRho - trainedMetrics.spearmanRho <= -0.005
                        ? 'bg-regime-slow-bg text-regime-slow'
                        : 'bg-surface-subtle text-ink-secondary'
                  }`}
                >
                  {metrics.spearmanRho - trainedMetrics.spearmanRho >= 0 ? '+' : ''}
                  {(metrics.spearmanRho - trainedMetrics.spearmanRho).toFixed(3)} vs model
                </span>
              )}
          </div>
          <p className="mt-1 text-[12px] text-ink-tertiary">Full-grid rank correlation</p>
        </div>

        <div className="rounded-2xl border border-hairline bg-surface p-4">
          <div className="flex items-center justify-between text-[12px] font-medium text-ink-secondary">
            <span>Mean Position Error</span>
            <Gauge size={15} className="text-regime-medium" aria-hidden="true" />
          </div>
          <div className="mt-2 flex flex-wrap items-baseline gap-2 tabular-nums">
            <span className="text-[24px] font-bold tracking-tight text-ink-primary">
              {metrics.meanPosError !== null ? `${metrics.meanPosError.toFixed(2)} pos` : '—'}
            </span>
            {sandboxEnabled &&
              metrics.meanPosError !== null &&
              trainedMetrics.meanPosError !== null && (
                <span
                  className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                    metrics.meanPosError - trainedMetrics.meanPosError <= -0.05
                      ? 'bg-regime-fast-bg text-regime-fast'
                      : metrics.meanPosError - trainedMetrics.meanPosError >= 0.05
                        ? 'bg-regime-slow-bg text-regime-slow'
                        : 'bg-surface-subtle text-ink-secondary'
                  }`}
                >
                  {metrics.meanPosError - trainedMetrics.meanPosError >= 0 ? '+' : ''}
                  {(metrics.meanPosError - trainedMetrics.meanPosError).toFixed(2)} vs model
                </span>
              )}
          </div>
          <p className="mt-1 text-[12px] text-ink-tertiary">Avg |pred − actual|</p>
        </div>

        <div className="rounded-2xl border border-hairline bg-surface p-4">
          <div className="flex items-center justify-between text-[12px] font-medium text-ink-secondary">
            <span>Top-3 Hits</span>
            <Sparkles size={15} className="text-accent" aria-hidden="true" />
          </div>
          <div className="mt-2 flex flex-wrap items-baseline gap-2 tabular-nums">
            <span
              className={`text-[24px] font-bold tracking-tight ${
                top3HitsCount === 3 ? 'text-regime-fast' : 'text-ink-primary'
              }`}
            >
              {top3HitsCount !== null ? `${top3HitsCount}/3` : '—'}
            </span>
            {top3HitsCount === 3 && (
              <span className="inline-flex items-center gap-1 rounded-full bg-regime-fast-bg px-2 py-0.5 text-[11px] font-semibold text-regime-fast">
                <CheckCircle2 size={11} /> Clean Sweep
              </span>
            )}
          </div>
          <p className="mt-1 text-[12px] text-ink-tertiary">
            {targetMode === 'quali' ? 'Grid top-3 overlap' : 'Podium top-3 overlap'}
          </p>
        </div>
      </section>

      {/* Main 2-Column Workbench: Clean Predictions Table + Sticky Circuit Card */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left 8 Cols: Projected vs. Actual Table (7 spacious columns only) */}
        <section className="min-w-0 overflow-hidden rounded-2xl border border-hairline bg-surface lg:col-span-8">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-5 py-3.5">
            <div className="min-w-0">
              <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
                Projected vs. Actual{' '}
                {targetMode === 'quali'
                  ? 'Qualifying Grid'
                  : targetMode === 'race_post_quali'
                    ? 'Race Finish (Post-Qualifying)'
                    : 'Race Finish (Pre-Qualifying)'}
              </h2>
              <p className="text-[12.5px] text-ink-secondary">
                Click any row to inspect driver details under the hood.
              </p>
            </div>
            {(sandboxEnabled || used2022SeedFallback) && (
              <span className="inline-flex items-center rounded-full border border-hairline bg-surface-subtle px-2.5 py-1 text-[11px] font-semibold text-ink-secondary">
                {sandboxEnabled
                  ? 'Live What-If Weights'
                  : '2022 Seed Fallback · Pooled Hier EN'}
              </span>
            )}
          </div>

          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-[13px]">
              <thead>
                <tr className="border-b border-hairline bg-surface-subtle/60 text-[10.5px] font-semibold tracking-[0.04em] whitespace-nowrap text-ink-tertiary uppercase">
                  <th className="py-2.5 pl-5 pr-3">Pred</th>
                  <th className="px-3 py-2.5">Driver</th>
                  <th className="px-3 py-2.5 text-right">Actual</th>
                  <th
                    className="px-3 py-2.5 text-right"
                    title={
                      targetMode === 'quali'
                        ? 'Causal probability of taking Pole (P1)'
                        : 'Causal probability of finishing P1'
                    }
                  >
                    {targetMode === 'quali' ? 'Pole %' : 'Win %'}
                  </th>
                  <th
                    className="px-3 py-2.5 text-right"
                    title={
                      targetMode === 'quali'
                        ? 'Causal probability of reaching Q3 (Top 10)'
                        : 'Causal probability of finishing Top 3'
                    }
                  >
                    {targetMode === 'quali' ? 'Q3 %' : 'Top-3 %'}
                  </th>
                  <th
                    className="px-3 py-2.5 text-right"
                    title={
                      targetMode === 'quali'
                        ? 'Causal probability of reaching Q2 (Top 15)'
                        : 'Causal probability of finishing Top 10'
                    }
                  >
                    {targetMode === 'quali' ? 'Q2 %' : 'Pts %'}
                  </th>
                  <th
                    className="py-2.5 pl-3 pr-5 text-right"
                    title="68% Highest Density Interval (≈ ±1σ) · Hover cells for IQR & P50"
                  >
                    68% HDI
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline/60 whitespace-nowrap tabular-nums">
                {rankedRows.map((row) => {
                  const isHighlighted =
                    (underHoodOpen && (row.driver === drvA || row.driver === drvB)) ||
                    inspectedDriver === row.driver;
                  const diffAbs = row.posDiff !== null ? Math.abs(row.posDiff) : null;
                  const isNonClassified = targetMode !== 'quali' && row.raceClassified === false;
                  const statusBadge = isNonClassified
                    ? row.raceStatus === 'DSQ'
                      ? 'DSQ'
                      : row.raceStatus === 'DNS'
                        ? 'DNS'
                        : row.raceStatus === 'Finished'
                          ? 'NC'
                          : 'DNF'
                    : null;
                  const probs =
                    targetMode === 'quali'
                      ? row.qualiProbs
                      : targetMode === 'race_post_quali'
                        ? row.racePostQualiProbs
                        : row.raceProbs;
                  const fmtFineProb = (p: number) =>
                    p <= 0 ? '0%' : p < 0.001 ? '<0.1%' : `${(p * 100).toFixed(1)}%`;
                  const fmtWholeProb = (p: number) =>
                    p <= 0 ? '0%' : p < 0.01 ? '<1%' : `${Math.round(p * 100)}%`;

                  return (
                    <tr
                      key={row.driver}
                      onClick={() => handleRowClick(row.driver, true)}
                      className={`cursor-pointer transition-colors hover:bg-surface-subtle/80 ${
                        isHighlighted ? 'bg-accent/6' : ''
                      }`}
                    >
                      <td className="py-2.5 pl-5 pr-3 font-bold text-ink-primary">
                        P{row.predPos}
                      </td>
                      <td className="px-3 py-2.5" title={row.team}>
                        <div className="flex items-center gap-2">
                          <span
                            className="h-4 w-1 shrink-0 rounded-full"
                            style={{ backgroundColor: getTeamColor(row.team) }}
                            aria-hidden="true"
                          />
                          <span className="font-bold text-ink-primary">{row.driver}</span>
                          <span className="hidden text-[11.5px] text-ink-tertiary sm:inline">
                            {row.team}
                          </span>
                          {(underHoodOpen || inspectedDriver !== null) && row.driver === drvA && (
                            <span className="rounded bg-accent-fill px-1.5 py-0.2 text-[9.5px] font-bold text-white">
                              A
                            </span>
                          )}
                          {underHoodOpen && row.driver === drvB && (
                            <span className="rounded bg-[#B45309] px-1.5 py-0.2 text-[9.5px] font-bold text-white">
                              B
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="px-3 py-2.5 text-right">
                        {row.actualPos !== null ? (
                          <span className="inline-flex items-center justify-end gap-1.5">
                            <span className="font-semibold text-ink-primary">P{row.actualPos}</span>
                            {statusBadge && (
                              <span
                                title={row.raceStatus ?? 'Not Classified'}
                                className="rounded border border-hairline/80 bg-surface-subtle px-1 py-0.2 text-[9.5px] font-bold text-ink-secondary"
                              >
                                {statusBadge}
                              </span>
                            )}
                            {targetMode === 'quali' && row.qualiNoTimeFlag && (
                              <span
                                title="No Qualifying lap time set"
                                className="rounded border border-hairline/80 bg-surface-subtle px-1 py-0.2 text-[9.5px] font-bold text-ink-secondary"
                              >
                                NT
                              </span>
                            )}
                            <span
                              className={`inline-flex min-w-[44px] items-center justify-center rounded-full px-2 py-0.5 text-[10.5px] font-bold ${
                                diffAbs === 0
                                  ? 'bg-regime-fast-bg text-regime-fast'
                                  : diffAbs !== null && diffAbs <= 2
                                    ? 'bg-surface-subtle text-ink-secondary'
                                    : 'bg-regime-slow-bg text-regime-slow'
                              }`}
                            >
                              {row.posDiff === 0
                                ? 'Exact'
                                : row.posDiff! > 0
                                  ? `+${row.posDiff}`
                                  : row.posDiff}
                            </span>
                          </span>
                        ) : (
                          <span className="text-ink-tertiary">—</span>
                        )}
                      </td>
                      <td className="px-3 py-2.5 text-right font-semibold text-ink-primary">
                        {probs ? fmtFineProb(probs.pWin) : <span className="text-ink-tertiary">—</span>}
                      </td>
                      <td className="px-3 py-2.5 text-right text-ink-secondary">
                        {probs ? (
                          targetMode === 'quali' ? (
                            fmtWholeProb(probs.pTop10)
                          ) : (
                            fmtFineProb(probs.pTop3)
                          )
                        ) : (
                          <span className="text-ink-tertiary">—</span>
                        )}
                      </td>
                      <td className="px-3 py-2.5 text-right text-ink-secondary">
                        {probs ? (
                          fmtWholeProb(targetMode === 'quali' ? probs.pTop15 : probs.pTop10)
                        ) : (
                          <span className="text-ink-tertiary">—</span>
                        )}
                      </td>
                      <td
                        className="py-2.5 pl-3 pr-5 text-right text-[12px] text-ink-secondary"
                        title={
                          probs
                            ? `68% HDI ≈ ±1σ: P${Math.round(probs.rankHdiLow)}–P${Math.round(probs.rankHdiHigh)} · IQR (P25–P75): P${Math.round(probs.rankP25)}–P${Math.round(probs.rankP75)} · P50: P${Math.round(probs.rankP50)}`
                            : undefined
                        }
                      >
                        {probs ? (
                          `P${Math.round(probs.rankHdiLow)}–${Math.round(probs.rankHdiHigh)}`
                        ) : (
                          <span className="text-ink-tertiary">—</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>

        {/* Right 4 Cols: Sticky Active Circuit Card Only */}
        <aside className="min-w-0 lg:col-span-4">
          {circuit && (
            <section className="space-y-3 rounded-2xl border border-hairline bg-surface p-5 lg:sticky lg:top-20">
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
                    {circuit.name}
                  </h2>
                  <p className="text-[12.5px] text-ink-secondary">{circuit.location}</p>
                </div>
                <Link
                  to="/circuits"
                  className="inline-flex shrink-0 items-center gap-1 rounded-full bg-surface-subtle px-2.5 py-1 text-[12px] font-semibold text-accent transition-colors hover:underline"
                >
                  Inspect <ArrowRight size={12} />
                </Link>
              </div>

              <TrackMapSvg circuit={circuit} compact />
              <CircuitFingerprintBar fingerprint={circuit.fingerprint} />
            </section>
          )}
        </aside>
      </div>

      {/* Collapsed-by-default "Under the Hood" Appendix Drawer */}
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
                Under the Hood · Model, Telemetry Inputs &amp; Sandbox
              </h2>
              <p className="text-[12px] text-ink-secondary">
                Switch models, inspect raw practice deltas, factor waterfall &amp; what-if sliders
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
            {/* 1. Causal Model Selector & Status */}
            <div className="flex flex-col gap-3 rounded-xl border border-hairline bg-surface-subtle/50 p-4 sm:flex-row sm:items-end sm:justify-between">
              <label className="flex w-full min-w-0 flex-col gap-1 sm:w-auto">
                <span className="flex flex-wrap items-center gap-1.5 text-[11px] font-semibold tracking-wider text-ink-tertiary uppercase">
                  <span>Prediction Model (Causal Forward-Chaining)</span>
                  {!sandboxEnabled && effectiveModelKey === recommendedModel && (
                    <span className="rounded-full bg-regime-fast-bg px-2 py-0.5 text-[9.5px] font-bold tracking-normal text-regime-fast normal-case">
                      Recommended
                    </span>
                  )}
                </span>
                <select
                  aria-label="Prediction Model"
                  value={effectiveModelKey}
                  disabled={sandboxEnabled}
                  onChange={(e) => setModelKey(e.target.value as ModelKey)}
                  className="w-full max-w-full min-w-0 rounded-xl border border-hairline bg-surface px-3 py-2 text-[13.5px] font-semibold text-ink-primary disabled:opacity-50 sm:w-auto"
                >
                  {availableModels.map((mk) => (
                    <option key={mk} value={mk}>
                      {MODEL_LABELS[mk]}
                    </option>
                  ))}
                </select>
              </label>

              <div className="flex flex-wrap items-center gap-2 text-[11.5px] text-ink-secondary">
                <span>
                  Probabilities &amp; 68% HDI: Dynamic State-Space Reverse-PL (72.8%–74.2% empirical
                  68% HDI coverage)
                </span>
                {sandboxEnabled && (
                  <button
                    type="button"
                    onClick={() => {
                      const p = PRESET_PROFILES[weekend.circuitKey] ?? PRESET_PROFILES.balanced;
                      setWeights(p.weights);
                      setSandboxEnabled(false);
                    }}
                    className="inline-flex items-center gap-1.5 rounded-full border border-accent bg-accent-fill px-3 py-1 text-[11.5px] font-semibold text-white"
                  >
                    <RotateCcw size={11} aria-hidden="true" />
                    What-If Sandbox Active · Reset
                  </button>
                )}
              </div>
            </div>

            {/* 2. Raw Telemetry Feature Deltas Table */}
            <section
              aria-label="Raw telemetry feature deltas"
              className="overflow-hidden rounded-xl border border-hairline bg-surface"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline bg-surface-subtle/50 px-4 py-2.5">
                <div>
                  <h3 className="text-[13.5px] font-bold text-ink-primary">
                    Raw Telemetry Feature Deltas
                  </h3>
                  <p className="text-[11.5px] text-ink-secondary">
                    Practice pace, corner speed regimes, straight-line trap
                    {targetMode === 'race_post_quali' ? ', and official starting grid (penalties & pit-lane starts).' : '.'}
                  </p>
                </div>
                <span className="text-[11px] font-medium text-ink-tertiary">
                  Relative to weekend field median
                </span>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-[12px]">
                  <thead>
                    <tr className="border-b border-hairline bg-surface-subtle/40 text-[10px] font-semibold tracking-wider whitespace-nowrap text-ink-tertiary uppercase">
                      <th className="py-2 pl-4 pr-2">Pred</th>
                      <th className="px-2 py-2">Driver</th>
                      {targetMode === 'race_post_quali' && (
                        <th className="px-2 py-2 text-right">Grid</th>
                      )}
                      <th className="px-2 py-2 text-right">
                        {targetMode === 'quali' ? 'FP Q Δ' : 'Long-Run Δ'}
                      </th>
                      <th className="px-2 py-2 text-right text-regime-slow">Slow Δ</th>
                      <th className="px-2 py-2 text-right text-regime-medium">Med Δ</th>
                      <th className="px-2 py-2 text-right text-regime-fast">Fast Δ</th>
                      <th className="py-2 pl-2 pr-4 text-right">Top Spd Δ</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-hairline/60 whitespace-nowrap tabular-nums">
                    {rankedRows.map((row) => {
                      const officialGrid = row.gridPosition ?? row.actualQualiPos;
                      const penDelta = row.gridPenaltyDelta ?? 0;
                      const isPitLane = Boolean(row.pitLaneStartFlag);
                      const isPinned = row.driver === drvA || row.driver === drvB;

                      return (
                        <tr
                          key={`raw-${row.driver}`}
                          onClick={() => handleRowClick(row.driver, false)}
                          className={`cursor-pointer transition-colors hover:bg-surface-subtle/80 ${
                            isPinned ? 'bg-accent/6' : ''
                          }`}
                        >
                          <td className="py-2 pl-4 pr-2 font-bold text-ink-primary">
                            P{row.predPos}
                          </td>
                          <td className="px-2 py-2" title={row.team}>
                            <span className="inline-flex items-center gap-1.5">
                              <span
                                className="h-3.5 w-1 shrink-0 rounded-full"
                                style={{ backgroundColor: getTeamColor(row.team) }}
                                aria-hidden="true"
                              />
                              <span className="font-bold text-ink-primary">{row.driver}</span>
                            </span>
                          </td>
                          {targetMode === 'race_post_quali' && (
                            <td className="px-2 py-2 text-right text-ink-secondary">
                              {officialGrid !== null ? (
                                <span className="inline-flex items-center gap-1">
                                  <span className="font-medium text-ink-primary">
                                    P{Math.round(officialGrid)}
                                  </span>
                                  {penDelta > 0 && (
                                    <span
                                      title={`Grid penalty: Qualified P${Math.round(row.actualQualiPos ?? officialGrid)} → Grid P${Math.round(officialGrid)}`}
                                      className="rounded bg-regime-slow-bg px-1 py-0.2 text-[9.5px] font-bold text-regime-slow"
                                    >
                                      +{Math.round(penDelta)} pen
                                    </span>
                                  )}
                                  {penDelta < 0 && (
                                    <span
                                      title={`Promoted ${Math.abs(Math.round(penDelta))} place(s) from Q P${Math.round(row.actualQualiPos ?? officialGrid)}`}
                                      className="rounded bg-surface-subtle px-1 py-0.2 text-[9.5px] font-semibold text-ink-secondary"
                                    >
                                      ↑{Math.abs(Math.round(penDelta))}
                                    </span>
                                  )}
                                  {isPitLane && (
                                    <span
                                      title="Pit-lane start"
                                      className="rounded bg-regime-medium-bg px-1 py-0.2 text-[9.5px] font-bold text-regime-medium"
                                    >
                                      PL
                                    </span>
                                  )}
                                </span>
                              ) : (
                                '—'
                              )}
                            </td>
                          )}
                          <td className="px-2 py-2 text-right font-medium text-ink-primary">
                            {fmtDeltaSeconds(
                              targetMode === 'quali'
                                ? row.qualiPaceDelta
                                : (row.longRunPaceDelta ?? row.qualiPaceDelta)
                            )}
                          </td>
                          <td className="px-2 py-2 text-right text-ink-secondary">
                            {fmtDeltaSpeed(row.slowCornerDelta)}
                          </td>
                          <td className="px-2 py-2 text-right text-ink-secondary">
                            {fmtDeltaSpeed(row.mediumCornerDelta)}
                          </td>
                          <td className="px-2 py-2 text-right text-ink-secondary">
                            {fmtDeltaSpeed(row.fastCornerDelta)}
                          </td>
                          <td className="py-2 pl-2 pr-4 text-right text-ink-secondary">
                            {fmtDeltaSpeed(row.topSpeedDelta ?? row.speedTrapDelta)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>

            {/* 3. Evidence Panel (Waterfall / H2H) + 4. Interactive What-If Sandbox */}
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
              <div className="min-w-0 lg:col-span-8">
                {/* Compact 2-Tab Evidence Panel: Contribution Waterfall vs Head-to-Head Speed Profile */}
                {rowA && rowB && (
                  <section className="rounded-xl border border-hairline bg-surface p-5">
              <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
                <div className="space-y-1">
                  <div className="inline-flex rounded-full border border-hairline bg-surface-subtle p-0.5 text-[12px] font-semibold">
                    <button
                      type="button"
                      onClick={() => setEvidenceTab('waterfall')}
                      className={`rounded-full px-3 py-1 transition-colors ${
                        evidenceTab === 'waterfall'
                          ? 'bg-accent-fill text-white'
                          : 'text-ink-secondary hover:text-ink-primary'
                      }`}
                    >
                      Why P{rowA.predPos}? Contribution Waterfall
                    </button>
                    <button
                      type="button"
                      onClick={() => setEvidenceTab('h2h')}
                      className={`rounded-full px-3 py-1 transition-colors ${
                        evidenceTab === 'h2h'
                          ? 'bg-accent-fill text-white'
                          : 'text-ink-secondary hover:text-ink-primary'
                      }`}
                    >
                      Head-to-Head Spreads
                    </button>
                  </div>
                  <p className="text-[12px] text-ink-secondary">
                    {evidenceTab === 'waterfall'
                      ? sandboxEnabled
                        ? `Signed feature contributions pushing ${rowA.driver} ahead of (+) or behind (−) field median under live What-If weights.`
                        : effectiveModelKey === 'hierarchical_prior_baseline' ||
                            effectiveModelKey === 'team_prior_baseline'
                          ? `Zero-telemetry prior: ${MODEL_LABELS[effectiveModelKey]} ranks ${rowA.driver} from rolling constructor & driver form without FP weights.`
                          : effectiveModelKey === 'attrition_pure_history'
                            ? `Zero-telemetry probabilistic Reverse Plackett–Luce (a.tw) prior ranking ${rowA.driver} solely from completed GP finishing orders.`
                            : effectiveModelKey === 'attrition_covariate'
                              ? `Signed weekend telemetry inputs alongside Reverse Plackett–Luce (a.tw) survival priors for ${rowA.driver}.`
                              : effectiveModelKey === 'pooled_hierarchical_elasticnet'
                                ? `Signed telemetry contributions pushing ${rowA.driver} ahead of (+) or behind (−) field median (combined with online Car & Driver|Car priors).`
                                : effectiveModelKey === 'dynamic_rpl_linear_s1' ||
                                    effectiveModelKey === 'dynamic_rpl_gpboost_s1'
                                  ? `Signed Stage-1 telemetry contributions for ${rowA.driver}, fused with time-varying Dynamic State-Space Reverse-PL car & driver random-walk skills.`
                                  : `Signed feature contributions pushing ${rowA.driver} ahead of (+) or behind (−) field median under learned circuit weights.`
                      : `Direct ${rowA.driver} vs. ${rowB.driver} comparison across the exact same model inputs (scaled to field spread).`}
                  </p>
                </div>

                {evidenceTab === 'waterfall' ? (
                  <div className="flex flex-wrap items-center gap-2 text-[12px]">
                    <select
                      aria-label="Inspect Driver"
                      value={drvA}
                      onChange={(e) => setCompareDrivers([e.target.value, drvB])}
                      className="rounded-lg border border-hairline bg-surface-subtle px-2.5 py-1 font-semibold text-ink-primary"
                    >
                      {rankedRows.map((r) => (
                        <option key={r.driver} value={r.driver}>
                          P{r.predPos} · {r.driver} ({r.team})
                        </option>
                      ))}
                    </select>
                    <Link
                      to={
                        TELEMETRY_THEATRE_TRACKS.has(weekend.circuitKey)
                          ? `/telemetry?track=${encodeURIComponent(circuit?.shortName ?? weekend.circuitKey)}`
                          : '/telemetry'
                      }
                      title={
                        TELEMETRY_THEATRE_TRACKS.has(weekend.circuitKey)
                          ? `Open ${circuit?.shortName ?? weekend.circuitKey} replay in Telemetry Theatre`
                          : 'Open Telemetry Theatre (26 circuits available)'
                      }
                      className="inline-flex items-center gap-1 rounded-lg border border-hairline bg-surface-subtle px-2.5 py-1 font-semibold text-accent hover:border-accent"
                    >
                      <Activity size={13} aria-hidden="true" />
                      Telemetry →
                    </Link>
                  </div>
                ) : (
                  <div className="flex items-center gap-2 text-[13px]">
                    <select
                      aria-label="Driver A"
                      value={drvA}
                      onChange={(e) => setCompareDrivers([e.target.value, drvB])}
                      className="rounded-lg border border-hairline bg-surface-subtle px-2.5 py-1 font-semibold text-ink-primary"
                    >
                      {rankedRows.map((r) => (
                        <option key={r.driver} value={r.driver}>
                          A: {r.driver} (P{r.predPos})
                        </option>
                      ))}
                    </select>
                    <span className="text-ink-tertiary">vs</span>
                    <select
                      aria-label="Driver B"
                      value={drvB}
                      onChange={(e) => setCompareDrivers([drvA, e.target.value])}
                      className="rounded-lg border border-hairline bg-surface-subtle px-2.5 py-1 font-semibold text-ink-primary"
                    >
                      {rankedRows.map((r) => (
                        <option key={r.driver} value={r.driver}>
                          B: {r.driver} (P{r.predPos})
                        </option>
                      ))}
                    </select>
                  </div>
                )}
              </div>

              {evidenceTab === 'waterfall' ? (
                <div className="space-y-3">
                  {/* Fixed-scale field-relative diverging waterfall — always shows ALL canonical factors + explicit "No data" */}
                  <div className="space-y-2 pt-1 tabular-nums">
                    {waterfallData.map((entry) => {
                      const pct = Math.min(100, (Math.abs(entry.gain) / waterfallFieldMax) * 100);
                      const isPos = entry.gain > 0.0005;
                      const isNeg = entry.gain < -0.0005;
                      return (
                        <div
                          key={entry.feature}
                          className={`grid grid-cols-12 items-center gap-2 rounded-lg px-2 py-1.5 transition-colors hover:bg-surface-subtle/70 ${
                            !entry.hasData ? 'opacity-85' : ''
                          }`}
                        >
                          {/* Factor name + raw telemetry value */}
                          <div className="col-span-5 min-w-0 sm:col-span-4">
                            <div className="truncate text-[12px] font-semibold text-ink-primary">
                              {entry.feature}
                            </div>
                            <div className="truncate text-[11px] text-ink-tertiary">
                              {entry.hasData ? (
                                <>
                                  {entry.rawLabel}
                                  <span className="ml-1.5 text-[10px] opacity-75">
                                    ({entry.weightLabel})
                                  </span>
                                </>
                              ) : (
                                <span className="italic">No data</span>
                              )}
                            </div>
                          </div>

                          {/* Centered 0 diverging bar scaled to strongest factor across the field */}
                          <div className="col-span-5 sm:col-span-6">
                            {!entry.hasData ? (
                              <div className="flex h-5 items-center justify-center rounded-md border border-dashed border-hairline/70 bg-surface-subtle/30 text-[10.5px] font-medium text-ink-tertiary">
                                No telemetry data for this session
                              </div>
                            ) : (
                              <div className="relative grid h-5 grid-cols-2 items-center rounded-md bg-surface-subtle/50">
                                {/* Left half: negative (slower / costs rank) */}
                                <div className="flex h-full items-center justify-end pr-0.5">
                                  {isNeg && (
                                    <div
                                      style={{ width: `${pct.toFixed(1)}%` }}
                                      className="h-3.5 rounded-l-sm bg-[#E11D48] transition-all"
                                    />
                                  )}
                                </div>
                                {/* Center zero axis */}
                                <div
                                  className="pointer-events-none absolute top-0 bottom-0 left-1/2 w-px -translate-x-1/2 bg-ink-tertiary/60"
                                  aria-hidden="true"
                                />
                                {/* Right half: positive (faster / helps rank) */}
                                <div className="flex h-full items-center justify-start pl-0.5">
                                  {isPos && (
                                    <div
                                      style={{ width: `${pct.toFixed(1)}%` }}
                                      className="h-3.5 rounded-r-sm bg-[#059669] transition-all"
                                    />
                                  )}
                                </div>
                              </div>
                            )}
                          </div>

                          {/* Exact numeric contribution readout */}
                          <div className="col-span-2 text-right text-[12px] font-bold">
                            {!entry.hasData ? (
                              <span className="font-medium text-ink-tertiary">No data</span>
                            ) : entry.unusedByModel ? (
                              <span className="font-medium text-ink-tertiary">0.00</span>
                            ) : (
                              <span
                                className={
                                  isPos
                                    ? 'text-regime-fast'
                                    : isNeg
                                      ? 'text-regime-slow'
                                      : 'text-ink-secondary'
                                }
                              >
                                {entry.gain > 0 ? '+' : ''}
                                {entry.gain.toFixed(2)}
                              </span>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>

                  {/* Field-wide axis scale footer */}
                  <div className="grid grid-cols-12 items-center gap-2 px-2 text-[10.5px] font-medium tabular-nums text-ink-tertiary">
                    <div className="col-span-5 sm:col-span-4">Field-wide scale</div>
                    <div className="col-span-5 flex items-center justify-between sm:col-span-6">
                      <span>−{waterfallFieldMax.toFixed(1)}</span>
                      <span>0 (Median)</span>
                      <span>+{waterfallFieldMax.toFixed(1)}</span>
                    </div>
                    <div className="col-span-2 text-right">Impact</div>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2 border-t border-hairline/70 pt-2.5 text-[11.5px] tabular-nums text-ink-secondary">
                    <div className="flex flex-wrap items-center gap-3">
                      <span className="inline-flex items-center gap-1 font-semibold text-regime-fast">
                        <span className="h-2 w-2 rounded-full bg-[#059669]" />
                        + Helps rank (faster)
                      </span>
                      <span className="inline-flex items-center gap-1 font-semibold text-regime-slow">
                        <span className="h-2 w-2 rounded-full bg-[#E11D48]" />
                        − Costs rank (slower)
                      </span>
                    </div>
                    <span>
                      Practice sample: <strong className="text-ink-primary">{rowA.totalFpLaps ?? '—'}</strong> timed laps ·{' '}
                      <strong className="text-ink-primary">{rowA.totalLongRunLaps ?? 0}</strong> long-run laps
                    </span>
                  </div>
                </div>
              ) : (
                <div className="space-y-2 pt-1 tabular-nums">
                  <div className="grid grid-cols-12 items-center gap-2 px-2 text-[10.5px] font-semibold tracking-wider text-ink-tertiary uppercase">
                    <div className="col-span-4">Input Factor</div>
                    <div className="col-span-2 text-right text-accent">A · {rowA.driver}</div>
                    <div className="col-span-4 text-center">Advantage Spread</div>
                    <div className="col-span-2 text-left text-regime-medium">B · {rowB.driver}</div>
                  </div>
                  {h2hSpreadRows.map((item) => {
                    const aLeads = item.hasBoth && item.advA > 1e-4;
                    const bLeads = item.hasBoth && item.advA < -1e-4;
                    return (
                      <div
                        key={item.label}
                        className={`grid grid-cols-12 items-center gap-2 rounded-lg px-2 py-1.5 transition-colors hover:bg-surface-subtle/70 ${
                          !item.hasBoth ? 'opacity-65' : ''
                        }`}
                      >
                        <div className="col-span-4 truncate text-[12px] font-semibold text-ink-primary">
                          {item.label}
                        </div>
                        <div
                          className={`col-span-2 text-right text-[11.5px] font-semibold ${
                            !item.hasA
                              ? 'italic text-ink-tertiary'
                              : aLeads
                                ? 'text-accent'
                                : 'text-ink-secondary'
                          }`}
                        >
                          {item.rawA}
                        </div>
                        <div className="col-span-4 space-y-0.5">
                          {!item.hasBoth ? (
                            <div className="flex h-4 items-center justify-center rounded border border-dashed border-hairline/70 text-[10px] text-ink-tertiary">
                              No data
                            </div>
                          ) : (
                            <>
                              <div className="relative grid h-3.5 grid-cols-2 items-center rounded bg-surface-subtle/60">
                                <div className="flex h-full items-center justify-end pr-0.5">
                                  {aLeads && (
                                    <div
                                      style={{ width: `${item.barPct.toFixed(1)}%` }}
                                      className="h-2.5 rounded-l-sm bg-[#0071E3]"
                                    />
                                  )}
                                </div>
                                <div className="pointer-events-none absolute top-0 bottom-0 left-1/2 w-px -translate-x-1/2 bg-ink-tertiary/60" />
                                <div className="flex h-full items-center justify-start pl-0.5">
                                  {bLeads && (
                                    <div
                                      style={{ width: `${item.barPct.toFixed(1)}%` }}
                                      className="h-2.5 rounded-r-sm bg-[#D97706]"
                                    />
                                  )}
                                </div>
                              </div>
                              <div className="text-center text-[10px] font-medium text-ink-tertiary">
                                {item.spreadText}
                              </div>
                            </>
                          )}
                        </div>
                        <div
                          className={`col-span-2 text-left text-[11.5px] font-semibold ${
                            !item.hasB
                              ? 'italic text-ink-tertiary'
                              : bLeads
                                ? 'text-regime-medium'
                                : 'text-ink-secondary'
                          }`}
                        >
                          {item.rawB}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
                  </section>
                )}
              </div>

              {/* Right 4 Cols inside drawer: Live What-If Sensitivity Sandbox */}
              <aside className="min-w-0 lg:col-span-4">
                <section className="space-y-4 rounded-xl border border-hairline bg-surface p-4">
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <p className="text-[11px] font-bold tracking-wider text-accent uppercase">
                        Interactive Sensitivity Sandbox
                      </p>
                      <h3 className="text-[15px] font-bold text-ink-primary">
                        Test Within-Track Hypotheses
                      </h3>
                    </div>
                    <button
                      type="button"
                      onClick={() => {
                        const p = PRESET_PROFILES[weekend.circuitKey] ?? PRESET_PROFILES.balanced;
                        setWeights(p.weights);
                        setSandboxEnabled(false);
                      }}
                      title="Reset to trained model"
                      className="inline-flex items-center gap-1 rounded-lg border border-hairline px-2 py-1 text-[11px] font-semibold text-ink-secondary hover:text-ink-primary"
                    >
                      <RotateCcw size={12} /> Reset
                    </button>
                  </div>

                  <p className="text-[12px] leading-relaxed text-ink-secondary">
                    Test aerodynamic bias hypotheses against this weekend&apos;s trained model (for
                    example, check whether biasing straight-line speed traps actually helps or hurts
                    at Monza).
                  </p>

                  {/* Quick circuit profile presets */}
                  <div className="grid grid-cols-2 gap-1.5">
                    {Object.entries(PRESET_PROFILES).map(([key, preset]) => (
                      <button
                        key={key}
                        type="button"
                        onClick={() => {
                          setSandboxEnabled(true);
                          setWeights(preset.weights);
                        }}
                        className="rounded-xl border border-hairline bg-surface-subtle px-2.5 py-1.5 text-left text-[11px] font-semibold text-ink-primary transition-colors hover:border-accent"
                      >
                        {preset.label}
                      </button>
                    ))}
                  </div>

                  {/* Live Sliders */}
                  <div className="space-y-3 pt-1">
                    {(
                      [
                        ...(targetMode === 'race_post_quali'
                          ? ([['grid', 'Starting Grid Weight (Q)', 'text-accent']] as const)
                          : ([] as const)),
                        ['pace', 'FP Pace Base Weight', 'text-ink-primary'],
                        ['slow', 'Slow Corners (<130 km/h)', 'text-regime-slow'],
                        ['medium', 'Medium Corners (130–210)', 'text-regime-medium'],
                        ['fast', 'Fast Corners (>210 km/h)', 'text-regime-fast'],
                        ['straight', 'Straight-Line Top Speed', 'text-accent'],
                      ] as const
                    ).map(([field, label, tone]) => {
                      const avail = sliderAvailability[field];
                      return (
                        <label
                          key={field}
                          className={`block space-y-1 ${!avail ? 'opacity-65' : ''}`}
                        >
                          <div className="flex items-center justify-between text-[12px]">
                            <span className={`font-semibold ${avail ? tone : 'text-ink-tertiary'}`}>
                              {label}
                            </span>
                            {avail ? (
                              <span className="font-mono text-[12px] font-semibold tabular-nums text-ink-primary">
                                {weights[field].toFixed(2)}×
                              </span>
                            ) : (
                              <span className="rounded bg-surface-subtle px-1.5 py-0.5 text-[10px] font-semibold text-ink-tertiary">
                                No data
                              </span>
                            )}
                          </div>
                          <input
                            type="range"
                            min={0}
                            max={2}
                            step={0.05}
                            disabled={!avail}
                            value={weights[field]}
                            onChange={(e) => {
                              setSandboxEnabled(true);
                              setWeights((prev) => ({
                                ...prev,
                                [field]: parseFloat(e.target.value),
                              }));
                            }}
                            className="h-1.5 w-full cursor-pointer disabled:cursor-not-allowed"
                          />
                        </label>
                      );
                    })}
                  </div>
                </section>
              </aside>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
