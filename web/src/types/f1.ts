export type ModelKey =
  | 'random_shuffle'
  | 'team_prior_baseline'
  | 'hierarchical_prior_baseline'
  | 'attrition_pure_history'
  | 'attrition_covariate'
  | 'fp_pace_baseline'
  | 'quali_grid_baseline'
  | 'global_pace_ridge'
  | 'global_all_ridge'
  | 'pooled_interaction_elasticnet'
  | 'pooled_hierarchical_elasticnet'
  | 'pooled_interaction_ridge'
  | 'within_track_elasticnet'
  | 'within_track_ridge'
  | 'global_gbr'
  | 'bayesian_quali_gamm'
  | 'horseshoe_spline_attrition'
  | 'gpboost_mixed_effects'
  | 'dynamic_rpl_linear_s1'
  | 'dynamic_rpl_gpboost_s1'
  | 'dynamic_rpl_pure'
  | 'dual_gpboost_gamm';

export type OrderEffectModelKey =
  | 'hierarchical_prior_baseline'
  | 'pooled_interaction_elasticnet'
  | 'pooled_hierarchical_elasticnet'
  | 'online_expanding_pooled_en';

export type CornerRegime = 'slow' | 'medium' | 'fast';
export type CornerRegimeMode = 'fixed_kmh' | 'era_quantile' | 'lateral_g';
export type TargetMode = 'quali' | 'race' | 'race_post_quali';
export type ChampionshipModelKey =
  | 'dynamic_rpl_championship'
  | 'attrition_hierarchical_correlated'
  | 'attrition_pure_history_iid'
  | 'naive_ytd_pace';

export interface ProbDistributionSummary {
  pWin: number;
  pTop3: number;
  pTop10: number;
  pTop15: number;
  rankHdiLow: number;
  rankHdiHigh: number;
  rankP10: number;
  rankP25: number;
  rankP50: number;
  rankP75: number;
  rankP90: number;
}

export interface TrackOutlinePoint {
  x: number;
  y: number;
  d: number;
  speed: number;
  throttle: number;
  brake: number;
}

export interface SpeedTracePoint {
  distance: number;
  speed: number;
  throttle: number;
  brake: number;
}

export interface CornerMarker {
  id: string;
  number: number;
  distance: number;
  entryDistance: number;
  exitDistance: number;
  medianApexSpeed: number;
  regime: CornerRegime;
  x: number;
  y: number;
}

export interface TrackFingerprint {
  pct_slow_corners: number | null;
  pct_medium_corners: number | null;
  pct_fast_corners: number | null;
  straight_fraction: number | null;
  pct_slow_distance?: number | null;
  pct_medium_distance?: number | null;
  pct_fast_distance?: number | null;
  pct_straight_distance?: number | null;
  corners_per_km: number | null;
  n_corners: number | null;
  mean_apex_speed_kmh: number | null;
}

export interface CircuitData {
  circuitKey: string;
  name: string;
  shortName: string;
  gpName?: string;
  location: string;
  country?: string;
  trackLengthM: number;
  fastestLapDriver: string;
  sourceYear?: number | null;
  sourceSessionName?: string | null;
  fingerprint: TrackFingerprint;
  outline: TrackOutlinePoint[];
  speedTrace: SpeedTracePoint[];
  corners: CornerMarker[];
}

export interface DriverWeekendRow {
  driver: string;
  team: string;
  constructorLineageId?: string | null;
  qualiPaceDelta: number | null;
  bestLapDelta: number | null;
  theoreticalBestDelta: number | null;
  s1Delta: number | null;
  s2Delta: number | null;
  s3Delta: number | null;
  slowCornerDelta: number | null;
  mediumCornerDelta: number | null;
  fastCornerDelta: number | null;
  speedTrapDelta: number | null;
  topSpeedDelta: number | null;
  fullThrottleDelta: number | null;
  longRunPaceDelta: number | null;
  tireDegSlopeDelta: number | null;
  longRunConsistencyDelta: number | null;
  sprintQualiPos?: number | null;
  sprintRacePos?: number | null;
  sprintQualiPaceDelta?: number | null;
  totalFpLaps: number | null;
  totalLongRunLaps: number | null;
  actualQualiTimeDelta: number | null;
  actualQualiPos: number | null;
  gridPosition?: number | null;
  gridPenaltyDelta?: number | null;
  pitLaneStartFlag?: boolean | null;
  qualiNoTimeFlag?: boolean | null;
  actualRacePos: number | null;
  raceStatus: string | null;
  raceClassified?: boolean | null;
  racePoints?: number | null;
  sprintPoints?: number | null;
  pWin?: number | null;
  pTop3?: number | null;
  pTop10?: number | null;
  pTop15?: number | null;
  rankHdiLow?: number | null;
  rankHdiHigh?: number | null;
  rankP10?: number | null;
  rankP25?: number | null;
  rankP50?: number | null;
  rankP75?: number | null;
  rankP90?: number | null;
  qualiProbs?: ProbDistributionSummary | null;
  raceProbs?: ProbDistributionSummary | null;
  racePostQualiProbs?: ProbDistributionSummary | null;
  qualiPreds: Partial<Record<ModelKey, number | null>>;
  racePreds: Partial<Record<ModelKey, number | null>>;
  racePostQualiPreds: Partial<Record<ModelKey, number | null>>;
}

export interface WeekendData {
  id: string;
  year: number;
  roundNum?: number;
  calendarRound?: number;
  circuitKey: string;
  eventName: string;
  weekendFormat: 'standard' | 'sprint';
  sessionsUsed: string[];
  drivers: DriverWeekendRow[];
}

export interface ModelMetricRow {
  model: ModelKey;
  tier?: number;
  tier_label?: string;
  label?: string;
  hypothesis?: string;
  is_primary_baseline?: number | boolean;
  mae: number | null;
  spearman_rho: number | null;
  kendall_tau: number | null;
  mean_pos_error: number | null;
  top3_hits: number | null;
  top10_hits: number | null;
  p1_hit: number | null;
  brier_win?: number | null;
  brier_top3?: number | null;
  brier_top10?: number | null;
  log_loss_win?: number | null;
  order_log_score?: number | null;
  n_weekends?: number | null;
}

export interface PerWeekendMetricRow extends ModelMetricRow {
  year: number;
  round_num?: number;
  circuit_key: string;
  n_drivers: number;
  eval_subset?: string;
  split?: string;
}

export interface CausalModelMetricRow {
  model: ModelKey;
  label: string;
  tier: number;
  tierLabel: string;
  isPrimaryBaseline: boolean;
  hypothesis: string;
  mae: number | null;
  spearman: number | null;
  kendall: number | null;
  meanPosError: number | null;
  top3Hits: number | null;
  top10Hits: number | null;
  p1HitRate: number | null;
  brierWin: number | null;
  brierTop3: number | null;
  brierTop10: number | null;
  logLossWin: number | null;
  orderLogScore: number | null;
  nWeekends: number;
}

export interface CornerRegimeArmSummary {
  regimeMode: CornerRegimeMode;
  weekendsRecomputed: number;
  totalCornersClassified: number;
  pctSlow: number;
  pctMedium: number;
  pctFast: number;
  medianApexLateralG: number;
  meanPrimarySpearman: number;
  meanPrimaryMpe: number;
  mean2025Spearman: number;
  mean2025Mpe: number;
  mean2026Spearman: number;
  mean2026Mpe: number;
}

export interface CornerRegimeModelRow {
  regimeMode: CornerRegimeMode;
  target: TargetMode;
  model: ModelKey;
  primary2023_2025_spearman: number;
  primary2023_2025_kendall: number;
  primary2023_2025_mpe: number;
  year2025_spearman: number;
  year2025_kendall: number;
  year2025_mpe: number;
  stress2026_spearman: number;
  stress2026_kendall: number;
  stress2026_mpe: number;
}

export interface CausalLeaderSnippet {
  model: ModelKey;
  label: string;
  spearman: number;
  kendall: number;
  meanPosError: number;
  p1HitRate: number;
}

export interface ShapMainEffectRow {
  feature: string;
  meanAbsShap: number;
  r2Linear: number;
  nonLinearity: number;
}

export interface ShapInteractionRow {
  featureA: string;
  featureB: string;
  meanAbsInteraction: number;
  sharePct: number;
}

export interface ShapSplitAudit {
  topMainEffects: ShapMainEffectRow[];
  topInteractions: ShapInteractionRow[];
  gpboostVsElasticNet: {
    deltaRho: number;
    pValue: number;
    winRate: number;
  };
}

export interface BayesianCoverageRow {
  cohort: string;
  cohortKey: string;
  target: TargetMode;
  bayesianModel: ModelKey;
  dynamicModel?: ModelKey;
  nRows: number;
  bayesianCoverage68: number;
  bayesianWidth68: number;
  pureHistoryCoverage68: number;
  covariateAttritionCoverage68: number;
  bayesianCoverage90: number;
  dynamicCoverage68?: number | null;
  dynamicWidth68?: number | null;
  dynamicCoverage90?: number | null;
}

export interface ForwardVsReversePlSplit {
  n: number;
  reversePlOls: number;
  forwardPlOls: number;
  deltaOls: number;
  pValue: number;
}

export interface NutpieLaplaceCheckpointRow {
  checkpoint: string;
  nRaces: number;
  fitSeconds: number;
  maxRhat: number;
  nDivergences: number;
  minEssBulk: number;
  meanCorr: number;
  sdCorr: number;
  sigmaRwMean: number;
  laplaceEbSigmaRw: number;
  betaS1Mean?: number;
  laplaceBetaS1?: number;
}

export interface DualGammAblationRow {
  standaloneModel: ModelKey;
  deltaRho: number;
  pValueRho: number;
  deltaOls: number;
  pValueOls: number;
  deltaBrierWin: number;
  pValueBrierWin: number;
  significant: boolean;
  summary: string;
}

export interface DynamicStateSpaceDiagnostics {
  forwardVsReversePl: Record<
    TargetMode,
    {
      primary_2023_2025: ForwardVsReversePlSplit;
      stress_2026: ForwardVsReversePlSplit;
    }
  >;
  nutpieVsLaplace: {
    nCheckpoints: number;
    maxRhat: number;
    totalDivergences: number;
    minMeanCorr: number;
    maxMeanCorr: number;
    minSdCorr: number;
    maxSdCorr: number;
    learnedSigmaRwRange: [number, number];
    checkpoints: NutpieLaplaceCheckpointRow[];
  };
  dualGammAblation: Record<TargetMode, DualGammAblationRow>;
}

export interface BayesianMeffSummary {
  min: number;
  max: number;
  mean: number;
  nDesignCols: number;
  byFold: Record<string, number>;
}

export interface AdvancedDiagnosticsPayload {
  shapAudit: Record<
    TargetMode,
    {
      primary_2023_2025: ShapSplitAudit;
      stress_2026: ShapSplitAudit;
    }
  >;
  bayesianCalibration: {
    coverageTable: BayesianCoverageRow[];
    posteriorHighlights: {
      studentTNuRange: {
        min: number;
        max: number;
        byFold: Record<string, number>;
      };
      horseshoeMeffByTarget: Record<TargetMode, BayesianMeffSummary>;
      nonlinearSplineFindings: Array<{
        target: TargetMode;
        feature: string;
        maxAbsMean: number;
        foldsActive: number;
      }>;
      mcmcRhatNote: string;
    };
  };
  dynamicStateSpace?: DynamicStateSpaceDiagnostics;
}

export interface CausalValidationPayload {
  quali: {
    primary_2023_2025: CausalModelMetricRow[];
    stress_2026: CausalModelMetricRow[];
  };
  race: {
    primary_2023_2025: CausalModelMetricRow[];
    classified_2023_2025: CausalModelMetricRow[];
    stress_2026: CausalModelMetricRow[];
    classified_stress_2026: CausalModelMetricRow[];
  };
  race_post_quali: {
    primary_2023_2025: CausalModelMetricRow[];
    classified_2023_2025: CausalModelMetricRow[];
    stress_2026: CausalModelMetricRow[];
    classified_stress_2026: CausalModelMetricRow[];
  };
  cornerRegimeAB: {
    defaultRetained: CornerRegimeMode;
    elapsedSec: number;
    arms: CornerRegimeArmSummary[];
    rows: CornerRegimeModelRow[];
  };
  advancedDiagnostics?: AdvancedDiagnosticsPayload;
  verdict: {
    headline: string;
    summary: string;
    qualiLeader: CausalLeaderSnippet;
    racePreQualiLeader: CausalLeaderSnippet;
    racePostQualiLeader: CausalLeaderSnippet;
    racePostQualiProperScoringLeader?: {
      model: ModelKey;
      label: string;
      spearman: number;
      meanPosError: number;
      p1HitRate: number;
      brierWin: number;
      brierTop3: number;
      logLossWin: number;
      orderLogScore: number;
    };
    racePostQuali2026Leader?: CausalLeaderSnippet;
    racePostQualiClassifiedLeader: CausalLeaderSnippet;
    regBreak2026Note: string;
    attritionVsRegressionNote: string;
    gpboostNullResultNote?: string;
    championshipNote: string;
    cornerRegimeNote: string;
  };
}

export interface ChampionshipMetricRow {
  model: ChampionshipModelKey;
  label: string;
  nCheckpoints?: number;
  posErrorSum: number;
  posMae: number;
  brierChampion: number;
  loglossChampion: number;
  championNll: number;
  brierTop3: number;
  loglossTop3: number;
  spearman: number;
  kendall: number;
  pointsMae: number;
}

export interface ChampionshipCheckpointCurvePoint {
  round: number;
  nRemainingRounds: number;
  model: ChampionshipModelKey;
  label: string;
  posErrorSum: number;
  posMae: number;
  brierChampion: number;
  loglossChampion: number;
  championNll: number;
  brierTop3: number;
  loglossTop3: number;
  spearman: number;
  kendall: number;
  pointsMae: number;
}

export interface ChampionshipStandingsForecastRow {
  driver?: string;
  team: string;
  lineageId: string;
  ytdPoints: number;
  expectedFinalPoints: number;
  pointsHdiLow: number;
  pointsHdiHigh: number;
  pointsP10: number;
  pointsP25: number;
  pointsP50: number;
  pointsP75: number;
  pointsP90: number;
  pChampion: number;
  pTop3: number;
  expectedFinalRank: number;
  actualFinalPoints: number;
  actualFinalRank: number;
}

export interface ChampionshipCheckpoint {
  round: number;
  afterEvent: string;
  wdc: ChampionshipStandingsForecastRow[];
  wcc: ChampionshipStandingsForecastRow[];
}

export interface PostTestingSummaryRow {
  mode: string;
  label: string;
  posErrorSum: number;
  posMae: number;
  spearman: number;
  brierChampion: number;
  loglossChampion: number;
  brierTop3: number;
  pointsMae: number;
  exactHits: number;
  top3Hits: number;
}

export interface PostTestingConstructorRow {
  rank: number;
  lineageId: string;
  team: string;
  longRunPctDelta: number;
  bestLapPctDelta: number;
  speedTrapDelta: number;
  totalLaps: number;
  totalLapsZ: number;
  actualWccRank: number;
  actualWccPoints: number;
}

export interface PostTestingRawCorrelationSplit {
  r1Quali: number;
  r1QualiBest: number;
  r1Race: number;
  finalWcc: number;
}

export interface PostTestingPayload {
  method: string;
  label: string;
  summary: {
    primary_2023_2025: {
      wdc: PostTestingSummaryRow[];
      wcc: PostTestingSummaryRow[];
    };
    stress_2026: {
      wdc: PostTestingSummaryRow[];
      wcc: PostTestingSummaryRow[];
    };
  };
  testingByYear: Record<string, PostTestingConstructorRow[]>;
  rawCorrelations: {
    longRunPace: {
      mean2022_2025: PostTestingRawCorrelationSplit;
      stress2026: PostTestingRawCorrelationSplit;
    };
    bestLap: {
      mean2022_2025: PostTestingRawCorrelationSplit;
      stress2026: PostTestingRawCorrelationSplit;
    };
  };
}

export interface ChampionshipSeasonPayload {
  year: number;
  totalRounds: number;
  sprintRounds: number[];
  hasFastestLapPoint: boolean;
  checkpoints: ChampionshipCheckpoint[];
  postTestingCheckpoints?: ChampionshipCheckpoint[];
}

export interface ChampionshipPhaseSummary {
  r0: ChampionshipMetricRow[];
  early_r1_r5: ChampionshipMetricRow[];
  mid_r6_r15: ChampionshipMetricRow[];
  late_r16_plus: ChampionshipMetricRow[];
}

export interface ChampionshipExecutiveSummary {
  wdcPrimaryR0: ChampionshipMetricRow[];
  wccPrimaryR0: ChampionshipMetricRow[];
  wccByPhase: {
    primary_2023_2025: ChampionshipPhaseSummary;
    stress_2026: ChampionshipPhaseSummary;
  };
  wdcByPhase: {
    primary_2023_2025: ChampionshipPhaseSummary;
    stress_2026: ChampionshipPhaseSummary;
  };
}

export interface ChampionshipPayload {
  primaryModel?: ChampionshipModelKey;
  backtestSummary: {
    primary_2023_2025: {
      wdc: ChampionshipMetricRow[];
      wcc: ChampionshipMetricRow[];
    };
    stress_2026: {
      wdc: ChampionshipMetricRow[];
      wcc: ChampionshipMetricRow[];
    };
  };
  executiveSummary: ChampionshipExecutiveSummary;
  checkpointCurves: Record<
    string,
    {
      wdc: ChampionshipCheckpointCurvePoint[];
      wcc: ChampionshipCheckpointCurvePoint[];
    }
  >;
  seasons: Record<string, ChampionshipSeasonPayload>;
  postTesting?: PostTestingPayload;
}

export interface F1DatasetMeta {
  totalRows: number;
  totalWeekends: number;
  years: number[];
  circuits: string[];
  evaluationProtocol?: string;
  primaryEvalYears?: number[];
  stressTestYears?: number[];
  cornerRegimeMode?: CornerRegimeMode;
  probEngine?: string;
  recommendedModels?: Record<TargetMode, ModelKey>;
}

export interface WeightMatrixRow {
  feature: string;
  [circuit: string]: string | number | null;
}

export interface PooledCoefRow {
  feature: string;
  coef: number | null;
}

export interface OrderEffectBin {
  stage: string;
  roundMin: number;
  roundMax: number;
  nWeekends: number;
  spearmanRho: number | null;
  meanPosError: number | null;
}

export interface OrderEffectRoundPoint {
  roundNum: number;
  nWeekends: number;
  spearmanRho: number | null;
  meanPosError: number | null;
}

export interface OrderEffectModelCurve {
  model: OrderEffectModelKey;
  label: string;
  bins: OrderEffectBin[];
  roundByRound: OrderEffectRoundPoint[];
  rTrend: number | null;
  pValue: number | null;
  earlyRho: number | null;
  lateRho: number | null;
  deltaLateMinusEarly: number | null;
  overallRho: number | null;
  overallMpe: number | null;
}

export interface OrderEffectSummary {
  target: TargetMode;
  years: number[];
  models: OrderEffectModelCurve[];
}

export interface SeatSwapRow {
  year: number;
  roundNum: number;
  calendarRound: number;
  circuitKey: string;
  eventName: string;
  driver: string;
  team: string;
  qualiConstructorRollingForm: number | null;
  qualiDriverWithinConstructorOffset: number | null;
  qualiHierarchicalPriorFeature: number | null;
  qualiHierarchicalPriorPred: number | null;
  qualiHierarchicalPriorPredRank: number | null;
  qualiPooledHierarchicalPred: number | null;
  qualiPooledHierarchicalPredRank: number | null;
  actualQualiPos: number | null;
  raceConstructorRollingForm: number | null;
  raceDriverWithinConstructorOffset: number | null;
  raceHierarchicalPriorFeature: number | null;
  raceHierarchicalPriorPred: number | null;
  raceHierarchicalPriorPredRank: number | null;
  racePooledHierarchicalPred: number | null;
  racePooledHierarchicalPredRank: number | null;
  racePostQualiHierarchicalPred: number | null;
  racePostQualiHierarchicalPredRank: number | null;
  actualRacePos: number | null;
}

export interface SeatSwapSummary {
  driver: string;
  year: number;
  switchRound: number;
  fromTeam: string;
  toTeam: string;
  rows: SeatSwapRow[];
}

export interface F1DatasetPayload {
  meta: F1DatasetMeta;
  circuits: Record<string, CircuitData>;
  weekends: WeekendData[];
  backtest: {
    qualiSummary: ModelMetricRow[];
    raceSummary: ModelMetricRow[];
    racePostQualiSummary: ModelMetricRow[];
    qualiPerWeekend: PerWeekendMetricRow[];
    racePerWeekend: PerWeekendMetricRow[];
    racePostQualiPerWeekend: PerWeekendMetricRow[];
  };
  causalValidation: CausalValidationPayload;
  championship: ChampionshipPayload;
  orderEffect?: {
    quali: OrderEffectSummary;
    race: OrderEffectSummary;
    race_post_quali: OrderEffectSummary;
  };
  seatSwapCheck?: SeatSwapSummary;
  weights: {
    withinTrackQualiRidge: WeightMatrixRow[];
    withinTrackQualiElasticNet: WeightMatrixRow[];
    withinTrackRaceRidge: WeightMatrixRow[];
    withinTrackRacePostQualiRidge: WeightMatrixRow[];
    pooledQualiRidge: PooledCoefRow[];
    pooledQualiElasticNet: PooledCoefRow[];
    pooledRaceRidge: PooledCoefRow[];
    pooledRacePostQualiRidge: PooledCoefRow[];
    pooledEffectiveByCircuit: Record<string, Record<string, number | null>>;
  };
}

export const MODEL_LABELS: Record<ModelKey, string> = {
  random_shuffle: 'Random Guess (Shuffle)',
  team_prior_baseline: 'Historical Team Prior',
  hierarchical_prior_baseline: 'Online Nested Prior',
  attrition_pure_history: 'Attrition Pure History (a.tw)',
  attrition_covariate: 'Hierarchical Attrition + Covariates',
  fp_pace_baseline: 'Raw Practice Pace Sort',
  quali_grid_baseline: 'Qualifying Grid Order',
  global_pace_ridge: 'Global Ridge (Pace Only)',
  global_all_ridge: 'Global Ridge (All Features)',
  pooled_interaction_elasticnet: 'Pooled Interaction ElasticNet',
  pooled_hierarchical_elasticnet: 'Pooled Hierarchical EN',
  pooled_interaction_ridge: 'Pooled Interaction Ridge',
  within_track_elasticnet: 'Circuit-Specific ElasticNet',
  within_track_ridge: 'Circuit-Specific Ridge',
  global_gbr: 'Gradient Boosted Trees',
  bayesian_quali_gamm: 'Bayesian Quali GAMM (Student-t + Horseshoe)',
  horseshoe_spline_attrition: 'Horseshoe-Spline Attrition (Reverse-PL)',
  gpboost_mixed_effects: 'GPBoost Mixed-Effects GBDT',
  dynamic_rpl_linear_s1: 'Dynamic Reverse-PL (Linear S1)',
  dynamic_rpl_gpboost_s1: 'Dynamic Reverse-PL (GPBoost S1)',
  dynamic_rpl_pure: 'Dynamic Reverse-PL (Pure State-Space)',
  dual_gpboost_gamm: 'Dual GPBoost-SHAP → Bayesian GAMM/Attrition',
};

export const MODEL_SHORT_LABELS: Record<ModelKey, string> = {
  random_shuffle: 'Random',
  team_prior_baseline: 'Team Prior',
  hierarchical_prior_baseline: 'Online Prior',
  attrition_pure_history: 'Attrition (a.tw)',
  attrition_covariate: 'Attrition + Cov',
  fp_pace_baseline: 'FP Pace Sort',
  quali_grid_baseline: 'Grid Order',
  global_pace_ridge: 'Global Pace',
  global_all_ridge: 'Global All',
  pooled_interaction_elasticnet: 'Pooled EN',
  pooled_hierarchical_elasticnet: 'Pooled Hier EN',
  pooled_interaction_ridge: 'Pooled Ridge',
  within_track_elasticnet: 'CS ElasticNet',
  within_track_ridge: 'CS Ridge',
  global_gbr: 'GB Trees',
  bayesian_quali_gamm: 'Bayesian GAMM',
  horseshoe_spline_attrition: 'Horseshoe Attrition',
  gpboost_mixed_effects: 'GPBoost Mixed',
  dynamic_rpl_linear_s1: 'Dynamic RPL (Lin)',
  dynamic_rpl_gpboost_s1: 'Dynamic RPL (GPB)',
  dynamic_rpl_pure: 'Dynamic RPL (Pure)',
  dual_gpboost_gamm: 'Dual GPB → GAMM',
};

export const FEATURE_LABELS: Record<string, string> = {
  grid_position: 'Official Starting Grid',
  grid_penalty_delta: 'Grid Penalty Δ (pos)',
  pit_lane_start_flag: 'Pit Lane Start',
  quali_no_time_flag: 'Quali No-Time (Q1)',
  quali_position: 'Qualifying Classification (Q)',
  quali_time_delta: 'Qualifying Time Δ (s)',
  quali_pace_delta: 'FP Quali Pace Δ (s)',
  best_lap_delta: 'Best Lap Δ (s)',
  theoretical_best_delta: 'Theoretical Best Δ (s)',
  s1_delta: 'Sector 1 Δ (s)',
  s2_delta: 'Sector 2 Δ (s)',
  s3_delta: 'Sector 3 Δ (s)',
  slow_corner_delta: 'Slow Corner Δ (km/h)',
  medium_corner_delta: 'Medium Corner Δ (km/h)',
  fast_corner_delta: 'Fast Corner Δ (km/h)',
  speed_trap_delta: 'Speed Trap Δ (km/h)',
  top_speed_delta: 'Top Speed Δ (km/h)',
  full_throttle_pct_delta: 'Full Throttle Δ (%)',
  long_run_pace_delta: 'Long-Run Pace Δ (s)',
  tire_deg_slope_delta: 'Tire Deg Slope Δ (s/lap)',
  long_run_consistency_delta: 'Long-Run Consistency Δ',
  sprint_race_pos: 'Sprint Race Finish',
  sprint_quali_pos: 'Sprint Quali Pos',
  sprint_quali_pace_delta: 'Sprint Quali Pace Δ (s)',
  quali_constructor_rolling_form: 'Quali Constructor Rolling Form',
  quali_driver_within_constructor_offset: 'Quali Driver|Car Skill Offset',
  quali_hierarchical_prior_score: 'Quali Hierarchical Prior',
  race_constructor_rolling_form: 'Race Constructor Rolling Form',
  race_driver_within_constructor_offset: 'Race Driver|Car Skill Offset',
  race_hierarchical_prior_score: 'Race Hierarchical Prior',
  straight_fraction: 'Straight Distance Share',
};

export const TELEMETRY_THEATRE_TRACKS = new Set([
  'bahrain',
  'monaco',
  'austria',
  'silverstone',
  'monza',
  'austin',
  'baku',
  'catalunya',
  'hungaroring',
  'imola',
  'interlagos',
  'jeddah',
  'kuala_lumpur',
  'las_vegas',
  'lusail',
  'madring',
  'melbourne',
  'mexico_city',
  'miami',
  'montreal',
  'paul_ricard',
  'shanghai',
  'singapore',
  'spa_francorchamps',
  'suzuka',
  'yas_marina_circuit',
  'zandvoort',
]);

export function formatCircuitLabel(
  circuitKey: string,
  circuits?: Record<string, CircuitData>
): string {
  const short = circuits?.[circuitKey]?.shortName;
  if (short) return short;
  return circuitKey
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export function getTeamColor(team: string): string {
  const t = (team || '').toLowerCase();
  if (t.includes('red bull')) return '#3671C6';
  if (t.includes('ferrari')) return '#E8002D';
  if (t.includes('mercedes')) return '#27F4D2';
  if (t.includes('mclaren')) return '#FF8000';
  if (t.includes('aston')) return '#229971';
  if (t.includes('alpine')) return '#0093CC';
  if (t.includes('williams')) return '#64C4FF';
  if (t.includes('haas')) return '#B6BABD';
  if (t.includes('audi')) return '#F50537';
  if (t.includes('cadillac')) return '#C4A747';
  if (t.includes('alfa') || t.includes('sauber') || t.includes('kick')) return '#52E252';
  if (t.includes('alphatauri') || t.includes('racing bulls') || t.includes('vcarb') || t.includes('rb')) {
    return '#6692FF';
  }
  return '#86868B';
}

export function fmtDeltaSeconds(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return `${v >= 0 ? '+' : ''}${v.toFixed(3)}s`;
}

export function fmtDeltaSpeed(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return `${v >= 0 ? '+' : ''}${v.toFixed(1)} km/h`;
}

export function computeSpearmanRankMetrics(
  pairs: Array<{ predScore: number; actualPos: number }>
): {
  spearmanRho: number | null;
  meanPosError: number | null;
  top3HitRate: number | null;
  p1Hit: boolean | null;
} {
  if (pairs.length < 3) {
    return { spearmanRho: null, meanPosError: null, top3HitRate: null, p1Hit: null };
  }
  const n = pairs.length;
  const byPred = [...pairs]
    .map((p, idx) => ({ ...p, idx }))
    .sort((a, b) => a.predScore - b.predScore);
  const byActual = [...pairs]
    .map((p, idx) => ({ ...p, idx }))
    .sort((a, b) => a.actualPos - b.actualPos);

  const predRank = new Array<number>(n);
  const trueRank = new Array<number>(n);
  byPred.forEach((item, r) => {
    predRank[item.idx] = r + 1;
  });
  byActual.forEach((item, r) => {
    trueRank[item.idx] = r + 1;
  });

  let sumSq = 0;
  let sumAbs = 0;
  for (let i = 0; i < n; i++) {
    const d = predRank[i] - trueRank[i];
    sumSq += d * d;
    sumAbs += Math.abs(d);
  }
  const rho = 1 - (6 * sumSq) / (n * (n * n - 1));
  const mpe = sumAbs / n;

  const predTop3 = new Set(byPred.slice(0, 3).map((x) => x.idx));
  const trueTop3 = new Set(byActual.slice(0, 3).map((x) => x.idx));
  let hits = 0;
  predTop3.forEach((id) => {
    if (trueTop3.has(id)) hits++;
  });

  return {
    spearmanRho: rho,
    meanPosError: mpe,
    top3HitRate: hits / 3,
    p1Hit: byPred[0].idx === byActual[0].idx,
  };
}
