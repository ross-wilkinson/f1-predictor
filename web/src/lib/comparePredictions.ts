import type { ChampionshipStandingsForecastRow } from '../types/f1';

export type CompareMode = 'wdc' | 'wcc';

export interface RosterEntry {
  key: string;
  label: string;
  sublabel?: string;
  team: string;
  lineageId: string;
  modelR0Rank: number;
  expectedFinalRank: number;
  expectedFinalPoints: number;
  rawActualFinalRank: number;
  actualFinalPoints: number;
}

export interface ParsedPredictionLine {
  lineNumber: number;
  raw: string;
  cleaned: string;
  status: 'matched' | 'duplicate' | 'unmatched';
  entry?: RosterEntry;
  matchKind?: 'exact' | 'alias' | 'fuzzy';
  duplicateOfLine?: number;
}

export interface ParsedPredictionsResult {
  lines: ParsedPredictionLine[];
  matchedEntries: RosterEntry[];
  unmatchedLines: ParsedPredictionLine[];
  duplicateLines: ParsedPredictionLine[];
  totalRoster: number;
  missingEntries: RosterEntry[];
}

export interface ScoreSummary {
  posErrorSum: number;
  posMae: number;
  spearman: number | null;
  exactHits: number;
  top3Hits: number;
  top3Total: number;
  championPick: {
    key: string;
    label: string;
    team: string;
    actualRank: number;
    rawActualRank: number;
    actualPoints: number;
    isExact: boolean;
  };
}

export interface BreakdownRow {
  actualRank: number;
  rawActualRank: number;
  key: string;
  label: string;
  sublabel?: string;
  team: string;
  yourRank: number;
  modelRank: number;
  yourErr: number;
  modelErr: number;
  /** modelErr - yourErr: positive means You beat the model on this row. */
  edge: number;
  actualPoints: number;
}

export interface HeadToHeadResult {
  n: number;
  isCompleteGrid: boolean;
  you: ScoreSummary;
  model: ScoreSummary;
  /** model.posErrorSum - you.posErrorSum: positive means You beat the model. */
  sumErrMargin: number;
  rows: BreakdownRow[];
}

const DRIVER_ALIASES: Record<string, string[]> = {
  ALB: ['albon', 'alex albon', 'alexander albon'],
  ALO: ['alonso', 'fernando alonso', 'nando'],
  ANT: ['antonelli', 'kimi antonelli', 'andrea kimi antonelli', 'kimi'],
  BEA: ['bearman', 'ollie bearman', 'oliver bearman'],
  BOR: ['bortoleto', 'gabriel bortoleto', 'gabi bortoleto'],
  BOT: ['bottas', 'valtteri bottas'],
  CAM: ['camara', 'rafael camara'],
  COL: ['colapinto', 'franco colapinto'],
  DEV: ['de vries', 'devries', 'nyck de vries'],
  DOO: ['doohan', 'jack doohan'],
  GAS: ['gasly', 'pierre gasly'],
  HAD: ['hadjar', 'isack hadjar', 'isaac hadjar'],
  HAM: ['hamilton', 'lewis hamilton'],
  HIR: ['hirakawa', 'ryo hirakawa'],
  HUL: ['hulkenberg', 'nico hulkenberg', 'hulk'],
  LAW: ['lawson', 'liam lawson'],
  LEC: ['leclerc', 'charles leclerc'],
  LIN: ['lindblad', 'arvid lindblad'],
  MAG: ['magnussen', 'kevin magnussen', 'kmag', 'k mag'],
  NOR: ['norris', 'lando norris'],
  OCO: ['ocon', 'esteban ocon'],
  PER: ['perez', 'sergio perez', 'checo', 'checo perez'],
  PIA: ['piastri', 'oscar piastri'],
  RIC: ['ricciardo', 'daniel ricciardo', 'danny ric'],
  RUS: ['russell', 'george russell'],
  SAI: ['sainz', 'carlos sainz', 'carlos sainz jr'],
  SAR: ['sargeant', 'logan sargeant'],
  STR: ['stroll', 'lance stroll'],
  TSU: ['tsunoda', 'yuki tsunoda'],
  VER: ['verstappen', 'max verstappen'],
  ZHO: ['zhou', 'guanyu zhou', 'zhou guanyu'],
};

const LINEAGE_ALIASES: Record<string, string[]> = {
  red_bull: [
    'red bull racing',
    'red bull',
    'redbull',
    'rbr',
    'oracle red bull racing',
    'oracle red bull',
    'red bull f1',
  ],
  mclaren: ['mclaren', 'mclaren f1', 'mclaren f1 team', 'mcl', 'maclaren'],
  ferrari: ['ferrari', 'scuderia ferrari', 'fer', 'sf'],
  mercedes: [
    'mercedes',
    'merc',
    'mercedes amg',
    'mercedes amg petronas',
    'mercedes f1',
    'mer',
  ],
  aston_silverstone: [
    'aston martin',
    'aston',
    'aston martin aramco',
    'aston martin f1',
    'amr',
  ],
  alpine_enstone: ['alpine', 'bwt alpine', 'alpine f1', 'alp', 'renault'],
  williams: ['williams', 'williams racing', 'williams f1', 'wil'],
  haas: ['haas f1 team', 'haas', 'haas f1', 'moneygram haas', 'moneygram haas f1 team'],
  rb_faenza: [
    'racing bulls',
    'rb',
    'vcarb',
    'visa cash app rb',
    'visa cash app racing bulls',
    'alphatauri',
    'alpha tauri',
    'scuderia alphatauri',
    'rb faenza',
    'toro rosso',
  ],
  sauber_hinwil: [
    'audi',
    'audi f1',
    'audi f1 team',
    'kick sauber',
    'sauber',
    'alfa romeo',
    'alfa',
    'stake',
    'stake f1',
    'stake f1 team kick sauber',
    'sauber hinwil',
  ],
  cadillac_2026: [
    'cadillac',
    'cadillac f1',
    'cadillac f1 team',
    'caddy',
    'andretti',
    'cadillac 2026',
  ],
};

function normalizeToken(input: string): string {
  return input
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/[&.,/_\-'’`]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function stripLinePrefix(raw: string): string {
  let s = raw.trim();
  // Remove leading bullets / rank numbers like "1.", "1)", "#1", "P1", "P1:", "1 -"
  s = s.replace(/^[•*\-–—]+\s*/, '');
  s = s.replace(/^(?:#\s*|p\s*)?\d{1,2}\s*[.):\-–—]\s*/i, '');
  s = s.replace(/^p\d{1,2}\s+/i, '');
  // Remove trailing punctuation like commas or semicolons
  s = s.replace(/[,;]+$/, '').trim();
  return s;
}

function stripTrailingParen(s: string): string {
  return s.replace(/\s*\([^)]*\)\s*$/, '').trim();
}

function stripTrailingTeamSuffix(s: string): string {
  // Handle pasted "VER - Red Bull" or "Verstappen | Red Bull"
  const parts = s.split(/\s+(?:[-–—|]|at)\s+/);
  return parts.length > 1 ? parts[0].trim() : s;
}

function levenshtein(a: string, b: string): number {
  const m = a.length;
  const n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;
  const prev = new Array<number>(n + 1);
  const curr = new Array<number>(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;
  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    const ca = a.charCodeAt(i - 1);
    for (let j = 1; j <= n; j++) {
      const cost = ca === b.charCodeAt(j - 1) ? 0 : 1;
      curr[j] = Math.min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost);
    }
    for (let j = 0; j <= n; j++) prev[j] = curr[j];
  }
  return prev[n];
}

export function buildRosterFromR0(
  r0Rows: ChampionshipStandingsForecastRow[],
  mode: CompareMode
): RosterEntry[] {
  const sorted = [...r0Rows].sort(
    (a, b) =>
      a.expectedFinalRank - b.expectedFinalRank ||
      b.expectedFinalPoints - a.expectedFinalPoints ||
      a.actualFinalRank - b.actualFinalRank
  );
  return sorted.map((row, idx) => {
    const key = mode === 'wdc' ? (row.driver ?? row.lineageId) : row.lineageId;
    return {
      key,
      label: mode === 'wdc' ? (row.driver ?? row.team) : row.team,
      sublabel: mode === 'wdc' ? row.team : undefined,
      team: row.team,
      lineageId: row.lineageId,
      modelR0Rank: idx + 1,
      expectedFinalRank: row.expectedFinalRank,
      expectedFinalPoints: row.expectedFinalPoints,
      rawActualFinalRank: row.actualFinalRank,
      actualFinalPoints: row.actualFinalPoints,
    };
  });
}

function buildLookupTables(roster: RosterEntry[], mode: CompareMode) {
  const exactMap = new Map<string, RosterEntry>();
  const aliasMap = new Map<string, RosterEntry>();
  const fuzzyCandidates: Array<{ token: string; entry: RosterEntry }> = [];

  const registerAlias = (rawAlias: string, entry: RosterEntry) => {
    const norm = normalizeToken(rawAlias);
    if (!norm) return;
    if (!aliasMap.has(norm)) aliasMap.set(norm, entry);
    if (norm.length >= 4) {
      fuzzyCandidates.push({ token: norm, entry });
    }
  };

  for (const entry of roster) {
    exactMap.set(normalizeToken(entry.key), entry);
    exactMap.set(normalizeToken(entry.label), entry);

    if (mode === 'wdc') {
      const code = entry.key.toUpperCase();
      const aliases = DRIVER_ALIASES[code] ?? [];
      for (const a of aliases) {
        registerAlias(a, entry);
      }
      registerAlias(entry.label, entry);
    } else {
      const strippedTeam = entry.team
        .replace(/\s+F1 Team$/i, '')
        .replace(/\s+Racing$/i, '')
        .replace(/^Kick\s+/i, '');
      registerAlias(entry.team, entry);
      registerAlias(strippedTeam, entry);
      registerAlias(entry.lineageId, entry);
      const aliases = LINEAGE_ALIASES[entry.lineageId] ?? [];
      for (const a of aliases) {
        registerAlias(a, entry);
      }
    }
  }

  return { exactMap, aliasMap, fuzzyCandidates };
}

function matchSingleToken(
  token: string,
  tables: ReturnType<typeof buildLookupTables>
): { entry: RosterEntry; kind: 'exact' | 'alias' | 'fuzzy' } | null {
  const norm = normalizeToken(token);
  if (!norm) return null;

  const exact = tables.exactMap.get(norm);
  if (exact) return { entry: exact, kind: 'exact' };

  const alias = tables.aliasMap.get(norm);
  if (alias) return { entry: alias, kind: 'alias' };

  // Also try compact form without spaces (e.g. "redbull", "alphatauri", "devries")
  const compact = norm.replace(/\s+/g, '');
  if (compact !== norm) {
    for (const [k, entry] of tables.aliasMap.entries()) {
      if (k.replace(/\s+/g, '') === compact) {
        return { entry, kind: 'alias' };
      }
    }
  }

  // Safe fuzzy match only for length >= 4 to prevent 3-letter code collisions
  if (norm.length >= 4) {
    const maxDist = norm.length >= 7 ? 2 : 1;
    let bestDist = Infinity;
    let bestEntry: RosterEntry | null = null;
    let ambiguous = false;

    for (const cand of tables.fuzzyCandidates) {
      if (Math.abs(cand.token.length - norm.length) > maxDist) continue;
      const d = levenshtein(norm, cand.token);
      if (d > maxDist) continue;
      if (d < bestDist) {
        bestDist = d;
        bestEntry = cand.entry;
        ambiguous = false;
      } else if (d === bestDist && bestEntry && cand.entry.key !== bestEntry.key) {
        ambiguous = true;
      }
    }

    if (bestEntry && !ambiguous) {
      return { entry: bestEntry, kind: 'fuzzy' };
    }
  }

  return null;
}

export function parsePredictionLines(
  rawText: string,
  roster: RosterEntry[],
  mode: CompareMode
): ParsedPredictionsResult {
  const tables = buildLookupTables(roster, mode);
  const rawLines = rawText.split(/\r?\n/);
  const lines: ParsedPredictionLine[] = [];
  const seenKeyToLine = new Map<string, number>();
  const matchedEntries: RosterEntry[] = [];
  const unmatchedLines: ParsedPredictionLine[] = [];
  const duplicateLines: ParsedPredictionLine[] = [];

  rawLines.forEach((rawLine, idx) => {
    const trimmed = rawLine.trim();
    if (!trimmed) return;

    const lineNumber = idx + 1;
    const cleaned = stripLinePrefix(trimmed);
    const attemptCandidates = [
      cleaned,
      stripTrailingParen(cleaned),
      stripTrailingTeamSuffix(cleaned),
      stripTrailingTeamSuffix(stripTrailingParen(cleaned)),
    ];

    let match: { entry: RosterEntry; kind: 'exact' | 'alias' | 'fuzzy' } | null = null;
    for (const cand of attemptCandidates) {
      if (!cand) continue;
      match = matchSingleToken(cand, tables);
      if (match) break;
    }

    if (!match) {
      const parsed: ParsedPredictionLine = {
        lineNumber,
        raw: trimmed,
        cleaned,
        status: 'unmatched',
      };
      lines.push(parsed);
      unmatchedLines.push(parsed);
      return;
    }

    const firstLine = seenKeyToLine.get(match.entry.key);
    if (firstLine !== undefined) {
      const parsed: ParsedPredictionLine = {
        lineNumber,
        raw: trimmed,
        cleaned,
        status: 'duplicate',
        entry: match.entry,
        matchKind: match.kind,
        duplicateOfLine: firstLine,
      };
      lines.push(parsed);
      duplicateLines.push(parsed);
      return;
    }

    seenKeyToLine.set(match.entry.key, lineNumber);
    matchedEntries.push(match.entry);
    lines.push({
      lineNumber,
      raw: trimmed,
      cleaned,
      status: 'matched',
      entry: match.entry,
      matchKind: match.kind,
    });
  });

  const missingEntries = roster.filter((entry) => !seenKeyToLine.has(entry.key));

  return {
    lines,
    matchedEntries,
    unmatchedLines,
    duplicateLines,
    totalRoster: roster.length,
    missingEntries,
  };
}

function computeSummaryForRanks(
  items: Array<{
    entry: RosterEntry;
    predRank: number;
    actualRank: number;
  }>
): ScoreSummary {
  const n = items.length;
  const top3Total = Math.min(3, n);

  let posErrorSum = 0;
  let sumSq = 0;
  let exactHits = 0;
  let top3Hits = 0;
  let champItem = items[0];

  for (const item of items) {
    const diff = item.predRank - item.actualRank;
    posErrorSum += Math.abs(diff);
    sumSq += diff * diff;
    if (item.predRank === item.actualRank) exactHits++;
    if (item.predRank <= top3Total && item.actualRank <= top3Total) top3Hits++;
    if (item.predRank === 1) champItem = item;
  }

  const posMae = n > 0 ? posErrorSum / n : 0;
  const spearman = n >= 3 ? 1 - (6 * sumSq) / (n * (n * n - 1)) : null;

  return {
    posErrorSum,
    posMae,
    spearman,
    exactHits,
    top3Hits,
    top3Total,
    championPick: {
      key: champItem.entry.key,
      label: champItem.entry.label,
      team: champItem.entry.team,
      actualRank: champItem.actualRank,
      rawActualRank: champItem.entry.rawActualFinalRank,
      actualPoints: champItem.entry.actualFinalPoints,
      isExact: champItem.actualRank === 1,
    },
  };
}

/**
 * Strictly apples-to-apples scoring over matched R0 entities (re-ranked 1..N
 * on actual finish and model R0 projection so mid-season substitutes never
 * distort head-to-head rank comparisons).
 */
export function scoreHeadToHead(
  matchedEntries: RosterEntry[],
  totalRoster?: number
): HeadToHeadResult | null {
  const n = matchedEntries.length;
  if (n === 0) return null;

  const actualSorted = [...matchedEntries].sort(
    (a, b) =>
      a.rawActualFinalRank - b.rawActualFinalRank ||
      b.actualFinalPoints - a.actualFinalPoints ||
      a.key.localeCompare(b.key)
  );
  const modelSorted = [...matchedEntries].sort(
    (a, b) =>
      a.expectedFinalRank - b.expectedFinalRank ||
      b.expectedFinalPoints - a.expectedFinalPoints ||
      a.rawActualFinalRank - b.rawActualFinalRank
  );

  const actualRankByKey = new Map<string, number>();
  const modelRankByKey = new Map<string, number>();
  const yourRankByKey = new Map<string, number>();

  actualSorted.forEach((entry, idx) => actualRankByKey.set(entry.key, idx + 1));
  modelSorted.forEach((entry, idx) => modelRankByKey.set(entry.key, idx + 1));
  matchedEntries.forEach((entry, idx) => yourRankByKey.set(entry.key, idx + 1));

  const yourItems = matchedEntries.map((entry) => ({
    entry,
    predRank: yourRankByKey.get(entry.key)!,
    actualRank: actualRankByKey.get(entry.key)!,
  }));
  const modelItems = matchedEntries.map((entry) => ({
    entry,
    predRank: modelRankByKey.get(entry.key)!,
    actualRank: actualRankByKey.get(entry.key)!,
  }));

  const you = computeSummaryForRanks(yourItems);
  const model = computeSummaryForRanks(modelItems);

  const rows: BreakdownRow[] = actualSorted.map((entry, idx) => {
    const actualRank = idx + 1;
    const yourRank = yourRankByKey.get(entry.key)!;
    const modelRank = modelRankByKey.get(entry.key)!;
    const yourErr = Math.abs(yourRank - actualRank);
    const modelErr = Math.abs(modelRank - actualRank);
    return {
      actualRank,
      rawActualRank: entry.rawActualFinalRank,
      key: entry.key,
      label: entry.label,
      sublabel: entry.sublabel,
      team: entry.team,
      yourRank,
      modelRank,
      yourErr,
      modelErr,
      edge: modelErr - yourErr,
      actualPoints: entry.actualFinalPoints,
    };
  });

  return {
    n,
    isCompleteGrid: totalRoster !== undefined ? n === totalRoster : false,
    you,
    model,
    sumErrMargin: model.posErrorSum - you.posErrorSum,
    rows,
  };
}

export interface SeasonPreset {
  id: 'list_a' | 'list_b';
  label: string;
  shortNote: string;
  testingMode: 'pre' | 'post';
  wcc: string[];
  wdc: string[];
}

export const ROSS_2026_PRESETS: SeasonPreset[] = [
  {
    id: 'list_a',
    label: 'Ross (Pre-Testing)',
    shortNote: 'McLaren P1 / PIA P1',
    testingMode: 'pre',
    wcc: [
      'McLaren',
      'Mercedes',
      'Ferrari',
      'Red Bull',
      'Williams',
      'Aston Martin',
      'Racing Bulls',
      'Alpine',
      'Haas',
      'Cadillac',
      'Audi',
    ],
    wdc: [
      'PIA',
      'NOR',
      'RUS',
      'ANT',
      'LEC',
      'HAM',
      'VER',
      'HAD',
      'SAI',
      'ALB',
      'ALO',
      'STR',
      'LAW',
      'LIN',
      'GAS',
      'COL',
      'BEA',
      'OCO',
      'BOT',
      'PER',
      'HUL',
      'BOR',
    ],
  },
  {
    id: 'list_b',
    label: 'Ross (Post-Testing)',
    shortNote: 'Mercedes P1 / RUS P1',
    testingMode: 'post',
    wcc: [
      'Mercedes',
      'Ferrari',
      'Red Bull',
      'McLaren',
      'Haas',
      'Williams',
      'Racing Bulls',
      'Audi',
      'Alpine',
      'Aston Martin',
      'Cadillac',
    ],
    wdc: [
      'RUS',
      'VER',
      'LEC',
      'PIA',
      'ANT',
      'NOR',
      'HAM',
      'HAD',
      'SAI',
      'ALB',
      'LAW',
      'LIN',
      'BEA',
      'OCO',
      'HUL',
      'BOR',
      'GAS',
      'COL',
      'ALO',
      'STR',
      'BOT',
      'PER',
    ],
  },
];

export function formatModelOrderText(roster: RosterEntry[], mode: CompareMode): string {
  return roster.map((entry) => (mode === 'wdc' ? entry.key : entry.team)).join('\n');
}

export function getShortConstructorLabel(team: string): string {
  return team
    .replace(/\s+F1 Team$/i, '')
    .replace(/\s+Racing$/i, '')
    .replace(/^Kick\s+/i, '');
}
