import { useMemo, useRef, useState, type ChangeEvent } from 'react';
import {
  ArrowRight,
  CheckCircle2,
  ClipboardList,
  RotateCcw,
  Sparkles,
  Swords,
  Trophy,
  Upload,
} from 'lucide-react';
import { Link } from 'react-router-dom';
import { f1Data } from '../data/loadData';
import {
  ROSS_2026_PRESETS,
  buildRosterFromR0,
  formatModelOrderText,
  getShortConstructorLabel,
  parsePredictionLines,
  scoreHeadToHead,
  type CompareMode,
} from '../lib/comparePredictions';
import { getTeamColor } from '../types/f1';

type TestingMode = 'pre' | 'post';

/**
 * Normalizes uploaded CSV/TXT prediction files into one entry per line so
 * simple rank,team CSVs (e.g. `1,Mercedes` or with a `rank,team` header) work
 * seamlessly alongside plain newline-delimited lists.
 */
function normalizeUploadedPredictions(raw: string): string {
  const rows = raw.replace(/^\uFEFF/, '').split(/\r?\n/);
  const cleaned: string[] = [];

  for (let i = 0; i < rows.length; i += 1) {
    const line = rows[i].trim();
    if (!line) continue;

    if (line.includes(',')) {
      const cols = line
        .split(',')
        .map((c) => c.trim().replace(/^["']|["']$/g, ''));
      const first = cols[0] ?? '';
      const second = cols[1] ?? '';

      // Skip typical CSV header row on line 1
      if (
        i === 0 &&
        /^(rank|pos|position|pick|order|#)$/i.test(first) &&
        second.length > 0
      ) {
        continue;
      }

      if (/^(?:#|p)?\d{1,2}$/i.test(first) && second.length > 0) {
        cleaned.push(second);
        continue;
      }

      if (first.length > 0) {
        cleaned.push(first);
        continue;
      }
    }

    cleaned.push(line);
  }

  return cleaned.join('\n');
}

export function BeatTheModelPage() {
  const seasonsMap = f1Data.championship.seasons;
  const availableYears = useMemo(
    () =>
      Object.entries(seasonsMap)
        .filter(([, season]) => season.checkpoints?.some((cp) => cp.round === 0))
        .map(([yr]) => Number(yr))
        .sort((a, b) => a - b),
    [seasonsMap]
  );

  const latestYear = availableYears.length > 0 ? Math.max(...availableYears) : 2026;

  const [selectedYear, setSelectedYear] = useState<number>(latestYear);
  const [mode, setMode] = useState<CompareMode>('wdc');
  const [testingMode, setTestingMode] = useState<TestingMode>('pre');
  const [draftByKey, setDraftByKey] = useState<Record<string, string>>({});
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const season = seasonsMap[String(selectedYear)] ?? seasonsMap[String(availableYears[0])];
  const hasPostTestingCheckpoints = Boolean(
    season?.postTestingCheckpoints?.some((cp) => cp.round === 0)
  );
  const isPostTestingActive = testingMode === 'post' && hasPostTestingCheckpoints;
  const activeCheckpoints = isPostTestingActive
    ? season.postTestingCheckpoints!
    : season.checkpoints;
  const r0Badge = isPostTestingActive ? 'R0+' : 'R0';

  const r0Checkpoint = useMemo(
    () => activeCheckpoints.find((c) => c.round === 0) ?? activeCheckpoints[0],
    [activeCheckpoints]
  );

  const compareKey = `${selectedYear}:${mode}`;
  const draft = draftByKey[compareKey] ?? '';
  const setDraft = (next: string) => {
    setDraftByKey((prev) => ({ ...prev, [compareKey]: next }));
    setUploadNotice(null);
  };

  const roster = useMemo(
    () => buildRosterFromR0(mode === 'wdc' ? r0Checkpoint.wdc : r0Checkpoint.wcc, mode),
    [r0Checkpoint, mode]
  );

  const parsed = useMemo(
    () => parsePredictionLines(draft, roster, mode),
    [draft, roster, mode]
  );

  const fuzzyMatches = useMemo(
    () => parsed.lines.filter((l) => l.status === 'matched' && l.matchKind === 'fuzzy'),
    [parsed.lines]
  );

  const result = useMemo(
    () => scoreHeadToHead(parsed.matchedEntries, roster.length),
    [parsed.matchedEntries, roster.length]
  );

  const isComplete =
    parsed.matchedEntries.length === roster.length &&
    parsed.unmatchedLines.length === 0 &&
    parsed.duplicateLines.length === 0;
  const hasIssues =
    parsed.unmatchedLines.length > 0 || parsed.duplicateLines.length > 0;

  const modelChampion = useMemo(
    () => roster.find((e) => e.modelR0Rank === 1) ?? roster[0],
    [roster]
  );

  const handleLoadPreset = (presetId: 'list_a' | 'list_b') => {
    const preset = ROSS_2026_PRESETS.find((p) => p.id === presetId);
    if (!preset) return;
    setTestingMode(preset.testingMode);
    setDraft((mode === 'wdc' ? preset.wdc : preset.wcc).join('\n'));
  };

  const handleFillModelOrder = () => {
    const text = formatModelOrderText(roster, mode);
    setDraft(text);
    try {
      if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
        void navigator.clipboard.writeText(text).catch(() => {});
      }
    } catch {
      // Clipboard optional in non-HTTPS / jsdom environments
    }
  };

  const handleFileUpload = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const content = typeof reader.result === 'string' ? reader.result : '';
      const normalized = normalizeUploadedPredictions(content);
      setDraftByKey((prev) => ({ ...prev, [compareKey]: normalized }));
      setUploadNotice(`Loaded ${file.name}`);
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const formatEntityDisplay = (label: string) =>
    mode === 'wdc' ? label : getShortConstructorLabel(label);

  const verdictState = !result
    ? null
    : result.sumErrMargin > 0
      ? 'you'
      : result.sumErrMargin < 0
        ? 'model'
        : 'tie';

  const activePresetId =
    selectedYear === 2026
      ? ROSS_2026_PRESETS.find(
          (p) =>
            p.testingMode === (isPostTestingActive ? 'post' : 'pre') &&
            (mode === 'wdc' ? p.wdc : p.wcc).join('\n').trim() === draft.trim()
        )?.id ?? null
      : null;

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6">
      {/* Editorial Hero Header */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="space-y-1.5">
            <p className="text-[11px] font-bold tracking-[0.14em] text-accent uppercase">
              Head-to-Head Challenge
            </p>
            <h1 className="text-[28px] leading-[1.12] font-bold tracking-[-0.025em] text-ink-primary sm:text-[36px]">
              Can You Beat the Model?
            </h1>
            <p className="editorial-measure text-[15px] leading-relaxed text-ink-secondary">
              Rank the grid before the lights go out and see how your calls stack up against our
              Bayesian model and actual results.
            </p>
          </div>

          {/* Drivers (WDC) / Constructors (WCC) Segmented Toggle */}
          <div
            role="radiogroup"
            aria-label="Challenge mode"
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
                  setUploadNotice(null);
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

        {/* Clean Control Bar: Season Selector & Model Snapshot Toggle */}
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-hairline bg-surface px-4 py-3">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[11px] font-semibold tracking-wider text-ink-tertiary uppercase">
              Season
            </span>
            <div
              role="radiogroup"
              aria-label="Challenge season"
              className="inline-flex flex-wrap items-center gap-0.5 rounded-full border border-hairline bg-surface-subtle p-0.5"
            >
              {availableYears.map((yr) => {
                const active = selectedYear === yr;
                return (
                  <button
                    key={yr}
                    type="button"
                    role="radio"
                    aria-checked={active}
                    onClick={() => {
                      setSelectedYear(yr);
                      setUploadNotice(null);
                      const nextHasPost = Boolean(
                        seasonsMap[String(yr)]?.postTestingCheckpoints?.some((cp) => cp.round === 0)
                      );
                      if (!nextHasPost) setTestingMode('pre');
                    }}
                    className={`rounded-full px-3 py-1 text-[12px] font-semibold tabular-nums whitespace-nowrap transition-colors ${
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
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-[11px] font-semibold tracking-wider text-ink-tertiary uppercase">
                Compare vs.
              </span>
              <div
                role="radiogroup"
                aria-label="Compare vs. model snapshot"
                className="inline-flex items-center gap-0.5 rounded-full border border-hairline bg-surface-subtle p-0.5"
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
                      className={`rounded-full px-3 py-1 text-[12px] font-semibold whitespace-nowrap transition-colors ${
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
      </section>

      {/* Main Two-Column Challenge Workspace */}
      <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-12">
        {/* Left Column: Interactive Prediction Entry */}
        <section
          aria-label="Your prediction entry"
          className="min-w-0 space-y-4 rounded-2xl border border-hairline bg-surface p-5 lg:col-span-5"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <p className="text-[10.5px] font-bold tracking-[0.12em] text-ink-tertiary uppercase">
                Step 1 · Enter Bracket
              </p>
              <h2 className="text-[16px] font-bold tracking-tight text-ink-primary">
                Your {selectedYear} {mode.toUpperCase()} Order
              </h2>
            </div>
            <span
              aria-live="polite"
              className={`rounded-full px-2.5 py-0.5 text-[11px] font-bold tabular-nums ${
                isComplete
                  ? 'bg-regime-fast-bg text-regime-fast'
                  : parsed.matchedEntries.length > 0 && !hasIssues
                    ? 'bg-accent/12 text-accent'
                    : hasIssues
                      ? 'bg-regime-medium-bg text-regime-medium'
                      : 'bg-surface-subtle text-ink-tertiary'
              }`}
            >
              {parsed.matchedEntries.length}/{parsed.totalRoster} matched
            </span>
          </div>

          {/* Presets & Helper Controls */}
          <div className="flex flex-wrap items-center gap-1.5">
            {selectedYear === 2026 &&
              ROSS_2026_PRESETS.map((preset) => {
                const isSelectedPreset = activePresetId === preset.id;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    title={preset.shortNote}
                    onClick={() => handleLoadPreset(preset.id)}
                    className={`rounded-full border px-2.5 py-1 text-[11.5px] font-semibold transition-colors ${
                      isSelectedPreset
                        ? 'border-accent bg-accent/12 text-accent'
                        : preset.id === 'list_b'
                          ? 'border-accent/35 bg-accent/6 text-accent hover:bg-accent/12'
                          : 'border-hairline bg-surface-subtle text-ink-primary hover:border-accent'
                    }`}
                  >
                    {preset.label}
                  </button>
                );
              })}

            <button
              type="button"
              onClick={handleFillModelOrder}
              className="inline-flex items-center gap-1 rounded-full border border-hairline bg-surface-subtle px-2.5 py-1 text-[11.5px] font-semibold text-ink-secondary transition-colors hover:border-accent hover:text-ink-primary"
            >
              <ClipboardList size={12} aria-hidden="true" />
              Copy Model {r0Badge} Order
            </button>

            <label className="inline-flex cursor-pointer items-center gap-1 rounded-full border border-hairline bg-surface-subtle px-2.5 py-1 text-[11.5px] font-semibold text-ink-secondary transition-colors hover:border-accent hover:text-ink-primary focus-within:ring-2 focus-within:ring-accent/30">
              <Upload size={12} aria-hidden="true" />
              Upload CSV/TXT
              <input
                ref={fileInputRef}
                type="file"
                accept=".csv,.txt,text/csv,text/plain"
                onChange={handleFileUpload}
                className="sr-only"
              />
            </label>

            {draft.trim().length > 0 && (
              <button
                type="button"
                onClick={() => setDraft('')}
                className="inline-flex items-center gap-1 rounded-full border border-hairline bg-surface px-2.5 py-1 text-[11.5px] font-semibold text-ink-tertiary transition-colors hover:border-ink-tertiary hover:text-ink-primary"
              >
                <RotateCcw size={11} aria-hidden="true" />
                Clear
              </button>
            )}
          </div>

          {uploadNotice && (
            <p className="inline-flex items-center gap-1.5 text-[11.5px] font-semibold text-regime-fast">
              <CheckCircle2 size={13} aria-hidden="true" />
              {uploadNotice}
            </p>
          )}

          {/* Monospace Paste / Edit Textarea */}
          <div className="space-y-1.5">
            <label htmlFor="beat-predictions-input" className="sr-only">
              Your {selectedYear} {mode.toUpperCase()} prediction order, one entry per line
            </label>
            <textarea
              id="beat-predictions-input"
              aria-label="Your prediction order, one name per line"
              rows={mode === 'wcc' ? 12 : 22}
              spellCheck={false}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              placeholder={
                mode === 'wdc'
                  ? roster
                      .slice(0, 5)
                      .map((r) => r.key)
                      .concat(['... (codes or last names, e.g. verstappen, VER)'])
                      .join('\n')
                  : roster
                      .slice(0, 5)
                      .map((r) => r.team)
                      .concat(['... (e.g. red bull, rb, audi, aston, cadillac)'])
                      .join('\n')
              }
              className="max-h-[540px] w-full resize-y rounded-xl border border-hairline bg-surface-subtle/60 px-3.5 py-2.5 font-mono text-[12.5px] leading-[1.6] text-ink-primary placeholder:text-ink-tertiary/75 focus:border-accent focus:outline-none focus:ring-2 focus:ring-accent/20"
            />
            <p className="text-[11px] leading-relaxed text-ink-tertiary">
              Top line = P1. Accepts codes (<span className="font-mono">VER</span>), last names (
              <span className="font-mono">verstappen</span>), numbered lists (
              <span className="font-mono">1.</span>), and aliases (
              <span className="font-mono">rb</span>, <span className="font-mono">audi</span>,{' '}
              <span className="font-mono">aston</span>, <span className="font-mono">cadillac</span>)
              — case-insensitive.
            </p>
          </div>

          {/* Live Match Feedback */}
          {parsed.unmatchedLines.length > 0 && (
            <div
              role="alert"
              className="rounded-xl border border-regime-slow/30 bg-regime-slow-bg px-3 py-2 text-[11.5px] text-regime-slow"
            >
              <span className="font-bold">Unrecognized:</span>{' '}
              {parsed.unmatchedLines
                .map((l) => `L${l.lineNumber} "${l.raw}"`)
                .join(', ')}
            </div>
          )}

          {parsed.duplicateLines.length > 0 && (
            <div className="rounded-xl border border-regime-medium/30 bg-regime-medium-bg px-3 py-2 text-[11.5px] text-regime-medium">
              <span className="font-bold">Duplicate ignored:</span>{' '}
              {parsed.duplicateLines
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

          {parsed.matchedEntries.length > 0 && parsed.missingEntries.length > 0 && (
            <p className="text-[11px] text-ink-tertiary">
              Missing {parsed.missingEntries.length}:{' '}
              {parsed.missingEntries
                .slice(0, 6)
                .map((e) => (mode === 'wdc' ? e.key : getShortConstructorLabel(e.team)))
                .join(', ')}
              {parsed.missingEntries.length > 6
                ? ` +${parsed.missingEntries.length - 6} more`
                : ''}
            </p>
          )}
        </section>

        {/* Right Column: 3-Card Scoreboard + Side-by-Side Comparison Table */}
        <section
          aria-label="Head-to-head scoreboard and comparison"
          className="min-w-0 space-y-5 lg:col-span-7"
        >
          {!result ? (
            <div className="flex min-h-[360px] flex-col items-center justify-center rounded-2xl border border-dashed border-hairline bg-surface-subtle/35 px-6 py-12 text-center">
              <div className="inline-flex h-12 w-12 items-center justify-center rounded-2xl bg-accent/10 text-accent">
                <Swords size={22} aria-hidden="true" />
              </div>
              <h2 className="mt-4 text-[18px] font-bold tracking-tight text-ink-primary">
                Ready to challenge Dynamic Reverse-PL {r0Badge}?
              </h2>
              <p className="mt-1.5 max-w-md text-[13.5px] leading-relaxed text-ink-secondary">
                {selectedYear === 2026
                  ? `Load one of Ross’s 2026 brackets, seed the model’s ${r0Badge} order to tweak, or paste your own ${mode.toUpperCase()} ranking on the left.`
                  : `Paste your ${selectedYear} pre-season ${mode.toUpperCase()} order, upload a CSV/TXT file, or seed the model’s ${r0Badge} baseline (P1: ${modelChampion?.label ?? '—'}).`}
              </p>

              <div className="mt-5 flex flex-wrap items-center justify-center gap-2">
                {selectedYear === 2026 && (
                  <>
                    <button
                      type="button"
                      onClick={() => handleLoadPreset('list_a')}
                      className="inline-flex items-center gap-1.5 rounded-full border border-hairline bg-surface px-3.5 py-2 text-[12.5px] font-semibold text-ink-primary transition-colors hover:border-accent"
                    >
                      Try Ross (Pre-Testing)
                    </button>
                    <button
                      type="button"
                      onClick={() => handleLoadPreset('list_b')}
                      className="inline-flex items-center gap-1.5 rounded-full bg-accent-fill px-3.5 py-2 text-[12.5px] font-semibold text-white transition-colors hover:bg-accent-fill-hover"
                    >
                      <Sparkles size={13} aria-hidden="true" />
                      Try Ross (Post-Testing)
                    </button>
                  </>
                )}
                <button
                  type="button"
                  onClick={handleFillModelOrder}
                  className="inline-flex items-center gap-1.5 rounded-full border border-hairline bg-surface px-3.5 py-2 text-[12.5px] font-semibold text-ink-secondary transition-colors hover:border-accent hover:text-ink-primary"
                >
                  Start from Model {r0Badge}
                </button>
              </div>
            </div>
          ) : (
            <>
              {/* Headline Context Strip */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-[12.5px] font-semibold text-ink-secondary">
                  Head-to-Head vs.{' '}
                  <span className="text-ink-primary">Dynamic Reverse-PL {r0Badge}</span>
                </p>
                {!result.isCompleteGrid && (
                  <span className="rounded-full bg-regime-medium-bg px-2.5 py-0.5 text-[11px] font-semibold text-regime-medium tabular-nums">
                    Partial grid · {result.n}/{roster.length} matched
                  </span>
                )}
              </div>

              {/* 3-Card Head-to-Head Scoreboard */}
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                {/* Card 1: Your Error */}
                <div
                  className={`min-w-0 rounded-2xl border p-4 tabular-nums ${
                    verdictState === 'you'
                      ? 'border-regime-fast/40 bg-regime-fast-bg/45'
                      : 'border-hairline bg-surface'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 text-[11px] font-semibold tracking-wider text-ink-tertiary uppercase">
                    <span>Your Error</span>
                    <span className="font-mono text-[10px] normal-case">Σ|Δ|</span>
                  </div>
                  <div
                    data-testid="beat-you-pos-sum-err"
                    className={`mt-1.5 text-[34px] leading-none font-bold tracking-tight ${
                      verdictState === 'you' || verdictState === 'tie'
                        ? 'text-regime-fast'
                        : 'text-ink-primary'
                    }`}
                  >
                    {result.you.posErrorSum}
                  </div>
                  <p className="mt-1 text-[11.5px] text-ink-tertiary">
                    Pos Sum Err · 0 = perfect
                  </p>
                  <div className="mt-3 grid grid-cols-2 gap-x-2 gap-y-1.5 border-t border-hairline/70 pt-2.5 text-[11.5px]">
                    <div>
                      <span className="text-ink-tertiary">Exact </span>
                      <span
                        data-testid="beat-you-exact-hits"
                        className="font-bold text-ink-primary"
                      >
                        {result.you.exactHits}/{result.n}
                      </span>
                    </div>
                    <div>
                      <span className="text-ink-tertiary">Top-3 </span>
                      <span
                        data-testid="beat-you-top3-hits"
                        className="font-bold text-ink-primary"
                      >
                        {result.you.top3Hits}/{result.you.top3Total}
                      </span>
                    </div>
                    <div>
                      <span className="text-ink-tertiary">MAE </span>
                      <span className="font-semibold text-ink-primary">
                        {result.you.posMae.toFixed(2)}
                      </span>
                    </div>
                    <div>
                      <span className="text-ink-tertiary">ρ </span>
                      <span className="font-semibold text-ink-primary">
                        {result.you.spearman !== null ? result.you.spearman.toFixed(3) : '—'}
                      </span>
                    </div>
                  </div>
                </div>

                {/* Card 2: Model Error */}
                <div
                  className={`min-w-0 rounded-2xl border p-4 tabular-nums ${
                    verdictState === 'model'
                      ? 'border-accent/40 bg-accent/[0.05]'
                      : 'border-hairline bg-surface'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 text-[11px] font-semibold tracking-wider text-ink-tertiary uppercase">
                    <span>Model {r0Badge} Error</span>
                    <span className="font-mono text-[10px] normal-case">Σ|Δ|</span>
                  </div>
                  <div
                    data-testid="beat-model-pos-sum-err"
                    className={`mt-1.5 text-[34px] leading-none font-bold tracking-tight ${
                      verdictState === 'model' ? 'text-accent' : 'text-ink-primary'
                    }`}
                  >
                    {result.model.posErrorSum}
                  </div>
                  <p className="mt-1 text-[11.5px] text-ink-tertiary">
                    Reverse-PL {r0Badge} · {selectedYear}
                  </p>
                  <div className="mt-3 grid grid-cols-2 gap-x-2 gap-y-1.5 border-t border-hairline/70 pt-2.5 text-[11.5px]">
                    <div>
                      <span className="text-ink-tertiary">Exact </span>
                      <span
                        data-testid="beat-model-exact-hits"
                        className="font-bold text-ink-primary"
                      >
                        {result.model.exactHits}/{result.n}
                      </span>
                    </div>
                    <div>
                      <span className="text-ink-tertiary">Top-3 </span>
                      <span
                        data-testid="beat-model-top3-hits"
                        className="font-bold text-ink-primary"
                      >
                        {result.model.top3Hits}/{result.model.top3Total}
                      </span>
                    </div>
                    <div>
                      <span className="text-ink-tertiary">MAE </span>
                      <span className="font-semibold text-ink-primary">
                        {result.model.posMae.toFixed(2)}
                      </span>
                    </div>
                    <div>
                      <span className="text-ink-tertiary">ρ </span>
                      <span className="font-semibold text-ink-primary">
                        {result.model.spearman !== null ? result.model.spearman.toFixed(3) : '—'}
                      </span>
                    </div>
                  </div>
                </div>

                {/* Card 3: Winner Badge / Delta */}
                <div className="flex min-w-0 flex-col justify-between rounded-2xl border border-hairline bg-surface p-4 tabular-nums">
                  <div className="space-y-2">
                    <div className="flex items-center justify-between gap-2 text-[11px] font-semibold tracking-wider text-ink-tertiary uppercase">
                      <span>Verdict</span>
                      <Trophy
                        size={13}
                        className={
                          verdictState === 'you'
                            ? 'text-regime-fast'
                            : verdictState === 'model'
                              ? 'text-accent'
                              : 'text-ink-tertiary'
                        }
                        aria-hidden="true"
                      />
                    </div>
                    <span
                      data-testid="beat-verdict-badge"
                      className={`inline-flex items-center rounded-full px-2.5 py-1 text-[12px] font-bold ${
                        verdictState === 'you'
                          ? 'bg-regime-fast-bg text-regime-fast'
                          : verdictState === 'model'
                            ? 'bg-accent/12 text-accent'
                            : 'bg-surface-subtle text-ink-primary'
                      }`}
                    >
                      {verdictState === 'you'
                        ? `You beat the model by ${result.sumErrMargin}`
                        : verdictState === 'model'
                          ? `Model leads by ${Math.abs(result.sumErrMargin)}`
                          : 'Dead heat · Tied'}
                    </span>
                    <div className="pt-0.5 text-[11.5px] leading-snug text-ink-secondary">
                      {verdictState === 'you'
                        ? `Lower Pos Sum Err by ${result.sumErrMargin} position${result.sumErrMargin === 1 ? '' : 's'}.`
                        : verdictState === 'model'
                          ? `Model beat your bracket by ${Math.abs(result.sumErrMargin)} position${Math.abs(result.sumErrMargin) === 1 ? '' : 's'}.`
                          : 'Identical total rank error vs. actual standings.'}
                    </div>
                  </div>

                  <div className="mt-3 space-y-1 border-t border-hairline/70 pt-2.5 text-[11px]">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-ink-tertiary">Your P1</span>
                      <span
                        className={`truncate font-bold ${
                          result.you.championPick.isExact
                            ? 'text-regime-fast'
                            : 'text-ink-primary'
                        }`}
                      >
                        {formatEntityDisplay(result.you.championPick.label)} (P
                        {result.you.championPick.actualRank})
                      </span>
                    </div>
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-ink-tertiary">Model P1</span>
                      <span
                        className={`truncate font-semibold ${
                          result.model.championPick.isExact
                            ? 'text-accent'
                            : 'text-ink-secondary'
                        }`}
                      >
                        {formatEntityDisplay(result.model.championPick.label)} (P
                        {result.model.championPick.actualRank})
                      </span>
                    </div>
                  </div>
                </div>
              </div>

              {/* Clean Side-by-Side Comparison Table */}
              <div className="min-w-0 overflow-hidden rounded-2xl border border-hairline bg-surface">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline bg-surface-subtle/60 px-4 py-3">
                  <h2 className="text-[14px] font-bold tracking-tight text-ink-primary">
                    Side-by-Side Comparison
                  </h2>
                  <span className="text-[11.5px] font-medium text-ink-tertiary tabular-nums">
                    Sorted by Actual Finish · P1–P{result.n}
                  </span>
                </div>

                <div className="overflow-x-auto">
                  <table
                    aria-label="Side-by-side prediction comparison table"
                    className="w-full border-collapse text-left text-[12.5px] tabular-nums"
                  >
                    <thead>
                      <tr className="border-b border-hairline bg-surface-subtle/35 text-[10.5px] font-semibold tracking-wider whitespace-nowrap text-ink-tertiary uppercase">
                        <th className="px-3.5 py-2.5">Rank</th>
                        <th className="px-3 py-2.5">
                          {mode === 'wdc' ? 'Driver' : 'Team'}
                        </th>
                        <th className="px-2.5 py-2.5 text-right">Your Pick</th>
                        <th className="px-2.5 py-2.5 text-right">Model Pick</th>
                        <th className="px-2.5 py-2.5 text-right">Actual</th>
                        <th className="px-2.5 py-2.5 text-right">Your Err</th>
                        <th className="px-3.5 py-2.5 text-right">Model Err</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-hairline/60 whitespace-nowrap">
                      {result.rows.map((row) => {
                        const youWonRow = row.edge > 0;
                        const modelWonRow = row.edge < 0;
                        return (
                          <tr key={row.key} className="hover:bg-surface-subtle/50">
                            <td className="px-3.5 py-2 font-bold text-ink-tertiary">
                              {row.actualRank}
                            </td>
                            <td className="px-3 py-2">
                              <span className="inline-flex items-center gap-2">
                                <span
                                  className="h-4 w-1 shrink-0 rounded-full"
                                  style={{ backgroundColor: getTeamColor(row.team) }}
                                  aria-hidden="true"
                                />
                                <span className="font-bold text-ink-primary">
                                  {formatEntityDisplay(row.label)}
                                </span>
                                {row.sublabel && (
                                  <span className="hidden text-[11px] text-ink-tertiary sm:inline">
                                    {getShortConstructorLabel(row.sublabel)}
                                  </span>
                                )}
                              </span>
                            </td>
                            <td className="px-2.5 py-2 text-right font-semibold text-ink-primary">
                              P{row.yourRank}
                            </td>
                            <td className="px-2.5 py-2 text-right text-ink-secondary">
                              P{row.modelRank}
                            </td>
                            <td
                              className="px-2.5 py-2 text-right font-semibold text-ink-primary"
                              title={
                                row.rawActualRank !== row.actualRank
                                  ? `Re-ranked P${row.actualRank} among R0 entrants (raw final rank P${row.rawActualRank} incl. mid-season subs) · ${Math.round(row.actualPoints)} pts`
                                  : `Actual final rank P${row.actualRank} · ${Math.round(row.actualPoints)} pts`
                              }
                            >
                              <span>P{row.actualRank}</span>
                              {row.rawActualRank !== row.actualRank && (
                                <span className="ml-1 text-[10px] font-normal text-ink-tertiary">
                                  (r{row.rawActualRank})
                                </span>
                              )}
                              <span className="ml-1.5 hidden text-[11px] font-normal text-ink-tertiary sm:inline">
                                {Math.round(row.actualPoints)} pts
                              </span>
                            </td>
                            <td className="px-2.5 py-2 text-right">
                              <span
                                className={`inline-flex items-center justify-end gap-1 rounded-full px-2 py-0.5 text-[11.5px] ${
                                  row.yourErr === 0
                                    ? 'bg-regime-fast-bg font-bold text-regime-fast'
                                    : youWonRow
                                      ? 'bg-regime-fast-bg/60 font-semibold text-regime-fast'
                                      : 'text-ink-primary'
                                }`}
                              >
                                {row.yourErr === 0 ? '0 ✓' : row.yourErr}
                              </span>
                            </td>
                            <td className="px-3.5 py-2 text-right">
                              <span
                                className={`inline-flex items-center justify-end gap-1 rounded-full px-2 py-0.5 text-[11.5px] ${
                                  row.modelErr === 0
                                    ? 'bg-accent/12 font-bold text-accent'
                                    : modelWonRow
                                      ? 'bg-accent/8 font-semibold text-accent'
                                      : 'text-ink-secondary'
                                }`}
                              >
                                {row.modelErr === 0 ? '0 ✓' : row.modelErr}
                              </span>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}
        </section>
      </div>

      {/* Subtle Future-Season & Navigation Footer Row */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-hairline/80 bg-surface-subtle/40 px-5 py-3.5 text-[12.5px] text-ink-secondary">
        <p>
          Ready for 2027 &amp; beyond: any season added to the dataset with an R0 snapshot appears
          automatically above. All scoring runs locally in your browser.
        </p>
        <Link
          to="/championship"
          className="inline-flex shrink-0 items-center gap-1 font-semibold whitespace-nowrap text-accent hover:underline"
        >
          Championship Tracker <ArrowRight size={13} aria-hidden="true" />
        </Link>
      </div>
    </div>
  );
}
