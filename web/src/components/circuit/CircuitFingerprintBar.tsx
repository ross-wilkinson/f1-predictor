import type { TrackFingerprint } from '../../types/f1';

interface CircuitFingerprintBarProps {
  fingerprint: TrackFingerprint;
  showLabels?: boolean;
}

/** Round 4 non-negative fractions to integer percentages summing to exactly 100. */
function toExact100(raw: [number, number, number, number]): [number, number, number, number] {
  const sum = raw[0] + raw[1] + raw[2] + raw[3];
  if (sum <= 0) return [0, 0, 0, 100];
  const scaled = raw.map((v) => (v / sum) * 100);
  const floors = scaled.map((v) => Math.floor(v));
  let rem = 100 - floors.reduce((a, b) => a + b, 0);
  const order = scaled
    .map((v, idx) => ({ idx, frac: v - floors[idx] }))
    .sort((a, b) => b.frac - a.frac);
  for (let i = 0; i < rem; i++) {
    floors[order[i % 4].idx] += 1;
  }
  return [floors[0], floors[1], floors[2], floors[3]];
}

export function CircuitFingerprintBar({
  fingerprint,
  showLabels = true,
}: CircuitFingerprintBarProps) {
  // Prefer true distance-weighted 4-regime shares (<130, 130-210, 210-275, >275 km/h) so Monza is predominantly Blue Straight
  const hasDistShares =
    fingerprint.pct_slow_distance !== undefined &&
    fingerprint.pct_straight_distance !== undefined &&
    fingerprint.pct_straight_distance !== null;

  const rawShares: [number, number, number, number] = hasDistShares
    ? [
        Math.max(0, fingerprint.pct_slow_distance ?? 0),
        Math.max(0, fingerprint.pct_medium_distance ?? 0),
        Math.max(0, fingerprint.pct_fast_distance ?? 0),
        Math.max(0, fingerprint.pct_straight_distance ?? 0),
      ]
    : (() => {
        // Fallback: combine straight_fraction with (1 - straight_fraction) * corner mix so total is still 100%
        const st = Math.max(0, Math.min(1, fingerprint.straight_fraction ?? 0));
        const rem = 1 - st;
        return [
          rem * Math.max(0, fingerprint.pct_slow_corners ?? 0),
          rem * Math.max(0, fingerprint.pct_medium_corners ?? 0),
          rem * Math.max(0, fingerprint.pct_fast_corners ?? 0),
          st,
        ];
      })();

  const [slow, med, fast, straight] = toExact100(rawShares);

  return (
    <div className="space-y-2">
      <div
        className="flex h-2.5 w-full overflow-hidden rounded-full bg-surface-subtle"
        role="img"
        aria-label={`Lap distance speed split (100%): ${slow}% slow, ${med}% medium, ${fast}% fast, ${straight}% straight`}
      >
        {slow > 0 && (
          <div
            style={{ width: `${slow}%` }}
            className="bg-[#E11D48] transition-all"
            title={`Slow (<130 km/h): ${slow}% of lap`}
          />
        )}
        {med > 0 && (
          <div
            style={{ width: `${med}%` }}
            className="bg-[#D97706] transition-all"
            title={`Medium (130–210 km/h): ${med}% of lap`}
          />
        )}
        {fast > 0 && (
          <div
            style={{ width: `${fast}%` }}
            className="bg-[#059669] transition-all"
            title={`Fast (210–275 km/h): ${fast}% of lap`}
          />
        )}
        {straight > 0 && (
          <div
            style={{ width: `${straight}%` }}
            className="bg-[#0071E3] transition-all"
            title={`Straight (>275 km/h): ${straight}% of lap`}
          />
        )}
      </div>

      {showLabels && (
        <div className="flex flex-wrap items-center justify-between gap-2 text-[12px] tabular-nums">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <span className="inline-flex items-center gap-1 font-medium text-regime-slow">
              <span className="h-2 w-2 rounded-full bg-[#E11D48]" />
              {slow}% Slow
            </span>
            <span className="inline-flex items-center gap-1 font-medium text-regime-medium">
              <span className="h-2 w-2 rounded-full bg-[#D97706]" />
              {med}% Med
            </span>
            <span className="inline-flex items-center gap-1 font-medium text-regime-fast">
              <span className="h-2 w-2 rounded-full bg-[#059669]" />
              {fast}% Fast
            </span>
            <span className="inline-flex items-center gap-1 font-medium text-accent">
              <span className="h-2 w-2 rounded-full bg-[#0071E3]" />
              {straight}% Straight
            </span>
          </div>
          <span className="text-[11px] font-medium text-ink-tertiary">100% of lap distance</span>
        </div>
      )}
    </div>
  );
}
