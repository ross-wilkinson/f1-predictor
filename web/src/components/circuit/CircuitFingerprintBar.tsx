import type { TrackFingerprint } from '../../types/f1';

interface CircuitFingerprintBarProps {
  fingerprint: TrackFingerprint;
  showLabels?: boolean;
}

export function CircuitFingerprintBar({
  fingerprint,
  showLabels = true,
}: CircuitFingerprintBarProps) {
  const slow = Math.round((fingerprint.pct_slow_corners ?? 0) * 100);
  const med = Math.round((fingerprint.pct_medium_corners ?? 0) * 100);
  const fast = Math.max(0, 100 - slow - med);
  const straight = Math.round((fingerprint.straight_fraction ?? 0) * 100);

  return (
    <div className="space-y-2">
      <div
        className="flex h-2.5 w-full overflow-hidden rounded-full bg-surface-subtle"
        role="img"
        aria-label={`Corner regime split: ${slow}% slow, ${med}% medium, ${fast}% fast`}
      >
        <div style={{ width: `${slow}%` }} className="bg-[#E11D48] transition-all" />
        <div style={{ width: `${med}%` }} className="bg-[#D97706] transition-all" />
        <div style={{ width: `${fast}%` }} className="bg-[#059669] transition-all" />
      </div>

      {showLabels && (
        <div className="flex flex-wrap items-center justify-between gap-2 text-[12px] tabular-nums">
          <div className="flex flex-wrap items-center gap-3">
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
          </div>
          <span className="rounded-full border border-hairline bg-surface-subtle px-2 py-0.5 text-[11px] font-semibold text-ink-secondary">
            Straight {straight}%
          </span>
        </div>
      )}
    </div>
  );
}
