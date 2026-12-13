import type { CircuitData, CornerMarker, CornerRegime } from '../../types/f1';

interface TrackMapSvgProps {
  circuit: CircuitData;
  selectedCornerId?: string | null;
  onSelectCorner?: (corner: CornerMarker | null) => void;
  compact?: boolean;
}

const REGIME_HEX: Record<CornerRegime, string> = {
  slow: '#E11D48',
  medium: '#D97706',
  fast: '#059669',
};

function speedToStroke(speed: number): string {
  if (speed < 130) return '#E11D48';
  if (speed <= 210) return '#D97706';
  if (speed <= 275) return '#059669';
  return '#0071E3';
}

export function TrackMapSvg({
  circuit,
  selectedCornerId = null,
  onSelectCorner,
  compact = false,
}: TrackMapSvgProps) {
  const pts = circuit.outline;

  return (
    <div className="relative w-full overflow-hidden rounded-2xl border border-hairline bg-surface-subtle p-3">
      <svg
        viewBox="0 0 600 380"
        role="img"
        aria-label={`${circuit.name} telemetry corner speed map`}
        className={`w-full ${compact ? 'h-48' : 'h-[320px] sm:h-[360px]'}`}
      >
        {/* Subtle asphalt under-stroke */}
        {pts.length > 1 && (
          <polyline
            points={pts.map((p) => `${p.x},${p.y}`).join(' ')}
            fill="none"
            stroke="currentColor"
            className="text-hairline"
            strokeWidth={compact ? 11 : 13}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        )}

        {/* Speed-colored telemetry segments */}
        {pts.slice(0, -1).map((p, idx) => {
          const next = pts[idx + 1];
          return (
            <line
              key={idx}
              x1={p.x}
              y1={p.y}
              x2={next.x}
              y2={next.y}
              stroke={speedToStroke(p.speed)}
              strokeWidth={compact ? 5.5 : 6.5}
              strokeLinecap="round"
            />
          );
        })}

        {/* Start/Finish marker */}
        {pts.length > 0 && (
          <g>
            <circle
              cx={pts[0].x}
              cy={pts[0].y}
              r={compact ? 6 : 7}
              fill="var(--color-canvas)"
              stroke="var(--color-ink-primary)"
              strokeWidth={2.5}
            />
            {!compact && (
              <text
                x={pts[0].x + 11}
                y={pts[0].y + 4}
                fontSize="11"
                fontWeight="700"
                fill="var(--color-ink-primary)"
              >
                S/F
              </text>
            )}
          </g>
        )}

        {/* Interactive CircuitInfo corner apex markers */}
        {circuit.corners.map((corner) => {
          const isSelected = selectedCornerId === corner.id;
          const color = REGIME_HEX[corner.regime];
          return (
            <g
              key={corner.id}
              onClick={() => onSelectCorner?.(isSelected ? null : corner)}
              onMouseEnter={() => onSelectCorner?.(corner)}
              className={onSelectCorner ? 'cursor-pointer' : ''}
            >
              {isSelected && (
                <circle
                  cx={corner.x}
                  cy={corner.y}
                  r={compact ? 13 : 16}
                  fill={color}
                  fillOpacity={0.22}
                  stroke={color}
                  strokeWidth={2}
                />
              )}
              <circle
                cx={corner.x}
                cy={corner.y}
                r={compact ? (isSelected ? 7.5 : 5.5) : isSelected ? 11 : 8.5}
                fill={color}
                stroke="var(--color-surface)"
                strokeWidth={2}
              />
              {!compact && (
                <text
                  x={corner.x}
                  y={corner.y + 3.5}
                  textAnchor="middle"
                  fontSize="9"
                  fontWeight="700"
                  fill="#FFFFFF"
                  className="pointer-events-none select-none"
                >
                  {corner.id}
                </text>
              )}
            </g>
          );
        })}
      </svg>

      {/* Speed legend */}
      <div className="mt-2 flex flex-wrap items-center justify-between gap-2 px-1 text-[11px] font-medium text-ink-secondary">
        <div className="flex flex-wrap items-center gap-3">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-[#E11D48]" />
            Slow &lt;130
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-[#D97706]" />
            Med 130–210
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-[#059669]" />
            Fast &gt;210
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-[#0071E3]" />
            Straight &gt;275 km/h
          </span>
        </div>
        <span className="tabular-nums text-ink-tertiary">
          {(circuit.trackLengthM / 1000).toFixed(3)} km · {circuit.corners.length} turns
        </span>
      </div>
    </div>
  );
}
