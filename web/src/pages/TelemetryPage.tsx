import { useMemo } from 'react';
import { useSearchParams } from 'react-router-dom';

export function TelemetryPage() {
  const [searchParams] = useSearchParams();

  const iframeSrc = useMemo(() => {
    const params = new URLSearchParams();
    params.set('embed', '1');
    const lap = searchParams.get('lap');
    const track = searchParams.get('track');
    if (lap) params.set('lap', lap);
    if (track) params.set('track', track);
    return `./telemetry-theatre.html?${params.toString()}`;
  }, [searchParams]);

  return (
    <section
      aria-label="Interactive F1 Telemetry Theatre"
      className="flex min-h-[1380px] w-full flex-1 flex-col overflow-hidden bg-[#050507] lg:h-full lg:min-h-0"
    >
      <iframe
        title="F1 Telemetry Theatre"
        src={iframeSrc}
        className="block h-full w-full flex-1 border-0"
        allow="autoplay"
      />
    </section>
  );
}
