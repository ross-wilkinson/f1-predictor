import { useEffect, useMemo, useState } from 'react';
import { useSearchParams } from 'react-router-dom';

export function TelemetryPage() {
  const [searchParams] = useSearchParams();
  const [mobileHeight, setMobileHeight] = useState<number>(1720);
  const [isDesktop, setIsDesktop] = useState<boolean>(() =>
    typeof window !== 'undefined' ? window.matchMedia('(min-width: 1024px)').matches : true
  );

  useEffect(() => {
    const mq = window.matchMedia('(min-width: 1024px)');
    const onMq = () => setIsDesktop(mq.matches);
    onMq();
    mq.addEventListener('change', onMq);

    const onMsg = (ev: MessageEvent) => {
      if (ev.data?.type === 'f1-telemetry-height' && typeof ev.data.height === 'number') {
        const nextH = Math.max(900, Math.ceil(ev.data.height));
        setMobileHeight(nextH);
      }
    };
    window.addEventListener('message', onMsg);
    return () => {
      mq.removeEventListener('change', onMq);
      window.removeEventListener('message', onMsg);
    };
  }, []);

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
      style={isDesktop ? undefined : { minHeight: `${mobileHeight}px`, height: `${mobileHeight}px` }}
      className="flex w-full flex-1 flex-col overflow-hidden bg-[#050507] lg:h-full lg:min-h-0"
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
