import { useEffect } from 'react';
import { HashRouter, Navigate, Route, Routes, useLocation } from 'react-router-dom';
import { Footer } from '../components/layout/Footer';
import { NavBar } from '../components/layout/NavBar';
import { BeatTheModelPage } from '../pages/BeatTheModelPage';
import { ChampionshipPage } from '../pages/ChampionshipPage';
import { CircuitLabPage } from '../pages/CircuitLabPage';
import { RacePredictorPage } from '../pages/RacePredictorPage';
import { TelemetryPage } from '../pages/TelemetryPage';
import { ValidationPage } from '../pages/ValidationPage';

function AppShell() {
  const { pathname } = useLocation();
  const isFullBleed = pathname === '/telemetry';

  useEffect(() => {
    if (!/jsdom/i.test(window.navigator.userAgent)) {
      window.scrollTo(0, 0);
    }
  }, [pathname]);

  return (
    <div
      className={
        isFullBleed
          ? 'flex min-h-screen flex-col bg-canvas text-ink-primary lg:h-screen lg:overflow-hidden'
          : 'flex min-h-screen flex-col bg-canvas text-ink-primary'
      }
    >
      <NavBar />
      <main className={isFullBleed ? 'flex min-h-0 flex-1 flex-col' : 'flex-1'}>
        <Routes>
          <Route path="/" element={<RacePredictorPage />} />
          <Route path="/championship" element={<ChampionshipPage />} />
          <Route path="/telemetry" element={<TelemetryPage />} />
          <Route path="/beat-the-model" element={<BeatTheModelPage />} />
          <Route path="/circuits" element={<CircuitLabPage />} />
          <Route path="/validation" element={<ValidationPage />} />
          <Route path="/backtest" element={<Navigate to="/validation" replace />} />
          <Route path="/methodology" element={<Navigate to="/validation" replace />} />
        </Routes>
      </main>
      {!isFullBleed && <Footer />}
    </div>
  );
}

export function App() {
  return (
    <HashRouter>
      <AppShell />
    </HashRouter>
  );
}

export default App;
