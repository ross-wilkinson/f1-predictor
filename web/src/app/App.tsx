import { HashRouter, Route, Routes, useLocation } from 'react-router-dom';
import { Footer } from '../components/layout/Footer';
import { NavBar } from '../components/layout/NavBar';
import { BacktestPage } from '../pages/BacktestPage';
import { CircuitLabPage } from '../pages/CircuitLabPage';
import { MethodologyPage } from '../pages/MethodologyPage';
import { RacePredictorPage } from '../pages/RacePredictorPage';
import { TelemetryPage } from '../pages/TelemetryPage';

function AppShell() {
  const { pathname } = useLocation();
  const isFullBleed = pathname === '/telemetry';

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
          <Route path="/telemetry" element={<TelemetryPage />} />
          <Route path="/circuits" element={<CircuitLabPage />} />
          <Route path="/backtest" element={<BacktestPage />} />
          <Route path="/methodology" element={<MethodologyPage />} />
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
