import { HashRouter, Route, Routes } from 'react-router-dom';
import { Footer } from '../components/layout/Footer';
import { NavBar } from '../components/layout/NavBar';
import { BacktestPage } from '../pages/BacktestPage';
import { CircuitLabPage } from '../pages/CircuitLabPage';
import { MethodologyPage } from '../pages/MethodologyPage';
import { RacePredictorPage } from '../pages/RacePredictorPage';

export function App() {
  return (
    <HashRouter>
      <div className="flex min-h-screen flex-col bg-canvas text-ink-primary">
        <NavBar />
        <main className="flex-1">
          <Routes>
            <Route path="/" element={<RacePredictorPage />} />
            <Route path="/circuits" element={<CircuitLabPage />} />
            <Route path="/backtest" element={<BacktestPage />} />
            <Route path="/methodology" element={<MethodologyPage />} />
          </Routes>
        </main>
        <Footer />
      </div>
    </HashRouter>
  );
}

export default App;
