import { Activity, BarChart3, BookOpen, Flag, Map as MapIcon } from 'lucide-react';
import { Link, NavLink } from 'react-router-dom';
import { ThemeToggle } from './ThemeToggle';

const navLinkClass = ({ isActive }: { isActive: boolean }) =>
  `inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-[13px] font-semibold transition-colors ${
    isActive
      ? 'bg-accent-fill text-white'
      : 'text-ink-secondary hover:bg-surface-subtle hover:text-ink-primary'
  }`;

export function NavBar() {
  return (
    <header className="sticky top-0 z-40 border-b border-hairline/80 bg-canvas/85 backdrop-blur-xl">
      <nav
        aria-label="Primary navigation"
        className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6"
      >
        <Link
          to="/"
          className="inline-flex items-center gap-2.5 rounded-lg px-1 py-0.5 text-[16px] font-bold tracking-[-0.02em] text-ink-primary transition-colors hover:text-accent"
        >
          <span
            className="inline-flex h-2.5 w-2.5 rounded-full bg-regime-slow"
            aria-hidden="true"
          />
          <span>Within-Track F1 Predictor</span>
        </Link>

        <div className="flex flex-wrap items-center gap-1.5">
          <NavLink to="/" end className={navLinkClass}>
            <Flag size={14} aria-hidden="true" />
            Race Predictor
          </NavLink>
          <NavLink to="/telemetry" className={navLinkClass}>
            <Activity size={14} aria-hidden="true" />
            Telemetry
          </NavLink>
          <NavLink to="/circuits" className={navLinkClass}>
            <MapIcon size={14} aria-hidden="true" />
            Circuit Lab
          </NavLink>
          <NavLink to="/backtest" className={navLinkClass}>
            <BarChart3 size={14} aria-hidden="true" />
            Backtest
          </NavLink>
          <NavLink to="/methodology" className={navLinkClass}>
            <BookOpen size={14} aria-hidden="true" />
            Under the Hood
          </NavLink>
          <div className="ml-1">
            <ThemeToggle />
          </div>
        </div>
      </nav>
    </header>
  );
}
