import { Activity, BarChart3, Flag, Map as MapIcon, Trophy } from 'lucide-react';
import { Link, NavLink } from 'react-router-dom';
import { ThemeToggle } from './ThemeToggle';

const navLinkClass = ({ isActive }: { isActive: boolean }) =>
  `inline-flex items-center gap-1.5 rounded-full px-2.5 py-1.5 text-[12px] font-semibold whitespace-nowrap transition-colors sm:px-3 sm:text-[13px] ${
    isActive
      ? 'bg-accent-fill text-white'
      : 'text-ink-secondary hover:bg-surface-subtle hover:text-ink-primary'
  }`;

export function NavBar() {
  return (
    <header className="sticky top-0 z-40 border-b border-hairline/80 bg-canvas/85 backdrop-blur-xl">
      <nav
        aria-label="Primary navigation"
        className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2.5 px-4 py-3 sm:px-6 lg:flex-nowrap"
      >
        <Link
          to="/"
          className="inline-flex shrink-0 items-center gap-2.5 rounded-lg px-1 py-0.5 text-[16px] font-bold tracking-[-0.02em] whitespace-nowrap text-ink-primary transition-colors hover:text-accent"
        >
          <span
            className="inline-flex h-2.5 w-2.5 rounded-full bg-regime-slow"
            aria-hidden="true"
          />
          <span>Within-Track F1 Predictor</span>
        </Link>

        <div className="flex flex-wrap items-center gap-1 sm:gap-1.5 lg:flex-nowrap">
          <NavLink to="/" end className={navLinkClass}>
            <Flag size={14} aria-hidden="true" />
            Race Predictor
          </NavLink>
          <NavLink to="/championship" className={navLinkClass}>
            <Trophy size={14} aria-hidden="true" />
            Championship
          </NavLink>
          <NavLink to="/telemetry" className={navLinkClass}>
            <Activity size={14} aria-hidden="true" />
            Telemetry
          </NavLink>
          <NavLink to="/circuits" className={navLinkClass}>
            <MapIcon size={14} aria-hidden="true" />
            Circuit Lab
          </NavLink>
          <NavLink to="/validation" className={navLinkClass}>
            <BarChart3 size={14} aria-hidden="true" />
            Validation
          </NavLink>
          <div className="ml-1 shrink-0">
            <ThemeToggle />
          </div>
        </div>
      </nav>
    </header>
  );
}
