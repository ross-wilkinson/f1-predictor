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
        className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-x-2 gap-y-2 px-4 py-2.5 sm:px-6 lg:flex-nowrap lg:py-3"
      >
        <Link
          to="/"
          className="order-1 inline-flex shrink-0 items-center gap-2.5 rounded-lg px-1 py-0.5 text-[15px] font-bold tracking-[-0.02em] whitespace-nowrap text-ink-primary transition-colors hover:text-accent sm:text-[16px]"
        >
          <span
            className="inline-flex h-2.5 w-2.5 rounded-full bg-regime-slow"
            aria-hidden="true"
          />
          <span>Within-Track F1 Predictor</span>
        </Link>

        <div className="order-3 flex w-full min-w-0 flex-nowrap items-center gap-1 overflow-x-auto pr-4 whitespace-nowrap [mask-image:linear-gradient(to_right,black_88%,transparent)] [scrollbar-width:none] [&::-webkit-scrollbar]:hidden lg:order-2 lg:ml-auto lg:w-auto lg:gap-1.5 lg:overflow-visible lg:pr-0 lg:[mask-image:none]">
          <NavLink to="/" end className={navLinkClass}>
            <Flag size={14} className="shrink-0" aria-hidden="true" />
            Race Predictor
          </NavLink>
          <NavLink to="/championship" className={navLinkClass}>
            <Trophy size={14} className="shrink-0" aria-hidden="true" />
            Championship
          </NavLink>
          <NavLink to="/telemetry" className={navLinkClass}>
            <Activity size={14} className="shrink-0" aria-hidden="true" />
            Telemetry
          </NavLink>
          <NavLink to="/circuits" className={navLinkClass}>
            <MapIcon size={14} className="shrink-0" aria-hidden="true" />
            Circuit Lab
          </NavLink>
          <NavLink to="/validation" className={navLinkClass}>
            <BarChart3 size={14} className="shrink-0" aria-hidden="true" />
            Validation
          </NavLink>
        </div>

        <div className="order-2 shrink-0 lg:order-3 lg:ml-1.5">
          <ThemeToggle />
        </div>
      </nav>
    </header>
  );
}
