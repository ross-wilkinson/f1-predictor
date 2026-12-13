export function Footer() {
  return (
    <footer className="mt-16 border-t border-hairline/70 bg-surface-subtle/50">
      <div className="mx-auto flex max-w-7xl flex-col gap-2 px-4 py-8 text-[13px] text-ink-secondary sm:flex-row sm:items-center sm:justify-between sm:px-6">
        <p>
          <strong className="font-semibold text-ink-primary">Within-Track F1 Predictor</strong> —
          Free Practice corner-regime &amp; stint telemetry workbench (2022–2024 FastF1 + OpenF1).
        </p>
        <p className="tabular-nums text-ink-tertiary">
          All interactive sandbox predictions &amp; rank metrics run locally in your browser.
        </p>
      </div>
    </footer>
  );
}
