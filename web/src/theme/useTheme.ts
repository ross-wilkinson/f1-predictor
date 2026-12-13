import { useEffect, useState } from 'react';
import { applyTheme, readStoredTheme, type ThemeChoice } from './theme';

export function useTheme() {
  const [theme, setThemeState] = useState<ThemeChoice>(() => readStoredTheme());

  useEffect(() => {
    applyTheme(theme);
  }, [theme]);

  const setTheme = (next: ThemeChoice) => {
    setThemeState(next);
    applyTheme(next);
  };

  return { theme, setTheme };
}
