import { useCallback, useEffect, useState } from 'react';

// Light/dark mode. AppKit UI reads a `light` or `dark` class on <html>; with
// neither it follows the system setting. The choice is saved in localStorage,
// and index.html applies it before the page renders so there's no flash.

export type Theme = 'light' | 'dark';

const STORAGE_KEY = 'agent-ui-theme';

function initialTheme(): Theme {
  const saved = localStorage.getItem(STORAGE_KEY);
  if (saved === 'light' || saved === 'dark') return saved;
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

export function useTheme() {
  const [theme, setTheme] = useState<Theme>(initialTheme);

  useEffect(() => {
    const root = document.documentElement;
    root.classList.remove('light', 'dark');
    root.classList.add(theme);
    root.style.colorScheme = theme;
    localStorage.setItem(STORAGE_KEY, theme);
  }, [theme]);

  const toggleTheme = useCallback(() => {
    setTheme((current) => (current === 'dark' ? 'light' : 'dark'));
  }, []);

  return { theme, toggleTheme };
}
