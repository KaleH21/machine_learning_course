import React, { createContext, useContext, useEffect, useRef, useState } from 'react';
import { stages } from './stages.mjs';

export const themeKey = 'machine-learning-course:theme';
const progressKey = 'machine-learning-course:progress:v1';
const emptyProgress = () => ({ completed: [], last: {} });
const SiteContext = createContext(null);
export const useSite = () => useContext(SiteContext);

function getTheme(fallback = 'system') {
  try {
    const saved = localStorage.getItem(themeKey);
    if (saved === 'light' || saved === 'dark') return saved;
  } catch {
    return fallback;
  }
  return 'system';
}

function readProgress(byStage, fallback) {
  const progress = emptyProgress();
  let stored;
  try { stored = localStorage.getItem(progressKey); } catch { return fallback; }
  try {
    const saved = JSON.parse(stored);
    const published = new Set(Object.values(byStage).flat());
    if (Array.isArray(saved?.completed)) {
      progress.completed = [...new Set(saved.completed.filter((id) => published.has(id)))];
    }
    for (const [stage, ids] of Object.entries(byStage)) {
      if (ids.includes(saved?.last?.[stage])) progress.last[stage] = saved.last[stage];
    }
  } catch {
    // Mở trang bình thường khi dữ liệu lưu bị lỗi.
  }
  return progress;
}

function save(key, value) {
  try { localStorage.setItem(key, value); } catch {
    // Trạng thái React vẫn dùng được trong trang đang mở.
  }
}

export function SiteProvider({ catalog, lesson, children }) {
  const [ready, setReady] = useState(false);
  const [theme, setTheme] = useState('system');
  const [progress, setProgress] = useState(emptyProgress);
  const lastProgress = useRef(progress);
  const [announcement, announce] = useState('');
  const [byStage] = useState(() => Object.fromEntries(stages.map((stage) => [
    stage.id, catalog.published.filter((item) => item.group.stage === stage).map(({ id }) => id),
  ])));
  const lessonId = lesson?.id;
  const stageId = lesson?.group.stage.id;

  useEffect(() => {
    function restore(recordVisit) {
      let current = readProgress(byStage, lastProgress.current);
      if (recordVisit && lessonId && current.last[stageId] !== lessonId) {
        current = { ...current, last: { ...current.last, [stageId]: lessonId } };
        save(progressKey, JSON.stringify(current));
      }
      lastProgress.current = current;
      setProgress(current);
    }

    function sync(event) {
      if (event.key === themeKey || event.key === null) setTheme(getTheme);
      if (event.key === progressKey || event.key === null) restore(false);
    }

    function restorePage(event) {
      if (event.persisted) {
        setTheme(getTheme);
        restore(true);
      }
    }

    setTheme(getTheme);
    restore(true);
    setReady(true);
    window.addEventListener('storage', sync);
    window.addEventListener('pageshow', restorePage);
    return () => {
      window.removeEventListener('storage', sync);
      window.removeEventListener('pageshow', restorePage);
    };
  }, [byStage, lessonId, stageId]);

  useEffect(() => {
    if (!ready) return;
    const root = document.documentElement;
    const meta = document.querySelector('meta[name="theme-color"]');
    const systemTheme = matchMedia('(prefers-color-scheme: dark)');
    const updateColor = () => { meta.content = getComputedStyle(root).backgroundColor; };
    root.dataset.theme = theme;
    updateColor();
    systemTheme.addEventListener('change', updateColor);
    return () => systemTheme.removeEventListener('change', updateColor);
  }, [ready, theme]);

  function chooseTheme(next) {
    setTheme(next);
    save(themeKey, next);
  }

  function toggleComplete() {
    const done = progress.completed.includes(lessonId);
    const completed = done
      ? progress.completed.filter((id) => id !== lessonId)
      : [...progress.completed, lessonId];
    const next = { ...progress, completed, last: { ...progress.last, [stageId]: lessonId } };
    lastProgress.current = next;
    setProgress(next);
    save(progressKey, JSON.stringify(next));
    announce(done ? 'Đã bỏ đánh dấu hoàn thành.' : 'Đã đánh dấu hoàn thành.');
  }

  const value = { ready, theme, chooseTheme, progress, byStage, toggleComplete, announcement, announce };
  return <SiteContext.Provider value={value}>{children}</SiteContext.Provider>;
}
