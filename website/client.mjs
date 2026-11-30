import stageIndex, { lessonSuffix } from './stage-index.mjs';

const storageKey = 'machine-learning-course:progress:v1';
const allIds = new Set(Object.values(stageIndex).flat());
const lessonUrl = (id) => new URL(`../bai-hoc/${encodeURIComponent(id)}${lessonSuffix}`, import.meta.url).href;

const root = document.documentElement;
const themeKey = root.dataset.themeKey;
const themePicker = document.querySelector('.theme-picker');
const themeToggle = themePicker.querySelector('summary');
const themeButtons = [...themePicker.querySelectorAll('[data-select-theme]')];
const systemTheme = matchMedia('(prefers-color-scheme: dark)');
const themeColor = document.querySelector('meta[name="theme-color"]');

function updateTheme(theme) {
  root.dataset.theme = theme === 'light' || theme === 'dark' ? theme : 'system';
  for (const button of themeButtons) button.setAttribute('aria-pressed', String(button.dataset.selectTheme === root.dataset.theme));
  const activeLabel = themeButtons.find((button) => button.dataset.selectTheme === root.dataset.theme).textContent.trim();
  themeToggle.title = `Chế độ giao diện · ${activeLabel}`;
  themeColor.content = getComputedStyle(root).backgroundColor;
}

function closeThemePicker() {
  themePicker.open = false;
  themeToggle.focus();
}

for (const button of themeButtons) {
  button.addEventListener('click', () => {
    const theme = button.dataset.selectTheme;
    updateTheme(theme);
    closeThemePicker();
    try { localStorage.setItem(themeKey, theme); } catch {
      // Áp dụng lựa chọn trong trang đang mở khi trình duyệt chặn lưu trữ.
    }
  });
}
themePicker.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && themePicker.open) {
    event.preventDefault();
    closeThemePicker();
  }
});
document.addEventListener('click', (event) => {
  if (themePicker.open && !themePicker.contains(event.target)) themePicker.open = false;
});
systemTheme.addEventListener('change', () => updateTheme(root.dataset.theme));
window.addEventListener('storage', (event) => {
  if (event.key === themeKey || event.key === null) updateTheme(event.newValue);
});
window.addEventListener('pageshow', (event) => {
  if (event.persisted) {
    try { updateTheme(localStorage.getItem(themeKey)); } catch { /* Giữ lựa chọn hiện tại. */ }
  }
});
updateTheme(root.dataset.theme);
themePicker.hidden = false;

function readProgress() {
  const result = { completed: [], last: {} };
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey));
    if (Array.isArray(saved?.completed)) result.completed = [...new Set(saved.completed.filter((id) => allIds.has(id)))];
    for (const [stage, ids] of Object.entries(stageIndex)) {
      if (ids.includes(saved?.last?.[stage])) result.last[stage] = saved.last[stage];
    }
  } catch {
    // Vẫn đọc được khi dữ liệu lưu bị lỗi hoặc quyền lưu trữ bị chặn.
  }
  return result;
}

let progress = readProgress();
function saveProgress() {
  try { localStorage.setItem(storageKey, JSON.stringify(progress)); } catch {
    // Giữ trạng thái trong trang đang mở.
  }
}

const announcement = document.querySelector('[data-announcement]');
const completeButton = document.querySelector('[data-complete]');
const { lesson, stage } = document.body.dataset;

function refreshProgress() {
  const done = new Set(progress.completed);
  for (const badge of document.querySelectorAll('[data-done]')) badge.hidden = !done.has(badge.dataset.done);
  for (const counter of document.querySelectorAll('[data-progress]')) {
    const ids = stageIndex[counter.dataset.progress];
    counter.querySelector('[data-count]').textContent = ids.filter((id) => done.has(id)).length;
  }
  for (const link of document.querySelectorAll('[data-resume]')) {
    link.dataset.initialHref ??= link.getAttribute('href');
    const recent = progress.last[link.dataset.resume];
    link.href = recent ? lessonUrl(recent) : link.dataset.initialHref;
    link.textContent = recent ? `Tiếp tục ${link.dataset.stageName}` : link.dataset.label;
  }
  if (completeButton) {
    completeButton.hidden = false;
    completeButton.textContent = done.has(lesson) ? 'Bỏ đánh dấu hoàn thành' : 'Đánh dấu hoàn thành';
  }
}

function recordVisit() {
  if (stageIndex[stage]?.includes(lesson) && progress.last[stage] !== lesson) {
    progress.last[stage] = lesson;
    saveProgress();
  }
}
recordVisit();
refreshProgress();
window.addEventListener('pageshow', (event) => {
  if (event.persisted) {
    progress = readProgress();
    recordVisit();
    refreshProgress();
  }
});
window.addEventListener('storage', (event) => {
  if (event.key === storageKey || event.key === null) {
    progress = readProgress();
    refreshProgress();
  }
});

completeButton?.addEventListener('click', () => {
  const done = progress.completed.includes(lesson);
  progress.completed = done ? progress.completed.filter((id) => id !== lesson) : [...progress.completed, lesson];
  saveProgress();
  refreshProgress();
  announcement.textContent = done ? 'Đã bỏ đánh dấu hoàn thành.' : 'Đã đánh dấu hoàn thành.';
});

const copyTimers = new WeakMap();
const content = document.querySelector('.lesson-content');
for (const copy of content?.querySelectorAll('[data-copy]') ?? []) copy.hidden = false;
content?.addEventListener('click', async (event) => {
  const copy = event.target.closest('[data-copy]');
  if (!copy) return;
  clearTimeout(copyTimers.get(copy));
  try {
    await navigator.clipboard.writeText(JSON.parse(copy.dataset.copy));
    copy.textContent = 'Đã sao chép';
  } catch {
    copy.textContent = 'Không sao chép được';
  }
  announcement.textContent = copy.textContent;
  copyTimers.set(copy, setTimeout(() => { copy.textContent = 'Sao chép'; }, 2800));
});

function reveal(hash, scroll = false) {
  let id;
  try { id = decodeURIComponent(hash.slice(1)); } catch { return; }
  const target = document.getElementById(id);
  if (!target) return;
  for (let parent = target.closest('details'); parent; parent = parent.parentElement.closest('details')) parent.open = true;
  if (scroll) target.scrollIntoView();
}
if (location.hash) reveal(location.hash, true);
window.addEventListener('hashchange', () => reveal(location.hash, true));
document.addEventListener('click', (event) => {
  const link = event.target.closest('a');
  if (!link || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
  const menu = link.closest('.mobile-tools details');
  if (menu) menu.open = false;
  const target = link.getAttribute('href');
  if (target?.startsWith('#')) reveal(target);
});
document.querySelector('.mobile-tools')?.addEventListener('keydown', (event) => {
  if (event.key !== 'Escape') return;
  const menu = event.target.closest('details[open]');
  if (menu) {
    menu.open = false;
    menu.querySelector('summary').focus();
  }
});

const search = document.querySelector('[data-search]');
search.hidden = false;
search.addEventListener('click', async () => {
  search.setAttribute('aria-busy', 'true');
  try {
    const { openSearch } = await import('./search.mjs');
    openSearch(lessonUrl);
  } catch {
    search.textContent = 'Không mở được Tìm bài · Thử lại';
    announcement.textContent = 'Không mở được Tìm bài. Bạn có thể tìm bài trong Lộ trình.';
  } finally {
    search.removeAttribute('aria-busy');
  }
});
