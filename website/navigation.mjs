import { href } from './links.mjs';

function hashTarget(hash) {
  if (!hash) return null;
  try { return document.getElementById(decodeURIComponent(hash.slice(1))); } catch {
    return null;
  }
}

function reveal(target) {
  for (let details = target?.closest('details'); details; details = details.parentElement.closest('details')) {
    details.open = true;
  }
}

function loadMath(base) {
  const existing = document.querySelector('link[data-lesson-math]');
  if (existing?.sheet) return Promise.resolve();

  return new Promise((resolve, reject) => {
    const link = existing ?? document.createElement('link');
    link.addEventListener('load', resolve, { once: true });
    link.addEventListener('error', () => {
      link.remove();
      reject(new Error('Không tải được CSS công thức'));
    }, { once: true });
    if (!existing) {
      link.rel = 'stylesheet';
      link.href = new URL('assets/katex/katex.min.css', base);
      link.dataset.lessonMath = '';
      document.head.append(link);
    }
  });
}

function focusContent(target) {
  if (!target) return;
  if (!target.matches('a[href], button, input, select, textarea, summary, [tabindex]')) target.tabIndex = -1;
  target.focus({ preventScroll: true });
}

export function startNavigation(base, routes, initial, render) {
  const routeIds = new Map(routes.map(([path, id]) => [new URL(href('/', path), base).pathname, id]));
  const cache = new Map([[initial.page.id ?? initial.page.kind, initial]]);
  const positions = new Map();
  const entryPrefix = `course-${Date.now()}`;
  let entryIndex = 0;
  let request;
  let current = { url: new URL(location.href), entry: history.state?.courseEntry };

  function makeEntry() {
    return `${entryPrefix}-${entryIndex++}`;
  }

  if (!current.entry) {
    current.entry = makeEntry();
    history.replaceState({ ...history.state, courseEntry: current.entry }, '');
  }
  const previousRestoration = history.scrollRestoration;
  history.scrollRestoration = 'manual';

  const initialTarget = hashTarget(location.hash);
  if (initialTarget?.closest('details:not([open])')) {
    reveal(initialTarget);
    initialTarget.scrollIntoView();
  }

  async function fetchPage(id, signal) {
    let data = cache.get(id);
    if (!data) {
      const response = await fetch(new URL(`assets/pages/${encodeURIComponent(id)}.json`, base), { signal });
      if (!response.ok) throw new Error('Không tải được trang');
      data = await response.json();
      if ((data.page?.id ?? data.page?.kind) !== id) throw new Error('Dữ liệu trang không hợp lệ');
      if (data.math) await loadMath(base);
    }
    if (!signal.aborted) {
      cache.delete(id);
      cache.set(id, data);
      if (cache.size > 8) cache.delete(cache.keys().next().value);
    }
    return data;
  }

  async function navigate(url, entry, fromHistory) {
    request?.abort();
    const controller = new AbortController();
    request = controller;
    const changedPage = current.url.pathname !== url.pathname;
    let data;
    try {
      if (changedPage) data = await fetchPage(routeIds.get(url.pathname), controller.signal);
    } catch {
      if (controller.signal.aborted) return;
      if (fromHistory) location.replace(url.href);
      else location.assign(url.href);
      return;
    }
    if (controller.signal.aborted) return;

    positions.set(current.entry, { left: scrollX, top: scrollY });
    if (fromHistory && !history.state?.courseEntry) {
      history.replaceState({ ...history.state, courseEntry: entry }, '');
    } else if (!fromHistory && url.href !== location.href) {
      history.pushState({ courseEntry: entry }, '', url);
    }
    current = { url, entry };
    document.querySelector('.search-dialog[open]')?.close();
    if (data) {
      document.title = data.title;
      render(data);
    }

    const target = hashTarget(url.hash);
    reveal(target);
    focusContent(target ?? document.querySelector('#noi-dung'));
    const previousPosition = fromHistory && positions.get(entry);
    if (previousPosition) scrollTo(previousPosition);
    else if (target) target.scrollIntoView();
    else scrollTo(0, 0);
  }

  function follow(event) {
    if (event.defaultPrevented || event.button !== 0 || event.altKey || event.ctrlKey
      || event.metaKey || event.shiftKey) return;
    const link = event.target instanceof Element && event.target.closest('a[href]');
    if (!link || link.hasAttribute('download') || (link.target && link.target !== '_self')) return;
    let url;
    try { url = new URL(link.getAttribute('href'), current.url); } catch { return; }
    if (url.origin !== base.origin || !routeIds.has(url.pathname)) return;
    event.preventDefault();
    const entry = url.href === location.href ? current.entry : makeEntry();
    void navigate(url, entry, false);
  }

  function restore(event) {
    const url = new URL(location.href);
    if (routeIds.has(url.pathname)) void navigate(url, event.state?.courseEntry ?? makeEntry(), true);
  }

  document.addEventListener('click', follow);
  window.addEventListener('popstate', restore);
  return () => {
    request?.abort();
    history.scrollRestoration = previousRestoration;
    document.removeEventListener('click', follow);
    window.removeEventListener('popstate', restore);
  };
}
