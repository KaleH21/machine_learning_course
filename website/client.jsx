import React, { useLayoutEffect } from 'react';
import { flushSync } from 'react-dom';
import { hydrateRoot } from 'react-dom/client';
import { restoreCatalog } from './catalog-data.mjs';
import { App, roadmapUrl, projectsUrl, resourcesUrl } from './pages.jsx';
import { startNavigation } from './navigation.mjs';

const root = document.getElementById('app');
const catalog = restoreCatalog(COURSE_CATALOG);
const base = new URL('../', import.meta.url);
const routes = [
  ['/', 'home'], [roadmapUrl, 'roadmap'], [projectsUrl, 'projects'], [resourcesUrl, 'resources'],
  ...catalog.published.map(({ url, id }) => [url, id]),
];
const initial = {
  page: JSON.parse(document.getElementById('page-data').textContent),
  content: root.querySelector('.lesson-content')?.innerHTML,
  title: document.title,
  math: Boolean(document.querySelector('link[data-lesson-math]')),
};

function Website({ data }) {
  useLayoutEffect(() => startNavigation(base, routes, initial, (next) => {
    flushSync(() => app.render(<Website data={next} />));
  }), []);

  return <App catalog={catalog} page={data.page} content={data.content} />;
}

const app = hydrateRoot(root, <Website data={initial} />);
