import React from 'react';
import { renderToString } from 'react-dom/server';
import { createHash } from 'node:crypto';
import { cp, copyFile, mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { loadCatalog } from './catalog.mjs';
import { serializeCatalog } from './catalog-data.mjs';
import { stages } from './stages.mjs';
import { normalizeCode } from './search-utils.mjs';
import { prepareLesson, renderLesson } from './markdown.mjs';
import { href, vercelBuild } from './links.mjs';
import { App, roadmapUrl, projectsUrl, resourcesUrl } from './pages.jsx';
import { themeKey } from './site-state.jsx';

const require = createRequire(import.meta.url);
const manifest = JSON.parse(await readFile(new URL('./resources.json', import.meta.url), 'utf8'));
const catalog = await loadCatalog();
const assets = new Map();
const documents = new Map();
const pdfs = new Map();
const hash = (content) => createHash('sha256').update(content).digest('hex');

function asset(file) {
  const url = `/tai-nguyen/${file.split('/').map(encodeURIComponent).join('/')}`;
  assets.set(file, url);
  return url;
}

documents.set('lo_trinh.md', { url: roadmapUrl, ids: new Set(['chon-huong-hoc', ...stages.map((stage) => stage.id), ...catalog.groups.map((group) => group.id)]) });
for (const lesson of catalog.published) {
  prepareLesson(lesson);
  documents.set(lesson.file, { url: lesson.url, ids: new Set(lesson.headings.map(({ id }) => id)) });
}

async function readPdf(file) {
  try {
    const data = await readFile(file);
    if (data.subarray(0, 5).toString() === '%PDF-') return data;
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
}

const books = [];
for (const book of manifest.books) {
  if (!await readPdf(book.file)) continue;
  const url = asset(book.file);
  documents.set(book.file, { url });
  books.push({ ...book, url });
}
for (const entry of manifest.lessonPdfs) {
  const lesson = catalog.published.find((item) => item.id === normalizeCode(entry.code));
  const data = await readPdf(entry.file);
  if (!lesson || !data || hash(data) !== entry.pdfSha256) continue;
  const current = entry.sourceSha256 === hash(await readFile(lesson.file));
  if (!current && !entry.olderVersion) continue;
  const resource = { url: asset(entry.file), label: current ? 'Tải PDF' : 'PDF bản cũ', version: current ? '' : entry.olderVersion };
  documents.set(entry.file, resource);
  pdfs.set(lesson.id, resource);
}

const client = await build({
  entryPoints: [fileURLToPath(new URL('./client.jsx', import.meta.url))],
  bundle: true,
  format: 'esm',
  minify: true,
  write: false,
  define: {
    'process.env.NODE_ENV': '"production"',
    'process.argv': JSON.stringify(vercelBuild ? ['--vercel'] : []),
    COURSE_CATALOG: JSON.stringify(serializeCatalog(catalog)),
  },
});
const clientBundle = client.outputFiles[0].contents;
const clientUrl = `/assets/client-${hash(clientBundle).slice(0, 12)}.mjs`;
const pages = new Map();
const pageData = new Map();
let hasMath = false;
function page(url, data, { title, content } = {}) {
  const math = Boolean(content?.includes('class="katex'));
  const documentTitle = title ? `${title} | Machine Learning` : 'Giáo trình Machine Learning';
  hasMath ||= math;
  const state = JSON.stringify(data).replaceAll('<', '\\u003c');
  const document = <html lang="vi" data-theme="system" data-theme-key={themeKey}>
    <head>
      <meta charSet="utf-8" />
      <meta name="viewport" content="width=device-width, initial-scale=1" />
      <meta name="theme-color" content="#f8f9fc" />
      <title>{documentTitle}</title>
      <script>{`try {
        const root = document.documentElement;
        const theme = localStorage.getItem(root.dataset.themeKey);
        if (theme === 'light' || theme === 'dark') root.dataset.theme = theme;
      } catch {}`}</script>
      <link rel="stylesheet" href={href(url, '/assets/style.css')} />
      {math && <link rel="stylesheet" data-lesson-math href={href(url, '/assets/katex/katex.min.css')} />}
      <script type="module" src={href(url, clientUrl)}></script>
    </head>
    <body>
      <div id="app"><App catalog={catalog} page={data} content={content} /></div>
      <script id="page-data" type="application/json" dangerouslySetInnerHTML={{ __html: state }} />
    </body>
  </html>;
  pages.set(url, `<!doctype html>${renderToString(document)}`);
  pageData.set(data.id ?? data.kind, { page: data, content, title: documentTitle, math });
}

page('/', { kind: 'home' });
page(roadmapUrl, { kind: 'roadmap' }, { title: 'Lộ trình' });
page(projectsUrl, { kind: 'projects' }, { title: 'Dự án' });
page(resourcesUrl, { kind: 'resources', pdfs: [...pdfs], books }, { title: 'Tài liệu' });
for (const lesson of catalog.published) {
  const content = await renderLesson(lesson, documents, asset);
  const { id, headings, title } = lesson;
  page(lesson.url, { kind: 'lesson', id, headings, pdf: pdfs.get(id) }, { title, content });
}
for (const file of assets.keys()) await readFile(file);

const output = path.resolve('dist');
await rm(output, { recursive: true, force: true });
async function write(url, data) {
  const file = path.join(output, decodeURIComponent(url));
  await mkdir(path.dirname(file), { recursive: true });
  await writeFile(file, data);
}
for (const [url, html] of pages) await write(`${url}index.html`, html);
for (const [id, data] of pageData) await write(`/assets/pages/${id}.json`, JSON.stringify(data));
for (const [source, url] of assets) {
  const dest = path.join(output, decodeURIComponent(url));
  await mkdir(path.dirname(dest), { recursive: true });
  await copyFile(source, dest);
}
await write('/assets/style.css', await readFile(new URL('./style.css', import.meta.url)));
await write(clientUrl, clientBundle);
if (hasMath) {
  const katex = path.dirname(require.resolve('katex/dist/katex.min.css'));
  const dest = path.join(output, 'assets/katex');
  await mkdir(dest, { recursive: true });
  await copyFile(path.join(katex, 'katex.min.css'), path.join(dest, 'katex.min.css'));
  await cp(path.join(katex, 'fonts'), path.join(dest, 'fonts'), { recursive: true });
}
const index = catalog.published.map((lesson) => ({ id: lesson.id, code: lesson.code, title: lesson.title, group: lesson.group.title }));
await write('/assets/lesson-index.json', JSON.stringify(index));
console.log(`Đã dựng ${pages.size} trang, ${catalog.published.length} bài đã xuất bản, ${catalog.lessons.length - catalog.published.length} mục chưa có bài.`);
