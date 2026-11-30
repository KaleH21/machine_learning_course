import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createHash } from 'node:crypto';
import { cp, copyFile, mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { createRequire } from 'node:module';
import { loadCatalog, stages } from './catalog.mjs';
import { normalizeCode } from './search-utils.mjs';
import { prepareLesson, renderLesson, vercelBuild } from './markdown.mjs';
import { Home, Roadmap, Lesson, Projects, Resources, roadmapUrl, projectsUrl, resourcesUrl } from './pages.jsx';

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

const pages = new Map();
function page(url, view) {
  pages.set(url, `<!doctype html>${renderToStaticMarkup(view)}`);
}

page('/', <Home catalog={catalog} />);
page(roadmapUrl, <Roadmap catalog={catalog} />);
page(projectsUrl, <Projects catalog={catalog} />);
page(resourcesUrl, <Resources catalog={catalog} pdfs={pdfs} books={books} />);
for (const lesson of catalog.published) {
  const content = await renderLesson(lesson, documents, asset);
  page(lesson.url, <Lesson catalog={catalog} lesson={lesson} content={content} pdf={pdfs.get(lesson.id)} />);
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
for (const [source, url] of assets) {
  const dest = path.join(output, decodeURIComponent(url));
  await mkdir(path.dirname(dest), { recursive: true });
  await copyFile(source, dest);
}
for (const file of ['style.css', 'client.mjs', 'search.mjs', 'search-utils.mjs']) {
  await write(`/assets/${file}`, await readFile(new URL(`./${file}`, import.meta.url)));
}
if ([...pages.values()].some((html) => html.includes('class="katex'))) {
  const katex = path.dirname(require.resolve('katex/dist/katex.min.css'));
  const dest = path.join(output, 'assets/katex');
  await mkdir(dest, { recursive: true });
  await copyFile(path.join(katex, 'katex.min.css'), path.join(dest, 'katex.min.css'));
  await cp(path.join(katex, 'fonts'), path.join(dest, 'fonts'), { recursive: true });
}
const index = catalog.published.map((lesson) => ({ id: lesson.id, code: lesson.code, title: lesson.title, group: lesson.group.title }));
await write('/assets/lesson-index.json', JSON.stringify(index));
const stageIndex = Object.fromEntries(stages.map((stage) => [stage.id, catalog.published.filter((lesson) => lesson.group.stage === stage).map((lesson) => lesson.id)]));
const lessonSuffix = vercelBuild ? '' : '/';
await write('/assets/stage-index.mjs', `export const lessonSuffix = ${JSON.stringify(lessonSuffix)};\nexport default ${JSON.stringify(stageIndex)};\n`);
console.log(`Đã dựng ${pages.size} trang, ${catalog.published.length} bài đã xuất bản, ${catalog.lessons.length - catalog.published.length} mục chưa có bài.`);
