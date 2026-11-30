import path from 'node:path';
import GithubSlugger from 'github-slugger';
import { unified } from 'unified';
import remarkRehype from 'remark-rehype';
import rehypeKatex from 'rehype-katex';
import rehypeHighlight from 'rehype-highlight';
import rehypeStringify from 'rehype-stringify';
import { plain } from './catalog.mjs';
import { fold } from './search-utils.mjs';

export const vercelBuild = process.argv.includes('--vercel');

export function href(from, to) {
  const [target, fragment] = to.split('#');
  const hash = fragment ? `#${fragment}` : '';
  if (vercelBuild) return (target.replace(/\/$/, '') || '/') + hash;
  const relative = path.posix.relative(from, target) || './';
  return `${relative}${relative !== './' && target.endsWith('/') ? '/' : ''}${hash}`;
}

function walk(node, fn) {
  fn(node);
  for (const child of node.children ?? []) walk(child, fn);
}

const element = (tagName, properties, children) => ({ type: 'element', tagName, properties, children });
const text = (value) => ({ type: 'text', value });

export function prepareLesson(lesson) {
  const slugger = new GithubSlugger();
  lesson.headings = [];
  walk(lesson.tree, (node) => {
    if (node.type !== 'heading') return;
    const title = plain(node);
    const id = slugger.slug(title) || slugger.slug('muc');
    node.data = { hProperties: { id } };
    lesson.headings.push({ title, id, depth: node.depth });
  });
}

const toHtml = unified().use(remarkRehype);
const highlight = unified().use(rehypeHighlight, { plainText: ['text', 'plaintext', 'output'] });
const format = unified().use(rehypeKatex, { trust: false }).use(() => (_, file) => {
  const errors = file.messages.filter((message) => message.source === 'rehype-katex');
  if (errors.length) {
    const details = errors.map((error) => `${error.name} — ${error.cause?.message ?? error.reason}`);
    throw new Error(details.join('\n'));
  }
}).use(rehypeStringify);

export async function renderLesson(lesson, documents, asset) {
  const tree = await toHtml.run(lesson.tree);
  const codeByOffset = new Map();
  walk(lesson.tree, (node) => {
    if (node.type === 'code') codeByOffset.set(node.position.start.offset, node);
  });
  const images = [];

  function resolve(raw) {
    if (/^(?:https?:|mailto:|tel:|\/\/)/i.test(raw)) return raw;
    if (/^[a-z]+:/i.test(raw)) throw new Error(`Giao thức không được hỗ trợ: ${raw}`);
    const hashIndex = raw.indexOf('#');
    const file = decodeURIComponent(hashIndex === -1 ? raw : raw.slice(0, hashIndex));
    const fragment = hashIndex === -1 ? '' : decodeURIComponent(raw.slice(hashIndex + 1));
    const targetFile = file ? path.posix.normalize(path.posix.join(path.posix.dirname(lesson.file), file)) : lesson.file;
    const target = documents.get(targetFile);
    if (!target) {
      if (fragment || !/^bai_hoc\/.+\.(png|jpe?g|webp|gif|avif)$/i.test(targetFile)) throw new Error(`Đích chưa được xuất bản: ${raw}`);
      return href(lesson.url, asset(targetFile));
    }
    if (fragment && !target.ids?.has(fragment)) throw new Error(`Không tìm thấy fragment ${raw}`);
    return targetFile === lesson.file && fragment ? `#${encodeURIComponent(fragment)}` : href(lesson.url, target.url + (fragment ? `#${encodeURIComponent(fragment)}` : ''));
  }

  walk(tree, (node) => {
    try {
      const mathCode = node.tagName === 'pre' && node.children[0];
      if (mathCode?.properties?.className?.includes('language-math')) mathCode.position ??= node.position;
      if (node.tagName === 'a' && node.properties.href) node.properties.href = resolve(node.properties.href);
      if (node.tagName === 'img') {
        node.properties.src = resolve(node.properties.src);
        node.properties.loading = 'lazy';
        node.properties.decoding = 'async';
        images.push(node);
      }
    } catch (error) {
      throw new Error(`${lesson.file}:${node.position?.start.line ?? '?'} — ${error.message}`);
    }
  });

  const highlighted = await highlight.run(tree);
  const firstHeading = lesson.headings[0];
  highlighted.children = highlighted.children.filter((node) => node.properties?.id !== firstHeading.id);

  function wrap(parent) {
    let section = '';
    let preceding = '';
    parent.children = parent.children.map((node) => {
      if (node.type !== 'element') return node;
      if (/^h[2-6]$/.test(node.tagName)) {
        section = plain(node);
        preceding = section;
      }
      if (node.tagName === 'p') preceding = plain(node);
      if (node.tagName === 'table') return element('div', { className: ['scroll-table'], tabIndex: 0, role: 'region', ariaLabel: 'Bảng dữ liệu' }, [node]);
      const source = node.tagName === 'pre' && codeByOffset.get(node.position?.start.offset);
      if (source) {
        const language = source.lang || 'text';
        const isText = /^(text|plaintext|output)$/i.test(language);
        const label = isText && /^(?:\s*)(?:kết quả (?:mẫu|mong đợi)|đầu ra mẫu|output mẫu)/i.test(preceding) ? 'Kết quả mẫu' : language;
        const name = !isText && /^(?:\d+\.\s*)?Ô\s+\d+/i.test(section) ? ` · ${section}` : '';
        preceding = '';
        node.properties = { ...node.properties, tabIndex: 0, ariaLabel: `Khối ${label}` };
        return element('div', { className: ['code-block'] }, [
          element('div', { className: ['code-bar'] }, [
            element('span', {}, [text(label + name)]),
            element('button', { type: 'button', hidden: true, dataCopy: JSON.stringify(source.value) }, [text('Sao chép')]),
          ]),
          node,
        ]);
      }
      if (node.children?.length) wrap(node);
      return node;
    });
  }
  wrap(highlighted);
  for (const image of images) {
    const img = { ...image };
    Object.assign(image, element('a', { href: img.properties.src, className: ['figure-link'] }, [img]));
  }

  const children = highlighted.children;
  for (let i = children.length - 1; i >= 0; i--) {
    const heading = children[i];
    const level = Number(heading.tagName?.match(/^h([2-6])$/)?.[1]);
    if (!level) continue;
    const headingText = fold(plain(heading)).replace(/^[^a-z]*/, '');
    if (!/^(?:dap an\b|mot loi giai$|loi giai (?:thuc hanh|bai tap)\b)/.test(headingText)) continue;
    const next = children.findIndex((item, index) => index > i && (
      Number(item.tagName?.match(/^h([2-6])$/)?.[1]) <= level || Number(item.properties?.dataAnswerLevel) <= level
    ));
    const segment = children.splice(i, next === -1 ? children.length - i : next - i);
    children.splice(i, 0, element('details', { className: ['answer'], dataAnswerLevel: level }, [
      element('summary', {}, [segment[0]]), ...segment.slice(1),
    ]));
  }

  const math = await format.run(highlighted, { path: lesson.file });
  walk(math, (node) => {
    if (node.properties?.className?.includes('katex-display')) {
      node.properties.tabIndex = 0;
      node.properties.ariaLabel = 'Công thức';
    }
  });
  return format.stringify(math);
}
