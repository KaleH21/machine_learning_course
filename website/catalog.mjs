import { readdir, readFile } from 'node:fs/promises';
import path from 'node:path';
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import { normalizeCode } from './search-utils.mjs';

export const stages = [
  { id: 'nen-tang', name: 'Nền tảng', range: 'Giai đoạn 0–3' },
  { id: 'computer-vision', name: 'Computer Vision', range: 'CV1–CV7' },
  { id: 'nlp', name: 'NLP', range: 'NLP1–NLP4' },
  { id: 'trien-khai', name: 'Triển khai', range: 'C.1–C.9' },
];

export const parser = unified().use(remarkParse).use(remarkGfm).use(remarkMath, { singleDollarTextMath: false });
export const plain = (node) => node.value ?? node.alt ?? node.children?.map(plain).join('') ?? '';

const foundationOutcomes = {
  '1.12': 'Báo cáo EDA giá nhà, tập huấn luyện đã làm sạch và bài EDA tự làm với dữ liệu Titanic.',
  '2.19': 'Mô hình dự đoán giá nhà và chấm điểm tín dụng, kèm kết quả trên tập test, phân tích lỗi và ví dụ dự đoán.',
  '3.13': 'Notebook phân loại MNIST, CSV thí nghiệm, checkpoint PyTorch và kết quả đánh giá.',
};

async function markdown(file) {
  const source = await readFile(file, 'utf8');
  return { file, source, tree: parser.parse(source) };
}

function lessonTitle(document) {
  const titles = document.tree.children.filter((node) => node.type === 'heading' && node.depth === 1);
  if (titles.length !== 1 || !plain(titles[0]).trim()) throw new Error(`Cần đúng một H1 có nội dung trong ${document.file}`);
  return plain(titles[0]);
}

function makeLesson(document, id, code, group) {
  return { ...document, id, code, group, title: lessonTitle(document), url: `/bai-hoc/${id}/` };
}

export async function loadCatalog() {
  const roadmap = await markdown('lo_trinh.md');
  const detail = await markdown('bai_hoc/giai_doan_3/lo_trinh_giai_doan_3.md');
  const files = (await readdir('bai_hoc', { recursive: true })).map((file) => file.replaceAll('\\', '/'));
  const byCode = new Map();
  for (const file of files.sort()) {
    const match = path.basename(file).match(/^bai_((?:(?:cv|nlp)?\d+|c)\.\d+)(?:_[^/]+)?\.md$/i);
    if (!match) continue;
    const code = normalizeCode(match[1]);
    if (byCode.has(code)) throw new Error(`Trùng mã bài ${code}:\n${byCode.get(code)}\n${file}`);
    byCode.set(code, `bai_hoc/${file}`);
  }

  const overview = roadmap.tree.children.find((node) => node.type === 'table');
  const sectionRows = new Map();
  const supplemental = [];
  let section;
  for (const node of roadmap.tree.children) {
    if (node.type === 'heading') section = plain(node);
    if (node.type === 'table' && /^CV[1-7]$/i.test(section)) sectionRows.set(section.toLowerCase(), node.children.slice(1));
    if (node.type === 'paragraph' && section === 'Kiểm tra đầu ra nền tảng chung') {
      supplemental.push(...node.children.filter((child) => child.type === 'link' && child.url.startsWith('bai_hoc/')));
    }
  }
  if (!overview || supplemental.length !== 1) throw new Error('Thiếu bảng tổng quan hoặc bài kiểm tra đầu ra trong lo_trinh.md');

  const groups = [];
  for (const row of overview.children.slice(1)) {
    const [label, countCell, list, skills, project] = row.children;
    const title = plain(label.children.find((node) => node.type === 'strong'));
    const id = title.split('.')[0].toLowerCase();
    const stage = stages[id.startsWith('cv') ? 1 : id.startsWith('nlp') ? 2 : id === 'c' ? 3 : 0];
    const group = { id: stage === stages[0] ? `giai-doan-${id}` : id, title, stage, schedule: plain(label).slice(title.length).trim(), skills: plain(skills), project: plain(project), lessons: [] };
    const cvRows = sectionRows.get(id);
    const entries = cvRows ? cvRows.map(({ children: [code, name, sessions, outcome] }) => ({
      code: plain(code), title: plain(name), sessions: Number(plain(sessions)), outcome: plain(outcome),
    })) : plain(list).split(/<br\s*\/?>/i).map((item) => {
      const match = item.trim().match(/^(\S+)\s+(.+)\s+\((\d+)\)$/);
      if (!match) throw new Error(`Không đọc được đề cương ${title}: ${item}`);
      const [, code, name, sessions] = match;
      return { code, title: name, sessions: Number(sessions) };
    });
    if (entries.length !== Number(plain(countCell))) throw new Error(`Số bài trong ${title} không khớp bảng tổng quan`);

    group.sessions = entries.reduce((sum, entry) => sum + entry.sessions, 0);
    for (const entry of entries) {
      const code = normalizeCode(entry.code);
      if (!code || groups.some((other) => other.lessons.some((lesson) => lesson.id === code)) || group.lessons.some((lesson) => lesson.id === code)) {
        throw new Error(`Mã không hợp lệ hoặc bị lặp trong lộ trình: ${entry.code}`);
      }
      const file = byCode.get(code);
      const lesson = file ? makeLesson(await markdown(file), code, entry.code, group) : { ...entry, id: code, group };
      lesson.sessions = entry.sessions;
      lesson.project = /project|đồ án/i.test(entry.title);
      lesson.outcome = entry.outcome || foundationOutcomes[code] || (lesson.project && group.project !== '—' ? group.project : '');
      group.lessons.push(lesson);
      if (code === '3.13') {
        const assessment = makeLesson(await markdown(supplemental[0].url), 'kiem-tra-dau-ra-nen-tang', '', group);
        group.lessons.push(assessment);
      }
    }
    groups.push(group);
  }

  const lessons = groups.flatMap((group) => group.lessons);
  const published = lessons.filter((lesson) => lesson.url);
  const project = published.find((lesson) => lesson.id === '3.13');
  const assessment = published.find((lesson) => lesson.id === 'kiem-tra-dau-ra-nen-tang');
  const intro = published.find((lesson) => lesson.id === '0.1');
  if (!intro || !project || !assessment) throw new Error('Thiếu bài 0.1, Project 3.13 hoặc bài kiểm tra đầu ra');
  const learningPath = detail.tree.children.find((node) => node.type === 'code' && node.value.includes('mini_nn'));
  if (!learningPath) throw new Error('Thiếu bản đồ phụ thuộc Giai đoạn 3');
  return { groups, lessons, published, intro, project, assessment };
}
