import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { existsSync } from 'node:fs';
import { cp, mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { once } from 'node:events';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';
import { promisify } from 'node:util';
import { chromium } from 'playwright-core';
import { parser } from './catalog.mjs';
import { normalizeCode } from './search-utils.mjs';
import { preview } from './serve.mjs';

const require = createRequire(import.meta.url);
const run = promisify(execFile);
const storageKey = 'machine-learning-course:progress:v1';
const executablePath = process.env.BROWSER_PATH || [
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  '/usr/bin/chromium', '/usr/bin/google-chrome',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
].find(existsSync);
const browser = await chromium.launch({ executablePath });
const servers = [];

async function serve(directory, options) {
  const server = preview(directory, options);
  servers.push(server);
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  return `http://127.0.0.1:${server.address().port}`;
}

async function open(page, base, route) {
  const response = await page.goto(base + route);
  if (response) assert.equal(response.status(), 200, route);
  assert.equal(page.url(), base + route);
}

async function follow(page, link) {
  const destination = await link.evaluate((anchor) => anchor.href);
  await link.click();
  await page.waitForURL(destination);
}

async function checkCode(page, file) {
  const original = parser.parse(await readFile(file, 'utf8'));
  const blocks = [];
  const collect = (node) => {
    if (node.type === 'code') blocks.push(node.value);
    node.children?.forEach(collect);
  };
  collect(original);
  assert.ok(blocks.length > 0);
  const rendered = await page.locator('[data-copy]').evaluateAll((buttons) => buttons.map((button) => JSON.parse(button.dataset.copy)));
  assert.deepEqual(rendered, blocks, file);
  return blocks;
}

const base = await serve('dist');
let temp;
try {
  assert.equal(normalizeCode('2.05'), normalizeCode('2.5'));
  assert.notEqual(normalizeCode('2.1'), normalizeCode('2.10'));
  assert.equal(normalizeCode('CV01.05'), normalizeCode('cv1.5'));
  const context = await browser.newContext({ viewport: { width: 1365, height: 900 }, permissions: ['clipboard-read', 'clipboard-write'] });
  const page = await context.newPage();
  const requests = [];
  const errors = [];
  page.on('request', (request) => requests.push(request.url()));
  page.on('pageerror', (error) => errors.push(error.message));
  await open(page, base, '/');
  assert.equal(await page.evaluate(() => document.compatMode), 'CSS1Compat');
  assert.ok(!requests.some((url) => /lesson-index\.json|assets\/search\.mjs/.test(url)));
  await page.getByRole('button', { name: 'Tìm bài', exact: true }).waitFor();
  await page.evaluate(() => { window.testHeader = document.querySelector('.site-header'); });
  const { promise: pendingPage, resolve: releasePage } = Promise.withResolvers();
  await page.route('**/assets/pages/0.1.json', async (route) => {
    await pendingPage;
    await route.continue();
  }, { times: 1 });
  try {
    await Promise.all([
      page.waitForRequest('**/assets/pages/0.1.json'),
      page.getByRole('link', { name: 'Bắt đầu học' }).click(),
    ]);
    assert.equal(page.url(), `${base}/`);
    assert.match(await page.locator('h1').innerText(), /Học Machine\s+Learning/);
  } finally {
    releasePage();
  }
  await page.waitForURL(`${base}/bai-hoc/0.1/`);
  assert.ok(await page.evaluate(() => window.testHeader === document.querySelector('.site-header')));
  assert.match(page.url(), /\/bai-hoc\/0\.1\/$/);
  await page.evaluate(() => scrollTo(0, 320));
  const readingPosition = await page.evaluate(() => scrollY);
  await page.evaluate(() => document.querySelector('a[rel="next"]').click());
  await page.waitForURL(`${base}/bai-hoc/0.2/`);
  assert.match(page.url(), /\/bai-hoc\/0\.2\/$/);
  assert.equal(await page.evaluate(() => scrollY), 0);
  await page.goBack();
  await page.waitForFunction(() => document.title.startsWith('Bài 0.1 '));
  assert.equal(await page.evaluate(() => scrollY), readingPosition);
  await page.goForward();
  await page.waitForFunction(() => document.title.startsWith('Bài 0.2 '));
  assert.ok(await page.evaluate(() => window.testHeader === document.querySelector('.site-header')));
  console.log('Qua chuyển trang mạng chậm, giữ nguyên header và khôi phục vị trí đọc khi quay lại.');
  await open(page, base, '/lo-trinh/#giai-doan-3');
  await follow(page, page.locator('#giai-doan-3 .lesson-rows a[href$="3.13/"]'));
  assert.match(page.url(), /\/3\.13\/$/);
  await follow(page, page.locator('a[rel="next"]'));
  assert.match(page.url(), /kiem-tra-dau-ra-nen-tang\/$/);
  assert.equal(await page.getByRole('heading', { level: 1 }).count(), 1);
  assert.equal(await page.locator('.answer').first().getAttribute('open'), null);
  const deep = await page.locator('.answer h3').first().getAttribute('id');
  await open(page, base, `/bai-hoc/kiem-tra-dau-ra-nen-tang/#${encodeURIComponent(deep)}`);
  assert.ok(await page.evaluate((id) => document.getElementById(id).closest('details').open, deep));
  await follow(page, page.locator('.lesson-pagination').getByRole('link', { name: 'Chọn hướng học' }));
  assert.match(page.url(), /#chon-huong-hoc$/);
  const branches = await page.locator('.branch-card').evaluateAll((cards) => cards.map((card) => card.getBoundingClientRect().top));
  assert.equal(branches[0], branches[1]);
  await follow(page, page.getByRole('link', { name: 'Bắt đầu Computer Vision' }));
  assert.match(page.url(), /\/cv1\.1\/$/);
  await follow(page, page.locator('a[rel="next"]'));
  await page.getByRole('button', { name: 'Đánh dấu hoàn thành', exact: true }).click();
  await page.reload();
  await page.getByRole('button', { name: 'Bỏ đánh dấu hoàn thành', exact: true }).waitFor();
  await open(page, base, '/lo-trinh/#chon-huong-hoc');
  assert.match(await page.getByRole('link', { name: 'Tiếp tục Computer Vision' }).getAttribute('href'), /cv1\.2\/$/);
  assert.match(await page.locator('.branch-card [data-progress="computer-vision"]').innerText(), /1\/63 bài đã xuất bản/);
  await follow(page, page.getByRole('link', { name: 'Bắt đầu NLP' }));
  assert.match(page.url(), /\/nlp1\.1\/$/);
  await open(page, base, '/lo-trinh/#nlp');
  assert.equal(await page.locator('#nlp .lesson-rows a').count(), 23);
  assert.equal(await page.locator('#nlp2 .lesson-rows a').count(), 7);
  assert.equal(await page.locator('#nlp3 .lesson-rows a').count(), 8);
  assert.equal(await page.locator('#trien-khai .lesson-rows a').count(), 0);
  assert.match(await page.locator('#nlp [data-progress]').innerText(), /0\/23 bài đã xuất bản\s+21 bài chưa có nội dung/);
  assert.equal(await page.locator('#nlp .stage-group').count(), 6);
  assert.equal(await page.locator('#nlp .lesson-rows li').count(), 44);
  assert.match(await page.locator('#nlp6').innerText(), /NLP6\.7\s+Đồ án tổng hợp NLP/);
  await page.reload();
  await follow(page, page.getByRole('link', { name: 'Tiếp tục Computer Vision' }));
  assert.match(page.url(), /cv1\.2\/$/);
  await page.getByRole('button', { name: 'Bỏ đánh dấu hoàn thành' }).click();
  await page.getByRole('button', { name: 'Đánh dấu hoàn thành', exact: true }).waitFor();
  await open(page, base, '/bai-hoc/cv7.8/');
  assert.match(await page.getByRole('link', { name: 'Tiếp tục NLP', exact: true }).getAttribute('href'), /nlp1\.1\/$/);
  await follow(page, page.getByRole('link', { name: 'Xem chặng Triển khai' }));
  assert.match(page.url(), /#trien-khai$/);
  await open(page, base, '/bai-hoc/cv4.7/');
  const cv5 = page.locator('.lesson-content a[href$="#cv5"]').first();
  await follow(page, cv5);
  assert.match(page.url(), /\/lo-trinh\/#cv5$/);
  assert.equal(await page.locator(':focus').getAttribute('id'), 'cv5');
  console.log('Qua luồng 0.1 → MNIST → kiểm tra → chọn nhánh, tiến độ CV và NLP, chặng trống và liên kết #cv5.');

  await page.route('**/lesson-index.json', async (route) => {
    await new Promise((resolve) => setTimeout(resolve, 450));
    await route.fulfill({ status: 503 });
  }, { times: 1 });
  await page.getByRole('button', { name: 'Tìm bài', exact: true }).click();
  await page.getByText('Đang tải danh mục bài học…').waitFor();
  await page.getByText(/Không tải được danh mục/).waitFor();
  await page.getByRole('button', { name: 'Thử lại' }).click();
  const search = page.getByRole('searchbox', { name: 'Tìm bài' });
  const first = page.locator('.search-results a').first();
  for (const query of ['2.5', '2.05', 'danh gia phan loai']) {
    await search.fill(query);
    await first.waitFor();
    assert.match(await first.getAttribute('href'), /\/2\.5\/$/);
  }
  await search.fill('kiem tra dau ra');
  assert.match(await first.getAttribute('href'), /kiem-tra-dau-ra-nen-tang\/$/);
  await search.fill('khongton tai123');
  await page.getByText('Không có kết quả.', { exact: true }).waitFor();
  await search.press('Escape');
  await page.locator('dialog').waitFor({ state: 'hidden' });
  assert.ok(await page.getByRole('button', { name: 'Tìm bài' }).evaluate((button) => button === document.activeElement));
  console.log('Qua tìm kiếm tải theo yêu cầu, trạng thái tải/lỗi/rỗng, mã chuẩn hóa và tiếng Việt không dấu.');

  await open(page, base, '/bai-hoc/cv3.8/');
  assert.ok(await page.locator('.katex-display math').count());
  assert.ok(await page.locator('p > .katex .katex-mathml math').count());
  assert.equal(await page.locator('.katex-error').count(), 0);
  await open(page, base, '/bai-hoc/3.9/');
  const colab = await checkCode(page, 'bai_hoc/giai_doan_3/bai_3.09_pytorch_training_loop.md');
  assert.ok(colab.length > 3);
  const copy = page.locator('[data-copy]:visible').first();
  const sourceCode = JSON.parse(await copy.getAttribute('data-copy'));
  await copy.click();
  await page.getByRole('button', { name: 'Đã sao chép', exact: true }).waitFor();
  assert.equal((await page.evaluate(() => navigator.clipboard.readText())).replaceAll('\r\n', '\n'), sourceCode.replaceAll('\r\n', '\n'));
  await open(page, base, '/bai-hoc/2.19/');
  await checkCode(page, 'bai_hoc/giai_doan_2/bai_2.19_project_1.md');
  await page.locator('.lesson-content').getByRole('heading', { name: 'Lời giải tham khảo A1' }).waitFor();
  await open(page, base, '/tai-lieu/');
  assert.match(await page.getByRole('link', { name: 'PDF bản cũ' }).getAttribute('href'), /2\.05.*\.pdf$/);
  for (const link of await page.locator('.resource-section a[href$=".pdf"]').evaluateAll((links) => links.map((item) => item.href))) {
    const pdf = await fetch(link, { method: 'HEAD' });
    assert.equal(pdf.status, 200);
    assert.equal(pdf.headers.get('content-type'), 'application/pdf');
  }
  await open(page, base, '/bai-hoc/2.5/');
  assert.equal(await page.getByRole('link', { name: 'PDF bản cũ' }).count(), 1);
  assert.equal(await page.getByRole('link', { name: 'Tải PDF', exact: true }).count(), 0);
  await open(page, base, '/bai-hoc/3.4/');
  assert.equal(await page.locator('.lesson-meta a').count(), 0);
  assert.deepEqual(errors, []);
  console.log('Qua công thức KaTeX, đối chiếu mã Colab/Project, clipboard, lời giải A1 và tải PDF.');

  await page.locator('.theme-picker summary').click();
  assert.equal(await page.locator('.theme-options button:visible').count(), 3);
  await page.getByRole('heading', { level: 1 }).click();
  assert.equal(await page.locator('.theme-options button:visible').count(), 0);
  const phone = await browser.newPage({ viewport: { width: 320, height: 720 }, colorScheme: 'light' });
  await open(phone, base, '/');
  const picker = phone.locator('.theme-picker');
  const toggle = picker.locator('summary');
  const modes = phone.getByRole('group', { name: 'Chế độ giao diện' });
  const activeMode = () => modes.getByRole('button', { pressed: true });
  const background = () => phone.locator('html').evaluate((element) => getComputedStyle(element).backgroundColor);
  assert.equal(await picker.locator('button:visible').count(), 0);
  await toggle.focus();
  await phone.keyboard.press('Enter');
  assert.equal(await activeMode().innerText(), 'Hệ thống');
  await toggle.press('Escape');
  assert.ok(await toggle.evaluate((element) => !element.parentElement.open && element === document.activeElement));
  await toggle.click();
  const bounds = await modes.boundingBox();
  assert.ok(bounds.x >= 0 && bounds.x + bounds.width <= 320);
  const lightBackground = await background();
  const darkButton = modes.getByRole('button', { name: 'Tối', exact: true });
  await darkButton.focus();
  await phone.keyboard.press('Enter');
  assert.ok(await toggle.evaluate((element) => !element.parentElement.open && element === document.activeElement));
  assert.equal(await toggle.locator('[data-theme-icon]:visible').getAttribute('data-theme-icon'), 'dark');
  const darkBackground = await background();
  assert.notEqual(darkBackground, lightBackground);
  for (const route of ['/', '/lo-trinh/', '/du-an/', '/tai-lieu/', '/bai-hoc/2.19/', '/bai-hoc/cv3.8/']) {
    await open(phone, base, route);
    assert.equal(await background(), darkBackground, route);
    assert.equal(await phone.evaluate(() => document.documentElement.scrollWidth), 320, route);
  }
  await phone.reload();
  await toggle.click();
  assert.equal(await activeMode().innerText(), 'Tối');
  await phone.emulateMedia({ colorScheme: 'dark' });
  await modes.getByRole('button', { name: 'Sáng', exact: true }).click();
  assert.equal(await background(), lightBackground);
  await toggle.click();
  await modes.getByRole('button', { name: 'Hệ thống', exact: true }).click();
  assert.equal(await background(), darkBackground);
  await phone.emulateMedia({ colorScheme: 'light' });
  assert.equal(await background(), lightBackground);
  console.log('Qua menu giao diện, ba chế độ, lưu qua tải lại, đổi thiết lập hệ thống và bố cục tối 320 px.');
  const menu = phone.locator('.mobile-tools details').nth(1);
  await menu.locator('summary').focus();
  await phone.keyboard.press('Enter');
  assert.ok(await menu.evaluate((element) => element.open));
  const tocLink = menu.locator('a').first();
  const fragment = decodeURIComponent((await tocLink.getAttribute('href')).slice(1));
  await follow(phone, tocLink);
  assert.ok(await menu.evaluate((element) => !element.open));
  assert.equal(await phone.locator(':focus').getAttribute('id'), fragment);
  await open(phone, base, '/lo-trinh/#chon-huong-hoc');
  assert.ok(await phone.locator('.branch-card').evaluateAll(([a, b]) => a.getBoundingClientRect().bottom < b.getBoundingClientRect().top));

  const plain = await browser.newPage({ javaScriptEnabled: false, viewport: { width: 320, height: 720 }, colorScheme: 'dark' });
  await open(plain, base, '/bai-hoc/3.9/');
  assert.equal(await plain.locator('html').evaluate((element) => getComputedStyle(element).backgroundColor), darkBackground);
  assert.ok(await plain.locator('.lesson-content pre code').first().innerText());
  await plain.locator('.lesson-content pre code').first().selectText();
  assert.ok(await plain.evaluate(() => getSelection().toString().length > 0));
  await plain.locator('a[rel="next"]').click();
  assert.match(plain.url(), /\/3\.10\/$/);
  await open(plain, base, '/bai-hoc/kiem-tra-dau-ra-nen-tang/');
  await plain.locator('.answer summary').first().click();
  assert.ok(await plain.locator('.answer').first().evaluate((element) => element.open));
  console.log('Qua bố cục 320 px, bàn phím và đọc, chọn mã, chuyển bài, mở đáp án khi tắt JavaScript.');

  const denied = await browser.newPage();
  await denied.addInitScript(() => Object.defineProperty(window, 'localStorage', { get() { throw new Error('blocked'); } }));
  await open(denied, base, '/bai-hoc/cv1.1/');
  await denied.getByRole('button', { name: 'Đánh dấu hoàn thành' }).click();
  await follow(denied, denied.locator('a[rel="next"]'));
  assert.match(denied.url(), /cv1\.2/);
  const corrupt = await browser.newPage();
  await corrupt.addInitScript((key) => localStorage.setItem(key, '{broken'), storageKey);
  await open(corrupt, base, '/lo-trinh/');
  await follow(corrupt, corrupt.getByRole('link', { name: 'Bắt đầu Computer Vision' }));
  assert.match(corrupt.url(), /cv1\.1/);
  console.log('Qua tình huống bộ nhớ bị chặn và JSON lỗi.');

  await corrupt.route('**/assets/pages/projects.json', (route) => route.fulfill({ status: 503 }), { times: 1 });
  const [fallback] = await Promise.all([
    corrupt.waitForResponse((response) => response.request().resourceType() === 'document'),
    follow(corrupt, corrupt.getByRole('navigation', { name: 'Điều hướng chính' }).getByRole('link', { name: 'Dự án' })),
  ]);
  assert.equal(fallback.status(), 200);
  assert.equal(await corrupt.locator('h1').innerText(), 'Dự án');

  const publicFiles = await readdir('dist', { recursive: true });
  assert.ok(!publicFiles.some((file) => /\.md$|system_design|new_lesson|AGENTS/i.test(file)));
  temp = await mkdtemp(path.join(tmpdir(), 'ml-course-smoke-'));
  await Promise.all(['lo_trinh.md', 'bai_hoc', 'sach_tham_khao'].map((file) => cp(file, path.join(temp, file), { recursive: true })));
  const duplicate = path.join(temp, 'bai_hoc/giai_doan_cv1/BAI_CV01.01_trung.md');
  const build = (...args) => run(process.execPath, [require.resolve('tsx/cli'), path.resolve('website/build.jsx'), ...args], { cwd: temp });
  await writeFile(duplicate, '# Bài trùng\n');
  await assert.rejects(build, (error) => error.stderr.includes('BAI_CV01.01_trung.md') && error.stderr.includes('bai_cv1.01_pixel_khong_gian_mau.md'));
  await rm(duplicate);
  const second = path.join(temp, 'bai_hoc/giai_doan_nlp1/bai_nlp1.02_chuan_hoa_van_ban.md');
  const secondSource = await readFile(second, 'utf8');
  await writeFile(second, `${secondSource}\n[Đích lỗi](../../lo_trinh.md#khong-ton-tai)\n`);
  await assert.rejects(build, (error) => error.stderr.includes('Không tìm thấy fragment') && error.stderr.includes(path.basename(second)));
  await writeFile(second, `${secondSource}\n$\\khongTonTai{x}$\n`);
  const invalidMathLine = secondSource.split('\n').length + 1;
  await assert.rejects(build, (error) => error.stderr.includes(`${path.basename(second)}:${invalidMathLine}:1`) && error.stderr.includes('Undefined control sequence'));
  await writeFile(second, secondSource);
  await build('--vercel');
  const fixture = await serve(path.join(temp, 'dist'), { trailingSlash: false });
  const oldLessonUrl = await fetch(`${fixture}/bai-hoc/0.1/`, { redirect: 'manual' });
  assert.equal(oldLessonUrl.status, 308);
  assert.equal(oldLessonUrl.headers.get('location'), '/bai-hoc/0.1');
  await open(plain, fixture, '/bai-hoc/0.1');
  assert.equal(await plain.locator('link[rel="stylesheet"]').first().getAttribute('href'), '/assets/style.css');
  assert.equal(await plain.locator('a[rel="next"]').getAttribute('href'), '/bai-hoc/0.2');
  await plain.locator('a[rel="next"]').click();
  assert.equal(plain.url(), `${fixture}/bai-hoc/0.2`);
  assert.ok(await plain.getByRole('heading', { level: 1 }).isVisible());
  await plain.locator('a[rel="prev"]').click();
  assert.equal(plain.url(), `${fixture}/bai-hoc/0.1`);
  await open(plain, fixture, '/bai-hoc/cv4.7');
  await plain.locator('.lesson-content a[href$="#cv5"]').first().click();
  assert.equal(plain.url(), `${fixture}/lo-trinh#cv5`);
  assert.equal(await plain.locator(':target').getAttribute('id'), 'cv5');
  await open(plain, fixture, '/bai-hoc/cv7.2');
  assert.deepEqual(await plain.locator('.katex annotation[encoding="application/x-tex"]').allTextContents(), [
    'FAR=FA/N_{\\text{khác}}', 'FRR=FR/N_{\\text{cùng}}',
  ]);
  assert.equal(await plain.locator('.katex msub mover').count(), 2);
  console.log('Qua liên kết bài trước/sau và #cv5 trong bản Vercel không có dấu / cuối khi tắt JavaScript.');

  const learner = await browser.newPage();
  await open(learner, fixture, '/bai-hoc/cv1.2');
  await learner.getByRole('button', { name: 'Tìm bài', exact: true }).click();
  await learner.getByRole('searchbox', { name: 'Tìm bài' }).fill('2.05');
  await follow(learner, learner.locator('.search-results a').first());
  assert.equal(learner.url(), `${fixture}/bai-hoc/2.5`);
  await learner.locator('dialog').waitFor({ state: 'hidden' });
  await open(learner, fixture, '/bai-hoc/cv1.2');
  await learner.getByRole('button', { name: 'Đánh dấu hoàn thành', exact: true }).click();
  await follow(learner, learner.locator('.lesson-actions a'));
  await follow(learner, learner.getByRole('link', { name: 'Bắt đầu NLP' }));
  await follow(learner, learner.locator('a[rel="next"]'));
  assert.match(learner.url(), /\/nlp1\.2$/);
  await learner.getByRole('button', { name: 'Đánh dấu hoàn thành', exact: true }).click();
  await learner.reload();
  await follow(learner, learner.locator('.lesson-actions a'));
  await follow(learner, learner.getByRole('link', { name: 'Tiếp tục Computer Vision' }));
  assert.match(learner.url(), /\/cv1\.2$/);
  await learner.getByRole('button', { name: 'Bỏ đánh dấu hoàn thành' }).waitFor();
  await open(learner, fixture, '/bai-hoc/cv7.8');
  await follow(learner, learner.getByRole('link', { name: 'Tiếp tục NLP' }));
  assert.match(learner.url(), /\/nlp1\.2$/);
  await learner.getByRole('button', { name: 'Bỏ đánh dấu hoàn thành' }).waitFor();
  await open(learner, fixture, '/bai-hoc/nlp1.8');
  await follow(learner, learner.locator('a[rel="next"]'));
  assert.equal(learner.url(), `${fixture}/bai-hoc/nlp2.1`);
  await open(learner, fixture, '/bai-hoc/nlp2.7');
  await follow(learner, learner.locator('a[rel="next"]'));
  assert.equal(learner.url(), `${fixture}/bai-hoc/nlp3.1`);
  await follow(learner, learner.locator('a[rel="next"]'));
  assert.equal(learner.url(), `${fixture}/bai-hoc/nlp3.2`);
  await open(learner, fixture, '/bai-hoc/nlp3.8');
  await follow(learner, learner.getByRole('link', { name: 'Xem chặng Triển khai' }));
  assert.match(learner.url(), /#trien-khai$/);
  console.log('Qua dừng build khi trùng mã, lỗi liên kết hoặc lỗi KaTeX và lưu riêng lịch sử CV/NLP.');
} finally {
  await browser.close();
  await Promise.all(servers.map((server) => new Promise((resolve) => server.close(resolve))));
  if (temp) await rm(temp, { recursive: true, force: true });
}
