import { findLessons } from './search-utils.mjs';

let dialog;
let index;
let loading;

export function openSearch(lessonUrl) {
  if (dialog) {
    if (!dialog.open) dialog.showModal();
    dialog.querySelector('input').focus();
    if (!index && !loading) loadIndex(dialog.updateResults);
    return;
  }
  dialog = document.createElement('dialog');
  dialog.className = 'search-dialog';
  dialog.setAttribute('aria-labelledby', 'search-title');
  dialog.innerHTML = `
    <div class="search-heading"><h2 id="search-title">Tìm bài</h2>
      <form method="dialog"><button>Đóng</button></form></div>
    <label for="lesson-search" class="sr-only">Tìm bài</label>
    <input id="lesson-search" type="search" placeholder="Nhập mã hoặc tên bài" autocomplete="off" autofocus>
    <p role="status" class="search-status"></p><button type="button" data-retry hidden>Thử lại</button>
    <ul class="search-results"></ul>`;
  const input = dialog.querySelector('input');
  const status = dialog.querySelector('[role="status"]');
  const results = dialog.querySelector('ul');
  const retry = dialog.querySelector('[data-retry]');

  function update() {
    results.replaceChildren();
    retry.hidden = !!(index || loading);
    if (!index) {
      status.textContent = loading ? 'Đang tải danh mục bài học…' : 'Không tải được danh mục. Bạn vẫn có thể mở bài từ Lộ trình.';
      return;
    }
    if (!input.value.trim()) {
      status.textContent = 'Nhập mã hoặc tên của bài đã xuất bản.';
      return;
    }
    const matches = findLessons(index, input.value);
    status.textContent = matches.length ? `Tìm thấy ${matches.length} bài.` : 'Không có kết quả.';
    for (const lesson of matches) {
      const row = document.createElement('li');
      const link = document.createElement('a');
      const label = document.createElement('span');
      link.href = lessonUrl(lesson.id);
      link.textContent = lesson.title;
      label.textContent = [lesson.code, lesson.group].filter(Boolean).join(' · ');
      row.append(link, label);
      results.append(row);
    }
  }

  dialog.updateResults = update;
  input.addEventListener('input', update);
  dialog.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return;
    event.preventDefault();
    dialog.close();
  });
  retry.addEventListener('click', () => { input.focus(); loadIndex(update); });
  document.body.append(dialog);
  dialog.showModal();
  loadIndex(update);
}

function loadIndex(update) {
  loading = true;
  update();
  fetch(new URL('./lesson-index.json', import.meta.url)).then((response) => {
    if (!response.ok) throw new Error('Không tải được chỉ mục');
    return response.json();
  }).then((data) => {
    if (Array.isArray(data) && data.every((entry) => ['id', 'code', 'title', 'group'].every((field) => typeof entry?.[field] === 'string'))) index = data;
  }).catch(() => {
    index = undefined;
  }).finally(() => {
    loading = false;
    update();
  });
}
