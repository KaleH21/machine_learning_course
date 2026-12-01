import React, { useEffect, useRef, useState } from 'react';
import { findLessons } from './search-utils.mjs';
import { href } from './links.mjs';

export function SearchDialog({ url, open, onClose }) {
  const dialog = useRef(null);
  const input = useRef(null);
  const request = useRef(null);
  const [query, setQuery] = useState('');
  const [result, setResult] = useState({ status: 'loading' });

  function loadIndex() {
    if (request.current) return;
    setResult({ status: 'loading' });
    request.current = fetch(href(url, '/assets/lesson-index.json'))
      .then(async (response) => {
        if (!response.ok) throw new Error('Không tải được chỉ mục');
        const index = await response.json();
        const valid = Array.isArray(index) && index.every((entry) =>
          ['id', 'code', 'title', 'group'].every((field) => typeof entry?.[field] === 'string'));
        if (!valid) throw new Error('Chỉ mục không hợp lệ');
        setResult({ status: 'ready', index });
      })
      .catch(() => setResult({ status: 'error' }))
      .finally(() => { request.current = null; });
  }

  useEffect(() => {
    if (!open) return;
    dialog.current.showModal();
    input.current.focus();
    if (result.status !== 'ready') loadIndex();
  }, [open]);

  const matches = result.status === 'ready' ? findLessons(result.index, query) : [];
  let message = 'Nhập mã hoặc tên của bài đã xuất bản.';
  if (result.status === 'loading') message = 'Đang tải danh mục bài học…';
  else if (result.status === 'error') message = 'Không tải được danh mục. Bạn vẫn có thể mở bài từ Lộ trình.';
  else if (query.trim()) message = matches.length ? `Tìm thấy ${matches.length} bài.` : 'Không có kết quả.';

  return <dialog ref={dialog} className="search-dialog" aria-labelledby="search-title"
    onClose={onClose} onKeyDown={(event) => {
      if (event.key !== 'Escape') return;
      event.preventDefault();
      dialog.current.close();
    }}>
    <div className="search-heading">
      <h2 id="search-title">Tìm bài</h2>
      <form method="dialog"><button>Đóng</button></form>
    </div>
    <label htmlFor="lesson-search" className="sr-only">Tìm bài</label>
    <input ref={input} id="lesson-search" type="search" placeholder="Nhập mã hoặc tên bài"
      autoComplete="off" value={query} onChange={(event) => setQuery(event.target.value)} />
    <p role="status" className="search-status">{message}</p>
    {result.status === 'error' && <button type="button" onClick={() => {
      input.current.focus();
      loadIndex();
    }}>Thử lại</button>}
    <ul className="search-results">
      {matches.map(({ id, title, code, group }) => <li key={id}>
        <a href={href(url, `/bai-hoc/${encodeURIComponent(id)}/`)}>{title}</a>
        <span>{[code, group].filter(Boolean).join(' · ')}</span>
      </li>)}
    </ul>
  </dialog>;
}
