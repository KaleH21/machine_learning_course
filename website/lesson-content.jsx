import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { useSite } from './site-state.jsx';

function CopyButton({ source }) {
  const { announce } = useSite();
  const [label, setLabel] = useState('Sao chép');
  const timer = useRef(null);
  const pending = useRef(false);
  useEffect(() => () => clearTimeout(timer.current), []);

  async function copy() {
    if (pending.current) return;
    pending.current = true;
    clearTimeout(timer.current);
    let message;
    try {
      await navigator.clipboard.writeText(JSON.parse(source));
      message = 'Đã sao chép';
    } catch {
      message = 'Không sao chép được';
    }
    pending.current = false;
    setLabel(message);
    announce(message);
    timer.current = setTimeout(() => setLabel('Sao chép'), 2800);
  }

  return <button type="button" data-copy={source} onClick={copy}>{label}</button>;
}

export function LessonContent({ content }) {
  const article = useRef(null);
  const [copies, setCopies] = useState([]);

  useLayoutEffect(() => {
    setCopies([...article.current.querySelectorAll('[data-code-source]')]);
  }, [content]);

  // Giữ HTML đã xử lý từ Markdown và gắn nút React vào từng khối mã.
  return <>
    <article ref={article} className="lesson-content" dangerouslySetInnerHTML={{ __html: content }} />
    {copies.map((container, index) =>
      createPortal(<CopyButton source={container.dataset.codeSource} />, container, index))}
  </>;
}
