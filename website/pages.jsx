import React, { useEffect, useRef, useState } from 'react';
import { href } from './links.mjs';
import { stages } from './stages.mjs';
import { LessonContent } from './lesson-content.jsx';
import { SearchDialog } from './search.jsx';
import { SiteProvider, useSite } from './site-state.jsx';

export const roadmapUrl = '/lo-trinh/';
export const projectsUrl = '/du-an/';
export const resourcesUrl = '/tai-lieu/';
const branchPoint = `${roadmapUrl}#chon-huong-hoc`;
const themes = [['light', 'Sáng'], ['dark', 'Tối'], ['system', 'Hệ thống']];

const paths = [
  { icon: 'layers', description: 'Từ Python và xử lý dữ liệu đến Machine Learning cổ điển và mạng nơ-ron.' },
  { icon: 'eye', description: 'Xử lý ảnh, phát hiện và theo dõi vật thể, dự đoán theo pixel và dựng cảnh 3D.' },
  { icon: 'text', description: 'Xử lý văn bản tiếng Việt, tinh chỉnh Transformer và đánh giá hệ thống tìm kiếm, hỏi đáp có dẫn nguồn.' },
  { icon: 'box', description: 'Đóng gói, phục vụ và theo dõi mô hình trong một ứng dụng thực tế.' },
];

function Icon({ name, size = 22 }) {
  const shapes = {
    brand: <><path d="M4 6h7l3 6h6M4 18h7l3-6"/><circle cx="4" cy="6" r="1.5"/><circle cx="4" cy="18" r="1.5"/><circle cx="20" cy="12" r="1.5"/></>,
    layers: <><path d="m12 3 9 5-9 5-9-5zm-9 9 9 5 9-5M3 16l9 5 9-5"/></>,
    eye: <><path d="M2 12s4-6 10-6 10 6 10 6-4 6-10 6S2 12 2 12Z"/><circle cx="12" cy="12" r="2.5"/></>,
    text: <><path d="M5 4h14a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H9l-5 3V6a2 2 0 0 1 1-2Z"/><path d="M8 9h9m-9 4h6"/></>,
    box: <><path d="m12 3 9 5v8l-9 5-9-5V8zm0 9 9-4m-9 4L3 8m9 4v9"/></>,
    search: <><circle cx="10.5" cy="10.5" r="5.5"/><path d="m15 15 4 4"/></>,
    light: <><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/></>,
    dark: <path d="M20.5 14A8.8 8.8 0 0 1 10 3.5 8.8 8.8 0 1 0 20.5 14Z"/>,
    system: <><rect x="3" y="4.5" width="18" height="13" rx="2"/><path d="M8 21h8m-4-3.5V21"/></>,
    check: <path d="m5 12 4 4L19 6"/>,
    right: <path d="M4 12h15m-6-6 6 6-6 6"/>,
  };
  return <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">{shapes[name]}</svg>;
}

function ThemePicker() {
  const { ready, theme, chooseTheme } = useSite();
  const picker = useRef(null);
  const toggle = useRef(null);
  const activeLabel = themes.find(([value]) => value === theme)[1];

  function close() {
    picker.current.open = false;
    toggle.current.focus();
  }

  useEffect(() => {
    function outside(event) {
      if (!picker.current.contains(event.target)) picker.current.open = false;
    }
    document.addEventListener('click', outside);
    return () => document.removeEventListener('click', outside);
  }, []);

  return <details ref={picker} className="theme-picker" hidden={!ready} onKeyDown={(event) => {
    if (event.key !== 'Escape' || !picker.current.open) return;
    event.preventDefault();
    close();
  }}>
    <summary ref={toggle} aria-label="Chế độ giao diện" title={`Chế độ giao diện · ${activeLabel}`}>
      {themes.map(([value]) => <span key={value} data-theme-icon={value}><Icon name={value} size={19} /></span>)}
    </summary>
    <div className="theme-options" role="group" aria-label="Chế độ giao diện">
      {themes.map(([value, label]) => <button key={value} type="button"
        aria-pressed={value === theme} data-select-theme={value} onClick={() => {
          chooseTheme(value);
          close();
        }}>
        <Icon name={value} size={17} /><span>{label}</span><span className="theme-check"><Icon name="check" size={16} /></span>
      </button>)}
    </div>
  </details>;
}

function Layout({ url, children, lesson }) {
  const nav = [['Lộ trình', roadmapUrl], ['Dự án', projectsUrl], ['Tài liệu', resourcesUrl]];
  const { ready, announcement } = useSite();
  const [search, setSearch] = useState({ mounted: false, open: false });
  const searchTrigger = useRef(null);
  return <>
      <a className="skip-link" href="#noi-dung">Đến nội dung</a>
      <header className="site-header">
        <div className="header-inner">
          <a className="brand" href={href(url, '/')}><span className="brand-icon"><Icon name="brand" size={19} /></span>Machine Learning</a>
          <nav aria-label="Điều hướng chính" className="main-nav">
            {nav.map(([label, to]) => <a key={to} href={href(url, to)} aria-current={url === to || (lesson && to === roadmapUrl) ? 'page' : undefined}>{label}</a>)}
          </nav>
          <button ref={searchTrigger} type="button" className="search-trigger" hidden={!ready}
            onClick={() => setSearch({ mounted: true, open: true })}>
            <Icon name="search" size={17} />Tìm bài
          </button>
          <ThemePicker />
        </div>
      </header>
      {children}
      <footer className="site-footer"><div><span>Giáo trình Machine Learning tiếng Việt</span><a href={href(url, branchPoint)}>Chọn hướng học <Icon name="right" size={16} /></a></div></footer>
      <span className="sr-only" role="status" data-announcement>{announcement}</span>
      {search.mounted && <SearchDialog url={url} open={search.open} onClose={() => {
        setSearch({ mounted: true, open: false });
        if (document.activeElement === document.body) searchTrigger.current.focus();
      }} />}
  </>;
}

function ResumeLink({ url, stage, fallback, label, className }) {
  const { progress } = useSite();
  const recent = progress.last[stage.id];
  const target = recent ? `/bai-hoc/${encodeURIComponent(recent)}/` : fallback;
  return <a className={className} href={href(url, target)}>
    {recent ? `Tiếp tục ${stage.name}` : label}
  </a>;
}

function Progress({ catalog, stage }) {
  const { progress, byStage } = useSite();
  const lessons = catalog.lessons.filter((lesson) => lesson.group.stage === stage);
  const published = byStage[stage.id];
  const total = published.length;
  const pending = lessons.length - total;
  const done = published.filter((id) => progress.completed.includes(id)).length;
  return <div className="progress" data-progress={stage.id}>
    <span><span data-count>{done}</span>/{total} bài đã xuất bản</span>
    {pending > 0 && <span className="pending-count">{pending} bài chưa có nội dung</span>}
  </div>;
}

function Flow({ url, catalog, compact = false }) {
  const point = (to) => href(url, to);
  if (compact) return <div className="hero-flow" aria-label="Các bước trong lộ trình">
    <div className="flow-grid">
      <div className="hero-node hero-root"><Icon name="layers" /><span><small>GIAI ĐOẠN 0–3</small><strong>Nền tảng Machine Learning</strong></span></div>
      <div className="hero-line"></div>
      <div className="hero-node hero-check"><span><small>PROJECT MNIST VÀ KIỂM TRA ĐẦU RA</small><strong>Chọn hướng học</strong></span></div>
      <div className="hero-split"></div>
      <div className="hero-options"><a href={point(`${roadmapUrl}#computer-vision`)}><Icon name="eye" size={19} /> Computer Vision</a><a href={point(`${roadmapUrl}#nlp`)}><Icon name="text" size={19} /> NLP</a></div>
      <div className="hero-join"></div>
      <div className="hero-node hero-end"><Icon name="box" size={20} /><strong>Triển khai sản phẩm</strong></div>
    </div>
  </div>;
  return <section className="roadmap-flow" aria-label="Sơ đồ điểm rẽ">
    <div className="flow-step"><a href={point(`${roadmapUrl}#nen-tang`)}>Nền tảng Machine Learning 0–3</a></div>
    <div className="flow-step"><a href={point(catalog.project.url)}>Project {catalog.project.code} · Phân loại chữ số viết tay MNIST</a></div>
    <div className="flow-step"><a href={point(catalog.assessment.url)}>{catalog.assessment.title}</a><small>Mốc tự đánh giá được đề xuất trước khi rẽ nhánh</small></div>
    <div id="chon-huong-hoc" className="branch-point"><h2>Chọn hướng học</h2><p>Bạn có thể học cả hai nhánh theo thứ tự phù hợp với mình.</p></div>
    <div className="branch-options">
      {stages.slice(1, 3).map((stage, index) => {
        const first = catalog.published.find((lesson) => lesson.group.stage === stage);
        return <section className="branch-card" key={stage.id}>
          <span className="tile-icon"><Icon name={paths[index + 1].icon} /></span>
          <p className="eyebrow">{stage.range}</p><h3>{stage.name}</h3><p>{paths[index + 1].description}</p>
          <p className="example"><strong>Dự án tiêu biểu</strong><br />{index === 0 ? 'Đếm vật bằng OpenCV, theo dõi và đếm qua vạch.' : 'Phân loại phản hồi tiếng Việt, hỏi đáp trên tài liệu có dẫn nguồn.'}</p>
          <Progress catalog={catalog} stage={stage} />
          <ResumeLink className="button primary" url={url} stage={stage}
            fallback={first?.url ?? `${roadmapUrl}#${stage.id}`} label={`Bắt đầu ${stage.name}`} />
        </section>;
      })}
    </div>
    <div className="flow-step deploy-step"><a href={point(`${roadmapUrl}#trien-khai`)}>Triển khai sản phẩm (C.1–C.9)</a><small>Chặng chung sau Computer Vision, NLP hoặc cả hai</small></div>
  </section>;
}

function Home({ catalog }) {
  const url = '/';
  return <main id="noi-dung" className="home main-width">
      <section className="hero">
        <div className="hero-content">
          <p className="eyebrow hero-kicker">GIÁO TRÌNH TIẾNG VIỆT</p>
          <h1>Học Machine<br className="hero-break" /> Learning</h1>
          <p>Từ Python và mô hình đầu tiên đến Computer Vision, NLP và triển khai sản phẩm. Học theo từng bài, thực hành với Colab và áp dụng kiến thức qua các dự án.</p>
          <div className="hero-actions"><a className="button primary" href={href(url, catalog.intro.url)}>Bắt đầu học <Icon name="right" size={18} /></a><a className="button secondary" href={href(url, roadmapUrl)}>Xem lộ trình</a></div>
        </div>
        <Flow url={url} catalog={catalog} compact />
      </section>
      <section className="home-paths" aria-labelledby="cac-chang">
        <div className="section-heading"><h2 id="cac-chang">Các chặng học</h2><p>Học nền tảng chung, chọn một hoặc cả hai nhánh, rồi đưa mô hình vào ứng dụng.</p></div>
        <div className="path-cards">
          {stages.map((stage, index) => <a className="path-card" key={stage.id} href={href(url, `${roadmapUrl}#${stage.id}`)}>
            <div className="path-top"><span className="tile-icon"><Icon name={paths[index].icon} /></span><Icon name="right" size={17} /></div>
            <p className="eyebrow">{stage.range}</p><h3>{stage.name}</h3><p>{paths[index].description}</p>
          </a>)}
        </div>
      </section>
  </main>;
}

function Roadmap({ catalog }) {
  const url = roadmapUrl;
  const { progress } = useSite();
  const done = new Set(progress.completed);
  return <main id="noi-dung" className="main-width inner-page">
    <div className="page-intro"><h1>Lộ trình học</h1><p>Mỗi buổi dự kiến 1,5–2 giờ. Bạn có thể vào thẳng bất kỳ bài đã xuất bản nào.</p><a href="#chon-huong-hoc">Đến điểm chọn nhánh <Icon name="right" size={16} /></a></div>
    <Flow catalog={catalog} url={url} />
    {stages.map((stage, index) => <section key={stage.id} id={stage.id} className="stage-section">
      <header className="stage-header"><p className="eyebrow">{stage.range}</p><h2>{stage.name}</h2><p>{paths[index].description}</p><Progress catalog={catalog} stage={stage} />{index > 0 && <a href="#chon-huong-hoc">Về điểm chọn nhánh</a>}</header>
      {catalog.groups.filter((group) => group.stage === stage).map((group) => <section key={group.id} id={group.id} className="stage-group">
        <header><h3>{group.title}</h3><span>{group.sessions} buổi {group.schedule}</span></header>
        <p>{group.skills}</p>
        {group.id === 'giai-doan-3' && <p>Bài 3.1–3.7 lần lượt xây mạng nơ-ron bằng NumPy. Bài 3.8–3.9 chuyển sang PyTorch. Ba bài tổng quan 3.10–3.12 giới thiệu CNN, RNN/LSTM và Attention trước Project MNIST.</p>}
        <ol className="lesson-rows">
          {group.lessons.map((lesson) => <li key={lesson.id} className={lesson.url ? '' : 'unpublished'}>
            {lesson.code && <span className="code-tag">{lesson.code}</span>}
            <span className="row-title">{lesson.url ? <a href={href(url, lesson.url)}>{lesson.title}</a> : lesson.title}</span>
            {lesson.sessions && <span className="session-label">{lesson.sessions} buổi</span>}
            {lesson.url ? <span className="done-label" hidden={!done.has(lesson.id)}>Đã hoàn thành</span> : <span className="pending-label">Chưa có bài</span>}
          </li>)}
        </ol>
      </section>)}
    </section>)}
  </main>;
}

function LessonList({ catalog, lesson }) {
  const { url, group } = lesson;
  return <nav aria-label="Danh sách bài" className="lesson-list">
    {catalog.groups.filter((item) => item.stage === group.stage).map((item) => <div className="sidebar-group" key={item.id}>
      <p>{item.title}</p>
      <ul>{item.lessons.map((entry) => <li key={entry.id}>
        {entry.url ? <a href={href(url, entry.url)} aria-current={lesson === entry ? 'page' : undefined}>{entry.title}</a> : <span>{entry.code} {entry.title} · Chưa có bài</span>}
      </li>)}</ul>
    </div>)}
  </nav>;
}

function Toc({ lesson, headings }) {
  const mainCount = headings.filter((heading) => heading.depth === 2).length;
  return <nav aria-label="Mục lục bài này" className="toc"><ul>
    {headings.filter(({ depth, title }) => depth === 2 || (depth === 3 && (lesson.project || mainCount < 5 || /^(?:\d+\.\s*)?Ô\s+\d+/i.test(title)))).map(({ id, title, depth }) =>
      <li className={`toc-${depth}`} key={id}><a href={`#${encodeURIComponent(id)}`}>{title}</a></li>)}
  </ul></nav>;
}

function MobileMenu({ label, children }) {
  const menu = useRef(null);
  const summary = useRef(null);
  return <details ref={menu} onClick={(event) => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    if (event.target.closest('a')) menu.current.open = false;
  }} onKeyDown={(event) => {
    if (event.key === 'Escape' && menu.current.open) {
      menu.current.open = false;
      summary.current.focus();
    }
  }}>
    <summary ref={summary}>{label}</summary>{children}
  </details>;
}

function Lesson({ catalog, lesson, headings, content, pdf }) {
  const { url, group } = lesson;
  const stage = group.stage;
  const list = catalog.published.filter((item) => item.group.stage === stage);
  const index = list.indexOf(lesson);
  const prev = list[index - 1];
  const next = list[index + 1];
  const other = stage === stages[1] ? stages[2] : stage === stages[2] ? stages[1] : null;
  const { ready, progress, toggleComplete } = useSite();
  const completed = progress.completed.includes(lesson.id);
  return <main id="noi-dung" className="reading-layout">
      <aside className="desktop-list"><h2>Danh sách bài</h2><LessonList catalog={catalog} lesson={lesson} /></aside>
      <div className="reading-column">
        <nav className="breadcrumbs" aria-label="Đường dẫn phân cấp">
          <a href={href(url, roadmapUrl)}>Lộ trình</a><span aria-hidden="true">›</span><a href={href(url, `${roadmapUrl}#${group.id}`)}>{group.title}</a>
        </nav>
        <h1 id={headings[0].id}>{lesson.title}</h1>
        <div className="lesson-meta">{lesson.sessions && <span>{lesson.sessions} buổi</span>}{pdf && <ResourceLink url={url} resource={pdf} />}</div>
        <div className="mobile-tools">
          <MobileMenu label="Danh sách bài"><LessonList catalog={catalog} lesson={lesson} /></MobileMenu>
          <MobileMenu label="Mục lục"><Toc lesson={lesson} headings={headings} /></MobileMenu>
        </div>
        <LessonContent content={content} />
        <div className="lesson-actions">
          <button type="button" className="button secondary" hidden={!ready} onClick={toggleComplete}>
            {completed ? 'Bỏ đánh dấu hoàn thành' : 'Đánh dấu hoàn thành'}
          </button>
          <a href={href(url, branchPoint)}>Về điểm chọn nhánh</a>
        </div>
        <nav className="lesson-pagination" aria-label="Điều hướng bài học">
          {prev && <a rel="prev" href={href(url, prev.url)}><small>Bài trước</small>{prev.title}</a>}
          {next && <a rel="next" href={href(url, next.url)}><small>Bài tiếp theo</small>{next.title}</a>}
          {!next && other && <ResumeLink url={url} stage={other} fallback={`${roadmapUrl}#${other.id}`} label={`Xem ${other.name}`} />}
          {!next && other && <a href={href(url, `${roadmapUrl}#trien-khai`)}>Xem chặng Triển khai</a>}
          {!next && !other && <a href={href(url, branchPoint)}>Chọn hướng học</a>}
        </nav>
      </div>
      <aside className="desktop-toc"><h2>Mục lục bài này</h2><Toc lesson={lesson} headings={headings} /></aside>
  </main>;
}

function Projects({ catalog }) {
  return <main id="noi-dung" className="main-width inner-page">
    <div className="page-intro"><h1>Dự án</h1><p>Thực hành trên dữ liệu và đối chiếu kết quả với yêu cầu bàn giao của từng dự án.</p></div>
    <div className="project-grid">{catalog.published.filter((lesson) => lesson.project).map((lesson) =>
      <section className="project-card" key={lesson.id}>
        <p className="eyebrow">{lesson.group.stage.name} · {lesson.sessions} buổi</p>
        <h2><a href={href(projectsUrl, lesson.url)}>{lesson.title}</a></h2>
        {lesson.outcome && <p><strong>Đầu ra</strong> · {lesson.outcome}</p>}
        <a href={href(projectsUrl, lesson.url)}>Mở bài hướng dẫn <Icon name="right" size={16} /></a>
      </section>)}</div>
  </main>;
}

function ResourceLink({ url, resource }) {
  return <span className="resource-link"><a href={href(url, resource.url)} download={resource.label === 'Tải PDF' || undefined}>{resource.label}</a>{resource.version && <span> · {resource.version}</span>}</span>;
}

function Resources({ catalog, pdfs, books }) {
  return <main id="noi-dung" className="main-width inner-page">
    <div className="page-intro"><h1>Tài liệu</h1><p>PDF bài học và sách tham khảo của giáo trình.</p></div>
    <section className="resource-section"><h2>PDF bài học</h2>
      <ul>{catalog.published.filter((lesson) => pdfs.has(lesson.id)).map((lesson) => <li key={lesson.id}>
        <h3><a href={href(resourcesUrl, lesson.url)}>{lesson.title}</a></h3><ResourceLink url={resourcesUrl} resource={pdfs.get(lesson.id)} />
      </li>)}</ul>
      {!pdfs.size && <p>Chưa có PDF đã xác minh phiên bản.</p>}
    </section>
    <section className="resource-section"><h2>Sách tham khảo</h2><ul>{books.map((book) => <li key={book.url}>
      <h3>{book.title}</h3><p>{book.author}{book.version ? ` · ${book.version}` : ''}</p><a href={href(resourcesUrl, book.url)}>Mở sách PDF <span className="sr-only">{book.title}</span></a>
    </li>)}</ul></section>
  </main>;
}

export function App({ catalog, page, content }) {
  const lesson = page.kind === 'lesson' ? catalog.published.find((item) => item.id === page.id) : undefined;
  let url;
  let view;
  switch (page.kind) {
    case 'lesson':
      url = lesson.url;
      view = <Lesson key={lesson.id} catalog={catalog} lesson={lesson}
        headings={page.headings} content={content} pdf={page.pdf} />;
      break;
    case 'roadmap':
      url = roadmapUrl;
      view = <Roadmap catalog={catalog} />;
      break;
    case 'projects':
      url = projectsUrl;
      view = <Projects catalog={catalog} />;
      break;
    case 'resources':
      url = resourcesUrl;
      view = <Resources catalog={catalog} pdfs={new Map(page.pdfs)} books={page.books} />;
      break;
    default:
      url = '/';
      view = <Home catalog={catalog} />;
  }
  return <SiteProvider catalog={catalog} lesson={lesson}>
    <Layout url={url} lesson={lesson}>{view}</Layout>
  </SiteProvider>;
}
