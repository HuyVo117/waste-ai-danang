import { lazy, Suspense, useEffect, useState } from 'react';
import ClassifyPage from './ClassifyPage.jsx';
import DisplayPage from './DisplayPage.jsx';
import { EvalPage, ModelPage } from './InfoPages.jsx';
import { hashRoute } from './logic.mjs';
import './demo.css';

const LegacyApp = lazy(() => import('./LegacyApp.jsx'));

const NAV = [
  ['classify', 'Phân loại'],
  ['display', 'Màn hình lớn'],
  ['eval', 'Đánh giá'],
  ['model', 'Về model'],
  ['legacy', 'Tính năng cũ'],
];

export default function DemoApp() {
  const [route, setRoute] = useState(() => hashRoute(window.location.hash));
  useEffect(() => {
    const onHash = () => setRoute(hashRoute(window.location.hash));
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  if (route.page === 'legacy') {
    return <Suspense fallback={<p style={{ padding: 16 }}>Đang mở tính năng cũ…</p>}>
      {/* full reload: drops the legacy global stylesheet before the demo renders again */}
      <div className="legacy-bar"><a href="#/classify" onClick={(e) => { e.preventDefault(); window.location.hash = '#/classify'; window.location.reload(); }}>← Về giao diện demo</a></div>
      <LegacyApp />
    </Suspense>;
  }

  const phone = route.page === 'phone';
  return <div className={`demo${phone ? ' demo-phone' : ''}`}>
    <header className="topbar">
      <a className="brand" href="#/classify"><span aria-hidden="true">♻️</span> Phân loại rác AI</a>
      {!phone && <nav aria-label="Trang">
        {NAV.map(([key, label]) => <a key={key} href={`#/${key}`} aria-current={route.page === key ? 'page' : undefined}>{label}</a>)}
      </nav>}
      <span className="exp-tag" title="Bản thử nghiệm của đồ án; kết quả cần người kiểm tra">thử nghiệm</span>
    </header>
    <main>
      {route.page === 'classify' && <ClassifyPage />}
      {phone && (route.pairId ? <ClassifyPage pairId={route.pairId} /> : <ClassifyPage />)}
      {route.page === 'display' && <DisplayPage />}
      {route.page === 'eval' && <EvalPage />}
      {route.page === 'model' && <ModelPage />}
    </main>
    <footer className="foot">Kết quả là gợi ý của model thử nghiệm, không xác nhận an toàn. Pin và rác y tế luôn giữ riêng.</footer>
  </div>;
}
