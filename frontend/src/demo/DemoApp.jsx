import { lazy, Suspense, useEffect, useState } from 'react';
import '@fontsource/be-vietnam-pro/400.css';
import '@fontsource/be-vietnam-pro/500.css';
import '@fontsource/be-vietnam-pro/700.css';
import ClassifyPage from './ClassifyPage.jsx';
import CollectPage from './CollectPage.jsx';
import DisplayPage from './DisplayPage.jsx';
import HistoryPage from './HistoryPage.jsx';
import { EvalPage, ModelPage } from './InfoPages.jsx';
import MapPage from './MapPage.jsx';
import { CloseIcon, MenuIcon } from './icons.jsx';
import { hashRoute } from './logic.mjs';
import './demo.css';

const LegacyApp = lazy(() => import('./LegacyApp.jsx'));

const NAV = [
  ['classify', 'Phân loại'],
  ['display', 'Màn hình lớn'],
  ['history', 'Lịch sử'],
  ['map', 'Bản đồ rác'],
  ['collect', 'Thu gom và nguy hại'],
  ['eval', 'Đánh giá'],
  ['model', 'Về model'],
];

export default function DemoApp() {
  const [route, setRoute] = useState(() => hashRoute(window.location.hash));
  const [menu, setMenu] = useState(false);
  useEffect(() => {
    const onHash = () => { setRoute(hashRoute(window.location.hash)); setMenu(false); window.scrollTo(0, 0); };
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  if (route.page === 'legacy') {
    return <Suspense fallback={<p style={{ padding: 16 }}>Đang mở giao diện cũ…</p>}>
      {/* full reload: drops the legacy global stylesheet before the app renders again */}
      <div className="legacy-bar"><a href="#/classify" onClick={(e) => { e.preventDefault(); window.location.hash = '#/classify'; window.location.reload(); }}>Về giao diện chính</a></div>
      <LegacyApp />
    </Suspense>;
  }

  const phone = route.page === 'phone';
  return <div className={`app${phone ? ' app-phone' : ''}`}>
    <a className="skip" href="#main">Bỏ qua menu</a>
    <header className="masthead">
      <a className="wordmark" href="#/classify">
        <span className="wordmark-name">Phân loại rác</span>
        <span className="wordmark-city">Đà Nẵng</span>
      </a>
      {!phone && <>
        <button type="button" className="menu-toggle" aria-expanded={menu} aria-controls="site-nav" onClick={() => setMenu((v) => !v)}>
          {menu ? <CloseIcon /> : <MenuIcon />}<span>Menu</span>
        </button>
        <nav id="site-nav" className={menu ? 'nav open' : 'nav'} aria-label="Các trang">
          {NAV.map(([key, label]) => <a key={key} href={`#/${key}`} aria-current={route.page === key ? 'page' : undefined}>{label}</a>)}
        </nav>
      </>}
    </header>
    <main id="main">
      {(route.page === 'classify' || phone) && <ClassifyPage pairId={phone ? route.pairId : null} />}
      {route.page === 'display' && <DisplayPage />}
      {route.page === 'history' && <HistoryPage />}
      {route.page === 'map' && <MapPage />}
      {route.page === 'collect' && <CollectPage />}
      {route.page === 'eval' && <EvalPage />}
      {route.page === 'model' && <ModelPage />}
    </main>
    <footer className="colophon">
      <p>Bản thử nghiệm của đồ án tốt nghiệp. Kết quả là gợi ý của model, không xác nhận một vật là an toàn. Pin và rác y tế luôn giữ riêng.</p>
      {!phone && <p><a href="#/legacy">Mở giao diện cũ (MobileNet)</a></p>}
    </footer>
  </div>;
}
