import { lazy, Suspense, useEffect, useRef, useState } from 'react';
import '@fontsource/be-vietnam-pro/400.css';
import '@fontsource/be-vietnam-pro/500.css';
import '@fontsource/be-vietnam-pro/700.css';
import CityBar from './CityBar.jsx';
import ClassifyPage from './ClassifyPage.jsx';
import CollectPage from './CollectPage.jsx';
import DisplayPage from './DisplayPage.jsx';
import HandlePage from './HandlePage.jsx';
import HistoryPage from './HistoryPage.jsx';
import LabelPage from './LabelPage.jsx';
import { EvalPage, ModelPage } from './InfoPages.jsx';
import MapPage from './MapPage.jsx';
import { BinIcon, CloseIcon, LeafIcon, MenuIcon, WaveIcon } from './icons.jsx';
import { NEEDS_CHOICE, applyLocation, areaNote, cityNames, geolocationStatus, locate, noticeText } from './location.mjs';
import { DEFAULT_CITY, hashRoute } from './logic.mjs';
import { api } from './api.js';
import './demo.css';

const LegacyApp = lazy(() => import('./LegacyApp.jsx'));

const NAV = [
  ['classify', 'Phân loại'],
  ['display', 'Màn hình lớn'],
  ['history', 'Lịch sử'],
  ['map', 'Bản đồ rác'],
  ['xu-ly', 'Đơn vị xử lý'],
  ['collect', 'Thu gom và nguy hại'],
  ['eval', 'Đánh giá'],
  ['model', 'Về model'],
  ['label', 'Gắn nhãn'],
];

export default function DemoApp() {
  const [route, setRoute] = useState(() => hashRoute(window.location.hash));
  const [menu, setMenu] = useState(false);
  const [cities, setCities] = useState([]);
  const [regions, setRegions] = useState(null);
  // Only a city id is kept (state and localStorage); coordinates stay inside the lookup calls (ADR D11).
  const [loc, setLoc] = useState(() => {
    let saved = null;
    try { saved = localStorage.getItem('waste-city'); } catch { /* storage blocked: start from the default */ }
    return { cityId: saved || DEFAULT_CITY, source: saved ? 'saved' : 'default', notice: null, area: null };
  });
  const locRef = useRef(loc);
  const [locating, setLocating] = useState(false);
  const [phoneCity, setPhoneCity] = useState(null);
  useEffect(() => {
    api('/api/decision/cities').then((r) => setCities(r.cities)).catch(() => setCities([]));
    api('/api/decision/regions').then(setRegions).catch(() => setRegions(null));
  }, []);
  useEffect(() => {   // a phone follows the city of the big screen's session
    if (route.page !== 'phone' || !route.pairId) return undefined;
    const controller = new AbortController();
    api(`/api/pair/sessions/${encodeURIComponent(route.pairId)}`, { signal: controller.signal })
      .then((r) => setPhoneCity(r.city)).catch(() => setPhoneCity(null));
    return () => controller.abort();
  }, [route.page, route.pairId]);
  /** Apply a location event; returns the city id to use right now (the photo flow needs it synchronously). */
  function updateLocation(event) {
    const next = applyLocation(locRef.current, event);
    locRef.current = next;
    setLoc(next);
    try { localStorage.setItem('waste-city', next.cityId); } catch { /* per-device convenience only */ }
    return next.cityId;
  }
  function locateDevice() {
    const secure = window.isSecureContext;
    const available = 'geolocation' in navigator;
    if (!secure || !available) { updateLocation({ type: 'device', status: geolocationStatus({ secure, available }) }); return; }
    setLocating(true);
    navigator.geolocation.getCurrentPosition((position) => {
      setLocating(false);
      const found = regions ? locate(position.coords.latitude, position.coords.longitude, regions) : { cityId: null };
      updateLocation({ type: 'device', status: !regions ? 'unavailable' : found.cityId ? 'ok' : 'outside', ...found });
    }, (err) => {
      setLocating(false);
      updateLocation({ type: 'device', status: geolocationStatus({ secure, available, errorCode: err.code }) });
    }, { enableHighAccuracy: false, timeout: 15000, maximumAge: 10 * 60 * 1000 });
  }
  /** GPS read from a chosen photo (or null) -> city id for that photo's analysis. */
  function photoLocation(gps) {
    if (!gps || !regions) return updateLocation({ type: 'photo', status: 'none' });
    const found = locate(gps.lat, gps.lon, regions);
    return updateLocation({ type: 'photo', status: found.cityId ? 'ok' : 'outside', ...found });
  }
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
  const activeId = phone ? (phoneCity || DEFAULT_CITY) : loc.cityId;
  const city = cities.find((c) => c.id === activeId) || null;
  return <div className={`app${phone ? ' app-phone' : ''}`}>
    <a className="skip" href="#main">Bỏ qua menu</a>
    <header className="masthead">
      <a className="wordmark" href="#/classify">
        <span className="wordmark-mark"><LeafIcon size={22} /></span>
        <span className="wordmark-name">Phân loại rác</span>
        <span className="wordmark-city">{(city?.name_vi || 'Đà Nẵng').split(',')[0]}</span>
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
    {!phone && cities.length > 1 && ['classify', 'display'].includes(route.page) &&
      <CityBar cities={cities} loc={loc} areaText={areaNote(loc, regions)} locating={locating} onLocate={locateDevice}
        onManual={(id) => updateLocation({ type: 'manual', cityId: id })} />}
    <main id="main">
      {(route.page === 'classify' || phone) && <ClassifyPage pairId={phone ? route.pairId : null} city={city}
        onPhotoLocation={phone ? null : photoLocation}
        locationNote={phone ? null : { text: noticeText(loc.notice, cityNames(cities), loc.cityId), act: NEEDS_CHOICE.has(loc.notice?.kind),
          area: areaNote(loc, regions) }} />}
      {route.page === 'display' && <DisplayPage city={city} />}
      {route.page === 'history' && <HistoryPage />}
      {route.page === 'map' && <MapPage />}
      {route.page === 'xu-ly' && <HandlePage />}
      {route.page === 'collect' && <CollectPage />}
      {route.page === 'eval' && <EvalPage />}
      {route.page === 'model' && <ModelPage />}
      {route.page === 'label' && <LabelPage />}
    </main>
    <footer className="colophon">
      <p className="eco-line"><span className="eco-icons"><LeafIcon size={20} /><BinIcon kind="recyclable" size={20} /><WaveIcon size={20} /></span>
        Bỏ rác đúng thùng, báo ngay khi thấy rác đổ bừa: phố sạch hơn, biển sạch hơn.</p>
      <p>Bản thử nghiệm của đồ án tốt nghiệp. Kết quả là gợi ý của model, không xác nhận một vật là an toàn. Pin và rác y tế luôn giữ riêng.</p>
      {!phone && <p><a href="#/legacy">Mở giao diện cũ (MobileNet)</a></p>}
    </footer>
  </div>;
}
