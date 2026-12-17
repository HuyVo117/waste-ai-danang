import { useEffect, useRef, useState } from 'react';
import { api } from './api.js';
import { LeafIcon, LocateIcon, TruckIcon } from './icons.jsx';
import { cityAt } from './location.mjs';
import { SEVERITY, foundGroups, foundNames, mapLink, reportText } from './report.mjs';

const DA_NANG = [16.0544, 108.2022];

/** Tap-to-pick map (Leaflet from the CDN in index.html). Without Internet the tiles cannot load: say so. */
function PointPicker({ point, onPick }) {
  const box = useRef(null);
  const map = useRef(null);
  const pin = useRef(null);
  const [ready, setReady] = useState(Boolean(window.L));
  useEffect(() => {
    if (ready) return undefined;
    const timer = setInterval(() => { if (window.L) { setReady(true); clearInterval(timer); } }, 300);
    const stop = setTimeout(() => clearInterval(timer), 8000);
    return () => { clearInterval(timer); clearTimeout(stop); };
  }, [ready]);
  useEffect(() => {
    if (!ready || !box.current || map.current) return undefined;
    const L = window.L;
    map.current = L.map(box.current).setView(point || DA_NANG, point ? 17 : 13);
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 19, attribution: '© OpenStreetMap' }).addTo(map.current);
    map.current.on('click', (e) => onPick([e.latlng.lat, e.latlng.lng]));
    return () => { map.current?.remove(); map.current = null; };
  }, [ready]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!map.current) return;
    pin.current?.remove();
    if (point) pin.current = window.L.circleMarker(point, { radius: 10, color: '#2f7d4f', weight: 3, fillOpacity: 0.25 }).addTo(map.current);
  }, [point, ready]);
  if (!ready) return <p className="notice tone-review">Bản đồ cần Internet để tải. Nếu không có mạng, hãy chụp lại bằng camera có bật định vị.</p>;
  return <div ref={box} className="map map-small" role="application" aria-label="Bấm lên bản đồ để chọn chỗ có rác" />;
}

/**
 * Send the photo just analysed, with its place, to the cleanup unit of the city that contains it.
 * gps: {lat, lon} from the original photo's EXIF, or null. Nothing leaves the phone until "Gửi phản ánh".
 */
export default function ReportPanel({ photo, gps, result }) {
  const [open, setOpen] = useState(false);
  const [point, setPoint] = useState(gps ? [gps.lat, gps.lon] : null);
  const [from, setFrom] = useState(gps ? 'photo' : null);
  const [picking, setPicking] = useState(false);
  const [description, setDescription] = useState('');
  const [address, setAddress] = useState('');
  const [severity, setSeverity] = useState('medium');
  const [state, setState] = useState('idle');
  const [error, setError] = useState('');
  const [sent, setSent] = useState(null);
  const [ref, setRef] = useState({ regions: null, units: null, names: {}, labels: {} });

  useEffect(() => {
    if (!open || ref.units) return;
    Promise.all([api('/api/decision/regions'), api('/api/litter-reports/units'), api('/api/decision/cities'), api('/api/decision/info')])
      .then(([regions, units, cities, info]) => setRef({ regions, units: units.cities,
        names: Object.fromEntries(cities.cities.map((c) => [c.id, c.name_vi.split(',')[0]])), labels: info.feedback_labels || {} }))
      .catch((err) => setError(err.message));
  }, [open, ref.units]);

  const cityId = point && ref.regions ? cityAt(point[0], point[1], ref.regions) : null;
  const unit = cityId ? ref.units?.[cityId] : null;
  const names = foundNames(result);

  function locate() {
    setError('');
    if (!window.isSecureContext || !navigator.geolocation) {
      setError('Trang đang mở qua mạng nội bộ (http) nên trình duyệt chặn định vị. Hãy chọn vị trí trên bản đồ.');
      setPicking(true); return;
    }
    navigator.geolocation.getCurrentPosition((p) => { setPoint([p.coords.latitude, p.coords.longitude]); setFrom('device'); },
      () => { setError('Không lấy được vị trí. Hãy chọn trên bản đồ.'); setPicking(true); },
      { enableHighAccuracy: true, timeout: 15000 });
  }

  async function send(event) {
    event.preventDefault();
    if (!point) { setError('Chưa có vị trí. Dùng vị trí hiện tại hoặc chọn trên bản đồ.'); return; }
    setState('sending'); setError('');
    try {
      const form = new FormData();
      form.append('latitude', point[0]); form.append('longitude', point[1]);
      if (cityId) form.append('city_id', cityId);
      form.append('description', description.trim() || 'Điểm rác người dân chụp và phản ánh');
      if (address.trim()) form.append('address', address.trim());
      form.append('severity', severity);
      form.append('reported_by', 'Người dân (ứng dụng phân loại rác)');
      const groups = foundGroups(result);
      if (groups.length) form.append('detected_groups', groups.join(','));
      form.append('file', photo.file);   // re-encoded in the browser: no EXIF; the server keeps a 480 px thumbnail
      const r = await api('/api/litter-reports', { method: 'POST', form });
      setSent({ id: r.report_id, created_at: new Date().toISOString(), latitude: point[0], longitude: point[1], address: address.trim(),
        description: description.trim(), severity: r.severity, detected_waste_classes: r.detected_waste_classes });
      setState('sent');
    } catch (err) { setError(err.message); setState('idle'); }
  }

  if (!open) return <section className="report-cta" aria-label="Phản ánh điểm rác">
    <TruckIcon size={30} />
    <div>
      <p className="report-cta-title">Rác này đang nằm ngoài đường, bãi đất trống hay bờ biển?</p>
      <p className="muted small">Gửi ảnh và vị trí cho đơn vị vệ sinh của thành phố để họ đến thu gom.</p>
    </div>
    <button type="button" className="btn btn-ink" onClick={() => setOpen(true)}>Báo điểm rác này</button>
  </section>;

  if (sent) return <section className="panel report-done" aria-live="polite">
    <h2><LeafIcon /> Đã ghi nhận phản ánh #{sent.id}</h2>
    <p>Phản ánh đã vào danh sách của trang <a href="#/xu-ly">Đơn vị xử lý</a>{cityId ? ` cho ${ref.names[cityId] || cityId}` : ''}. Cảm ơn bạn đã giữ thành phố sạch hơn.</p>
    <ChannelList unit={unit} />
    <label>Nội dung để chuyển qua kênh chính thức (bấm giữ để chép)
      <textarea readOnly rows={6} value={reportText(sent, ref.names[cityId], ref.labels)} onFocus={(e) => e.target.select()} />
    </label>
  </section>;

  return <form className="panel report-form" onSubmit={send} aria-label="Phản ánh điểm rác">
    <h2><TruckIcon /> Báo điểm rác cho đơn vị vệ sinh</h2>
    <div className="report-preview">
      <img src={photo.url} alt="Ảnh sẽ gửi kèm phản ánh" />
      <div>
        <p className="small">{names.length ? `Camera thấy: ${names.join(', ')}.` : 'Camera không nhận ra vật nào; bạn vẫn gửi được.'}</p>
        {point
          ? <p className="small"><b>Vị trí</b> ({from === 'photo' ? 'lấy từ ảnh' : from === 'device' ? 'vị trí hiện tại' : 'bạn chọn'}):{' '}
            <a href={mapLink(point[0], point[1])} target="_blank" rel="noreferrer">{point[0].toFixed(5)}, {point[1].toFixed(5)}</a></p>
          : <p className="small tone-text-hazard">Ảnh không có vị trí. Chọn một trong hai cách bên dưới.</p>}
      </div>
    </div>
    <div className="map-tools">
      <button type="button" className="btn btn-line btn-small" onClick={locate}><LocateIcon /> Dùng vị trí hiện tại</button>
      <button type="button" className="btn btn-line btn-small" onClick={() => setPicking((v) => !v)}>{picking ? 'Ẩn bản đồ' : 'Chọn trên bản đồ'}</button>
    </div>
    {picking && <PointPicker point={point} onPick={(p) => { setPoint(p); setFrom('map'); }} />}
    {point && ref.regions && <p className="report-unit">{unit
      ? <>Gửi đến: <b>{unit.unit_vi}</b></>
      : 'Vị trí này nằm ngoài Đà Nẵng, Nagasaki và Yokkaichi: phản ánh vẫn được lưu, nhưng chưa có đơn vị tiếp nhận.'}</p>}
    <label>Lượng rác
      <select value={severity} onChange={(e) => setSeverity(e.target.value)}>
        {Object.entries(SEVERITY).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
      </select>
    </label>
    <label>Mô tả (không bắt buộc)<textarea rows={2} maxLength={500} value={description} onChange={(e) => setDescription(e.target.value)} placeholder="Ví dụ: túi rác dồn dưới gốc cây, đã vài ngày" /></label>
    <label>Địa chỉ hoặc mốc gần đó (không bắt buộc)<input maxLength={200} value={address} onChange={(e) => setAddress(e.target.value)} placeholder="Ví dụ: đầu kiệt 45 Lê Duẩn" /></label>
    <p className="muted small">Khi bấm gửi, ảnh (thu nhỏ, đã bỏ thông tin EXIF) và vị trí trên sẽ được lưu trên máy chủ của nhóm và hiện công khai trên bản đồ rác. Đừng gửi ảnh có mặt người hoặc biển số xe.</p>
    {error && <p role="alert" className="error">{error}</p>}
    <div className="map-tools">
      <button type="submit" className="btn btn-ink" disabled={state === 'sending' || !point}>{state === 'sending' ? 'Đang gửi…' : 'Gửi phản ánh'}</button>
      <button type="button" className="btn btn-line" onClick={() => setOpen(false)}>Để sau</button>
    </div>
  </form>;
}

/** Official channels of a city's unit, with how sure we are of them. */
export function ChannelList({ unit }) {
  if (!unit) return null;
  return <div className="channels">
    <p className="small">Hệ thống chưa nối trực tiếp với thành phố. Để đơn vị xử lý chắc chắn nhận được, chuyển tiếp qua kênh chính thức:</p>
    {unit.channels.length > 0
      ? <ul>{unit.channels.map((c) => <li key={c.label_vi}>{c.label_vi}: {c.href ? <a href={c.href} target="_blank" rel="noreferrer">{c.value}</a> : c.value}</li>)}</ul>
      : <p className="small">Chưa tìm được kênh tiếp nhận chính thức của thành phố này.</p>}
    <p className="muted small">Thông tin kênh tra ngày {unit.source_checked_on.split('-').reverse().join('/')}, cần xác nhận lại{unit.source_url ? <>{' '}(<a href={unit.source_url} target="_blank" rel="noreferrer">nguồn</a>)</> : ''}.</p>
  </div>;
}
