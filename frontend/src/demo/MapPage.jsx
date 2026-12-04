import { useEffect, useRef, useState } from 'react';
import { api, prepareImage } from './api.js';

const DA_NANG = [16.0544, 108.2022];
const SEVERITY = { low: 'Nhẹ', medium: 'Vừa', high: 'Nặng', critical: 'Nguy hại' };
const STATUS = { pending: 'Chưa xử lý', in_progress: 'Đang xử lý', resolved: 'Đã xử lý' };
const DATE = new Intl.DateTimeFormat('vi-VN', { day: '2-digit', month: '2-digit', year: 'numeric' });

function ReportForm({ point, onPickHint, onSent }) {
  const [description, setDescription] = useState('');
  const [address, setAddress] = useState('');
  const [file, setFile] = useState(null);
  const [state, setState] = useState('idle');
  const [error, setError] = useState('');
  async function submit(event) {
    event.preventDefault();
    if (!point) { setError('Chọn vị trí: bấm lên bản đồ hoặc dùng vị trí hiện tại.'); return; }
    setState('sending'); setError('');
    try {
      const form = new FormData();
      form.append('latitude', point[0]); form.append('longitude', point[1]);
      form.append('description', description.trim() || 'Điểm rác người dân phản ánh');
      if (address.trim()) form.append('address', address.trim());
      if (file) {
        const prepared = await prepareImage(file, 1280);
        URL.revokeObjectURL(prepared.url);
        try {   // the groups found by the Decision Engine are stored with the report
          const analysed = await api('/api/decision/analyze', { method: 'POST', form: (() => { const f = new FormData(); f.append('file', prepared.file); return f; })() });
          const groups = [...new Set(analysed.objects.map((o) => o.decision.group).filter(Boolean))];
          if (groups.length) form.append('detected_groups', groups.join(','));
        } catch { /* report without groups when the model is unavailable */ }
        form.append('file', prepared.file);
      }
      await api('/api/litter-reports', { method: 'POST', form });
      setState('sent'); setDescription(''); setAddress(''); setFile(null); onSent();
    } catch (err) { setError(err.message); setState('idle'); }
  }
  return <form className="panel report-form" onSubmit={submit}>
    <h2>Báo một điểm rác</h2>
    <p className="muted">{point ? `Vị trí đã chọn: ${point[0].toFixed(5)}, ${point[1].toFixed(5)}` : onPickHint}</p>
    <label>Mô tả<textarea rows={3} value={description} maxLength={500} onChange={(e) => setDescription(e.target.value)} placeholder="Ví dụ: rác nhựa dồn ở chân cầu" /></label>
    <label>Địa chỉ hoặc mốc gần đó<input value={address} maxLength={200} onChange={(e) => setAddress(e.target.value)} /></label>
    <label>Ảnh hiện trường (không bắt buộc)<input type="file" accept="image/*" onChange={(e) => setFile(e.target.files?.[0] || null)} /></label>
    {file && <p className="muted small">Ảnh thu nhỏ sẽ hiện công khai trên bản đồ cùng phản ánh.</p>}
    {error && <p role="alert" className="error">{error}</p>}
    {state === 'sent' && <p className="ok">Đã ghi nhận phản ánh.</p>}
    <button type="submit" className="btn btn-ink" disabled={state === 'sending'}>{state === 'sending' ? 'Đang gửi…' : 'Gửi phản ánh'}</button>
  </form>;
}

export default function MapPage() {
  const [reports, setReports] = useState([]);
  const [error, setError] = useState('');
  const [showSamples, setShowSamples] = useState(false);
  const [point, setPoint] = useState(null);
  const [mapReady, setMapReady] = useState(Boolean(window.L));
  const [reload, setReload] = useState(0);
  const box = useRef(null);
  const map = useRef(null);
  const layer = useRef(null);
  const pin = useRef(null);

  useEffect(() => {
    const controller = new AbortController();
    api('/api/litter-reports?source_type=citizen&limit=300', { signal: controller.signal })
      .then(setReports).catch((err) => { if (!controller.signal.aborted) setError(err.message); });
    return () => controller.abort();
  }, [reload]);

  useEffect(() => {   // Leaflet comes from a CDN script; without Internet the page keeps the list only
    if (window.L) return undefined;
    const timer = setInterval(() => { if (window.L) { setMapReady(true); clearInterval(timer); } }, 300);
    const stop = setTimeout(() => clearInterval(timer), 8000);
    return () => { clearInterval(timer); clearTimeout(stop); };
  }, []);

  useEffect(() => {
    if (!mapReady || !box.current || map.current) return undefined;
    const L = window.L;
    map.current = L.map(box.current, { zoomControl: true }).setView(DA_NANG, 12);
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 19, attribution: '© OpenStreetMap' }).addTo(map.current);
    layer.current = L.layerGroup().addTo(map.current);
    map.current.on('click', (e) => setPoint([e.latlng.lat, e.latlng.lng]));
    return () => { map.current?.remove(); map.current = null; };
  }, [mapReady]);

  const shown = reports.filter((r) => showSamples || !r.is_sample);

  useEffect(() => {
    if (!map.current || !layer.current) return;
    const L = window.L;
    layer.current.clearLayers();
    for (const r of shown) {
      L.circleMarker([r.latitude, r.longitude], { radius: 8, weight: 2, color: r.is_sample ? '#7b8a83' : (r.severity === 'critical' ? '#b3261e' : '#163a2e'),
        dashArray: r.is_sample ? '3 3' : null, fillOpacity: r.is_sample ? 0.15 : 0.6 })
        .bindPopup(`${r.is_sample ? '<b>Dữ liệu mẫu, không phải phản ánh thật</b><br>' : ''}${(r.address || '').replace(/</g, '&lt;')}`)
        .addTo(layer.current);
    }
    if (pin.current) pin.current.remove();
    if (point) pin.current = L.circleMarker(point, { radius: 10, color: '#a16207', weight: 3, fillOpacity: 0.2 }).addTo(map.current);
  }, [shown, point]);

  function useMyLocation() {
    if (!navigator.geolocation) { setError('Trình duyệt không hỗ trợ định vị.'); return; }
    navigator.geolocation.getCurrentPosition((p) => {
      setPoint([p.coords.latitude, p.coords.longitude]); map.current?.setView([p.coords.latitude, p.coords.longitude], 16);
    }, () => setError('Không lấy được vị trí. Trên điện thoại qua mạng LAN (http), trình duyệt chặn định vị; hãy bấm lên bản đồ để chọn.'));
  }

  const samples = reports.filter((r) => r.is_sample).length;
  return <div className="page map-page">
    <header className="page-head">
      <h1>Bản đồ điểm rác</h1>
      <p className="lead">Người dân đánh dấu nơi rác bị đổ bừa để đơn vị vệ sinh xử lý. Bấm lên bản đồ để chọn vị trí rồi gửi phản ánh.</p>
    </header>
    <div className="map-layout">
      <div className="map-col">
        {mapReady ? <div ref={box} className="map" role="application" aria-label="Bản đồ điểm rác" />
          : <p className="notice tone-review">Bản đồ nền cần Internet (OpenStreetMap). Danh sách bên dưới vẫn dùng được.</p>}
        <div className="map-tools">
          <button type="button" className="btn btn-line" onClick={useMyLocation}>Dùng vị trí hiện tại</button>
          {samples > 0 && <label className="check"><input type="checkbox" checked={showSamples} onChange={(e) => setShowSamples(e.target.checked)} />
            Hiện {samples} điểm dữ liệu mẫu (nạp sẵn để thử giao diện, không phải phản ánh thật)</label>}
        </div>
      </div>
      <ReportForm point={point} onPickHint="Chưa chọn vị trí: bấm lên bản đồ hoặc dùng vị trí hiện tại." onSent={() => setReload((v) => v + 1)} />
    </div>
    {error && <p role="alert" className="error">{error}</p>}
    <section aria-label="Danh sách phản ánh">
      <h2>{shown.length ? `${shown.length} phản ánh` : 'Chưa có phản ánh nào'}</h2>
      <ol className="report-list">{shown.map((r) => <li key={r.id} className={r.is_sample ? 'report sample' : 'report'}>
        {r.image_base64 && <img src={r.image_base64} alt="" />}
        <div>
          {r.is_sample && <p className="sample-label">Dữ liệu mẫu, không phải phản ánh thật</p>}
          <p className="report-where">{r.address}</p>
          <p>{r.description}</p>
          <p className="muted small">{DATE.format(new Date(r.created_at))}, mức {SEVERITY[r.severity]?.toLowerCase() || r.severity}, {STATUS[r.status]?.toLowerCase() || r.status}</p>
        </div>
      </li>)}</ol>
    </section>
  </div>;
}
