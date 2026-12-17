import { useEffect, useState } from 'react';
import { ChannelList } from './ReportPanel.jsx';
import { api } from './api.js';
import { TruckIcon } from './icons.jsx';
import { NEXT_STATUS, SEVERITY, STATUS, mapLink, reportText } from './report.mjs';

// built by hand: Chrome's vi-VN day+month format prints "17-12" instead of "17/12"
const p2 = (n) => String(n).padStart(2, '0');
const when = (iso) => { const d = new Date(iso); return `${p2(d.getDate())}/${p2(d.getMonth() + 1)} lúc ${p2(d.getHours())}:${p2(d.getMinutes())}`; };
const ACTION = { pending: 'Nhận xử lý', in_progress: 'Đã dọn xong' };

/** Work list of a city's cleanup unit: citizen reports, most severe first (server order), with one-tap status changes. */
export default function HandlePage() {
  const [reports, setReports] = useState([]);
  const [units, setUnits] = useState({});
  const [names, setNames] = useState({});
  const [labels, setLabels] = useState({});
  const [city, setCity] = useState('all');
  const [status, setStatus] = useState('open');
  const [error, setError] = useState('');
  const [reload, setReload] = useState(0);
  const [copied, setCopied] = useState(null);

  useEffect(() => {
    Promise.all([api('/api/litter-reports/units'), api('/api/decision/cities'), api('/api/decision/info')])
      .then(([u, c, info]) => { setUnits(u.cities); setNames(Object.fromEntries(c.cities.map((x) => [x.id, x.name_vi.split(',')[0]]))); setLabels(info.feedback_labels || {}); })
      .catch((err) => setError(err.message));
  }, []);
  useEffect(() => {
    const controller = new AbortController();
    api('/api/litter-reports?source_type=citizen&limit=300', { signal: controller.signal })
      .then((list) => setReports(list.filter((r) => !r.is_sample))).catch((err) => { if (!controller.signal.aborted) setError(err.message); });
    return () => controller.abort();
  }, [reload]);

  async function advance(r) {
    setError('');
    const next = NEXT_STATUS[r.status];
    const note = next === 'resolved' ? window.prompt('Ghi chú khi hoàn thành (không bắt buộc):', '') : null;
    try { await api(`/api/litter-reports/${r.id}/status`, { method: 'PATCH', json: { status: next, resolved_note: note || null } }); setReload((v) => v + 1); }
    catch (err) { setError(err.message); }
  }

  const shown = reports.filter((r) => (city === 'all' || (r.city_id || 'none') === city)
    && (status === 'all' || (status === 'open' ? r.status !== 'resolved' : r.status === status)));
  const count = (s) => reports.filter((r) => r.status === s).length;

  return <div className="page handle-page">
    <header className="page-head">
      <h1>Đơn vị xử lý</h1>
      <p className="lead">Phản ánh người dân gửi từ điện thoại, kèm ảnh và vị trí. Đội vệ sinh nhận việc, dọn xong thì đánh dấu đã xử lý để người dân thấy trên bản đồ.</p>
    </header>
    <ul className="handle-stats" aria-label="Tổng quan">
      {Object.entries(STATUS).map(([k, v]) => <li key={k} className={`st-${k}`}><b>{count(k)}</b> {v.toLowerCase()}</li>)}
    </ul>
    <div className="label-bar">
      <label>Thành phố
        <select value={city} onChange={(e) => setCity(e.target.value)}>
          <option value="all">Tất cả</option>
          {Object.keys(units).map((id) => <option key={id} value={id}>{names[id] || id}</option>)}
          <option value="none">Ngoài các thành phố hỗ trợ</option>
        </select>
      </label>
      <label>Trạng thái
        <select value={status} onChange={(e) => setStatus(e.target.value)}>
          <option value="open">Chưa xong</option>
          {Object.entries(STATUS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          <option value="all">Tất cả</option>
        </select>
      </label>
    </div>
    {city !== 'all' && units[city] && <div className="panel"><p><b>{units[city].unit_vi}</b></p><ChannelList unit={units[city]} /></div>}
    {error && <p role="alert" className="error">{error}</p>}
    {shown.length === 0 && <p className="empty"><TruckIcon /> Không có phản ánh nào ở bộ lọc này.</p>}
    <ol className="handle-list">{shown.map((r) => <li key={r.id} className={`handle-item st-${r.status}`}>
      {r.image_base64 ? <img src={r.image_base64} alt={`Ảnh phản ánh #${r.id}`} /> : <span className="thumb-empty" />}
      <div>
        <p className="handle-head"><b>#{r.id}</b> {names[r.city_id] || 'Ngoài các thành phố hỗ trợ'}, {when(r.created_at)}
          <span className="handle-status">{STATUS[r.status] || r.status}</span></p>
        <p>{r.description}{r.address ? `. ${r.address}` : ''}</p>
        <p className="small muted">Mức độ: {SEVERITY[r.severity] || r.severity}
          {r.detected_waste_classes?.length > 0 && `. Camera nhận ra: ${r.detected_waste_classes.map((g) => labels[g] || g).join(', ')}`}</p>
        {r.resolved_note && <p className="small">Ghi chú: {r.resolved_note}</p>}
        <div className="map-tools">
          <a className="btn btn-line btn-small" href={mapLink(r.latitude, r.longitude)} target="_blank" rel="noreferrer">Xem vị trí</a>
          {NEXT_STATUS[r.status] && <button type="button" className="btn btn-ink btn-small" onClick={() => advance(r)}>{ACTION[r.status]}</button>}
          <button type="button" className="btn btn-line btn-small" onClick={() => setCopied(copied === r.id ? null : r.id)}>
            {copied === r.id ? 'Ẩn nội dung' : 'Nội dung chuyển tiếp'}</button>
        </div>
        {copied === r.id && <textarea readOnly rows={6} value={reportText(r, names[r.city_id], labels)} onFocus={(e) => e.target.select()} />}
      </div>
    </li>)}</ol>
  </div>;
}
