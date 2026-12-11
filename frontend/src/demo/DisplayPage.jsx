import { useEffect, useRef, useState } from 'react';
import DemoGallery from './DemoGallery.jsx';
import ResultView from './ResultView.jsx';
import { api, prepareImage } from './api.js';
import { phoneUrl, phoneUrlReachable } from './logic.mjs';

const KEY = 'waste-demo-pair-session';

function loadSaved() {
  try { return JSON.parse(sessionStorage.getItem(KEY) || 'null'); } catch { return null; }
}
function save(session) {
  try { sessionStorage.setItem(KEY, JSON.stringify(session)); } catch { /* private mode: session just isn't kept on reload */ }
}

export default function DisplayPage({ city = null }) {
  const cityId = city?.id || 'danang';
  const [session, setSession] = useState(() => { const saved = loadSaved(); return saved?.city === cityId ? saved : null; });
  const [entry, setEntry] = useState(null);
  const [error, setError] = useState('');
  const [showQr, setShowQr] = useState(true);
  const seen = useRef('');
  const upload = useRef(null);

  function newSession() {
    try { sessionStorage.removeItem(KEY); } catch { /* ignore */ }
    seen.current = ''; setEntry(null); setError(''); setShowQr(true); setSession(null);
  }

  useEffect(() => {
    if (session && session.city === cityId) return undefined;
    let live = true;
    api(`/api/pair/sessions?city=${encodeURIComponent(cityId)}`, { method: 'POST' })
      .then((s) => { if (live) { save(s); setSession(s); } })
      .catch((err) => { if (live) setError(err.message); });
    return () => { live = false; };
  }, [session, cityId]);

  useEffect(() => {
    if (!session) return undefined;
    let stop = false;
    async function poll() {
      try {
        const state = await api(`/api/pair/sessions/${encodeURIComponent(session.session_id)}`, { timeoutMs: 8000 });
        const latest = state.latest;
        const key = latest ? `${latest.seq}:${latest.version}` : '';
        if (!stop && key !== seen.current) {
          seen.current = key; setEntry(latest);
          if (latest) setShowQr(false);
        }
        if (!stop) setError('');
      } catch (err) {
        if (stop) return;
        if (/hết hạn|không tồn tại/.test(err.message)) { newSession(); return; }
        setError(err.message);
      }
    }
    poll();
    const timer = setInterval(poll, 1200);
    return () => { stop = true; clearInterval(timer); };
  }, [session]);

  async function resolve(index, request) {
    const updated = await api(`/api/pair/sessions/${encodeURIComponent(session.session_id)}/results/${entry.seq}/objects/${index}/resolve`,
      { method: 'POST', json: request });
    seen.current = `${updated.seq}:${updated.version}`; setEntry(updated);
  }

  async function showDemo(item) {
    setError('');
    try {
      const updated = await api(`/api/pair/sessions/${encodeURIComponent(session.session_id)}/demo/${item.id}`, { method: 'POST' });
      seen.current = `${updated.seq}:${updated.version}`; setEntry(updated); setShowQr(false);
    } catch (err) { setError(err.message); }
  }

  async function uploadHere(file) {
    if (!file) return;
    setError('');
    try {
      const prepared = await prepareImage(file);
      const form = new FormData(); form.append('file', prepared.file);
      URL.revokeObjectURL(prepared.url);
      const updated = await api(`/api/pair/sessions/${encodeURIComponent(session.session_id)}/analyze?source=display`, { method: 'POST', form });
      seen.current = `${updated.seq}:${updated.version}`; setEntry(updated); setShowQr(false);
    } catch (err) { setError(err.message); }
  }

  const link = session ? phoneUrl(window.location, session) : '';
  const reachable = session ? phoneUrlReachable(window.location, session) : false;
  return <div className="page display">
    <div className="display-bar">
      <h1>Màn hình lớn</h1>
      {city && <p className="muted">Thùng theo {cityId === 'danang' ? 'Luật Bảo vệ môi trường 2020 (Đà Nẵng)' : `tờ hướng dẫn của ${city.name_vi}`}. Đổi thành phố ở đầu trang sẽ tạo phiên mới.</p>}
      <div className="display-actions">
        <button type="button" className="btn btn-line" onClick={() => setShowQr((v) => !v)}>{showQr ? 'Ẩn mã QR' : 'Hiện mã QR'}</button>
        <button type="button" className="btn btn-line" onClick={() => upload.current?.click()}>Tải ảnh từ máy này</button>
        <button type="button" className="btn btn-line" onClick={newSession}>Phiên mới</button>
        <input ref={upload} hidden type="file" accept="image/*" onChange={(e) => { uploadHere(e.target.files?.[0]); e.target.value = ''; }} />
      </div>
    </div>
    {error && <p role="alert" className="error">{error}</p>}
    {session && <DemoGallery onPick={showDemo} busy={false} />}
    {session && showQr && <div className="qr-panel panel">
      <img className="qr" src={`/api/pair/qr.svg?data=${encodeURIComponent(link)}`} alt="Mã QR để mở trang chụp ảnh trên điện thoại" />
      <div>
        <h2>Quét mã bằng điện thoại để chụp rác</h2>
        <ol>
          <li>Điện thoại và máy này dùng chung Wi-Fi, hoặc điện thoại bắt hotspot của máy này.</li>
          <li>Mở camera điện thoại, quét mã QR.</li>
          <li>Bấm <b>Chụp ảnh</b>. Kết quả hiện trên điện thoại và trên màn hình này.</li>
        </ol>
        <p className="small link-text">{link}</p>
        {!reachable && <p className="error small">Máy này chưa có địa chỉ trong mạng nội bộ nên điện thoại không mở được link. Bật Wi-Fi hoặc hotspot rồi bấm Phiên mới.</p>}
      </div>
    </div>}
    {!entry && session && <p className="status waiting">Đang chờ ảnh từ điện thoại.</p>}
    {entry && <>
      <p className="muted small">Ảnh số {entry.seq}, gửi từ {entry.source === 'phone' ? 'điện thoại' : entry.source === 'demo' ? 'bộ ảnh mẫu' : 'máy này'} lúc {new Date(entry.received_at * 1000).toLocaleTimeString('vi-VN')}</p>
      <ResultView key={entry.seq} large imageUrl={entry.image_url} result={entry.result} onResolve={resolve} />
    </>}
  </div>;
}
