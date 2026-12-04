import { useEffect, useRef, useState } from 'react';
import DemoGallery from './DemoGallery.jsx';
import ResultView from './ResultView.jsx';
import { api, prepareImage } from './api.js';
import { replaceDecision } from './logic.mjs';

const SUSPICIONS = [
  ['medical_suspected', 'Tôi nghi đây là rác y tế (khẩu trang, găng tay, kim tiêm)'],
  ['radiation_suspected', 'Tôi nghi vật này có phóng xạ'],
];

/** User-reported suspicion -> precautionary guidance (the camera cannot confirm or rule these out). */
function SuspicionHelp() {
  const [guide, setGuide] = useState(null);
  const [error, setError] = useState('');
  async function open(itemType) {
    setError('');
    try { setGuide(await api('/api/safety/assess', { method: 'POST', json: { item_type: itemType } })); }
    catch (err) { setError(err.message); }
  }
  return <section className="radiation">
    {!guide && <div className="suspicion-row">{SUSPICIONS.map(([type, text]) =>
      <button key={type} type="button" className="ghost danger-text" onClick={() => open(type)}>{text}</button>)}</div>}
    {error && <p role="alert" className="error">{error}</p>}
    {guide && <div className="banner tone-hazard">
      <b>{guide.title}</b>
      <ol>{guide.steps.map((s) => <li key={s}>{s}</li>)}</ol>
      {guide.avoid?.length > 0 && <ul>{guide.avoid.map((s) => <li key={s}>{s}</li>)}</ul>}
      <p className="small">{guide.limitations?.[0]}</p>
      <button type="button" className="ghost" onClick={() => setGuide(null)}>Đóng</button>
    </div>}
  </section>;
}

export default function ClassifyPage({ pairId = null }) {
  const [photo, setPhoto] = useState(null);       // {file, url, width, height}
  const [result, setResult] = useState(null);
  const [seq, setSeq] = useState(null);
  const [imageUrl, setImageUrl] = useState('');
  const [status, setStatus] = useState('idle');   // idle | preparing | analysing | done | error
  const [error, setError] = useState('');
  const [consent, setConsent] = useState('none'); // none | asking | sending | sent
  const camera = useRef(null);
  const gallery = useRef(null);
  const job = useRef(0);

  useEffect(() => () => { if (photo?.url) URL.revokeObjectURL(photo.url); }, [photo]);

  async function choose(file) {
    if (!file) return;
    const my = ++job.current;
    setError(''); setResult(null); setConsent('none'); setStatus('preparing');
    try {
      const prepared = await prepareImage(file);
      if (my !== job.current) return;
      setPhoto(prepared); setImageUrl(prepared.url); setStatus('analysing');
      const form = new FormData(); form.append('file', prepared.file);
      if (pairId) {
        const entry = await api(`/api/pair/sessions/${encodeURIComponent(pairId)}/analyze?source=phone`, { method: 'POST', form });
        if (my !== job.current) return;
        setSeq(entry.seq); setResult(entry.result);
      } else {
        const body = await api('/api/decision/analyze', { method: 'POST', form });
        if (my !== job.current) return;
        setResult(body);
      }
      setStatus('done');
    } catch (err) {
      if (my === job.current) { setError(err.message); setStatus('error'); }
    }
  }

  async function pickDemo(item) {
    const my = ++job.current;
    setError(''); setResult(null); setConsent('none'); setPhoto(null); setImageUrl(item.image_url); setStatus('analysing');
    try {
      const path = pairId ? `/api/pair/sessions/${encodeURIComponent(pairId)}/demo/${item.id}` : `/api/demo/set/${item.id}/analyze`;
      const body = await api(path, { method: 'POST' });
      if (my !== job.current) return;
      if (pairId) { setSeq(body.seq); setResult(body.result); } else setResult(body);
      setStatus('done');
    } catch (err) {
      if (my === job.current) { setError(err.message); setStatus('error'); }
    }
  }

  async function resolve(index, request) {
    if (pairId) {
      const entry = await api(`/api/pair/sessions/${encodeURIComponent(pairId)}/results/${seq}/objects/${index}/resolve`, { method: 'POST', json: request });
      setResult(entry.result);
    } else {
      const decision = await api('/api/decision/resolve', { method: 'POST', json: request });
      setResult((r) => replaceDecision(r, index, decision, request));
    }
  }

  async function contribute() {
    setConsent('sending');
    try {
      const form = new FormData();
      form.append('file', photo.file);
      form.append('consent', 'true');
      form.append('meta', JSON.stringify({ via: pairId ? 'phone_paired' : 'web',
        objects: result.objects.map((o) => ({ group: o.decision.group, state: o.decision.state, answers: o.answers || null })) }));
      await api('/api/decision/contribute', { method: 'POST', form });
      setConsent('sent');
    } catch (err) { setError(err.message); setConsent('asking'); }
  }

  const busy = status === 'preparing' || status === 'analysing';
  return <section className="page classify">
    {pairId && <p className="pair-note">Đã ghép với màn hình lớn — ảnh bạn chụp sẽ hiện ở đó.</p>}
    <div className="capture-row">
      <button type="button" className="primary big" disabled={busy} onClick={() => camera.current?.click()}>📷 Chụp ảnh</button>
      <button type="button" className="secondary big" disabled={busy} onClick={() => gallery.current?.click()}>🖼️ Chọn ảnh có sẵn</button>
      <input ref={camera} hidden type="file" accept="image/*" capture="environment" onChange={(e) => { choose(e.target.files?.[0]); e.target.value = ''; }} />
      <input ref={gallery} hidden type="file" accept="image/*" onChange={(e) => { choose(e.target.files?.[0]); e.target.value = ''; }} />
    </div>
    <DemoGallery onPick={pickDemo} busy={busy} />
    {status === 'preparing' && <p role="status" className="status">Đang chuẩn bị ảnh…</p>}
    {status === 'analysing' && <p role="status" className="status">Đang phân tích… (thường dưới 1 giây)</p>}
    {error && <p role="alert" className="error">{error}</p>}
    {!result && !busy && photo && imageUrl && <img className="preview" src={imageUrl} alt="Ảnh vừa chọn" />}
    {!photo && !result && !busy && <div className="hint">
      <p>Chụp một hoặc vài vật rác, đủ sáng, vật chiếm phần lớn khung hình.</p>
      <p className="small">Ảnh chỉ được xử lý rồi bỏ; không lưu lại trừ khi bạn bấm đồng ý gửi.</p>
    </div>}
    {result && <ResultView imageUrl={imageUrl} result={result} onResolve={resolve} />}
    {result && photo && <div className="consent">
      {consent === 'none' && <button type="button" className="ghost" onClick={() => setConsent('asking')}>Gửi ảnh này để nhóm cải thiện model</button>}
      {consent === 'asking' && <div className="consent-box">
        <p>Ảnh và câu trả lời của bạn sẽ được lưu trên máy chủ của nhóm, chỉ để người duyệt gán nhãn và có thể dùng để huấn luyện lại. Ảnh <b>không</b> dùng làm tập test. Tránh chụp mặt người, biển số hay giấy tờ.</p>
        <button type="button" className="primary" onClick={contribute}>Đồng ý gửi</button>
        <button type="button" className="ghost" onClick={() => setConsent('none')}>Không gửi</button>
      </div>}
      {consent === 'sending' && <p role="status">Đang gửi…</p>}
      {consent === 'sent' && <p className="ok">Đã gửi. Cảm ơn bạn!</p>}
    </div>}
    <SuspicionHelp />
  </section>;
}
