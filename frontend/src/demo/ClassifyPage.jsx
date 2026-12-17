import { useEffect, useRef, useState } from 'react';
import BinStrip from './BinStrip.jsx';
import { CityNote } from './CityBar.jsx';
import DemoGallery from './DemoGallery.jsx';
import ReportPanel from './ReportPanel.jsx';
import ResultView from './ResultView.jsx';
import { api, prepareImage } from './api.js';
import { thumbnail, upsertHistory } from './history.js';
import { CameraIcon, PhotoIcon } from './icons.jsx';
import { gpsFromFile } from './location.mjs';
import { binText, needsRecity, replaceDecision } from './logic.mjs';

const SUSPICIONS = [
  ['medical_suspected', 'Tôi nghi đây là rác y tế'],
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
  return <section className="suspicion" aria-label="Báo nghi ngờ nguy hại">
    {!guide && <>
      <p className="muted">Camera không nhận ra được kim tiêm, găng tay hay vật phóng xạ một cách đáng tin. Nếu bạn nghi ngờ:</p>
      <div className="suspicion-row">{SUSPICIONS.map(([type, text]) =>
        <button key={type} type="button" className="btn btn-danger-line" onClick={() => open(type)}>{text}</button>)}</div>
    </>}
    {error && <p role="alert" className="error">{error}</p>}
    {guide && <div className="notice tone-hazard">
      <h3>{guide.title}</h3>
      <ol>{guide.steps.map((s) => <li key={s}>{s}</li>)}</ol>
      {guide.avoid?.length > 0 && <ul>{guide.avoid.map((s) => <li key={s}>{s}</li>)}</ul>}
      <p className="muted">{guide.limitations?.[0]}</p>
      <button type="button" className="btn btn-line" onClick={() => setGuide(null)}>Đóng hướng dẫn</button>
    </div>}
  </section>;
}

/** Search the city's sheet by name: for what the camera cannot recognise (mattress, spray can, lamp...). */
function Lookup({ city }) {
  const [query, setQuery] = useState('');
  const [found, setFound] = useState(null);
  const [error, setError] = useState('');
  useEffect(() => {
    const q = query.trim();
    if (q.length < 2) return undefined;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      api(`/api/decision/lookup?city=${encodeURIComponent(city.id)}&q=${encodeURIComponent(q)}`, { signal: controller.signal })
        .then((r) => { setFound(r); setError(''); }).catch((err) => { if (!controller.signal.aborted) setError(err.message); });
    }, 250);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [query, city.id]);
  const shown = query.trim().length >= 2 ? found : null;
  return <section className="lookup" aria-label="Tra cứu theo tên vật">
    <label>Không chụp được, hoặc camera không nhận ra? Tìm theo tên vật
      <input type="search" value={query} maxLength={60} onChange={(e) => setQuery(e.target.value)} placeholder="Ví dụ: nệm, bình xịt, pin sạc, chai dầu gội" />
    </label>
    {error && <p role="alert" className="error">{error}</p>}
    {shown?.note && <p className="muted small">{shown.note}</p>}
    {shown && !shown.note && shown.items.length === 0 && <p className="muted">Tờ hướng dẫn của {city.name_vi} không có mục này. Hỏi đơn vị thu gom của thành phố.</p>}
    {shown?.items?.length > 0 && <ul className="lookup-list">{shown.items.map((d) => <li key={d.item.id}>
      <p className="lookup-name">{d.item.name_vi}</p>
      {d.bin && <p className={d.bin.kind === 'hazard' || d.bin.kind === 'caution' ? 'tone-text-hazard' : 'tag-bin'}>{binText(d.bin)}</p>}
      {d.parts?.length > 0 && <ul className="tag-parts">{d.parts.map((p) => <li key={p.name_vi}><b>{p.name_vi}:</b> {binText(p.bin)}</li>)}</ul>}
      {!d.bin && !d.parts?.length && <p className="muted">{d.message_vi}</p>}
      {d.instruction_vi && <p className="small">{d.instruction_vi}</p>}
      {d.item.note && <p className="muted small">Cách xếp: {d.item.note}</p>}
    </li>)}</ul>}
  </section>;
}

export default function ClassifyPage({ pairId = null, city = null, onPhotoLocation = null, locationNote = null }) {
  const cityId = city?.id || 'danang';
  const [photo, setPhoto] = useState(null);       // {file, url, width, height} of a camera/gallery photo
  const [photoGps, setPhotoGps] = useState(null); // EXIF GPS of that photo: sent only if the user sends a litter report (ADR D20)
  const [result, setResult] = useState(null);
  const [seq, setSeq] = useState(null);
  const [imageUrl, setImageUrl] = useState('');
  const [status, setStatus] = useState('idle');   // idle | preparing | analysing | done | error
  const [error, setError] = useState('');
  const [consent, setConsent] = useState('none'); // none | asking | sending | sent
  const camera = useRef(null);
  const gallery = useRef(null);
  const job = useRef(0);
  const entry = useRef({ id: '', thumb: null, source: '' });
  const requested = useRef('');                   // "<analysis_id>:<city>" last re-mapped (never loops)
  const lastInput = useRef(null);                 // {kind: 'photo', prepared} | {kind: 'demo', item} on screen
  // Grounding DINO names objects, not waste (a clean cafe is full of furniture): the presenter can switch it off.
  const [openVocab, setOpenVocab] = useState(() => { try { return localStorage.getItem('waste-open-vocab') !== '0'; } catch { return true; } });

  useEffect(() => () => { if (photo?.url) URL.revokeObjectURL(photo.url); }, [photo]);

  async function remember(body, url, source) {
    entry.current = { id: `${Date.now()}`, at: Date.now(), thumb: await thumbnail(url), source };
    upsertHistory(body, entry.current);
  }

  /** Analyse a photo or demo item for one city; fresh = a new picture (new history entry). */
  async function run(input, useCity, fresh = true, withOpenVocab = openVocab) {
    const ov = `open_vocab=${withOpenVocab ? 1 : 0}`;
    const my = ++job.current;
    setError(''); setResult(null); setConsent('none'); setStatus('analysing');
    try {
      let body;
      if (input.kind === 'photo') {
        const form = new FormData(); form.append('file', input.prepared.file);
        if (pairId) {
          const e = await api(`/api/pair/sessions/${encodeURIComponent(pairId)}/analyze?source=phone&${ov}`, { method: 'POST', form });
          if (my !== job.current) return;
          setSeq(e.seq); body = e.result;
        } else {
          body = await api(`/api/decision/analyze?city=${encodeURIComponent(useCity)}&${ov}`, { method: 'POST', form });
        }
      } else {
        const path = pairId ? `/api/pair/sessions/${encodeURIComponent(pairId)}/demo/${input.item.id}?${ov}`
          : `/api/demo/set/${input.item.id}/analyze?city=${encodeURIComponent(useCity)}&${ov}`;
        const e = await api(path, { method: 'POST' });
        if (my !== job.current) return;
        if (pairId) setSeq(e.seq);
        body = pairId ? e.result : e;
      }
      if (my !== job.current) return;
      lastInput.current = input;
      setResult(body); setStatus('done');
      if (fresh || !entry.current.id) remember(body, input.kind === 'photo' ? input.prepared.url : input.item.image_url, input.kind === 'photo' ? 'photo' : 'demo');
      else upsertHistory(body, entry.current);
    } catch (err) {
      if (my === job.current) { setError(err.message); setStatus('error'); }
    }
  }

  /** Same picture, another city: re-map bins from the cached analysis (rule layer only, no model call). */
  async function recity(useCity) {
    const my = ++job.current;
    requested.current = `${result.analysis_id}:${useCity}`;
    setError(''); setConsent('none'); setStatus('mapping');
    try {
      const body = await api(`/api/decision/analyses/${encodeURIComponent(result.analysis_id)}/city?city=${encodeURIComponent(useCity)}`, { method: 'POST' });
      if (my !== job.current) return;
      setResult(body); setStatus('done');
      if (entry.current.id) upsertHistory(body, entry.current);
    } catch (err) {
      if (my !== job.current) return;
      setResult(null); setError(err.message); setStatus('error');   // never show bins of the wrong city
    }
  }

  async function choose(file) {
    if (!file) return;
    const my = ++job.current;
    setError(''); setResult(null); setConsent('none'); setStatus('preparing');
    try {
      // GPS is read from the original file (the re-encoded upload carries no EXIF): it becomes a city for the bins,
      // and stays in the browser unless the user sends a litter report about this photo.
      const [gps, prepared] = await Promise.all([gpsFromFile(file), prepareImage(file)]);
      if (my !== job.current) return;
      setPhotoGps(gps);
      setPhoto(prepared); setImageUrl(prepared.url);
      const useCity = onPhotoLocation ? onPhotoLocation(gps) : cityId;
      await run({ kind: 'photo', prepared }, useCity);
    } catch (err) {
      if (my === job.current) { setError(err.message); setStatus('error'); }
    }
  }

  function pickDemo(item) {
    setPhoto(null); setImageUrl(item.image_url);
    run({ kind: 'demo', item }, cityId);
  }

  function switchOpenVocab(on) {
    setOpenVocab(on);
    try { localStorage.setItem('waste-open-vocab', on ? '1' : '0'); } catch { /* per-device convenience only */ }
    // The user asked for it: analyse the picture on screen again with or without the branch.
    if (status === 'done' && lastInput.current) run(lastInput.current, result?.city?.id || cityId, false, on);
  }

  // The city changed (picker, location button), or a result arrived for an older city: re-map its bins.
  useEffect(() => {
    if (needsRecity({ paired: Boolean(pairId), status, result, cityId, requested: requested.current })) recity(cityId);
  }, [cityId, result, status]); // eslint-disable-line react-hooks/exhaustive-deps

  async function resolve(index, request) {
    let next;
    if (pairId) {
      const e = await api(`/api/pair/sessions/${encodeURIComponent(pairId)}/results/${seq}/objects/${index}/resolve`, { method: 'POST', json: request });
      next = e.result;
    } else {
      const decision = await api('/api/decision/resolve', { method: 'POST', json: request });
      next = replaceDecision(result, index, decision, request);
    }
    setResult(next);
    if (entry.current.id) upsertHistory(next, entry.current);
  }

  async function sendContribution(feedback = null) {
    const demo = lastInput.current?.kind === 'demo' ? lastInput.current.item : null;
    const form = new FormData();
    if (photo) {
      form.append('file', photo.file);
    } else if (demo && feedback) {
      const response = await fetch(demo.image_url, { credentials: 'same-origin' });
      if (!response.ok) throw new Error('Không tải được ảnh mẫu để gửi góp ý.');
      form.append('file', await response.blob(), 'demo.jpg');
    } else {
      throw new Error('Không tìm thấy ảnh để gửi.');
    }
    form.append('consent', 'true');
    const meta = { via: pairId ? 'phone_paired' : 'web', city: result.city?.id || null };
    if (feedback) {
      meta.feedback = { ...feedback, ...(demo ? { demo_id: demo.id } : {}) };
    } else {
      meta.objects = result.objects.map((o) => ({ group: o.decision.group, state: o.decision.state, answers: o.answers || null }));
    }
    form.append('meta', JSON.stringify(meta));
    await api('/api/decision/contribute', { method: 'POST', form });
  }

  async function contribute() {
    setConsent('sending');
    try {
      await sendContribution();
      setConsent('sent');
    } catch (err) { setError(err.message); setConsent('asking'); }
  }

  const busy = status === 'preparing' || status === 'analysing' || status === 'mapping';
  return <div className="page classify">
    {pairId && <p className="notice tone-accept">Điện thoại đã nối với màn hình lớn. Ảnh bạn chụp sẽ hiện ở cả hai nơi.</p>}

    {!result && !busy && <header className="intro">
      <h1>Rác này bỏ vào thùng nào?</h1>
      <p className="lead">Chụp một vài vật rác, đủ sáng, vật chiếm phần lớn khung hình. Hệ thống khoanh từng vật và chỉ ra thùng {cityId === 'danang'
        ? 'theo Luật Bảo vệ môi trường 2020' : `theo tờ hướng dẫn của ${city?.name_vi}`}, hỏi lại khi camera không nhìn chắc được.</p>
      {city && cityId !== 'danang' && <p className="muted small">Nguồn: {city.source?.title}. {city.source?.note}</p>}
      {city && city.bins.length > 4
        ? <details className="bin-list"><summary>Xem {city.bins.length} loại thùng của {city.name_vi}</summary><BinStrip city={city} /></details>
        : <BinStrip city={city} />}
    </header>}

    <div className="capture">
      <button type="button" className="btn btn-ink btn-big" disabled={busy} onClick={() => camera.current?.click()}><CameraIcon /> Chụp ảnh</button>
      <button type="button" className="btn btn-line btn-big" disabled={busy} onClick={() => gallery.current?.click()}><PhotoIcon /> Chọn ảnh</button>
      <input ref={camera} hidden type="file" accept="image/*" capture="environment" onChange={(e) => { choose(e.target.files?.[0]); e.target.value = ''; }} />
      <input ref={gallery} hidden type="file" accept="image/*" onChange={(e) => { choose(e.target.files?.[0]); e.target.value = ''; }} />
    </div>
    <label className="ov-toggle">
      <input type="checkbox" checked={openVocab} disabled={busy} onChange={(e) => switchOpenVocab(e.target.checked)} />
      <span>Tìm cả đồ cồng kềnh, đồ điện <span className="muted">(model mở rộng, thử nghiệm: nó nhận ra đồ vật nhưng không biết đồ đó có phải rác, nên chỉ gợi ý để bạn xác nhận)</span></span>
    </label>

    <DemoGallery onPick={pickDemo} busy={busy} />
    {status === 'preparing' && <p role="status" className="status">Đang chuẩn bị ảnh…</p>}
    {status === 'analysing' && <p role="status" className="status">Đang phân tích ảnh…</p>}
    {status === 'mapping' && <p role="status" className="status">Đang áp dụng quy định của {city?.name_vi || 'thành phố đã chọn'} (không chạy lại model)…</p>}
    {error && <p role="alert" className="error">{error}</p>}
    {!result && busy && imageUrl && <img className="preview" src={imageUrl} alt="Ảnh đang được phân tích" />}

    {result && <ResultView key={imageUrl} imageUrl={imageUrl} result={result} onResolve={resolve} onContribute={sendContribution}
      note={locationNote?.text || locationNote?.area ? <CityNote {...locationNote} /> : null} />}

    {result && photo && <ReportPanel key={imageUrl} photo={photo} gps={photoGps} result={result} />}

    {result && photo && <section className="consent" aria-label="Gửi ảnh cho nhóm">
      {consent === 'none' && <button type="button" className="btn btn-line" onClick={() => setConsent('asking')}>Gửi ảnh này cho nhóm phát triển</button>}
      {consent === 'asking' && <div className="consent-box">
        <p>Ảnh và câu trả lời của bạn sẽ được lưu trên máy chủ của nhóm để người duyệt gán nhãn, và có thể được dùng để huấn luyện lại model. Ảnh không dùng làm tập kiểm thử. Ảnh được lưu không kèm thông tin EXIF hay vị trí GPS, chỉ kèm tên thành phố. Đừng gửi ảnh có mặt người, biển số xe hay giấy tờ.</p>
        <button type="button" className="btn btn-ink" onClick={contribute}>Đồng ý gửi</button>
        <button type="button" className="btn btn-line" onClick={() => setConsent('none')}>Không gửi</button>
      </div>}
      {consent === 'sending' && <p role="status">Đang gửi ảnh…</p>}
      {consent === 'sent' && <p className="ok">Đã gửi ảnh cho nhóm.</p>}
    </section>}
    {!result && !busy && <p className="muted small">Ảnh chỉ được phân tích rồi bỏ; máy chủ không lưu ảnh trừ khi bạn bấm gửi.</p>}

    {city && !pairId && <Lookup city={city} />}
    <SuspicionHelp />
  </div>;
}
