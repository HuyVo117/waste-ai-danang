import { useEffect, useState } from 'react';
import { api } from './api.js';
import { BinIcon } from './icons.jsx';

const ITEMS = [
  ['battery', 'Pin, sạc dự phòng, ắc quy'],
  ['e_waste', 'Đồ điện tử hỏng'],
  ['medical_sharp', 'Kim tiêm, vật sắc nhọn y tế'],
  ['medical_suspected', 'Khẩu trang, găng tay, bông băng đã dùng'],
  ['radiation_suspected', 'Vật nghi có phóng xạ'],
];
const CONDITIONS = [['intact_cool', 'Nguyên vẹn, không nóng'], ['damaged', 'Phồng, móp, rò rỉ'], ['hot_or_smoking', 'Đang nóng hoặc bốc khói']];

export default function CollectPage() {
  const [item, setItem] = useState('battery');
  const [condition, setCondition] = useState('intact_cool');
  const [guide, setGuide] = useState(null);
  const [contacts, setContacts] = useState(null);
  const [error, setError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    api('/api/safety/collection-contacts?city=Đà Nẵng&material=battery', { signal: controller.signal })
      .then(setContacts).catch((err) => { if (!controller.signal.aborted) setError(err.message); });
    return () => controller.abort();
  }, []);

  async function ask(event) {
    event.preventDefault(); setError('');
    try {
      setGuide(await api('/api/safety/assess', { method: 'POST',
        json: { item_type: item, battery_condition: item === 'battery' ? condition : 'not_assessed', city: 'Đà Nẵng' } }));
    } catch (err) { setError(err.message); }
  }

  return <div className="page collect">
    <header className="page-head">
      <h1>Thu gom và rác nguy hại</h1>
      <p className="lead">Pin, rác y tế và vật nghi phóng xạ không bỏ vào thùng thường. Chọn loại vật để xem cách giữ an toàn và nơi có thể liên hệ.</p>
    </header>
    <div className="collect-layout">
      <form className="panel" onSubmit={ask}>
        <h2><BinIcon kind="hazardous" size={24} /> Bạn đang có vật gì?</h2>
        <fieldset className="radio-list"><legend className="sr-only">Loại vật</legend>
          {ITEMS.map(([value, label]) => <label key={value}><input type="radio" name="item" value={value} checked={item === value} onChange={() => setItem(value)} />{label}</label>)}
        </fieldset>
        {item === 'battery' && <fieldset className="radio-list"><legend>Tình trạng pin</legend>
          {CONDITIONS.map(([value, label]) => <label key={value}><input type="radio" name="condition" value={value} checked={condition === value} onChange={() => setCondition(value)} />{label}</label>)}
        </fieldset>}
        <button type="submit" className="btn btn-ink">Xem cách xử lý</button>
      </form>
      <section className="panel" aria-live="polite">
        {!guide && <p className="muted">Hướng dẫn sẽ hiện ở đây.</p>}
        {guide && <>
          <h2 className={guide.status === 'HAZARD_SUSPECTED' ? 'tone-text-hazard' : ''}>{guide.title}</h2>
          {guide.risks?.length > 0 && <ul className="risks">{guide.risks.map((r) => <li key={r}>{r}</li>)}</ul>}
          <h3>Làm gì</h3>
          <ol>{guide.steps.map((s) => <li key={s}>{s}</li>)}</ol>
          {guide.avoid?.length > 0 && <><h3>Không làm</h3><ul>{guide.avoid.map((s) => <li key={s}>{s}</li>)}</ul></>}
          {guide.sources?.length > 0 && <p className="muted small">Nguồn: {guide.sources.map((s, i) => <span key={s}>{i ? ', ' : ''}<a href={s} target="_blank" rel="noreferrer">{new URL(s).hostname}{new URL(s).pathname.length > 1 ? new URL(s).pathname.slice(0, 28) + (new URL(s).pathname.length > 28 ? '…' : '') : ''}</a></span>)}</p>}
          <p className="muted small">{guide.limitations?.[0]}</p>
        </>}
      </section>
    </div>
    {error && <p role="alert" className="error">{error}</p>}
    <section className="panel">
      <h2>Điểm nhận pin cũ ở Đà Nẵng</h2>
      <p className="muted">{contacts?.notice}</p>
      {contacts && contacts.items.length === 0 && <p>Chưa có điểm nào có nguồn kiểm chứng.</p>}
      <ul className="contact-list">{contacts?.items.map((c) => <li key={c.id}>
        <p className="contact-name">{c.address}</p>
        <p className="muted small">{c.notes}</p>
        <p className="small">Nguồn: <a href={c.source_url} target="_blank" rel="noreferrer">{new URL(c.source_url).hostname}</a>, kiểm tra ngày {c.source_checked_on}; chưa xác nhận còn nhận pin.</p>
      </li>)}</ul>
      <p className="muted small">Hệ thống chỉ hiện điểm có nguồn công bố. Với rác y tế và vật nghi phóng xạ, hãy hỏi trạm y tế hoặc UBND phường nơi bạn ở.</p>
    </section>
  </div>;
}
