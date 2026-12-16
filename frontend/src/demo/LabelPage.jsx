import { useCallback, useEffect, useRef, useState } from 'react';
import { api } from './api.js';
import { boxFromPoints, imagePoint } from './feedback.mjs';

const CLASS_VI = {
  bottle_jar: 'Chai / lọ', can: 'Lon', cup: 'Cốc', carton: 'Hộp carton', cap_lid: 'Nắp', bag_film_wrapper: 'Túi / màng / vỏ gói',
  paper: 'Giấy', cigarette: 'Đầu lọc thuốc lá', other_litter: 'Rác khác', styrofoam: 'Xốp',
  medical: 'Rác y tế', battery: 'Pin',
};
const nameOf = (c) => (CLASS_VI[c] ? `${CLASS_VI[c]} (${c})` : c);

/** Hand labelling: draw boxes, pick a class, save YOLO labels. No model output is ever shown here. */
export default function LabelPage() {
  const [sets, setSets] = useState([]);
  const [setId, setSetId] = useState(() => { try { return localStorage.getItem('waste-label-set') || ''; } catch { return ''; } });
  const [labeler, setLabeler] = useState(() => { try { return localStorage.getItem('waste-labeler') || ''; } catch { return ''; } });
  const [list, setList] = useState(null);         // {classes, images: [{name, labeled, boxes}]}
  const [current, setCurrent] = useState(null);   // image name
  const [doc, setDoc] = useState(null);           // {width, height, labeled, locked_by}
  const [boxes, setBoxes] = useState([]);         // [{cls, box: [x1, y1, x2, y2] normalised}]
  const [cls, setCls] = useState(0);
  const [selected, setSelected] = useState(null);
  const [draft, setDraft] = useState(null);
  const [dirty, setDirty] = useState(false);
  const [msg, setMsg] = useState({ text: '', bad: false });
  const drag = useRef(null);
  const base = setId ? `/api/label/sets/${setId.split('/').map(encodeURIComponent).join('/')}` : '';

  useEffect(() => { api('/api/label/sets').then((r) => setSets(r.sets)).catch((e) => setMsg({ text: e.message, bad: true })); }, []);
  const loadList = useCallback(() => {
    if (!base) return;
    api(`${base}/images`).then(setList).catch((e) => setMsg({ text: e.message, bad: true }));
  }, [base]);
  useEffect(() => { loadList(); }, [loadList]);

  function open(name) {
    if (dirty && !window.confirm('Ảnh này chưa lưu. Bỏ thay đổi?')) return;
    setCurrent(name); setDoc(null); setBoxes([]); setSelected(null); setDirty(false); setMsg({ text: '', bad: false });
    api(`${base}/images/${encodeURIComponent(name)}/labels`).then((r) => { setDoc(r); setBoxes(r.boxes); })
      .catch((e) => setMsg({ text: e.message, bad: true }));
  }

  async function save(next = false) {
    if (!labeler.trim()) { setMsg({ text: 'Nhập tên người gắn nhãn trước khi lưu.', bad: true }); return; }
    try {
      const r = await api(`${base}/images/${encodeURIComponent(current)}/labels`, { method: 'PUT', json: { boxes, labeler: labeler.trim() } });
      api('/api/label/sets').then((s) => setSets(s.sets)).catch(() => {}); setDirty(false); setMsg({ text: `Đã lưu ${r.boxes} box.`, bad: false });
      setList((l) => ({ ...l, images: l.images.map((i) => (i.name === current ? { ...i, labeled: true, boxes: r.boxes } : i)) }));
      if (next) {
        // next unlabeled image AFTER this one (wrapping), so labellers who start at different numbers don't collide
        const at = list.images.findIndex((i) => i.name === current);
        const rest = [...list.images.slice(at + 1), ...list.images.slice(0, at)].filter((i) => !i.labeled);
        if (rest.length) { setDirty(false); setTimeout(() => open(rest[0].name)); }
      }
    } catch (e) { setMsg({ text: e.message, bad: true }); }
  }

  function edit(nextBoxes) { setBoxes(nextBoxes); setDirty(true); }
  const readOnly = Boolean(doc?.locked_by);

  function down(e) {
    if (readOnly || e.button !== 0 || e.target.dataset.box) return;
    const start = imagePoint(e, e.currentTarget.getBoundingClientRect());
    drag.current = { start, pointer: e.pointerId };
    e.currentTarget.setPointerCapture(e.pointerId);
    setDraft([...start, ...start]);
  }
  function move(e) {
    if (drag.current?.pointer !== e.pointerId) return;
    setDraft(boxFromPoints(drag.current.start, imagePoint(e, e.currentTarget.getBoundingClientRect())));
  }
  function up(e) {
    if (drag.current?.pointer !== e.pointerId) return;
    const frame = e.currentTarget.getBoundingClientRect();
    const box = boxFromPoints(drag.current.start, imagePoint(e, frame));
    drag.current = null; setDraft(null);
    if ((box[2] - box[0]) * frame.width >= 4 && (box[3] - box[1]) * frame.height >= 4) {
      edit([...boxes, { cls, box }]); setSelected(boxes.length);
    }
  }

  useEffect(() => {
    function key(e) {
      if (!current || readOnly || ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
      const n = Number(e.key);
      if (n >= 1 && n <= 9 && list && n <= list.classes.length) {
        setCls(n - 1);
        if (selected !== null) edit(boxes.map((b, i) => (i === selected ? { ...b, cls: n - 1 } : b)));
      } else if ((e.key === 'Delete' || e.key === 'Backspace') && selected !== null) {
        edit(boxes.filter((_, i) => i !== selected)); setSelected(null);
      } else if (e.key === 'Enter') { e.preventDefault(); save(true); }
    }
    window.addEventListener('keydown', key);
    return () => window.removeEventListener('keydown', key);
  });

  const classes = list?.classes || [];
  const done = list ? list.images.filter((i) => i.labeled).length : 0;
  return <div className="page label-page">
    <header className="page-head">
      <h1>Gắn nhãn tay</h1>
      <p className="lead">Kéo chuột trên ảnh để khoanh từng vật, chọn nhãn, rồi lưu. Trang này không hiện gợi ý của model: tập test chỉ được gắn nhãn bằng tay.
        Ảnh không có vật nào thì bấm "Ảnh không có vật".</p>
    </header>
    <div className="label-bar">
      <label>Tập ảnh
        <select value={setId} onChange={(e) => { setList(null); setCurrent(null); setDoc(null); setBoxes([]); setDirty(false); setSetId(e.target.value); try { localStorage.setItem('waste-label-set', e.target.value); } catch { /* convenience */ } }}>
          <option value="">Chọn tập</option>
          {sets.map((s) => <option key={s.id} value={s.id}>{s.id} ({s.labeled}/{s.images} đã gắn)</option>)}
        </select>
      </label>
      <label>Người gắn nhãn
        <input value={labeler} maxLength={60} onChange={(e) => { setLabeler(e.target.value); try { localStorage.setItem('waste-labeler', e.target.value); } catch { /* convenience */ } }} placeholder="Tên của bạn" />
      </label>
      {list && <p className="muted">Đã gắn {done}/{list.images.length} ảnh</p>}
    </div>
    {sets.length === 0 && <p className="empty">Chưa có tập ảnh nào. Nhập ảnh bằng <code>scripts/train_pool.py prepare</code> hoặc <code>eval/vn_selfshot.py prepare</code>.</p>}
    {msg.text && <p role="status" className={msg.bad ? 'error' : 'ok'}>{msg.text}</p>}

    {list && <div className="label-grid">
      <ol className="label-list" aria-label="Danh sách ảnh">
        {list.images.map((i) => <li key={i.name}>
          <button type="button" className={i.name === current ? 'active' : ''} onClick={() => open(i.name)}>
            <span>{i.labeled ? '✓' : '○'}</span> {i.name} {i.labeled && <span className="muted">({i.boxes})</span>}
          </button>
        </li>)}
        {list.images.length === 0 && <li className="empty">Tập này chưa có ảnh.</li>}
      </ol>

      {current && doc && <div className="label-main">
        {readOnly && <p className="notice tone-review">Ảnh thuộc tập đã khóa "{doc.locked_by}": chỉ xem, không sửa được.</p>}
        <div className="label-classes" role="radiogroup" aria-label="Nhãn cho box mới">
          {classes.map((c, i) => <button key={c} type="button" role="radio" aria-checked={cls === i} className={cls === i ? 'active' : ''}
            onClick={() => { setCls(i); if (selected !== null && !readOnly) edit(boxes.map((b, k) => (k === selected ? { ...b, cls: i } : b))); }}>
            {i < 9 ? `${i + 1}. ` : ''}{nameOf(c)}
          </button>)}
        </div>
        <div className="label-stage">
          <img src={`${base}/images/${encodeURIComponent(current)}/file`} alt={`Ảnh ${current}`} draggable={false} />
          <svg viewBox="0 0 1 1" preserveAspectRatio="none" onPointerDown={down} onPointerMove={move} onPointerUp={up}
            onPointerCancel={() => { drag.current = null; setDraft(null); }} aria-label="Vùng khoanh vật">
            {boxes.map((b, i) => <g key={i}>
              <rect data-box={i} x={b.box[0]} y={b.box[1]} width={b.box[2] - b.box[0]} height={b.box[3] - b.box[1]}
                className={i === selected ? 'label-box selected' : 'label-box'} vectorEffect="non-scaling-stroke"
                onPointerDown={(e) => { e.stopPropagation(); setSelected(i); }} />
            </g>)}
            {draft && <rect x={draft[0]} y={draft[1]} width={draft[2] - draft[0]} height={draft[3] - draft[1]} className="label-box draft" vectorEffect="non-scaling-stroke" />}
          </svg>
        </div>
        <ol className="label-boxes" aria-label="Các box đã khoanh">
          {boxes.map((b, i) => <li key={i} className={i === selected ? 'active' : ''}>
            <button type="button" className="linklike" onClick={() => setSelected(i)}>Box {i + 1}</button>
            <select value={b.cls} disabled={readOnly} onChange={(e) => edit(boxes.map((x, k) => (k === i ? { ...x, cls: Number(e.target.value) } : x)))}>
              {classes.map((c, k) => <option key={c} value={k}>{nameOf(c)}</option>)}
            </select>
            <button type="button" className="btn btn-line" disabled={readOnly} onClick={() => { edit(boxes.filter((_, k) => k !== i)); setSelected(null); }}>Xóa</button>
          </li>)}
        </ol>
        {!readOnly && <div className="label-actions">
          <button type="button" className="btn btn-ink" onClick={() => save(true)}>Lưu và sang ảnh chưa gắn</button>
          <button type="button" className="btn btn-line" onClick={() => save(false)}>Lưu</button>
          <button type="button" className="btn btn-line" disabled={boxes.length > 0} onClick={() => save(true)}>Ảnh không có vật</button>
        </div>}
        <p className="muted small">Phím tắt: 1–9 chọn nhãn (đổi nhãn box đang chọn), Delete xóa box đang chọn, Enter lưu và sang ảnh tiếp. {dirty ? 'Có thay đổi chưa lưu.' : ''}</p>
      </div>}
    </div>}
  </div>;
}
