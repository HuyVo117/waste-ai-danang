import { useEffect, useRef, useState } from 'react';
import BinStrip from './BinStrip.jsx';
import FeedbackPanel from './FeedbackPanel.jsx';
import { boxFromPoints, imagePoint } from './feedback.mjs';
import { STATE_META, answersComplete, binTally, binText, resolveRequest } from './logic.mjs';

function Questions({ decision, onSubmit, busy, city }) {
  const [answers, setAnswers] = useState({});
  const ready = answersComplete(decision.questions, answers);
  const single = decision.questions.length === 1;
  return <div className="questions">
    {decision.questions.map((q) => <fieldset key={q.id}>
      <legend>{q.text_vi}</legend>
      <div className="choices">
        {q.options.map((o) => <button key={o.value} type="button" aria-pressed={answers[q.id] === o.value}
          className={answers[q.id] === o.value ? 'choice picked' : 'choice'}
          onClick={() => {
            const next = { ...answers, [q.id]: o.value };
            setAnswers(next);
            if (single && !busy) onSubmit(resolveRequest(decision, next, city));   // one question: one tap
          }}>{o.label_vi}</button>)}
      </div>
    </fieldset>)}
    {!single && <button type="button" className="btn btn-ink" disabled={!ready || busy} onClick={() => onSubmit(resolveRequest(decision, answers, city))}>
      {busy ? 'Đang tính…' : 'Xem thùng phù hợp'}
    </button>}
    {single && busy && <p className="status">Đang tính…</p>}
  </div>;
}

function Tag({ object, index, selected, onSelect, onResolve, city, onFeedback, feedback }) {
  const d = object.decision;
  const meta = STATE_META[d.state];
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const tips = object.knowledge_base?.tips?.slice(0, 3) || [];
  async function submit(request) {
    setBusy(true); setError('');
    try { await onResolve(index, request); } catch (err) { setError(err.message); } finally { setBusy(false); }
  }
  const suggestion = object.detection.source === 'open_vocab';
  return <li data-result-index={index} className={`tag tone-${meta.tone}${selected ? ' selected' : ''}${suggestion ? ' tag-open' : ''}`}>
    <button type="button" className="tag-head" onClick={() => onSelect(index)} aria-pressed={selected}>
      <span className="tag-num">{index + 1}</span>
      <span className="tag-title">{d.group_label_vi || object.detection.label_vi}</span>
      <span className="tag-state">{meta.label}</span>
    </button>
    <div className="tag-body">
      {onFeedback && <button type="button" className="btn btn-line tag-feedback"
        aria-label={'Góp ý nhãn vật số ' + (index + 1)} aria-expanded={Boolean(feedback)}
        onClick={onFeedback}>{feedback ? 'Đóng góp ý' : 'Góp ý nhãn'}</button>}
      {feedback}
      {d.bin && <p className="tag-bin">{binText(d.bin)}</p>}
      {d.parts?.length > 0 && <ul className="tag-parts">{d.parts.map((p) => <li key={p.name_vi}>
        <b>{p.name_vi}:</b> {binText(p.bin)}{p.howto ? `. ${p.howto}` : ''}</li>)}</ul>}
      <p className="tag-message">{d.message_vi}</p>
      {d.instruction_vi && <p className="tag-howto">{d.instruction_vi}</p>}
      {d.journey_vi && <details className="more"><summary>Bỏ đúng thùng rồi, vật này đi đâu?</summary><p className="small">{d.journey_vi}</p></details>}
      {d.item?.note && <p className="tag-meta">Cách xếp: {d.item.note}</p>}
      {d.item?.detail_unverified && <p className="tag-meta">Chưa đọc rõ trên tờ hướng dẫn: {d.item.detail_unverified}</p>}
      {d.questions?.length > 0 && <Questions decision={d} onSubmit={submit} busy={busy} city={city} />}
      {error && <p role="alert" className="error">{error}</p>}
      {tips.length > 0 && <details className="more"><summary>Cách bỏ chi tiết</summary><ul>{tips.map((t) => <li key={t}>{t}</li>)}</ul></details>}
      <p className="tag-meta">{suggestion ? 'Model mở rộng đoán' : 'Model nhận ra'}: {object.detection.label_vi}, độ tin cậy {(object.detection.confidence * 100).toFixed(0)}%
        {object.battery ? `; điểm nghi pin ${(object.battery.battery_score * 100).toFixed(0)}%` : ''}</p>
    </div>
  </li>;
}

/** Analysis finished but no object passed the threshold: say so plainly and say what to try next. */
function NothingFound({ result }) {
  const groups = result.detector?.model?.class_mapping?.map((c) => c.label_vi.toLowerCase()) || [];
  return <div className="nothing panel" role="status">
    <h2>Đã phân tích xong, nhưng không nhận ra vật nào</h2>
    <p>Model hiện chỉ được huấn luyện cho rác nhỏ thường gặp{groups.length ? `: ${groups.join(', ')}` : ''}. Vật trong ảnh có thể nằm ngoài các nhóm này, hoặc quá xa, bị che, chụp chung quá nhiều thứ.</p>
    <ul>
      <li>Chụp gần, mỗi lần một đến ba vật, vật chiếm phần lớn khung hình.</li>
      <li>Đồ cồng kềnh như nệm, tủ, bàn ghế, xe đạp không thuộc phạm vi của model. Loại này thường được thu gom riêng theo lịch hẹn; hỏi đơn vị thu gom hoặc UBND phường.</li>
      <li>Không nhận ra vật nào không có nghĩa là ảnh không có rác hay vật nguy hại.</li>
    </ul>
  </div>;
}

function FeedbackBox({ box, width, height }) {
  const [x1, y1, x2, y2] = box;
  return <rect className="feedback-box" x={x1 * width} y={y1 * height}
    width={(x2 - x1) * width} height={(y2 - y1) * height} vectorEffect="non-scaling-stroke" />;
}

export default function ResultView({ imageUrl, result, onResolve, onContribute, large = false, note = null }) {
  const [selected, setSelected] = useState(null);
  const [editingObject, setEditingObject] = useState(null);
  const [feedbackOpen, setFeedbackOpen] = useState(false);
  const [annotations, setAnnotations] = useState([]);
  const [drawing, setDrawing] = useState(false);
  const [draftBox, setDraftBox] = useState(null);
  const [markedBox, setMarkedBox] = useState(null);
  const top = useRef(null);
  const photo = useRef(null);
  const resultsPanel = useRef(null);
  const drag = useRef(null);
  // a new photo scrolls into view (on a phone it sits below the capture controls); answers do not
  useEffect(() => {
    const calm = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    top.current?.scrollIntoView({ behavior: calm ? 'auto' : 'smooth', block: 'start' });
  }, [imageUrl]);

  function clearBox() {
    setMarkedBox(null);
    setDraftBox(null);
    setDrawing(false);
    drag.current = null;
  }

  function selectObject(index, reveal = false) {
    setSelected(index);
    if (editingObject !== index) setEditingObject(null);
    const panel = resultsPanel.current;
    if (reveal) {
      const card = panel.querySelector(`[data-result-index="${index}"]`);
      const header = panel.querySelector('.result-tools');
      if (card) panel.scrollTop += card.getBoundingClientRect().top - header.getBoundingClientRect().bottom - 8;
    }
  }

  function toggleFeedback() {
    if (feedbackOpen && drawing) clearBox();
    if (!feedbackOpen) {
      resultsPanel.current.scrollTop = 0;
      setEditingObject(null);
    }
    setFeedbackOpen(!feedbackOpen);
  }

  function editObject(index) {
    if (drawing) clearBox();
    setFeedbackOpen(false);
    setSelected(index);
    setEditingObject(editingObject === index ? null : index);
  }

  function toggleDrawing() {
    if (drawing) { clearBox(); return; }
    setSelected(null);
    setMarkedBox(null);
    setDrawing(true);
    if (window.matchMedia('(max-width: 899px)').matches) photo.current?.scrollIntoView({ block: 'nearest' });
  }

  function startBox(event) {
    if (!drawing || event.button !== 0 || drag.current) return;
    const start = imagePoint(event, event.currentTarget.getBoundingClientRect());
    drag.current = { start, pointer: event.pointerId };
    event.currentTarget.setPointerCapture(event.pointerId);
    setDraftBox([...start, ...start]);
  }

  function moveBox(event) {
    if (drag.current?.pointer !== event.pointerId) return;
    setDraftBox(boxFromPoints(drag.current.start, imagePoint(event, event.currentTarget.getBoundingClientRect())));
  }

  function finishBox(event) {
    if (drag.current?.pointer !== event.pointerId) return;
    const frame = event.currentTarget.getBoundingClientRect();
    const box = boxFromPoints(drag.current.start, imagePoint(event, frame));
    drag.current = null;
    setDraftBox(null);
    if ((box[2] - box[0]) * frame.width >= 4 && (box[3] - box[1]) * frame.height >= 4) {
      setMarkedBox(box);
      setDrawing(false);
      if (window.matchMedia('(max-width: 899px)').matches) resultsPanel.current?.scrollIntoView({ block: 'nearest' });
    }
  }
  const width = result.image_width;
  const height = result.image_height;
  const font = Math.max(14, Math.round(Math.max(width, height) / 30));
  const tally = binTally(result);
  const waiting = tally.pending + tally.review;
  const medical = result.objects.some((o) => o.decision.state === 'HAZARD' && o.decision.group === 'medical');
  const waitingText = [tally.pending ? `${tally.pending} vật cần bạn trả lời` : '', tally.review ? `${tally.review} vật cần người kiểm tra` : '']
    .filter(Boolean).join(', ');
  return <section ref={top} className={`result${large ? ' result-large' : ''}`} aria-label="Kết quả phân loại">
    {note}
    {result.replay && <p className={`notice ${result.replay.stale ? 'tone-hazard' : 'tone-review'}`}>
      Kết quả tính sẵn cho ảnh mẫu{result.replay.reason === 'live_model_unavailable' ? ', vì model đang không chạy được' : ''}.
      {result.replay.stale ? ' Kết quả này tính bằng phiên bản model khác bản đang cài.' : ''}
    </p>}
    {result.quality_assessment?.warnings?.length > 0 && <p className="notice tone-confirm">
      {result.quality_assessment.warnings.join(' ')} Ảnh như vậy không được tự phân loại; hãy chụp lại.
    </p>}
    {result.image_hazard && <p className="notice tone-hazard" role="alert">Ảnh có dấu hiệu pin. Tách riêng mọi vật nghi là pin, không bỏ vào thùng thường, mang tới điểm thu gom pin.</p>}
    {medical && <p className="notice tone-hazard" role="alert">Nghi rác y tế. Không chạm tay trần, không bỏ vào thùng thường.</p>}
    {result.city && result.city.id !== 'danang' && <p className="city-line">Thùng theo tờ hướng dẫn của {result.city.name_vi} ({result.city.name_local}){result.city.city_name_status !== 'confirmed' ? ', tên thành phố là suy luận' : ''}.</p>}

    {result.objects.length === 0 && !result.image_hazard ? <NothingFound result={result} /> : <>
      <BinStrip city={result.city} tally={tally} onlyActive={Boolean(result.city && result.city.id !== 'danang')} />
      <p className="tally-note">{result.objects.length === 0 ? 'Không khoanh được vật nào, nhưng ảnh có dấu hiệu pin.'
        : waiting > 0 ? `${result.objects.length} vật; ${waitingText}.` : `${result.objects.length} vật đã có thùng.`}</p>
    </>}

    <div className="result-grid">
      <figure className="photo" ref={photo}>
        <div className="photo-frame" style={{ '--photo-ratio': width / height }}>
          <img src={imageUrl} alt="Ảnh đã phân tích" />
          <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-hidden="true"
            className={drawing ? 'annotation-mode' : undefined}
            onPointerDown={startBox} onPointerMove={moveBox} onPointerUp={finishBox}
            onPointerCancel={() => { drag.current = null; setDraftBox(null); }}>
            {result.objects.map((o, i) => {
              const [x1, y1, x2, y2] = o.detection.bounding_box;
              const labelY = y1 > font * 1.5 ? y1 - font * 1.5 : y1;
              return <g key={i} className={`box tone-${STATE_META[o.decision.state].tone}${selected === i ? ' selected' : ''}${o.detection.source === 'open_vocab' ? ' open' : ''}`} onClick={() => selectObject(i, true)}>
                <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} vectorEffect="non-scaling-stroke" />
                <rect className="box-tab" x={x1} y={labelY} width={font * (String(i + 1).length * 0.68 + 0.9)} height={font * 1.5} />
                <text x={x1 + font * 0.45} y={labelY + font * 1.12} fontSize={font}>{i + 1}</text>
              </g>;
            })}
            {feedbackOpen && annotations.map((a, i) => a.kind === 'missed' &&
              <FeedbackBox key={i} box={a.box} width={width} height={height} />)}
            {(draftBox || markedBox) && feedbackOpen &&
              <FeedbackBox box={draftBox || markedBox} width={width} height={height} />}
          </svg>
        </div>
      </figure>
      <div ref={resultsPanel} className="tags-col" tabIndex={0} role="region" aria-label="Danh sách kết quả">
        <header className="result-tools">
          <h2>Vật trong ảnh</h2>
          {onContribute && <button type="button" className="btn btn-line" onClick={toggleFeedback} aria-expanded={feedbackOpen}>
            {feedbackOpen ? 'Đóng góp ý chung' : 'Báo vật bỏ sót'}
          </button>}
        </header>
        {onContribute && <FeedbackPanel open={feedbackOpen} result={result}
          markedBox={markedBox} drawing={drawing} onDraw={toggleDrawing} onClearBox={clearBox}
          annotations={annotations} onAnnotations={setAnnotations} onSubmit={onContribute} />}
        <ol className="tags">{result.objects.map((o, i) => <Tag key={`${i}-${o.decision.state}`} object={o} index={i}
          selected={selected === i} onSelect={selectObject} onResolve={onResolve} city={result.city?.id}
          onFeedback={onContribute ? () => editObject(i) : undefined}
          feedback={editingObject === i && onContribute
            ? <FeedbackPanel result={result} selected={i} onSubmit={onContribute} />
            : null} />)}</ol>
        {(result.notes?.length > 0 || result.limitations?.length > 0) && <details className="more limits">
          <summary>Giới hạn của kết quả này</summary>
          <ul>{[...(result.notes || []), ...(result.limitations || []), result.battery_branch?.note].filter(Boolean).map((t) => <li key={t}>{t}</li>)}</ul>
        </details>}
      </div>
    </div>
  </section>;
}
