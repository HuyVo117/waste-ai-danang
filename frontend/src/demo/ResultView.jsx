import { useEffect, useRef, useState } from 'react';
import { STATE_META, STATE_ORDER, answersComplete, binText, objectTitle, resolveRequest } from './logic.mjs';

function StateSummary({ counts }) {
  return <ul className="state-summary" aria-label="Tóm tắt trạng thái">
    {STATE_ORDER.map((s) => <li key={s} className={`chip tone-${STATE_META[s].tone}`}>{STATE_META[s].short}: <b>{counts?.[s] ?? 0}</b></li>)}
  </ul>;
}

function Questions({ decision, onSubmit, busy }) {
  const [answers, setAnswers] = useState({});
  const ready = answersComplete(decision.questions, answers);
  return <div className="questions">
    {decision.questions.map((q) => <fieldset key={q.id}>
      <legend>{q.text_vi}</legend>
      <div className="option-row">
        {q.options.map((o) => <button key={o.value} type="button" aria-pressed={answers[q.id] === o.value}
          className={answers[q.id] === o.value ? 'option selected' : 'option'}
          onClick={() => setAnswers((a) => ({ ...a, [q.id]: o.value }))}>{o.label_vi}</button>)}
      </div>
    </fieldset>)}
    <button type="button" className="primary" disabled={!ready || busy} onClick={() => onSubmit(resolveRequest(decision, answers))}>
      {busy ? 'Đang xử lý…' : 'Xem thùng phù hợp'}
    </button>
  </div>;
}

function ObjectCard({ object, index, selected, onSelect, onResolve }) {
  const d = object.decision;
  const meta = STATE_META[d.state];
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const tips = object.knowledge_base?.tips?.slice(0, 3) || [];
  async function submit(request) {
    setBusy(true); setError('');
    try { await onResolve(index, request); } catch (err) { setError(err.message); } finally { setBusy(false); }
  }
  return <li className={`obj-card tone-${meta.tone}${selected ? ' selected' : ''}`}>
    <button type="button" className="obj-head" onClick={() => onSelect(index)} aria-pressed={selected}>
      <span className="obj-num">{index + 1}</span>
      <span className="obj-title">{objectTitle(object, index).replace(/^\d+\.\s*/, '')}</span>
      <span className={`badge tone-${meta.tone}`}>{meta.label}</span>
    </button>
    <p className="obj-message">{d.message_vi}</p>
    {d.bin && <p className="obj-bin"><span>Thùng:</span> {binText(d.bin)}</p>}
    {d.instruction_vi && <p className="obj-instruction">{d.instruction_vi}</p>}
    {d.state === 'CONFIRM' && <Questions decision={d} onSubmit={submit} busy={busy} />}
    {error && <p role="alert" className="error">{error}</p>}
    {tips.length > 0 && <details className="obj-more"><summary>Hướng dẫn chi tiết</summary><ul>{tips.map((t) => <li key={t}>{t}</li>)}</ul></details>}
    <p className="obj-meta">Detector: {object.detection.label_vi} · score {(object.detection.confidence * 100).toFixed(0)}%
      {object.battery ? ` · điểm pin ${(object.battery.battery_score * 100).toFixed(0)}%` : ''}</p>
  </li>;
}

export default function ResultView({ imageUrl, result, onResolve, large = false }) {
  const [selected, setSelected] = useState(null);
  const top = useRef(null);
  // a new result (not an answered question) scrolls into view: on a phone it is below the buttons
  useEffect(() => { top.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }); }, [imageUrl]);
  const width = result.image_width;
  const height = result.image_height;
  const font = Math.max(14, Math.round(Math.max(width, height) / 32));
  const ordered = result.objects.map((o, i) => [o, i]);
  return <div ref={top} className={`result${large ? ' result-large' : ''}`}>
    {result.replay && <div className={`banner ${result.replay.stale ? 'tone-hazard' : 'tone-review'}`}>
      <b>Kết quả tính sẵn (replay).</b> {result.replay.reason === 'live_model_unavailable' ? 'Model đang không chạy được nên hiển thị kết quả đã tính trước cho ảnh mẫu này.' : 'Chế độ replay đang bật.'}
      {result.replay.stale && ' Kết quả này tính bằng phiên bản model khác với bản đang cài.'}
    </div>}
    {result.quality_assessment?.warnings?.length > 0 && <div className="banner tone-confirm">
      <b>Chất lượng ảnh:</b> {result.quality_assessment.warnings.join(' ')} Hệ thống không tự quyết trên ảnh này; hãy chụp lại.
    </div>}
    {result.image_hazard && <div className="banner tone-hazard" role="alert"><b>Ảnh có dấu hiệu pin.</b> Tách riêng mọi vật nghi là pin, không bỏ vào thùng thường; mang tới điểm thu gom pin.</div>}
    {result.objects.some((o) => o.decision.state === 'HAZARD' && o.decision.reasons.includes('medical_group')) &&
      <div className="banner tone-hazard" role="alert"><b>Nghi rác y tế.</b> Không chạm tay trần, không bỏ vào thùng thường.</div>}
    <div className="result-grid">
      <figure className="photo">
        <div className="photo-frame">
        <img src={imageUrl} alt="Ảnh đã phân tích" />
        <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-hidden="true">
          {ordered.map(([o, i]) => {
            const [x1, y1, x2, y2] = o.detection.bounding_box;
            const tone = STATE_META[o.decision.state].tone;
            return <g key={i} className={`box tone-${tone}${selected === i ? ' selected' : ''}`} onClick={() => setSelected(i)}>
              <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} vectorEffect="non-scaling-stroke" />
              <rect className="tag" x={x1} y={Math.max(0, y1 - font * 1.4)} width={font * (String(i + 1).length * 0.7 + 0.9)} height={font * 1.4} />
              <text x={x1 + font * 0.45} y={Math.max(0, y1 - font * 1.4) + font * 1.08} fontSize={font}>{i + 1}</text>
            </g>;
          })}
        </svg>
        </div>
        <figcaption>Màu khung: <span className="tone-text-accept">xanh = bỏ ngay</span>, <span className="tone-text-confirm">cam = hỏi thêm</span>, <span className="tone-text-review">xám = cần kiểm tra</span>, <span className="tone-text-hazard">đỏ = nguy hại</span>.</figcaption>
      </figure>
      <div className="side">
        <StateSummary counts={result.state_counts} />
        {result.objects.length === 0 && <p className="empty">Không có vật vượt ngưỡng. Điều này <b>không</b> chứng minh ảnh không có rác, pin hay vật nguy hại.</p>}
        <ol className="obj-list">{ordered.map(([o, i]) => <ObjectCard key={`${i}-${o.decision.state}`} object={o} index={i} selected={selected === i}
          onSelect={setSelected} onResolve={onResolve} />)}</ol>
        {(result.notes?.length > 0 || result.limitations?.length > 0) && <details className="limits">
          <summary>Giới hạn của kết quả</summary>
          <ul>{[...(result.notes || []), ...(result.limitations || []), result.battery_branch?.note].filter(Boolean).map((t) => <li key={t}>{t}</li>)}</ul>
        </details>}
      </div>
    </div>
  </div>;
}
