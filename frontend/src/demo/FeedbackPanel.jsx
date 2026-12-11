import { useEffect, useState } from 'react';
import { api } from './api.js';
import { addAnnotation, modelBox } from './feedback.mjs';

const MAX_ANNOTATIONS = 50;
const SPECIAL_LABELS = { battery: 'Pin / ắc quy', not_waste: 'Không phải rác', custom: 'Nhãn khác…' };

export default function FeedbackPanel({
  open = true, result, selected = null, markedBox, drawing, onDraw, onClearBox,
  annotations = [], onAnnotations, onSubmit,
}) {
  const [labels, setLabels] = useState(null);
  const [comment, setComment] = useState('');
  const [accepted, setAccepted] = useState(false);
  const [choice, setChoice] = useState({ target: '', label: '', custom: '' });
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');

  useEffect(() => {
    if (!open || labels) return undefined;
    const request = new AbortController();
    api('/api/decision/info', { signal: request.signal }).then((info) => {
      if (!request.signal.aborted) setLabels(info.feedback_labels || {});
    }).catch(() => {
      if (!request.signal.aborted) setError('Chưa tải được danh sách nhãn. Đóng và mở lại để thử lại.');
    });
    return () => request.abort();
  }, [open, labels]);

  const target = markedBox ? 'missed' : selected == null ? '' : String(selected);
  const perObject = selected != null;
  const label = choice.target === target ? choice.label : '';
  const custom = choice.target === target ? choice.custom : '';
  const object = selected == null ? null : result.objects[selected];
  const box = markedBox || (object && modelBox(object.detection.bounding_box, result.image_width, result.image_height));
  const special = label === 'not_waste';
  const annotation = target && box && label && (!markedBox || !special) && (label !== 'custom' || custom.trim())
    ? { kind: markedBox ? 'missed' : special ? 'not_waste' : 'correction', box,
      ...(markedBox ? {} : { object_index: selected, model_label: object.detection.class_name }),
      ...(special ? {} : { label }),
      ...(label === 'custom' ? { custom_label: custom.trim() } : {}) }
    : null;
  const staged = annotation ? addAnnotation(annotations, annotation) : annotations;
  const sending = status === 'sending';
  const canSend = accepted && staged.length <= MAX_ANNOTATIONS
    && (perObject ? Boolean(annotation) : Boolean(staged.length || comment.trim()));

  function saveLabel() {
    if (!annotation || staged.length > MAX_ANNOTATIONS) return;
    onAnnotations(staged);
    setChoice({ target: '', label: '', custom: '' });
    setStatus('');
    if (markedBox) onClearBox();
  }

  async function send(event) {
    event.preventDefault();
    setError('');
    if (markedBox && !annotation) {
      setError('Chọn nhãn cho khung vừa vẽ hoặc bỏ khung trước khi gửi.');
      return;
    }
    if (!canSend || sending) return;
    setStatus('sending');
    try {
      await onSubmit({ annotations: staged, comment: comment.trim() });
      onAnnotations?.([]);
      onClearBox?.();
      setChoice({ target: '', label: '', custom: '' });
      setComment('');
      setAccepted(false);
      setStatus('sent');
    } catch (err) {
      setError(err.message);
      setStatus('');
    }
  }

  return <form className="feedback-panel" hidden={!open}
    aria-label={perObject ? 'Góp ý vật số ' + (selected + 1) : 'Góp ý cho ảnh'} onSubmit={send}>
    <fieldset disabled={sending}>
      {onDraw && <div className="feedback-actions">
        <button className="btn btn-line" type="button" aria-pressed={drawing} onClick={onDraw}>
          {drawing ? 'Hủy thao tác khoanh' : 'Khoanh vật AI bỏ sót'}
        </button>
        {markedBox && <button className="btn btn-line" type="button" onClick={onClearBox}>Bỏ khung mới</button>}
      </div>}
      {drawing && <p className="small" role="status">Kéo từ một góc đến góc đối diện của vật trên ảnh.</p>}
      {target && <label>Nhãn đúng
        <select value={label} onChange={(e) => setChoice({ target, label: e.target.value, custom: '' })}>
          <option value="">Chọn nhãn</option>
          {Object.entries(labels || {}).map(([value, title]) => <option key={value} value={value}>{title}</option>)}
          {Object.entries(SPECIAL_LABELS).filter(([value]) => !markedBox || value !== 'not_waste')
            .map(([value, title]) => <option key={value} value={value}>{title}</option>)}
        </select>
      </label>}
      {label === 'custom' && <label>Tên nhãn
        <input value={custom} maxLength={80} onChange={(e) => setChoice({ target, label, custom: e.target.value })} />
      </label>}
      {markedBox && <button className="btn btn-line" type="button" disabled={!annotation || staged.length > MAX_ANNOTATIONS}
        onClick={saveLabel}>Lưu nhãn vào góp ý</button>}
      {annotations.length > 0 && <ul className="feedback-labels" aria-label="Nhãn chờ gửi">
        {annotations.map((a, i) => <li key={i}>
          <span>{a.kind === 'missed' ? 'Vật thêm' : 'Vật ' + (a.object_index + 1)} · {a.custom_label || labels?.[a.label] || SPECIAL_LABELS[a.kind === 'not_waste' ? 'not_waste' : a.label]}</span>
          <button type="button" className="btn btn-line" aria-label={'Bỏ nhãn ' + (i + 1)}
            onClick={() => onAnnotations(annotations.filter((_, index) => index !== i))}>Bỏ</button>
        </li>)}
      </ul>}
      <label>Nhận xét
        <textarea rows={3} maxLength={1000} value={comment} onChange={(e) => setComment(e.target.value)} />
      </label>
      <label className="feedback-consent">
        <input type="checkbox" checked={accepted} onChange={(e) => setAccepted(e.target.checked)} />
        Tôi đồng ý gửi ảnh và góp ý để nhóm duyệt. Ảnh không kèm EXIF hay GPS.
      </label>
      <button className="btn btn-ink" disabled={!canSend}>
        {sending ? 'Đang gửi…' : perObject ? 'Gửi góp ý cho vật này' : 'Gửi góp ý'}
      </button>
    </fieldset>
    {error && <p role="alert" className="error">{error}</p>}
    {status === 'sent' && <p role="status" className="ok">Góp ý đã vào hàng đợi duyệt.</p>}
  </form>;
}
