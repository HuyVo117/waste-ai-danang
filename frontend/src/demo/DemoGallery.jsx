import { useEffect, useRef, useState } from 'react';
import { api } from './api.js';

const SCENARIO = { 1: 'Tình huống 1', 2: 'Tình huống 2', 3: 'Tình huống 3', 4: 'Tình huống 4', 5: 'Tình huống 5', limitation: 'Giới hạn đã biết' };

/** demo_set strip (plan section 9): one click runs a prepared image through the live model (or replay). */
export default function DemoGallery({ onPick, busy }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const box = useRef(null);
  useEffect(() => {
    const controller = new AbortController();
    api('/api/demo/set', { signal: controller.signal }).then(setData).catch((err) => { if (!controller.signal.aborted) setError(err.message); });
    return () => controller.abort();
  }, []);
  if (error) return <p className="small error">Không tải được ảnh mẫu: {error}</p>;
  if (!data?.items?.length) return null;
  return <details ref={box} className="demo-gallery">
    <summary>Dùng ảnh mẫu ({data.items.length} ảnh){data.replay_forced ? ', đang dùng kết quả tính sẵn' : ''}</summary>
    <p className="small">{data.note_vi}</p>
    <ul>{data.items.map((item) => <li key={item.id}>
      <button type="button" disabled={busy} onClick={() => { if (box.current) box.current.open = false; onPick(item); }} title={item.note_vi || item.title_vi}>
        <img src={item.image_url} alt="" loading="lazy" />
        <span className="gallery-step">{SCENARIO[item.scenario] || item.scenario}</span>
        <span className="gallery-title">{item.title_vi}</span>
      </button>
    </li>)}</ul>
  </details>;
}
