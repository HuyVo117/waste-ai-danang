import { useState } from 'react';
import { clearHistory, loadHistory } from './history.js';
import { BIN_META, BIN_ORDER, STATE_META, historyStats } from './logic.mjs';
import { BinIcon } from './icons.jsx';

const DATE = new Intl.DateTimeFormat('vi-VN', { day: '2-digit', month: '2-digit', hour: '2-digit', minute: '2-digit' });

export default function HistoryPage() {
  const [entries, setEntries] = useState(loadHistory);
  const stats = historyStats(entries);
  function clear() {
    if (!window.confirm('Xóa toàn bộ lịch sử trên máy này?')) return;
    clearHistory(); setEntries([]);
  }
  return <div className="page history">
    <header className="page-head">
      <h1>Lịch sử trên máy này</h1>
      <p className="lead">Kết quả các lần chụp được lưu ngay trong trình duyệt của bạn, không gửi lên máy chủ. Đổi máy hoặc xóa dữ liệu trình duyệt thì lịch sử mất.</p>
    </header>
    {entries.length === 0 ? <p className="empty">Chưa có lần chụp nào. Vào trang <a href="#/classify">Phân loại</a> để chụp ảnh đầu tiên.</p> : <>
      <section className="stats" aria-label="Tổng hợp">
        <p><b>{stats.photos}</b> ảnh, <b>{stats.objects}</b> vật</p>
        <ul className="stat-bins">
          {BIN_ORDER.map((k) => <li key={k} className={`stat-bin bin-${k}`}><BinIcon kind={k} size={20} /><span>{BIN_META[k].name}</span><b>{stats[k]}</b></li>)}
          <li className="stat-bin"><span>Chờ trả lời hoặc kiểm tra</span><b>{stats.pending + stats.review}</b></li>
        </ul>
      </section>
      <ol className="history-list">
        {entries.map((e) => <li key={e.id} className="history-item">
          {e.thumb ? <img src={e.thumb} alt="" /> : <span className="thumb-empty" aria-hidden="true" />}
          <div>
            <p className="history-time">{DATE.format(new Date(e.at))}{e.source === 'demo' ? ', ảnh mẫu' : ''}</p>
            {e.imageHazard && <p className="tone-text-hazard">Ảnh có dấu hiệu pin</p>}
            {e.objects.length === 0 ? <p className="muted">Không thấy vật nào</p> :
              <ul className="history-objects">{e.objects.map((o, i) => <li key={i}>
                <span className={`dot tone-${STATE_META[o.state].tone}`} aria-hidden="true" />
                {o.group}: {o.state === 'ACCEPT' && o.bin ? BIN_META[o.bin]?.name : STATE_META[o.state].label.toLowerCase()}
              </li>)}</ul>}
          </div>
        </li>)}
      </ol>
      <button type="button" className="btn btn-line" onClick={clear}>Xóa lịch sử trên máy này</button>
    </>}
  </div>;
}
