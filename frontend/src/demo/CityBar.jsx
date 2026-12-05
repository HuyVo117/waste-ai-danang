import { useEffect, useRef } from 'react';
import { LocateIcon } from './icons.jsx';
import { NEEDS_CHOICE, SOURCE_LABEL, cityNames, noticeText } from './location.mjs';

/** The same notice next to the result (the bar may be scrolled away), with a way back to the picker. */
export function CityNote({ text, act, area }) {
  if (!text && !area) return null;
  const toPicker = () => { const el = document.getElementById('city-select'); el?.scrollIntoView({ block: 'center' }); el?.focus(); };
  return <>
    {area && <p className="city-notice city-area">{area}</p>}
    {text && <p className={act ? 'city-notice city-notice-act' : 'city-notice'}>{text}{' '}
      <button type="button" className="linklike" onClick={toPicker}>Đổi thành phố</button></p>}
  </>;
}

/** City picker (always shown, always wins) + "use my location" + what the location is used for (ADR D11). */
export default function CityBar({ cities, loc, areaText = '', locating, onManual, onLocate }) {
  const select = useRef(null);
  const text = noticeText(loc.notice, cityNames(cities), loc.cityId);
  const needsChoice = NEEDS_CHOICE.has(loc.notice?.kind);
  useEffect(() => {   // no rule set for that place: hand the choice to the picker
    if (!needsChoice || !select.current) return;
    select.current.focus();
    try { select.current.showPicker?.(); } catch { /* needs a fresh user gesture; focus is enough */ }
  }, [loc.notice, needsChoice]);
  return <div className="citybar">
    <div className="citybar-row">
      <label className={`city-pick${needsChoice ? ' city-pick-attention' : ''}`}>Phân loại theo quy định của
        <select id="city-select" ref={select} value={loc.cityId} onChange={(e) => onManual(e.target.value)}>
          {cities.map((c) => <option key={c.id} value={c.id}>{c.name_vi}{c.country === 'JP' ? ' (Nhật Bản)' : ''}</option>)}
        </select>
      </label>
      <button type="button" className="btn btn-line btn-small" onClick={onLocate} disabled={locating}>
        <LocateIcon /> {locating ? 'Đang lấy vị trí…' : 'Dùng vị trí của tôi'}
      </button>
      <span className="city-source">{SOURCE_LABEL[loc.source]}</span>
    </div>
    {areaText && <p className="city-notice city-area">{areaText}</p>}
    {text && <p role="status" className={needsChoice ? 'city-notice city-notice-act' : 'city-notice'}>{text}</p>}
    <details className="city-why">
      <summary>Vị trí dùng để làm gì?</summary>
      <p>Chỉ để chọn bộ quy định phân loại rác của thành phố. Vị trí của máy (chỉ khi bạn bấm nút) và vị trí GPS có sẵn trong ảnh
        được đổi thành tên thành phố ngay trên máy này: tọa độ không gửi lên máy chủ và không được lưu, chỉ tên thành phố được nhớ cho lần sau.
        Ảnh gửi lên máy chủ đã được nén lại, không còn thông tin EXIF hay GPS. Ô chọn ở trên luôn có quyền quyết định cuối cùng.</p>
      <p className="muted small">Ranh giới thành phố: © OpenStreetMap contributors (ODbL).</p>
    </details>
  </div>;
}
