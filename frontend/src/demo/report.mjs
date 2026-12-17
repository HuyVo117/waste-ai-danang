// Litter reports sent to a city's cleanup unit. Unlike classification (ADR D11), a report carries the photo's
// location on purpose: the user presses "Gửi phản ánh" after seeing exactly what is sent (ADR D20).

export const SEVERITY = { low: 'Ít', medium: 'Vừa', high: 'Nhiều, cần xử lý sớm', critical: 'Có vật nguy hại' };
export const STATUS = { pending: 'Chưa xử lý', in_progress: 'Đang xử lý', resolved: 'Đã xử lý' };
export const NEXT_STATUS = { pending: 'in_progress', in_progress: 'resolved' };

/** Distinct Vietnamese names of the objects the camera found -> e.g. ['Chai, lọ', 'Lon']. */
export function foundNames(result) {
  return [...new Set((result?.objects || []).map((o) => o.decision?.group_label_vi || o.detection?.label_vi).filter(Boolean))];
}

/** Distinct group ids for the server (it validates them against the Decision Engine). */
export function foundGroups(result) {
  return [...new Set((result?.objects || []).map((o) => o.decision?.group).filter(Boolean))];
}

export function mapLink(lat, lon) {
  const a = lat.toFixed(5);
  const b = lon.toFixed(5);
  return `https://www.openstreetmap.org/?mlat=${a}&mlon=${b}#map=18/${a}/${b}`;
}

/** Plain text a person pastes into the city's channel (1022 portal, Zalo...). labels: {group id: Vietnamese name}. */
export function reportText(r, cityName, labels = {}) {
  const when = new Date(r.created_at).toLocaleString('vi-VN', { timeZone: 'Asia/Ho_Chi_Minh' });
  return [
    `Phản ánh điểm rác #${r.id}${cityName ? ` (${cityName})` : ''}`,
    `Thời gian: ${when}`,
    `Vị trí: ${r.latitude.toFixed(5)}, ${r.longitude.toFixed(5)} - ${mapLink(r.latitude, r.longitude)}`,
    r.address && `Địa chỉ, mốc gần đó: ${r.address}`,
    r.description && `Mô tả: ${r.description}`,
    `Mức độ: ${SEVERITY[r.severity] || r.severity}`,
    r.detected_waste_classes?.length && `Camera nhận ra: ${r.detected_waste_classes.map((g) => labels[g] || g).join(', ')}`,
  ].filter(Boolean).join('\n');
}
