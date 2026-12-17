// Pure helpers for the demo UI (no DOM), unit-tested in tests/demoLogic.test.mjs.

export const STATE_META = {
  ACCEPT: { label: 'Bỏ được ngay', short: 'Bỏ ngay', tone: 'accept' },
  CONFIRM: { label: 'Cần bạn trả lời', short: 'Hỏi thêm', tone: 'confirm' },
  REVIEW: { label: 'Cần người kiểm tra', short: 'Kiểm tra', tone: 'review' },
  HAZARD: { label: 'Nguy hại, giữ riêng', short: 'Nguy hại', tone: 'hazard' },
};
export const STATE_ORDER = ['HAZARD', 'CONFIRM', 'ACCEPT', 'REVIEW'];

const LOCAL_HOSTS = new Set(['localhost', '127.0.0.1', '[::1]', '::1']);

/** Link the phone opens: same port as this page, LAN IP instead of localhost, access code in the query. */
export function phoneUrl(location, session) {
  const url = new URL(location.origin);
  const lan = session.lan_addresses?.[0];
  if (LOCAL_HOSTS.has(url.hostname) && lan) url.hostname = lan;
  if (session.access_code) url.searchParams.set('access', session.access_code);
  url.hash = `/phone/${encodeURIComponent(session.session_id)}`;
  return url.toString();
}

export function phoneUrlReachable(location, session) {
  const host = new URL(phoneUrl(location, session)).hostname;
  return !LOCAL_HOSTS.has(host);
}

export function objectTitle(object, index) {
  const d = object.decision;
  const group = d.group_label_vi || object.detection?.label_vi || 'Vật thể';
  return `${index + 1}. ${group}`;
}

/** All questions of a CONFIRM decision answered? */
export function answersComplete(questions, answers) {
  return (questions || []).every((q) => answers?.[q.id] != null && q.options.some((o) => o.value === answers[q.id]));
}

export function resolveRequest(decision, answers, city = null) {
  const request = { group: decision.group };
  if (answers.material != null) request.material = answers.material;
  if (answers.food_residue != null) request.food_residue = answers.food_residue;
  if (answers.kind != null) request.answer = answers.kind;
  if (city && city !== 'danang') request.city = city;
  return request;
}

export function countStates(objects) {
  const counts = { ACCEPT: 0, CONFIRM: 0, REVIEW: 0, HAZARD: 0 };
  for (const o of objects || []) counts[o.decision.state] = (counts[o.decision.state] || 0) + 1;
  return counts;
}

export function replaceDecision(result, index, decision, answers) {
  const objects = result.objects.map((o, i) => (i === index ? { ...o, decision, answers } : o));
  return { ...result, objects, state_counts: countStates(objects) };
}

export function binText(bin) {
  if (!bin) return null;
  if (bin.name_vi) return bin.name_local ? `${bin.name_vi} (${bin.name_local})` : bin.name_vi;
  const sub = bin.sub ? `, mục ${bin.sub}` : '';
  return `${bin.label_vi} (nhóm ${bin.law_group}${sub})`;
}

export const PAGES = ['classify', 'display', 'history', 'map', 'collect', 'eval', 'model', 'label', 'xu-ly', 'legacy'];
export const DEFAULT_CITY = 'danang';

export function hashRoute(hash) {
  const parts = (hash || '').replace(/^#\/?/, '').split('/').filter(Boolean);
  const page = parts[0] || 'classify';
  if (page === 'phone') return { page: 'phone', pairId: parts[1] ? decodeURIComponent(parts[1]) : null };
  return { page: PAGES.includes(page) ? page : 'classify', pairId: null };
}

/** API error body -> readable Vietnamese message. */
export function errorMessage(status, body) {
  const detail = body?.detail;
  if (typeof detail === 'string') return detail;
  if (detail?.message) return detail.message;
  if (Array.isArray(detail)) return 'Dữ liệu gửi lên không hợp lệ.';
  if (status === 401) return 'Cần mã truy cập: quét lại mã QR trên màn hình demo.';
  if (status === 413) return 'Ảnh quá lớn.';
  return `Máy chủ trả lỗi ${status}.`;
}

export const BIN_ORDER = ['recyclable', 'food', 'other', 'hazardous'];
export const BIN_META = {
  recyclable: { name: 'Tái chế', law: 'Nhóm 1', hint: 'Giấy, nhựa, kim loại, thủy tinh sạch' },
  food: { name: 'Thực phẩm', law: 'Nhóm 2', hint: 'Thức ăn thừa, vỏ trái cây' },
  other: { name: 'Còn lại', law: 'Nhóm 3', hint: 'Đầu lọc, xốp, đồ dính bẩn' },
  hazardous: { name: 'Nguy hại', law: 'Nhóm 3.1', hint: 'Pin, rác y tế: giữ riêng' },
};

/** Where the objects of one result go: counts per bin id (each part of a split item counts),
 *  plus objects still waiting for an answer (pending) or for a person (review). Works for any city. */
export function binTally(result) {
  const tally = { pending: 0, review: 0 };
  const add = (id) => { tally[id] = (tally[id] || 0) + 1; };
  for (const o of result?.objects || []) {
    const d = o.decision;
    if (d.parts?.length) d.parts.forEach((p) => add(p.bin.id));
    else if (d.bin?.id) add(d.bin.id);
    else if (d.state === 'CONFIRM' || d.questions?.length) tally.pending += 1;
    else tally.review += 1;
  }
  const danang = !result?.city || result.city.id === DEFAULT_CITY;
  if (danang && result?.image_hazard && !tally.hazardous) tally.hazardous = 1;
  return tally;
}

/** Compact summary kept in this browser's history (thumbnail stays on the device). */
export function historyEntry(result, { id, at, thumb, source }) {
  const objects = (result.objects || []).map((o) => {
    const d = o.decision;
    const bins = d.parts?.length ? d.parts.map((p) => p.bin.name_vi) : d.bin ? [d.bin.name_vi || d.bin.label_vi] : [];
    return { group: d.group_label_vi || o.detection?.label_vi || 'Vật thể', state: d.state, bins };
  });
  return { id, at, thumb: thumb || null, source, city: result.city?.name_vi || 'Đà Nẵng', imageHazard: Boolean(result.image_hazard), objects };
}

/** Totals over history entries: photos, objects, objects per bin name, and objects without a bin yet. */
export function historyStats(entries) {
  const stats = { photos: entries.length, objects: 0, waiting: 0, bins: {} };
  for (const e of entries) {
    for (const o of e.objects) {
      stats.objects += 1;
      if (!o.bins?.length) stats.waiting += 1;
      for (const b of o.bins || []) stats.bins[b] = (stats.bins[b] || 0) + 1;
    }
  }
  return stats;
}

/**
 * Should the result on screen be re-mapped to the city now selected? Only the rule layer runs
 * (POST /api/decision/analyses/{id}/city); the models never run again for a city change.
 * Not while a photo is being prepared or analysed: that request already carries the city chosen for it
 * (e.g. from the photo's GPS), and a result that arrives for an older city is re-mapped once it is shown.
 * requested = "<analysis_id>:<city>" already asked for, so a failed or odd answer never loops.
 */
export function needsRecity({ paired, status, result, cityId, requested }) {
  if (paired || status !== 'done' || !result?.analysis_id) return false;
  if ((result.city?.id || DEFAULT_CITY) === cityId) return false;
  return requested !== `${result.analysis_id}:${cityId}`;
}
