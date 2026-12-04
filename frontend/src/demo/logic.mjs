// Pure helpers for the demo UI (no DOM), unit-tested in tests/demoLogic.test.mjs.

export const STATE_META = {
  ACCEPT: { label: 'Bỏ được ngay', short: 'Bỏ ngay', tone: 'accept' },
  CONFIRM: { label: 'Cần bạn trả lời', short: 'Hỏi thêm', tone: 'confirm' },
  REVIEW: { label: 'Cần người kiểm tra', short: 'Kiểm tra', tone: 'review' },
  HAZARD: { label: 'Nguy hại — giữ riêng', short: 'Nguy hại', tone: 'hazard' },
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

export function resolveRequest(decision, answers) {
  const request = { group: decision.group };
  if (answers.material != null) request.material = answers.material;
  if (answers.food_residue != null) request.food_residue = answers.food_residue;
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
  const sub = bin.sub ? ` (${bin.sub})` : '';
  return `Nhóm ${bin.law_group}${sub} · ${bin.label_vi}`;
}

export function hashRoute(hash) {
  const parts = (hash || '').replace(/^#\/?/, '').split('/').filter(Boolean);
  const page = parts[0] || 'classify';
  if (page === 'phone') return { page: 'phone', pairId: parts[1] ? decodeURIComponent(parts[1]) : null };
  return { page: ['classify', 'display', 'eval', 'model', 'legacy'].includes(page) ? page : 'classify', pairId: null };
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
