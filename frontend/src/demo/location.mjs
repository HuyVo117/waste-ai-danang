// City from a location, entirely in the browser (ADR D11). Coordinates live only inside these functions:
// they are never put in state, stored or sent. Only a city id leaves.
//
// Source order: device location (only after the user presses the button) > GPS in the photo's EXIF >
// the city picker. The picker is always shown and a manual choice overrides both.

/** EXIF GPS of a JPEG (ArrayBuffer or Uint8Array of its first bytes) -> {lat, lon} or null. Never throws. */
export function gpsFromJpeg(buffer) {
  try {
    const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (view.getUint16(0) !== 0xffd8) return null;
    let p = 2;
    while (p + 4 <= view.byteLength) {
      if (view.getUint8(p) !== 0xff) return null;
      const marker = view.getUint8(p + 1);
      if (marker === 0xd9 || marker === 0xda) return null;          // end of image / image data: no EXIF before it
      const size = view.getUint16(p + 2);
      if (marker === 0xe1 && size >= 16 && ascii(bytes, p + 4, 6) === 'Exif\0\0') return gpsFromTiff(view, p + 10);
      p += 2 + size;
    }
    return null;
  } catch {
    return null;   // truncated or malformed: same as "no location in the photo"
  }
}

function ascii(bytes, start, length) {
  return String.fromCharCode(...bytes.subarray(start, start + length));
}

function gpsFromTiff(view, start) {
  const order = view.getUint16(start);
  const le = order === 0x4949;
  if (!le && order !== 0x4d4d) return null;
  const u16 = (o) => view.getUint16(start + o, le);
  const u32 = (o) => view.getUint32(start + o, le);
  if (u16(2) !== 42) return null;
  const entries = (ifd) => {
    const out = new Map();
    const n = u16(ifd);
    for (let i = 0; i < n; i += 1) {
      const e = ifd + 2 + i * 12;
      out.set(u16(e), { type: u16(e + 2), count: u32(e + 4), at: e + 8 });
    }
    return out;
  };
  const pointer = entries(u32(4)).get(0x8825);                         // GPSInfo IFD
  if (!pointer) return null;
  const gps = entries(u32(pointer.at));
  const ref = (tag) => {                                               // 'N'/'S'/'E'/'W', stored inline
    const e = gps.get(tag);
    return e && e.type === 2 ? String.fromCharCode(view.getUint8(start + e.at)) : null;
  };
  const degrees = (tag) => {                                           // 3 RATIONALs: degrees, minutes, seconds
    const e = gps.get(tag);
    if (!e || e.type !== 5 || e.count < 3) return null;
    const off = u32(e.at);
    const part = (k) => { const den = u32(off + 8 * k + 4); return den ? u32(off + 8 * k) / den : NaN; };
    return part(0) + part(1) / 60 + part(2) / 3600;
  };
  let lat = degrees(2);
  let lon = degrees(4);
  const latRef = ref(1);
  const lonRef = ref(3);
  if (lat === null || lon === null || !latRef || !lonRef) return null;
  if (latRef === 'S') lat = -lat;
  if (lonRef === 'W') lon = -lon;
  if (!Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat) > 90 || Math.abs(lon) > 180) return null;
  if (lat === 0 && lon === 0) return null;                             // cameras write 0/0 when they had no fix
  return { lat, lon };
}

/** GPS of a photo File: reads only the first 256 KB, where EXIF lives. */
export async function gpsFromFile(file) {
  if (!file?.slice) return null;
  try { return gpsFromJpeg(await file.slice(0, 256 * 1024).arrayBuffer()); } catch { return null; }
}

function inRing(lon, lat, ring) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i, i += 1) {
    const [xi, yi] = ring[i];
    const [xj, yj] = ring[j];
    if ((yi > lat) !== (yj > lat) && lon < ((xj - xi) * (lat - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

function inShape(lat, lon, shape) {
  const [minLon, minLat, maxLon, maxLat] = shape.bbox;
  if (lon < minLon || lon > maxLon || lat < minLat || lat > maxLat) return false;
  return shape.polygons.some(([outer, ...holes]) => inRing(lon, lat, outer) && !holes.some((h) => inRing(lon, lat, h)));
}

/** Offline reverse geocoding against configs/city_regions.json -> city id, or null outside every city. */
export function cityAt(lat, lon, regions) {
  return Object.entries(regions?.cities || {}).find(([, region]) => inShape(lat, lon, region))?.[0] || null;
}

/** -> {cityId, area}: area = an id from region.areas (e.g. former_quang_nam) that carries a note, or null. */
export function locate(lat, lon, regions) {
  const cityId = cityAt(lat, lon, regions);
  const areas = cityId ? regions.cities[cityId].areas || {} : {};
  return { cityId, area: Object.entries(areas).find(([, shape]) => inShape(lat, lon, shape))?.[0] || null };
}

/** Note of the area the location fell in, while that location still decides the city. */
export function areaNote(state, regions) {
  return (state.area && regions?.cities?.[state.cityId]?.areas?.[state.area]?.note_vi) || '';
}

/** navigator.geolocation error / environment -> status used by applyLocation. */
export function geolocationStatus({ secure, available, errorCode }) {
  if (!secure) return 'insecure';
  if (!available) return 'unavailable';
  if (errorCode === 1) return 'denied';
  return 'unavailable';                                                 // 2 position unavailable, 3 timeout
}

/**
 * state: {cityId, source, notice, area}; source: 'default' | 'saved' | 'manual' | 'device' | 'photo';
 *   area: sub-area of the city the deciding location fell in (e.g. former_quang_nam), never coordinates.
 * event: {type: 'manual', cityId}
 *      | {type: 'device' | 'photo', status: 'ok' | 'outside' | 'none' | 'denied' | 'insecure' | 'unavailable', cityId?, area?}
 * -> {cityId, source, notice, area}: notice = {kind, from, cityId?} for the UI, or null.
 */
export function applyLocation(state, event) {
  if (event.type === 'manual') return { cityId: event.cityId, source: 'manual', notice: null, area: null };
  const from = event.type;
  const taken = { cityId: event.cityId, source: from, notice: null, area: event.area || null };
  if (from === 'device') {   // the user just asked for it: a fresh answer beats an earlier choice
    if (event.status === 'ok' && event.cityId) return taken;
    return { ...state, notice: { kind: event.status, from } };
  }
  if (event.status === 'none') return { ...state, notice: null };
  if (state.source === 'manual' || state.source === 'device') {   // a manual choice or the device location wins
    const differs = event.status === 'ok' && event.cityId !== state.cityId;
    return { ...state, notice: differs ? { kind: 'kept', from, cityId: event.cityId, by: state.source } : null };
  }
  if (event.status === 'ok' && event.cityId) return taken;
  return { ...state, notice: { kind: event.status, from } };
}

/** Notices after which the user has to pick the city by hand. */
export const NEEDS_CHOICE = new Set(['outside', 'denied', 'insecure', 'unavailable']);

export function cityNames(cities) {
  return Object.fromEntries(cities.map((c) => [c.id, c.name_vi.split(',')[0]]));
}

export const SOURCE_LABEL = {
  default: 'Mặc định', saved: 'Lựa chọn lần trước', manual: 'Bạn chọn',
  device: 'Theo vị trí của bạn', photo: 'Theo vị trí trong ảnh',
};

/** Vietnamese text of a notice; names: {cityId: 'Đà Nẵng', ...}. */
export function noticeText(notice, names, currentId) {
  if (!notice) return '';
  const list = Object.values(names);
  const supported = list.length > 1 ? `${list.slice(0, -1).join(', ')} và ${list.at(-1)}` : list[0] || '';
  const pick = 'Chọn thành phố trong ô ở trên.';
  switch (notice.kind) {
    case 'outside': return `${notice.from === 'photo' ? 'Ảnh được chụp' : 'Bạn đang ở'} ngoài ${supported}: chưa có bộ quy định cho khu vực này. ${pick}`;
    case 'denied': return `Bạn chưa cho phép truy cập vị trí. ${pick}`;
    case 'insecure': return `Trình duyệt chỉ cho lấy vị trí khi trang mở bằng HTTPS hoặc localhost. ${pick}`;
    case 'unavailable': return `Không lấy được vị trí lúc này. ${pick}`;
    case 'kept': return `Ảnh có vị trí ở ${names[notice.cityId] || 'thành phố khác'}, nhưng đang dùng ${names[currentId] || ''} `
      + `${notice.by === 'device' ? 'theo vị trí của bạn' : 'theo lựa chọn của bạn'}. Đổi trong ô ở trên nếu cần.`;
    default: return '';
  }
}
