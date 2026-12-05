import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { applyLocation, cityAt, geolocationStatus, gpsFromJpeg, noticeText } from '../src/demo/location.mjs';

const regions = JSON.parse(readFileSync(new URL('../../configs/city_regions.json', import.meta.url), 'utf8'));

/** Minimal JPEG: SOI, APP1 Exif (IFD0 -> GPS IFD with refs and DMS rationals), EOI. */
function jpegWithGps({ lat, lon, latRef = 'N', lonRef = 'E', little = true, gps = true }) {
  const tiff = new DataView(new ArrayBuffer(200));
  const u16 = (o, v) => tiff.setUint16(o, v, little);
  const u32 = (o, v) => tiff.setUint32(o, v, little);
  u16(0, little ? 0x4949 : 0x4d4d); u16(2, 42); u32(4, 8);
  u16(8, 1);                                               // IFD0: one entry
  u16(10, gps ? 0x8825 : 0x010f); u16(12, 4); u32(14, 1); u32(18, 26); u32(22, 0);
  u16(26, 4);                                              // GPS IFD: four entries
  const entry = (i, tag, type, count, value) => { const e = 28 + i * 12; u16(e, tag); u16(e + 2, type); u32(e + 4, count); value(e + 8); };
  const dms = (deg) => { const d = Math.floor(deg); const m = Math.floor((deg - d) * 60); const s = Math.round(((deg - d) * 60 - m) * 60 * 1000); return [[d, 1], [m, 1], [s, 1000]]; };
  const rationals = (off, parts) => parts.forEach(([n, den], k) => { u32(off + 8 * k, n); u32(off + 8 * k + 4, den); });
  entry(0, 1, 2, 2, (o) => tiff.setUint8(o, latRef.charCodeAt(0)));
  entry(1, 2, 5, 3, (o) => u32(o, 80));
  entry(2, 3, 2, 2, (o) => tiff.setUint8(o, lonRef.charCodeAt(0)));
  entry(3, 4, 5, 3, (o) => u32(o, 104));
  u32(76, 0);
  rationals(80, dms(lat)); rationals(104, dms(lon));
  const body = new Uint8Array(tiff.buffer, 0, 128);
  const app1 = new Uint8Array(2 + 2 + 6 + body.length);
  app1.set([0xff, 0xe1, (app1.length - 2) >> 8, (app1.length - 2) & 0xff]);
  app1.set([...'Exif\0\0'].map((c) => c.charCodeAt(0)), 4);
  app1.set(body, 10);
  const jfif = [0xff, 0xe0, 0x00, 0x04, 0x00, 0x00];      // an APP0 before the EXIF block, as cameras write
  return Uint8Array.from([0xff, 0xd8, ...jfif, ...app1, 0xff, 0xd9]);
}

test('reads EXIF GPS in both byte orders, with hemispheres', () => {
  for (const little of [true, false]) {
    const g = gpsFromJpeg(jpegWithGps({ lat: 16.0544, lon: 108.2022, little }));
    assert.ok(Math.abs(g.lat - 16.0544) < 1e-4 && Math.abs(g.lon - 108.2022) < 1e-4, JSON.stringify(g));
  }
  const sw = gpsFromJpeg(jpegWithGps({ lat: 33.86, lon: 151.2, latRef: 'S', lonRef: 'W' }));
  assert.ok(sw.lat < 0 && sw.lon < 0);
});

test('photo without GPS, without EXIF, not a JPEG or cut short -> null, never an exception', () => {
  assert.equal(gpsFromJpeg(jpegWithGps({ lat: 16, lon: 108, gps: false })), null);
  assert.equal(gpsFromJpeg(Uint8Array.from([0xff, 0xd8, 0xff, 0xda, 0, 2, 0xff, 0xd9])), null);
  assert.equal(gpsFromJpeg(new TextEncoder().encode('\x89PNG....')), null);
  assert.equal(gpsFromJpeg(jpegWithGps({ lat: 16, lon: 108 }).subarray(0, 40)), null);
  assert.equal(gpsFromJpeg(jpegWithGps({ lat: 0, lon: 0 })), null);      // "no fix" written as 0/0
});

test('offline city lookup: inside, neighbouring towns and far away', () => {
  const cases = [[16.0544, 108.2022, 'danang'], [15.8801, 108.338, 'danang'], [16.4637, 107.5909, null],
    [16.256, 108.07, null], [32.7524, 129.8697, 'nagasaki'], [32.8297, 129.8486, null],
    [34.9653, 136.6245, 'yokkaichi'], [34.882, 136.5843, null], [21.0285, 105.8542, null], [35.6812, 139.7671, null]];
  for (const [lat, lon, want] of cases) assert.equal(cityAt(lat, lon, regions), want, `${lat},${lon}`);
  assert.match(regions.license, /OpenStreetMap contributors, ODbL/);
});

test('source order: device > photo > picker; a manual choice overrides both', () => {
  const start = { cityId: 'danang', source: 'saved' };
  // photo with GPS in Nagasaki, nothing chosen yet -> photo decides
  const p = applyLocation(start, { type: 'photo', status: 'ok', cityId: 'nagasaki' });
  assert.deepEqual([p.cityId, p.source, p.notice], ['nagasaki', 'photo', null]);
  // photo without GPS -> picker value stays, no message
  assert.deepEqual(applyLocation(start, { type: 'photo', status: 'none' }), { ...start, notice: null });
  // photo outside every city -> stays, says there is no rule set there
  const out = applyLocation(start, { type: 'photo', status: 'outside' });
  assert.equal(out.cityId, 'danang'); assert.equal(out.notice.kind, 'outside');
  // device location wins over a later photo
  const d = applyLocation(start, { type: 'device', status: 'ok', cityId: 'yokkaichi' });
  const dp = applyLocation(d, { type: 'photo', status: 'ok', cityId: 'nagasaki' });
  assert.deepEqual([dp.cityId, dp.source, dp.notice.kind, dp.notice.by], ['yokkaichi', 'device', 'kept', 'device']);
  // manual override beats device and photo; pressing the button again asks the device afresh
  const m = applyLocation(d, { type: 'manual', cityId: 'danang' });
  assert.deepEqual([m.cityId, m.source], ['danang', 'manual']);
  assert.equal(applyLocation(m, { type: 'photo', status: 'ok', cityId: 'nagasaki' }).cityId, 'danang');
  assert.equal(applyLocation(m, { type: 'device', status: 'ok', cityId: 'nagasaki' }).cityId, 'nagasaki');
  // permission refused -> keep the choice, explain
  const denied = applyLocation(m, { type: 'device', status: geolocationStatus({ secure: true, available: true, errorCode: 1 }) });
  assert.deepEqual([denied.cityId, denied.notice.kind], ['danang', 'denied']);
  assert.equal(geolocationStatus({ secure: false, available: true }), 'insecure');
  assert.equal(geolocationStatus({ secure: true, available: false }), 'unavailable');
});

test('notices name the supported cities and never show coordinates', () => {
  const names = { danang: 'Đà Nẵng', nagasaki: 'Nagasaki', yokkaichi: 'Yokkaichi' };
  const text = noticeText({ kind: 'outside', from: 'photo' }, names, 'danang');
  assert.match(text, /ngoài Đà Nẵng, Nagasaki và Yokkaichi: chưa có bộ quy định cho khu vực này/);
  assert.doesNotMatch(text, /\d/);
  assert.match(noticeText({ kind: 'kept', from: 'photo', cityId: 'nagasaki', by: 'manual' }, names, 'danang'), /vị trí ở Nagasaki.*đang dùng Đà Nẵng theo lựa chọn của bạn/);
  assert.match(noticeText({ kind: 'kept', from: 'photo', cityId: 'nagasaki', by: 'device' }, names, 'yokkaichi'), /đang dùng Yokkaichi theo vị trí của bạn/);
});

test('former Quang Nam: Da Nang rules with a transition note, only while the location decides', async () => {
  const { areaNote, locate } = await import('../src/demo/location.mjs');
  const note = 'Đang áp dụng quy định của TP Đà Nẵng; khu vực Quảng Nam cũ có thể còn quy định chuyển tiếp.';
  for (const [lat, lon] of [[15.8801, 108.338], [15.5736, 108.474], [15.96, 108.255]]) {     // Hội An, Tam Kỳ, Điện Ngọc
    assert.deepEqual(locate(lat, lon, regions), { cityId: 'danang', area: 'former_quang_nam' });
  }
  for (const [lat, lon] of [[16.0544, 108.2022], [16.0, 108.22], [15.9977, 107.9886]]) {     // centre, Hòa Xuân, Bà Nà
    assert.deepEqual(locate(lat, lon, regions), { cityId: 'danang', area: null });
  }
  assert.deepEqual(locate(32.7524, 129.8697, regions), { cityId: 'nagasaki', area: null });
  assert.deepEqual(locate(16.4637, 107.5909, regions), { cityId: null, area: null });
  const start = { cityId: 'nagasaki', source: 'saved', notice: null, area: null };
  const hoian = applyLocation(start, { type: 'photo', status: 'ok', cityId: 'danang', area: 'former_quang_nam' });
  assert.equal(areaNote(hoian, regions), note);
  assert.equal(areaNote(applyLocation(hoian, { type: 'manual', cityId: 'danang' }), regions), '');            // chosen by hand
  assert.equal(areaNote(applyLocation(hoian, { type: 'device', status: 'ok', cityId: 'danang', area: null }), regions), '');
  assert.equal(areaNote(applyLocation(hoian, { type: 'photo', status: 'none' }), regions), note);           // still the same place
});
