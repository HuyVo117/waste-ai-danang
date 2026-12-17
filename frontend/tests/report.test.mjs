import assert from 'node:assert/strict';
import test from 'node:test';
import { foundGroups, foundNames, mapLink, reportText } from '../src/demo/report.mjs';

const result = { objects: [
  { decision: { group: 'bottle', group_label_vi: 'Chai, lọ' }, detection: { label_vi: 'chai' } },
  { decision: { group: 'bottle', group_label_vi: 'Chai, lọ' }, detection: { label_vi: 'chai' } },
  { decision: { group: null }, detection: { label_vi: 'ghế' } },
] };

test('names and groups are distinct, groups skip objects without one', () => {
  assert.deepEqual(foundNames(result), ['Chai, lọ', 'ghế']);
  assert.deepEqual(foundGroups(result), ['bottle']);
  assert.deepEqual(foundGroups(null), []);
});

test('report text carries a map link and skips empty fields', () => {
  const text = reportText({ id: 7, created_at: '2026-12-17T03:00:00Z', latitude: 16.06123456, longitude: 108.2, severity: 'high',
    address: '', description: 'Rác dưới chân cầu', detected_waste_classes: [] }, 'Đà Nẵng');
  assert.match(text, /^Phản ánh điểm rác #7 \(Đà Nẵng\)/);
  assert.ok(text.includes(mapLink(16.06123456, 108.2)));
  assert.ok(text.includes('16.06123, 108.20000'));
  assert.ok(!text.includes('Địa chỉ') && !text.includes('Camera nhận ra'));
  assert.ok(text.includes('Mức độ: Nhiều, cần xử lý sớm'));
});

test('group ids are shown with their Vietnamese names', () => {
  const r = { id: 1, created_at: '2026-12-17T03:00:00Z', latitude: 16, longitude: 108, severity: 'low', detected_waste_classes: ['bottle', 'xyz'] };
  assert.ok(reportText(r, '', { bottle: 'Chai / lọ' }).includes('Camera nhận ra: Chai / lọ, xyz'));
});
