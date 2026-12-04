import test from 'node:test';
import assert from 'node:assert/strict';
import { answersComplete, binText, countStates, errorMessage, hashRoute, phoneUrl, phoneUrlReachable, replaceDecision, resolveRequest } from '../src/demo/logic.mjs';

const session = { session_id: 'abc_DEF-1', access_code: 'secret-code-12', lan_addresses: ['192.168.1.20'] };

test('phone link swaps localhost for the LAN address and carries code + pair id', () => {
  const url = phoneUrl({ origin: 'http://localhost:8000' }, session);
  assert.equal(url, 'http://192.168.1.20:8000/?access=secret-code-12#/phone/abc_DEF-1');
  assert.equal(phoneUrlReachable({ origin: 'http://localhost:8000' }, session), true);
  // opened via the LAN address already: keep it; no code configured: no query
  assert.equal(phoneUrl({ origin: 'http://10.0.0.5:5173' }, { ...session, access_code: null }), 'http://10.0.0.5:5173/#/phone/abc_DEF-1');
  assert.equal(phoneUrlReachable({ origin: 'http://127.0.0.1:8000' }, { ...session, lan_addresses: [] }), false);
});

test('hash routes', () => {
  assert.deepEqual(hashRoute(''), { page: 'classify', pairId: null });
  assert.deepEqual(hashRoute('#/display'), { page: 'display', pairId: null });
  assert.deepEqual(hashRoute('#/phone/abc_DEF-1'), { page: 'phone', pairId: 'abc_DEF-1' });
  assert.deepEqual(hashRoute('#/nope'), { page: 'classify', pairId: null });
});

test('confirm answers and resolve request', () => {
  const qs = [{ id: 'material', options: [{ value: 'paper' }, { value: 'plastic' }] }, { id: 'food_residue', options: [{ value: 'no' }, { value: 'yes' }] }];
  assert.equal(answersComplete(qs, { material: 'paper' }), false);
  assert.equal(answersComplete(qs, { material: 'metal', food_residue: 'no' }), false);
  assert.equal(answersComplete(qs, { material: 'paper', food_residue: 'no' }), true);
  assert.deepEqual(resolveRequest({ group: 'cup' }, { material: 'paper', food_residue: 'no' }), { group: 'cup', material: 'paper', food_residue: 'no' });
  assert.deepEqual(resolveRequest({ group: 'carton' }, { food_residue: 'yes' }), { group: 'carton', food_residue: 'yes' });
});

test('replaceDecision recounts states', () => {
  const result = { objects: [{ decision: { state: 'CONFIRM' } }, { decision: { state: 'REVIEW' } }] };
  const next = replaceDecision(result, 0, { state: 'ACCEPT' }, { food_residue: 'no' });
  assert.deepEqual(next.state_counts, { ACCEPT: 1, CONFIRM: 0, REVIEW: 1, HAZARD: 0 });
  assert.deepEqual(countStates([]), { ACCEPT: 0, CONFIRM: 0, REVIEW: 0, HAZARD: 0 });
  assert.equal(result.objects[0].decision.state, 'CONFIRM'); // not mutated
});

test('texts', () => {
  assert.equal(binText({ law_group: 1, label_vi: 'Tái chế' }), 'Tái chế (nhóm 1)');
  assert.equal(binText({ law_group: 3, sub: '3.1', label_vi: 'Nguy hại' }), 'Nguy hại (nhóm 3, mục 3.1)');
  assert.equal(errorMessage(400, { detail: 'Ảnh hỏng' }), 'Ảnh hỏng');
  assert.equal(errorMessage(503, { detail: { message: 'Model chưa sẵn sàng' } }), 'Model chưa sẵn sàng');
  assert.match(errorMessage(401, null), /mã truy cập/);
});

import { binTally, historyEntry, historyStats } from '../src/demo/logic.mjs';

test('bin tally and local history summary', () => {
  const result = { image_hazard: false, objects: [
    { decision: { state: 'ACCEPT', bin: { id: 'recyclable', label_vi: 'Tái chế', law_group: 1 }, group_label_vi: 'Lon' } },
    { decision: { state: 'HAZARD', bin: { id: 'hazardous', label_vi: 'Nguy hại', law_group: 3 } } },
    { decision: { state: 'CONFIRM', bin: null } }, { decision: { state: 'REVIEW', bin: null } }] };
  assert.deepEqual(binTally(result), { pending: 1, review: 1, recyclable: 1, hazardous: 1 });
  assert.equal(binTally({ image_hazard: true, objects: [] }).hazardous, 1);
  const jp = { city: { id: 'nagasaki' }, image_hazard: true, objects: [{ decision: { state: 'ACCEPT', parts: [
    { name_vi: 'Thân chai', bin: { id: 'recyclable', name_vi: 'Rác tài nguyên' } }, { name_vi: 'Nắp', bin: { id: 'plastic_packaging', name_vi: 'Bao bì nhựa' } }] } },
    { decision: { state: 'HAZARD', bin: null, questions: [{ id: 'kind' }] } }] };
  assert.deepEqual(binTally(jp), { pending: 1, review: 0, recyclable: 1, plastic_packaging: 1 });
  const entry = historyEntry(result, { id: 'a', at: 1, source: 'photo' });
  assert.equal(entry.objects[0].group, 'Lon');
  assert.deepEqual(historyEntry(jp, { id: 'b', at: 2 }).objects[0].bins, ['Rác tài nguyên', 'Bao bì nhựa']);
  assert.deepEqual(historyStats([entry, entry]), { photos: 2, objects: 8, waiting: 4, bins: { 'Tái chế': 2, 'Nguy hại': 2 } });
});

test('city-aware bin text and resolve request', () => {
  assert.equal(binText({ id: 'burnable', name_vi: 'Rác cháy được', name_local: '燃やせるごみ' }), 'Rác cháy được (燃やせるごみ)');
  assert.deepEqual(resolveRequest({ group: 'cup' }, { kind: 'cup_noodle' }, 'yokkaichi'), { group: 'cup', answer: 'cup_noodle', city: 'yokkaichi' });
  assert.deepEqual(resolveRequest({ group: 'cup' }, { material: 'paper', food_residue: 'no' }, 'danang'), { group: 'cup', material: 'paper', food_residue: 'no' });
});
