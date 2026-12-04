"""test_hazard_v1 freeze/eval tooling and the image-label review tool. Synthetic fixtures only."""
import hashlib
import importlib.util
import json
import random
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


hz = load('eval/run_hazard_eval.py', 'run_hazard_eval')
rv = load('scripts/review_image_labels.py', 'review_image_labels')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(hz, 'MINIMUM', {'battery': 2, 'not_battery': 2, 'medical': 1})
    rng = random.Random(1)
    rows = []
    spec = [('battery', 'battery_screen', 'verified_present')] * 3 + [('not_battery', 'battery_screen', 'confuser_coin')] * 3 \
        + [('medical', 'detector_medical', 'masknet_author_box')] * 2
    for k, (label, task, src) in enumerate(spec):
        p = tmp_path / f'img/{k}.jpg'; p.parent.mkdir(exist_ok=True)
        Image.frombytes('RGB', (80, 60), rng.randbytes(80 * 60 * 3)).save(p)
        row = {'image': p.relative_to(tmp_path).as_posix(), 'sha256': sha(p), 'task': task, 'label': label,
               'label_source': src, 'source': 'fx', 'license': 'UNIT'}
        if task == 'detector_medical':
            row['hint_boxes'] = [{'box': [10, 10, 40, 40], 'raw_label': 'Mask'}]
        rows.append(row)
    cands = tmp_path / 'cands.json'; cands.write_text(json.dumps(rows))
    return tmp_path, cands, rows


def review_file(root, cands, rows, decisions):
    data = {'manifest_sha256': sha(cands), 'decisions': {r['sha256']: {'decision': decisions.get(i, 'keep'), 'reviewer': 'A'}
                                                         for i, r in enumerate(rows) if decisions.get(i) != 'missing'}}
    path = root / 'review.json'; path.write_text(json.dumps(data)); return path


def test_wilson_interval():
    lo, hi = hz.wilson(45, 50)
    assert 0.78 < lo < 0.79 and 0.95 < hi < 0.96
    assert hz.wilson(0, 0) is None and hz.wilson(10, 10)[1] == 1.0


def test_lock_requires_full_review_and_drops_exclusions(world):
    root, cands, rows = world
    with pytest.raises(SystemExit, match='chưa được người duyệt'):
        hz.build_locks(cands, review_file(root, cands, rows, {0: 'missing'}), 'th', root / 'locks', root)
    out = hz.build_locks(cands, review_file(root, cands, rows, {3: 'ambiguous'}), 'th', root / 'locks', root)
    assert out['battery']['images'] == 5 and out['medical']['images'] == 2
    lock = json.loads((root / 'locks/th_battery.lock').read_text())
    assert lock['excluded'] == {'not_battery:ambiguous': 1} and lock['kind'] == 'image_labels'
    med = json.loads((root / 'locks/th_medical.lock').read_text())
    assert med['items'][0]['boxes'] == [[10, 10, 40, 40]]
    with pytest.raises(SystemExit, match='đã tồn tại'):
        hz.build_locks(cands, review_file(root, cands, rows, {}), 'th', root / 'locks', root)


def test_lock_enforces_plan_minimum_and_matching_review(world, monkeypatch):
    root, cands, rows = world
    with pytest.raises(SystemExit, match='tối thiểu'):
        hz.build_locks(cands, review_file(root, cands, rows, {3: 'wrong_label', 4: 'unusable'}), 'th', root / 'l', root)
    bad = review_file(root, cands, rows, {})
    data = json.loads(bad.read_text()); data['manifest_sha256'] = '0' * 64; bad.write_text(json.dumps(data))
    with pytest.raises(SystemExit, match='không thuộc manifest'):
        hz.build_locks(cands, bad, 'th', root / 'l', root)


def test_verify_detects_tampering(world):
    root, cands, rows = world
    hz.build_locks(cands, review_file(root, cands, rows, {}), 'th', root / 'locks', root)
    path = root / 'locks/th_battery.lock'
    assert hz.verify(path, root)['name'] == 'th_battery'
    Image.new('RGB', (80, 60)).save(root / rows[0]['image'])
    with pytest.raises(SystemExit, match='mất hoặc đổi'):
        hz.verify(path, root)
    lock = json.loads(path.read_text()); lock['items'] = lock['items'][1:]; path.write_text(json.dumps(lock))
    with pytest.raises(SystemExit, match='bị sửa'):
        hz.verify(path, root)


def result(states, image_hazard=False, boxes=None, groups=None):
    boxes = boxes or [[0, 0, 10, 10]] * len(states)
    groups = groups or ['can'] * len(states)
    return {'image_hazard': image_hazard, 'objects': [{'decision': {'state': s, 'group': g}, 'detection': {'bounding_box': b}}
                                                      for s, b, g in zip(states, boxes, groups)]}


def test_evaluate_battery_counts_recall_alarms_and_serious_errors():
    items = [{'image': f'b{i}', 'label': 'battery', 'label_source': 'verified_present'} for i in range(4)] + \
            [{'image': f'n{i}', 'label': 'not_battery', 'label_source': k} for i, k in enumerate(['confuser_coin', 'battery_verified_absent'])]
    outcome = {'b0': (result(['HAZARD']), .99), 'b1': (result([], image_hazard=True), .97), 'b2': (result(['ACCEPT']), .1),
               'b3': (None, .2), 'n0': (result(['REVIEW'], image_hazard=True), .96), 'n1': (result(['ACCEPT']), .01)}
    screen = lambda p: (outcome[p.name][1], outcome[p.name][1] >= .95)
    analyze = lambda p: outcome[p.name][0]
    report, cases = hz.evaluate_battery(items, screen, analyze)
    assert report['pipeline_recall']['k'] == 2 and report['pipeline_recall']['n'] == 4
    assert report['branch_recall']['k'] == 2 and report['input_rejected'] == 1
    assert report['serious_error_ordinary_bin_for_battery']['k'] == 1          # b2 got ACCEPT
    assert report['pipeline_false_alarm_by_negative_kind']['confuser_coin']['k'] == 1
    assert report['pipeline_precision']['k'] == 2 and report['pipeline_precision']['n'] == 3
    assert sorted(cases['missed_batteries']) == ['b2', 'b3']


def test_evaluate_medical_with_and_without_medical_group():
    items = [{'image': 'm0', 'boxes': [[0, 0, 10, 10]]}, {'image': 'm1', 'boxes': [[0, 0, 10, 10]]}, {'image': 'm2', 'boxes': [[0, 0, 10, 10]]}]
    out = {'m0': result(['CONFIRM'], groups=['bag_film']), 'm1': result(['REVIEW'], boxes=[[50, 50, 60, 60]]), 'm2': result(['HAZARD'], groups=['medical'])}
    report, cases = hz.evaluate_medical(items, lambda p: out[p.name], ['bag_film', 'can'])
    assert report['detected_any_group_iou50']['k'] == 2 and report['serious_error_ordinary_bin_for_medical']['k'] == 1
    assert report['medical_group_recall_iou50'].startswith('not_applicable') and cases['missed_medical_images'] == ['m1']
    report, _ = hz.evaluate_medical(items, lambda p: out[p.name], ['medical'])
    assert report['medical_group_recall_iou50']['k'] == 1


def test_review_tool_saves_each_decision_with_reviewer(world, tmp_path):
    root, cands, rows = world
    # the tool resolves images relative to the repo root; point it at the fixture root
    rv.ROOT = root
    review = tmp_path / 'out/review.json'
    client = TestClient(rv.create_app(cands, review))
    items = client.get('/api/items').json()
    assert len(items) == 8 and all(i['decision'] is None for i in items)
    assert client.get(f"/api/image/{rows[6]['sha256']}").headers['content-type'] == 'image/jpeg'
    assert client.get('/api/image/' + '0' * 64).status_code == 404
    assert client.post('/api/decide', json={'sha256': rows[0]['sha256'], 'decision': 'keep'}).status_code == 400  # no name
    assert client.post('/api/decide', json={'sha256': rows[0]['sha256'], 'decision': 'delete', 'reviewer': 'A'}).status_code == 400
    ok = client.post('/api/decide', json={'sha256': rows[0]['sha256'], 'decision': 'ambiguous', 'reviewer': 'Bảo'})
    assert ok.json()['reviewed'] == 1
    saved = json.loads(review.read_text())
    assert saved['decisions'][rows[0]['sha256']]['reviewer'] == 'Bảo' and saved['manifest_sha256'] == sha(cands)
    part = TestClient(rv.create_app(cands, tmp_path / 'p.json', part='2/3')).get('/api/items').json()
    assert len(part) == 3
    locked = TestClient(rv.create_app(cands, tmp_path / 'q.json', access_code='code-1234567890'), base_url='http://192.168.1.4')
    assert locked.get('/api/items').status_code == 401 and locked.get('/?access=code-1234567890').status_code == 200
    assert locked.get('/api/items').status_code == 200
