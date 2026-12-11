"""Phone pairing, LAN access code, consent-only storage, scorecards and SPA serving. No model weights."""
import json

import pytest
from fastapi.testclient import TestClient

from backend.app import battery_screen, decision_routes, demo_routes, main, pairing, yolo_detector as yolo
from backend.tests.test_api_contract import api_client  # noqa: F401  (fixture)
from backend.tests.test_decision_engine import det, fake_detection_response, sharp_jpeg


@pytest.fixture
def fake_models(monkeypatch):
    detections = [det('cup', .8, [130, 10, 300, 200]), det('can', .9, [10, 10, 120, 120])]
    monkeypatch.setattr(yolo, 'detect', lambda image, q: fake_detection_response(detections, image))
    monkeypatch.setattr(battery_screen, 'capabilities', lambda: {'runtime_ready': False, 'readiness_reason': 'fixture'})
    monkeypatch.setattr(pairing, '_SESSIONS', {})


def upload():
    return {'file': ('x.jpg', sharp_jpeg(), 'image/jpeg')}


def test_phone_result_reaches_display_and_confirm_is_recomputed(api_client, fake_models):  # noqa: F811
    session = api_client.post('/api/pair/sessions').json()
    sid = session['session_id']
    assert len(sid) >= 12 and session['access_code'] is None
    assert api_client.get(f'/api/pair/sessions/{sid}').json()['latest'] is None
    sent = api_client.post(f'/api/pair/sessions/{sid}/analyze', files=upload()).json()
    assert sent['seq'] == 1 and [o['decision']['state'] for o in sent['result']['objects']] == ['CONFIRM', 'ACCEPT']
    shown = api_client.get(f'/api/pair/sessions/{sid}').json()['latest']   # what the big screen polls
    assert shown['seq'] == 1 and shown['version'] == 1 and shown['source'] == 'phone'
    image = api_client.get(shown['image_url'])
    assert image.status_code == 200 and image.headers['content-type'] == 'image/jpeg'
    url = f'/api/pair/sessions/{sid}/results/1/objects/0/resolve'
    assert api_client.post(url, json={'group': 'can'}).status_code == 409           # wrong group
    assert api_client.post(f'/api/pair/sessions/{sid}/results/1/objects/1/resolve', json={'group': 'can'}).status_code == 409  # not CONFIRM
    assert api_client.post(url, json={'group': 'cup', 'material': 'paper'}).status_code == 400  # food question unanswered
    done = api_client.post(url, json={'group': 'cup', 'material': 'paper', 'food_residue': 'yes'}).json()
    assert done['version'] == 2 and done['result']['objects'][0]['decision']['material'] == 'residual'
    assert done['result']['state_counts']['ACCEPT'] == 2
    assert api_client.get(f'/api/pair/sessions/{sid}').json()['latest']['version'] == 2


def test_unknown_or_expired_session(api_client, fake_models, monkeypatch):  # noqa: F811
    assert api_client.get('/api/pair/sessions/nope').status_code == 404
    sid = api_client.post('/api/pair/sessions').json()['session_id']
    monkeypatch.setattr(pairing, 'SESSION_TTL_S', -1)
    assert api_client.get(f'/api/pair/sessions/{sid}').status_code == 404


def test_session_keeps_only_recent_results(api_client, fake_models, monkeypatch):  # noqa: F811
    monkeypatch.setattr(pairing, 'KEEP_RESULTS', 2)
    sid = api_client.post('/api/pair/sessions').json()['session_id']
    pairing._SESSIONS[sid]['results'] = pairing.deque(maxlen=2)
    for _ in range(3):
        api_client.post(f'/api/pair/sessions/{sid}/analyze', files=upload())
    assert api_client.get(f'/api/pair/sessions/{sid}/results/1/image.jpg').status_code == 404
    assert api_client.get(f'/api/pair/sessions/{sid}/results/3/image.jpg').status_code == 200


def test_qr_only_for_http_urls(api_client):  # noqa: F811
    ok = api_client.get('/api/pair/qr.svg', params={'data': 'http://192.168.1.5:8000/?access=x#/phone/abc'})
    assert ok.status_code == 200 and ok.headers['content-type'].startswith('image/svg') and b'<svg' in ok.content
    assert api_client.get('/api/pair/qr.svg', params={'data': 'javascript:alert(1)'}).status_code == 400


def test_lan_access_code(monkeypatch, fake_models, tmp_path):
    monkeypatch.setenv('WASTE_ACCESS_CODE', 'demo-code-123456')
    monkeypatch.setattr(main, 'find_checkpoint_path', lambda: tmp_path / 'absent.pth')
    with TestClient(main.app, client=('192.168.1.50', 50000)) as phone:
        assert phone.post('/api/pair/sessions').status_code == 401
        assert phone.get('/api/decision/info?access=wrong-code-000000').status_code == 401
        first = phone.get('/api/decision/info?access=demo-code-123456')
        assert first.status_code == 200 and 'waste_access' in first.headers.get('set-cookie', '')
        assert phone.post('/api/pair/sessions').status_code == 200   # cookie from the first visit
    with TestClient(main.app, client=('127.0.0.1', 50000)) as laptop:   # the laptop itself is exempt
        body = laptop.post('/api/pair/sessions').json()
        assert body['access_code'] == 'demo-code-123456'
    monkeypatch.setenv('WASTE_ACCESS_CODE', 'short')                   # < 12 chars: disabled, never a weak code
    with TestClient(main.app, client=('192.168.1.50', 50000)) as phone:
        assert phone.get('/api/decision/info').status_code == 200


def test_contribute_requires_consent_and_marks_never_test(api_client, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(decision_routes, 'CONTRIBUTIONS_DIR', tmp_path / 'contrib')
    refused = api_client.post('/api/decision/contribute', files=upload(), data={'consent': 'false'})
    assert refused.status_code == 400 and not (tmp_path / 'contrib').exists()
    ok = api_client.post('/api/decision/contribute', files=upload(),
                         data={'consent': 'true', 'meta': json.dumps({'via': 'web', 'objects': [{'group': 'cup', 'state': 'ACCEPT'}]})})
    assert ok.status_code == 200 and ok.json()['purpose'] == 'review_queue_only'
    saved = list((tmp_path / 'contrib').rglob('*.json'))
    record = json.loads(saved[0].read_text(encoding='utf-8'))
    assert record['never_test'] is True and record['consent'] is True and len(list((tmp_path / 'contrib').rglob('*.jpg'))) == 1
    assert api_client.post('/api/decision/contribute', files=upload(), data={'consent': 'true', 'meta': '[1]'}).status_code == 400


def test_feedback_keeps_each_submission_and_marks_sample_as_never_train(api_client, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(decision_routes, 'CONTRIBUTIONS_DIR', tmp_path)
    options = api_client.get('/api/decision/info').json()['feedback_labels']
    assert options['bottle'] and options['medical']
    feedback = {'comment': 'Sửa nhầm và bổ sung vật thiếu.', 'annotations': [
        {'kind': 'correction', 'object_index': 0, 'model_label': 'bottle_jar', 'label': 'can', 'box': [0, 0, .5, .5]},
        {'kind': 'missed', 'label': 'custom', 'custom_label': 'Nắp hộp', 'box': [.6, .6, .9, .9]},
        {'kind': 'not_waste', 'object_index': 1, 'box': [.1, .3, .2, .4]},
    ]}
    meta = {'city': 'danang', 'feedback': feedback}
    first = api_client.post('/api/decision/contribute', files=upload(), data={'consent': 'true', 'meta': json.dumps(meta)})
    feedback['demo_id'] = 'bottles_beach'
    second = api_client.post('/api/decision/contribute', files=upload(), data={'consent': 'true', 'meta': json.dumps(meta)})
    assert first.status_code == second.status_code == 200
    a, b = first.json()['id'], second.json()['id']
    assert a != b
    records = {p.stem: json.loads(p.read_text(encoding='utf-8')) for p in tmp_path.rglob('*.json')}
    assert records[a]['never_test'] and records[a]['meta']['feedback']['annotations'] == feedback['annotations']
    assert records[b]['never_train'] and records[b]['meta']['feedback']['demo_id'] == 'bottles_beach'


@pytest.mark.parametrize('annotation', [
    {'kind': 'missed', 'label': 'can', 'box': [0, 0, 1.1, .5]},
    {'kind': 'missed', 'label': 'custom', 'box': [0, 0, .5, .5]},
    {'kind': 'correction', 'object_index': 0, 'label': 'unknown_label', 'box': [0, 0, .5, .5]},
    {'kind': 'not_waste', 'box': [0, 0, .5, .5]},
])
def test_invalid_feedback_is_rejected_before_writing(api_client, monkeypatch, tmp_path, annotation):  # noqa: F811
    contribution_dir = tmp_path / 'contributions'
    monkeypatch.setattr(decision_routes, 'CONTRIBUTIONS_DIR', contribution_dir)
    meta = {'feedback': {'annotations': [annotation]}}
    response = api_client.post('/api/decision/contribute', files=upload(), data={'consent': 'true', 'meta': json.dumps(meta)})
    assert response.status_code == 400
    assert not contribution_dir.exists()


def test_scorecards_flag_smoke_sets(api_client, monkeypatch, tmp_path):  # noqa: F811
    (tmp_path / 's.json').write_text(json.dumps({'created_at': 'x', 'model': {'sha256': 'a' * 64}, 'code': {'git_commit': 'b' * 40},
                                                 'test_sets': {'smoke_v3_test': {'images': 11, 'map50': .22, 'per_class': {}}}}))
    monkeypatch.setattr(demo_routes, 'SCORECARDS', tmp_path)
    body = api_client.get('/api/demo/scorecards').json()
    assert body['official_available'] is False and body['scorecards'][0]['test_sets']['smoke_v3_test']['official'] is False


def test_spa_serving_never_shadows_api(api_client, monkeypatch, tmp_path):  # noqa: F811
    (tmp_path / 'assets').mkdir()
    (tmp_path / 'index.html').write_text('<!doctype html><title>demo</title>')
    (tmp_path / 'assets' / 'a.js').write_text('console.log(1)')
    monkeypatch.setattr(main, 'FRONTEND_DIST', tmp_path)
    assert 'demo' in api_client.get('/').text and 'demo' in api_client.get('/some/deep/link').text
    assert api_client.get('/assets/a.js').headers['cache-control'].startswith('public')
    assert api_client.get('/api/does-not-exist').status_code == 404
    assert api_client.get('/../backend/app/main.py').status_code in (200, 404) and 'import' not in api_client.get('/../backend/app/main.py').text
    assert api_client.get('/api/decision/info').status_code == 200


@pytest.fixture
def demo_dir(tmp_path, monkeypatch):
    (tmp_path / 'images').mkdir(); (tmp_path / 'replay').mkdir()
    (tmp_path / 'images/d1.jpg').write_bytes(sharp_jpeg())
    models = {'detector_checkpoint_sha256': 'a', 'battery_checkpoint_sha256': 'b', 'decision_engine_config_sha256': 'c'}
    (tmp_path / 'manifest.json').write_text(json.dumps({'note_vi': 'chọn để minh họa', 'models': models, 'items': [
        {'id': 'd1', 'scenario': 1, 'title_vi': 'Chai', 'image': str(tmp_path / 'images/d1.jpg')}]}))
    (tmp_path / 'replay/d1.json').write_text(json.dumps({'demo_id': 'd1', 'models': models,
                                                          'result': {'objects': [], 'image_hazard': False, 'state_counts': {}}}))
    monkeypatch.setattr(demo_routes, 'DEMO_DIR', tmp_path)
    monkeypatch.setattr(demo_routes, 'ROOT', tmp_path)   # manifest image paths resolve here (absolute in the fixture)
    monkeypatch.setattr(demo_routes, 'current_models', lambda: models)
    monkeypatch.delenv('WASTE_DEMO_REPLAY', raising=False)
    return tmp_path


def test_demo_set_live_replay_and_fallback(api_client, fake_models, demo_dir, monkeypatch):  # noqa: F811
    listing = api_client.get('/api/demo/set').json()
    assert listing['items'][0]['id'] == 'd1' and listing['replay_forced'] is False
    assert api_client.get('/api/demo/set/d1/image.jpg').status_code == 200
    assert api_client.get('/api/demo/set/nope/image.jpg').status_code == 404
    live = api_client.post('/api/demo/set/d1/analyze').json()
    assert 'replay' not in live and live['demo_id'] == 'd1' and live['objects'][0]['decision']['state'] == 'CONFIRM'
    monkeypatch.setenv('WASTE_DEMO_REPLAY', '1')
    forced = api_client.post('/api/demo/set/d1/analyze').json()
    assert forced['replay'] == {'reason': 'forced_by_config', 'stale': False, 'computed_with': forced['replay']['computed_with']}
    monkeypatch.delenv('WASTE_DEMO_REPLAY')

    def broken(image, q):
        raise yolo.YoloServiceError('yolo_model_unavailable', 'unavailable', 'Thiếu checkpoint')
    monkeypatch.setattr(yolo, 'detect', broken)
    monkeypatch.setattr(demo_routes, 'current_models', lambda: {'detector_checkpoint_sha256': 'other'})
    fallback = api_client.post('/api/demo/set/d1/analyze').json()
    assert fallback['replay']['reason'] == 'live_model_unavailable' and fallback['replay']['stale'] is True


def test_demo_into_pair_session(api_client, fake_models, demo_dir):  # noqa: F811
    sid = api_client.post('/api/pair/sessions').json()['session_id']
    entry = api_client.post(f'/api/pair/sessions/{sid}/demo/d1').json()
    assert entry['source'] == 'demo' and entry['seq'] == 1
    assert api_client.get(f'/api/pair/sessions/{sid}').json()['latest']['source'] == 'demo'
    assert api_client.post(f'/api/pair/sessions/{sid}/demo/nope').status_code == 404


def test_litter_reports_mark_samples_and_accept_detected_groups(api_client):  # noqa: F811
    reports = api_client.get('/api/litter-reports', params={'source_type': 'citizen'}).json()
    assert reports and all(r['is_sample'] for r in reports)          # seeded demo hotspots
    created = api_client.post('/api/litter-reports', data={'latitude': 16.06, 'longitude': 108.22, 'description': 'thử',
                                                            'detected_groups': 'bottle, medical, not_a_group, bottle'}).json()
    assert created['detected_waste_classes'] == ['bottle', 'medical'] and created['severity'] == 'critical'
    mine = [r for r in api_client.get('/api/litter-reports').json() if r['id'] == created['report_id']]
    assert mine and mine[0]['is_sample'] is False
