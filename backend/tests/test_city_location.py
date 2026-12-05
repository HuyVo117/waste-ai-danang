"""Stage 2 (ADR D11): city boundaries for the browser, and no location kept on the server."""
import io
import json

from PIL import Image

from backend.app import city_rules, decision_routes
from backend.tests.test_api_contract import api_client  # noqa: F401  (fixture)
from backend.tests.test_decision_engine import sharp_jpeg


def jpeg_with_gps_and_rotation() -> bytes:
    """A camera-like JPEG: rotate-90 flag, GPS in Da Nang, a maker field."""
    with Image.open(io.BytesIO(sharp_jpeg())) as im:
        exif = Image.Exif()
        exif[0x0112] = 6
        exif[0x010f] = 'PhoneMaker'
        exif[0x8825] = {1: 'N', 2: (16.0, 3.0, 15.0), 3: 'E', 4: (108.0, 12.0, 8.0)}
        out = io.BytesIO()
        im.save(out, format='JPEG', exif=exif)
        return out.getvalue()


def test_regions_cover_every_city_with_osm_attribution(api_client):  # noqa: F811
    body = api_client.get('/api/decision/regions').json()
    assert set(body['cities']) == {c['id'] for c in city_rules.cities()}
    assert 'OpenStreetMap contributors' in body['license'] and 'ODbL' in body['license']
    note = body['cities']['danang']['areas']['former_quang_nam']['note_vi']
    assert note == 'Đang áp dụng quy định của TP Đà Nẵng; khu vực Quảng Nam cũ có thể còn quy định chuyển tiếp.'
    for region in body['cities'].values():
        min_lon, min_lat, max_lon, max_lat = region['bbox']
        assert min_lon < max_lon and min_lat < max_lat and region['polygons'][0][0][0] == region['polygons'][0][0][-1]


def test_contribution_is_stored_without_exif_gps_or_coordinates(api_client, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(decision_routes, 'CONTRIBUTIONS_DIR', tmp_path / 'contrib')
    raw = jpeg_with_gps_and_rotation()
    with Image.open(io.BytesIO(raw)) as original:
        assert original.getexif().get_ifd(0x8825)                       # the upload does carry GPS
        upright = Image.open(io.BytesIO(raw)).size[::-1]
    meta = {'via': 'web', 'city': 'danang', 'lat': 16.05, 'location': {'lon': 108.2},
            'objects': [{'group': 'cup', 'state': 'ACCEPT', 'gps': [16, 108]}]}
    ok = api_client.post('/api/decision/contribute', files={'file': ('IMG_0001.jpg', raw, 'image/jpeg')},
                         data={'consent': 'true', 'meta': json.dumps(meta)})
    assert ok.status_code == 200
    [stored] = list((tmp_path / 'contrib').rglob('*.jpg'))
    with Image.open(stored) as im:
        assert not dict(im.getexif()) and 'exif' not in im.info and im.size == upright   # rotation baked in, nothing else
    assert b'PhoneMaker' not in stored.read_bytes()
    record = json.loads(next((tmp_path / 'contrib').rglob('*.json')).read_text(encoding='utf-8'))
    assert record['metadata_removed'] is True and record['meta'] == {'via': 'web', 'city': 'danang', 'objects': [{'group': 'cup', 'state': 'ACCEPT'}]}
    assert record['sha256'].startswith(stored.stem)


def test_analysis_never_receives_coordinates_from_the_web_client():
    """The browser re-encodes photos through a canvas before upload and sends only ?city=<id>."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[2] / 'frontend/src/demo'
    api_js = (root / 'api.js').read_text(encoding='utf-8')
    classify = (root / 'ClassifyPage.jsx').read_text(encoding='utf-8')
    assert "canvas.toBlob(resolve, 'image/jpeg'" in api_js
    for text in (classify, (root / 'DemoApp.jsx').read_text(encoding='utf-8')):
        assert 'latitude=' not in text and 'lat=' not in text and 'coords' not in text.replace('position.coords', '')


def test_city_change_reruns_only_the_rule_layer(api_client, monkeypatch):  # noqa: F811
    """A city change must not call YOLO, Grounding DINO or the battery branch again (only bins change)."""
    from backend.app import analysis_cache, battery_screen, open_vocab, yolo_detector
    from backend.tests.test_decision_engine import det, fake_detection_response
    calls = {'yolo': 0, 'open_vocab': 0, 'battery': 0}

    def yolo_detect(image, quality):
        calls['yolo'] += 1
        return fake_detection_response([det('can', .9, [10, 10, 120, 120]), det('bottle_jar', .9, [150, 10, 260, 200])], image)

    def ov_detect(image, boxes):
        calls['open_vocab'] += 1
        return {'status': 'completed', 'objects': [{'concept': 'bedding', 'phrase': 'mattress', 'label': 'mattress', 'score': .4,
                                                     'box': [300, 20, 500, 300]}], 'ms': 1.0}

    def battery_caps():
        calls['battery'] += 1
        return {'runtime_ready': False, 'readiness_reason': 'fixture'}
    monkeypatch.setattr(yolo_detector, 'detect', yolo_detect)
    monkeypatch.setattr(open_vocab, 'detect', ov_detect)
    monkeypatch.setattr(battery_screen, 'capabilities', battery_caps)
    analysis_cache.clear()
    first = api_client.post('/api/decision/analyze?city=danang', files={'file': ('x.jpg', sharp_jpeg(), 'image/jpeg')}).json()
    seen = dict(calls)
    assert seen['yolo'] == 1 and seen['open_vocab'] == 1 and first['city']['id'] == 'danang'
    aid = first['analysis_id']
    by_city = {}
    for city in ('nagasaki', 'yokkaichi', 'danang', 'nagasaki'):
        body = api_client.post(f'/api/decision/analyses/{aid}/city?city={city}').json()
        assert body['city']['id'] == city and body['analysis_id'] == aid
        assert [o['detection']['bounding_box'] for o in body['objects']] == [o['detection']['bounding_box'] for o in first['objects']]
        by_city[city] = [o['decision'].get('bin') for o in body['objects']]
    assert calls == seen                                                   # no model ran for any city change
    assert by_city['nagasaki'] != by_city['danang']                        # ... yet the bins follow the city
    resolved = api_client.post('/api/decision/resolve', json={'group': 'open:bedding', 'city': 'nagasaki', 'answer': 'yes'}).json()
    assert resolved['bin']['id'] == 'oversized'
    assert api_client.post(f'/api/decision/analyses/{aid}/city?city=atlantis').status_code == 400
    assert api_client.post('/api/decision/analyses/not-a-real-id/city?city=nagasaki').status_code == 410
    analysis_cache.clear()
    gone = api_client.post(f'/api/decision/analyses/{aid}/city?city=nagasaki')
    assert gone.status_code == 410 and 'Chọn lại ảnh' in gone.json()['detail'] and calls == seen
