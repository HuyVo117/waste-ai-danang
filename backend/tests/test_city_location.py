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
