"""Reports routed to a city's cleanup unit: the city id is kept only when it is a known city."""
from backend.tests.test_api_contract import api_client, image_bytes  # noqa: F401  (fixture)


def report(client, **extra):
    data = {'latitude': '16.06', 'longitude': '108.22', 'description': 'rác ở chân cầu', **extra}
    r = client.post('/api/litter-reports', data=data, files={'file': ('a.jpg', image_bytes(), 'image/jpeg')})
    assert r.status_code == 200, r.text
    return r.json()['report_id']


def stored(client, rid):
    return next(r for r in client.get('/api/litter-reports?source_type=citizen&limit=300').json() if r['id'] == rid)


def test_units_list_every_city_with_a_source_status(api_client):
    units = api_client.get('/api/litter-reports/units').json()['cities']
    assert {'danang', 'nagasaki', 'yokkaichi'} <= set(units)
    assert all(u['verification_status'] in ('needs_confirmation', 'channel_not_found') for u in units.values())


def test_report_keeps_known_city_and_drops_unknown(api_client):
    assert stored(api_client, report(api_client, city_id='danang'))['city_id'] == 'danang'
    assert stored(api_client, report(api_client, city_id='atlantis'))['city_id'] is None
    assert stored(api_client, report(api_client))['city_id'] is None


def test_report_photo_is_a_reencoded_thumbnail(api_client):
    r = stored(api_client, report(api_client, city_id='danang', detected_groups='bottle,not_a_group'))
    assert r['image_base64'].startswith('data:image/jpeg;base64,')   # PIL re-save: no EXIF/GPS from the original
    assert r['detected_waste_classes'] == ['bottle']


def test_litter_report_rejects_out_of_range_input(api_client):
    for bad in ({'latitude': '91', 'longitude': '108'}, {'latitude': '16', 'longitude': '108', 'severity': 'huge'},
                {'latitude': '16', 'longitude': '108', 'address': 'x' * 301}):
        assert api_client.post("/api/litter-reports", data=bad).status_code == 422
