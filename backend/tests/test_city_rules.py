"""City rules (configs/cities): the conflict table of the sorting brief (section 3) is mandatory to test.
Synthetic detections only; no model weights."""
import pytest

from backend.app import battery_screen, city_rules as cr, decision_engine as de, pairing, yolo_detector as yolo
from backend.tests.test_api_contract import api_client  # noqa: F401  (fixture)
from backend.tests.test_decision_engine import BOX, det, fake_detection_response, sharp_jpeg


def bin_of(city, item):
    d = cr.item_decision(cr.city(city), item, None, None)
    if d.parts:
        return {p['name_vi']: p['bin']['id'] for p in d.parts}
    return d.bin['id'] if d.bin else 'unknown'


# (thing, Nagasaki item -> bin, Yokkaichi item -> bin): section 3 of the brief, row by row
CONFLICTS = [
    ('hộp mì ly', ('cup_noodle', 'plastic_packaging'), ('cup_noodle', 'burnable')),
    ('túi nilon', ('plastic_bag', 'plastic_packaging'), ('plastic_bag', 'burnable')),
    ('chai dầu gội', ('shampoo_bottle', 'plastic_packaging'), ('shampoo_bottle', 'burnable')),
    ('nắp + nhãn PET', ('plastic_cap', 'plastic_packaging'), ('plastic_cap_label', 'burnable')),
    ('ủng cao su', ('rubber_boots', 'non_burnable'), ('rubber_boots', 'burnable')),
    ('xô nhựa', ('plastic_bucket', 'non_burnable'), ('plastic_bucket', 'burnable')),
    ('băng video, CD', ('video_cd', 'unknown'), ('video_cd', 'burnable')),          # A is [?] in the brief
    ('đồ gốm', ('ceramics', 'non_burnable'), ('ceramics', 'crushable')),
    ('ly thủy tinh vỡ', ('broken_glass', 'non_burnable'), ('broken_glass', 'crushable')),
    ('đồ điện nhỏ', ('small_appliance', 'non_burnable'), ('small_appliance', 'recyclable_small_appliance')),
    ('máy tính cá nhân', ('personal_computer', 'not_collected'), ('phone_computer', 'recyclable_small_appliance')),
    ('nồi, chảo kim loại', ('metal_cookware', 'recyclable'), ('knives_pots', 'recyclable_metal')),
    ('bình xịt', ('spray_can', 'non_burnable'), ('spray_can', 'spray_lighter')),
    ('pin lithium-ion', ('lithium_battery', 'unknown'), ('lithium_battery', 'battery')),
    ('lò sưởi dầu', ('kerosene_heater', 'oversized'), ('kerosene_heater', 'recyclable_metal')),
    ('xe đạp', ('bicycle', 'oversized'), ('bicycle', 'recyclable_metal')),
    ('chăn nệm', ('futon', 'oversized'), ('futon', 'crushable')),
]


@pytest.mark.parametrize('thing,nagasaki,yokkaichi', CONFLICTS, ids=[c[0] for c in CONFLICTS])
def test_conflict_table_between_cities(thing, nagasaki, yokkaichi):
    assert bin_of('nagasaki', nagasaki[0]) == nagasaki[1]
    assert bin_of('yokkaichi', yokkaichi[0]) == yokkaichi[1]


def test_pet_bottle_is_split_into_parts_per_city():
    assert bin_of('nagasaki', 'pet_bottle') == {'Thân chai': 'recyclable', 'Nắp và nhãn': 'plastic_packaging'}
    assert bin_of('yokkaichi', 'pet_bottle') == {'Thân chai': 'pet_bottle', 'Nắp và nhãn': 'burnable'}


def test_unknown_items_return_review_with_reason_never_a_bin():
    d = cr.item_decision(cr.city('yokkaichi'), 'hair_dryer', None, None)
    assert d.state == 'REVIEW' and d.bin is None and not d.parts and '[?]' in d.message_vi
    d = cr.item_decision(cr.city('yokkaichi'), 'branches', None, None)   # bin known, size limit unreadable
    assert d.bin['id'] == 'burnable' and d.item['detail_unverified']
    assert cr.summary('yokkaichi')['city_name_status'] == 'inferred'


def test_every_city_covers_every_detector_group_and_rejects_unknown_city():
    for cid in ('nagasaki', 'yokkaichi'):
        assert set(cr.city(cid)['groups']) == set(de.engine()['groups'])
    with pytest.raises(ValueError):
        cr.city('../secrets')
    assert [c['id'] for c in cr.cities()][:1] == ['danang']


def vn(group, conf=.9, **kw):
    return de.decide(group, conf, BOX, **kw)


def test_detector_groups_map_to_city_questions_and_bins():
    d = cr.decide_city('nagasaki', vn('bottle'))
    assert d.state == 'CONFIRM' and d.questions[0].id == 'kind' and 'pet_bottle' in [o['value'] for o in d.questions[0].options]
    assert cr.decide_city('yokkaichi', vn('bag_film')).bin['id'] == 'burnable'        # no question needed there
    assert cr.decide_city('nagasaki', vn('bag_film')).state == 'CONFIRM'              # clean or dirty matters there
    assert cr.decide_city('nagasaki', vn('cigarette')).state == 'REVIEW'              # not on the sheet: not guessed
    assert cr.decide_city('yokkaichi', vn('other_litter')).state == 'REVIEW'
    low = cr.decide_city('yokkaichi', vn('can', conf=.2))                              # city-neutral gates are kept
    assert low.state == 'REVIEW' and 'low_confidence' in low.reasons and low.bin is None


def test_battery_and_medical_stay_hazard_per_city():
    b = cr.decide_city('nagasaki', vn('can', battery_suspected=True))
    assert b.state == 'HAZARD' and b.group == 'battery' and b.questions
    assert cr.resolve_city('nagasaki', 'battery', 'dry_battery_cyl').bin['id'] == 'dry_battery'
    lith = cr.resolve_city('nagasaki', 'battery', 'lithium_battery')
    assert lith.state == 'HAZARD' and lith.bin is None                                  # unknown, still hazardous
    assert cr.resolve_city('yokkaichi', 'battery', 'lithium_battery').bin['id'] == 'battery'
    m = cr.decide_city('yokkaichi', vn('medical'))
    assert m.state == 'HAZARD' and m.questions
    assert cr.resolve_city('yokkaichi', 'medical', 'mask_tissue').bin['id'] == 'burnable'
    assert cr.resolve_city('yokkaichi', 'medical', 'syringe').bin['id'] == 'not_collected'
    assert cr.resolve_city('yokkaichi', 'medical', 'glove').state == 'HAZARD'           # gloves not on the sheet
    with pytest.raises(ValueError):
        cr.resolve_city('yokkaichi', 'medical', 'futon')                                 # answer not offered


def test_lookup_by_name_is_accent_insensitive():
    names = [d['item']['name_vi'] for d in cr.lookup('nagasaki', 'nem')]
    assert names and names[0].startswith('Chăn, nệm')
    assert cr.lookup('yokkaichi', 'x') == []


def test_analyze_and_resolve_routes_with_city(api_client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(yolo, 'detect', lambda image, q: fake_detection_response([det('cup', .8, [130, 10, 300, 200]),
                                                                                  det('can', .9, [10, 10, 120, 120])], image))
    monkeypatch.setattr(battery_screen, 'capabilities', lambda: {'runtime_ready': False, 'readiness_reason': 'fixture'})
    files = {'file': ('x.jpg', sharp_jpeg(), 'image/jpeg')}
    vn_body = api_client.post('/api/decision/analyze', files=files).json()
    assert vn_body['city']['id'] == 'danang' and vn_body['objects'][1]['decision']['bin']['id'] == 'recyclable'
    jp = api_client.post('/api/decision/analyze?city=yokkaichi', files={'file': ('x.jpg', sharp_jpeg(), 'image/jpeg')}).json()
    assert jp['city']['id'] == 'yokkaichi' and [o['decision']['state'] for o in jp['objects']] == ['CONFIRM', 'CONFIRM']
    assert any('suy luận' in x for x in jp['limitations'])
    done = api_client.post('/api/decision/resolve', json={'group': 'cup', 'city': 'yokkaichi', 'answer': 'cup_noodle'}).json()
    assert done['bin']['id'] == 'burnable' and done['city'] == 'yokkaichi'
    assert api_client.post('/api/decision/analyze?city=atlantis', files={'file': ('x.jpg', sharp_jpeg(), 'image/jpeg')}).status_code == 400
    look = api_client.get('/api/decision/lookup', params={'city': 'nagasaki', 'q': 'bình xịt'}).json()
    assert look['items'][0]['bin']['id'] == 'non_burnable'
    assert api_client.get('/api/decision/cities').json()['default'] == 'danang'


def test_pair_session_uses_its_city(api_client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(pairing, '_SESSIONS', {})
    monkeypatch.setattr(yolo, 'detect', lambda image, q: fake_detection_response([det('bag_film_wrapper', .9, [10, 10, 120, 120])], image))
    monkeypatch.setattr(battery_screen, 'capabilities', lambda: {'runtime_ready': False, 'readiness_reason': 'fixture'})
    sid = api_client.post('/api/pair/sessions?city=nagasaki').json()['session_id']
    entry = api_client.post(f'/api/pair/sessions/{sid}/analyze', files={'file': ('x.jpg', sharp_jpeg(), 'image/jpeg')}).json()
    assert entry['result']['city']['id'] == 'nagasaki' and entry['result']['objects'][0]['decision']['state'] == 'CONFIRM'
    done = api_client.post(f'/api/pair/sessions/{sid}/results/1/objects/0/resolve', json={'group': 'bag_film', 'answer': 'plastic_bag'}).json()
    assert done['result']['objects'][0]['decision']['bin']['id'] == 'plastic_packaging'
