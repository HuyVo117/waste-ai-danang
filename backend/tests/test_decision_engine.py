"""Decision Engine v1: offline units with synthetic detections; no model weights involved."""
import io
import json
import random

import pytest
from PIL import Image

from backend.app import battery_screen, decision_engine as de, decision_routes, yolo_detector as yolo
from backend.tests.test_api_contract import api_client  # noqa: F401  (fixture)

BOX = [10, 10, 200, 200]


def test_every_current_detector_class_maps_to_a_v2_group():
    manifest = json.loads(yolo.MANIFEST_PATH.read_text(encoding='utf-8'))
    groups = de.engine()['groups']
    for row in manifest['class_mapping']:
        assert de.adapt_group(row['class_name']) in groups
    assert de.adapt_group('bottle_jar') == 'bottle' and de.adapt_group('bag_film_wrapper') == 'bag_film'
    assert de.info()['detector_adapters']['object_groups_v1']['missing_v2_groups'] == ['medical', 'styrofoam']


@pytest.mark.parametrize('group,state,material,bin_id', [
    ('can', 'ACCEPT', 'metal', 'recyclable'),
    ('bottle', 'ACCEPT', 'plastic', 'recyclable'),
    ('cigarette', 'ACCEPT', 'residual', 'other'),
    ('styrofoam', 'ACCEPT', 'residual', 'other'),
    ('cap_lid', 'ACCEPT', 'plastic', 'recyclable'),
])
def test_accept_uses_mapping_table(group, state, material, bin_id):
    d = de.decide(group, .9, BOX)
    assert (d.state, d.material, d.bin['id']) == (state, material, bin_id)
    assert d.bin['law_group'] == (1 if bin_id == 'recyclable' else 3) and d.thresholds_provisional
    assert d.journey_vi and d.instruction_vi


def test_confirm_questions():
    cup = de.decide('cup', .9, BOX)
    assert cup.state == 'CONFIRM' and [q.id for q in cup.questions] == ['material', 'food_residue']
    assert [o['value'] for o in cup.questions[0].options] == ['paper', 'plastic', 'glass']
    for g in ('paper', 'carton', 'bag_film'):
        d = de.decide(g, .9, BOX)
        assert d.state == 'CONFIRM' and [q.id for q in d.questions] == ['food_residue'] and d.bin is None


@pytest.mark.parametrize('kwargs,reason', [
    ({'group_name': 'can', 'confidence': .3, 'box': BOX}, 'low_confidence'),
    ({'group_name': 'can', 'confidence': .9, 'box': [0, 0, 20, 300]}, 'too_small'),
    ({'group_name': 'can', 'confidence': .9, 'box': BOX, 'image_quality_ok': False}, 'image_quality'),
    ({'group_name': 'other_litter', 'confidence': .99, 'box': BOX}, 'other_litter_group'),
    ({'group_name': None, 'confidence': .99, 'box': BOX}, 'unknown_group'),
])
def test_review_never_gives_a_bin(kwargs, reason):
    d = de.decide(**kwargs)
    assert d.state == 'REVIEW' and reason in d.reasons and d.bin is None


def test_hazards_override_everything():
    d = de.decide('can', .99, BOX, battery_suspected=True)
    assert d.state == 'HAZARD' and d.bin['id'] == 'hazardous' and 'battery_branch_positive' in d.reasons
    assert 'thu gom riêng' in d.journey_vi
    # battery override even for low confidence / tiny / other_litter
    assert de.decide('other_litter', .1, [0, 0, 5, 5], False, True).state == 'HAZARD'
    assert de.decide('medical', .8, BOX).state == 'HAZARD'
    low = de.decide('medical', .2, BOX)
    assert low.state == 'REVIEW' and low.bin is None and 'medical_low_confidence' in low.reasons
    assert all(de.decide('medical', c, BOX).state != 'ACCEPT' for c in (0.01, .5, .99))


def test_resolve_answers():
    r = de.resolve(de.ResolveRequest(group='cup', material='paper', food_residue='no'))
    assert (r.state, r.material, r.bin['id']) == ('ACCEPT', 'paper', 'recyclable')
    r = de.resolve(de.ResolveRequest(group='cup', material='paper', food_residue='yes'))
    assert (r.material, r.bin['id']) == ('residual', 'other') and 'food_residue_yes' in r.reasons
    r = de.resolve(de.ResolveRequest(group='bag_film', food_residue='unknown'))
    assert r.material == 'residual'  # unsure is treated conservatively
    r = de.resolve(de.ResolveRequest(group='cup', material='glass', food_residue='yes'))
    assert r.material == 'glass'  # glass stays glass; rinse
    r = de.resolve(de.ResolveRequest(group='bottle', material='glass'))
    assert (r.material, r.bin['id']) == ('glass', 'recyclable')


@pytest.mark.parametrize('request_kwargs,match', [
    ({'group': 'medical'}, 'nguy hại'),
    ({'group': 'other_litter'}, 'người kiểm tra'),
    ({'group': 'cup', 'food_residue': 'no'}, 'chọn vật liệu'),
    ({'group': 'cup', 'material': 'metal', 'food_residue': 'no'}, 'một trong'),
    ({'group': 'paper'}, 'dính thức ăn'),
    ({'group': 'nope'}, 'không hợp lệ'),
])
def test_resolve_rejects_invalid(request_kwargs, match):
    with pytest.raises(ValueError, match=match):
        de.resolve(de.ResolveRequest(**request_kwargs))


def test_resolve_route(api_client):  # noqa: F811
    ok = api_client.post('/api/decision/resolve', json={'group': 'carton', 'food_residue': 'no'})
    assert ok.status_code == 200 and ok.json()['bin']['id'] == 'recyclable'
    assert api_client.post('/api/decision/resolve', json={'group': 'medical'}).status_code == 400
    assert api_client.get('/api/decision/info').json()['thresholds']['status'] == 'provisional_not_tuned_on_val_dev'


def sharp_jpeg(size=(320, 240)):
    rng = random.Random(0)
    stream = io.BytesIO()
    Image.frombytes('RGB', size, rng.randbytes(size[0] * size[1] * 3)).save(stream, format='JPEG', quality=95)
    return stream.getvalue()


def fake_detection_response(detections, image):
    manifest = json.loads(yolo.MANIFEST_PATH.read_text(encoding='utf-8'))
    model = yolo.ModelInformation(model_id='fixture', architecture='YOLO26n', model_version='fixture@0', checkpoint_sha256='0' * 64,
                                  training_ultralytics_version='x', runtime_ultralytics_version='x', input_size=640,
                                  class_mapping=manifest['class_mapping'])
    return yolo.DetectionResponse(detection_status='detections_found' if detections else 'no_detections_above_threshold',
                                  detections=detections, total_objects=len(detections), model=model, image_width=image.width,
                                  image_height=image.height, confidence_threshold=.25, uncertainty_threshold=.5,
                                  processing_time_ms=1.0, quality_assessment={})


def det(name, conf, box):
    manifest = json.loads(yolo.MANIFEST_PATH.read_text(encoding='utf-8'))
    row = next(r for r in manifest['class_mapping'] if r['class_name'] == name)
    return yolo.Detection(**row, confidence=conf, bounding_box=box, is_uncertain=conf < .5)


def test_analyze_route_combines_detector_battery_and_rules(api_client, monkeypatch):  # noqa: F811
    detections = [det('can', .9, [10, 10, 120, 120]), det('cup', .8, [130, 10, 300, 200]),
                  det('other_litter', .7, [20, 130, 110, 230])]
    monkeypatch.setattr(yolo, 'detect', lambda image, q: fake_detection_response(detections, image))
    monkeypatch.setattr(battery_screen, 'capabilities', lambda: {'runtime_ready': True, 'readiness_reason': 'fixture'})
    calls = []

    def screen(image, quality):  # the 'can' crop (110x110 + padding) looks like a battery in this fixture
        calls.append(image.size)
        positive = image.size[0] < 140 and image.size[1] < 140 and len(calls) == 2
        return {'battery_suspected': positive, 'battery_score': .97 if positive else .01, 'threshold': .95}
    monkeypatch.setattr(battery_screen, 'screen_image', screen)
    body = api_client.post('/api/decision/analyze', files={'file': ('x.jpg', sharp_jpeg(), 'image/jpeg')}).json()
    states = [o['decision']['state'] for o in body['objects']]
    assert states == ['HAZARD', 'CONFIRM', 'REVIEW'] and body['state_counts'] == {'ACCEPT': 0, 'CONFIRM': 1, 'REVIEW': 1, 'HAZARD': 1}
    assert body['battery_branch']['status'] == 'completed' and body['battery_branch']['screened_objects'] == 3
    assert body['objects'][0]['knowledge_base']['material_id'] == 'battery' and body['confirmed_safe'] is False
    assert any('medical' in x for x in body['limitations'])


def test_analyze_without_battery_model_says_so(api_client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(yolo, 'detect', lambda image, q: fake_detection_response([det('can', .9, [10, 10, 120, 120])], image))
    monkeypatch.setattr(battery_screen, 'capabilities', lambda: {'runtime_ready': False, 'readiness_reason': 'missing'})
    body = api_client.post('/api/decision/analyze', files={'file': ('x.jpg', sharp_jpeg(), 'image/jpeg')}).json()
    assert body['battery_branch']['status'] == 'unavailable' and 'không kết luận' in body['battery_branch']['note']
    assert body['objects'][0]['decision']['state'] == 'ACCEPT' and body['image_hazard'] is False


def test_analyze_no_detections_never_claims_clean(api_client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(yolo, 'detect', lambda image, q: fake_detection_response([], image))
    monkeypatch.setattr(battery_screen, 'capabilities', lambda: {'runtime_ready': False, 'readiness_reason': 'missing'})
    body = api_client.post('/api/decision/analyze', files={'file': ('x.jpg', sharp_jpeg(), 'image/jpeg')}).json()
    assert body['objects'] == [] and any('không kết luận' in n for n in body['notes'])


def test_crop_clamps_to_image():
    image = Image.new('RGB', (100, 80))
    assert decision_routes._crop(image, [90, 70, 100, 80], .5).size == (15, 15)


def test_unlocalized_image_battery_blocks_ordinary_bins():
    ds = [de.decide('carton', .9, BOX), de.decide('can', .9, BOX), de.decide('other_litter', .9, BOX)]
    out = de.apply_image_battery(ds, True)
    assert [d.state for d in out] == ['REVIEW', 'REVIEW', 'REVIEW'] and all(d.bin is None and not d.questions for d in out)
    assert 'battery_suspected_in_image_unlocalized' in out[0].reasons
    assert de.apply_image_battery(ds, False) == ds
    # photos often hold several batteries: even with one localized, no other object gets an ordinary bin
    localized = [de.decide('can', .9, BOX, battery_suspected=True), de.decide('can', .9, BOX)]
    out = de.apply_image_battery(localized, True)
    assert [d.state for d in out] == ['HAZARD', 'REVIEW'] and 'battery_suspected_in_image' in out[1].reasons


def test_analyze_image_battery_without_localized_crop(api_client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(yolo, 'detect', lambda image, q: fake_detection_response([det('carton', .9, [10, 10, 120, 120])], image))
    monkeypatch.setattr(battery_screen, 'capabilities', lambda: {'runtime_ready': True, 'readiness_reason': 'fixture'})
    monkeypatch.setattr(battery_screen, 'screen_image', lambda image, q: {
        'battery_suspected': image.size == (320, 240), 'battery_score': .99 if image.size == (320, 240) else .01, 'threshold': .95})
    body = api_client.post('/api/decision/analyze', files={'file': ('x.jpg', sharp_jpeg(), 'image/jpeg')}).json()
    assert body['image_hazard'] is True and body['objects'][0]['decision']['state'] == 'REVIEW'
    assert body['objects'][0]['decision']['bin'] is None and body['objects'][0]['knowledge_base'] is None
