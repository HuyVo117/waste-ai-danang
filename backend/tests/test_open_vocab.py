"""Open-vocabulary branch (ADR D9): selection rules and the confirm-first flow. The model itself is stubbed."""
import pytest

from backend.app import battery_screen, city_rules as cr, open_vocab as ov, yolo_detector as yolo
from backend.tests.test_api_contract import api_client  # noqa: F401  (fixture)
from backend.tests.test_decision_engine import det, fake_detection_response, sharp_jpeg


def test_select_maps_labels_deduplicates_and_skips_what_yolo_has():
    raw = [('bicycle', .51, [7, 168, 131, 295]), ('bicycle', .30, [7, 129, 133, 295]),     # duplicate -> NMS
           ('furniture cabinet shelf', .36, [486, 58, 545, 139]),                         # merged label -> furniture
           ('bucket', .4, [12, 12, 118, 118]),                                            # same place as a YOLO box
           ('basket', .9, [200, 200, 260, 260]),                                          # not a configured phrase
           ('futon', .5, [0, 0, 600, 400])]                                               # whole image -> dropped
    kept = ov.select(raw, 600, 400, yolo_boxes=[[10, 10, 120, 120]])
    assert [(k['concept'], round(k['score'], 2)) for k in kept] == [('bicycle', .51), ('furniture', .36)]
    assert ov.concept_of('washing machine')[0] == 'big_appliance' and ov.concept_of('electric fan')[0] == 'small_appliance'
    assert ov.concept_of('bowl cooking pot pan electric kettle')[0] == 'ceramics'   # first phrase, not the longest


def test_every_concept_maps_to_existing_city_items():
    for concept, c in ov.config()['concepts'].items():
        for city_id, item in c['cities'].items():
            assert item is None or item in cr.city(city_id)['items'], (concept, city_id, item)


def test_confirm_first_then_city_bin():
    d = cr.open_decision('nagasaki', 'bedding', .29)
    assert d.state == 'CONFIRM' and d.bin is None and [o['value'] for o in d.questions[0].options] == ['yes', 'no']
    assert cr.resolve_open('nagasaki', 'bedding', 'yes').bin['id'] == 'oversized'
    assert cr.resolve_open('yokkaichi', 'bedding', 'yes').bin['id'] == 'crushable'
    assert cr.resolve_open('yokkaichi', 'furniture', 'yes').state == 'REVIEW'            # unknown on that sheet
    assert cr.resolve_open('nagasaki', 'umbrella', 'yes').state == 'REVIEW'             # no entry on that sheet
    assert cr.resolve_open('danang', 'spray_can', 'yes').state == 'HAZARD'
    assert cr.resolve_open('danang', 'bicycle', 'yes').state == 'REVIEW' and 'cồng kềnh' in cr.resolve_open('danang', 'bicycle', 'yes').message_vi
    assert cr.resolve_open('nagasaki', 'bicycle', 'no').state == 'REVIEW'
    with pytest.raises(ValueError):
        cr.resolve_open('nagasaki', 'bicycle', 'maybe')


def stub(monkeypatch, objects, status='completed'):
    monkeypatch.setattr(ov, 'detect', lambda image, boxes: {'status': status, 'objects': objects, 'ms': 1.0})
    monkeypatch.setattr(battery_screen, 'capabilities', lambda: {'runtime_ready': False, 'readiness_reason': 'fixture'})


def test_analyze_adds_suggestions_and_resolves_per_city(api_client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(yolo, 'detect', lambda image, q: fake_detection_response([det('can', .9, [10, 10, 120, 120])], image))
    stub(monkeypatch, [{'concept': 'bicycle', 'phrase': 'bicycle', 'label': 'bicycle', 'score': .51, 'box': [150, 20, 300, 200]}])
    body = api_client.post('/api/decision/analyze?city=nagasaki', files={'file': ('x.jpg', sharp_jpeg(), 'image/jpeg')}).json()
    bike = body['objects'][1]
    assert bike['detection']['source'] == 'open_vocab' and bike['decision']['group'] == 'open:bicycle'
    assert bike['decision']['state'] == 'CONFIRM' and body['open_vocab']['objects'] == 1
    assert any('nét đứt' in x for x in body['limitations'])
    done = api_client.post('/api/decision/resolve', json={'group': 'open:bicycle', 'city': 'nagasaki', 'answer': 'yes'}).json()
    assert done['bin']['id'] == 'oversized'
    vn = api_client.post('/api/decision/resolve', json={'group': 'open:bicycle', 'answer': 'yes'}).json()
    assert vn['state'] == 'REVIEW' and vn['city'] == 'danang'


def test_branch_failure_never_invents_objects(api_client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(yolo, 'detect', lambda image, q: fake_detection_response([], image))
    stub(monkeypatch, [], status='failed')
    body = api_client.post('/api/decision/analyze', files={'file': ('x.jpg', sharp_jpeg(), 'image/jpeg')}).json()
    assert body['objects'] == [] and body['open_vocab']['status'] == 'failed'


def test_disabled_by_environment():
    assert ov.detect(None, []) == {'status': 'disabled', 'objects': []}
    assert ov.capabilities()['status'] == 'disabled'


def test_demo_defaults_keep_prompt_and_labeling():
    cfg = ov.config()
    assert cfg['labeling'] == 'merged' and cfg['use_negative_prompt'] is False and cfg['class_box'] == {}
    assert ov.prompt() == cfg['prompt'] and not any(d in cfg['prompt'] for d in cfg['negative_phrases'])
    assert ov.prompt(True).endswith('wooden lattice. stone pillar. floor tile. wall. fence.')


def test_decoys_class_thresholds_and_argmax_labeling():
    row = lambda label, s, box, **ps: {'label': label, 'score': s, 'box': box, 'phrase_scores': ps or {label: s}}  # noqa: E731
    raw = [row('fluorescent tube stone pillar', .52, [10, 10, 60, 300], **{'fluorescent tube': .23, 'stone pillar': .52}),
           row('fluorescent tube', .31, [12, 10, 60, 300]),                  # same pillar, weaker: hidden by the decoy
           row('wooden lattice', .70, [100, 0, 400, 200]),
           row('bicycle', .45, [400, 200, 560, 380]),
           row('table', .30, [200, 250, 300, 380]),
           row('cushion', .26, [320, 300, 380, 390], cushion=.19)]          # best phrase below the text threshold
    merged = ov.select(raw, 600, 400, [], 'merged')
    assert [o['concept'] for o in merged] == ['fluorescent', 'bicycle', 'furniture', 'bedding']   # first phrase wins
    argmax = ov.select(raw, 600, 400, [], 'argmax')
    assert [o['concept'] for o in argmax] == ['bicycle', 'furniture']          # decoys removed, never shown
    strict = ov.select(raw, 600, 400, [], 'argmax', {'bicycle': .5, 'furniture': .25})
    assert [o['concept'] for o in strict] == ['furniture']                      # per-class threshold after NMS


def test_negative_phrase_may_not_collide_with_a_concept(tmp_path, monkeypatch):
    bad = tmp_path / 'ov.yaml'
    bad.write_text(ov.CONFIG_PATH.read_text(encoding='utf-8').replace('[wooden lattice,', '[side table,'), encoding='utf-8')
    monkeypatch.setattr(ov, 'CONFIG_PATH', bad)
    ov._config.cache_clear()
    try:
        with pytest.raises(ValueError, match='collides'):
            ov.config()
    finally:
        monkeypatch.undo(); ov._config.cache_clear()


def test_presenter_can_switch_the_branch_off_per_photo(api_client, monkeypatch):  # noqa: F811
    """open_vocab=0 skips Grounding DINO (direct, paired phone, demo image); the default keeps it on."""
    from backend.app import demo_routes
    calls = []
    monkeypatch.setattr(yolo, 'detect', lambda image, q: fake_detection_response([det('can', .9, [10, 10, 120, 120])], image))
    monkeypatch.setattr(ov, 'detect', lambda image, boxes: calls.append(1) or {'status': 'completed', 'objects': [
        {'concept': 'furniture', 'phrase': 'table', 'label': 'table', 'score': .6, 'box': [150, 20, 300, 200]}], 'ms': 1.0})
    monkeypatch.setattr(battery_screen, 'capabilities', lambda: {'runtime_ready': False, 'readiness_reason': 'fixture'})
    photo = {'file': ('x.jpg', sharp_jpeg(), 'image/jpeg')}
    on = api_client.post('/api/decision/analyze', files=photo).json()
    assert len(calls) == 1 and on['open_vocab']['objects'] == 1 and len(on['objects']) == 2
    off = api_client.post('/api/decision/analyze?open_vocab=0', files={'file': ('x.jpg', sharp_jpeg(), 'image/jpeg')}).json()
    assert len(calls) == 1 and off['open_vocab'] == {'status': 'off_by_user', 'objects': 0} and len(off['objects']) == 1
    assert not any('nét đứt' in x for x in off['limitations'])
    sid = api_client.post('/api/pair/sessions?city=nagasaki').json()['session_id']
    paired = api_client.post(f'/api/pair/sessions/{sid}/analyze?source=phone&open_vocab=0', files={'file': ('x.jpg', sharp_jpeg(), 'image/jpeg')})
    assert paired.status_code == 200 and len(calls) == 1
    demo_id = demo_routes.demo_manifest()['items'][0]['id']
    api_client.post(f'/api/demo/set/{demo_id}/analyze?open_vocab=false')
    assert len(calls) == 1
    api_client.post(f'/api/pair/sessions/{sid}/demo/{demo_id}?open_vocab=0')
    assert len(calls) == 1
    api_client.post(f'/api/demo/set/{demo_id}/analyze')
    assert len(calls) == 2
