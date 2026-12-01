"""Suggested-view post-processing (Task 03D rules, taxonomy v2). Synthetic proposals only."""
from copy import deepcopy

import pytest
import yaml

from scripts.teacher_student.common import TAXONOMY_V2, read_json
from scripts.teacher_student.postprocess import compare_bundle, map_phrase, suggest, suggest_record
from scripts.teacher_student.review import validate_draft_v2

NAMES = [g['name'] for g in sorted(yaml.safe_load(TAXONOMY_V2.read_text(encoding='utf-8'))['groups'], key=lambda g: g['id'])]
ID = {n: i for i, n in enumerate(NAMES)}


def p(pid, cls, box, score=.5, raw=None):
    return {'proposal_id': pid, 'class_id': cls, 'class_name': NAMES[cls] if cls is not None else None,
            'raw_label': raw or (NAMES[cls] if cls is not None else 'x'), 'box': list(box), 'confidence': score,
            'confidence_kind': 'detector_score'}


@pytest.mark.parametrize('raw, expected, rule', [
    ('bottle', 'bottle', 'exact'),
    ('bottle jar', 'bottle', 'alias_same_group'),
    ('face mask glove', 'medical', 'alias_same_group'),
    ('cup bottle cap', None, 'cross_group_phrase'),
    ('##per', None, 'fragment'),
    ('bottleper', None, 'unmatched_token'),
    ('medicine', None, 'unmatched_token'),
    ('', None, 'fragment'),
])
def test_alias_maps_only_whole_same_group_phrases(raw, expected, rule):
    cls, got = map_phrase(raw, NAMES)
    assert (NAMES[cls] if cls is not None else None) == expected and got == rule


def test_duplicate_hiding_is_class_aware_keeper_direct_and_recoverable():
    props = [p('a', ID['can'], (0, 0, 100, 100), .9), p('b', ID['can'], (2, 2, 101, 101), .8),
             p('c', ID['cup'], (1, 1, 100, 100), .95),                      # other class: never merged
             p('d', None, (0, 0, 100, 100), .99, raw='wrap')]               # unknown: never merged
    r = suggest(deepcopy(props), 640, 480, NAMES)
    by = {s['proposal_id']: s for s in r['suggestions']}
    assert by['b']['visible'] is False and by['b']['hidden_reason'] == 'suspected_duplicate'
    assert by['a']['visible'] and by['c']['visible'] and by['d']['visible']
    assert r['groups'] == [{'group_id': 'dup-1', 'keeper': 'a', 'hidden': ['b'], 'class_name': 'can'}]
    assert [s['box'] for s in r['suggestions']] == [q['box'] for q in props]          # no fusion
    assert [s['confidence'] for s in r['suggestions']] == [q['confidence'] for q in props]  # no score change
    assert 'cross_class_overlap' in by['a']['tags'] and 'cross_class_overlap' in by['c']['tags']


def test_no_chain_merging_when_a_and_c_do_not_match():
    # a~b and b~c pass, a~c fails -> only b hidden (direct match to keeper a); c stays.
    props = [p('a', ID['can'], (0, 0, 100, 100), .9), p('b', ID['can'], (4, 0, 104, 100), .8),
             p('c', ID['can'], (8, 0, 108, 100), .7)]
    s = {'nms_center_offset': .05}
    r = suggest(props, 640, 480, NAMES, overrides=s)
    by = {x['proposal_id']: x['visible'] for x in r['suggestions']}
    assert by == {'a': True, 'b': False, 'c': True}


@pytest.mark.parametrize('box_b', [(0, 0, 100, 60), (30, 0, 130, 100)])  # area ratio / IoU fail
def test_duplicate_requires_area_ratio_and_overlap(box_b):
    r = suggest([p('a', ID['can'], (0, 0, 100, 100), .9), p('b', ID['can'], box_b, .8)], 640, 480, NAMES)
    assert all(s['visible'] for s in r['suggestions'])


def test_tie_break_uses_proposal_id():
    r = suggest([p('z', ID['can'], (0, 0, 100, 100), .5), p('m', ID['can'], (1, 1, 100, 100), .5)], 640, 480, NAMES)
    assert r['groups'][0]['keeper'] == 'm'


def test_tiny_and_oversized_are_tagged_not_hidden_by_default():
    props = [p('t', ID['cigarette'], (10, 10, 12, 30), .4), p('o', ID['bag_film'], (0, 0, 640, 480), .6),
             p('k', ID['can'], (100, 100, 200, 200), .5)]  # keeps the image non-empty
    r = suggest(props, 640, 480, NAMES)
    by = {s['proposal_id']: s for s in r['suggestions']}
    assert 'tiny' in by['t']['tags'] and 'oversized' in by['o']['tags'] and all(s['visible'] for s in r['suggestions'])
    r2 = suggest(props, 640, 480, NAMES, overrides={'hide_tiny': True, 'hide_oversized': True})
    assert {s['proposal_id']: s['hidden_reason'] for s in r2['suggestions']} == {'t': 'tiny', 'o': 'oversized', 'k': None}


def test_per_class_min_score_only_when_configured_and_validated():
    props = [p('a', ID['bottle'], (0, 0, 50, 50), .3), p('b', ID['medical'], (100, 100, 150, 150), .3)]
    r = suggest(props, 640, 480, NAMES, overrides={'min_score': {'bottle': .35}})
    assert [s['visible'] for s in r['suggestions']] == [False, True]
    with pytest.raises(ValueError):
        suggest(props, 640, 480, NAMES, overrides={'min_score': {'battery': .5}})
    with pytest.raises(ValueError):
        suggest(props, 640, 480, NAMES, overrides={'label_priority': ['medical']})


def test_ignore_regions_are_read_only_inputs_and_suggestions_are_schema2_drafts():
    draft = [{'kind': 'ignore', 'class_id': None, 'box': [0, 0, 200, 200], 'origin': 'human'}]
    before = deepcopy(draft)
    r = suggest([p('a', ID['can'], (10, 10, 60, 60))], 640, 480, NAMES, draft_boxes=draft)
    assert draft == before and 'inside_ignore_region' in r['suggestions'][0]['tags']
    s = r['suggestions'][0]
    boxes = validate_draft_v2([{k: s[k] for k in ('kind', 'class_id', 'box', 'material', 'food_residue', 'battery_visible')}
                               | {'origin': 'teacher', 'proposal_id': s['proposal_id']}], 640, 480, NAMES, strict=False)
    assert boxes[0]['class_name'] == 'can' and boxes[0]['material'] is None


def test_suggestions_are_deterministic_and_hash_bound():
    props = [p('a', ID['can'], (0, 0, 100, 100), .9), p('b', ID['can'], (2, 2, 101, 101), .8)]
    one, two = suggest(props, 640, 480, NAMES), suggest(list(reversed(props)), 640, 480, NAMES)
    assert one['suggestions_sha256'] == suggest(props, 640, 480, NAMES)['suggestions_sha256']
    assert {s['proposal_id']: s['visible'] for s in one['suggestions']} == {s['proposal_id']: s['visible'] for s in two['suggestions']}
    with pytest.raises(ValueError):
        suggest(props + [props[0]], 640, 480, NAMES)


def test_record_and_bundle_helpers():
    record = {'source': {'width': 640, 'height': 480}, 'draft_boxes': [],
              'teacher': {'bundle_sha256': 'f' * 64, 'proposals': [p('a', ID['can'], (0, 0, 100, 100), .9),
                                                                   p('b', ID['can'], (1, 1, 100, 100), .8)]}}
    assert suggest_record(record, NAMES)['summary']['visible'] == 1
    assert suggest_record({**record, 'teacher': None}, NAMES) is None
    bundle = {'images': [{'width': 640, 'height': 480, 'proposals': record['teacher']['proposals']},
                         {'width': 640, 'height': 480, 'proposals': [p('c', ID['can'], (0, 0, 640, 480), .3)]},
                         {'width': 640, 'height': 480, 'proposals': []}]}
    rows = compare_bundle(bundle, NAMES, {'default': {}, 'hide_oversized': {'hide_oversized': True}})
    assert rows['raw'] == {'boxes': 3, 'mean_per_image': 1.0, 'images_zero': 1, 'images_dropped_to_zero': 0, 'hidden_by_reason': {}}
    assert rows['default']['boxes'] == 2 and rows['default']['images_dropped_to_zero'] == 0
    # image 2 holds a single oversized box: the non-empty guard keeps it
    assert rows['hide_oversized']['boxes'] == 2 and rows['hide_oversized']['images_dropped_to_zero'] == 0


def test_hide_oversized_never_hides_medical():
    props = [p('m', ID['medical'], (0, 0, 640, 480), .3), p('b', ID['bag_film'], (0, 0, 630, 470), .4),
             p('s', ID['can'], (10, 10, 50, 50), .5)]
    r = suggest(props, 640, 480, NAMES, overrides={'hide_oversized': True})
    by = {x['proposal_id']: x for x in r['suggestions']}
    assert by['m']['visible'] and 'oversized' in by['m']['tags']
    assert by['b']['visible'] is False and by['b']['hidden_reason'] == 'oversized'


def test_hide_oversized_never_empties_an_image():
    props = [p('a', ID['bag_film'], (0, 0, 640, 480), .3), p('b', None, (5, 5, 635, 475), .45, raw='plastic film styrofoam')]
    r = suggest(props, 640, 480, NAMES, overrides={'hide_oversized': True})
    shown = [x for x in r['suggestions'] if x['visible']]
    assert [x['proposal_id'] for x in shown] == ['b'] and 'kept_to_avoid_empty_image' in shown[0]['tags']
    assert suggest([], 640, 480, NAMES, overrides={'hide_oversized': True})['summary']['visible'] == 0
    # Without the oversized rule nothing is restored (the guard only undoes that rule).
    assert all(x['visible'] for x in suggest(props, 640, 480, NAMES)['suggestions'])
