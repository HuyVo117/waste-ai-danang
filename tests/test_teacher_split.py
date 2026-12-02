"""split / kappa / merge for multi-reviewer schema-2 workspaces. Synthetic fixtures only."""
import importlib.util
from pathlib import Path
import random
import shutil

from fastapi.testclient import TestClient
from PIL import Image
import pytest
import yaml

from scripts.teacher_student import pool as pool_mod
from scripts.teacher_student.common import TAXONOMY_V2, read_json, sha256, write_json
from scripts.teacher_student.review import get_item, import_teacher, item_path, save_review, signature
from scripts.teacher_student.server import create_app

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'experiments/teacher' / f'{name}.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


split_mod, kappa_mod, merge_mod = load('split_workspace'), load('compute_kappa'), load('merge_workspaces')
NAMES = [g['name'] for g in sorted(yaml.safe_load(TAXONOMY_V2.read_text(encoding='utf-8'))['groups'], key=lambda g: g['id'])]
ID = {n: i for i, n in enumerate(NAMES)}
CHECKS = {'all_objects_reviewed': True, 'heuristics_reviewed': True, 'provenance_reviewed': True, 'hazards_reviewed': True}
CLASSES = ('gloves', 'masks', 'syringes_needles')


@pytest.fixture
def parent(tmp_path, monkeypatch):
    root = tmp_path / 'repo'
    (root / 'configs').mkdir(parents=True)
    shutil.copy(TAXONOMY_V2, root / 'configs/taxonomy_v2.yaml')
    monkeypatch.setattr(pool_mod, 'REPO_ROOT', root)
    rng = random.Random(3)
    rows = []
    for k, cls in enumerate(CLASSES):
        for i in range(4):
            image = root / f'data/raw/fx/{cls}_{i}.jpg'
            image.parent.mkdir(parents=True, exist_ok=True)
            Image.frombytes('RGB', (100, 80), rng.randbytes(100 * 80 * 3)).save(image)
            rows.append({'image': image.relative_to(root).as_posix(), 'sha256': sha256(image), 'source': 'fx',
                         'license': 'UNIT_FIXTURE_ONLY', 'sample_class': cls})
    write_json(root / 'pool.json', rows)
    ws = root / 'ws_parent'
    pool_mod.prepare_pool(root / 'pool.json', ws, 'train', taxonomy_path=root / 'configs/taxonomy_v2.yaml', name='parent_ws')
    cfg = read_json(ws / 'workspace.json'); cfg['postprocess'] = {'hide_oversized': True}; write_json(ws / 'workspace.json', cfg)
    entries = []
    for image_id in cfg['image_ids']:
        rec = get_item(ws, image_id)
        entries.append({'image_id': image_id, 'image_sha256': rec['source']['image_sha256'], 'split': 'train', 'width': 100, 'height': 80,
                        'proposals': [{'proposal_id': 'm', 'class_id': ID['medical'], 'class_name': 'medical', 'raw_label': 'glove',
                                       'box': [10, 10, 40, 40], 'confidence': .6, 'confidence_kind': 'detector_score'},
                                      {'proposal_id': 'o', 'class_id': ID['bag_film'], 'class_name': 'bag_film', 'raw_label': 'plastic bag',
                                       'box': [0, 0, 100, 80], 'confidence': .4, 'confidence_kind': 'detector_score'}]})
    import_teacher(ws, {'schema_version': 1, 'teacher': {'kind': 'grounding_dino', 'execution_mode': 'local', 'model_id': 'm', 'version': 'v',
                        'run_id': 'r', 'generated_at': 'now', 'producer': 'unit', 'adapter_version': 'a', 'prompt_sha256': '0' * 64,
                        'artifact_sha256': '1' * 64, 'coordinate_space': 'xyxy_pixels_exif_oriented', 'is_simulated': False},
                        'images': entries})
    return root, ws


def do_split(root, ws):
    return split_mod.split(ws, root, 'rev', reviewers=3, common_per_class=1, seed=7)


def approve(ws, image_id, cls='medical', material='unknown'):
    rec = get_item(ws, image_id)
    return save_review(ws, image_id, {'expected_revision': rec['revision'], 'status': 'approved', 'reviewer': 'u', 'checks': CHECKS,
                       'rights_evidence': 'fixture', 'issues': [],
                       'boxes': [{'kind': 'object', 'class_id': ID[cls], 'box': [10, 10, 40, 40], 'origin': 'human',
                                  'material': material, 'food_residue': 'no' if cls in ('cup', 'paper', 'carton', 'bag_film') else None,
                                  'battery_visible': False},
                                 {'kind': 'ignore', 'box': [60, 50, 90, 70], 'origin': 'human'}]})


def parts(root):
    return [str(root / f'rev_p{k}') for k in (1, 2, 3)]


def approve_all(root, varied=True):
    for k, ws in enumerate(parts(root)):
        for n, image_id in enumerate(read_json(Path(ws) / 'workspace.json')['image_ids']):
            # vary class per image so kappa is defined; same class for a given image across reviewers
            approve(ws, image_id, cls=['medical', 'can', 'bottle'][int(image_id, 16) % 3] if varied else 'medical')


def test_split_shapes_shares_and_prefills_drafts(parent):
    root, ws = parent
    out = do_split(root, ws)
    cfgs = [read_json(Path(p) / 'workspace.json') for p in parts(root)]
    common = set(cfgs[0]['split']['common_ids'])
    assert len(common) == 3 and all(set(c['split']['common_ids']) == common for c in cfgs)
    private = [set(c['image_ids']) - common for c in cfgs]
    assert all(len(p) == 3 for p in private) and not (private[0] & private[1] or private[0] & private[2] or private[1] & private[2])
    assert set().union(*private) | common == set(read_json(ws / 'workspace.json')['image_ids'])
    assert out['reviewers']['p1']['per_class'] == {c: 2 for c in CLASSES}
    assert all(c['postprocess'] == {'hide_oversized': True} for c in cfgs)
    rec = get_item(parts(root)[0], cfgs[0]['image_ids'][0])
    assert rec['teacher'] and rec['status'] == 'pending' and rec['approval_signature'] is None
    # Suggested with hide_oversized: medical kept, whole-frame bag hidden -> one prefilled teacher box
    assert [(b['class_id'], b['origin']) for b in rec['draft_boxes']] == [(ID['medical'], 'teacher')]


def test_split_refuses_started_parent_or_existing_target(parent):
    root, ws = parent
    approve(ws, read_json(ws / 'workspace.json')['image_ids'][0])
    with pytest.raises(ValueError, match='đã có review'):
        do_split(root, ws)


def test_kappa_perfect_agreement_then_disagreement_listed(parent):
    root, ws = parent
    do_split(root, ws)
    approve_all(root)
    r = kappa_mod.agreement(parts(root))
    assert r['fleiss_group'] == pytest.approx(1.0) and r['images_with_disagreement'] == [] and r['verdict'] == 'ok'
    common = sorted(read_json(Path(parts(root)[0]) / 'workspace.json')['split']['common_ids'])
    approve(parts(root)[1], common[0], cls='cup', material='paper')  # p2 disagrees on one image
    r = kappa_mod.agreement(parts(root))
    assert r['images_with_disagreement'] == [common[0]] and r['fleiss_group'] < 1
    assert set(r['cohen_group']) == {'rev_p1-rev_p2', 'rev_p1-rev_p3', 'rev_p2-rev_p3'}


def test_kappa_requires_approved_common_images(parent):
    root, ws = parent
    do_split(root, ws)
    with pytest.raises(ValueError, match='chưa duyệt'):
        kappa_mod.agreement(parts(root))


def test_kappa_counts_missed_object_as_absent():
    clusters = kappa_mod.cluster({'a': [{'box': [0, 0, 10, 10]}], 'b': [{'box': [1, 1, 10, 10]}], 'c': []})
    assert len(clusters) == 1 and set(clusters[0]) == {'a', 'b'}
    assert kappa_mod.fleiss([['x', 'x', 'x'], ['y', 'y', 'y']], ['x', 'y']) == pytest.approx(1.0)
    assert kappa_mod.cohen(['x', 'y'], ['x', 'y']) == pytest.approx(1.0)
    assert kappa_mod.fleiss([['u', 'u', 'u']] * 4, ['u']) is None and kappa_mod.observed([['u', 'u', 'u']] * 4) == 1.0


def test_merge_needs_gold_for_disagreements_and_resigns(parent):
    root, ws = parent
    do_split(root, ws)
    approve_all(root)
    common = sorted(read_json(Path(parts(root)[0]) / 'workspace.json')['split']['common_ids'])
    approve(parts(root)[1], common[0], cls='cup', material='paper')
    with pytest.raises(ValueError, match='gold.json'):
        merge_mod.merge(ws, parts(root), root / 'merged')
    out = merge_mod.merge(ws, parts(root), root / 'merged', gold={common[0]: 'rev_p1'})
    assert out['images'] == 12 and out['common'] == 3
    merged = root / 'merged'
    rec = get_item(merged, common[0])
    assert rec['draft_boxes'][0]['class_id'] == ID[['medical', 'can', 'bottle'][int(common[0], 16) % 3]]
    assert rec['approval_signature'] == signature(merged, rec) and rec['history'][-1]['source_workspace'] == 'rev_p1'


@pytest.mark.parametrize('fault', ['unapproved', 'duplicate', 'missing_field', 'tampered'])
def test_merge_fails_fast(parent, fault):
    root, ws = parent
    do_split(root, ws)
    approve_all(root)
    p1, p2 = parts(root)[0], parts(root)[1]
    cfg1 = read_json(Path(p1) / 'workspace.json')
    private1 = [i for i in cfg1['image_ids'] if i not in cfg1['split']['common_ids']]
    if fault == 'unapproved':
        rec = get_item(p1, private1[0])
        save_review(p1, private1[0], {'expected_revision': rec['revision'], 'status': 'draft', 'reviewer': 'u', 'checks': CHECKS,
                                      'rights_evidence': 'x', 'issues': [], 'boxes': rec['draft_boxes']})
    elif fault == 'duplicate':
        cfg2 = read_json(Path(p2) / 'workspace.json'); cfg2['image_ids'].append(private1[0]); write_json(Path(p2) / 'workspace.json', cfg2)
    else:
        rec = read_json(item_path(p1, private1[0]))
        rec['draft_boxes'][0]['material'] = None
        if fault == 'missing_field':  # a signed record that predates the schema-2 rules
            rec['approval_signature'] = signature(p1, rec)
        write_json(item_path(p1, private1[0]), rec)
    match = {'unapproved': 'chưa duyệt', 'duplicate': 'Trùng image_id', 'missing_field': 'thiếu trường', 'tampered': 'dấu duyệt'}[fault]
    with pytest.raises(ValueError, match=match):
        merge_mod.merge(ws, parts(root), root / 'merged')
    assert not (root / 'merged').exists()


def test_merge_detects_missing_images(parent):
    root, ws = parent
    do_split(root, ws)
    approve_all(root)
    with pytest.raises(ValueError, match='Thiếu'):
        merge_mod.merge(ws, parts(root)[:2], root / 'merged')


def test_lan_server_requires_access_code(parent):
    root, ws = parent
    app = create_app(ws, access_code='secret-code-123')
    with TestClient(app, base_url='http://192.168.1.5:8001') as client:
        assert client.get('/api/session').status_code == 401
        assert client.get('/?access=wrong-code-xyz').status_code == 401
        assert client.get('/?access=secret-code-123').status_code == 200
        assert client.get('/api/session').status_code == 200  # cookie set by the first visit
    with TestClient(create_app(ws), base_url='http://192.168.1.5:8001') as client:
        assert client.get('/api/session').status_code == 400  # loopback-only mode rejects LAN host


def test_plan_split_unstratified_counts_like_plastopol():
    rows = [{'sha256': f'{k:020x}' + '0' * 44} for k in range(200)]  # no sample_class
    common, private = split_mod.plan_split(rows, 3, seed=42, common_total=30)
    assert len(common) == 30 and sorted(len(v) for v in private.values()) == [56, 57, 57]
    ids = [r['sha256'][:20] for r in rows]
    assert set(common).isdisjoint(set().union(*private.values())) and sorted(common + sum(private.values(), [])) == sorted(ids)
    assert split_mod.plan_split(rows, 3, seed=42, common_total=30) == (common, private)  # fixed seed
    with pytest.raises(ValueError, match='sample_class'):
        split_mod.plan_split(rows, 3, common_per_class=10, seed=42)
    with pytest.raises(ValueError, match='đúng một'):
        split_mod.plan_split(rows, 3, common_per_class=10, seed=42, common_total=30)


@pytest.fixture
def test_parent(tmp_path, monkeypatch):
    """Test-purpose pool without sample_class, with source hint boxes (PlastOPol-like)."""
    root = tmp_path / 'repo'
    (root / 'configs').mkdir(parents=True)
    shutil.copy(TAXONOMY_V2, root / 'configs/taxonomy_v2.yaml')
    monkeypatch.setattr(pool_mod, 'REPO_ROOT', root)
    rng = random.Random(5)
    rows = []
    for i in range(10):
        image = root / f'data/raw/pl/{i}.jpg'
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.frombytes('RGB', (100, 80), rng.randbytes(100 * 80 * 3)).save(image)
        rows.append({'image': image.relative_to(root).as_posix(), 'sha256': sha256(image), 'source': 'plastopol',
                     'license': 'UNIT_FIXTURE_ONLY', 'hint_boxes': [{'box': [10, 10, 40, 40], 'raw_label': 'Trash'}]})
    write_json(root / 'pool.json', rows)
    ws = root / 'ws_test'
    pool_mod.prepare_pool(root / 'pool.json', ws, 'test', taxonomy_path=root / 'configs/taxonomy_v2.yaml', name='test_ws')
    cfg = read_json(ws / 'workspace.json')
    entries = []
    for image_id in cfg['image_ids']:
        rec = get_item(ws, image_id)
        entries.append({'image_id': image_id, 'image_sha256': rec['source']['image_sha256'], 'split': 'test', 'width': 100, 'height': 80,
                        'proposals': [{'proposal_id': 'on', 'class_id': ID['medical'], 'class_name': 'medical', 'raw_label': 'syringe',
                                       'box': [11, 11, 40, 40], 'confidence': .5, 'confidence_kind': 'detector_score'},
                                      {'proposal_id': 'off', 'class_id': ID['cup'], 'class_name': 'cup', 'raw_label': 'cup',
                                       'box': [60, 40, 90, 70], 'confidence': .5, 'confidence_kind': 'detector_score'}]})
    import_teacher(ws, {'schema_version': 1, 'teacher': {'kind': 'grounding_dino', 'execution_mode': 'local', 'model_id': 'm', 'version': 'v',
                        'run_id': 'r', 'generated_at': 'now', 'producer': 'unit', 'adapter_version': 'a', 'prompt_sha256': '0' * 64,
                        'artifact_sha256': '1' * 64, 'coordinate_space': 'xyxy_pixels_exif_oriented', 'is_simulated': False},
                        'images': entries})
    return root, ws


def test_split_unstratified_keeps_source_boxes_unlabeled(test_parent):
    root, ws = test_parent
    out = split_mod.split(ws, root, 'pt', reviewers=3, common_total=4, seed=42)
    cfgs = [read_json(root / f'pt_p{k}' / 'workspace.json') for k in (1, 2, 3)]
    assert out['common_ids'] == 4 and sorted(len(c['image_ids']) for c in cfgs) == [6, 6, 6]  # 4 + 2 private each
    assert all(c['purpose'] == 'test' and c['split']['stratified'] is False and c['split']['common_total'] == 4 for c in cfgs)
    rec = get_item(root / 'pt_p1', cfgs[0]['image_ids'][0])
    # source box kept, still unlabeled (no Teacher class copied); overlapping 'syringe' dropped; outside 'cup' added
    assert [(b['origin'], b['class_id'], b['box']) for b in rec['draft_boxes']] == [
        ('original', None, [10.0, 10.0, 40.0, 40.0]), ('teacher', ID['cup'], [60, 40, 90, 70])]
    assert rec['history'][-1]['kept_existing_boxes'] == 1 and rec['history'][-1]['added_teacher_boxes'] == 1
