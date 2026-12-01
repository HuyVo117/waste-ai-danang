"""Schema-2 (taxonomy v2) review workspaces. Synthetic fixtures only, never real labels or Teacher output."""
from pathlib import Path
import random
import shutil

from fastapi.testclient import TestClient
from PIL import Image
import pytest
import yaml

from scripts.teacher_student import pool as pool_mod
from scripts.teacher_student.common import TAXONOMY_V2, read_json, sha256, write_json
from scripts.teacher_student.local_teacher import PHRASES_V2, normalize_proposals
from scripts.teacher_student.review import export_approved, get_item, import_teacher, item_path, save_review
from scripts.teacher_student.server import create_app

NAMES = [g['name'] for g in sorted(yaml.safe_load(TAXONOMY_V2.read_text(encoding='utf-8'))['groups'], key=lambda g: g['id'])]
CUP, BOTTLE, MEDICAL = NAMES.index('cup'), NAMES.index('bottle'), NAMES.index('medical')
CHECKS = {'all_objects_reviewed': True, 'heuristics_reviewed': True, 'provenance_reviewed': True, 'hazards_reviewed': True}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / 'repo'
    (root / 'configs').mkdir(parents=True)
    shutil.copy(TAXONOMY_V2, root / 'configs/taxonomy_v2.yaml')
    monkeypatch.setattr(pool_mod, 'REPO_ROOT', root)
    rng = random.Random(7)
    rows = []
    for index in range(4):
        image = root / f'data/raw/fixture/img_{index}.jpg'
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.frombytes('RGB', (80, 60), rng.randbytes(80 * 60 * 3)).save(image)
        rows.append({'image': image.relative_to(root).as_posix(), 'sha256': sha256(image), 'source': 'unit_fixture',
                     'license': 'UNIT_FIXTURE_ONLY', 'session_id': f's{index // 2}',
                     'hint_boxes': [{'box': [10, 10, 40, 40], 'raw_label': 'litter'}] if index == 0 else []})
    write_json(root / 'pool.json', rows)
    return root


def make(repo, purpose='train'):
    workspace = repo / f'ws_{purpose}'
    pool_mod.prepare_pool(repo / 'pool.json', workspace, purpose, taxonomy_path=repo / 'configs/taxonomy_v2.yaml')
    return workspace


def review(workspace, image_id, boxes, status='approved'):
    record = get_item(workspace, image_id)
    return save_review(workspace, image_id, {'expected_revision': record['revision'], 'boxes': boxes, 'issues': [],
                       'status': status, 'reviewer': 'unit', 'checks': CHECKS, 'rights_evidence': 'unit fixture'})


def obj(cls, box=(5, 5, 30, 30), **extra):
    return {'kind': 'object', 'class_id': cls, 'box': list(box), 'origin': 'human', 'material': 'plastic',
            'food_residue': None, 'battery_visible': False, **extra}


def test_queue_pins_taxonomy_and_keeps_hints_unclassified(repo):
    workspace = make(repo)
    cfg = read_json(workspace / 'workspace.json')
    assert cfg['schema_version'] == 2 and cfg['taxonomy'] == NAMES and len(NAMES) == 11 and cfg['purpose'] == 'train'
    first = get_item(workspace, cfg['image_ids'][0])
    assert first['original_boxes'][0]['class_id'] is None and first['original_boxes'][0]['raw_label'] == 'litter'
    assert first['status'] == 'pending' and first['teacher'] is None


@pytest.mark.parametrize('box, message', [
    (obj(BOTTLE, material=None), 'vật liệu'),
    (obj(CUP, material='paper'), 'dính thức ăn'),
    (obj(None), 'Class'),
    (obj(BOTTLE, material='wood'), 'không hợp lệ'),
    (obj(BOTTLE, battery_visible='yes'), 'battery_visible'),
])
def test_approval_gate_follows_labeling_guide(repo, box, message):
    workspace = make(repo)
    image_id = read_json(workspace / 'workspace.json')['image_ids'][1]
    with pytest.raises(ValueError, match=message):
        review(workspace, image_id, [box])


def test_draft_may_be_incomplete_but_not_invalid(repo):
    workspace = make(repo)
    image_id = read_json(workspace / 'workspace.json')['image_ids'][1]
    saved = review(workspace, image_id, [obj(None, material=None), obj(CUP, material=None)], status='draft')
    assert saved['status'] == 'draft' and saved['approval_signature'] is None
    with pytest.raises(ValueError):
        review(workspace, image_id, [obj(BOTTLE, material='wood')], status='draft')


def test_ignore_regions_and_complete_boxes_approve(repo):
    workspace = make(repo)
    image_id = read_json(workspace / 'workspace.json')['image_ids'][1]
    saved = review(workspace, image_id, [obj(CUP, material='paper', food_residue='no'),
                                         {'kind': 'ignore', 'box': [50, 30, 70, 50], 'origin': 'human'}])
    assert saved['status'] == 'approved' and saved['draft_boxes'][1]['class_id'] is None


def test_test_purpose_exports_locked_candidate_not_training(repo, tmp_path):
    workspace = make(repo, 'test')
    ids = read_json(workspace / 'workspace.json')['image_ids']
    review(workspace, ids[0], [obj(MEDICAL, material='unknown', battery_visible=False),
                               {'kind': 'ignore', 'box': [50, 30, 70, 50]}])
    out = export_approved(workspace, tmp_path / 'export')
    assert out['images'] == 1 and out['purpose'] == 'test'
    manifest = read_json(tmp_path / 'export/export_manifest.json')
    assert manifest['training_allowed'] is False
    label = (tmp_path / f'export/labels/test/{ids[0]}.txt').read_text().split()
    assert label[0] == str(MEDICAL) and len(label) == 5  # ignore region not exported as a class
    attributes = read_json(tmp_path / f'export/attributes/test/{ids[0]}.json')
    assert attributes['ignore_regions'] == [[50, 30, 70, 50]] and attributes['objects'][0]['material'] == 'unknown'


@pytest.mark.parametrize('tamper', ['manifest', 'image', 'original', 'taxonomy'])
def test_tampering_blocks_review(repo, tamper):
    workspace = make(repo)
    image_id = read_json(workspace / 'workspace.json')['image_ids'][0]
    if tamper == 'manifest':
        rows = read_json(workspace / 'pool_manifest.json'); rows[0]['license'] = 'changed'; write_json(workspace / 'pool_manifest.json', rows)
    elif tamper == 'image':
        Image.new('RGB', (80, 60)).save(repo / 'data/raw/fixture/img_0.jpg')
    elif tamper == 'original':
        record = read_json(item_path(workspace, image_id)); record['original_boxes'][0]['box'][0] = 11.0
        write_json(item_path(workspace, image_id), record)
    else:
        path = repo / 'configs/taxonomy_v2.yaml'
        path.write_text(path.read_text(encoding='utf-8').replace('label_vi: "Lon"', 'label_vi: "Lon kim loại"'), encoding='utf-8')
    with pytest.raises(ValueError):
        get_item(workspace, image_id)


def test_taxonomy_notes_can_change_without_invalidating_review(repo):
    workspace = make(repo)
    path = repo / 'configs/taxonomy_v2.yaml'
    path.write_text(path.read_text(encoding='utf-8') + '\n# note added after queueing\n', encoding='utf-8')
    assert get_item(workspace, read_json(workspace / 'workspace.json')['image_ids'][0])['status'] == 'pending'


def bundle(image, purpose, proposals):
    return {'schema_version': 1, 'teacher': {'kind': 'grounding_dino', 'execution_mode': 'local', 'model_id': 'm', 'version': 'v',
            'run_id': 'r', 'generated_at': 'now', 'producer': 'unit', 'adapter_version': 'a', 'prompt_sha256': '0' * 64,
            'artifact_sha256': '1' * 64, 'coordinate_space': 'xyxy_pixels_exif_oriented', 'is_simulated': False},
            'images': [{'image_id': image['image_id'], 'image_sha256': image['source']['image_sha256'], 'split': purpose,
                        'width': 80, 'height': 60, 'proposals': proposals}]}


def proposal(cls, name):
    return {'proposal_id': 'p0', 'class_id': cls, 'class_name': name, 'raw_label': 'x', 'box': [1, 1, 20, 20],
            'confidence': .5, 'confidence_kind': 'detector_score'}


def test_teacher_import_uses_v2_ids_and_workspace_purpose(repo):
    workspace = make(repo, 'test')
    record = get_item(workspace, read_json(workspace / 'workspace.json')['image_ids'][0])
    with pytest.raises(ValueError):
        import_teacher(workspace, bundle(record, 'test', [proposal(11, 'x')]))
    with pytest.raises(ValueError):
        import_teacher(workspace, bundle(record, 'train', [proposal(10, NAMES[10])]))
    assert import_teacher(workspace, bundle(record, 'test', [proposal(10, NAMES[10])]))['approved'] == 0


def test_server_exposes_v2_labels_and_fields(repo):
    workspace = make(repo, 'test')
    with TestClient(create_app(workspace), base_url='http://127.0.0.1') as client:
        session = client.get('/api/session').json()
        assert session['schema_version'] == 2 and len(session['labels_vi']) == 11 and session['purpose'] == 'test'
        assert 'unknown' in session['materials'] and 'cup' in session['food_residue_required']
        items = client.get('/api/items').json()
        assert len(items) == 4 and items[0]['file'].startswith('data/raw/fixture/')
        assert client.get('/assets/attributes.mjs').status_code == 200


def test_v2_prompt_maps_medical_and_never_medicine():
    names = NAMES
    mapping = {p: names.index(g) for p, g in PHRASES_V2.items()}
    proposals, _ = normalize_proposals([[1, 1, 9, 9], [2, 2, 8, 8]], [.6, .4], ['face mask', 'medicine'], 10, 10, mapping, names)
    assert proposals[0]['class_name'] == 'medical' and proposals[1]['class_id'] is None
    assert 'medicine' not in PHRASES_V2


def test_exif_rotated_image_uses_oriented_size_and_export_bakes_rotation(repo, tmp_path):
    image = repo / 'data/raw/fixture/rotated.jpg'
    raw = Image.new('RGB', (80, 40), 'red'); exif = raw.getexif(); exif[0x0112] = 6  # rotate 90 on display
    raw.save(image, exif=exif)
    write_json(repo / 'rot.json', [{'image': image.relative_to(repo).as_posix(), 'sha256': sha256(image), 'source': 'unit_fixture'}])
    workspace = repo / 'ws_rot'
    pool_mod.prepare_pool(repo / 'rot.json', workspace, 'train', taxonomy_path=repo / 'configs/taxonomy_v2.yaml')
    image_id = read_json(workspace / 'workspace.json')['image_ids'][0]
    record = get_item(workspace, image_id)
    assert [record['source']['width'], record['source']['height']] == [40, 80]
    review(workspace, image_id, [obj(BOTTLE, box=(1, 1, 39, 79))])
    export_approved(workspace, tmp_path / 'rot_export')
    exported = next((tmp_path / 'rot_export/images/train').iterdir())
    with Image.open(exported) as out:
        assert out.size == (40, 80) and out.getexif().get(0x0112, 1) == 1


def test_workspace_postprocess_settings_are_validated_and_persisted(repo):
    from scripts.teacher_student.postprocess import set_workspace_settings, workspace_settings
    workspace = make(repo)
    set_workspace_settings(workspace, {'hide_oversized': True})
    assert workspace_settings(read_json(workspace / 'workspace.json')) == {'hide_oversized': True}
    for bad in ({'label_priority': ['medical']}, {'min_score': {'battery': .5}}, ['hide_oversized']):
        with pytest.raises(ValueError):
            set_workspace_settings(workspace, bad)
    assert workspace_settings(read_json(workspace / 'workspace.json')) == {'hide_oversized': True}
    get_item(workspace, read_json(workspace / 'workspace.json')['image_ids'][0])  # still a valid workspace
