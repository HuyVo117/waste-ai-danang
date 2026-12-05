"""vn_selfshot_test (stage 3): shared prepare/check/lock, place + session in the manifest, test-only,
never trainable, baseline report comparing with the original test set. Synthetic images; run_eval stubbed."""
import importlib.util
import json
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


vn = load('eval/vn_selfshot.py', 'vn_selfshot')
hl = vn.hl
train = load('scripts/train_yolo_pilot.py', 'train_yolo_pilot')
NAMES = list(vn.detector_classes())


@pytest.fixture
def world(tmp_path):
    data = tmp_path / 'vn_selfshot_test'
    assert hl.init(vn.spec(data)) == 0
    src = tmp_path / 'camera'; src.mkdir()
    exif = Image.Exif(); exif[0x8825] = {1: 'N', 2: (16.0, 4.0, 0.0), 3: 'E', 4: (108.0, 9.0, 0.0)}
    Image.new('RGB', (320, 240), (10, 20, 30)).save(src / 'IMG_1.jpg', exif=exif)
    Image.new('RGB', (330, 240), (30, 20, 10)).save(src / 'IMG_2.jpg')
    assert vn.cmd_prepare(src, '06/12 Hoa Khanh', 'Hòa Khánh Bắc, Liên Chiểu, Đà Nẵng', data) == 0
    images = sorted((data / 'test/images').glob('*.jpg'))
    (data / 'test/labels' / (images[0].stem + '.txt')).write_text(f"{NAMES.index('can')} 0.5 0.5 0.2 0.3\n")
    (data / 'test/labels' / (images[1].stem + '.txt')).write_text('')          # negative image
    return data, tmp_path


def test_place_and_session_recorded_gps_dropped_test_only(world):
    data, tmp = world
    rows = hl.load_manifest(data)
    assert {r['place'] for r in rows} == {'Hòa Khánh Bắc, Liên Chiểu, Đà Nẵng'} and {r['session'] for r in rows} == {'06/12 Hoa Khanh'}
    assert all(not dict(Image.open(data / 'test/images' / r['image']).getexif()) for r in rows)   # no GPS kept
    assert (data / 'classes.txt').read_text().split() == NAMES and not (data / 'dev').exists()
    with pytest.raises(SystemExit):
        vn.cmd_prepare(tmp / 'camera', 'buổi khác', '', data)                                # place is required
    with pytest.raises(SystemExit):
        vn.main(['prepare', '--src', str(tmp / 'camera'), '--session', 'x'])                 # --place missing
    with pytest.raises(SystemExit, match='không nhận ảnh từ dataset ngoài'):
        hl.ingest(vn.spec(data), tmp / 'camera', 'test', 'ngoài', 'external', {'license': 'CC0'})
    with pytest.raises(SystemExit):
        hl.ingest(vn.spec(data), tmp / 'camera', 'train', 's', 'own', {'place': 'x'})       # there is no train split


def test_lock_is_readable_by_run_eval_and_frozen(world):
    data, tmp = world
    assert hl.check(vn.spec(data), vn.MIN_SUPPORT) == 0
    assert vn.cmd_lock('vn_fixture', data, tmp / 'locks') == 0
    body = json.loads((tmp / 'locks/vn_fixture.lock').read_text())
    assert body['kind'] == 'vn_selfshot_test' and body['names'] == NAMES
    assert {i['place'] for i in body['items']} == {'Hòa Khánh Bắc, Liên Chiểu, Đà Nẵng'}
    run_eval = load('eval/run_eval.py', 'run_eval_for_vn')
    assert run_eval.verify_lock(tmp / 'locks/vn_fixture.lock')['name'] == 'vn_fixture'
    label = next(Path(i['label']) for i in body['items'] if Path(i['label']).stat().st_size)
    label.write_text(f"{NAMES.index('cup')} 0.5 0.5 0.2 0.3\n")                               # edited after lock
    with pytest.raises(SystemExit):
        run_eval.verify_lock(tmp / 'locks/vn_fixture.lock')
    with pytest.raises(SystemExit):
        vn.cmd_lock('vn_fixture', data, tmp / 'locks')


def test_training_refuses_evaluation_images(world):
    data, tmp = world
    vn.cmd_lock('vn_fixture', data, tmp / 'locks')
    (tmp / 'eval').mkdir(); (tmp / 'locks').rename(tmp / 'eval/locks')
    locked = json.loads((tmp / 'eval/locks/vn_fixture.lock').read_text())['items'][0]['image_sha256']
    with pytest.raises(SystemExit, match='evaluation set'):
        train.refuse_evaluation_sets(tmp / 'data/vn_selfshot_test/x', [], root=tmp)
    with pytest.raises(SystemExit, match='in an evaluation set'):
        train.refuse_evaluation_sets(tmp / 'train_set', [{'image_file': 'a.jpg', 'sha256': locked}], root=tmp)
    train.refuse_evaluation_sets(tmp / 'train_set', [{'image_file': 'b.jpg', 'sha256': 'f' * 64}], root=tmp)


def test_baseline_compares_with_the_original_test_set(world):
    data, tmp = world
    vn.cmd_lock('vn_fixture', data, tmp / 'locks')
    ref = tmp / 'locks/ref.lock'
    ref.write_text(json.dumps({'name': 'smoke_ref', 'kind': 'yolo', 'names': NAMES, 'items': []}))

    def per_class(ap):
        return {c: {'gt': 12, 'ap50': ap, 'precision@0.25': None, 'recall@0.25': None} for c in NAMES}

    def fake_run(argv):
        out = Path(argv[argv.index('--out') + 1])
        assert argv[0] == 'run' and str(tmp / 'locks/vn_fixture.lock') in argv and str(ref) in argv
        sets = {'vn_fixture': {'images': 2, 'objects': 1, 'map50': .10, 'map50_ci95': [.05, .15], 'map50_95': .05,
                               'map50_95_ci95': [.02, .08], 'small_object_recall': None, 'fp_per_negative_image': .5,
                               'per_class': per_class(.1)},
                'smoke_ref': {'images': 11, 'objects': 40, 'map50': .22, 'map50_ci95': [.18, .32], 'map50_95': .15,
                              'map50_95_ci95': [.1, .2], 'small_object_recall': .3, 'fp_per_negative_image': None,
                              'per_class': per_class(.2)}}
        out.write_text(json.dumps({'created_at': 'now', 'code': {'git_commit': 'abc1234'}, 'test_sets': sets,
                                   'model': {'weights': 'models/x/best.pt', 'sha256': 'd' * 64, 'names': NAMES},
                                   'config': {'imgsz': 640, 'bootstrap': 1000, 'operating_conf': .25}}))
        return 0
    card = vn.cmd_baseline(tmp / 'locks/vn_fixture.lock', [ref], card_dir=tmp / 'cards', doc=tmp / 'doc.md', run=fake_run)
    assert set(card['test_sets']) == {'vn_fixture', 'smoke_ref'}
    doc = (tmp / 'doc.md').read_text(encoding='utf-8')
    assert 'mAP50 chênh **-0.120**' in doc and 'không chồng nhau' in doc and 'Hòa Khánh Bắc' in doc
    assert 'không tụt trên test gốc' in doc
    with pytest.raises(SystemExit):
        vn.cmd_baseline(ref, [ref], card_dir=tmp / 'cards', doc=None, run=fake_run)          # not a vn_selfshot lock
