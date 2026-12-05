"""Open-vocabulary evaluation (ADR D10): data checks, lock, threshold sweep, per-class thresholds, decoys.
Synthetic images and a stubbed Grounding DINO only."""
import importlib.util
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('run_openvocab_eval', ROOT / 'eval/run_openvocab_eval.py')
oe = importlib.util.module_from_spec(spec); spec.loader.exec_module(oe)
NAMES = oe.classes()
BIKE, FURN = NAMES.index('bicycle'), NAMES.index('furniture')


def yolo(cls, box, w, h):
    x1, y1, x2, y2 = box
    return f'{cls} {(x1 + x2) / 2 / w} {(y1 + y2) / 2 / h} {(x2 - x1) / w} {(y2 - y1) / h}'


def row(label, score, box, phrase=None):
    return {'label': label, 'score': score, 'box': box, 'phrase_scores': {phrase or label: score}}


# image width identifies the photo for the stub
SCENES = {
    'dev': {400: ([(BIKE, [40, 30, 200, 240])], [row('bicycle', .42, [40, 30, 200, 240]), row('table', .28, [300, 100, 380, 200])]),
            420: ([], [row('table', .30, [10, 10, 100, 100])])},
    'test': {440: ([(BIKE, [40, 30, 200, 240]), (FURN, [250, 50, 400, 250])],
                   [row('bicycle', .45, [40, 30, 200, 240]), row('table', .33, [250, 50, 400, 250])]),
             460: ([], [row('table', .27, [10, 10, 100, 100])])},
}
DECOYS = {420: row('wooden lattice', .6, [10, 10, 100, 100]), 460: row('wooden lattice', .5, [12, 10, 100, 100])}


def stub_infer(image, text, box_threshold, text_threshold, phrase_scores=False):
    w = image.size[0]
    rows = next(scene[w][1] for scene in SCENES.values() if w in scene)
    if 'wooden lattice' in text and w in DECOYS:
        rows = rows + [DECOYS[w]]
    return [dict(r) for r in rows if r['score'] > box_threshold]


def image_of(data, split, width):
    """prepare renames photos by hash: find one by its width."""
    for path in (data / split / 'images').glob('*.jpg'):
        with Image.open(path) as im:
            if im.size[0] == width:
                return path
    raise AssertionError(width)


def label_of(data, split, width):
    return data / split / 'labels' / (image_of(data, split, width).stem + '.txt')


@pytest.fixture
def world(tmp_path, monkeypatch):
    data = tmp_path / 'openvocab_test'
    assert oe.cmd_init(data) == 0
    for split, scene in SCENES.items():
        src = tmp_path / f'camera_{split}'; src.mkdir()
        for w in scene:
            Image.new('RGB', (w, 300), (90, 90, 90)).save(src / f'IMG_{w}.jpg')
        assert oe.cmd_prepare(src, split, f'{split} outing', data) == 0
        for w, (gt, _) in scene.items():
            label_of(data, split, w).write_text(''.join(yolo(c, b, w, 300) + '\n' for c, b in gt))
    monkeypatch.setattr(oe.ov, 'infer', stub_infer)
    monkeypatch.setattr(oe, 'artifact_meta', lambda: {'files': {}, 'model_id': 'stub'})
    return data, tmp_path


def test_check_lock_run_sweep_thresholds_and_report(world):
    data, tmp = world
    assert oe.cmd_check(data) == 0
    assert oe.cmd_lock('ov_fixture', data, tmp / 'locks') == 0
    with pytest.raises(SystemExit):                       # a frozen set is never overwritten
        oe.cmd_lock('ov_fixture', data, tmp / 'locks')
    card = oe.cmd_run(tmp / 'locks/ov_fixture.lock', cache_dir=tmp / 'cache', card_dir=tmp / 'cards', doc=tmp / 'doc.md')
    demo = card['variants']['demo']
    # bicycle: right at every threshold up to 0.40 on dev -> ties broken towards the stricter threshold
    assert demo['thresholds']['bicycle'] == {'threshold': 0.4, 'action': 'set', 'n_gt': 1, 'f1': 1.0, 'note': 'ít dữ liệu (< 10 vật)'}
    assert demo['thresholds']['furniture']['action'] == 'keep_default'         # no furniture on dev
    sweep = demo['sweep']['test']
    assert sweep[0.25]['classes']['furniture']['tp'] == 1 and sweep[0.25]['classes']['furniture']['fp'] == 1
    assert sweep[0.3]['classes']['furniture']['fp'] == 0                       # 0.27 is gone above 0.25
    assert sweep[0.45]['classes']['bicycle']['tp'] == 0                        # 0.45 is not > 0.45
    assert sweep[0.2]['classes']['furniture']['ap50'] == pytest.approx(0.995)   # 101-point, as eval/run_eval.py
    assert demo['final']['test']['micro']['precision'] == pytest.approx(2 / 3)
    assert demo['final']['test']['fp_per_negative_image'] == 1.0
    # decoy hides the false furniture on the wall photo, whatever the labelling
    for vid in ('neg_merged', 'neg_argmax'):
        fin = card['variants'][vid]['final']['test']
        assert fin['micro']['precision'] == 1.0 and fin['micro']['recall'] == 1.0 and fin['fp_per_negative_image'] == 0
    assert card['recommended'] in ('neg_merged', 'neg_argmax') and card['chosen_on'] == 'dev'
    assert card['gate_stage4']['overall'] == 'thiếu dữ liệu'                   # 1-2 objects per class is not evidence
    doc = (tmp / 'doc.md').read_text(encoding='utf-8')
    assert 'Cổng giai đoạn 4' in doc and 'thiếu dữ liệu' in doc and 'Xe đạp' in doc
    assert list((tmp / 'cards').glob('openvocab_*.json'))
    # second run: everything from the cache, no inference
    oe.ov.infer = lambda *a, **k: pytest.fail('cache not used')
    oe.cmd_run(tmp / 'locks/ov_fixture.lock', cache_dir=tmp / 'cache', card_dir=tmp / 'cards', doc=None)


def test_run_refuses_labels_edited_after_lock(world):
    data, tmp = world
    oe.cmd_lock('ov_fixture', data, tmp / 'locks')
    label_of(data, 'test', 460).write_text(yolo(FURN, [10, 10, 100, 100], 460, 300) + '\n')
    with pytest.raises(SystemExit):
        oe.cmd_run(tmp / 'locks/ov_fixture.lock', cache_dir=tmp / 'cache', card_dir=tmp / 'cards', doc=None)


def test_check_reports_bad_labels(world, capsys):
    data, _ = world
    label_of(data, 'dev', 420).unlink()                                            # negative image without its empty file
    label_of(data, 'test', 440).write_text(f'{len(NAMES)} .5 .5 .1 .1\n0 .5 .5 .1\n1 .95 .5 .2 .2\n')
    Image.new('RGB', (10, 10)).save(data / 'dev/images/copied_by_hand.jpg')      # not imported -> no manifest row
    (data / 'dev/labels/copied_by_hand.txt').write_text('')
    (data / 'dev/labels/ghost.txt').write_text('')
    assert oe.cmd_check(data) == 1
    out = capsys.readouterr().out
    for needle in ('thiếu file nhãn', 'ngoài 0..', 'cần đúng 5 số', 'box ngoài ảnh', 'không có ảnh cùng tên', 'không có trong manifest'):
        assert needle in out
    with pytest.raises(SystemExit):
        oe.cmd_lock('bad', data, data.parent / 'locks')


def test_prepare_bakes_rotation_and_drops_gps(tmp_path):
    data = tmp_path / 'openvocab_test'
    oe.cmd_init(data)
    src = tmp_path / 'camera'; src.mkdir()
    exif = Image.Exif()
    exif[0x0112] = 6                                        # rotate 90 on display
    exif[0x8825] = {1: 'N', 2: (16.0, 3.0, 0.0)}            # GPS
    Image.new('RGB', (300, 200), (200, 10, 10)).save(src / 'IMG_0001.jpg', exif=exif)
    assert oe.cmd_prepare(src, 'test', 'Son Tra 06/12', data) == 0
    [out] = list((data / 'test/images').glob('*.jpg'))
    with Image.open(out) as im:
        assert im.size == (200, 300) and not dict(im.getexif())
    [row] = oe.load_manifest(data)
    assert row['session'] == 'Son Tra 06/12' and row['origin'] == 'own' and row['source_name'] == 'IMG_0001.jpg'
    oe.cmd_prepare(src, 'dev', 'Hoa Khanh 07/12', data)     # same photo again -> skipped as duplicate
    assert not list((data / 'dev/images').glob('*.jpg'))


def test_session_never_spans_dev_and_test(world, capsys):
    data, tmp = world
    src = tmp / 'more'; src.mkdir()
    Image.new('RGB', (480, 300), (10, 90, 10)).save(src / 'IMG_9.jpg')
    with pytest.raises(SystemExit, match='một session chỉ được nằm ở một phần'):
        oe.cmd_prepare(src, 'test', 'dev outing', data)              # this session already lives in dev/
    with pytest.raises(SystemExit, match='session'):
        oe.cmd_prepare(src, 'test', '  ', data)
    # hand edits are caught by check: a test image relabelled into a dev session, a file moved between splits
    rows = oe.load_manifest(data)
    test_image = image_of(data, 'test', 440).name
    for r in rows:
        if r['image'] == test_image:
            r['session'] = 'dev outing'
    oe.save_manifest(rows, data)
    moved = image_of(data, 'dev', 420)
    moved.rename(data / 'test/images' / moved.name)
    (data / 'dev/labels' / (moved.stem + '.txt')).rename(data / 'test/labels' / (moved.stem + '.txt'))
    assert oe.cmd_check(data) == 1
    out = capsys.readouterr().out
    assert 'có ảnh ở cả dev/ và test/' in out and 'ảnh bị chuyển thư mục bằng tay' in out
