import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_waste_multisource_v7 as v7  # noqa: E402
from build_waste_multisource_v7 import group_key, split_groups  # noqa: E402


def test_group_keys_keep_neighbouring_frames_together():
    a = group_key('kaggle_warp', 'warp_Monitoring_photo1_04-Mar_03-15-31.jpg')
    b = group_key('kaggle_warp', 'warp_Monitoring_photo1_04-Mar_03-15-39.jpg')
    c = group_key('kaggle_warp', 'warp_Monitoring_photo1_04-Mar_04-15-39.jpg')
    assert a == b != c
    assert group_key('plitterstreet', 'plitter_Chiangrai_2021_GH010101_251.jpg') == \
        group_key('plitterstreet', 'plitter_Chiangrai_2021_GH010101_239.jpg')
    assert group_key('train_pool_2', 'x.jpg', 'S1', 'own') == group_key('train_pool_2', 'y.jpg', 'S1', 'own')
    assert group_key('train_pool_2', 'x.jpg', 'GD paper', 'external') != group_key('train_pool_2', 'y.jpg', 'GD paper', 'external')


def test_split_never_puts_one_group_on_both_sides():
    rows = [{'source': 'plitterstreet', 'group': f'plitter:v{i % 7}'} for i in range(70)]
    rows += [{'source': 'train_pool_3', 'group': f'train_pool_3:{i}'} for i in range(40)]
    split_groups(rows, random.Random(42))
    sides = {}
    for r in rows:
        sides.setdefault(r['group'], set()).add(r['split'])
    assert all(len(s) == 1 for s in sides.values())
    assert any(r['split'] == 'val' for r in rows if r['source'] == 'plitterstreet')
    assert any(r['split'] == 'val' for r in rows if r['source'] == 'train_pool_3')


def test_relabel_foam_only_matching_boxes():
    text = '8 0.5 0.5 0.2 0.2\n2 0.1 0.1 0.05 0.05\n'
    out, n = v7.relabel_foam(text, [[0.5, 0.5, 0.2, 0.2]])
    assert n == 1
    assert out == '9 0.5 0.5 0.2 0.2\n2 0.1 0.1 0.05 0.05\n'
    assert v7.NAMES[9:] == ['styrofoam', 'medical']


def test_thin_pool_keeps_rare_classes(tmp_path):
    rows = []
    for i, text in enumerate(['0 0.5 0.5 0.1 0.1\n'] * 50 + ['2 0.5 0.5 0.1 0.1\n'] * 5 + ['']):
        lab = tmp_path / f'{i}.txt'; lab.write_text(text); rows.append({'src_label': lab})
    kept = v7.thin_pool(rows, 0.5, random.Random(0))
    assert all(r in kept for r in rows[50:])          # cups and the empty (negative) label stay
    assert 10 < sum(r in kept for r in rows[:50]) < 40
