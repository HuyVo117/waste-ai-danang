import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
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
