"""Stage 3 class mapping: explicit map/drop, counted drops, both image policies, licence required."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('map_external_labels', ROOT / 'scripts/map_external_labels.py')
mx = importlib.util.module_from_spec(spec); spec.loader.exec_module(mx)
CLASSES = mx.target_classes()


def coco():
    cats = [{'id': 1, 'name': 'bottle'}, {'id': 2, 'name': 'litter'}, {'id': 3, 'name': 'bag'}]
    images = [{'id': i, 'file_name': f'set/{i}.jpg', 'width': 100, 'height': 100} for i in range(1, 5)]
    anns = [{'id': 1, 'image_id': 1, 'category_id': 1, 'bbox': [10, 10, 20, 40]},     # clean
            {'id': 2, 'image_id': 2, 'category_id': 3, 'bbox': [0, 0, 50, 50]},       # mixed: bag kept, litter dropped
            {'id': 3, 'image_id': 2, 'category_id': 2, 'bbox': [60, 60, 10, 10]},
            {'id': 4, 'image_id': 3, 'category_id': 2, 'bbox': [5, 5, 5, 5]}]          # only dropped; image 4 has none
    return {'categories': cats, 'images': images, 'annotations': anns}


def cfg(**over):
    base = {'dataset': 'fixture', 'source_url': 'https://example.org/x', 'license': 'CC BY 4.0',
            'map': {'bottle': 'bottle_jar', 'bag': 'bag_film_wrapper'}, 'drop': {'litter': 'generic class'}}
    return base | over


def write_map(tmp_path, data):
    path = tmp_path / 'map.yaml'
    path.write_text(json.dumps(data), encoding='utf-8')   # JSON is valid YAML
    return path


def test_counts_drops_and_both_policies():
    strict = mx.convert(coco(), cfg(), CLASSES, 'drop-image')
    r = strict['report']
    assert r['boxes'] == {'total': 4, 'mapped': 2, 'dropped': 2, 'invalid_geometry': 0}
    assert r['per_source_class']['litter'] == {'boxes': 2, 'to': None, 'drop_reason': 'generic class'}
    assert r['images'] == {'total': 4, 'negative': 1, 'clean': 1, 'with_dropped': 2, 'only_dropped': 1,
                                'kept_drop_image': 2, 'kept_drop_box': 3}
    assert set(strict['labels']) == {'set/1.jpg', 'set/4.jpg'}                      # mixed and litter-only images left out
    assert strict['labels']['set/1.jpg'] == [f"{CLASSES.index('bottle_jar')} 0.200000 0.300000 0.200000 0.400000"]
    assert strict['labels']['set/4.jpg'] == []                                      # a true negative stays
    loose = mx.convert(coco(), cfg(), CLASSES, 'drop-box')
    assert set(loose['labels']) == {'set/1.jpg', 'set/2.jpg', 'set/4.jpg'}
    assert loose['labels']['set/2.jpg'][0].startswith(str(CLASSES.index('bag_film_wrapper')))
    assert loose['report']['per_target_class']['bag_film_wrapper'] == 1


def test_undeclared_class_or_unclear_licence_stops(tmp_path):
    with pytest.raises(SystemExit, match="bag"):
        mx.convert(coco(), cfg(map={'bottle': 'bottle_jar'}), CLASSES)                # 'bag' not declared anywhere
    for bad in (cfg(license='unknown'), cfg(license=''), cfg(source_url='example.org'),
                cfg(map={'bottle': 'bottles'}), cfg(drop={'litter': ''}), cfg(drop={'litter': 'x', 'bottle': 'y'})):
        with pytest.raises(SystemExit):
            mx.load_map(write_map(tmp_path, bad), CLASSES)


def test_cli_writes_labels_and_report(tmp_path):
    ann = tmp_path / 'ann.json'; ann.write_text(json.dumps(coco()))
    out = tmp_path / 'out'
    assert mx.main(['--map', str(write_map(tmp_path, cfg())), '--annotations', str(ann), '--out', str(out)]) == 0
    assert (out / 'labels/set/1.txt').read_text().startswith('0 ') and not (out / 'labels/set/2.txt').exists()
    assert (out / 'classes.txt').read_text().split() == CLASSES
    assert json.loads((out / 'mapping_report.json').read_text())['boxes']['dropped'] == 2
    with pytest.raises(SystemExit):                                                    # never overwrite an export
        mx.main(['--map', str(write_map(tmp_path, cfg())), '--annotations', str(ann), '--out', str(out)])


def test_shipped_maps_cover_their_datasets():
    for name in ('taco', 'plitterstreet'):
        m = mx.load_map(ROOT / f'configs/label_maps/{name}.yaml', CLASSES)
        assert m['license'] == 'CC BY 4.0' and not set(m['map']) & set(m['drop'])
    taco = ROOT / 'data/raw/taco/annotations.json'
    if taco.exists():   # local data only: every TACO category is declared
        r = mx.convert(json.loads(taco.read_text()), mx.load_map(ROOT / 'configs/label_maps/taco.yaml', CLASSES), CLASSES)['report']
        assert r['boxes']['total'] == r['boxes']['mapped'] + r['boxes']['dropped']
