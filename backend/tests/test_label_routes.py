"""Hand-labelling page API: save/read YOLO labels, validation, path safety, locked sets read-only."""
import json

import pytest
from PIL import Image

from backend.app import label_routes
from backend.tests.test_api_contract import api_client  # noqa: F401  (fixture)


@pytest.fixture
def pool(tmp_path, monkeypatch):
    data = tmp_path / 'data'
    images = data / 'train_pool/train/images'
    images.mkdir(parents=True)
    (data / 'train_pool/classes.txt').write_text('bottle_jar\ncan\n')
    for name in ('a.jpg', 'b.jpg'):
        Image.new('RGB', (200, 100)).save(images / name)
    monkeypatch.setattr(label_routes, 'DATA', data)
    monkeypatch.setattr(label_routes, 'LOCKS', tmp_path / 'locks')
    return data, tmp_path


def test_save_and_read_back_yolo_labels(api_client, pool):  # noqa: F811
    data, _ = pool
    sets = api_client.get('/api/label/sets').json()['sets']
    assert sets == [{'id': 'train_pool/train', 'classes': ['bottle_jar', 'can'], 'images': 2, 'labeled': 0}]
    base = '/api/label/sets/train_pool/train/images'
    assert api_client.get(f'{base}/a.jpg/labels').json() == {'name': 'a.jpg', 'width': 200, 'height': 100, 'labeled': False,
                                                                  'boxes': [], 'locked_by': None}
    r = api_client.put(f'{base}/a.jpg/labels', json={'boxes': [{'cls': 1, 'box': [0.1, 0.2, 0.5, 0.6]}], 'labeler': 'Huy'})
    assert r.status_code == 200 and r.json()['boxes'] == 1
    assert (data / 'train_pool/train/labels/a.txt').read_text() == '1 0.300000 0.400000 0.400000 0.400000\n'
    back = api_client.get(f'{base}/a.jpg/labels').json()['boxes'][0]
    assert back['cls'] == 1 and back['box'] == pytest.approx([0.1, 0.2, 0.5, 0.6])
    assert api_client.put(f'{base}/b.jpg/labels', json={'boxes': [], 'labeler': 'Huy'}).status_code == 200   # no object
    assert (data / 'train_pool/train/labels/b.txt').read_text() == ''
    listed = api_client.get(base).json()['images']
    assert [(i['name'], i['labeled'], i['boxes']) for i in listed] == [('a.jpg', True, 1), ('b.jpg', True, 0)]
    assert json.loads((data / 'train_pool/train/label_log.jsonl').read_text().splitlines()[0])['labeler'] == 'Huy'


def test_rejects_bad_input_and_paths(api_client, pool):  # noqa: F811
    base = '/api/label/sets/train_pool/train/images'
    for body in ({'boxes': [{'cls': 0, 'box': [0.5, 0.2, 0.1, 0.6]}], 'labeler': 'x'},     # x2 < x1
                 {'boxes': [{'cls': 0, 'box': [0, 0, 1.2, 0.5]}], 'labeler': 'x'},        # outside the image
                 {'boxes': [], 'labeler': ''}):
        assert api_client.put(f'{base}/a.jpg/labels', json=body).status_code == 422
    assert api_client.put(f'{base}/a.jpg/labels', json={'boxes': [{'cls': 5, 'box': [0, 0, .5, .5]}], 'labeler': 'x'}).status_code == 400
    assert api_client.get(f'{base}/..%2Fclasses.txt/labels').status_code == 404
    assert api_client.get('/api/label/sets/train_pool/../images').status_code == 404
    assert api_client.get(f'{base}/missing.jpg/file').status_code == 404


def test_locked_images_are_read_only(api_client, pool):  # noqa: F811
    data, tmp = pool
    (tmp / 'locks').mkdir()
    image = data / 'train_pool/train/images/a.jpg'
    (tmp / 'locks/x.lock').write_text(json.dumps({'name': 'vn_selfshot_test_v1', 'items': [{'image': str(image)}]}))
    base = '/api/label/sets/train_pool/train/images'
    assert api_client.get(f'{base}/a.jpg/labels').json()['locked_by'] == 'vn_selfshot_test_v1'
    r = api_client.put(f'{base}/a.jpg/labels', json={'boxes': [], 'labeler': 'x'})
    assert r.status_code == 409 and not (data / 'train_pool/train/labels/a.txt').exists()
