"""Schema-2 review workspaces (taxonomy v2): queue any image pool, verify, export.

Schema 1 (Task 03A) stays bound to the frozen waste_multisource_v3 train split.
Schema 2 serves plan v2: PlastOPol test candidates, Roboflow medical images,
licensed TACO train images. Purpose is fixed per workspace:
  train -> approved labels may be exported for training;
  test  -> approved labels may only be exported as a test set to be hash-locked.

Pool manifest (JSON list), one row per image, paths relative to the repo root:
  {"image": "data/...jpg", "sha256": "...", "source": "plastopol", "license": "CC BY 4.0",
   "session_id": "...", "hint_boxes": [{"box": [x1, y1, x2, y2], "raw_label": "litter"}]}
hint_boxes are existing human boxes of the source dataset (geometry only, class unset).
"""
from collections import Counter
from copy import deepcopy
import hmac
from pathlib import Path
import secrets
import shutil

import yaml
from PIL import Image, ImageOps

from .common import REPO_ROOT, content_hash, contained, load_taxonomy, read_json, sha256, valid_box, write_json

PURPOSES = ('train', 'test')


def image_size(path):
    with Image.open(path) as image:
        return list(ImageOps.exif_transpose(image).size)


def prepare_pool(manifest_path, workspace, purpose, taxonomy_path=None, name=None):
    if purpose not in PURPOSES:
        raise ValueError('purpose phải là train hoặc test')
    workspace = Path(workspace).resolve()
    if workspace.exists() or workspace.is_relative_to(REPO_ROOT / 'configs'):
        raise ValueError('Chọn workspace mới')
    taxonomy = load_taxonomy(taxonomy_path or REPO_ROOT / 'configs/taxonomy_v2.yaml')
    manifest_path = Path(manifest_path).resolve()
    rows = read_json(manifest_path)
    if not isinstance(rows, list) or not rows or len(rows) > 5000:
        raise ValueError('Pool manifest rỗng hoặc quá lớn')
    items, identities = [], set()
    for row in rows:
        path = contained(REPO_ROOT, row['image'])
        digest = sha256(path)
        if digest != row['sha256']:
            raise ValueError('Ảnh không khớp SHA-256 trong manifest: ' + row['image'])
        if digest in identities:
            raise ValueError('Ảnh trùng SHA-256 trong pool: ' + row['image'])
        identities.add(digest)
        width, height = image_size(path)
        hints = []
        for index, hint in enumerate(row.get('hint_boxes') or []):
            if not valid_box(hint.get('box'), width, height):
                raise ValueError(f"Hint box sai ở {row['image']}")
            hints.append({'kind': 'object', 'class_id': None, 'class_name': None, 'box': list(map(float, hint['box'])),
                          'confidence': None, 'origin': 'original', 'original_index': index,
                          'raw_label': str(hint.get('raw_label', ''))[:200], 'material': None,
                          'food_residue': None, 'battery_visible': False})
        source = {'image': row['image'], 'image_sha256': digest, 'width': width, 'height': height,
                  'source': str(row['source']), 'license': row.get('license'), 'session_id': row.get('session_id'),
                  'flags': list(row.get('flags', [])), 'provenance': row.get('provenance', {})}
        items.append((digest[:20], source, hints))
    if len({i[0] for i in items}) != len(items):
        raise ValueError('Image ID collision')
    workspace.mkdir(parents=True)
    write_json(workspace / 'pool_manifest.json', rows)
    cfg = {'schema_version': 2, 'created_at': _now(), 'name': name or workspace.name, 'purpose': purpose,
           'taxonomy': taxonomy['names'], 'taxonomy_labels_vi': taxonomy['labels_vi'],
           'taxonomy_path': str(Path(taxonomy['path']).relative_to(REPO_ROOT)), 'taxonomy_sha256': taxonomy['sha256'],
           'pool_manifest_source': str(manifest_path.relative_to(REPO_ROOT)) if manifest_path.is_relative_to(REPO_ROOT) else str(manifest_path),
           'pool_manifest_sha256': content_hash(rows), 'image_ids': [i[0] for i in items],
           'test_only': False, 'teacher_execution': 'not_run'}
    write_json(workspace / 'workspace.json', cfg)
    (workspace / 'review.key').write_text(secrets.token_hex(32))
    for image_id, source, hints in items:
        record = {'schema_version': 2, 'image_id': image_id, 'source': source, 'revision': 0, 'status': 'pending',
                  'original_boxes': hints, 'teacher': None, 'draft_boxes': deepcopy(hints), 'issues': [],
                  'review': None, 'approval_signature': None,
                  'history': [{'event': f'queued_{purpose}_image', 'at': _now()}]}
        write_json(workspace / 'items' / (image_id + '.json'), record)
    return {'workspace': str(workspace), 'purpose': purpose, 'images': len(items),
            'sources': dict(Counter(s['source'] for _, s, _ in items)),
            'hint_boxes': sum(len(h) for _, _, h in items), 'taxonomy_sha256': taxonomy['sha256']}


def verify_pool_config(workspace, cfg):
    taxonomy = load_taxonomy(REPO_ROOT / cfg['taxonomy_path'])
    if taxonomy['sha256'] != cfg['taxonomy_sha256'] or taxonomy['names'] != cfg['taxonomy']:
        raise ValueError('Taxonomy đã đổi sau khi tạo workspace; tạo workspace/phiên bản mới')
    if content_hash(read_json(Path(workspace) / 'pool_manifest.json')) != cfg['pool_manifest_sha256']:
        raise ValueError('Pool manifest trong workspace bị sửa')
    if cfg['purpose'] not in PURPOSES:
        raise ValueError('purpose không hợp lệ')
    return taxonomy


def verify_pool_item(workspace, cfg, record):
    source = record['source']
    path = contained(REPO_ROOT, source['image'])
    if not path.is_file() or sha256(path) != source['image_sha256'] or record['image_id'] != source['image_sha256'][:20]:
        raise ValueError('Ảnh nguồn đã đổi hash; không tiếp tục review/export')
    if image_size(path) != [source['width'], source['height']]:
        raise ValueError('Kích thước ảnh nguồn không khớp')
    if record['image_id'] not in cfg['image_ids']:
        raise ValueError('Ảnh không thuộc workspace')
    # Original (hint) boxes must still equal the hash-pinned pool manifest.
    row = next((r for r in read_json(Path(workspace) / 'pool_manifest.json') if r['sha256'] == source['image_sha256']), None)
    expected = [(list(map(float, h['box'])), str(h.get('raw_label', ''))[:200]) for h in (row or {}).get('hint_boxes') or []]
    actual = [(b['box'], b['raw_label']) for b in record['original_boxes']]
    if row is None or expected != actual or any(b['origin'] != 'original' or b['class_id'] is not None for b in record['original_boxes']):
        raise ValueError('Box gốc trong review đã bị sửa; chỉ được sửa draft')
    return path


def export_pool(workspace, output, signature_fn, get_item_fn):
    """Approved items only; YOLO labels for object boxes + per-box attributes sidecar."""
    workspace = Path(workspace).resolve()
    output = Path(output).resolve()
    cfg = read_json(workspace / 'workspace.json')
    verify_pool_config(workspace, cfg)
    if output.exists() or output.is_relative_to(workspace):
        raise ValueError('Export phải là thư mục mới, ngoài workspace')
    split = cfg['purpose']
    approved = []
    for image_id in cfg['image_ids']:
        record = get_item_fn(workspace, image_id)
        if record['status'] != 'approved':
            continue
        if not record.get('approval_signature') or not hmac.compare_digest(signature_fn(workspace, record), record['approval_signature']):
            raise ValueError('Nhãn sau duyệt bị sửa hoặc thiếu dấu duyệt; cần review lại')
        from .review import validate_draft_v2
        validate_draft_v2(record['draft_boxes'], record['source']['width'], record['source']['height'], cfg['taxonomy'], strict=True)
        approved.append(record)
    if not approved:
        raise ValueError('Chưa có ảnh đã duyệt')
    exported = []
    try:
        for record in approved:
            source = record['source']
            src = contained(REPO_ROOT, source['image'])
            image = output / 'images' / split / (record['image_id'] + src.suffix.lower())
            image.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(src) as raw:  # labels are in EXIF-oriented pixels: bake any rotation in
                upright = raw.getexif().get(0x0112, 1) == 1
                if upright and src.suffix.lower() in ('.jpg', '.jpeg', '.png'):
                    shutil.copyfile(src, image)  # byte-identical, keeps the source hash traceable
                else:
                    ImageOps.exif_transpose(raw).convert('RGB').save(image.with_suffix('.jpg'), quality=95)
                    image = image.with_suffix('.jpg')
            label = output / 'labels' / split / (record['image_id'] + '.txt')
            label.parent.mkdir(parents=True, exist_ok=True)
            lines, objects, ignores = [], [], []
            for box in record['draft_boxes']:
                x1, y1, x2, y2 = box['box']
                if box.get('kind', 'object') == 'ignore':
                    ignores.append(box['box'])
                    continue
                w, h = source['width'], source['height']
                lines.append(f"{box['class_id']} {(x1 + x2) / 2 / w:.10f} {(y1 + y2) / 2 / h:.10f} {(x2 - x1) / w:.10f} {(y2 - y1) / h:.10f}")
                objects.append({k: box.get(k) for k in ('class_id', 'class_name', 'box', 'material', 'food_residue', 'battery_visible', 'origin')})
            label.write_text('\n'.join(lines) + ('\n' if lines else ''))
            attributes = output / 'attributes' / split / (record['image_id'] + '.json')
            write_json(attributes, {'image_id': record['image_id'], 'objects': objects, 'ignore_regions': ignores,
                                    'source': source, 'review': record['review'], 'revision': record['revision']})
            exported.append({'image_id': record['image_id'], 'image_sha256': sha256(image), 'label_sha256': sha256(label),
                             'attributes_sha256': sha256(attributes), 'source_image_sha256': source['image_sha256'],
                             'source': source['source'], 'license': source['license'], 'session_id': source['session_id'],
                             'approval_signature': record['approval_signature']})
        (output / 'dataset.yaml').write_text(yaml.safe_dump(
            {'path': output.as_posix(), split: f'images/{split}', 'names': dict(enumerate(cfg['taxonomy']))},
            allow_unicode=True, sort_keys=False))
        write_json(output / 'export_manifest.json', {
            'schema_version': 2, 'created_at': _now(), 'workspace': cfg['name'], 'purpose': split,
            'training_allowed': split == 'train', 'taxonomy_sha256': cfg['taxonomy_sha256'],
            'pool_manifest_sha256': cfg['pool_manifest_sha256'], 'images': len(exported), 'items': exported,
            'next_step': 'eval/run_eval.py lock --data dataset.yaml --split test' if split == 'test' else 'train'})
    except Exception:
        write_json(output / 'EXPORT_INCOMPLETE.json', {'training_allowed': False})
        raise
    return {'output': str(output), 'purpose': split, 'images': len(exported)}


def _now():
    from .review import now
    return now()
