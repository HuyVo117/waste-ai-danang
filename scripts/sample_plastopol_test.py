"""Select the PlastOPol images for test_cross_v1 (plan v2, section 6) and write a pool manifest.

Source: Zenodo record 5829156 (PlastOPol v1.0, CC BY 4.0), PlastOpol_oneclass.zip,
MD5 b5648f444ae79a9566adf23f0786e402, extracted to data/raw/plastopol/extracted/.

Rules:
  * candidates = the dataset's own official test split (plastopol_test.json, 484 images);
    the official train_val part stays free for later training / N4 active learning;
  * order = sorted file names shuffled with random.Random(seed); take images in that order;
  * skip a candidate that is a near-duplicate (dual dHash, 4 rotations, Hamming <= 4 on both)
    of any other locally stored image (data/processed, data/raw except PlastOPol itself,
    data/quarantine: all training sets of every model version) or of an image already
    selected, so the set really measures a different source;
  * PlastOPol train_val images near-duplicate to a selected image are listed in the
    provenance file as `exclude_from_training` (N4 must not train on them).
Hint boxes = the source's single-class 'Trash' boxes (COCO xywh -> xyxy pixels; all
images have EXIF orientation 1, checked here). Reviewers assign the 11 groups.

Usage (repo root):
  backend/.venv-linux/bin/python scripts/sample_plastopol_test.py --n 200 --seed 42
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from dedupe_roboflow_medical import dhashes  # noqa: E402

SRC = 'data/raw/plastopol/extracted'
ZIP_MD5 = 'b5648f444ae79a9566adf23f0786e402'
LICENSE = 'CC BY 4.0'
RECORD = 'https://zenodo.org/records/5829156'
# Every other image dataset stored locally (training sets of all model versions, raw downloads,
# quarantined files), so the test set is a genuinely different source.
REFERENCE_DIRS = ('data/processed', 'data/raw', 'data/quarantine')
IMAGE_EXT = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')
MAX_DIST = 4


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes(path: Path, require_upright=False):
    with Image.open(path) as image:
        if require_upright and image.getexif().get(0x0112, 1) != 1:
            raise ValueError(f'{path} có EXIF orientation; cần đổi tọa độ box trước')
        image.draft('L', (128, 128))  # fast JPEG decode; dHash only needs a thumbnail
        return dhashes(ImageOps.exif_transpose(image).convert('L'))


def near(a, b) -> bool:
    """a: hashes of image A (rotation 0 used), b: all 4 rotations of image B."""
    h, v = a[0]
    return any(bin(h ^ bh).count('1') <= MAX_DIST and bin(v ^ bv).count('1') <= MAX_DIST for bh, bv in b)


def index(paths, require_upright=False):
    out = {}
    for k, p in enumerate(paths):
        out[p] = hashes(p, require_upright)
        if (k + 1) % 500 == 0:
            print(f'  hashed {k + 1}/{len(paths)}', file=sys.stderr)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', type=Path, default=ROOT / 'manifests/plastopol_test_cross_sample200_seed42.json')
    ap.add_argument('--provenance', type=Path, default=ROOT / 'docs/provenance/plastopol_test_cross_v1_selection.json')
    a = ap.parse_args(argv)

    src = ROOT / SRC
    ann = src / 'annotations/annotations'
    full = json.loads((ann / 'full_plastopol.json').read_text())
    test = json.loads((ann / 'plastopol_test.json').read_text())
    train_val = json.loads((ann / 'plastopol_train_val.json').read_text())
    test_names = {im['file_name'] for im in test['images']}
    if test_names & {im['file_name'] for im in train_val['images']}:
        raise SystemExit('PlastOPol test và train_val chồng nhau')
    boxes = {}
    for x in full['annotations']:
        boxes.setdefault(x['image_id'], []).append(x)
    images = {im['file_name']: im for im in full['images']}

    print('Hashing reference images ...', file=sys.stderr)
    train_paths = sorted(p for d in REFERENCE_DIRS for p in (ROOT / d).rglob('*')
                         if p.is_file() and p.suffix.lower() in IMAGE_EXT and not p.is_relative_to(src.parent))
    train_h = index(train_paths)
    print('Hashing PlastOPol ...', file=sys.stderr)
    pl_h = index([src / 'images' / name for name in sorted(images)], require_upright=True)

    order = sorted(test_names)
    random.Random(a.seed).shuffle(order)
    chosen, skipped = [], []
    for name in order:
        if len(chosen) == a.n:
            break
        h = pl_h[src / 'images' / name]
        hit = next((str(p.relative_to(ROOT)) for p, t in train_h.items() if near(h, t)), None)
        if hit:
            skipped.append({'file_name': name, 'reason': 'near_duplicate_of_local_reference_image', 'match': hit})
            continue
        twin = next((c for c in chosen if near(h, pl_h[src / 'images' / c])), None)
        if twin:
            skipped.append({'file_name': name, 'reason': 'near_duplicate_of_selected', 'match': twin})
            continue
        chosen.append(name)
    if len(chosen) < a.n:
        raise SystemExit(f'Chỉ chọn được {len(chosen)} ảnh')

    rows = []
    for name in chosen:
        im = images[name]
        path = src / 'images' / name
        with Image.open(path) as image:
            if image.size != (im['width'], im['height']):
                raise SystemExit(f'Kích thước {name} không khớp annotation')
        hints = []
        for x in sorted(boxes.get(im['id'], []), key=lambda x: x['id']):
            bx, by, bw, bh = x['bbox']
            x2, y2 = min(bx + bw, im['width']), min(by + bh, im['height'])
            hints.append({'box': [float(bx), float(by), float(x2), float(y2)], 'raw_label': 'Trash'})
        rows.append({'image': path.relative_to(ROOT).as_posix(), 'sha256': sha256(path), 'source': 'plastopol',
                     'license': LICENSE, 'session_id': None, 'hint_boxes': hints,
                     'provenance': {'record': RECORD, 'file_name': name, 'coco_image_id': im['id'],
                                    'official_split': 'test'}})

    exclude = sorted({tv['file_name'] for tv in train_val['images']
                      for c in chosen if near(pl_h[src / 'images' / tv['file_name']], pl_h[src / 'images' / c])})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    manifest_sha = sha256(a.out)
    a.provenance.write_text(json.dumps({
        'dataset': 'PlastOPol v1.0', 'record': RECORD, 'doi': '10.5281/zenodo.5829156', 'license': LICENSE,
        'archive': {'name': 'PlastOpol_oneclass.zip', 'bytes': 7709841780, 'md5': ZIP_MD5, 'md5_verified': True},
        'images_total': len(images), 'official_test_images': len(test_names), 'category': 'Trash (single class)',
        'exif_orientation': 'all 1 (checked)', 'purpose': 'test_cross_v1 candidates (report only, never training)',
        'selection': {'candidates': 'plastopol_test.json', 'seed': a.seed, 'n': a.n, 'rng': 'random.Random(seed).shuffle(sorted(file_names))',
                      'near_duplicate_rule': f'dual dHash, 4 rotations, Hamming <= {MAX_DIST}',
                      'reference_dirs_checked': list(REFERENCE_DIRS), 'excluded_from_reference': SRC.rsplit('/', 1)[0],
                      'reference_images_checked': len(train_h)},
        'selected': len(chosen), 'hint_boxes': sum(len(r['hint_boxes']) for r in rows),
        'skipped': skipped, 'exclude_from_training': exclude,
        'manifest': str(a.out.relative_to(ROOT)), 'manifest_sha256': manifest_sha,
        'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    }, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'selected': len(chosen), 'hint_boxes': sum(len(r['hint_boxes']) for r in rows),
                      'skipped': len(skipped), 'exclude_from_training': len(exclude), 'manifest_sha256': manifest_sha},
                     ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
