"""Build waste_multisource_v5 and the locked close-up test set closeup_test_v1 (plan: docs/KE_HOACH_CAI_TIEN_DETECTOR.md).

v5 train = v4 train (WaRP, licensed TACO, pLitterStreet, street negatives)
         + TACO train images a second time (only close-range source covering all 9 groups)
         + ~800 Drinking Waste images (Kaggle arkadiyhacks/drinking-waste-classification, CC0; phone photos)
v5 val   = 10% of the v4 train per source: used ONLY to pick the checkpoint / early-stop. The locked sets
           (smoke_v3_val, plitter_test_v1, closeup_test_v1) are never used for selection.

Drinking Waste numbers consecutive shots of the same object, so closeup_test_v1 takes one contiguous number
block per class, and GUARD numbers on each side of a block are used nowhere. Every new image is also
dHash-checked (4 rotations, Hamming <= 4) against every locked image and the test block.
Class map: AluCan -> can; Glass, HDPEM, PET -> bottle_jar. The 48 "mix" images are not used.

  backend/.venv-linux/bin/python scripts/build_waste_multisource_v5.py
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
V4 = ROOT / 'data/processed/waste_multisource_v4'
OUT = ROOT / 'data/processed/waste_multisource_v5'
CLOSEUP = ROOT / 'data/processed/closeup_test_v1'
DW = ROOT / 'data/raw/drinking_waste/extracted/Images_of_Waste/YOLO_imgs'
DW_ZIP_SHA256 = '2231be78c398a8606b29399ccc8797be0586d5c4894d610d4ff5e84494dd1449'
NAMES = ['bottle_jar', 'can', 'cup', 'carton', 'cap_lid', 'bag_film_wrapper', 'paper', 'cigarette', 'other_litter']
DW_CLASSES = {'AluCan': ('can', 300), 'PET': ('bottle_jar', 200), 'Glass': ('bottle_jar', 150), 'HDPEM': ('bottle_jar', 150)}
DW_SOURCE_ID = {'0': 'can', '1': 'bottle_jar', '2': 'bottle_jar', '3': 'bottle_jar'}   # labels.txt: AluCan, Glass, HDPEM, PET
TEST_BLOCK, GUARD, SELECT_FRACTION = 40, 30, 0.10


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dhash(image: Image.Image) -> int:
    px = list(image.convert('L').resize((9, 8)).get_flattened_data())
    return sum((px[y * 9 + x] > px[y * 9 + x + 1]) << (y * 8 + x) for y in range(8) for x in range(8))


def rotations(image: Image.Image) -> list[int]:
    return [dhash(image.rotate(a, expand=True)) for a in (0, 90, 180, 270)]


class Known:
    def __init__(self):
        self.hashes: list[int] = []

    def near(self, hashes: list[int]) -> bool:
        if not self.hashes:
            return False
        arr = np.array(self.hashes, dtype=np.uint64)
        return any(int(np.bitwise_count(arr ^ np.uint64(h)).min()) <= 4 for h in hashes)

    def add(self, image: Image.Image):
        self.hashes.append(dhash(image))


def yaml_text(root: Path, train: str, val: str, test: str) -> str:
    lines = [f'path: "{root.as_posix()}"', f'train: {train}', f'val: {val}', f'test: {test}', 'names:']
    return '\n'.join(lines + [f'  {i}: {n}' for i, n in enumerate(NAMES)]) + '\n'


def upright(path: Path) -> bool:
    """Labels were drawn on stored pixels; skip the one image whose EXIF asks for a rotation."""
    with Image.open(path) as image:
        return image.getexif().get(274, 1) == 1


def dw_label(src: Path) -> str:
    rows = []
    for line in src.read_text().splitlines():
        if line.strip():
            c, *xywh = line.split()
            rows.append(' '.join([str(NAMES.index(DW_SOURCE_ID[c]))] + xywh))
    return '\n'.join(rows) + '\n'


def main():
    if OUT.exists() or CLOSEUP.exists():
        raise SystemExit('Use a fresh dataset version')
    zip_path = ROOT / 'data/raw/drinking_waste/drinking-waste-classification.zip'
    assert sha256(zip_path) == DW_ZIP_SHA256, 'Drinking Waste zip changed since download'
    rng = random.Random(42)
    counts = Counter()

    # Every locked evaluation image: exact hash and dHash.
    locked_sha, known = set(), Known()
    for lock in sorted((ROOT / 'eval/locks').glob('*.lock')):
        for item in json.loads(lock.read_text()).get('items', []):
            locked_sha.add(item['image_sha256'])
            if (ROOT / item['image']).is_file():
                with Image.open(ROOT / item['image']) as image:
                    known.add(ImageOps.exif_transpose(image))
    counts['locked_images_known'] = len(known.hashes)

    # 1. v4 train rows: 90% train, 10% checkpoint-selection val, per source.
    manifest = []
    v4_train = [r for r in json.loads((V4 / 'manifest.json').read_text()) if r['split'] == 'train']
    by_source: dict[str, list] = {}
    for row in v4_train:
        by_source.setdefault(row['source'], []).append(row)
    for source, rows in sorted(by_source.items()):
        rows = sorted(rows, key=lambda r: r['image_file'])
        rng.shuffle(rows)
        n_select = max(1, round(SELECT_FRACTION * len(rows)))
        for i, row in enumerate(rows):
            if row['sha256'] in locked_sha:
                counts['v4_dropped_locked'] += 1
                continue
            split = 'val' if i < n_select else 'train'
            new = dict(row, split=split)
            for key in ('image_file', 'label_file'):
                new[key] = row[key].replace('/train/', f'/{split}/', 1)
                (OUT / new[key]).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(V4 / row[key], OUT / new[key])
            manifest.append(new)
            counts[f'v4_{source}:{split}'] += 1
            if split == 'train' and source == 'hf_taco':   # second copy: oversampling
                dup = dict(new, oversampled_copy=True)
                for key in ('image_file', 'label_file'):
                    p = Path(new[key])
                    dup[key] = (p.parent / ('dup_' + p.name)).as_posix()
                    shutil.copy2(OUT / new[key], OUT / dup[key])
                manifest.append(dup)
                counts['hf_taco:train_oversampled_copy'] += 1

    # 2. Drinking Waste: one contiguous test block per class, guard band, then a spread train sample.
    test_rows = []
    def num(p: Path) -> int:
        return int(re.sub(r'\D', '', p.stem))
    pools = {}
    for cls in DW_CLASSES:   # all test blocks first, so every train image is checked against all of them
        files = sorted((p for p in DW.glob(f'{cls}*.jpg') if p.with_suffix('.txt').is_file() and upright(p)), key=num)
        start = rng.randrange(GUARD, len(files) - TEST_BLOCK - GUARD)
        test_files = files[start:start + TEST_BLOCK]
        excluded = set(files[start - GUARD:start + TEST_BLOCK + GUARD])
        pools[cls] = [p for p in files if p not in excluded]
        counts[f'dw_{cls}:guard_unused'] += len(excluded) - len(test_files)
        for p in test_files:
            with Image.open(p) as image:
                image = ImageOps.exif_transpose(image).convert('RGB')
                target_img = CLOSEUP / 'images/test' / f'dw_{p.stem.replace(",", "")}.jpg'
                target_img.parent.mkdir(parents=True, exist_ok=True)
                image.save(target_img, 'JPEG', quality=95)
                known.add(image)
            label = CLOSEUP / 'labels/test' / (target_img.stem + '.txt')
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text(dw_label(p.with_suffix('.txt')))
            test_rows.append({'split': 'test', 'source': 'drinking_waste', 'source_file': p.name, 'source_license': 'CC0',
                              'image_file': target_img.relative_to(CLOSEUP).as_posix(),
                              'label_file': label.relative_to(CLOSEUP).as_posix(), 'sha256': sha256(target_img)})
            counts[f'dw_{cls}:closeup_test'] += 1
    for cls, (target, n_train) in DW_CLASSES.items():
        pool = pools[cls]
        step = len(pool) / n_train   # evenly spaced over the numbering: many different objects, few repeats
        for p in [pool[int(i * step)] for i in range(n_train)]:
            with Image.open(p) as image:
                image = ImageOps.exif_transpose(image).convert('RGB')
                hashes = rotations(image)
                if known.near(hashes):
                    counts[f'dw_{cls}:dropped_near_duplicate'] += 1
                    continue
                target_img = OUT / 'images/train' / f'dw_{p.stem.replace(",", "")}.jpg'
                image.save(target_img, 'JPEG', quality=95)
            if sha256(target_img) in locked_sha:
                target_img.unlink()
                counts[f'dw_{cls}:dropped_locked'] += 1
                continue
            label = OUT / 'labels/train' / (target_img.stem + '.txt')
            label.write_text(dw_label(p.with_suffix('.txt')))
            manifest.append({'split': 'train', 'source': 'drinking_waste', 'source_file': p.name, 'source_license': 'CC0',
                             'image_file': target_img.relative_to(OUT).as_posix(), 'label_file': label.relative_to(OUT).as_posix(),
                             'sha256': sha256(target_img)})
            counts[f'dw_{cls}:train'] += 1

    limitations = [
        'val = 10% of the v4 train per source, used only for checkpoint selection; report on the locked sets',
        'TACO train images appear twice (oversampling)',
        'Drinking Waste covers only bottle_jar and can; closeup_test_v1 measures only those two groups',
        'closeup_test_v1 shares the source (photographer, places) with the Drinking Waste train images; '
        'contiguous blocks + guard bands keep the same physical objects apart, dHash removes near-duplicates',
        'No Da Nang images; vn_selfshot_test is still empty',
    ]
    for out, rows, splits in ((OUT, manifest, ('train', 'val')), (CLOSEUP, test_rows, ('test',))):
        (out / 'manifest.json').write_text(json.dumps(rows, indent=1))
        audit = {'image_counts': {s: sum(r['split'] == s for r in rows) for s in splits},
                 'by_source_split': dict(Counter(f"{r['source']}:{r['split']}" for r in rows)),
                 'build_counts': dict(counts), 'limitations': limitations}
        (out / 'audit.json').write_text(json.dumps(audit, indent=1))
    (OUT / 'dataset.yaml').write_text(yaml_text(OUT, 'images/train', 'images/val', 'images/val'))
    (CLOSEUP / 'dataset.yaml').write_text(yaml_text(CLOSEUP, 'images/test', 'images/test', 'images/test'))
    print(json.dumps({'counts': dict(counts), 'v5': {s: sum(r['split'] == s for r in manifest) for s in ('train', 'val')},
                      'closeup_test': len(test_rows)}, indent=1))


if __name__ == '__main__':
    main()
