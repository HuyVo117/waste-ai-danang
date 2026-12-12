"""Build waste_multisource_v4 = v3 minus licence-quarantined TACO images + pLitterStreet street images.

- v3 rows are copied unchanged except those in data/quarantine/license_missing_v1/exclusions.json
  (the rule says downstream scripts filter them; the current model was trained before the rule).
- pLitterStreet (CC BY 4.0, roadside litter in Thailand / Sri Lanka / Mekong) goes through the strict
  mapping configs/label_maps/plitterstreet.yaml, drop-image policy. Its train+val images go to OUR train
  only; images without any box are left out (in a litter dataset they are more likely unlabelled than clean).
- pLitterStreet's own test split becomes a separate evaluation set data/processed/plitterstreet_test_v1
  (lock it with eval/run_eval.py lock), never trained on.
- Images are re-encoded without EXIF in stored-pixel orientation (the COCO width/height must match),
  longest side capped at 1280 px; YOLO labels are normalised, so they do not change.

Needs scripts/fetch_plitterstreet_images.py to have fetched the images first.
  backend/.venv-linux/bin/python scripts/build_waste_multisource_v4.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / 'data/processed/waste_multisource_v3'
OUT = ROOT / 'data/processed/waste_multisource_v4'
TEST_OUT = ROOT / 'data/processed/plitterstreet_test_v1'
EXCLUSIONS = ROOT / 'data/quarantine/license_missing_v1/exclusions.json'
PLITTER = ROOT / 'data/raw/plitterstreet'
ANNOTATIONS = PLITTER / 'extracted/annotations/10_class_splits'
MAX_SIDE = 1280


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def yaml_text(root: Path, names: list[str], train: str, val: str, test: str) -> str:
    lines = [f'path: "{root.as_posix()}"', f'train: {train}', f'val: {val}', f'test: {test}', 'names:']
    return '\n'.join(lines + [f'  {i}: {n}' for i, n in enumerate(names)]) + '\n'


def plitter_split(split: str, out: Path, dest_split: str, prefix: str, counts: Counter) -> list[dict]:
    """Map one pLitterStreet split, copy its non-empty images into out/images/<dest_split>."""
    coco = json.loads((ANNOTATIONS / f'annotations_{split}.json').read_text())
    size = {im['file_name']: (im['width'], im['height']) for im in coco['images']}
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(ROOT / 'scripts/map_external_labels.py'), '--map',
                        str(ROOT / 'configs/label_maps/plitterstreet.yaml'), '--annotations',
                        str(ANNOTATIONS / f'annotations_{split}.json'), '--out', str(Path(tmp) / 'map')],  # --out must be new
                       check=True, capture_output=True)
        for label in sorted((Path(tmp) / 'map/labels').rglob('*.txt')):
            if not label.read_text().strip():
                counts[f'{split}:skipped_no_box'] += 1
                continue
            name = next(n for n in (label.stem + '.jpg', label.stem + '.jpeg', label.stem + '.JPG', label.stem + '.png') if n in size)
            with Image.open(PLITTER / 'images' / name) as image:
                if image.size != size[name]:  # orientation / size must match the annotation pixels
                    counts[f'{split}:skipped_size_mismatch'] += 1
                    continue
                image = image.convert('RGB')
                image.thumbnail((MAX_SIDE, MAX_SIDE))
                target = out / 'images' / dest_split / f'{prefix}{label.stem}.jpg'
                target.parent.mkdir(parents=True, exist_ok=True)
                image.save(target, 'JPEG', quality=92)  # no exif= argument: EXIF is dropped
            label_target = out / 'labels' / dest_split / f'{prefix}{label.stem}.txt'
            label_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(label, label_target)
            counts[f'{split}:kept'] += 1
            rows.append({'split': dest_split, 'source': 'plitterstreet', 'source_split': split, 'source_file': name,
                         'source_license': 'CC BY 4.0', 'source_sha256': sha256(PLITTER / 'images' / name),
                         'image_file': target.relative_to(out).as_posix(),
                         'label_file': label_target.relative_to(out).as_posix(), 'sha256': sha256(target)})
    return rows


def main():
    if OUT.exists() or TEST_OUT.exists():
        raise SystemExit('Use a fresh dataset version')
    names = [line.split(':', 1)[1].strip() for line in (V3 / 'dataset.yaml').read_text().splitlines()
             if line.startswith('  ') and ':' in line]
    excluded = set(json.loads(EXCLUSIONS.read_text())['excluded_sha256'])
    manifest, counts = [], Counter()
    for row in json.loads((V3 / 'manifest.json').read_text()):
        if row['sha256'] in excluded:
            counts[f"v3_{row['split']}:license_quarantine"] += 1
            continue
        for key in ('image_file', 'label_file'):
            (OUT / row[key]).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(V3 / row[key], OUT / row[key])
        manifest.append(row)
    for split in ('train', 'val'):
        manifest += plitter_split(split, OUT, 'train', 'plitter_', counts)
    test_rows = plitter_split('test', TEST_OUT, 'test', 'plitter_', counts)

    limitations = [
        'v4 val/test = v3 val/test minus licence-quarantined TACO images (same images as the smoke_v3 locks)',
        'pLitterStreet maps only to bottle_jar, cup, bag_film_wrapper, other_litter; 74% of its boxes are a generic '
        '"litter" class, so images with such boxes are left out (drop-image)',
        'pLitterStreet has many tiny boxes (vehicle camera 1920x1080 and larger); images capped at 1280 px',
        'No Da Nang images; vn_selfshot_test is still empty',
    ]
    for out, rows, splits in ((OUT, manifest, ('train', 'val', 'test')), (TEST_OUT, test_rows, ('test',))):
        (out / 'manifest.json').write_text(json.dumps(rows, indent=1))
        audit = {'image_counts': {s: sum(r['split'] == s for r in rows) for s in splits},
                 'by_source_split': dict(Counter(f"{r['source']}:{r['split']}" for r in rows)),
                 'build_counts': dict(counts), 'limitations': limitations}
        (out / 'audit.json').write_text(json.dumps(audit, indent=1))
    (OUT / 'dataset.yaml').write_text(yaml_text(OUT, names, 'images/train', 'images/val', 'images/test'))
    (TEST_OUT / 'dataset.yaml').write_text(yaml_text(TEST_OUT, names, 'images/test', 'images/test', 'images/test'))
    print(json.dumps({'counts': dict(counts), 'v4': {s: sum(r['split'] == s for r in manifest) for s in ('train', 'val', 'test')},
                      'plitter_test': len(test_rows)}, indent=1))


if __name__ == '__main__':
    main()
