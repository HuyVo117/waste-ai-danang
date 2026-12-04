"""Build test_hazard_v1 candidates (plan v2, section 5) from sources never used for training.

Battery (image-level, for the battery branch):
  * positives  = Open Images V7 train images whose 'Battery' (/m/01c0z) label was VERIFIED PRESENT
                 by a human (oidv7-train-annotations-human-imagelabels, Confidence 1);
  * hard negatives = images whose 'Battery' label was VERIFIED ABSENT by a human (Confidence 0:
                 candidates a model proposed as battery, rejected by an annotator);
  * confusers  = human-verified Coin / Button / Bottle cap images with no Battery label at all
                 (the look-alikes the plan names: buttons, coins, metal caps).
Medical outdoor (detector, plan: >= 30 outdoor medical images from a non-training source):
  * MaskNet (Peyvandi et al. 2022, MIT licence): littered face masks photographed in streets,
    parks and buildings of Steyr and Tehran; one human box per image.
The battery classifier was trained on kaggle_garbage(+extra) and recybat24_v3; medical training
data is Roboflow periysami/medical-waste. Every candidate is still dHash-checked (4 rotations,
Hamming <= 4) against every other locally stored image and against the other candidates.

Usage (repo root): backend/.venv-linux/bin/python scripts/build_test_hazard_v1.py
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import hashlib
import json
import random
import sys
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from sample_plastopol_test import IMAGE_EXT, MAX_DIST, hashes, index, near  # noqa: E402

OI = ROOT / 'data/raw/openimages'
MASKNET = ROOT / 'data/raw/masknet/repo'
MID = {'battery': '/m/01c0z', 'coin': '/m/0242l', 'button': '/m/01s_bn', 'bottle_cap': '/m/02b389'}
REFERENCE_DIRS = ('data/processed', 'data/raw', 'data/quarantine')
OWN_DIRS = ('data/raw/openimages', 'data/raw/masknet', 'data/raw/lvis')
S3 = 'https://open-images-dataset.s3.amazonaws.com/train/{}.jpg'


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_labels(path: Path):
    """image_id -> {mid: 0|1}. Confidence is written '1', '1.0' or '0.0'; an image whose label was
    verified both present and absent (different verification sources) is dropped for that label."""
    seen = defaultdict(lambda: defaultdict(set))
    with path.open(newline='') as f:
        for row in csv.reader(f):
            if len(row) == 4 and row[1] != 'Source':
                try:
                    seen[row[0]][row[2]].add(int(float(row[3]) >= 0.5))
                except ValueError:
                    continue
    return {i: {m: c.pop() for m, c in mids.items() if len(c) == 1} for i, mids in seen.items()}


def read_metadata(path: Path):
    with path.open(newline='', encoding='utf-8') as f:
        return {r['ImageID']: r for r in csv.DictReader(f)}


def download(image_id: str, meta_row: dict) -> tuple[Path | None, str | None]:
    """The S3 mirror only holds the box-annotated subset; other images come from their Flickr
    URLs in the official metadata (300K thumbnail first, then the original)."""
    out = OI / 'images' / f'{image_id}.jpg'
    if out.is_file() and out.stat().st_size > 0:
        return out, (out.with_suffix('.src').read_text() if out.with_suffix('.src').is_file() else 's3')
    for kind, url in (('s3', S3.format(image_id)), ('flickr_300k', meta_row.get('Thumbnail300KURL')),
                      ('flickr_original', meta_row.get('OriginalURL'))):
        if not url:
            continue
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'research-dataset-builder'})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
                final = r.geturl()
        except OSError:
            continue
        if len(data) < 2000 or not data.startswith(b'\xff\xd8') or 'photo_unavailable' in final:
            continue  # Flickr placeholder for deleted photos
        out.write_bytes(data)
        out.with_suffix('.src').write_text(kind)
        return out, kind
    return None, None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--hard-negatives', type=int, default=150)
    ap.add_argument('--confusers', type=int, default=150)
    ap.add_argument('--medical', type=int, default=100)
    ap.add_argument('--out', type=Path, default=ROOT / 'manifests/test_hazard_v1_candidates.json')
    ap.add_argument('--provenance', type=Path, default=ROOT / 'docs/provenance/test_hazard_v1_selection.json')
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)

    labels = read_labels(OI / 'train-human-labels-filtered.csv')
    meta = read_metadata(OI / 'train-images-metadata-filtered.csv')
    battery = MID['battery']
    positives = sorted(i for i, l in labels.items() if l.get(battery) == 1)
    hard = sorted(i for i, l in labels.items() if l.get(battery) == 0)
    confusers = sorted(i for i, l in labels.items() if battery not in l and any(l.get(MID[k]) == 1 for k in ('coin', 'button', 'bottle_cap')))
    rng.shuffle(hard); rng.shuffle(confusers)
    picks = ([(i, 'battery', 'verified_present') for i in positives]
             + [(i, 'not_battery', 'battery_verified_absent') for i in hard[:a.hard_negatives]]
             + [(i, 'not_battery', 'confuser_' + '+'.join(k for k in ('coin', 'button', 'bottle_cap') if labels[i].get(MID[k]) == 1))
                for i in confusers[:a.confusers]])
    picks = [p for p in picks if p[0] in meta]
    (OI / 'images').mkdir(exist_ok=True)
    print(f'Downloading {len(picks)} Open Images files ...', file=sys.stderr)
    with cf.ThreadPoolExecutor(8) as pool:
        fetched = dict(zip([p[0] for p in picks], pool.map(lambda i: download(i, meta[i]), [p[0] for p in picks])))
    paths = {i: v[0] for i, v in fetched.items()}

    masknet_rows = list(csv.DictReader((MASKNET / 'labels.csv').open(newline='', encoding='utf-8')))
    rng.shuffle(masknet_rows)

    print('Hashing reference images ...', file=sys.stderr)
    own = [ROOT / d for d in OWN_DIRS]
    refs = sorted(p for d in REFERENCE_DIRS for p in (ROOT / d).rglob('*')
                  if p.is_file() and p.suffix.lower() in IMAGE_EXT and not any(p.is_relative_to(o) for o in own))
    ref_h = index(refs)

    rows, skipped, kept_h = [], [], []

    def admit(path, row):
        h = hashes(path)
        hit = next((str(p.relative_to(ROOT)) for p, t in ref_h.items() if near(h, t)), None)
        if hit:
            skipped.append({'image': row['image'], 'reason': 'near_duplicate_of_local_image', 'match': hit}); return
        twin = next((r for r, t in kept_h if near(h, t)), None)
        if twin:
            skipped.append({'image': row['image'], 'reason': 'near_duplicate_within_candidates', 'match': twin}); return
        kept_h.append((row['image'], h))
        rows.append(row)

    missing = 0
    for image_id, label, why in picks:
        path = paths.get(image_id)
        if path is None:
            missing += 1; continue
        m = meta[image_id]
        admit(path, {'image': path.relative_to(ROOT).as_posix(), 'sha256': sha256(path), 'task': 'battery_screen',
                     'label': label, 'label_source': why, 'source': 'openimages_v7_train', 'license': m.get('License'),
                     'author': m.get('Author'), 'original_url': m.get('OriginalLandingURL') or m.get('OriginalURL'),
                     'provenance': {'image_id': image_id, 'rotation': m.get('Rotation'), 'subset': m.get('Subset'),
                                    'downloaded_from': fetched[image_id][1]}})
    medical = 0
    for r in masknet_rows:
        if medical == a.medical:
            break
        path = MASKNET / 'Resized' / r['filename']
        before = len(rows)
        admit(path, {'image': path.relative_to(ROOT).as_posix(), 'sha256': sha256(path), 'task': 'detector_medical',
                     'label': 'medical', 'label_source': 'masknet_author_box', 'source': 'masknet',
                     'license': 'MIT (github.com/Tenebris97/MaskNet)', 'author': 'Peyvandi et al. 2022',
                     'original_url': 'https://github.com/Tenebris97/MaskNet',
                     'hint_boxes': [{'box': [float(r['xmin']), float(r['ymin']), float(r['xmax']), float(r['ymax'])],
                                     'raw_label': r['class']}],
                     'provenance': {'file_name': r['filename'], 'width': int(r['width']), 'height': int(r['height'])}})
        medical += len(rows) > before

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    counts = defaultdict(int)
    for r in rows:
        counts[f"{r['label']}:{r['label_source']}"] += 1
        counts[r['label']] += 1
    summary = {
        'built_at': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'seed': a.seed,
        'purpose': 'test_hazard_v1 candidates: report only, never training',
        'sources': {'openimages_v7_train': 'human-verified image labels; images CC BY 2.0 per Open Images (per-image licence recorded)',
                    'masknet': 'Peyvandi et al. 2022, MIT licence, littered face masks (Steyr, Tehran), 540x720'},
        'pool_sizes': {'battery_verified_present': len(positives), 'battery_verified_absent': len(hard), 'confusers': len(confusers),
                       'masknet': len(masknet_rows)},
        'download_failed': missing, 'near_duplicate_rule': f'dual dHash, 4 rotations, Hamming <= {MAX_DIST}',
        'reference_images_checked': len(ref_h), 'counts': dict(counts), 'skipped': skipped,
        'manifest': str(a.out.relative_to(ROOT)), 'manifest_sha256': sha256(a.out),
        'limitations': ['Open Images battery labels are image-level; batteries may be small or partly visible.',
                        'MaskNet covers face masks only (no gloves/syringes) and includes some indoor scenes.',
                        'Battery-positive photos are general Flickr photos, not waste-bin scenes.'],
    }
    a.provenance.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ('counts', 'download_failed', 'reference_images_checked', 'manifest_sha256')}
                     | {'skipped': len(skipped)}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
