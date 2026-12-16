"""Build waste_multisource_v7 (ADR D15): v4 train + every HAND-LABELLED image in data/train_pool*/.

- v4: only its train rows (its val is the locked smoke_v3_val). No Drinking Waste, no TACO oversampling.
- train_pool*: an image is used only if it has a label file (empty file = "no object" negative); unlabelled
  images are skipped. Sets are listed in data/train_pool*/manifest.json.
- Checkpoint-selection val = 10% of GROUPS per source, chosen before anything else, so near-identical frames
  never sit on both sides: WaRP by camera + day + hour, pLitterStreet by video, own photos by session,
  every other image on its own (TACO, street negatives, outside datasets such as Garbage Dataset).
- Classes (ADR D18): the 9 v1 groups + styrofoam (9) + medical (10). TACO foam boxes in v4 (Foam cup,
  Foam food container, Styrofoam piece; 38 in train) are relabelled styrofoam from the TACO source annotations.
- Any image that is an exact or near duplicate (dHash, 4 rotations, Hamming <= 4) of a locked evaluation image
  or a demo photo is dropped.

  backend/.venv-linux/bin/python scripts/build_waste_multisource_v7.py --dry-run     # counts only
  backend/.venv-linux/bin/python scripts/build_waste_multisource_v7.py              # needs >= 150 labelled
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from build_waste_multisource_v5 import rotations  # noqa: E402
from train_pool import CLASSES, protected  # noqa: E402

NAMES = list(CLASSES)
TACO = ROOT / 'data/raw/taco/annotations.json'
FOAM = ('Foam cup', 'Foam food container', 'Styrofoam piece')

V4 = ROOT / 'data/processed/waste_multisource_v4'
OUT = ROOT / 'data/processed/waste_multisource_v7'
SELECT_FRACTION = 0.10


def group_key(source: str, name: str, session: str | None = None, origin: str | None = None) -> str:
    """Rows sharing a key go to the same side of the train / selection-val split."""
    if source == 'kaggle_warp':
        m = re.match(r'warp_(.*?)[_-]?(\d{1,2})-(\w{3})_(\d+)-\d+-\d+\.jpg$', name)
        return f'warp:{m[1]}:{m[2]}-{m[3]}:{m[4]}' if m else f'warp:{name}'
    if source == 'plitterstreet':
        m = re.match(r'plitter_(.+)_\d+\.jpg$', name)
        return f'plitter:{m[1]}' if m else f'plitter:{name}'
    if source.startswith('train_pool') and origin == 'own':
        return f'{source}:{session}'
    return f'{source}:{name}'


def pool_rows(data: Path = ROOT / 'data') -> tuple[list[dict], Counter]:
    rows, counts = [], Counter()
    for manifest in sorted(data.glob('train_pool*/manifest.json')):
        base = manifest.parent
        if (base / 'classes.txt').read_text(encoding='utf-8').split() != NAMES:
            raise SystemExit(f'{base}/classes.txt khác {len(NAMES)} lớp (ADR D18)')
        for r in json.loads(manifest.read_text(encoding='utf-8')):
            image = base / 'train/images' / r['image']
            label = base / 'train/labels' / (Path(r['image']).stem + '.txt')
            if not image.is_file():
                counts[f'{base.name}:missing_image'] += 1
                continue
            if not label.is_file():
                counts[f'{base.name}:unlabelled_skipped'] += 1
                continue
            rows.append({'source': base.name, 'origin': r.get('origin'), 'session': r.get('session'),
                         'license': r.get('license', 'own photo'), 'src_image': image, 'src_label': label,
                         'group': group_key(base.name, r['image'], r.get('session'), r.get('origin'))})
            counts[f'{base.name}:labelled'] += 1
    return rows, counts


def taco_foam() -> dict[str, list[list[float]]]:
    """TACO original_file -> normalised [cx, cy, w, h] of its foam boxes."""
    a = json.loads(TACO.read_text(encoding='utf-8'))
    foam = {c['id'] for c in a['categories'] if c['name'] in FOAM}
    images = {i['id']: i for i in a['images']}
    out: dict[str, list[list[float]]] = {}
    for x in a['annotations']:
        if x['category_id'] in foam:
            i = images[x['image_id']]
            bx, by, bw, bh = x['bbox']
            out.setdefault(i['file_name'], []).append([(bx + bw / 2) / i['width'], (by + bh / 2) / i['height'],
                                                       bw / i['width'], bh / i['height']])
    return out


def relabel_foam(text: str, boxes: list[list[float]]) -> tuple[str, int]:
    """Set class styrofoam on every label line that matches a foam box (sum of |diff| < 1e-3)."""
    lines, n = [], 0
    for line in text.splitlines():
        f = line.split()
        if f and any(sum(abs(float(f[k + 1]) - b[k]) for k in range(4)) < 1e-3 for b in boxes):
            f[0], n = str(NAMES.index('styrofoam')), n + 1
        lines.append(' '.join(f))
    return '\n'.join(lines) + ('\n' if lines else ''), n


def v4_rows() -> list[dict]:
    rows, foam = [], taco_foam()
    for r in json.loads((V4 / 'manifest.json').read_text()):
        if r['split'] != 'train':
            continue
        name = Path(r['image_file']).name
        rows.append({'source': r['source'], 'origin': 'dataset', 'license': r.get('source_license'),
                     'src_image': V4 / r['image_file'], 'src_label': V4 / r['label_file'],
                     'group': group_key(r['source'], name),
                     'foam': foam.get(r.get('provenance', {}).get('original_file'), []) if r['source'] == 'hf_taco' else []})
    return rows


RARE = {'cup', 'cap_lid', 'cigarette', 'other_litter', 'styrofoam', 'medical'}


def thin_pool(rows: list[dict], keep: float, rng: random.Random) -> list[dict]:
    """Keep every train_pool image with a rare class (or no box); keep a `keep` share of the others."""
    out = []
    for r in rows:
        classes = {NAMES[int(line.split()[0])] for line in r['src_label'].read_text(encoding='utf-8').splitlines() if line.strip()}
        if not classes or classes & RARE or rng.random() < keep:
            out.append(r)
    return out


def external_rows(names: list[str], data: Path = ROOT / 'data/external_labelled') -> list[dict]:
    """Outside datasets that already have boxes (scripts/import_labelled_external.py), train side only."""
    rows = []
    for name in names:
        base = data / name
        for r in json.loads((base / 'manifest.json').read_text(encoding='utf-8')):
            rows.append({'source': name, 'origin': 'dataset', 'license': r['license'],
                         'src_image': base / 'images' / r['image'],
                         'src_label': base / 'labels' / (Path(r['image']).stem + '.txt'), 'group': r['group']})
    return rows


def split_groups(rows: list[dict], rng: random.Random) -> None:
    by_source: dict[str, list[str]] = {}
    for r in rows:
        src = 'train_pool' if r['source'].startswith('train_pool') else r['source']
        by_source.setdefault(src, [])
        if r['group'] not in by_source[src]:
            by_source[src].append(r['group'])
    val_groups = set()
    for src, groups in sorted(by_source.items()):
        groups = sorted(groups)
        rng.shuffle(groups)
        val_groups.update(groups[:max(1, round(SELECT_FRACTION * len(groups)))])
    for r in rows:
        r['split'] = 'val' if r['group'] in val_groups else 'train'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--min-labelled', type=int, default=150)
    ap.add_argument('--external', action='append', default=[],
                    help='data/external_labelled/<name> made by import_labelled_external.py (repeatable)')
    ap.add_argument('--pool-keep', type=float, default=1.0,
                    help='share of train_pool images WITHOUT a rare class to keep (1.0 = all)')
    ap.add_argument('--out', type=Path, default=OUT, help='fresh folder per build, e.g. data/processed/waste_multisource_v7b')
    args = ap.parse_args(argv)
    out = args.out if args.out.is_absolute() else ROOT / args.out
    pool, counts = pool_rows()
    print(json.dumps(dict(counts), ensure_ascii=False))
    if args.dry_run:
        print(f'Ảnh nhóm đã gắn nhãn: {len(pool)} (cần >= {args.min_labelled} để train)')
        return 0
    if len(pool) < args.min_labelled:
        raise SystemExit(f'Mới có {len(pool)} ảnh đã gắn nhãn, cần ít nhất {args.min_labelled} (ADR D15)')
    if out.exists():
        raise SystemExit('Use a fresh dataset version')
    if args.pool_keep < 1.0:
        before = len(pool)
        pool = thin_pool(pool, args.pool_keep, random.Random(7))
        counts['train_pool:thinned_out'] = before - len(pool)
    rows = v4_rows() + pool + external_rows(args.external)
    split_groups(rows, random.Random(42))
    locked_sha = {i['image_sha256'] for lock in (ROOT / 'eval/locks').glob('*.lock')
                  for i in json.loads(lock.read_text()).get('items', [])}
    known = protected()
    manifest = []
    for r in rows:
        sha = hashlib.sha256(r['src_image'].read_bytes()).hexdigest()
        with Image.open(r['src_image']) as im:
            if sha in locked_sha or known.near(rotations(im)):
                counts[f"{r['source']}:dropped_locked_or_demo"] += 1
                continue
        stem = f"{r['source']}_{r['src_image'].stem}" if r['source'].startswith('train_pool') else r['src_image'].stem
        img = out / 'images' / r['split'] / f"{stem}{r['src_image'].suffix}"
        lab = out / 'labels' / r['split'] / f'{stem}.txt'
        img.parent.mkdir(parents=True, exist_ok=True)
        lab.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r['src_image'], img)
        text, n = relabel_foam(r['src_label'].read_text(encoding='utf-8'), r.get('foam', []))
        lab.write_text(text, encoding='utf-8')
        counts['taco_foam_to_styrofoam'] += n
        manifest.append({'split': r['split'], 'source': r['source'], 'origin': r['origin'], 'license': r['license'],
                         'group': r['group'], 'image_file': img.relative_to(out).as_posix(),
                         'label_file': lab.relative_to(out).as_posix(), 'sha256': sha})
        counts[f"{r['source']}:{r['split']}"] += 1
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    audit = {'image_counts': dict(Counter(m['split'] for m in manifest)), 'build_counts': dict(counts),
             'limitations': ['selection val = 10% of groups per source; report only on the locked sets',
                             'train_pool images labelled by hand by the group; outside images (e.g. Garbage Dataset, '
                             'MIT) are mostly web/studio photos on plain backgrounds',
                             'no own-photo test set unless closeup_team_v1 exists (ADR D15)'] +
                            [f'external labelled source {n}: boxes from the dataset authors, only mapped classes kept' for n in args.external]}
    (out / 'audit.json').write_text(json.dumps(audit, indent=1, ensure_ascii=False))
    (out / 'dataset.yaml').write_text('\n'.join([f'path: "{out.as_posix()}"', 'train: images/train', 'val: images/val',
                                                 'test: images/val', 'names:'] +
                                                [f'  {i}: {n}' for i, n in enumerate(NAMES)]) + '\n')
    print(json.dumps(audit, indent=1, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
