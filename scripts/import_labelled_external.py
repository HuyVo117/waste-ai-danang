"""Import an outside YOLO dataset that already has boxes (e.g. a Roboflow export) as a train-only source for v7 builds.

- Class names are mapped to the 11 train_pool classes (ADR D18) with --map "src=dst"; --drop lists classes whose
  images are skipped whole (an unmapped object left in the image would be taught as background).
  A class that is neither mapped nor dropped stops the import.
- Polygon labels (Roboflow segmentation exports) become their bounding box.
- Images that are near-duplicates (dHash, 4 rotations + mirror, Hamming <= 4) of a locked evaluation image, a demo photo
  or an image already imported are skipped. Roboflow copies of one source image (same name before ".rf.") share a
  group, so they stay on one side of the v7 selection split.
- Output: data/external_labelled/<name>/{images,labels}/, manifest.json (license, source_url, group per image).

  backend/.venv-linux/bin/python scripts/import_labelled_external.py --src <export dir> --name rf_x \
      --license "CC BY 4.0" --source-url https://universe.roboflow.com/... --map "cigarette butts=cigarette"
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from build_waste_multisource_v5 import Known, rotations  # noqa: E402
from train_pool import CLASSES, UNKNOWN_LICENSE, protected  # noqa: E402

OUT = ROOT / 'data/external_labelled'
IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def to_box(fields: list[str]) -> list[float] | None:
    """YOLO box or polygon (normalised) -> [cx, cy, w, h] clipped to the image; None if degenerate."""
    v = [min(1.0, max(0.0, float(x))) for x in fields]
    if len(v) == 4:
        cx, cy, w, h = v
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    elif len(v) >= 6 and len(v) % 2 == 0:
        x1, x2, y1, y2 = min(v[0::2]), max(v[0::2]), min(v[1::2]), max(v[1::2])
    else:
        return None
    x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)
    if x2 - x1 <= 1e-3 or y2 - y1 <= 1e-3:
        return None
    return [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]


def convert(text: str, names: list[str], mapping: dict[str, str], drop: set[str]) -> tuple[list[str] | None, str]:
    lines = []
    for raw in text.splitlines():
        f = raw.split()
        if not f:
            continue
        name = names[int(f[0])]
        if name in drop:
            return None, f'dropped class {name}'
        if name not in mapping:
            raise SystemExit(f'Lớp "{name}" chưa có trong --map hoặc --drop')
        box = to_box(f[1:])
        if box is None:
            continue
        lines.append(' '.join([str(CLASSES.index(mapping[name]))] + [f'{x:.6f}' for x in box]))
    return lines, 'ok'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--src', type=Path, required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--license', required=True)
    ap.add_argument('--source-url', required=True)
    ap.add_argument('--map', action='append', default=[], help='"source class=train class"')
    ap.add_argument('--drop', action='append', default=[], help='source class whose images are skipped')
    args = ap.parse_args(argv)
    if args.license.strip().lower() in UNKNOWN_LICENSE:
        raise SystemExit('Thiếu --license')
    if not args.name.replace('_', '').isalnum():
        raise SystemExit('--name: letters, digits, underscore')
    mapping = dict(m.split('=', 1) for m in args.map)
    bad = {v for v in mapping.values() if v not in CLASSES}
    if bad:
        raise SystemExit(f'Không có lớp {bad} trong {CLASSES}')
    names = yaml.safe_load((args.src / 'data.yaml').read_text(encoding='utf-8'))['names']
    names = [names[i] for i in range(len(names))] if isinstance(names, dict) else list(names)
    out = OUT / args.name
    if out.exists():
        raise SystemExit(f'{out} đã có; dùng tên mới')
    known, seen, counts, rows, boxes = protected(), Known(), Counter(), [], Counter()
    for img in sorted(p for p in args.src.rglob('*') if p.suffix.lower() in IMG_EXT and p.parent.name == 'images'):
        label = img.parent.parent / 'labels' / f'{img.stem}.txt'
        lines, why = convert(label.read_text(encoding='utf-8') if label.exists() else '', names, mapping, set(args.drop))
        if lines is None:
            counts[why] += 1
            continue
        with Image.open(img) as im:
            im = ImageOps.exif_transpose(im)
            h = rotations(im) + rotations(ImageOps.mirror(im))
            if known.near(h):
                counts['near locked/demo'] += 1
                continue
            if seen.near(h):
                counts['near another imported image'] += 1
                continue
            seen.add(im)
        stem = f'{args.name}_{len(rows):05d}'
        (out / 'images').mkdir(parents=True, exist_ok=True)
        (out / 'labels').mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, out / 'images' / f'{stem}{img.suffix.lower()}')
        (out / 'labels' / f'{stem}.txt').write_text(''.join(line + '\n' for line in lines), encoding='utf-8')
        boxes.update(CLASSES[int(line.split()[0])] for line in lines)
        rows.append({'image': f'{stem}{img.suffix.lower()}', 'source_file': img.relative_to(args.src).as_posix(),
                     'group': f"{args.name}:{img.name.split('.rf.')[0]}", 'license': args.license.strip(),
                     'source_url': args.source_url})
        counts['imported'] += 1
    (out / 'manifest.json').write_text(json.dumps(rows, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    summary = {'name': args.name, 'src': str(args.src), 'license': args.license, 'source_url': args.source_url,
               'map': mapping, 'drop': args.drop, 'counts': dict(counts), 'boxes': dict(boxes)}
    (out / 'import.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
