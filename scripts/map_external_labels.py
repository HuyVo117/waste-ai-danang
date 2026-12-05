"""Map an outside detection dataset's classes to the detector's 9 groups (taxonomy v1), dropping and counting
whatever does not match (stage 3). Reads only annotations (COCO JSON); images are not needed to count or to
write YOLO labels. Does not train, download or copy images.

Mapping file (configs/label_maps/<dataset>.yaml): every source category exactly once, either in `map`
(target group) or in `drop` (reason). A category found in the annotations but missing from the file stops
the run, so nothing falls silently into a group. A licence is required ("unknown" refused).

Policy for images that contain a dropped object (--on-unmapped):
  drop-image (default)  leave the whole image out: a dropped object kept in the picture without a box would
                        teach the detector that it is background;
  drop-box              keep the image, delete only those boxes (counted, noisier).
Both policies are always counted in the report; --out writes labels for the chosen one.

  backend/.venv-linux/bin/python scripts/map_external_labels.py --map configs/label_maps/taco.yaml \\
      --annotations data/raw/taco/annotations.json [--out data/processed/<new folder>] [--report out.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from prepare_taco_pilot import normalized_box  # noqa: E402  (COCO xywh -> clipped YOLO xywh)

MANIFEST = ROOT / 'backend/app/yolo_detector_manifest.json'
UNKNOWN_LICENSE = {'', 'unknown', 'none', 'n/a', '?', 'không rõ', 'chưa rõ'}
POLICIES = ('drop-image', 'drop-box')


def target_classes() -> list[str]:
    """Class order of the detector in use (its pinned manifest)."""
    rows = json.loads(MANIFEST.read_text(encoding='utf-8'))['class_mapping']
    return [r['class_name'] for r in sorted(rows, key=lambda r: r['class_id'])]


def load_map(path: Path, classes: list[str]) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if str(cfg.get('license', '')).strip().lower() in UNKNOWN_LICENSE:
        raise SystemExit(f'{path}: thiếu giấy phép rõ ràng; không dùng dữ liệu không rõ giấy phép')
    if not str(cfg.get('source_url', '')).startswith(('http://', 'https://')):
        raise SystemExit(f'{path}: thiếu source_url')
    mapped, dropped = cfg.get('map') or {}, cfg.get('drop') or {}
    both = set(mapped) & set(dropped)
    if both:
        raise SystemExit(f'{path}: {sorted(both)} vừa ánh xạ vừa bỏ')
    bad = {k: v for k, v in mapped.items() if v not in classes}
    if bad:
        raise SystemExit(f'{path}: lớp đích không thuộc {classes}: {bad}')
    if any(not str(v).strip() for v in dropped.values()):
        raise SystemExit(f'{path}: lớp bị bỏ cần ghi lý do')
    return cfg | {'map': mapped, 'drop': dropped}


def convert(coco: dict, cfg: dict, classes: list[str], policy: str = 'drop-image') -> dict:
    """-> {'report': counts, 'labels': {file_name: [yolo lines]}} for the chosen policy."""
    if policy not in POLICIES:
        raise ValueError(f'policy must be one of {POLICIES}')
    names = {c['id']: c['name'] for c in coco['categories']}
    used = {names[a['category_id']] for a in coco['annotations']}
    missing = sorted(used - set(cfg['map']) - set(cfg['drop']))
    if missing:
        raise SystemExit(f"Lớp chưa khai báo trong file ánh xạ ({cfg['dataset']}): {missing}; thêm vào map hoặc drop")
    by_image = defaultdict(list)
    for a in coco['annotations']:
        by_image[a['image_id']].append(a)
    per_source = Counter(names[a['category_id']] for a in coco['annotations'])
    kept_boxes = Counter()
    images = {'total': len(coco['images']), 'negative': 0, 'clean': 0, 'with_dropped': 0, 'only_dropped': 0}
    invalid = 0
    labels = {}
    for image in coco['images']:
        anns = by_image.get(image['id'], [])
        lines, dropped = [], 0
        for a in anns:
            name = names[a['category_id']]
            if name in cfg['drop']:
                dropped += 1
                continue
            try:
                x, y, w, h = normalized_box(a['bbox'], image['width'], image['height'])
            except ValueError:
                invalid += 1
                dropped += 1
                continue
            lines.append(f"{classes.index(cfg['map'][name])} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
        if not anns:
            images['negative'] += 1
        elif not dropped:
            images['clean'] += 1
        else:
            images['with_dropped'] += 1
            images['only_dropped'] += not lines
        if dropped and policy == 'drop-image':
            continue
        if dropped and not lines and policy == 'drop-box':
            continue   # nothing left that the source labelled as one of ours: not a verified negative either
        labels[image['file_name']] = lines
        for line in lines:
            kept_boxes[classes[int(line.split()[0])]] += 1
    kept_images = {'drop-image': images['negative'] + images['clean'],
                   'drop-box': images['negative'] + images['clean'] + images['with_dropped'] - images['only_dropped']}
    report = {
        'dataset': cfg['dataset'], 'source_url': cfg['source_url'], 'license': cfg['license'], 'policy': policy,
        'boxes': {'total': sum(per_source.values()),
                  'mapped': sum(n for c, n in per_source.items() if c in cfg['map']),
                  'dropped': sum(n for c, n in per_source.items() if c in cfg['drop']), 'invalid_geometry': invalid},
        'per_source_class': {c: {'boxes': n, 'to': cfg['map'].get(c), 'drop_reason': cfg['drop'].get(c)}
                             for c, n in per_source.most_common()},
        'per_target_class': {c: kept_boxes.get(c, 0) for c in classes},
        'images': images | {'kept_drop_image': kept_images['drop-image'], 'kept_drop_box': kept_images['drop-box']},
    }
    return {'report': report, 'labels': labels}


def write(out: Path, result: dict, classes: list[str]):
    if out.exists():
        raise SystemExit(f'{out} đã tồn tại; chọn thư mục mới')
    for file_name, lines in result['labels'].items():
        label = out / 'labels' / Path(file_name).with_suffix('.txt')
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text(''.join(line + '\n' for line in lines), encoding='utf-8')
    (out / 'classes.txt').write_text('\n'.join(classes) + '\n', encoding='utf-8')
    (out / 'mapping_report.json').write_text(json.dumps(result['report'], ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--map', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True, help='COCO JSON')
    parser.add_argument('--on-unmapped', choices=POLICIES, default='drop-image')
    parser.add_argument('--out', type=Path, help='new folder: labels/<image path>.txt, classes.txt, mapping_report.json')
    parser.add_argument('--report', type=Path, help='write only the counts (JSON)')
    args = parser.parse_args(argv)
    classes = target_classes()
    cfg = load_map(args.map, classes)
    result = convert(json.loads(args.annotations.read_text(encoding='utf-8')), cfg, classes, args.on_unmapped)
    r = result['report']
    print(f"{r['dataset']} ({r['license']}): {r['boxes']['total']} box, ánh xạ {r['boxes']['mapped']}, bỏ {r['boxes']['dropped']}"
          f" (+{r['boxes']['invalid_geometry']} box hỏng)")
    for c, v in r['per_source_class'].items():
        print(f"  {c:28s} {v['boxes']:6d}  -> {v['to'] or 'BỎ: ' + v['drop_reason']}")
    i = r['images']
    print(f"Ảnh: {i['total']} (không có vật {i['negative']}, sạch {i['clean']}, có vật bị bỏ {i['with_dropped']}); "
          f"giữ {i['kept_drop_image']} nếu bỏ cả ảnh, {i['kept_drop_box']} nếu chỉ bỏ box")
    print('Box giữ theo lớp đích (' + r['policy'] + '): ' + ', '.join(f'{c} {n}' for c, n in r['per_target_class'].items()))
    if args.out:
        write(args.out, result, classes)
    if args.report:
        args.report.write_text(json.dumps(r, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
