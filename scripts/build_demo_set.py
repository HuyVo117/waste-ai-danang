"""Build demo_set/ (plan v2 section 9): images + replay results for the 5 demo scenarios.

For every item of demo_set/demo_set.yaml:
  1. load the source, EXIF-rotate, shrink to max_side, apply the optional transform, save
     demo_set/images/<id>.jpg (licensed images only; attribution in demo_set/ATTRIBUTION.md);
  2. refuse images that are near-duplicates (dual dHash, 4 rotations) of any TRAINING image
     (data/processed, data/quarantine, data/raw except never-trained sources) or of any TEST
     candidate (test_cross_v1, test_hazard_v1);
  3. run the real pipeline (detector + battery branch + Decision Engine) and check the
     expected outcome; write demo_set/replay/<id>.json for the replay fallback, with the model
     hashes it was computed with (the backend marks replay stale when they change).

Usage (repo root): backend/.venv-linux/bin/python scripts/build_demo_set.py
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml
from PIL import Image, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
from sample_plastopol_test import IMAGE_EXT, hashes, index, near  # noqa: E402

DEMO = ROOT / 'demo_set'
NEVER_TRAINED = ('data/raw/plastopol', 'data/raw/openimages', 'data/raw/masknet', 'data/raw/lvis')
TEST_MANIFESTS = ('manifests/plastopol_test_cross_sample200_seed42.json', 'manifests/test_hazard_v1_candidates.json')


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def resolve_source(path: str) -> Path:
    if path == 'masknet:first_not_in_test':
        test = {r['sha256'] for r in json.loads((ROOT / 'manifests/test_hazard_v1_candidates.json').read_text())}
        files = sorted((ROOT / 'data/raw/masknet/repo/Resized').glob('*.jpg'),
                       key=lambda p: int(''.join(c for c in p.stem if c.isdigit()) or 0))
        return next(p for p in files if sha256_bytes(p.read_bytes()) not in test)
    return ROOT / path


def render(src: Path, max_side: int, transform: dict | None) -> bytes:
    with Image.open(src) as raw:
        image = ImageOps.exif_transpose(raw).convert('RGB')
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    if transform and transform.get('gaussian_blur'):
        image = image.filter(ImageFilter.GaussianBlur(transform['gaussian_blur']))
    out = io.BytesIO()
    image.save(out, format='JPEG', quality=90)
    return out.getvalue()


def check(expect: dict, result: dict) -> tuple[bool, str]:
    if expect.get('record_actual'):
        return True, 'recorded as is (limitation example)'
    if expect.get('image_hazard') and not result['image_hazard']:
        return False, 'expected image-level battery hazard'
    if 'objects' in expect:
        objects = result['objects']
        if expect['objects'] == []:
            ok = not objects and not result['image_hazard']
            return ok, 'expected no object and no hazard' if not ok else 'ok'
        for rule in expect['objects']:
            (group, state), = rule.items()
            if not any((group == 'any' or o['decision']['group'] == group) and o['decision']['state'] == state for o in objects):
                return False, f'expected a {group} object in state {state}'
    return True, 'ok'


def summary(result: dict) -> list:
    return [[o['decision']['group'], o['decision']['state'], round(o['detection']['confidence'], 2)] for o in result['objects']]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--allow-mismatch', action='store_true', help='write outputs even if an expectation fails')
    a = ap.parse_args(argv)
    spec = yaml.safe_load((DEMO / 'demo_set.yaml').read_text(encoding='utf-8'))
    from backend.app import battery_screen, decision_engine as de, decision_routes, yolo_detector

    print('Hashing training references ...', file=sys.stderr)
    skip = [ROOT / d for d in NEVER_TRAINED]
    refs = sorted(p for d in ('data/processed', 'data/raw', 'data/quarantine') for p in (ROOT / d).rglob('*')
                  if p.is_file() and p.suffix.lower() in IMAGE_EXT and not any(p.is_relative_to(s) for s in skip))
    ref_h = index(refs)
    test_paths = [ROOT / r['image'] for m in TEST_MANIFESTS for r in json.loads((ROOT / m).read_text())]
    test_h = index(test_paths)

    (DEMO / 'images').mkdir(parents=True, exist_ok=True)
    (DEMO / 'replay').mkdir(exist_ok=True)
    caps = yolo_detector.capabilities()
    weights, report = battery_screen.artifact_paths()
    models = {'detector_checkpoint_sha256': caps['model']['checkpoint_sha256'],
              'battery_checkpoint_sha256': hashlib.sha256(weights.read_bytes()).hexdigest(),
              'decision_engine_config_sha256': de.engine()['sha256']}
    items, failures = [], []
    for item in spec['items']:
        src = resolve_source(item['source']['path'])
        data = render(src, spec['max_side'], item.get('transform'))
        out = DEMO / 'images' / f"{item['id']}.jpg"
        out.write_bytes(data)
        h = hashes(out)
        hit = next((str(p.relative_to(ROOT)) for p, t in ref_h.items() if near(h, t)), None)
        hit = hit or next((str(p.relative_to(ROOT)) for p, t in test_h.items() if near(h, t)), None)
        if hit:
            failures.append(f"{item['id']}: near-duplicate of {hit}")
        result = decision_routes.analyze_bytes(data, out.name)
        ok, why = check(item['expect'], result)
        if not ok:
            failures.append(f"{item['id']}: {why}; got {summary(result)} image_hazard={result['image_hazard']}")
        (DEMO / 'replay' / f"{item['id']}.json").write_text(
            json.dumps({'demo_id': item['id'], 'models': models, 'result': result}, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        items.append({'id': item['id'], 'scenario': item['scenario'], 'title_vi': item['title_vi'], 'note_vi': item.get('note_vi'),
                      'image': str(out.relative_to(ROOT)), 'sha256': sha256_bytes(data),
                      'source': {**item['source'], 'path': str(src.relative_to(ROOT))}, 'transform': item.get('transform'),
                      'expected': item['expect'], 'actual': summary(result), 'image_hazard': result['image_hazard'],
                      'check': 'pass' if ok else f'FAIL: {why}'})
    manifest = {'built_at': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'models': models,
                'note_vi': 'Ảnh được chọn để minh họa; số liệu đại diện nằm ở trang Đánh giá.', 'items': items}
    (DEMO / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    lines = ['# Nguồn ảnh demo_set', '', 'Ảnh đã thu nhỏ (cạnh dài tối đa 1280 px); `bottle_blurred` được làm mờ nhân tạo.', '',
             '| id | Nguồn | Tác giả | License | Link |', '| --- | --- | --- | --- | --- |']
    for it in items:
        s = it['source']
        lines.append(f"| {it['id']} | {s['dataset']} | {s.get('author', '')} | {s['license']} | {s.get('url', '')} |")
    (DEMO / 'ATTRIBUTION.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    for it in items:
        print(f"{it['id']:16} {it['check']:6} {it['actual']} hazard={it['image_hazard']}")
    if failures:
        print('FAILURES:\n  ' + '\n  '.join(failures), file=sys.stderr)
        return 0 if a.allow_mismatch else 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
