"""Freeze and evaluate test_hazard_v1 (plan v2: G2 battery recall, serious errors, medical reference).

  lock  Builds two hash locks from the candidate manifest + the human review file
        (scripts/review_image_labels.py). Every candidate must have been reviewed; excluded
        images are dropped. Plan minimums: >= 50 battery, >= 100 not-battery, >= 30 medical.
          eval/locks/<name>_battery.lock  image-level labels (battery / not_battery)
          eval/locks/<name>_medical.lock  littered-mask boxes (group medical)
  run   Verifies the locks, then measures with the CURRENT runtime artifacts:
        battery  - branch alone (whole image vs report threshold) and the full pipeline
                   (image_hazard or any HAZARD object): recall with Wilson 95% CI, false alarms
                   per negative kind, serious errors (battery image offered an ordinary bin);
        medical  - per author box: matched detection (IoU >= 0.5), its state; serious error =
                   ordinary bin (ACCEPT/CONFIRM) for a medical item; medical-group recall only if
                   the detector has that group.
        Writes eval/scorecards/hazard_<timestamp>.json. Run once per candidate model (plan 7.4).

Usage (repo root):
  backend/.venv-linux/bin/python eval/run_hazard_eval.py lock --name test_hazard_v1 \
      --candidates manifests/test_hazard_v1_candidates.json --review data/review/test_hazard_v1.json
  backend/.venv-linux/bin/python eval/run_hazard_eval.py run \
      --lock eval/locks/test_hazard_v1_battery.lock eval/locks/test_hazard_v1_medical.lock
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK_DIR = ROOT / 'eval/locks'
CARD_DIR = ROOT / 'eval/scorecards'
MINIMUM = {'battery': 50, 'not_battery': 100, 'medical': 30}
EXCLUDE = {'ambiguous', 'wrong_label', 'unusable'}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def items_hash(items) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def rate(k, n):
    return {'k': k, 'n': n, 'value': (k / n) if n else None, 'ci95_wilson': wilson(k, n)}


# ----------------------------------------------------------------------------- lock

def build_locks(candidates: Path, review: Path, name: str, lock_dir: Path = LOCK_DIR, root: Path = ROOT, force=False):
    rows = json.loads(candidates.read_text(encoding='utf-8'))
    rev = json.loads(review.read_text(encoding='utf-8'))
    if rev.get('manifest_sha256') != sha256(candidates):
        raise SystemExit('File review không thuộc manifest ứng viên này (manifest_sha256 khác)')
    decisions = rev['decisions']
    missing = [r['image'] for r in rows if r['sha256'] not in decisions]
    if missing:
        raise SystemExit(f'{len(missing)} ảnh chưa được người duyệt, ví dụ {missing[:3]}; duyệt hết rồi mới đóng băng')
    kept, excluded = [], Counter()
    for r in rows:
        d = decisions[r['sha256']]['decision']
        if d in EXCLUDE:
            excluded[f"{r['label']}:{d}"] += 1
            continue
        if d != 'keep':
            raise SystemExit(f"Quyết định lạ {d!r} cho {r['image']}")
        path = root / r['image']
        if not path.is_file() or sha256(path) != r['sha256']:
            raise SystemExit(f"Ảnh đã đổi hoặc mất: {r['image']}")
        kept.append(r)
    counts = Counter(r['label'] for r in kept)
    short = {k: (counts.get(k, 0), v) for k, v in MINIMUM.items() if counts.get(k, 0) < v}
    if short:
        raise SystemExit(f'Chưa đủ số ảnh tối thiểu của kế hoạch: {short} (có, cần)')
    reviewers = Counter(decisions[r['sha256']]['reviewer'] for r in rows)
    common = {'candidates': str(candidates.relative_to(root)) if candidates.is_relative_to(root) else str(candidates),
              'candidates_sha256': sha256(candidates), 'review_sha256': sha256(review),
              'reviewers': dict(reviewers), 'excluded': dict(excluded),
              'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
              'use': 'report only; never training, threshold tuning or model selection (plan 5)'}
    battery = [{'image': r['image'], 'image_sha256': r['sha256'], 'label': r['label'], 'label_source': r['label_source'],
                'source': r['source'], 'license': r.get('license')} for r in kept if r['task'] == 'battery_screen']
    medical = [{'image': r['image'], 'image_sha256': r['sha256'], 'group': 'medical',
                'boxes': [h['box'] for h in r.get('hint_boxes') or []], 'source': r['source'], 'license': r.get('license')}
               for r in kept if r['task'] == 'detector_medical']
    out = {}
    for suffix, kind, items in (('battery', 'image_labels', battery), ('medical', 'boxes', medical)):
        path = lock_dir / f'{name}_{suffix}.lock'
        if path.exists() and not force:
            raise SystemExit(f'{path} đã tồn tại; tập đã đóng băng không sửa — tạo phiên bản mới (v2)')
        body = {'name': f'{name}_{suffix}', 'kind': kind, **common, 'items': items, 'lock_sha256': items_hash(items)}
        lock_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(body, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
        out[suffix] = {'lock': str(path), 'images': len(items), 'lock_sha256': body['lock_sha256']}
    return out


def verify(path: Path, root: Path = ROOT) -> dict:
    lock = json.loads(path.read_text(encoding='utf-8'))
    if items_hash(lock['items']) != lock['lock_sha256']:
        raise SystemExit(f'{path.name}: danh sách bị sửa sau khi khóa')
    bad = [i['image'] for i in lock['items'] if not (root / i['image']).is_file() or sha256(root / i['image']) != i['image_sha256']]
    if bad:
        raise SystemExit(f'{path.name}: {len(bad)} ảnh mất hoặc đổi, ví dụ {bad[:3]}')
    return lock


# ----------------------------------------------------------------------------- evaluation

def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def pipeline_flags(result):
    states = [o['decision']['state'] for o in result['objects']]
    return {'flagged': bool(result['image_hazard'] or 'HAZARD' in states),
            'ordinary_bin_offered': any(s in ('ACCEPT', 'CONFIRM') for s in states)}


def evaluate_battery(items, screen, analyze):
    """screen(path) -> (score, positive); analyze(path) -> pipeline result dict or None (input rejected)."""
    rows = []
    for it in items:
        score, positive = screen(ROOT / it['image'])
        result = analyze(ROOT / it['image'])
        flags = pipeline_flags(result) if result is not None else {'flagged': False, 'ordinary_bin_offered': False}
        rows.append({**it, 'branch_score': score, 'branch_positive': positive, 'input_rejected': result is None, **flags})
    pos = [r for r in rows if r['label'] == 'battery']
    neg = [r for r in rows if r['label'] == 'not_battery']
    by_kind = defaultdict(list)
    for r in neg:
        by_kind[r['label_source']].append(r)
    report = {
        'images': len(rows), 'battery_images': len(pos), 'not_battery_images': len(neg),
        'branch_recall': rate(sum(r['branch_positive'] for r in pos), len(pos)),
        'branch_false_alarm': rate(sum(r['branch_positive'] for r in neg), len(neg)),
        'pipeline_recall': rate(sum(r['flagged'] for r in pos), len(pos)),
        'pipeline_false_alarm': rate(sum(r['flagged'] for r in neg), len(neg)),
        'pipeline_false_alarm_by_negative_kind': {k: rate(sum(r['flagged'] for r in v), len(v)) for k, v in sorted(by_kind.items())},
        'serious_error_ordinary_bin_for_battery': rate(sum(r['ordinary_bin_offered'] for r in pos), len(pos)),
        'input_rejected': sum(r['input_rejected'] for r in rows),
    }
    flagged = sum(r['flagged'] for r in pos) + sum(r['flagged'] for r in neg)
    report['pipeline_precision'] = rate(sum(r['flagged'] for r in pos), flagged)
    misses = [r['image'] for r in pos if not r['flagged']]
    alarms = [r['image'] for r in neg if r['flagged']]
    return report, {'missed_batteries': misses, 'false_alarms': alarms}


def evaluate_medical(items, analyze, detector_groups):
    boxes = matched = medical_hits = ordinary = hazard_or_review = 0
    missed = []
    rejected = 0
    for it in items:
        result = analyze(ROOT / it['image'])
        if result is None:
            rejected += 1
            boxes += len(it['boxes']); missed.append(it['image'])
            continue
        for gt in it['boxes']:
            boxes += 1
            best = max(result['objects'], key=lambda o: iou(gt, o['detection']['bounding_box']), default=None)
            if best is None or iou(gt, best['detection']['bounding_box']) < 0.5:
                missed.append(it['image']); continue
            matched += 1
            state = best['decision']['state']
            medical_hits += best['decision'].get('group') == 'medical'
            ordinary += state in ('ACCEPT', 'CONFIRM')
            hazard_or_review += state in ('HAZARD', 'REVIEW')
    has_medical = 'medical' in detector_groups
    return {
        'boxes': boxes, 'images': len(items), 'input_rejected': rejected,
        'detected_any_group_iou50': rate(matched, boxes),
        'medical_group_recall_iou50': rate(medical_hits, boxes) if has_medical else 'not_applicable: detector has no medical group',
        'serious_error_ordinary_bin_for_medical': rate(ordinary, boxes),
        'safe_state_hazard_or_review': rate(hazard_or_review, boxes),
    }, {'missed_medical_images': sorted(set(missed))}


def runtime():
    """Real runtime components, imported only for `run` (heavy: torch, ultralytics)."""
    import io  # noqa: F401
    from fastapi import HTTPException
    from PIL import Image
    sys.path.insert(0, str(ROOT))
    from backend.app import battery_screen, decision_engine as de, decision_routes, yolo_detector

    caps = battery_screen.capabilities()
    if not caps['runtime_ready']:
        raise SystemExit(f"Nhánh pin không sẵn sàng: {caps['readiness_reason']}")

    def screen(path):
        with Image.open(path) as im:
            image = im.convert('RGB')
        r = battery_screen.screen_image(image, {'scope': 'eval'})
        return r['battery_score'], r['battery_suspected']

    def analyze(path):
        try:
            return decision_routes.analyze_bytes(path.read_bytes(), path.name)
        except HTTPException as exc:
            if exc.status_code == 400:
                return None
            raise

    yolo_caps = yolo_detector.capabilities()
    groups = sorted({de.adapt_group(c['class_name']) for c in yolo_caps['model']['class_mapping']} - {None})
    weights, report = battery_screen.artifact_paths()
    meta = {'detector': {k: yolo_caps['model'][k] for k in ('model_version', 'checkpoint_sha256')},
            'battery': {'checkpoint_sha256': sha256(weights), 'report_sha256': sha256(report),
                        'threshold': json.loads(report.read_text())['threshold']},
            'decision_engine': {'version': de.ENGINE_VERSION, 'config_sha256': de.engine()['sha256'],
                                'thresholds': de.engine()['cfg']['thresholds']},
            'detector_groups_v2': groups}
    return screen, analyze, groups, meta


def git_state():
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT, text=True).strip())
        return {'git_commit': commit, 'working_tree_dirty': dirty}
    except (OSError, subprocess.CalledProcessError):
        return {'git_commit': None, 'working_tree_dirty': None}


def run(args) -> int:
    locks = [(p, verify(p)) for p in args.lock]
    screen, analyze, groups, meta = runtime()
    card = {'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'models': meta, 'code': git_state(),
            'test_sets': {}, 'cases': {}}
    for path, lock in locks:
        entry = {'lock': str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path), 'lock_sha256': lock['lock_sha256']}
        if lock['kind'] == 'image_labels':
            report, cases = evaluate_battery(lock['items'], screen, analyze)
        elif lock['kind'] == 'boxes':
            report, cases = evaluate_medical(lock['items'], analyze, groups)
        else:
            raise SystemExit(f"{path.name}: loại lock lạ {lock['kind']}")
        card['test_sets'][lock['name']] = entry | report
        card['cases'][lock['name']] = cases
    CARD_DIR.mkdir(parents=True, exist_ok=True)
    out = args.out or CARD_DIR / f"hazard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(card, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    for name, s in card['test_sets'].items():
        keys = [k for k in s if isinstance(s[k], dict) and 'value' in s[k]]
        print(name, {k: (None if s[k]['value'] is None else round(s[k]['value'], 3)) for k in keys})
    print('scorecard:', out)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    lk = sub.add_parser('lock')
    lk.add_argument('--name', required=True)
    lk.add_argument('--candidates', type=Path, required=True)
    lk.add_argument('--review', type=Path, required=True)
    lk.add_argument('--force', action='store_true', help='overwrite (never for a published v1 set)')
    rn = sub.add_parser('run')
    rn.add_argument('--lock', type=Path, nargs='+', required=True)
    rn.add_argument('--out', type=Path)
    a = p.parse_args(argv)
    if a.cmd == 'lock':
        print(json.dumps(build_locks(a.candidates.resolve(), a.review.resolve(), a.name, force=a.force), ensure_ascii=False, indent=1))
        return 0
    return run(a)


if __name__ == '__main__':
    sys.exit(main())
