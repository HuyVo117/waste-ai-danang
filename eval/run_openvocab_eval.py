"""Evaluate the open-vocabulary branch (Grounding DINO, ADR D9/D10) on a hand-labelled, hash-locked set.

Data (under data/, never committed), YOLO txt labels; class id = position of the concept in
configs/open_vocab_v1.yaml (`init` writes classes.txt). An EMPTY label file marks an image with none of
the concepts (negative image); a missing label file is an error.
  data/openvocab_test/dev/{images,labels}    chooses the per-class thresholds
  data/openvocab_test/test/{images,labels}   reports them (never used to choose anything)
Labelling rules: docs/OPENVOCAB_TEST_GUIDE.md (by hand only: no model output as a starting point).

  init     create the folders and classes.txt
  prepare  copy one session's photos into a split (--session = place/outing, recorded in manifest.json):
           EXIF rotation baked in, every metadata field (GPS) dropped
  import-external  images of an outside dataset -> dev/ ONLY; --license and --source-url mandatory; its
           labels are not read (the group relabels); datasets in Grounding DINO's pretraining refused
  check    validate images and labels, count objects per class and split; a session may not be in
           both dev and test, every image must be in the manifest
  lock     freeze both splits into eval/locks/<name>.lock (SHA-256 of every image and label)
  run      verify the lock; Grounding DINO once per image and prompt (cached under the data folder);
           4 variants = {demo prompt, + negative prompt} x {merged label, best phrase};
           P/R/F1/AP50 per class at box thresholds 0.20..0.50; per-class threshold = best F1 on dev,
           measured on test; writes eval/scorecards/openvocab_<ts>.json and docs/eval_openvocab.md.
           The demo config is not changed.

Usage (repo root):
  backend/.venv-linux/bin/python eval/run_openvocab_eval.py init
  backend/.venv-linux/bin/python eval/run_openvocab_eval.py prepare --src ~/Pictures/buoi1 --split test --session "2026-12-06 Hoa Khanh"
  backend/.venv-linux/bin/python eval/run_openvocab_eval.py check
  backend/.venv-linux/bin/python eval/run_openvocab_eval.py lock --name openvocab_test_v1
  backend/.venv-linux/bin/python eval/run_openvocab_eval.py run --lock eval/locks/openvocab_test_v1.lock
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / 'eval'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import run_eval as ev  # noqa: E402  (match, ap_per_class, verify_lock, sha256, rel)
from run_hazard_eval import wilson  # noqa: E402
from backend.app import open_vocab as ov  # noqa: E402

DATA = ROOT / 'data/openvocab_test'
DOC = ROOT / 'docs/eval_openvocab.md'
SPLITS = ('dev', 'test')
GRID = [round(0.20 + 0.05 * i, 2) for i in range(7)]          # 0.20 .. 0.50
FLOOR = GRID[0]
MIN_SUPPORT = 10            # objects of a class in a split before its numbers mean anything
GATE_PRECISION = 0.7        # plan: distillation (stage 4) only if bulky classes reach this on test
IMG_EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
VARIANTS = {   # id: (negative prompt, labeling, Vietnamese name)
    'demo': (False, 'merged', 'Như demo: prompt gốc, nhãn gộp'),
    'argmax': (False, 'argmax', 'Prompt gốc, nhãn theo cụm điểm cao nhất'),
    'neg_merged': (True, 'merged', 'Thêm lớp mồi, nhãn gộp'),
    'neg_argmax': (True, 'argmax', 'Thêm lớp mồi, nhãn theo cụm điểm cao nhất'),
}


def classes() -> list[str]:
    return list(ov.config()['concepts'])


def bulky() -> list[str]:
    return [c for c, v in ov.config()['concepts'].items() if v['danang'] == 'bulky']


# ----------------------------------------------------------------------------- init / prepare
def cmd_init(data: Path = DATA) -> int:
    names = classes()
    for split in SPLITS:
        for sub in ('images', 'labels'):
            (data / split / sub).mkdir(parents=True, exist_ok=True)
    listed = data / 'classes.txt'
    if listed.exists() and listed.read_text(encoding='utf-8').split() != names:
        raise SystemExit(f'{listed} khác danh sách lớp trong configs/open_vocab_v1.yaml; tạo thư mục dữ liệu mới')
    listed.write_text('\n'.join(names) + '\n', encoding='utf-8')
    (data / 'README.txt').write_text(
        'Tập đánh giá nhánh nhận diện mở rộng. Chỉ gán nhãn bằng tay; KHÔNG dùng để train.\n'
        'Hướng dẫn: docs/OPENVOCAB_TEST_GUIDE.md. Thứ tự lớp: classes.txt (dòng 1 = id 0).\n', encoding='utf-8')
    print(f'{ev.rel(data)}: dev/ và test/ (images, labels), {len(names)} lớp trong classes.txt')
    return 0


def load_manifest(data: Path = DATA) -> list[dict]:
    """One row per image ever imported: image, split, session, origin (own | external), source_name, added_at
    (+ dataset, source_url, license for external images). Lives next to the images, never committed."""
    path = data / 'manifest.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else []


def save_manifest(rows: list[dict], data: Path = DATA):
    _write_json(data / 'manifest.json', rows)


def clean_session(session: str) -> str:
    session = (session or '').strip()
    if not 1 <= len(session) <= 80 or not session.isprintable():
        raise SystemExit('--session cần tên buổi chụp hoặc địa điểm, 1-80 ký tự (ví dụ "06/12 Hoa Khanh")')
    return session


def check_session_split(rows: list[dict], session: str, split: str):
    other = sorted({r['split'] for r in rows if r['session'] == session and r['split'] != split})
    if other:
        raise SystemExit(f'Session "{session}" đã có ảnh ở {other[0]}/; một session chỉ được nằm ở một phần (dev hoặc test)')


def ingest(src: Path, split: str, session: str, data: Path, origin: str, extra: dict | None = None) -> dict:
    """Photos -> split/images/<hash>.jpg, rotation baked in, no EXIF/GPS/maker notes kept; manifest rows."""
    if split not in SPLITS:
        raise SystemExit('split phải là dev hoặc test')
    out = data / split / 'images'
    if not out.is_dir():
        raise SystemExit('Chưa có thư mục dữ liệu; chạy init trước')
    rows = load_manifest(data)
    check_session_split(rows, session, split)
    existing = {p.stem for s in SPLITS for p in (data / s / 'images').glob('*')}
    added, duplicate, unreadable = 0, 0, []
    for path in sorted(p for p in Path(src).rglob('*') if p.suffix.lower() in IMG_EXT):
        try:
            with Image.open(path) as im:
                rgb = ImageOps.exif_transpose(im).convert('RGB')
        except Exception:   # noqa: BLE001  (a broken file is reported, not fatal)
            unreadable.append(path.name)
            continue
        buf = io.BytesIO()
        rgb.save(buf, 'JPEG', quality=95)   # no exif= argument: nothing from the original file is kept
        name = hashlib.sha256(buf.getvalue()).hexdigest()[:16]
        if name in existing:
            duplicate += 1
            continue
        (out / f'{name}.jpg').write_bytes(buf.getvalue())
        existing.add(name)
        rows.append({'image': f'{name}.jpg', 'split': split, 'session': session, 'origin': origin,
                     'source_name': path.name, 'added_at': _now()} | (extra or {}))
        added += 1
    save_manifest(rows, data)
    print(f'{split} / session "{session}": thêm {added} ảnh, bỏ {duplicate} ảnh trùng, '
          f'{len(unreadable)} ảnh không đọc được {unreadable[:5]}')
    return {'added': added, 'duplicate': duplicate, 'unreadable': unreadable}


def cmd_prepare(src: Path, split: str, session: str, data: Path = DATA) -> int:
    """The group's own photos of one session (one place / one outing) into dev or test."""
    ingest(src, split, clean_session(session), data, 'own')
    return 0


# Image sources in Grounding DINO T's pretraining (or sharing its images), see docs/OPENVOCAB_TEST_GUIDE.md:
# measuring the model on them measures memory, not generalisation. Matched on the URL and dataset name.
LEAKY_SOURCES = {
    'Objects365': [r'objects365', r'\bo365\b'],
    'Flickr30k / Flickr30k Entities': [r'flickr30k'],
    'Visual Genome': [r'visual[-_ ]?genome'],
    'GQA': [r'\bgqa\b'],
    'MS COCO': [r'cocodataset', r'\bms[-_ ]?coco\b', r'\bcoco\b'],
    'RefCOCO / RefCOCO+ / RefCOCOg': [r'refcoco'],
    'LVIS (ảnh COCO)': [r'\blvis'],
    'Open Images': [r'open[-_ ]?images?\b', r'storage\.googleapis\.com/openimages'],
    'ImageNet': [r'image-?net'],
}
UNKNOWN_LICENSE = {'', 'unknown', 'unk', 'none', 'n/a', 'na', '?', 'không rõ', 'khong ro', 'chưa rõ', 'chua ro'}
ANNOTATION_EXT = {'.txt', '.json', '.xml', '.csv', '.yaml', '.yml'}


def leaky_source(*texts: str) -> str | None:
    blob = ' '.join(t for t in texts if t).lower()
    return next((name for name, patterns in LEAKY_SOURCES.items() if any(re.search(p, blob) for p in patterns)), None)


def cmd_import_external(src: Path, license: str, source_url: str, dataset: str | None = None, session: str | None = None,
                        data: Path = DATA, doc: Path | None = DOC) -> int:
    """Images of an outside dataset -> dev/ only (never test/), relabelled by the group: the dataset's own
    labels are not read. License and source URL are mandatory and go to the manifest and the report."""
    license = (license or '').strip()
    if license.lower() in UNKNOWN_LICENSE:
        raise SystemExit('Thiếu --license (giấy phép rõ ràng, ví dụ "CC BY 4.0"); không nhập ảnh không rõ giấy phép')
    url = urlparse((source_url or '').strip())
    if url.scheme not in ('http', 'https') or not url.netloc:
        raise SystemExit('Thiếu --source-url (link http/https tới trang dataset)')
    source_url = url.geturl()
    dataset = (dataset or f'{url.netloc}{url.path}'.rstrip('/'))[:120]
    leak = leaky_source(source_url, dataset)
    if leak:
        raise SystemExit(f'{leak} nằm trong dữ liệu pretrain của Grounding DINO (hoặc dùng chung ảnh với nó); '
                         'không dùng cho tập đánh giá, xem docs/OPENVOCAB_TEST_GUIDE.md')
    ignored = sum(1 for p in Path(src).rglob('*') if p.suffix.lower() in ANNOTATION_EXT)
    ingest(src, 'dev', clean_session(session or f'ngoài: {dataset}'), data, 'external',
           {'dataset': dataset, 'source_url': source_url, 'license': license})
    if ignored:
        print(f'Bỏ qua {ignored} file nhãn/metadata gốc của dataset: nhóm gán nhãn lại theo hướng dẫn')
    if doc is not None:
        update_doc_sources(doc, data)
    return 0


SOURCES_START, SOURCES_END = '<!-- image-sources:start -->', '<!-- image-sources:end -->'


def sources_markdown(rows: list[dict]) -> str:
    own = [r for r in rows if r['origin'] == 'own']
    ext = [r for r in rows if r['origin'] == 'external']
    per_split = lambda rs: ', '.join(f"{s} {sum(r['split'] == s for r in rs)}" for s in SPLITS)  # noqa: E731
    L = [SOURCES_START, '## Nguồn ảnh', '',
         f"- Ảnh nhóm tự chụp: {len(own)} ảnh từ {len({r['session'] for r in own})} session ({per_split(own)})."]
    if ext:
        L += ['- Ảnh từ dataset ngoài (chỉ trong dev/, nhãn gốc không dùng, nhóm gán lại):', '',
              '| Dataset | Link | Giấy phép | Ảnh |', '|---|---|---|---:|']
        groups = {}
        for r in ext:
            groups.setdefault((r['dataset'], r['source_url'], r['license']), []).append(r)
        for (name, link, lic), rs in sorted(groups.items()):
            L.append(f'| {name} | <{link}> | {lic} | {len(rs)} |')
    else:
        L.append('- Ảnh từ dataset ngoài: chưa có.')
    L += ['', 'Tập test chỉ có ảnh nhóm tự chụp. Danh sách nguồn không được dùng vì rò rỉ dữ liệu pretrain: '
          '`docs/OPENVOCAB_TEST_GUIDE.md`.', SOURCES_END]
    return '\n'.join(L)


def present_rows(data: Path) -> list[dict]:
    return [r for r in load_manifest(data) if (data / r['split'] / 'images' / r['image']).exists()]


def update_doc_sources(doc: Path, data: Path = DATA):
    """Rewrite the image-sources block of the report (added at the end if missing)."""
    text = doc.read_text(encoding='utf-8') if doc.exists() else ''
    block = sources_markdown(present_rows(data))
    if SOURCES_START in text and SOURCES_END in text:
        text = text[:text.index(SOURCES_START)] + block + text[text.index(SOURCES_END) + len(SOURCES_END):]
    else:
        text = text.rstrip('\n') + '\n\n' + block + '\n'
    doc.write_text(text, encoding='utf-8')


# ----------------------------------------------------------------------------- check
def parse_label(label: Path, width: int, height: int, nc: int):
    """-> (boxes xyxy pixels, class ids, errors)."""
    boxes, cls, errors = [], [], []
    for n, line in enumerate(label.read_text(encoding='utf-8').splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        where = f'{label.parent.parent.name}/labels/{label.name}:{n}'
        if len(parts) != 5:
            errors.append(f'{where}: cần đúng 5 số (lớp cx cy w h), có {len(parts)}')
            continue
        try:
            c = int(parts[0])
            cx, cy, w, h = map(float, parts[1:])
        except ValueError:
            errors.append(f'{where}: không phải số')
            continue
        if not 0 <= c < nc:
            errors.append(f'{where}: lớp {c} ngoài 0..{nc - 1}')
            continue
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        if w <= 0 or h <= 0 or x1 < -1e-3 or y1 < -1e-3 or x2 > 1 + 1e-3 or y2 > 1 + 1e-3:
            errors.append(f'{where}: box ngoài ảnh hoặc rỗng')
            continue
        boxes.append([max(0.0, x1) * width, max(0.0, y1) * height, min(1.0, x2) * width, min(1.0, y2) * height])
        cls.append(c)
    return np.array(boxes, float).reshape(-1, 4), np.array(cls, int), errors


def scan(data: Path = DATA):
    """-> ({split: [image dict]}, errors). Image dict: image, label, sha, w, h, gt_box, gt_cls, session, origin.
    Every image must come from prepare/import-external (manifest row), stay in the split it was imported
    into, and a session may not appear in both splits; external images only in dev."""
    names = classes()
    listed = data / 'classes.txt'
    errors = []
    manifest = {r['image']: r for r in load_manifest(data)}
    if not listed.exists() or listed.read_text(encoding='utf-8').split() != names:
        errors.append('classes.txt thiếu hoặc khác thứ tự lớp hiện tại (chạy init)')
    splits, seen = {}, {}
    for split in SPLITS:
        img_dir, lab_dir = data / split / 'images', data / split / 'labels'
        if not img_dir.is_dir():
            continue
        images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
        stems = {p.stem for p in images}
        errors += [f'{split}/labels/{p.name}: không có ảnh cùng tên' for p in sorted(lab_dir.glob('*.txt'))
                   if p.stem not in stems and p.name != 'classes.txt']
        rows = []
        for image in images:
            label = lab_dir / f'{image.stem}.txt'
            if not label.exists():
                errors.append(f'{split}/images/{image.name}: thiếu file nhãn (ảnh không có vật nào: tạo file .txt rỗng)')
                continue
            with Image.open(image) as im:
                if im.getexif().get(0x0112, 1) != 1:
                    errors.append(f'{split}/images/{image.name}: ảnh còn cờ xoay EXIF; đưa ảnh vào bằng lệnh prepare')
                    continue
                width, height = im.size
            row = manifest.get(image.name)
            if row is None:
                errors.append(f'{split}/images/{image.name}: không có trong manifest; đưa ảnh vào bằng prepare hoặc import-external')
                continue
            if row['split'] != split:
                errors.append(f'{split}/images/{image.name}: manifest ghi {row["split"]}/; ảnh bị chuyển thư mục bằng tay')
                continue
            if row['origin'] == 'external' and split == 'test':
                errors.append(f'test/images/{image.name}: ảnh từ dataset ngoài chỉ được nằm trong dev/')
                continue
            digest = ev.sha256(image)
            if digest in seen:
                errors.append(f'{split}/images/{image.name}: trùng ảnh {seen[digest]}')
                continue
            seen[digest] = f'{split}/images/{image.name}'
            gt_box, gt_cls, bad = parse_label(label, width, height, len(names))
            errors += bad
            rows.append({'split': split, 'image': image, 'label': label, 'sha': digest, 'w': width, 'h': height,
                         'gt_box': gt_box, 'gt_cls': gt_cls, 'session': row['session'], 'origin': row['origin']})
        splits[split] = rows
    sessions = {split: {r['session'] for r in rows} for split, rows in splits.items()}
    for session in sorted(sessions.get('dev', set()) & sessions.get('test', set())):
        errors.append(f'session "{session}" có ảnh ở cả dev/ và test/; chia theo session, không chia từng ảnh')
    if not splits.get('test'):
        errors.append('test/ chưa có ảnh')
    return splits, errors


def counts(rows, nc):
    per = np.zeros(nc, int)
    for r in rows:
        per += np.bincount(r['gt_cls'], minlength=nc)
    return per, sum(1 for r in rows if not len(r['gt_cls']))


def cmd_check(data: Path = DATA) -> int:
    splits, errors = scan(data)
    names = classes()
    for split, rows in splits.items():
        per, negatives = counts(rows, len(names))
        n_sessions = len({r['session'] for r in rows})
        print(f'{split}: {len(rows)} ảnh từ {n_sessions} session, {negatives} ảnh không có vật, {per.sum()} vật')
        for i, name in enumerate(names):
            flag = '' if per[i] >= MIN_SUPPORT else f'  (< {MIN_SUPPORT}: chưa đủ để kết luận)'
            print(f'  {i:2d} {name:16s} {per[i]:4d}{flag}')
    for e in errors[:50]:
        print('LỖI', e)
    if len(errors) > 50:
        print(f'... và {len(errors) - 50} lỗi khác')
    return 1 if errors else 0


# ----------------------------------------------------------------------------- lock
def cmd_lock(name: str, data: Path = DATA, lock_dir: Path = ev.LOCK_DIR) -> int:
    splits, errors = scan(data)
    if errors:
        raise SystemExit(f'{len(errors)} lỗi, ví dụ {errors[:3]}; chạy check và sửa trước khi đóng băng')
    items = [{'split': r['split'], 'image': ev.rel(r['image']), 'image_sha256': r['sha'],
              'label': ev.rel(r['label']), 'label_sha256': ev.sha256(r['label']),
              'session': r['session'], 'origin': r['origin']}
             for split in SPLITS for r in splits.get(split, [])]
    body = {'name': name, 'kind': 'openvocab_test', 'names': classes(), 'data_root': ev.rel(data), 'items': items}
    body['lock_sha256'] = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    body['created_at'] = _now()
    out = lock_dir / f'{name}.lock'
    if out.exists():
        raise SystemExit(f'{out} đã có; tập đã đóng băng không sửa, tạo phiên bản mới (plan 5.5)')
    lock_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(body, indent=1) + '\n', encoding='utf-8')
    print(f'{ev.rel(out)}: ' + ', '.join(f"{s} {sum(i['split'] == s for i in items)} ảnh" for s in SPLITS)
          + f", lock_sha256 {body['lock_sha256'][:16]}")
    return 0


# ----------------------------------------------------------------------------- inference
def artifact_meta() -> dict:
    return json.loads((ROOT / ov.config()['artifact'] / 'teacher_artifact.json').read_text(encoding='utf-8'))


def artifact_digest() -> str:
    return hashlib.sha256(json.dumps(artifact_meta()['files'], sort_keys=True).encode()).hexdigest()


def raw_outputs(images, negatives: bool, cache_dir: Path) -> dict:
    """{image sha: {'rows', 'ms', 'device'}}: every box above FLOOR with its phrase scores. Cached per
    (prompt, thresholds, artifact) so the sweep and later reruns need no new inference."""
    text = ov.prompt(negatives)
    text_threshold = ov.config()['thresholds']['text']
    key = hashlib.sha256(json.dumps([text, FLOOR, text_threshold, artifact_digest()]).encode()).hexdigest()[:16]
    path = cache_dir / f'raw_{key}.json'
    cache = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    todo = [im for im in images if im['sha'] not in cache]
    for n, im in enumerate(todo, 1):
        with Image.open(im['image']) as raw:
            pil = ImageOps.exif_transpose(raw).convert('RGB')     # what the backend does with an upload
        if n == 1:   # warm-up: model load and first CUDA call stay out of the timing
            ov.infer(pil, text, FLOOR, text_threshold, phrase_scores=True)
        started = time.perf_counter()
        rows = ov.infer(pil, text, FLOOR, text_threshold, phrase_scores=True)
        ms = (time.perf_counter() - started) * 1000
        cache[im['sha']] = {'ms': round(ms, 1), 'device': ov._state.get('device'),
                            'rows': [{'label': r['label'], 'score': round(r['score'], 5), 'box': [round(v, 2) for v in r['box']],
                                      'phrase_scores': {p: round(s, 5) for p, s in r['phrase_scores'].items()}} for r in rows]}
        if n % 25 == 0 or n == len(todo):
            _write_json(path, cache)
            print(f"  {'+ lớp mồi' if negatives else 'prompt gốc'}: {n}/{len(todo)} ảnh")
    return {'cache': ev.rel(path), 'prompt': text, 'by_image': {im['sha']: cache[im['sha']] for im in images}}


# ----------------------------------------------------------------------------- metrics
def prf(tp: int, fp: int, n_gt: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / n_gt if n_gt else None
    if not n_gt:
        f1 = None
    elif not tp:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {'tp': int(tp), 'fp': int(fp), 'n_gt': int(n_gt), 'precision': precision, 'recall': recall, 'f1': f1,
            'precision_ci95': wilson(int(tp), int(tp + fp)), 'recall_ci95': wilson(int(tp), int(n_gt))}


def predict(rows, im, labeling, threshold=None, class_box=None):
    kept = rows if threshold is None else [r for r in rows if r['score'] > threshold]
    return ov.select(kept, im['w'], im['h'], [], labeling, class_box)


def score(images, preds, names) -> dict:
    """preds[i]: objects selected for images[i] -> per-class P/R/F1/AP50, micro totals, negatives."""
    nc, cid = len(names), {n: i for i, n in enumerate(names)}
    tp, fp, n_gt = np.zeros(nc, int), np.zeros(nc, int), np.zeros(nc, int)
    all_tp, all_conf, all_cls, all_gt = [], [], [], []
    neg_images = neg_fp = 0
    for im, objs in zip(images, preds):
        pb = np.array([o['box'] for o in objs], float).reshape(-1, 4)
        pc = np.array([cid[o['concept']] for o in objs], int)
        correct = ev.match(pb, pc, im['gt_box'], im['gt_cls'])
        all_tp.append(correct); all_conf.append(np.array([o['score'] for o in objs], float))
        all_cls.append(pc); all_gt.append(im['gt_cls'])
        for c in range(nc):
            sel = pc == c
            tp[c] += int(correct[sel, 0].sum()); fp[c] += int((~correct[sel, 0]).sum())
        n_gt += np.bincount(im['gt_cls'], minlength=nc)
        if not len(im['gt_cls']):
            neg_images += 1; neg_fp += len(objs)
    cat = lambda xs, shape: np.concatenate(xs) if xs else np.zeros(shape)  # noqa: E731
    ap = ev.ap_per_class(cat(all_tp, (0, len(ev.IOUS))), cat(all_conf, 0), cat(all_cls, 0).astype(int),
                         cat(all_gt, 0).astype(int), nc)[:, 0]
    per = {}
    for c, name in enumerate(names):
        per[name] = prf(tp[c], fp[c], n_gt[c]) | {'ap50': None if np.isnan(ap[c]) else float(ap[c])}
    present = ~np.isnan(ap)
    return {'classes': per, 'micro': prf(tp.sum(), fp.sum(), n_gt.sum()),
            'map50': float(np.nanmean(ap)) if present.any() else None,
            'negative_images': neg_images, 'fp_per_negative_image': neg_fp / neg_images if neg_images else None}


def choose_thresholds(sweep: dict, names) -> dict:
    """Per class: the grid threshold with the best F1 (ties -> the stricter one). F1 = 0 everywhere with
    enough objects -> 'disable'; no objects -> keep the demo threshold."""
    out = {}
    for name in names:
        n_gt = sweep[GRID[0]]['classes'][name]['n_gt']
        f1 = {t: sweep[t]['classes'][name]['f1'] for t in GRID}
        if not n_gt:
            out[name] = {'threshold': None, 'action': 'keep_default', 'n_gt': 0, 'f1': None,
                         'note': 'không có vật lớp này trong tập chọn ngưỡng'}
            continue
        best = max(f1.values())
        if best == 0:
            out[name] = {'threshold': None, 'action': 'disable' if n_gt >= MIN_SUPPORT else 'keep_default',
                         'n_gt': int(n_gt), 'f1': 0.0, 'note': 'F1 = 0 ở mọi ngưỡng'}
            continue
        t = max(t for t, v in f1.items() if v == best)
        out[name] = {'threshold': t, 'action': 'set', 'n_gt': int(n_gt), 'f1': best,
                     'note': '' if n_gt >= MIN_SUPPORT else f'ít dữ liệu (< {MIN_SUPPORT} vật)'}
    return out


def class_box_of(choice: dict) -> dict:
    default = ov.config()['thresholds']['box']
    return {name: (1.0 if c['action'] == 'disable' else c['threshold'] if c['action'] == 'set' else default)
            for name, c in choice.items()}


def evaluate(splits: dict, raws: dict, names) -> dict:
    """All variants: sweep per split, thresholds chosen on dev (test if there is no dev), then measured."""
    choose_on = 'dev' if splits.get('dev') else 'test'
    result = {}
    for vid, (negatives, labeling, _) in VARIANTS.items():
        by_image = raws[negatives]['by_image']
        sweep = {}
        for split, images in splits.items():
            rows = [by_image[im['sha']]['rows'] for im in images]
            sweep[split] = {t: score(images, [predict(r, im, labeling, t) for r, im in zip(rows, images)], names) for t in GRID}
        choice = choose_thresholds(sweep[choose_on], names)
        boxes = class_box_of(choice)
        final = {split: score(images, [predict(by_image[im['sha']]['rows'], im, labeling, class_box=boxes) for im in images], names)
                 for split, images in splits.items()}
        result[vid] = {'negative_prompt': negatives, 'labeling': labeling, 'sweep': sweep, 'chosen_on': choose_on,
                       'thresholds': choice, 'class_box': boxes, 'final': final}
    best = max(result, key=lambda v: (result[v]['final'][choose_on]['micro']['f1'] or 0, v == 'demo'))
    return {'variants': result, 'recommended': best, 'chosen_on': choose_on}


def gate(variant: dict, split: str) -> dict:
    rows, verdicts = {}, []
    for name in bulky():
        m = variant['final'][split]['classes'][name]
        if m['n_gt'] < MIN_SUPPORT or m['precision'] is None:
            verdict = 'thiếu dữ liệu'
        else:
            verdict = 'đạt' if m['precision'] >= GATE_PRECISION else 'chưa đạt'
        rows[name] = m | {'verdict': verdict}
        verdicts.append(verdict)
    overall = 'thiếu dữ liệu' if 'thiếu dữ liệu' in verdicts else 'đạt' if all(v == 'đạt' for v in verdicts) else 'chưa đạt'
    return {'split': split, 'threshold': GATE_PRECISION, 'classes': rows, 'overall': overall}


def latency(raws: dict) -> dict:
    out = {}
    for negatives, raw in raws.items():
        ms = np.array([v['ms'] for v in raw['by_image'].values()], float)
        devices = sorted({v['device'] for v in raw['by_image'].values() if v['device']})
        out['negative' if negatives else 'demo'] = {'n': int(ms.size), 'devices': devices,
                                                    'median_ms': float(np.median(ms)) if ms.size else None,
                                                    'p95_ms': float(np.percentile(ms, 95)) if ms.size else None}
    return out


# ----------------------------------------------------------------------------- run
def load_locked(lock: dict) -> dict:
    names = classes()
    splits = {}
    for item in lock['items']:
        image, label = ROOT / item['image'], ROOT / item['label']
        with Image.open(image) as im:
            width, height = im.size
        gt_box, gt_cls, errors = parse_label(label, width, height, len(names))
        if errors:
            raise SystemExit(f'{errors[:3]}')
        splits.setdefault(item['split'], []).append({'split': item['split'], 'image': image, 'label': label,
                                                     'sha': item['image_sha256'], 'w': width, 'h': height,
                                                     'gt_box': gt_box, 'gt_cls': gt_cls,
                                                     'session': item.get('session'), 'origin': item.get('origin')})
    return splits


def locked_rows(lock: dict) -> list[dict]:
    """Manifest rows of the locked images (source, licence); the lock itself only pins hashes."""
    manifest = {r['image']: r for r in load_manifest(ROOT / lock['data_root'])}
    return [manifest.get(Path(i['image']).name) or {'split': i['split'], 'session': i.get('session'), 'origin': i.get('origin', 'own')}
            for i in lock['items']]


def cmd_run(lock_path: Path, cache_dir: Path | None = None, card_dir: Path = ev.SCORE_DIR, doc: Path | None = DOC) -> dict:
    lock = ev.verify_lock(lock_path)
    if lock.get('kind') != 'openvocab_test':
        raise SystemExit(f'{lock_path.name}: không phải lock của tập open-vocab')
    names = classes()
    if lock['names'] != names:
        raise SystemExit('Danh sách lớp trong config đã đổi so với lúc khóa tập; khóa phiên bản tập mới')
    splits = load_locked(lock)
    images = [im for split in SPLITS for im in splits.get(split, [])]
    cache_dir = cache_dir or ROOT / lock['data_root'] / '.cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    raws = {neg: raw_outputs(images, neg, cache_dir) for neg in (False, True)}
    evaluation = evaluate(splits, raws, names)
    rec = evaluation['variants'][evaluation['recommended']]
    report_split = 'test'
    card = {
        'kind': 'openvocab_eval', 'created_at': _now(), 'git_commit': _git(),
        'lock': {'name': lock['name'], 'lock_sha256': lock['lock_sha256'], 'path': ev.rel(lock_path)},
        'images': {s: len(v) for s, v in splits.items()},
        'sessions': {s: len({im['session'] for im in v}) for s, v in splits.items()},
        'sources_markdown': sources_markdown(locked_rows(lock)),
        'counts': {s: dict(zip(names, map(int, counts(v, len(names))[0]))) | {'_negative_images': counts(v, len(names))[1]}
                   for s, v in splits.items()},
        'model': {'artifact': ov.config()['artifact'], 'artifact_files_sha256': artifact_digest(),
                  'model_id': artifact_meta().get('model_id')},
        'protocol': {'grid': GRID, 'text_threshold': ov.config()['thresholds']['text'], 'iou': 0.5,
                     'nms_iou': ov.config()['thresholds']['nms_iou'], 'max_area_ratio': ov.config()['thresholds']['max_area_ratio'],
                     'yolo_suppression': False, 'min_support': MIN_SUPPORT, 'prompts': {str(k): v['prompt'] for k, v in raws.items()},
                     'cache': {str(k): v['cache'] for k, v in raws.items()}},
        'demo_operating_point': ov.config()['thresholds']['box'],
        'recommended': evaluation['recommended'], 'chosen_on': evaluation['chosen_on'],
        'variants': evaluation['variants'],          # float threshold keys; stringified only when written
        'gate_stage4': gate(rec, report_split), 'latency': latency(raws),
    }
    card_dir.mkdir(parents=True, exist_ok=True)
    out = card_dir / f"openvocab_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    _write_json(out, card)
    if doc is not None:
        doc.write_text(render(card, names), encoding='utf-8')
    print(f"{ev.rel(out)}; đề xuất: {evaluation['recommended']}; cổng giai đoạn 4: {card['gate_stage4']['overall']}")
    return card


# ----------------------------------------------------------------------------- report
def _f(x, digits=2):
    return '–' if x is None else f'{x:.{digits}f}'


def _ci(m, key):
    ci = m.get(f'{key}_ci95')
    return '' if not ci else f' ({ci[0]:.2f}–{ci[1]:.2f})'


def render(card: dict, names) -> str:
    cfg = ov.config()['concepts']
    vi = lambda n: cfg[n]['label_vi']  # noqa: E731
    V = card['variants']
    rec_id, split, chosen_on = card['recommended'], 'test', card['chosen_on']
    rec = V[rec_id]
    demo_t = min(GRID, key=lambda t: abs(t - card['demo_operating_point']))
    L = ['# Đánh giá nhánh nhận diện mở rộng (Grounding DINO)', '',
         f"Tự sinh bởi `eval/run_openvocab_eval.py run` lúc {card['created_at']} (commit `{card['git_commit']}`). "
         'Không sửa tay: chạy lại lệnh để cập nhật. Cấu hình demo **chưa đổi**; mọi đề xuất dưới đây chờ duyệt.', '',
         '## Dữ liệu', '',
         f"Tập khóa `{card['lock']['name']}` (lock_sha256 `{card['lock']['lock_sha256'][:16]}`), gán nhãn tay theo "
         '`docs/OPENVOCAB_TEST_GUIDE.md`. ' + ', '.join(
             f"{s}: {card['images'][s]} ảnh từ {card['sessions'][s]} session ({card['counts'][s]['_negative_images']} ảnh không có vật)"
             for s in SPLITS if s in card['images']) + '. Dev và test không chung session nào.', '',
         '| Lớp | Tên | ' + ' | '.join(s for s in SPLITS if s in card['counts']) + ' |',
         '|---|---|' + '---:|' * sum(s in card['counts'] for s in SPLITS)]
    for n in names:
        L.append(f'| `{n}` | {vi(n)} | ' + ' | '.join(str(card['counts'][s][n]) for s in SPLITS if s in card['counts']) + ' |')
    if chosen_on == 'test':
        L += ['', '> **Không có tập dev:** ngưỡng được chọn và đo trên cùng tập test, nên số ở ngưỡng đề xuất là **lạc quan**.']
    p = card['protocol']
    L += ['', '## Cách đo', '',
          f"- Model `{card['model']['model_id']}` (artifact `{card['model']['artifact']}`, hash file `{card['model']['artifact_files_sha256'][:16]}`), "
          f"text threshold {p['text_threshold']}, ảnh xoay theo EXIF như backend, NMS IoU {p['nms_iou']}, bỏ box > {p['max_area_ratio']:.0%} ảnh như demo.",
          '- Khớp box với nhãn: cùng lớp, IoU ≥ 0.5, mỗi nhãn khớp tối đa một box. AP50 nội suy 101 điểm, tính trên các box có score > ngưỡng.',
          '- **Chưa tính** bước bỏ box trùng khung YOLO và bước người dùng bấm xác nhận: đây là số của riêng nhánh mở rộng.',
          f"- Ngưỡng từng lớp: chọn trên **{chosen_on}** theo F1 lớn nhất (bằng nhau thì lấy ngưỡng cao hơn), áp sau NMS; lớp không có vật trên {chosen_on} giữ {demo_t}; "
          f'F1 = 0 ở mọi ngưỡng với ≥ {MIN_SUPPORT} vật thì đề xuất tắt lớp.',
          '- Lớp mồi (negative prompt): `' + '`, `'.join(ov.config()['negative_phrases']) + '`. Box có nhãn là lớp mồi bị bỏ; nó vẫn tham gia NMS nên che box vật yếu hơn ở cùng chỗ.',
          '- "Nhãn gộp" = chuỗi nhãn Grounding DINO trả về, lấy cụm đứng đầu (cách demo đang làm). "Cụm điểm cao nhất" = cụm trong prompt có xác suất token cao nhất cho box đó.', '',
          f'## So sánh 4 cấu hình (tập {split})', '',
          f'| Cấu hình | P @{demo_t} | R @{demo_t} | F1 @{demo_t} | FP/ảnh âm @{demo_t} | mAP50 | P ngưỡng riêng | R ngưỡng riêng | F1 ngưỡng riêng | FP/ảnh âm ngưỡng riêng |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for vid, (_, _, name) in VARIANTS.items():
        at = V[vid]['sweep'][split][demo_t]; fin = V[vid]['final'][split]
        mark = ' **(đề xuất)**' if vid == rec_id else ''
        L.append(f"| {name}{mark} | {_f(at['micro']['precision'])} | {_f(at['micro']['recall'])} | {_f(at['micro']['f1'])} | "
                 f"{_f(at['fp_per_negative_image'])} | {_f(V[vid]['sweep'][split][GRID[0]]['map50'])} | {_f(fin['micro']['precision'])} | "
                 f"{_f(fin['micro']['recall'])} | {_f(fin['micro']['f1'])} | {_f(fin['fp_per_negative_image'])} |")
    how = 'không nhìn tập test' if chosen_on == 'dev' else 'chọn trên chính tập test nên lạc quan'
    L += ['', f"Cấu hình đề xuất được chọn theo F1 tổng trên **{chosen_on}** ở ngưỡng riêng ({how}). "
          f"mAP50 tính trên mọi box có score > {GRID[0]}.", '']
    g = card['gate_stage4']
    L += [f'## Cổng giai đoạn 4: precision lớp cồng kềnh ≥ {g["threshold"]} trên {g["split"]}', '',
          f'Cấu hình: {VARIANTS[rec_id][2]}, ngưỡng riêng. **Kết luận: {g["overall"]}.**', '',
          '| Lớp | Vật | Box dự đoán | Precision (CI95 Wilson) | Recall | Kết luận |', '|---|---:|---:|---|---:|---|']
    for n, m in g['classes'].items():
        L.append(f"| {vi(n)} | {m['n_gt']} | {m['tp'] + m['fp']} | {_f(m['precision'])}{_ci(m, 'precision')} | {_f(m['recall'])} | {m['verdict']} |")
    L += ['', f'Lớp có dưới {MIN_SUPPORT} vật được ghi "thiếu dữ liệu" thay vì đạt hay chưa đạt.', '',
          f'## Ngưỡng đề xuất từng lớp ({VARIANTS[rec_id][2]})', '',
          f'| Lớp | Ngưỡng | F1 {chosen_on} | Vật {chosen_on} | P {split} (CI95) | R {split} (CI95) | AP50 {split} | Ghi chú |',
          '|---|---:|---:|---:|---|---|---:|---|']
    for n in names:
        c, m = rec['thresholds'][n], rec['final'][split]['classes'][n]
        t = {'set': _f(c['threshold']), 'disable': 'tắt', 'keep_default': f'{demo_t} (giữ)'}[c['action']]
        L.append(f"| {vi(n)} | {t} | {_f(c['f1'])} | {c['n_gt']} | {_f(m['precision'])}{_ci(m, 'precision')} | "
                 f"{_f(m['recall'])}{_ci(m, 'recall')} | {_f(m['ap50'])} | {c['note']} |")
    shown = [rec_id] if rec_id == 'demo' else ['demo', rec_id]
    for vid in shown:
        L += ['', f'## Quét ngưỡng từng lớp, tập {split}: {VARIANTS[vid][2]}', '',
              'Mỗi ô: precision / recall / AP50. "–" = không có box dự đoán hoặc không có vật.', '',
              '| Lớp | ' + ' | '.join(f'{t:.2f}' for t in GRID) + ' |', '|---|' + '---|' * len(GRID)]
        for n in names:
            cells = []
            for t in GRID:
                m = V[vid]['sweep'][split][t]['classes'][n]
                cells.append(f"{_f(m['precision'])} / {_f(m['recall'])} / {_f(m['ap50'])}")
            L.append(f'| {vi(n)} | ' + ' | '.join(cells) + ' |')
    L += ['', card['sources_markdown']]
    L += ['', '## Thời gian một ảnh (chỉ chạy model, không gồm YOLO)', '', '| Prompt | Thiết bị | Ảnh | Trung vị (ms) | p95 (ms) |', '|---|---|---:|---:|---:|']
    for k, v in card['latency'].items():
        L.append(f"| {'gốc' if k == 'demo' else '+ lớp mồi'} | {', '.join(v['devices']) or '–'} | {v['n']} | {_f(v['median_ms'], 0)} | {_f(v['p95_ms'], 0)} |")
    L += ['', 'Thời gian lấy từ lần chạy đầu của mỗi ảnh (kết quả được lưu đệm); máy đang chạy việc khác thì số chậm hơn.', '',
          '## Giới hạn', '',
          f'- Lớp có dưới {MIN_SUPPORT} vật: số chỉ để tham khảo, khoảng tin cậy rất rộng.',
          '- Lớp mồi được chọn từ ảnh người dùng gửi ngày 04/12/2026; ảnh đó không được nằm trong tập này.',
          '- Chỉ đo khung và tên lớp; chưa đo việc người dùng xác nhận "Đúng/Không phải" hay thùng theo thành phố.', '']
    return '\n'.join(L)


# ----------------------------------------------------------------------------- utils
def _now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _git():
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:   # noqa: BLE001
        return None


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def _write_json(path: Path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(_jsonable(data), ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    sub.add_parser('init')
    pr = sub.add_parser('prepare', help='ảnh nhóm tự chụp, một session (buổi chụp / địa điểm) mỗi lần')
    pr.add_argument('--src', type=Path, required=True); pr.add_argument('--split', required=True, choices=SPLITS)
    pr.add_argument('--session', required=True, help='tên buổi chụp hoặc địa điểm, ví dụ "2026-12-06 Hoa Khanh"')
    ex = sub.add_parser('import-external', help='ảnh dataset ngoài, chỉ vào dev/; nhãn gốc không dùng')
    ex.add_argument('--src', type=Path, required=True)
    ex.add_argument('--license', required=True, help='giấy phép, ví dụ "CC BY 4.0"')
    ex.add_argument('--source-url', required=True, help='link trang dataset')
    ex.add_argument('--dataset', help='tên dataset (mặc định: lấy từ link)')
    ex.add_argument('--session', help='mặc định "ngoài: <tên dataset>"')
    sub.add_parser('check')
    lk = sub.add_parser('lock'); lk.add_argument('--name', required=True)
    rn = sub.add_parser('run'); rn.add_argument('--lock', type=Path, required=True)
    rn.add_argument('--no-doc', action='store_true', help='không ghi đè docs/eval_openvocab.md')
    args = parser.parse_args(argv)
    if args.cmd == 'init':
        return cmd_init()
    if args.cmd == 'prepare':
        return cmd_prepare(args.src, args.split, args.session)
    if args.cmd == 'import-external':
        return cmd_import_external(args.src, args.license, args.source_url, args.dataset, args.session)
    if args.cmd == 'check':
        return cmd_check()
    if args.cmd == 'lock':
        return cmd_lock(args.name)
    cmd_run(args.lock, doc=None if args.no_doc else DOC)
    return 0


if __name__ == '__main__':
    sys.exit(main())
