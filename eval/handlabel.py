"""Shared machinery of the hand-labelled evaluation sets (openvocab_test, vn_selfshot_test).

One folder per set under data/ (never committed): <split>/images/<hash>.jpg, <split>/labels/<hash>.txt
(YOLO; an EMPTY file = an image without any object of the set's classes), classes.txt, manifest.json.
  init     folders + classes.txt
  ingest   copy photos into a split: EXIF rotation baked in, every metadata field (GPS) dropped, named by
           hash, duplicates skipped; one manifest row per image (split, session, origin, extra fields)
  scan     every image has a manifest row and a label file, stays in the split it was imported into,
           external images only where the set allows them, a session never spans two splits
  lock     eval/locks/<name>.lock, readable by eval/run_eval.py (items: image/label paths + SHA-256)
"""
from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
IMG_EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


@dataclass(frozen=True)
class SetSpec:
    kind: str                           # lock 'kind'
    data: Path
    names: tuple[str, ...]              # class id = position
    splits: tuple[str, ...]
    readme: str
    external_split: str | None = None   # the only split outside datasets may enter (None: never)
    required_fields: tuple[str, ...] = field(default_factory=tuple)   # extra manifest fields every own photo needs


def rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(Path(path).resolve())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def write_json(path: Path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    tmp.replace(path)


def init(spec: SetSpec) -> int:
    for split in spec.splits:
        for sub in ('images', 'labels'):
            (spec.data / split / sub).mkdir(parents=True, exist_ok=True)
    listed = spec.data / 'classes.txt'
    if listed.exists() and listed.read_text(encoding='utf-8').split() != list(spec.names):
        raise SystemExit(f'{listed} khác danh sách lớp hiện tại; tạo thư mục dữ liệu mới')
    listed.write_text('\n'.join(spec.names) + '\n', encoding='utf-8')
    (spec.data / 'README.txt').write_text(spec.readme, encoding='utf-8')
    print(f"{rel(spec.data)}: {', '.join(spec.splits)} (images, labels), {len(spec.names)} lớp trong classes.txt")
    return 0


def load_manifest(data: Path) -> list[dict]:
    path = data / 'manifest.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else []


def save_manifest(rows: list[dict], data: Path):
    write_json(data / 'manifest.json', rows)


def clean_text(value: str, flag: str, example: str) -> str:
    value = (value or '').strip()
    if not 1 <= len(value) <= 80 or not value.isprintable():
        raise SystemExit(f'{flag} cần 1-80 ký tự (ví dụ "{example}")')
    return value


def clean_session(session: str) -> str:
    return clean_text(session, '--session (tên buổi chụp hoặc địa điểm)', '06/12 Hoa Khanh')


def check_session_split(rows: list[dict], session: str, split: str):
    other = sorted({r['split'] for r in rows if r['session'] == session and r['split'] != split})
    if other:
        raise SystemExit(f'Session "{session}" đã có ảnh ở {other[0]}/; một session chỉ được nằm ở một phần (dev hoặc test)')


def ingest(spec: SetSpec, src: Path, split: str, session: str, origin: str, extra: dict | None = None) -> dict:
    if split not in spec.splits:
        raise SystemExit(f"split phải là một trong {', '.join(spec.splits)}")
    if origin == 'external' and split != spec.external_split:
        raise SystemExit(f'Tập {spec.kind} không nhận ảnh từ dataset ngoài vào {split}/')
    missing = [f for f in spec.required_fields if origin == 'own' and not (extra or {}).get(f)]
    if missing:
        raise SystemExit(f'Thiếu {missing} cho ảnh tự chụp')
    out = spec.data / split / 'images'
    if not out.is_dir():
        raise SystemExit('Chưa có thư mục dữ liệu; chạy init trước')
    rows = load_manifest(spec.data)
    check_session_split(rows, session, split)
    existing = {p.stem for s in spec.splits for p in (spec.data / s / 'images').glob('*')}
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
                     'source_name': path.name, 'added_at': now()} | (extra or {}))
        added += 1
    save_manifest(rows, spec.data)
    print(f'{split} / session "{session}": thêm {added} ảnh, bỏ {duplicate} ảnh trùng, '
          f'{len(unreadable)} ảnh không đọc được {unreadable[:5]}')
    return {'added': added, 'duplicate': duplicate, 'unreadable': unreadable}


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


def scan(spec: SetSpec):
    """-> ({split: [image dict]}, errors). Image dict: image, label, sha, w, h, gt_box, gt_cls, session, origin, row."""
    data = spec.data
    listed = data / 'classes.txt'
    errors = []
    if not listed.exists() or listed.read_text(encoding='utf-8').split() != list(spec.names):
        errors.append('classes.txt thiếu hoặc khác thứ tự lớp hiện tại (chạy init)')
    manifest = {r['image']: r for r in load_manifest(data)}
    splits, seen = {}, {}
    for split in spec.splits:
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
            if row['origin'] == 'external' and split != spec.external_split:
                where = f'{spec.external_split}/' if spec.external_split else 'tập khác'
                errors.append(f'{split}/images/{image.name}: ảnh từ dataset ngoài chỉ được nằm trong {where}')
                continue
            digest = sha256(image)
            if digest in seen:
                errors.append(f'{split}/images/{image.name}: trùng ảnh {seen[digest]}')
                continue
            seen[digest] = f'{split}/images/{image.name}'
            gt_box, gt_cls, bad = parse_label(label, width, height, len(spec.names))
            errors += bad
            rows.append({'split': split, 'image': image, 'label': label, 'sha': digest, 'w': width, 'h': height,
                         'gt_box': gt_box, 'gt_cls': gt_cls, 'session': row['session'], 'origin': row['origin'], 'row': row})
        splits[split] = rows
    sessions = {split: {r['session'] for r in rows} for split, rows in splits.items()}
    for i, a in enumerate(spec.splits):
        for b in spec.splits[i + 1:]:
            for session in sorted(sessions.get(a, set()) & sessions.get(b, set())):
                errors.append(f'session "{session}" có ảnh ở cả {a}/ và {b}/; chia theo session, không chia từng ảnh')
    if not splits.get('test'):
        errors.append('test/ chưa có ảnh')
    return splits, errors


def counts(rows, nc):
    per = np.zeros(nc, int)
    for r in rows:
        per += np.bincount(r['gt_cls'], minlength=nc)
    return per, sum(1 for r in rows if not len(r['gt_cls']))


def check(spec: SetSpec, min_support: int) -> int:
    splits, errors = scan(spec)
    for split, rows in splits.items():
        per, negatives = counts(rows, len(spec.names))
        n_sessions = len({r['session'] for r in rows})
        print(f'{split}: {len(rows)} ảnh từ {n_sessions} session, {negatives} ảnh không có vật, {per.sum()} vật')
        for i, name in enumerate(spec.names):
            flag = '' if per[i] >= min_support else f'  (< {min_support}: chưa đủ để kết luận)'
            print(f'  {i:2d} {name:16s} {per[i]:4d}{flag}')
    for e in errors[:50]:
        print('LỖI', e)
    if len(errors) > 50:
        print(f'... và {len(errors) - 50} lỗi khác')
    return 1 if errors else 0


def lock(spec: SetSpec, name: str, lock_dir: Path, item_fields: tuple[str, ...] = ()) -> int:
    splits, errors = scan(spec)
    if errors:
        raise SystemExit(f'{len(errors)} lỗi, ví dụ {errors[:3]}; chạy check và sửa trước khi đóng băng')
    items = [{'split': r['split'], 'image': rel(r['image']), 'image_sha256': r['sha'],
              'label': rel(r['label']), 'label_sha256': sha256(r['label']),
              'session': r['session'], 'origin': r['origin']} | {f: r['row'].get(f) for f in item_fields}
             for split in spec.splits for r in splits.get(split, [])]
    body = {'name': name, 'kind': spec.kind, 'names': list(spec.names), 'data_root': rel(spec.data), 'items': items}
    body['lock_sha256'] = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    body['created_at'] = now()
    out = lock_dir / f'{name}.lock'
    if out.exists():
        raise SystemExit(f'{out} đã có; tập đã đóng băng không sửa, tạo phiên bản mới (plan 5.5)')
    lock_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(body, indent=1) + '\n', encoding='utf-8')
    print(f'{rel(out)}: ' + ', '.join(f"{s} {sum(i['split'] == s for i in items)} ảnh" for s in spec.splits)
          + f", lock_sha256 {body['lock_sha256'][:16]}")
    return 0
