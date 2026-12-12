"""Manual labelling (by hand only, no model suggestions) for the hand-labelled sets under data/.

A set is any folder data/<set>/ with a classes.txt and <split>/images/: vn_selfshot_test, openvocab_test,
train_pool (eval/handlabel.py layout). Labels are YOLO txt files in <split>/labels/; an empty file means
"no object". Images that belong to a locked evaluation set cannot be changed (the lock would break).
"""
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel, Field, field_validator

from .decision_engine import ROOT

router = APIRouter(prefix='/api/label', tags=['Manual labelling'])
DATA = ROOT / 'data'
LOCKS = ROOT / 'eval/locks'
IMG_EXT = {'.jpg', '.jpeg', '.png', '.webp'}


class LabelBox(BaseModel):
    cls: int = Field(ge=0)
    box: tuple[float, float, float, float]   # normalised x1, y1, x2, y2

    @field_validator('box')
    @classmethod
    def normalised(cls, b):
        if not (all(math.isfinite(v) for v in b) and 0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1):
            raise ValueError('box must be normalised xyxy inside the image')
        return b


class LabelSave(BaseModel):
    boxes: list[LabelBox] = Field(max_length=500)
    labeler: str = Field(min_length=1, max_length=60)


def _sets() -> dict:
    out = {}
    for listed in sorted(DATA.glob('*/classes.txt')):
        classes = listed.read_text(encoding='utf-8').split()
        for split in sorted(p for p in listed.parent.iterdir() if (p / 'images').is_dir()):
            out[f'{listed.parent.name}/{split.name}'] = {'dir': split, 'classes': classes}
    return out


def _set(folder: str, split: str) -> dict:
    s = _sets().get(f'{folder}/{split}')
    if s is None:
        raise HTTPException(404, 'Không có tập ảnh này.')
    return s


def _image(s: dict, name: str) -> Path:
    path = (s['dir'] / 'images' / name).resolve()
    if path.parent != (s['dir'] / 'images').resolve() or path.suffix.lower() not in IMG_EXT or not path.is_file():
        raise HTTPException(404, 'Không có ảnh này.')
    return path


def _locked(path: Path) -> str | None:
    for lock in LOCKS.glob('*.lock'):
        body = json.loads(lock.read_text(encoding='utf-8'))
        if any((ROOT / i['image']).resolve() == path for i in body.get('items', [])):
            return body.get('name', lock.stem)
    return None


@router.get('/sets')
def sets():
    out = []
    for key, s in _sets().items():
        images = [p for p in (s['dir'] / 'images').iterdir() if p.suffix.lower() in IMG_EXT]
        labeled = sum((s['dir'] / 'labels' / f'{p.stem}.txt').exists() for p in images)
        out.append({'id': key, 'classes': s['classes'], 'images': len(images), 'labeled': labeled})
    return {'sets': out}


@router.get('/sets/{folder}/{split}/images')
def images(folder: str, split: str):
    s = _set(folder, split)
    rows = []
    for p in sorted((s['dir'] / 'images').iterdir()):
        if p.suffix.lower() not in IMG_EXT:
            continue
        label = s['dir'] / 'labels' / f'{p.stem}.txt'
        rows.append({'name': p.name, 'labeled': label.exists(),
                     'boxes': len(label.read_text(encoding='utf-8').splitlines()) if label.exists() else 0})
    return {'id': f'{folder}/{split}', 'classes': s['classes'], 'images': rows}


@router.get('/sets/{folder}/{split}/images/{name}/file')
def image_file(folder: str, split: str, name: str):
    return FileResponse(_image(_set(folder, split), name), headers={'Cache-Control': 'no-cache'})


@router.get('/sets/{folder}/{split}/images/{name}/labels')
def get_labels(folder: str, split: str, name: str):
    s = _set(folder, split)
    path = _image(s, name)
    with Image.open(path) as im:
        width, height = im.size
    label = s['dir'] / 'labels' / f'{path.stem}.txt'
    boxes = []
    if label.exists():
        for line in label.read_text(encoding='utf-8').splitlines():
            parts = line.split()
            if len(parts) == 5:
                c, cx, cy, w, h = int(parts[0]), *map(float, parts[1:])
                boxes.append({'cls': c, 'box': [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]})
    return {'name': path.name, 'width': width, 'height': height, 'labeled': label.exists(), 'boxes': boxes,
            'locked_by': _locked(path)}


@router.put('/sets/{folder}/{split}/images/{name}/labels')
def put_labels(folder: str, split: str, name: str, body: LabelSave):
    s = _set(folder, split)
    path = _image(s, name)
    lock = _locked(path)
    if lock:
        raise HTTPException(409, f'Ảnh thuộc tập đã khóa "{lock}": không sửa nhãn, tạo phiên bản tập mới.')
    if any(b.cls >= len(s['classes']) for b in body.boxes):
        raise HTTPException(400, 'Nhãn không thuộc danh sách lớp của tập này.')
    lines = [f'{b.cls} {(b.box[0] + b.box[2]) / 2:.6f} {(b.box[1] + b.box[3]) / 2:.6f} '
             f'{b.box[2] - b.box[0]:.6f} {b.box[3] - b.box[1]:.6f}' for b in body.boxes]
    labels = s['dir'] / 'labels'
    labels.mkdir(exist_ok=True)
    tmp = labels / f'{path.stem}.tmp'
    tmp.write_text(''.join(f'{x}\n' for x in lines), encoding='utf-8')
    tmp.replace(labels / f'{path.stem}.txt')
    with (s['dir'] / 'label_log.jsonl').open('a', encoding='utf-8') as log:
        log.write(json.dumps({'image': path.name, 'boxes': len(lines), 'labeler': body.labeler.strip(),
                              'at': datetime.now(timezone.utc).isoformat(timespec='seconds')}, ensure_ascii=False) + '\n')
    return {'saved': True, 'boxes': len(lines)}
