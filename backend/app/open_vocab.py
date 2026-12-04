"""Open-vocabulary branch (ADR D9): Grounding DINO tiny looks for things the YOLO detector has no group for
(furniture, bedding, appliances, spray cans...). Local pinned artifact only (the Teacher's), hash-checked
before loading, offline. Every result is a suggestion the user must confirm; nothing here is evaluated.
Disabled with WASTE_OPEN_VOCAB=0. On any failure it returns no objects and says why: never fabricated boxes.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / 'configs/open_vocab_v1.yaml'
logger = logging.getLogger(__name__)
_LOCK = threading.Lock()
_state = {'model': None, 'processor': None, 'device': None, 'failure': None}


@lru_cache(maxsize=1)
def _config(mtime_ns: int) -> dict:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding='utf-8'))
    phrases = {}
    for concept, c in cfg['concepts'].items():
        for p in c['phrases']:
            if p in phrases:
                raise ValueError(f'phrase {p!r} used by {phrases[p]} and {concept}')
            phrases[p] = concept
        if c['danang'] not in cfg['danang_answers']:
            raise ValueError(f'{concept}: unknown danang answer {c["danang"]}')
    cfg['phrase_index'] = sorted(phrases.items(), key=lambda kv: -len(kv[0]))   # longest phrase first
    cfg['prompt'] = ' '.join(f'{p}.' for p, _ in sorted(phrases.items(), key=lambda kv: kv[1]))
    return cfg


def config() -> dict:
    return _config(CONFIG_PATH.stat().st_mtime_ns)


def enabled() -> bool:
    return os.getenv('WASTE_OPEN_VOCAB', '1') != '0'


def _verify_artifact(path: Path) -> dict:
    meta = json.loads((path / 'teacher_artifact.json').read_text(encoding='utf-8'))
    for name, digest in meta['files'].items():
        h = hashlib.sha256()
        with (path / name).open('rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        if h.hexdigest() != digest:
            raise ValueError(f'artifact file {name} does not match its pinned SHA-256')
    return meta


def _load():
    if _state['model'] is not None:
        return
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    cfg = config()
    path = ROOT / cfg['artifact']
    meta = _verify_artifact(path)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu' and not cfg.get('allow_cpu', False):
        raise RuntimeError('no GPU and allow_cpu is false')
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(path, local_files_only=True).to(device).eval()
    _state.update(model=model, processor=processor, device=device, meta=meta)


def capabilities() -> dict:
    cfg = config()
    path = ROOT / cfg['artifact']
    if not enabled():
        return {'status': 'disabled', 'reason': 'Tắt bằng WASTE_OPEN_VOCAB=0.'}
    if not (path / 'teacher_artifact.json').is_file():
        return {'status': 'unavailable', 'reason': 'Thiếu artifact Grounding DINO trên máy.'}
    if _state['failure']:
        return {'status': 'failed', 'reason': _state['failure']}
    loaded = _state['model'] is not None
    return {'status': 'loaded' if loaded else 'not_loaded', 'device': _state['device'],
            'model_id': (_state.get('meta') or {}).get('model_id'), 'concepts': len(cfg['concepts']),
            'reason': 'Model mở rộng thử nghiệm; mọi vật nó tìm ra cần người dùng xác nhận.'}


def concept_of(label: str):
    """Grounding DINO merges neighbouring phrases into one label ('bowl cooking pot pan'): the phrase that
    starts first is the object; among phrases starting at the same place the longest wins."""
    label = label.lower()
    hits = [(label.find(phrase), -len(phrase), phrase, concept) for phrase, concept in config()['phrase_index'] if phrase in label]
    if not hits:
        return None, None
    _, _, phrase, concept = min(hits)
    return concept, phrase


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _inside(a, b):
    """Share of box a inside box b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return ix * iy / area if area > 0 else 0.0


def select(raw, width, height, yolo_boxes):
    """raw: [(label, score, box)] -> concepts kept after NMS and after removing what YOLO already covers."""
    t = config()['thresholds']
    candidates = []
    for label, score, box in sorted(raw, key=lambda r: -r[1]):
        concept, phrase = concept_of(label)
        x1, y1, x2, y2 = [float(v) for v in box]
        box = [max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)]
        if concept is None or box[2] <= box[0] or box[3] <= box[1]:
            continue
        if (box[2] - box[0]) * (box[3] - box[1]) > t['max_area_ratio'] * width * height:
            continue
        if any(_iou(box, y) >= t['overlap_yolo_iou'] or _inside(box, y) >= t['inside_yolo_ioa'] for y in yolo_boxes):
            continue
        if any(_iou(box, k['box']) >= t['nms_iou'] for k in candidates):
            continue
        candidates.append({'concept': concept, 'phrase': phrase, 'label': label, 'score': float(score), 'box': box})
        if len(candidates) >= t['max_objects']:
            break
    return candidates


def detect(image, yolo_boxes) -> dict:
    """-> {'status', 'objects': [...], 'ms', 'reason'?}. Never raises."""
    if not enabled():
        return {'status': 'disabled', 'objects': []}
    started = time.perf_counter()
    try:
        import torch
        with _LOCK:
            _load()
            cfg = config()
            proc, model, device = _state['processor'], _state['model'], _state['device']
            inputs = proc(images=image, text=cfg['prompt'], return_tensors='pt').to(device)
            with torch.inference_mode():
                out = model(**inputs)
            res = proc.post_process_grounded_object_detection(
                out, inputs.input_ids, threshold=cfg['thresholds']['box'], text_threshold=cfg['thresholds']['text'],
                target_sizes=[image.size[::-1]])[0]
        labels = res.get('text_labels', res.get('labels'))
        raw = list(zip(labels, res['scores'].tolist(), res['boxes'].tolist()))
        _state['failure'] = None
        objects = select(raw, image.width, image.height, yolo_boxes)
        return {'status': 'completed', 'objects': objects, 'device': device, 'ms': round((time.perf_counter() - started) * 1000, 1)}
    except Exception as exc:   # optional branch: report and continue with the detector's result only
        logger.exception('Open-vocabulary branch failed')
        _state['failure'] = f'Model mở rộng lỗi: {type(exc).__name__}'
        return {'status': 'failed', 'objects': [], 'reason': _state['failure']}
