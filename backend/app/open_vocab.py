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
DECOY = '__decoy__'     # concept id of a negative-prompt phrase: such a box is never shown (ADR D10)
LABELINGS = ('merged', 'argmax')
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
    decoys = list(cfg.get('negative_phrases') or [])
    for d in decoys:   # concept_of matches substrings, so a decoy may not contain or sit inside a concept phrase
        if any(d in p or p in d for p in phrases):
            raise ValueError(f'negative phrase {d!r} collides with a concept phrase')
    if cfg.setdefault('labeling', 'merged') not in LABELINGS:
        raise ValueError(f'labeling must be one of {LABELINGS}')
    for concept, value in (cfg.setdefault('class_box', {}) or {}).items():
        if concept not in cfg['concepts'] or not 0 < float(value) < 1:
            raise ValueError(f'class_box: bad entry {concept}: {value}')
    cfg['phrase_concept'] = phrases | {d: DECOY for d in decoys}
    cfg['phrase_index'] = sorted(cfg['phrase_concept'].items(), key=lambda kv: -len(kv[0]))   # longest phrase first
    cfg['prompt'] = ' '.join(f'{p}.' for p, _ in sorted(phrases.items(), key=lambda kv: kv[1]))
    cfg['prompt_negative'] = cfg['prompt'] + ''.join(f' {d}.' for d in decoys)
    return cfg


def config() -> dict:
    return _config(CONFIG_PATH.stat().st_mtime_ns)


def enabled() -> bool:
    return os.getenv('WASTE_OPEN_VOCAB', '1') != '0'


def prompt(negatives: bool | None = None) -> str:
    """The text prompt; negatives=None follows use_negative_prompt in the config (false: the demo prompt)."""
    cfg = config()
    use = cfg.get('use_negative_prompt', False) if negatives is None else negatives
    return cfg['prompt_negative'] if use else cfg['prompt']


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


def label_of(row: dict, labeling: str = 'merged'):
    """-> (concept | DECOY | None, phrase). merged: Grounding DINO's own label text (tokens above the text
    threshold, merged); argmax: the prompt phrase with the highest token probability, if above the text threshold."""
    if labeling == 'merged':
        return concept_of(row['label'])
    scores = row.get('phrase_scores') or {}
    if not scores:
        return None, None
    phrase = max(scores, key=scores.get)
    if scores[phrase] <= config()['thresholds']['text']:
        return None, None
    return config()['phrase_concept'].get(phrase), phrase


def select(raw, width, height, yolo_boxes, labeling='merged', class_box=None):
    """raw: [(label, score, box)] or [{'label', 'score', 'box', 'phrase_scores'?}] -> objects to show.
    Order: drop unknown labels, broken or near-whole-image boxes and what YOLO already covers; class-agnostic
    NMS in which decoy boxes take part (a stronger decoy box hides the object box under it); then the
    per-class box thresholds (after NMS: a weak box still claims its spot); decoys removed; max_objects.
    With the defaults this is exactly the demo's behaviour."""
    t = config()['thresholds']
    class_box = class_box or {}
    rows = [r if isinstance(r, dict) else {'label': r[0], 'score': r[1], 'box': r[2]} for r in raw]
    kept = []
    for row in sorted(rows, key=lambda r: -r['score']):
        concept, phrase = label_of(row, labeling)
        x1, y1, x2, y2 = [float(v) for v in row['box']]
        box = [max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)]
        if concept is None or box[2] <= box[0] or box[3] <= box[1]:
            continue
        if (box[2] - box[0]) * (box[3] - box[1]) > t['max_area_ratio'] * width * height:
            continue
        if any(_iou(box, y) >= t['overlap_yolo_iou'] or _inside(box, y) >= t['inside_yolo_ioa'] for y in yolo_boxes):
            continue
        if any(_iou(box, k['box']) >= t['nms_iou'] for k in kept):
            continue
        kept.append({'concept': concept, 'phrase': phrase, 'label': row['label'], 'score': float(row['score']), 'box': box})
    shown = [k for k in kept if k['concept'] != DECOY and k['score'] > float(class_box.get(k['concept'], 0.0))]
    return shown[:t['max_objects']]


@lru_cache(maxsize=8)
def _phrase_tokens(text: str, input_ids: tuple) -> dict:
    """Token positions of every prompt phrase ('a b. c.' -> {'a b': [1, 2], 'c': [4]}), from the tokenizer's
    character offsets. Refuses if the processor tokenized the prompt differently."""
    enc = _state['processor'].tokenizer(text, return_offsets_mapping=True)
    if tuple(enc['input_ids']) != input_ids:
        raise ValueError('prompt tokens differ from the processor input; phrase scores would be misaligned')
    spans, cursor = {}, 0
    for phrase in (p.strip() for p in text.split('.')):
        if not phrase:
            continue
        start = text.index(phrase, cursor)
        cursor = start + len(phrase)
        spans[phrase] = [i for i, (s, e) in enumerate(enc['offset_mapping']) if e > s and s >= start and e <= cursor]
        if not spans[phrase]:
            raise ValueError(f'phrase {phrase!r} has no tokens')
    return spans


def infer(image, text: str, box_threshold: float, text_threshold: float, phrase_scores: bool = False) -> list:
    """One forward pass -> every box with score > box_threshold: Grounding DINO's merged label, score, box
    (pixels) and, with phrase_scores, the highest token probability of each prompt phrase. Raises on failure."""
    import torch
    with _LOCK:
        _load()
        proc, model, device = _state['processor'], _state['model'], _state['device']
        inputs = proc(images=image, text=text, return_tensors='pt').to(device)
        with torch.inference_mode():
            out = model(**inputs)
        res = proc.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=box_threshold, text_threshold=text_threshold,
            target_sizes=[image.size[::-1]])[0]
        per_phrase = None
        if phrase_scores:
            probs = torch.sigmoid(out.logits[0])
            probs = probs[probs.max(-1)[0] > box_threshold]          # same queries, same order as res
            spans = _phrase_tokens(text, tuple(inputs.input_ids[0].tolist()))
            per_phrase = {p: probs[:, idx].max(-1)[0].tolist() for p, idx in spans.items()}
    labels = res.get('text_labels', res.get('labels'))
    rows = [{'label': label, 'score': score, 'box': box}
            for label, score, box in zip(labels, res['scores'].tolist(), res['boxes'].tolist())]
    if per_phrase is not None:
        if any(len(v) != len(rows) for v in per_phrase.values()):
            raise ValueError('phrase scores not aligned with the post-processed boxes')
        for i, row in enumerate(rows):
            row['phrase_scores'] = {p: v[i] for p, v in per_phrase.items()}
    return rows


def detect(image, yolo_boxes) -> dict:
    """-> {'status', 'objects': [...], 'ms', 'reason'?}. Never raises."""
    if not enabled():
        return {'status': 'disabled', 'objects': []}
    started = time.perf_counter()
    try:
        cfg = config()
        t, class_box = cfg['thresholds'], cfg['class_box']
        floor = min([t['box'], *map(float, class_box.values())])
        raw = infer(image, prompt(), floor, t['text'], phrase_scores=cfg['labeling'] == 'argmax')
        _state['failure'] = None
        objects = select(raw, image.width, image.height, yolo_boxes, cfg['labeling'],
                         {c: class_box.get(c, t['box']) for c in cfg['concepts']} if class_box else None)
        return {'status': 'completed', 'objects': objects, 'device': _state['device'], 'ms': round((time.perf_counter() - started) * 1000, 1)}
    except Exception as exc:   # optional branch: report and continue with the detector's result only
        logger.exception('Open-vocabulary branch failed')
        _state['failure'] = f'Model mở rộng lỗi: {type(exc).__name__}'
        return {'status': 'failed', 'objects': [], 'reason': _state['failure']}
