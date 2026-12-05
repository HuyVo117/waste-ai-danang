"""Read-only demo data: stored evaluation scorecards (eval/scorecards/*.json)."""
import json
from pathlib import Path

from fastapi import APIRouter, Query

router = APIRouter(prefix='/api/demo', tags=['Demo pages'])
ROOT = Path(__file__).resolve().parents[2]
SCORECARDS = ROOT / 'eval/scorecards'


@router.get('/scorecards')
def scorecards():
    """Summaries of stored scorecards. Smoke sets are flagged: they are not official test sets."""
    items = []
    for path in sorted(SCORECARDS.glob('*.json'), reverse=True):
        try:
            card = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        sets = {}
        for name, s in (card.get('test_sets') or {}).items():
            sets[name] = {'official': not name.startswith('smoke'), 'images': s.get('images'), 'objects': s.get('objects'),
                          'map50': s.get('map50'), 'map50_ci95': s.get('map50_ci95'), 'map50_95': s.get('map50_95'),
                          'map50_95_ci95': s.get('map50_95_ci95'),
                          'per_class': {k: {'gt': v.get('gt'), 'ap50': v.get('ap50')} for k, v in (s.get('per_class') or {}).items()}}
        items.append({'file': path.name, 'created_at': card.get('created_at'), 'model_sha256': (card.get('model') or {}).get('sha256'),
                      'weights': (card.get('model') or {}).get('weights'), 'git_commit': (card.get('code') or {}).get('git_commit'),
                      'test_sets': sets})
    return {'scorecards': items, 'official_available': any(t['official'] for c in items for t in c['test_sets'].values()),
            'note': 'Đánh giá chính thức chạy sau khi đóng băng test (07/12) — baseline 08–10/12.'}


# ----------------------------------------------------------------------------- demo_set + replay
import hashlib
import os
from functools import lru_cache

from fastapi import HTTPException
from fastapi.responses import FileResponse

DEMO_DIR = ROOT / 'demo_set'
REPLAY_ENV = 'WASTE_DEMO_REPLAY'


def demo_manifest() -> dict:
    path = DEMO_DIR / 'manifest.json'
    if not path.is_file():
        return {'items': [], 'models': {}}
    return json.loads(path.read_text(encoding='utf-8'))


def demo_item(demo_id: str) -> dict:
    item = next((i for i in demo_manifest()['items'] if i['id'] == demo_id), None)
    if item is None:
        raise HTTPException(404, 'Không có ảnh demo này.')
    return item


@lru_cache(maxsize=4)
def _file_sha(path: str, mtime_ns: int) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def current_models() -> dict:
    from . import battery_screen, decision_engine as de, yolo_detector
    out = {'decision_engine_config_sha256': de.engine()['sha256']}
    caps = yolo_detector.capabilities()
    out['detector_checkpoint_sha256'] = (caps.get('model') or {}).get('checkpoint_sha256')
    weights, _ = battery_screen.artifact_paths()
    out['battery_checkpoint_sha256'] = _file_sha(str(weights), weights.stat().st_mtime_ns) if weights.is_file() else None
    return out


def replay_result(demo_id: str, reason: str) -> dict:
    path = DEMO_DIR / 'replay' / f'{demo_id}.json'
    if not path.is_file():
        raise HTTPException(503, 'Không có kết quả replay cho ảnh demo này.')
    stored = json.loads(path.read_text(encoding='utf-8'))
    try:
        stale = stored['models'] != current_models()
    except Exception:  # models unavailable: cannot compare
        stale = None
    return stored['result'] | {'replay': {'reason': reason, 'stale': stale, 'computed_with': stored['models']}}


def analyze_demo(demo_id: str, city: str = 'danang', open_vocab_on: bool = True) -> tuple[dict, bytes]:
    """Live by default; replay when forced by WASTE_DEMO_REPLAY=1 or when the live model fails (5xx).
    Replay stores the Vietnamese decisions; other cities are re-mapped from them."""
    from .decision_routes import analyze_bytes, with_city
    item = demo_item(demo_id)
    image = (ROOT / item['image']).read_bytes()
    if os.getenv(REPLAY_ENV) == '1':
        return with_city(replay_result(demo_id, 'forced_by_config'), city), image
    try:
        return analyze_bytes(image, Path(item['image']).name, city, open_vocab_on) | {'demo_id': demo_id}, image
    except HTTPException as exc:
        if exc.status_code < 500:
            raise
        return with_city(replay_result(demo_id, 'live_model_unavailable'), city), image


@router.get('/set')
def demo_set():
    m = demo_manifest()
    return {'replay_forced': os.getenv(REPLAY_ENV) == '1', 'note_vi': m.get('note_vi'),
            'items': [{'id': i['id'], 'scenario': i['scenario'], 'title_vi': i['title_vi'], 'note_vi': i.get('note_vi'),
                       'image_url': f"/api/demo/set/{i['id']}/image.jpg"} for i in m['items']]}


@router.get('/set/{demo_id}/image.jpg')
def demo_image(demo_id: str):
    item = demo_item(demo_id)
    return FileResponse(ROOT / item['image'], media_type='image/jpeg', headers={'Cache-Control': 'no-cache'})


@router.post('/set/{demo_id}/analyze')
def demo_analyze(demo_id: str, city: str = Query('danang', max_length=30), open_vocab: bool = Query(True)):
    from .decision_routes import check_city
    check_city(city)
    return analyze_demo(demo_id, city, open_vocab)[0]
