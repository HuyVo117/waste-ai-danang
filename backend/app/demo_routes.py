"""Read-only demo data: stored evaluation scorecards (eval/scorecards/*.json)."""
import json
from pathlib import Path

from fastapi import APIRouter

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
