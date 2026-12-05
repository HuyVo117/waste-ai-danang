"""City-specific sorting rules (configs/cities/<id>.yaml): the detector says WHAT an object is, the
city's own sheet says WHICH BIN. Cities are never merged: the same object can go to different bins.

Order per object (the Decision Engine has already applied the city-neutral gates):
  1. battery branch positive -> the city's battery question / bin (HAZARD);
  2. REVIEW gates (low confidence, too small, poor image, other_litter) stay REVIEW;
  3. the detector group's rule: a fixed item, or one question whose options are items;
  4. an item is `bin`, `parts` (split the materials first) or `unknown` (reason; never guessed).
Danang (Vietnamese law) keeps using decision_engine.py; this module serves the other cities.
"""
from __future__ import annotations

import unicodedata
from functools import lru_cache
from pathlib import Path

import yaml

from .decision_engine import ROOT, Decision, Question, engine

CITY_DIR = ROOT / 'configs/cities'
REGIONS_PATH = ROOT / 'configs/city_regions.json'
DEFAULT_CITY = 'danang'
ITEM_KEYS = {'name_vi', 'aliases', 'name_local', 'bin', 'parts', 'unknown', 'howto', 'note', 'detail_unverified'}


def _norm(text: str) -> str:
    text = unicodedata.normalize('NFKD', text.lower().replace('đ', 'd'))
    return ''.join(c for c in text if not unicodedata.combining(c))


def _validate(cfg: dict):
    bins = {b['id'] for b in cfg['bins']}
    items = cfg['items']
    for item_id, item in items.items():
        if set(item) - ITEM_KEYS:
            raise ValueError(f'{cfg["id"]}.{item_id}: unknown keys {set(item) - ITEM_KEYS}')
        modes = [k for k in ('bin', 'parts', 'unknown') if k in item]
        if len(modes) != 1:
            raise ValueError(f'{cfg["id"]}.{item_id}: exactly one of bin / parts / unknown')
        for b in [item.get('bin')] + [p['bin'] for p in item.get('parts', [])]:
            if b is not None and b not in bins:
                raise ValueError(f'{cfg["id"]}.{item_id}: unknown bin {b}')
    known_groups = set(engine()['groups'])
    rules = dict(cfg['groups']) | {'battery': cfg['battery_branch']}
    for group, rule in rules.items():
        if group != 'battery' and group not in known_groups:
            raise ValueError(f'{cfg["id"]}: unknown detector group {group}')
        targets = [rule['item']] if 'item' in rule else [o['item'] for o in rule.get('options', [])]
        if not rule.get('review') and not targets:
            raise ValueError(f'{cfg["id"]}.{group}: needs item, options or review')
        for t in targets:
            if t not in items:
                raise ValueError(f'{cfg["id"]}.{group}: unknown item {t}')
    missing = known_groups - set(cfg['groups'])
    if missing:
        raise ValueError(f'{cfg["id"]}: no rule for detector groups {sorted(missing)}')


@lru_cache(maxsize=8)
def _load(path: str, mtime_ns: int) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    _validate(cfg)
    return cfg


def city(city_id: str) -> dict:
    path = CITY_DIR / f'{city_id}.yaml'
    if city_id == DEFAULT_CITY or not city_id.isidentifier() or not path.is_file():
        raise ValueError(f'Không có bộ luật cho thành phố {city_id!r}')
    return _load(str(path), path.stat().st_mtime_ns)


def danang_summary() -> dict:
    cfg = engine()['cfg']
    names = {'recyclable': 'Tái chế', 'food': 'Thực phẩm', 'other': 'Còn lại', 'hazardous': 'Nguy hại'}
    return {'id': DEFAULT_CITY, 'name_vi': 'Đà Nẵng', 'name_local': None, 'country': 'VN', 'city_name_status': 'confirmed',
            'source': {'title': 'Khoản 1 Điều 75 Luật BVMT 2020; 9368/BTNMT-KSONMT', 'note': 'Chưa có quy định màu thùng của Đà Nẵng.'},
            'bins': [{'id': k, 'name_vi': names[k], 'name_local': None, 'kind': 'hazard' if k == 'hazardous' else 'normal',
                      'law': f"Nhóm {v['law_group']}" + (f", mục {v['sub']}" if v.get('sub') else '')} for k, v in cfg['bins'].items()]}


def summary(city_id: str) -> dict:
    if city_id == DEFAULT_CITY:
        return danang_summary()
    cfg = city(city_id)
    return {k: cfg[k] for k in ('id', 'name_vi', 'name_local', 'country', 'city_name_status', 'source')} | {'bins': cfg['bins']}


def cities() -> list[dict]:
    ids = [DEFAULT_CITY] + sorted(p.stem for p in CITY_DIR.glob('*.yaml'))
    return [summary(i) for i in ids]


def bin_info(cfg: dict, bin_id: str) -> dict:
    b = next(b for b in cfg['bins'] if b['id'] == bin_id)
    return {'id': b['id'], 'name_vi': b['name_vi'], 'name_local': b.get('name_local'), 'kind': b.get('kind', 'normal'),
            'howto': b.get('howto')}


def item_decision(cfg: dict, item_id: str, group: str | None, group_label: str | None, hazard: bool = False,
                  reasons: list[str] | None = None) -> Decision:
    item = cfg['items'][item_id]
    info = {'id': item_id, 'name_vi': item['name_vi'], 'note': item.get('note'), 'detail_unverified': item.get('detail_unverified')}
    base = {'group': group, 'group_label_vi': group_label or item['name_vi'], 'city': cfg['id'], 'item': info,
            'thresholds_provisional': True}
    reasons = list(reasons or [])
    if 'unknown' in item:
        return Decision(state='HAZARD' if hazard else 'REVIEW', reasons=reasons + ['city_rule_unknown'], **base,
                        message_vi=f"{item['name_vi']}: {item['unknown']}")
    if 'parts' in item:
        parts = [{'name_vi': p['name_vi'], 'bin': bin_info(cfg, p['bin']), 'howto': p.get('howto')} for p in item['parts']]
        return Decision(state='HAZARD' if hazard else 'ACCEPT', reasons=reasons + ['city_rule_parts'], **base, parts=parts,
                        message_vi=f"{item['name_vi']}: tách riêng từng phần trước khi bỏ.", instruction_vi=item.get('howto'))
    b = bin_info(cfg, item['bin'])
    danger = hazard or b['kind'] == 'hazard'
    return Decision(state='HAZARD' if danger else 'ACCEPT', reasons=reasons + ['city_rule'], **base, bin=b,
                    message_vi=item['name_vi'] + '.', instruction_vi=item.get('howto') or b.get('howto'))


def _question(rule: dict) -> Question:
    return Question(id='kind', text_vi=rule['question'],
                    options=[{'value': o['item'], 'label_vi': o['label_vi']} for o in rule['options']])


def decide_city(city_id: str, vn: Decision) -> Decision:
    """Map one Decision-Engine (Vietnamese) decision to the city's rules."""
    cfg = city(city_id)
    if 'battery_branch_positive' in vn.reasons:
        rule = cfg['battery_branch']
        return Decision(state='HAZARD', reasons=['battery_branch_positive', 'ask_kind'], group='battery', group_label_vi='Pin',
                        city=city_id, questions=[_question(rule)],
                        message_vi='Nghi có pin: không bỏ vào rác cháy được hay rác thường. Chọn loại pin để biết nơi bỏ.')
    if vn.state == 'REVIEW':
        return vn.model_copy(update={'city': city_id, 'bin': None, 'material': None, 'material_label_vi': None,
                                     'instruction_vi': vn.instruction_vi if vn.group == 'medical' else None})
    rule = cfg['groups'][vn.group]
    hazard = vn.group == 'medical'
    if rule.get('review'):
        return Decision(state='REVIEW', reasons=['city_rule_review'], group=vn.group, group_label_vi=vn.group_label_vi, city=city_id,
                        message_vi='Nhóm này cần người xem để chọn thùng.')
    if 'item' in rule:
        return item_decision(cfg, rule['item'], vn.group, vn.group_label_vi, hazard)
    return Decision(state='HAZARD' if hazard else 'CONFIRM', reasons=['ask_kind'], group=vn.group, group_label_vi=vn.group_label_vi,
                    city=city_id, questions=[_question(rule)], message_vi='Cần bạn trả lời để chọn đúng thùng của thành phố.')


def resolve_city(city_id: str, group: str, answer: str | None) -> Decision:
    cfg = city(city_id)
    rule = cfg['battery_branch'] if group == 'battery' else cfg['groups'].get(group)
    if rule is None:
        raise ValueError('Nhóm vật thể không hợp lệ')
    if rule.get('review'):
        raise ValueError('Nhóm này không được chọn thùng bằng câu trả lời; cần người kiểm tra')
    options = {o['item'] for o in rule.get('options', [])} or {rule.get('item')}
    if answer not in options:
        raise ValueError(f'Câu trả lời phải là một trong {sorted(options)}')
    label = 'Pin' if group == 'battery' else engine()['groups'][group]['label_vi']
    return item_decision(cfg, answer, group, label, hazard=group in ('battery', 'medical'), reasons=['user_answer'])


def lookup(city_id: str, query: str, limit: int = 12) -> list[dict]:
    """Search the city's item list by Vietnamese name, alias or Japanese name (accent-insensitive)."""
    cfg = city(city_id)
    q = _norm(query.strip())
    if len(q) < 2:
        return []
    scored = []
    for item_id, item in cfg['items'].items():
        names = [item['name_vi']] + list(item.get('aliases', [])) + ([item['name_local']] if item.get('name_local') else [])
        hits = [_norm(n) for n in names]
        if any(h == q for h in hits):
            score = 0
        elif any(h.startswith(q) for h in hits):
            score = 1
        elif any(q in h for h in hits):
            score = 2
        else:
            continue
        scored.append((score, item['name_vi'], item_id))
    return [item_decision(cfg, i, None, None).model_dump() for _, _, i in sorted(scored)[:limit]]


# ----------------------------------------------------------------------------- open-vocabulary suggestions (ADR D9)

def _open_concept(concept: str) -> dict:
    from .open_vocab import config as open_config
    c = open_config()['concepts'].get(concept)
    if c is None:
        raise ValueError('Khái niệm không hợp lệ')
    return c


def open_decision(city_id: str, concept: str, score: float) -> Decision:
    """A suggestion of the open-vocabulary model: always asks the user to confirm first."""
    c = _open_concept(concept)
    return Decision(state='CONFIRM', reasons=['open_vocab_suggestion', 'ask_kind'], group=f'open:{concept}',
                    group_label_vi=c['label_vi'], city=city_id,
                    questions=[Question(id='kind', text_vi=f"Có phải {c['label_vi'].lower()} không?",
                                        options=[{'value': 'yes', 'label_vi': 'Đúng'}, {'value': 'no', 'label_vi': 'Không phải'}])],
                    message_vi='Model mở rộng chỉ gợi ý, chưa chắc chắn.')


def resolve_open(city_id: str, concept: str, answer: str | None) -> Decision:
    from .open_vocab import config as open_config
    c = _open_concept(concept)
    group, label = f'open:{concept}', c['label_vi']
    if answer not in ('yes', 'no'):
        raise ValueError("Câu trả lời phải là 'yes' hoặc 'no'")
    if answer == 'no':
        return Decision(state='REVIEW', reasons=['user_rejected_suggestion'], group=group, group_label_vi=label, city=city_id,
                        message_vi='Bạn xác nhận không phải vật này. Hãy tìm theo tên vật hoặc chụp gần hơn.')
    if city_id == DEFAULT_CITY:
        ans = open_config()['danang_answers'][c['danang']]
        e = engine()['cfg']
        b = {'id': ans['bin'], **e['bins'][ans['bin']]} if ans.get('bin') else None
        return Decision(state=ans['state'], reasons=['user_confirmed_suggestion', f"danang_{c['danang']}"], group=group,
                        group_label_vi=label, city=city_id, bin=b, message_vi=ans['message_vi'])
    item = c['cities'].get(city_id)
    if item is None:
        return Decision(state='REVIEW', reasons=['user_confirmed_suggestion', 'city_rule_unknown'], group=group, group_label_vi=label,
                        city=city_id, message_vi=f"{label}: tờ hướng dẫn của {city(city_id)['name_vi']} không có mục này; hỏi thành phố.")
    if item not in city(city_id)['items']:
        raise ValueError(f'open_vocab config maps {concept} to unknown item {item} for {city_id}')
    return item_decision(city(city_id), item, group, label, hazard=c['danang'] == 'hazard', reasons=['user_confirmed_suggestion'])


@lru_cache(maxsize=1)
def _regions(mtime_ns: int) -> dict:
    import json
    data = json.loads(REGIONS_PATH.read_text(encoding='utf-8'))
    known = {c['id'] for c in cities()}
    for city_id, region in data['cities'].items():
        if city_id not in known:
            raise ValueError(f'city_regions.json: {city_id} has no rule set')
        for name, shape in [(city_id, region), *((f'{city_id}/{a}', s) for a, s in region.get('areas', {}).items())]:
            if not shape['polygons'] or any(len(polygon[0]) < 4 for polygon in shape['polygons']):
                raise ValueError(f'city_regions.json: {name} has an empty polygon')
        if any(not area.get('note_vi') for area in region.get('areas', {}).values()):
            raise ValueError(f'city_regions.json: an area of {city_id} has no note')
    return data


def regions() -> dict:
    """Simplified city boundaries (OpenStreetMap, ODbL) for the browser's offline coordinate -> city lookup
    (ADR D11). Coordinates never reach the server; this only ships the polygons."""
    return _regions(REGIONS_PATH.stat().st_mtime_ns)

