"""Decision Engine v1 (plan v2, section 3): detector group -> material (mapping table) -> bin.

Every object ends in exactly one state:
  ACCEPT  confident group with a fixed material -> show the bin right away;
  CONFIRM the camera cannot settle it (cup material, food residue) -> ask the user;
  REVIEW  low confidence, too small, poor image, or an 'other_litter' object -> no firm advice;
  HAZARD  battery branch positive or confident medical waste -> separate warning, never a normal bin.
Rules and thresholds live in configs/decision_engine_v1.yaml (thresholds are PROVISIONAL until
tuned on val_dev). Pure functions here; the HTTP route only adds detector/battery inference.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / 'configs/decision_engine_v1.yaml'
ENGINE_VERSION = 'decision-engine-v1'
State = Literal['ACCEPT', 'CONFIRM', 'REVIEW', 'HAZARD']
STATES = ('ACCEPT', 'CONFIRM', 'REVIEW', 'HAZARD')


class Question(BaseModel):
    id: Literal['material', 'food_residue', 'kind']
    text_vi: str
    options: list[dict]


class Decision(BaseModel):
    engine_version: str = ENGINE_VERSION
    state: State
    reasons: list[str]
    group: Optional[str]
    group_label_vi: Optional[str]
    material: Optional[str] = None
    material_label_vi: Optional[str] = None
    material_alternatives: list[str] = Field(default_factory=list)
    bin: Optional[dict] = None
    instruction_vi: Optional[str] = None
    journey_vi: Optional[str] = None     # what happens after the right bin (configs journey_vi)
    questions: list[Question] = Field(default_factory=list)
    message_vi: str
    thresholds_provisional: bool = True
    city: Optional[str] = None            # None / 'danang': Vietnamese law; otherwise configs/cities/<id>.yaml
    item: Optional[dict] = None           # city rules: the concrete item the answer/group resolved to
    parts: list[dict] = Field(default_factory=list)   # city rules: multi-material item, one bin per part


class ResolveRequest(BaseModel):
    group: str = Field(max_length=40)
    material: Optional[str] = Field(default=None, max_length=20)
    food_residue: Optional[Literal['yes', 'no', 'unknown']] = None
    city: Optional[str] = Field(default=None, max_length=30)
    answer: Optional[str] = Field(default=None, max_length=60)   # city rules: the chosen option (item id)


@lru_cache(maxsize=1)
def _load(config_path: str, mtime_ns: int):
    cfg = yaml.safe_load(Path(config_path).read_text(encoding='utf-8'))
    taxonomy_path = ROOT / cfg['taxonomy']
    taxonomy = yaml.safe_load(taxonomy_path.read_text(encoding='utf-8'))
    groups = {g['name']: g for g in taxonomy['groups']}
    materials = taxonomy['materials']
    for name in cfg['food_residue_question']:
        if name not in groups:
            raise ValueError(f'food_residue_question: unknown group {name}')
    for adapter in cfg['detector_adapters'].values():
        for src, dst in adapter.items():
            if src != 'missing_v2_groups' and dst not in groups:
                raise ValueError(f'adapter maps {src} to unknown group {dst}')
    if set(cfg['material_to_bin']) != set(materials) or set(cfg['material_to_kb']) != set(materials):
        raise ValueError('material_to_bin / material_to_kb must cover exactly the taxonomy materials')
    if set(cfg['journey_vi']) != set(cfg['instructions_vi']):
        raise ValueError('journey_vi must cover exactly the instructions_vi keys')
    t = cfg['thresholds']
    if not (0 < t['accept_confidence'] <= 1 and 0 < t['hazard_confidence'] <= 1 and t['min_box_side_px'] >= 0):
        raise ValueError('invalid thresholds')
    digest = hashlib.sha256(Path(config_path).read_bytes() + taxonomy_path.read_bytes()).hexdigest()
    return {'cfg': cfg, 'groups': groups, 'materials': materials, 'sha256': digest}


def engine():
    return _load(str(CONFIG_PATH), CONFIG_PATH.stat().st_mtime_ns)


def info():
    e = engine()
    cfg = e['cfg']
    return {'engine_version': ENGINE_VERSION, 'config_sha256': e['sha256'], 'thresholds': cfg['thresholds'],
            'groups': list(e['groups']), 'materials': list(e['materials']),
            'detector_adapters': {k: {'missing_v2_groups': v.get('missing_v2_groups', [])}
                                  for k, v in cfg['detector_adapters'].items()},
            'bin_colours': 'not_specified: no Da Nang bin-colour regulation found'}


def adapt_group(detector_class: str, adapter: str = 'object_groups_v1') -> Optional[str]:
    mapping = engine()['cfg']['detector_adapters'][adapter]
    return mapping.get(detector_class) if detector_class != 'missing_v2_groups' else None


def _bin(material):
    e = engine()
    key = e['cfg']['material_to_bin'][material]
    return {'id': key, **e['cfg']['bins'][key]}


def _material_label(material):
    return engine()['materials'][material]['label_vi'] if material else None


def _material_question(group):
    options = [m for m in [group['material'].get('default')] + list(group['material'].get('alternatives', [])) if m]
    return Question(id='material', text_vi='Vật này làm bằng gì?',
                    options=[{'value': m, 'label_vi': _material_label(m)} for m in options])


def _food_question():
    return Question(id='food_residue', text_vi='Vật có dính thức ăn không?',
                    options=[{'value': 'no', 'label_vi': 'Không, sạch'}, {'value': 'yes', 'label_vi': 'Có dính thức ăn'},
                             {'value': 'unknown', 'label_vi': 'Không chắc'}])


def hazard(kind: Literal['battery', 'medical'], group=None, reasons=None):
    e = engine()
    label = group['label_vi'] if group else None
    return Decision(state='HAZARD', reasons=reasons or [kind], group=group['name'] if group else None, group_label_vi=label,
                    bin={'id': 'hazardous', **e['cfg']['bins']['hazardous']},
                    instruction_vi=e['cfg']['instructions_vi'][kind], journey_vi=e['cfg']['journey_vi'][kind],
                    message_vi=('Nghi có pin: không bỏ vào thùng thường.' if kind == 'battery'
                                else 'Nghi rác y tế: không chạm tay trần, không bỏ vào thùng thường.'))


def decide(group_name: Optional[str], confidence: float, box=None, image_quality_ok: bool = True,
           battery_suspected: bool = False) -> Decision:
    """One detected object -> one state. Order matters: hazards first, then REVIEW, CONFIRM, ACCEPT."""
    e = engine()
    t = e['cfg']['thresholds']
    group = e['groups'].get(group_name) if group_name else None
    if battery_suspected:
        return hazard('battery', group, ['battery_branch_positive'])
    if group is None:
        return Decision(state='REVIEW', reasons=['unknown_group'], group=group_name, group_label_vi=None,
                        message_vi='Không rõ nhóm vật thể; cần người kiểm tra.')
    base = {'group': group['name'], 'group_label_vi': group['label_vi']}
    if group.get('route') == 'HAZARD':
        if confidence >= t['hazard_confidence']:
            return hazard('medical', group, ['medical_group'])
        return Decision(state='REVIEW', reasons=['medical_low_confidence'], **base,
                        instruction_vi=e['cfg']['instructions_vi']['medical'],
                        message_vi='Có thể là rác y tế nhưng chưa chắc: cẩn thận, không chạm tay trần; cần người kiểm tra.')
    reasons = []
    if group.get('route') == 'REVIEW':
        reasons.append('other_litter_group')
    if confidence < t['accept_confidence']:
        reasons.append('low_confidence')
    if box is not None and min(box[2] - box[0], box[3] - box[1]) < t['min_box_side_px']:
        reasons.append('too_small')
    if not image_quality_ok:
        reasons.append('image_quality')
    alternatives = list(group['material'].get('alternatives', []))
    if reasons:
        return Decision(state='REVIEW', reasons=reasons, **base, material_alternatives=alternatives,
                        message_vi='Hệ thống không tự quyết: ' + ', '.join(REASON_VI[r] for r in reasons) + '.')
    default = group['material'].get('default')
    questions = []
    if default is None:
        questions.append(_material_question(group))
    if group['name'] in e['cfg']['food_residue_question']:
        questions.append(_food_question())
    if questions:
        return Decision(state='CONFIRM', reasons=[f'ask_{q.id}' for q in questions], **base, material=default,
                        material_label_vi=_material_label(default), material_alternatives=alternatives,
                        questions=questions, message_vi='Cần bạn trả lời để chọn đúng thùng.')
    return _accept(group, default, alternatives, ['mapping_table'])


def _accept(group, material, alternatives, reasons):
    e = engine()
    note = ''
    if alternatives:
        note = ' Nếu thực ra là ' + ' / '.join(_material_label(m).lower() for m in alternatives) + ', hãy sửa vật liệu.'
    return Decision(state='ACCEPT', reasons=reasons, group=group['name'], group_label_vi=group['label_vi'],
                    material=material, material_label_vi=_material_label(material), material_alternatives=alternatives,
                    bin=_bin(material), instruction_vi=e['cfg']['instructions_vi'][material],
                    journey_vi=e['cfg']['journey_vi'][material],
                    message_vi=f"Vật liệu: {_material_label(material).lower()}." + note)


def resolve(request: ResolveRequest) -> Decision:
    """Apply the user's CONFIRM answers. Hazard/review groups cannot be resolved into a bin here."""
    if request.group.startswith('open:'):
        from .city_rules import resolve_open
        return resolve_open(request.city or 'danang', request.group[5:], request.answer)
    if request.city and request.city != 'danang':
        from .city_rules import resolve_city
        return resolve_city(request.city, request.group, request.answer)
    e = engine()
    group = e['groups'].get(request.group)
    if group is None:
        raise ValueError('Nhóm vật thể không hợp lệ')
    if group.get('route') in ('HAZARD', 'REVIEW'):
        raise ValueError('Nhóm này không được chọn thùng bằng câu trả lời; cần người kiểm tra hoặc xử lý nguy hại')
    allowed = [m for m in [group['material'].get('default')] + list(group['material'].get('alternatives', [])) if m]
    material = request.material or group['material'].get('default')
    if material is None:
        raise ValueError('Cần chọn vật liệu')
    if material not in allowed:
        raise ValueError(f'Vật liệu phải là một trong {allowed}')
    if group['name'] in e['cfg']['food_residue_question'] and request.food_residue is None:
        raise ValueError('Cần trả lời câu hỏi "dính thức ăn"')
    reasons = ['user_answer']
    if request.food_residue in ('yes', 'unknown') and material in ('paper', 'plastic'):
        # Plan section 3: food residue -> residual. 'unknown' is treated conservatively the same way.
        reasons.append('food_residue_' + request.food_residue)
        material = 'residual'
    return _accept(group, material, [m for m in allowed if m != material and material != 'residual'], reasons)


def apply_image_battery(decisions, image_battery_suspected: bool):
    """Battery branch overrides ordinary bins (plan section 3). In a battery-positive image no object
    gets an ordinary bin: crops that screened positive are HAZARD already, every other ACCEPT/CONFIRM
    becomes REVIEW. Photos often hold several batteries and only some crops cross the threshold;
    a battery in a normal bin is a serious error, a REVIEW is not."""
    if not image_battery_suspected:
        return decisions
    localized = any('battery_branch_positive' in d.reasons for d in decisions)
    reason = 'battery_suspected_in_image' if localized else 'battery_suspected_in_image_unlocalized'
    out = []
    for d in decisions:
        if d.state in ('ACCEPT', 'CONFIRM'):
            d = d.model_copy(update={
                'state': 'REVIEW', 'reasons': d.reasons + [reason], 'bin': None, 'questions': [],
                'message_vi': 'Ảnh có dấu hiệu pin: tách riêng mọi vật nghi là pin, chưa bỏ vào thùng thường.'})
        out.append(d)
    return out


REASON_VI = {'other_litter_group': 'vật thuộc nhóm "rác khác"', 'low_confidence': 'độ tin cậy thấp',
             'too_small': 'vật quá nhỏ trong ảnh', 'image_quality': 'ảnh chưa đạt chất lượng'}


def summarize(decisions):
    counts = {s: 0 for s in STATES}
    for d in decisions:
        counts[d.state] += 1
    return counts
