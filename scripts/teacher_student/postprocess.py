"""Suggested view over raw Teacher proposals (rebuild of Task 03D, schema-2 compatible).

Pure functions: never writes the workspace, never edits raw proposals, scores or boxes.
Every hidden box stays in the output with a reason and can be restored by the reviewer.

Rules documented in docs/TASK03D_REPORT.md (teacher-suggestions-v1), kept as-is:
  * alias: a raw phrase maps to a group only if EVERY word sequence belongs to prompt
    phrases of the SAME group (e.g. "bottle jar" -> bottle); WordPiece fragments ("##per",
    "bottleper") and cross-group phrases ("cup bottle cap") stay unknown;
  * duplicate hiding: same KNOWN class, IoU >= 0.85, area ratio >= 0.8, centre offset
    <= 0.15 x the smaller box's shorter side; keeper = highest score, tie-break proposal
    ID; each candidate must match its keeper directly (no A-B-C chains); never across
    classes or unknown; no coordinate fusion, no score change;
  * every pair with IoU >= 0.8 (any class) is listed for the reviewer;
  * tiny: shorter side < 3 px or area < 16 px^2 -> tag only.
Not documented in 03D, added as OPTIONS (default: tag only, never hide):
  * per-class minimum score (min_score) — hides only when explicitly configured;
  * oversized: area >= oversized_area_ratio of the image (Grounding DINO often emits a
    whole-frame box; but close-up medical photos legitimately fill the frame);
  * hide_tiny / hide_oversized switches; hide_oversized never hides a `medical` box and
    never empties an image (the most confident oversized box is kept and tagged);
  * cross-class overlaps are tagged, never resolved by "label priority": 03D forbids
    cross-class merging, and a medical box must never be hidden by another class.
Schema 2: suggestions carry kind/material/food_residue/battery_visible defaults so a
reviewer can move them into the draft; draft `ignore` regions are read-only inputs used
to tag proposals lying inside them.
"""
from __future__ import annotations

from collections import Counter

from .common import content_hash, iou
from .local_teacher import PHRASES_V2

VERSION = 'teacher-suggestions-v2.1'
# ADR D7: close-up hazard photos legitimately fill the frame; a medical box is never hidden
# by the oversized rule (300-image run: all 6 hidden medical boxes were correct).
NEVER_HIDE_OVERSIZED = frozenset({'medical'})
DEFAULTS = {'nms_iou': 0.85, 'nms_area_ratio': 0.8, 'nms_center_offset': 0.15, 'pair_iou': 0.8,
            'tiny_side_px': 3.0, 'tiny_area_px': 16.0, 'oversized_area_ratio': 0.9, 'inside_ignore_ioa': 0.5,
            'min_score': {}, 'hide_tiny': False, 'hide_oversized': False}


def settings_with(overrides=None):
    settings = {**DEFAULTS, **(overrides or {})}
    unknown = set(settings) - set(DEFAULTS)
    if unknown:
        raise ValueError('Tham số hậu xử lý không hợp lệ: ' + ', '.join(sorted(unknown)))
    return settings


def map_phrase(raw_label, names, phrases=PHRASES_V2):
    """Return (class_id or None, rule). Greedy longest match over whole prompt phrases."""
    text = str(raw_label or '').strip().lower().rstrip('.')
    words = text.split()
    if not words or any('##' in w for w in words):
        return None, 'fragment'
    keys = sorted((k.split() for k in phrases), key=len, reverse=True)
    groups, i = set(), 0
    while i < len(words):
        match = next((k for k in keys if words[i:i + len(k)] == k), None)
        if match is None:
            return None, 'unmatched_token'
        groups.add(phrases[' '.join(match)])
        i += len(match)
    if len(groups) > 1:
        return None, 'cross_group_phrase'
    group = groups.pop()
    return names.index(group), 'exact' if text in phrases else 'alias_same_group'


def _area(b):
    return max(0., b[2] - b[0]) * max(0., b[3] - b[1])


def _duplicate(a, b, s):
    if iou(a, b) < s['nms_iou']:
        return False
    small, large = sorted((_area(a), _area(b)))
    if large <= 0 or small / large < s['nms_area_ratio']:
        return False
    smaller = a if _area(a) <= _area(b) else b
    side = min(smaller[2] - smaller[0], smaller[3] - smaller[1])
    ca = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
    cb = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    return max(abs(ca[0] - cb[0]), abs(ca[1] - cb[1])) <= s['nms_center_offset'] * side


def _ioa(box, region):
    """Intersection over the proposal's own area."""
    w = max(0., min(box[2], region[2]) - max(box[0], region[0]))
    h = max(0., min(box[3], region[3]) - max(box[1], region[1]))
    return w * h / _area(box) if _area(box) > 0 else 0.


def suggest(proposals, width, height, names, draft_boxes=(), overrides=None, raw_bundle_sha256=None):
    s = settings_with(overrides)
    for name in s['min_score']:
        if name not in names:
            raise ValueError('min_score cho nhóm không có trong taxonomy: ' + name)
    ids = [p['proposal_id'] for p in proposals]
    if len(set(ids)) != len(ids):
        raise ValueError('Proposal ID lặp')
    ignores = [b['box'] for b in draft_boxes if b.get('kind') == 'ignore']
    out = []
    for p in proposals:
        box = list(p['box'])
        if p.get('class_id') is not None:
            cls, rule = p['class_id'], 'adapter_exact'
        else:
            cls, rule = map_phrase(p.get('raw_label'), names)
        tags = []
        w, h = box[2] - box[0], box[3] - box[1]
        if min(w, h) < s['tiny_side_px'] or w * h < s['tiny_area_px']:
            tags.append('tiny')
        if w * h >= s['oversized_area_ratio'] * width * height:
            tags.append('oversized')
        if cls is None:
            tags.append('unknown')
        if any(_ioa(box, r) >= s['inside_ignore_ioa'] for r in ignores):
            tags.append('inside_ignore_region')
        out.append({'proposal_id': p['proposal_id'], 'kind': 'object', 'class_id': cls,
                    'class_name': names[cls] if cls is not None else None, 'raw_label': p.get('raw_label'),
                    'mapping_rule': rule, 'box': box, 'confidence': p.get('confidence'),
                    'material': None, 'food_residue': None, 'battery_visible': False,
                    'visible': True, 'hidden_reason': None, 'group_id': None, 'tags': tags})

    # Optional hiding (explicit configuration only).
    for o in out:
        threshold = s['min_score'].get(o['class_name']) if o['class_name'] else None
        if threshold is not None and o['confidence'] is not None and o['confidence'] < threshold:
            o.update(visible=False, hidden_reason='below_class_min_score')
        elif s['hide_tiny'] and 'tiny' in o['tags']:
            o.update(visible=False, hidden_reason='tiny')
        elif s['hide_oversized'] and 'oversized' in o['tags'] and o['class_name'] not in NEVER_HIDE_OVERSIZED:
            o.update(visible=False, hidden_reason='oversized')
    # Guard: hide_oversized must not empty an image that had boxes; keep the most confident
    # oversized box so the reviewer re-classes it instead of redrawing (300-image run: 2 cases).
    if out and not any(o['visible'] for o in out):
        oversized = [o for o in out if o['hidden_reason'] == 'oversized']
        if oversized:
            best = min(oversized, key=lambda o: (-(o['confidence'] if o['confidence'] is not None else -1.), o['proposal_id']))
            best.update(visible=True, hidden_reason=None)
            best['tags'].append('kept_to_avoid_empty_image')

    # Documented duplicate hiding: keeper-direct, same known class, no chains.
    order = sorted((o for o in out if o['visible'] and o['class_id'] is not None),
                   key=lambda o: (-(o['confidence'] if o['confidence'] is not None else -1.), o['proposal_id']))
    groups = []
    for k, keeper in enumerate(order):
        if not keeper['visible']:  # a hidden candidate never becomes a keeper -> no chains
            continue
        members = [c for c in order[k + 1:] if c['visible'] and c['class_id'] == keeper['class_id']
                   and _duplicate(keeper['box'], c['box'], s)]
        if members:
            gid = f"dup-{len(groups) + 1}"
            keeper['group_id'] = gid
            for c in members:
                c.update(visible=False, hidden_reason='suspected_duplicate', group_id=gid)
            groups.append({'group_id': gid, 'keeper': keeper['proposal_id'], 'hidden': [c['proposal_id'] for c in members],
                           'class_name': keeper['class_name']})

    pairs = []
    for i in range(len(out)):
        for j in range(i + 1, len(out)):
            v = iou(out[i]['box'], out[j]['box'])
            if v >= s['pair_iou']:
                same = out[i]['class_id'] is not None and out[i]['class_id'] == out[j]['class_id']
                pairs.append({'a': out[i]['proposal_id'], 'b': out[j]['proposal_id'], 'iou': round(v, 4), 'same_class': same})
                if not same and out[i]['class_id'] is not None and out[j]['class_id'] is not None:
                    for o in (out[i], out[j]):
                        if 'cross_class_overlap' not in o['tags']:
                            o['tags'].append('cross_class_overlap')
    summary = {'raw': len(out), 'visible': sum(o['visible'] for o in out),
               'hidden': dict(Counter(o['hidden_reason'] for o in out if not o['visible'])),
               'unknown_raw': sum(p.get('class_id') is None for p in proposals),
               'unknown_after_alias': sum(o['class_id'] is None for o in out),
               'tags': dict(Counter(t for o in out for t in o['tags'])), 'duplicate_groups': len(groups),
               'pairs_iou_ge_pair_threshold': len(pairs)}
    result = {'version': VERSION, 'settings': s, 'raw_bundle_sha256': raw_bundle_sha256,
              'raw_proposals_sha256': content_hash(proposals), 'suggestions': out, 'groups': groups,
              'pairs': pairs, 'summary': summary}
    result['suggestions_sha256'] = content_hash(result)
    return result


def set_workspace_settings(workspace, overrides):
    """Persist validated per-workspace overrides in workspace.json['postprocess']."""
    from pathlib import Path
    from .common import read_json, write_json
    from .review import config, workspace_lock
    if not isinstance(overrides, dict):
        raise ValueError('Thiết lập hậu xử lý phải là object JSON')
    settings_with(overrides)  # reject unknown keys before writing
    with workspace_lock(workspace):
        cfg = config(workspace)
        for name in overrides.get('min_score', {}):
            if name not in cfg['taxonomy']:
                raise ValueError('min_score cho nhóm không có trong taxonomy: ' + name)
        path = Path(workspace) / 'workspace.json'
        data = read_json(path)
        data['postprocess'] = overrides
        write_json(path, data)
    return {'workspace': str(workspace), 'postprocess': overrides, 'effective': settings_with(overrides)}


def workspace_settings(cfg):
    return dict(cfg.get('postprocess') or {})


def suggest_record(record, names, overrides=None):
    """Suggested view for a review item (schema 1 or 2); raw Teacher block untouched."""
    teacher = record.get('teacher')
    if not teacher:
        return None
    source = record['source']
    return suggest(teacher['proposals'], source['width'], source['height'], names,
                   record.get('draft_boxes', []), overrides, teacher.get('bundle_sha256'))


def compare_bundle(bundle, names, variants):
    """Before/after statistics over a raw Teacher bundle for several settings variants."""
    images = bundle['images']
    rows = {}
    raw_counts = [len(e['proposals']) for e in images]
    for label, overrides in variants.items():
        visible, zero_after = [], 0
        hidden = Counter()
        for entry in images:
            r = suggest(entry['proposals'], entry['width'], entry['height'], names, overrides=overrides)
            visible.append(r['summary']['visible'])
            hidden.update(r['summary']['hidden'])
            zero_after += len(entry['proposals']) > 0 and r['summary']['visible'] == 0
        rows[label] = {'boxes': sum(visible), 'mean_per_image': sum(visible) / len(images) if images else 0.,
                       'images_zero': sum(v == 0 for v in visible), 'images_dropped_to_zero': zero_after,
                       'hidden_by_reason': dict(hidden)}
    rows['raw'] = {'boxes': sum(raw_counts), 'mean_per_image': sum(raw_counts) / len(images) if images else 0.,
                   'images_zero': sum(c == 0 for c in raw_counts), 'images_dropped_to_zero': 0, 'hidden_by_reason': {}}
    return rows
