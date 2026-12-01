"""Merge reviewer workspaces (from split_workspace.py) into one approved workspace.

Takes the private images from whoever owns them and each COMMON image from its Gold
version. Gold: `--gold gold.json` ({image_id: "p1"|"p2"|"p3"}); a common image needs no
entry only if all reviewers' labels are identical. Fails immediately on: missing or extra
images, duplicate image_ids across private shares, unapproved items, unresolved issues,
invalid approval signatures, or boxes failing the schema-2 approval rules.
Approvals are verified with each source workspace's key, then re-signed with the merged
workspace's key; the source and its original signature are kept in the item history.

Usage: experiments/teacher/.venv/bin/python experiments/teacher/merge_workspaces.py \
    --parent data/teacher_student/medical_train_s300_v1 \
    --parts data/teacher_student/medical_s300_p1 data/teacher_student/medical_s300_p2 data/teacher_student/medical_s300_p3 \
    --gold data/teacher_student/medical_s300_gold.json --out data/teacher_student/medical_train_s300_approved
"""
from __future__ import annotations

import argparse
import hmac
import json
import shutil
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.teacher_student.common import read_json, write_json  # noqa: E402
from scripts.teacher_student import pool as pool_mod  # noqa: E402
from scripts.teacher_student.review import (config, get_item, item_path, now, signature,  # noqa: E402
                                           validate_draft_v2, workspace_lock)

LABEL_KEYS = ('kind', 'class_id', 'box', 'material', 'food_residue', 'battery_visible')


def labels(record):
    return sorted(json.dumps({k: b.get(k) for k in LABEL_KEYS}, sort_keys=True) for b in record['draft_boxes'])


def checked(workspace, image_id, names):
    record = get_item(workspace, image_id)  # hash/provenance/teacher verification
    where = f'{Path(workspace).name}:{image_id}'
    if record['status'] != 'approved':
        raise ValueError(f'{where} chưa duyệt (status={record["status"]})')
    if not record.get('approval_signature') or not hmac.compare_digest(signature(workspace, record), record['approval_signature']):
        raise ValueError(f'{where} dấu duyệt không hợp lệ (nhãn bị sửa sau duyệt?)')
    if not record.get('review') or any(not i['resolved'] for i in record['issues']):
        raise ValueError(f'{where} review thiếu hoặc còn issue chưa giải quyết')
    try:
        validate_draft_v2(record['draft_boxes'], record['source']['width'], record['source']['height'], names, strict=True)
    except ValueError as exc:
        raise ValueError(f'{where} thiếu trường schema 2: {exc}') from None
    return record


def merge(parent, parts, out, gold=None):
    parent, out = Path(parent).resolve(), Path(out).resolve()
    if out.exists():
        raise ValueError('Workspace đích đã tồn tại')
    pcfg = config(parent)
    names = pcfg['taxonomy']
    cfgs = {Path(p).name: config(p) for p in parts}
    if len(cfgs) != len(parts):
        raise ValueError('Tên workspace thành phần bị trùng')
    for name, cfg in cfgs.items():
        split = cfg.get('split') or {}
        if split.get('parent') != pcfg['name'] or split.get('parent_pool_manifest_sha256') != pcfg['pool_manifest_sha256']:
            raise ValueError(f'{name} không được tách từ {pcfg["name"]}')
    commons = {tuple(c['split']['common_ids']) for c in cfgs.values()}
    if len(commons) != 1:
        raise ValueError('common_ids khác nhau giữa các workspace')
    common = set(commons.pop())
    private_owner = {}
    for name, cfg in cfgs.items():
        for image_id in cfg['image_ids']:
            if image_id in common:
                continue
            if image_id in private_owner:
                raise ValueError(f'Trùng image_id {image_id} giữa {private_owner[image_id]} và {name}')
            private_owner[image_id] = name
    wanted = set(pcfg['image_ids'])
    have = common | set(private_owner)
    if have != wanted:
        raise ValueError(f'Thiếu {len(wanted - have)} ảnh, thừa {len(have - wanted)} ảnh so với {pcfg["name"]}')
    gold = gold or {}
    if set(gold) - common:
        raise ValueError('gold.json chứa ảnh không thuộc tập chung')
    paths = {Path(p).name: p for p in parts}
    chosen = {}
    for image_id in sorted(common):
        versions = {name: checked(paths[name], image_id, names) for name in cfgs}
        if image_id in gold:
            if gold[image_id] not in versions:
                raise ValueError(f'gold.json: {image_id} trỏ tới workspace không tồn tại {gold[image_id]}')
            chosen[image_id] = (gold[image_id], versions[gold[image_id]])
        elif len({json.dumps(labels(v)) for v in versions.values()}) == 1:
            first = sorted(versions)[0]
            chosen[image_id] = (first, versions[first])
        else:
            raise ValueError(f'Ảnh chung {image_id} có nhãn khác nhau giữa các người duyệt; thêm vào gold.json')
    for image_id, name in private_owner.items():
        chosen[image_id] = (name, checked(paths[name], image_id, names))

    with tempfile.TemporaryDirectory() as tmp:
        manifest = Path(tmp) / 'pool.json'
        write_json(manifest, read_json(parent / 'pool_manifest.json'))
        pool_mod.prepare_pool(manifest, out, pcfg['purpose'], name=out.name,
                              taxonomy_path=pool_mod.REPO_ROOT / pcfg['taxonomy_path'])
    with workspace_lock(out):
        mcfg = read_json(out / 'workspace.json')
        mcfg['postprocess'] = pcfg.get('postprocess', {})
        mcfg['merged_from'] = {'parent': pcfg['name'], 'parts': sorted(cfgs), 'gold_choices': len(gold), 'at': now()}
        write_json(out / 'workspace.json', mcfg)
        (out / 'teacher_runs').mkdir(exist_ok=True)
        for image_id in pcfg['image_ids']:
            name, source = chosen[image_id]
            record = deepcopy(source)
            if record.get('teacher'):
                bundle = record['teacher']['bundle_sha256'] + '.json'
                if not (out / 'teacher_runs' / bundle).exists():
                    shutil.copyfile(Path(paths[name]) / 'teacher_runs' / bundle, out / 'teacher_runs' / bundle)
            record['history'].append({'event': 'merged_from_reviewer_workspace', 'at': now(), 'source_workspace': name,
                                      'gold': image_id in gold, 'common': image_id in common,
                                      'source_approval_signature': source['approval_signature']})
            record['approval_signature'] = signature(out, record)  # payload excludes history/signature
            write_json(item_path(out, image_id), record)
    for image_id in pcfg['image_ids']:
        checked(out, image_id, names)  # merged workspace passes the same gates
    return {'workspace': str(out), 'images': len(chosen), 'common': len(common), 'gold_from_file': len(gold),
            'per_source': {n: sum(v[0] == n for v in chosen.values()) for n in cfgs}}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--parent', type=Path, required=True)
    p.add_argument('--parts', type=Path, nargs='+', required=True)
    p.add_argument('--gold', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    gold = read_json(a.gold) if a.gold else None
    print(json.dumps(merge(a.parent, [str(x) for x in a.parts], a.out, gold), ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
