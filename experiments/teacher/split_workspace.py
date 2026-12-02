"""Split a reviewed-nothing-yet schema-2 workspace into one workspace per reviewer.

Each reviewer gets the same COMMON images (for kappa) plus a disjoint PRIVATE share of
the rest (round-robin). Two modes:
  * stratified (--common-per-class): per `sample_class` of the pool manifest (medical);
  * unstratified (--common N): N common images drawn from the whole pool (PlastOPol test).
Teacher proposals are copied with their original bundle file (provenance still
verifiable) and the workspace's post-processing settings are carried over. Each draft keeps
its existing boxes (e.g. the source's own unlabeled 'original' boxes, never relabeled from
Teacher) and adds the visible Suggested boxes (origin 'teacher') that do not overlap them
(IoU < 0.5), so reviewers correct classes / delete false boxes instead of redrawing.

Usage (repo root):
  experiments/teacher/.venv/bin/python experiments/teacher/split_workspace.py \
      --source data/teacher_student/medical_train_s300_v1 --prefix medical_s300 \
      --reviewers 3 --common-per-class 10 --seed 42
  experiments/teacher/.venv/bin/python experiments/teacher/split_workspace.py \
      --source data/teacher_student/plastopol_test_cross_v1 --prefix plastopol_test \
      --reviewers 3 --common 30 --seed 42
Class of each image (stratified mode) = `sample_class` in the source pool manifest.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.teacher_student.common import iou, read_json, write_json  # noqa: E402
from scripts.teacher_student import pool as pool_mod  # noqa: E402
from scripts.teacher_student.postprocess import VERSION, suggest_record, workspace_settings  # noqa: E402
from scripts.teacher_student.review import config, get_item, item_path, now, workspace_lock  # noqa: E402

DRAFT_KEYS = ('kind', 'class_id', 'box', 'material', 'food_residue', 'battery_visible', 'proposal_id', 'raw_label')
OVERLAP_IOU = 0.5


def plan_split(rows, reviewers, common_per_class=None, seed=42, common_total=None):
    """Exactly one of common_per_class (stratified by sample_class) / common_total (whole pool)."""
    if (common_per_class is None) == (common_total is None):
        raise ValueError('Chọn đúng một trong common_per_class / common_total')
    by_class = defaultdict(list)
    for row in rows:
        if common_total is None and 'sample_class' not in row:
            raise ValueError('Pool manifest thiếu sample_class; dùng --common N để tách không phân tầng')
        by_class[row.get('sample_class', 'all') if common_total is None else 'all'].append(row['sha256'][:20])
    if common_total is not None:
        common_per_class = common_total
        if common_total >= len(rows):
            raise ValueError(f'common_total {common_total} phải nhỏ hơn số ảnh {len(rows)}')
    rng = random.Random(seed)
    common, private = [], {f'p{k + 1}': [] for k in range(reviewers)}
    for cls in sorted(by_class):
        ids = sorted(by_class[cls])
        rng.shuffle(ids)
        if len(ids) < common_per_class:
            raise ValueError(f'Lớp {cls} chỉ có {len(ids)} ảnh')
        common += ids[:common_per_class]
        for k, image_id in enumerate(ids[common_per_class:]):
            private[f'p{k % reviewers + 1}'].append(image_id)
    return common, private


def draft_from_suggested(suggested, existing=()):
    """Existing draft boxes kept unchanged; visible suggestions overlapping one of them dropped."""
    boxes = [dict(b) for b in existing]
    for s in suggested['suggestions']:
        if s['visible'] and all(iou(s['box'], b['box']) < OVERLAP_IOU for b in existing if b.get('kind', 'object') == 'object'):
            box = {k: s[k] for k in DRAFT_KEYS if k in s}
            boxes.append({**box, 'origin': 'teacher', 'confidence': None, 'original_index': None})
    return boxes


def split(source, out_dir, prefix, reviewers=3, common_per_class=10, seed=42, common_total=None):
    source, out_dir = Path(source).resolve(), Path(out_dir).resolve()
    cfg = config(source)
    if cfg['schema_version'] != 2:
        raise ValueError('Chỉ tách workspace schema 2')
    records = {i: get_item(source, i) for i in cfg['image_ids']}
    started = [i for i, r in records.items() if r['status'] != 'pending' or r['review'] is not None]
    if started:
        raise ValueError(f'{len(started)} ảnh đã có review trong workspace nguồn; không tách để tránh mất công duyệt')
    rows = read_json(source / 'pool_manifest.json')
    if common_total is not None:
        common_per_class = None
    common, private = plan_split(rows, reviewers, common_per_class, seed, common_total)
    targets = {name: out_dir / f'{prefix}_{name}' for name in private}
    if any(t.exists() for t in targets.values()):
        raise ValueError('Workspace đích đã tồn tại; chọn prefix khác')
    by_id = {r['sha256'][:20]: r for r in rows}
    settings = workspace_settings(cfg)
    summary = {}
    for name, target in targets.items():
        order = common + private[name]
        random.Random(f'{seed}:{name}').shuffle(order)  # common images are not all first
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / 'pool.json'
            write_json(manifest, [by_id[i] for i in order])
            pool_mod.prepare_pool(manifest, target, cfg['purpose'], name=f'{prefix}_{name}',
                                  taxonomy_path=pool_mod.REPO_ROOT / cfg['taxonomy_path'])  # parent's pinned taxonomy
        with workspace_lock(target):
            child = read_json(target / 'workspace.json')
            child['postprocess'] = settings
            child['split'] = {'parent': cfg['name'], 'parent_pool_manifest_sha256': cfg['pool_manifest_sha256'],
                              'reviewer_slot': name, 'common_ids': sorted(common), 'seed': seed,
                              'common_per_class': common_per_class, 'common_total': len(common),
                              'stratified': common_total is None, 'reviewers': reviewers}
            write_json(target / 'workspace.json', child)
            (target / 'teacher_runs').mkdir(exist_ok=True)
            names = child['taxonomy']
            for image_id in order:
                parent = records[image_id]
                record = read_json(item_path(target, image_id))
                if parent['teacher']:
                    bundle = parent['teacher']['bundle_sha256'] + '.json'
                    if not (target / 'teacher_runs' / bundle).exists():
                        shutil.copyfile(source / 'teacher_runs' / bundle, target / 'teacher_runs' / bundle)
                    record['teacher'] = parent['teacher']
                    suggested = suggest_record(record, names, settings)
                    kept = record['draft_boxes']
                    record['draft_boxes'] = draft_from_suggested(suggested, kept)
                    record['revision'] += 1
                    record['history'].append({'event': 'teacher_copied_from_parent_and_draft_prefilled_from_suggested',
                                              'at': now(), 'parent': cfg['name'], 'postprocess_version': VERSION,
                                              'suggestions_sha256': suggested['suggestions_sha256'],
                                              'kept_existing_boxes': len(kept),
                                              'added_teacher_boxes': len(record['draft_boxes']) - len(kept), 'approved': False})
                write_json(item_path(target, image_id), record)
        for image_id in order:  # full provenance verification of every copied item
            get_item(target, image_id)
        classes = Counter(by_id[i].get('sample_class', 'all') for i in order)
        summary[name] = {'workspace': str(target), 'images': len(order), 'common': len(common),
                         'private': len(private[name]), 'per_class': dict(classes)}
    return {'common_ids': len(common), 'reviewers': summary}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, default=ROOT / 'data/teacher_student')
    p.add_argument('--prefix', required=True)
    p.add_argument('--reviewers', type=int, default=3)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--common-per-class', type=int, default=10, help='stratified by sample_class')
    mode.add_argument('--common', type=int, help='N common images from the whole pool (no sample_class needed)')
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args(argv)
    print(json.dumps(split(a.source, a.out_dir, a.prefix, a.reviewers, a.common_per_class, a.seed, a.common), ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
