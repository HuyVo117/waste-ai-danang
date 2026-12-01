"""Inter-reviewer agreement on the shared images of split workspaces (docs/LABELING_GUIDE.md 5.5).

Units: per image, object boxes of all reviewers are clustered (one box per reviewer per
cluster, IoU >= 0.5, greedy by IoU). A reviewer without a box in a cluster is rated
'absent', so missed objects count as disagreement. Ignore regions are not rated.
  * group: Fleiss' kappa over all reviewers + Cohen's kappa per pair (categories = 11 groups + absent);
  * material: Fleiss/Cohen on clusters where the rated reviewers all drew a box.
Guide threshold: kappa < 0.6 -> revise the guide, then review again.
Prints the image_ids with any disagreement so the team can settle the Gold version.

Usage: experiments/teacher/.venv/bin/python experiments/teacher/compute_kappa.py \
    --workspaces data/teacher_student/medical_s300_p1 data/teacher_student/medical_s300_p2 data/teacher_student/medical_s300_p3
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.teacher_student.common import iou  # noqa: E402
from scripts.teacher_student.review import config, get_item  # noqa: E402

ABSENT = 'absent'
THRESHOLD = 0.6


def cluster(boxes_by_rater, min_iou=0.5):
    """boxes_by_rater: {rater: [box dict]} -> list of {rater: box}."""
    clusters = []
    for rater, boxes in boxes_by_rater.items():
        pairs = sorted(((iou(b['box'], c['anchor']['box']), bi, ci) for bi, b in enumerate(boxes)
                        for ci, c in enumerate(clusters)), reverse=True)
        used_b, used_c = set(), set()
        for score, bi, ci in pairs:
            if score < min_iou or bi in used_b or ci in used_c or rater in clusters[ci]['members']:
                continue
            clusters[ci]['members'][rater] = boxes[bi]; used_b.add(bi); used_c.add(ci)
        for bi, b in enumerate(boxes):
            if bi not in used_b:
                clusters.append({'anchor': b, 'members': {rater: b}})
    return [c['members'] for c in clusters]


def fleiss(rows, categories):
    """rows: list of label lists (same number of raters each)."""
    if not rows:
        return None
    n = len(rows[0])
    counts = [Counter(r) for r in rows]
    p_bar = sum((sum(c[k] ** 2 for k in categories) - n) / (n * (n - 1)) for c in counts) / len(rows)
    totals = Counter()
    for c in counts:
        totals.update(c)
    p_e = sum((totals[k] / (len(rows) * n)) ** 2 for k in categories)
    return None if p_e >= 1 else (p_bar - p_e) / (1 - p_e)


def observed(rows):
    """Share of units on which every rater gave the same label."""
    return sum(len(set(r)) == 1 for r in rows) / len(rows) if rows else None


def cohen(a, b):
    if not a:
        return None
    po = sum(x == y for x, y in zip(a, b)) / len(a)
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / len(a) ** 2
    return None if pe >= 1 else (po - pe) / (1 - pe)


def agreement(workspaces, allow_unapproved=False):
    cfgs = {Path(w).name: config(w) for w in workspaces}
    commons = {tuple(c['split']['common_ids']) for c in cfgs.values() if c.get('split')}
    if len(commons) != 1 or any(not c.get('split') for c in cfgs.values()):
        raise ValueError('Các workspace không cùng một lần tách (common_ids khác nhau)')
    common = list(commons.pop())
    names = next(iter(cfgs.values()))['taxonomy']
    raters = list(cfgs)
    not_ready = [(r, i) for r in raters for i in common if get_item(workspaces[raters.index(r)], i)['status'] != 'approved']
    if not_ready and not allow_unapproved:
        raise ValueError(f'{len(not_ready)} lượt ảnh chung chưa duyệt (approved), ví dụ {not_ready[:5]}')
    group_rows, material_rows, disagreements = [], [], {}
    pair_group = {p: ([], []) for p in itertools.combinations(raters, 2)}
    pair_material = {p: ([], []) for p in itertools.combinations(raters, 2)}
    for image_id in common:
        boxes = {r: [b for b in get_item(workspaces[k], image_id)['draft_boxes'] if b.get('kind', 'object') == 'object']
                 for k, r in enumerate(raters)}
        issues = []
        for members in cluster(boxes):
            labels = [names[members[r]['class_id']] if r in members and members[r]['class_id'] is not None else ABSENT
                      for r in raters]
            group_rows.append(labels)
            for (a, b) in pair_group:
                if a in members or b in members:
                    pair_group[(a, b)][0].append(labels[raters.index(a)]); pair_group[(a, b)][1].append(labels[raters.index(b)])
                if a in members and b in members:
                    pair_material[(a, b)][0].append(members[a]['material']); pair_material[(a, b)][1].append(members[b]['material'])
            mats = [members[r]['material'] for r in raters if r in members]
            if len(mats) == len(raters):
                material_rows.append(mats)
            if len(set(labels)) > 1 or len(set(mats)) > 1:
                issues.append({'groups': dict(zip(raters, labels)), 'materials': {r: members[r]['material'] for r in members}})
        if issues:
            disagreements[image_id] = issues
    material_cats = sorted({m for row in material_rows for m in row} | {m for p in pair_material.values() for side in p for m in side})
    result = {
        'raters': raters, 'common_images': len(common), 'clusters': len(group_rows),
        'fleiss_group': fleiss(group_rows, names + [ABSENT]),
        'fleiss_material': fleiss(material_rows, material_cats),
        'observed_group': observed(group_rows), 'observed_material': observed(material_rows),
        'cohen_group': {f'{a}-{b}': cohen(*v) for (a, b), v in pair_group.items()},
        'cohen_material': {f'{a}-{b}': cohen(*v) for (a, b), v in pair_material.items()},
        'images_with_disagreement': sorted(disagreements), 'details': disagreements,
        'not_approved': not_ready,
    }
    # Kappa is undefined when one category is used for every unit (P_e = 1); with 100 %
    # observed agreement that is perfect agreement, not a guide problem.
    def passes(k, obs):
        return (k is not None and k >= THRESHOLD) or (k is None and obs == 1.0)
    ok = passes(result['fleiss_group'], result['observed_group']) and passes(result['fleiss_material'], result['observed_material'])
    result['verdict'] = 'ok' if ok else f'kappa < {THRESHOLD} hoặc không tính được: sửa LABELING_GUIDE rồi duyệt lại'
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--workspaces', type=Path, nargs='+', required=True)
    p.add_argument('--out', type=Path)
    p.add_argument('--allow-unapproved', action='store_true', help='diagnostic only; not for the Gold decision')
    a = p.parse_args(argv)
    r = agreement([str(w) for w in a.workspaces], a.allow_unapproved)
    fmt = lambda v: '—' if v is None else f'{v:.3f}'
    print(f"{r['common_images']} ảnh chung, {r['clusters']} cụm vật thể | Fleiss nhóm {fmt(r['fleiss_group'])} (đồng thuận {fmt(r['observed_group'])})"
          f" | Fleiss vật liệu {fmt(r['fleiss_material'])} (đồng thuận {fmt(r['observed_material'])})")
    for k in r['cohen_group']:
        print(f"  Cohen {k}: nhóm {fmt(r['cohen_group'][k])}, vật liệu {fmt(r['cohen_material'][k])}")
    print(f"Kết luận: {r['verdict']}")
    print(f"{len(r['images_with_disagreement'])} ảnh bất đồng (cần chốt Gold): " + ' '.join(r['images_with_disagreement']))
    if a.out:
        a.out.write_text(json.dumps(r, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
