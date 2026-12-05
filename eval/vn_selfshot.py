"""vn_selfshot_test: the group's own photos taken in Vietnam, hand-labelled with the detector's 9 groups,
to measure domain shift (stage 3). NEVER used to train or tune anything: only `test/` exists, outside
datasets cannot enter, the training script refuses this folder.

  init      folders + classes.txt (the 9 groups of the detector in use)
  prepare   one session's photos: --session (outing) and --place (ward/district, province; never an address
            or coordinates) go to manifest.json; EXIF rotation baked in, all metadata (GPS) dropped
  check     labels valid, every image in the manifest, counts per class
  lock      eval/locks/<name>.lock (readable by eval/run_eval.py)
  baseline  the current main model on this lock AND on the original test lock(s), one run, same settings;
            writes eval/scorecards/vn_selfshot_<ts>.json and docs/eval_vn_selfshot.md

Usage (repo root):
  backend/.venv-linux/bin/python eval/vn_selfshot.py init
  backend/.venv-linux/bin/python eval/vn_selfshot.py prepare --src ~/Pictures/0612 --session "06/12 Hoa Khanh" \\
      --place "Hòa Khánh Bắc, Liên Chiểu, Đà Nẵng"
  backend/.venv-linux/bin/python eval/vn_selfshot.py check
  backend/.venv-linux/bin/python eval/vn_selfshot.py lock --name vn_selfshot_test_v1
  backend/.venv-linux/bin/python eval/vn_selfshot.py baseline --lock eval/locks/vn_selfshot_test_v1.lock
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / 'eval'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import handlabel as hl  # noqa: E402

DATA = ROOT / 'data/vn_selfshot_test'
DOC = ROOT / 'docs/eval_vn_selfshot.md'
LOCK_DIR = ROOT / 'eval/locks'
CARD_DIR = ROOT / 'eval/scorecards'
MODEL = ROOT / 'models/registry/detector/v1.0'
REFERENCE_LOCKS = [ROOT / 'eval/locks/smoke_v3_test.lock']   # the original test split of waste_multisource_v3
MIN_SUPPORT = 10
README = ('Ảnh nhóm tự chụp ở Việt Nam, gán tay theo 9 nhóm của detector. KHÔNG BAO GIỜ dùng để train hay chỉnh ngưỡng.\n'
          'Hướng dẫn: docs/VN_SELFSHOT_GUIDE.md. Thứ tự lớp: classes.txt (dòng 1 = id 0).\n')


def detector_classes() -> tuple[str, ...]:
    rows = json.loads((ROOT / 'backend/app/yolo_detector_manifest.json').read_text(encoding='utf-8'))['class_mapping']
    return tuple(r['class_name'] for r in sorted(rows, key=lambda r: r['class_id']))


def spec(data: Path = DATA) -> hl.SetSpec:
    return hl.SetSpec('vn_selfshot_test', data, detector_classes(), ('test',), README,
                      external_split=None, required_fields=('place',))


def cmd_prepare(src: Path, session: str, place: str, data: Path = DATA) -> int:
    place = hl.clean_text(place, '--place (phường/xã, quận/huyện, tỉnh/thành)', 'Hòa Khánh Bắc, Liên Chiểu, Đà Nẵng')
    hl.ingest(spec(data), src, 'test', hl.clean_session(session), 'own', {'place': place})
    return 0


def cmd_lock(name: str, data: Path = DATA, lock_dir: Path = LOCK_DIR) -> int:
    return hl.lock(spec(data), name, lock_dir, item_fields=('place',))


def cmd_baseline(lock: Path, references=None, model: Path = MODEL, card_dir: Path = CARD_DIR, doc: Path | None = DOC,
                 run=None) -> dict:
    """Same model, same settings, one run over vn_selfshot and the original test set(s): the gap is the shift."""
    import run_eval as ev
    body = json.loads(Path(lock).read_text(encoding='utf-8'))
    if body.get('kind') != 'vn_selfshot_test':
        raise SystemExit(f'{lock}: không phải lock của vn_selfshot_test')
    references = [Path(r) for r in (references or REFERENCE_LOCKS)]
    card_dir.mkdir(parents=True, exist_ok=True)
    out = card_dir / f"vn_selfshot_{datetime.now():%Y%m%d_%H%M%S}.json"
    (run or ev.main)(['run', '--model', str(model), '--lock', str(lock), *map(str, references), '--out', str(out)])
    card = json.loads(out.read_text(encoding='utf-8'))
    places = Counter(i.get('place') for i in body['items'])
    if doc is not None:
        doc.write_text(render(card, body['name'], [json.loads(r.read_text())['name'] for r in references], places), encoding='utf-8')
    return card


def _f(x, d=3):
    return '–' if x is None else f'{x:.{d}f}'


def _ci(c):
    return '' if not c else f' ({c[0]:.3f}–{c[1]:.3f})'


def render(card: dict, vn: str, refs: list[str], places: Counter) -> str:
    sets = card['test_sets']
    names = card['model']['names']
    v = sets[vn]
    L = ['# Domain shift: model chính trên ảnh tự chụp ở Việt Nam', '',
         f"Tự sinh bởi `eval/vn_selfshot.py baseline` lúc {card['created_at']} (commit `{(card['code']['git_commit'] or '')[:7]}`). "
         'Không sửa tay. Tập `vn_selfshot_test` không bao giờ dùng để train hay chỉnh ngưỡng.', '',
         f"Model `{card['model']['weights']}` (SHA-256 `{card['model']['sha256'][:16]}`), imgsz {card['config']['imgsz']}, "
         f"AP nội suy 101 điểm, CI95 bootstrap theo ảnh ({card['config']['bootstrap']} lần), precision/recall ở conf {card['config']['operating_conf']}.", '',
         '## Tổng', '', '| Tập | Ảnh | Vật | mAP50 (CI95) | mAP50-95 (CI95) | Recall vật nhỏ | FP/ảnh âm |', '|---|---:|---:|---|---|---:|---:|']
    for name in [vn, *refs]:
        s = sets[name]
        L.append(f"| `{name}`{' (ảnh Việt Nam)' if name == vn else ' (test gốc)'} | {s['images']} | {s['objects']} | "
                 f"{_f(s['map50'])}{_ci(s['map50_ci95'])} | {_f(s['map50_95'])}{_ci(s['map50_95_ci95'])} | "
                 f"{_f(s['small_object_recall'])} | {_f(s['fp_per_negative_image'], 2)} |")
    L += ['']
    for ref in refs:
        r = sets[ref]
        if v['map50'] is not None and r['map50'] is not None:
            gap = v['map50'] - r['map50']
            overlap = v['map50_ci95'] and r['map50_ci95'] and not (v['map50_ci95'][1] < r['map50_ci95'][0] or r['map50_ci95'][1] < v['map50_ci95'][0])
            L.append(f"- So với `{ref}`: mAP50 chênh **{gap:+.3f}**; khoảng tin cậy "
                     + ('**chồng nhau**: chưa đủ bằng chứng là có domain shift.' if overlap else '**không chồng nhau**.'))
    L += ['', '## Theo nhóm (AP50, CI95 và số vật)', '', '| Nhóm | ' + ' | '.join(f'`{n}`' for n in [vn, *refs]) + ' |',
          '|---|' + '---:|' * (1 + len(refs))]
    for c in names:
        metrics = [sets[n]['per_class'][c] for n in [vn, *refs]]
        cells = [f"{_f(m['ap50'])}{_ci(m.get('ap50_ci95'))} ({m['gt']})" for m in metrics]
        L.append(f'| `{c}` | ' + ' | '.join(cells) + ' |')
    L += ['', f'Nhóm có dưới {MIN_SUPPORT} vật: số chỉ để tham khảo.', '', '## Nơi chụp của tập Việt Nam', '',
          '| Nơi chụp | Ảnh |', '|---|---:|'] + [f'| {p} | {n} |' for p, n in places.most_common()] + [
          '', '## Quy tắc thay model demo', '',
          '- Model mới chỉ thay bản demo khi **tốt hơn trên `vn_selfshot_test` mà không tụt trên test gốc**, so bằng cùng lệnh này.',
          '- Chỉ train lại khi người dùng duyệt (ADR D12).', '']
    return '\n'.join(L)


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    sub.add_parser('init')
    pr = sub.add_parser('prepare')
    pr.add_argument('--src', type=Path, required=True)
    pr.add_argument('--session', required=True, help='buổi chụp, ví dụ "06/12 Hoa Khanh"')
    pr.add_argument('--place', required=True, help='phường/xã, quận/huyện, tỉnh/thành; không ghi số nhà hay tọa độ')
    sub.add_parser('check')
    lk = sub.add_parser('lock'); lk.add_argument('--name', required=True)
    bl = sub.add_parser('baseline')
    bl.add_argument('--lock', type=Path, required=True)
    bl.add_argument('--reference', type=Path, nargs='+', help='lock(s) of the original test set; default smoke_v3_test')
    bl.add_argument('--model', type=Path, default=MODEL)
    args = parser.parse_args(argv)
    if args.cmd == 'init':
        return hl.init(spec())
    if args.cmd == 'prepare':
        return cmd_prepare(args.src, args.session, args.place)
    if args.cmd == 'check':
        return hl.check(spec(), MIN_SUPPORT)
    if args.cmd == 'lock':
        return cmd_lock(args.name)
    cmd_baseline(args.lock, args.reference, args.model)
    return 0


if __name__ == '__main__':
    sys.exit(main())
