"""Regenerate the training log for the report: docs/TRAINING_LOG.md + eval/training_runs.csv.

Reads every detector run (runs/waste_pilot/*/pilot_summary.json), every scorecard (eval/scorecards/*.json,
matched to a run by checkpoint SHA-256; the latest card per run and locked set wins) and every battery run
(runs/battery_screen/*/battery_report.json). Numbers are copied, never recomputed or typed by hand.
Add one line to NOTES for each new run (what changed and why), then:

  backend/.venv-linux/bin/python scripts/training_log.py
"""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETS = [('smoke_v3_val', 'Val đã khóa (267 ảnh, 75% băng chuyền)'), ('plitter_test_v1', 'Lề đường (122 ảnh)'),
        ('closeup_test_v1', 'Chụp cận (160 ảnh, chai và lon)')]
NOTES = {
    'yolo26n_v7c_960': 'Thí nghiệm 17/12: như v7b nhưng chỉ giữ 50% ảnh nhóm gắn không có lớp hiếm (--pool-keep 0.5, bỏ 1.683 ảnh nền trơn); dừng ở epoch 63 theo yêu cầu, train tiếp bằng --resume đến 80. Kém v7b ở cả 3 tập khóa (mAP50-95 smoke 0,153, lề đường 0,173, cận cảnh 0,549), ảnh demo 7/12, cận cảnh 85 đúng thùng và 2 SAI THÙNG. Giả thuyết "ảnh nền trơn làm kém" không được ủng hộ: bỏ bớt chúng làm kết quả tệ hơn. Không đổi model demo.',
    'yolo26n_v7b_960': 'Đợt 2 của v7 (16–17/12): như v7a (3.912 ảnh nhóm) + Roboflow cigarette-butts 1.135 ảnh và rac-thai-con-lai 498 ảnh (xốp, y tế, túi, khăn giấy), batch 12, best epoch 64/80. Không đạt D15: smoke mAP50 0,222 (v1.0 0,264), ảnh demo 7/12, đúng thùng demo 7 so với 8, cận cảnh 97 so với 98. mAP50-95 tốt nhất đến nay ở lề đường (0,199) và cận cảnh (0,615); precision cận cảnh 0,93 nhưng recall 0,52 (bỏ sót 59/182). Không sai thùng lần nào. Không đổi model demo.',
    'yolo26n_v7a_960': 'Đợt 1 của v7 (16/12): train v4 + 3.739 ảnh nhóm tự gắn nhãn (phần lớn Garbage Dataset nền trơn), 11 lớp (ADR D18), chấm trên tập khóa 9 lớp bằng cách gộp xốp/y tế vào other_litter. Không đạt D15: smoke thấp hơn v1.0 0,036 (cho phép 0,02), ảnh demo 7/12 (cần ≥10), đúng thùng trên 12 ảnh demo 7 so với 8. Tốt hơn v1.0 ở lề đường (mAP50 0,273 so với 0,119; 42 so với 5 vật đúng thùng) và chụp cận (105 so với 98 vật đúng thùng); không chỉ sai thùng lần nào. Không đổi model demo.',
    'yolo26n_multisource30_v1': 'Model demo gốc. 1.655 ảnh train: WaRP (băng chuyền) 1.000, TACO 600, ảnh đường phố không rác 55.',
    'yolo26n_v4_640': 'v4: bỏ 291 ảnh TACO thiếu giấy phép, thêm 1.087 ảnh pLitterStreet (lề đường Đông Nam Á).',
    'yolo26n_v4_960': 'Như v4-640, ảnh 960 px để thấy vật nhỏ. Ứng viên dự phòng, chọn sau khi đã thấy điểm; checkpoint chọn trên smoke, epoch 29/30 (ADR D14). Đo 16/12: đạt 4 điều kiện mục 6 (CPU 44 ms, pytest --run-model-tests đạt, 10/12 ảnh demo qua backend). Đổi làm model demo rồi quay về v1.0 cùng ngày 16/12 (ADR D16, D17): không chỉ sai thùng lần nào, nhưng chỉ đúng thùng ít hơn trên ảnh chụp cận (12 ảnh demo 5 so với 8; cận cảnh 87 so với 98 trên 182 vật). Lề đường tốt hơn hẳn (37 so với 5 vật đúng thùng).',
    'yolo26n_v5a_960_e80': 'Như v4-960, đặt 80 epoch, dừng sớm ở 67 (v4 chạy hết 30 epoch mà điểm còn tăng).',
    'yolo26n_v6_960': 'Kế hoạch docs/KE_HOACH_CAI_TIEN_DETECTOR.md: tập v5 = v4 + 800 ảnh Drinking Waste (chai, lon chụp gần, CC0) + nhân đôi TACO; chọn checkpoint trên 10% cắt từ train, không còn dùng tập val đã khóa. KHÔNG triển khai (trượt tiêu chí mục 6): smoke 0.179 (thấp hơn model demo 0.085), 12 ảnh demo 9/12 (cần ≥10; sai nắp chai, vòng nhựa, cốc). Lưu ý: cận cảnh 0.993 bị thổi phồng vì cùng nguồn Drinking Waste với train (khác vật, cùng cách chụp); smoke của mọi run trước đều có lợi vì tập đó từng dùng để chọn checkpoint, v6 là run duy nhất được chấm smoke công bằng.',
    'yolo26s_v5b_960_e60': 'Như v4-960, model lớn hơn (YOLO26s), đặt 60 epoch, dừng sớm ở 39 (tốt nhất epoch 19). Bị ngắt 2 lần (epoch 14, 29) và chạy tiếp bằng --resume. KHÔNG dùng: trên 12 ảnh demo chụp cận chỉ nhận đúng 3/12 (model cũ 11/12, v5a 9/12): overfit, mất khả năng nhận vật chụp gần; hai tập đã khóa không có ảnh cận nên không thấy lỗi này.',
}


def load(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def scorecards():
    cards = {}
    for path in sorted((ROOT / 'eval/scorecards').glob('*.json')):
        card = load(path)
        sha = (card.get('model') or {}).get('sha256')
        if not sha:
            continue
        sets = card.get('test_sets') or {}
        for name, ts in (sets.items() if isinstance(sets, dict) else ((Path(t['lock']).stem, t) for t in sets)):
            key = (sha, name)
            if key not in cards or cards[key]['created_at'] <= card['created_at']:
                cards[key] = {**ts, 'created_at': card['created_at']}
    return cards


def wall_seconds(results: Path) -> float:
    """results.csv 'time' is cumulative but restarts at 0 after --resume: add up each segment's last value."""
    times = [float(row['time']) for row in csv.DictReader(results.open())]
    return sum(t for t, nxt in zip(times, times[1:] + [0.0]) if nxt < t)


def detector_rows():
    deployed = load(ROOT / 'backend/app/yolo_detector_manifest.json')['checkpoint_sha256']
    cards, rows = scorecards(), []
    for summary_path in sorted((ROOT / 'runs/waste_pilot').glob('*/pilot_summary.json')):
        s, run_dir = load(summary_path), summary_path.parent
        sha = s.get('best_checkpoint_sha256')
        results = run_dir / 'results.csv'
        epochs = sum(1 for _ in results.open()) - 1 if results.exists() else None
        row = {'run': run_dir.name, 'date': datetime.fromtimestamp(results.stat().st_mtime).strftime('%d/%m/%Y') if results.exists() else '',
               'model': s.get('model', '').replace('.pt', ''), 'imgsz': s.get('imgsz'), 'epochs': epochs,
               'epochs_requested': s.get('epochs_requested'), 'train_images': (s.get('image_counts') or {}).get('train'),
               'train_minutes': round(wall_seconds(results) / 60) if results.exists() else None,
               'deployed': sha == deployed, 'sha256': sha, 'note': NOTES.get(run_dir.name, '')}
        check = ROOT / 'eval/demo_checks' / f'{run_dir.name}.json'
        row['demo_photos'] = '{hits}/{total}'.format(**load(check)) if check.exists() else ''
        for key, _ in SETS:
            card = cards.get((sha, key))
            row[f'{key}_map50'] = round(card['map50'], 3) if card else None
            row[f'{key}_ci95'] = '–'.join(f'{x:.3f}' for x in card['map50_ci95']) if card and card.get('map50_ci95') else ''
            row[f'{key}_small_recall'] = round(card['small_object_recall'], 3) if card and card.get('small_object_recall') is not None else None
            row[f'{key}_ms'] = round(card['model_ms_per_image']['p50'], 1) if card and card.get('model_ms_per_image') else None
        rows.append(row)
    return sorted(rows, key=lambda r: (r['date'][6:], r['date'][3:5], r['date'][:2], r['run']))


def battery_rows():
    rows = []
    for path in sorted((ROOT / 'runs/battery_screen').glob('*/battery_report.json')):
        r = load(path)
        test = r.get('test') or {}
        rows.append({'run': path.parent.name, 'threshold': r.get('threshold'), 'precision': test.get('precision'),
                     'recall': test.get('recall'), 'images': '/'.join(str(v) for v in (r.get('image_counts') or {}).values()), 'status': r.get('runtime_status', '')})
    return rows


def fmt(x, nd=3):
    return '' if x is None else (f'{x:.{nd}f}' if isinstance(x, float) else str(x))


def main():
    rows = detector_rows()
    fields = list(rows[0]) if rows else []
    with (ROOT / 'eval/training_runs.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# Nhật ký train', '',
             'File này được sinh tự động bằng `scripts/training_log.py` từ `runs/` và `eval/scorecards/`; đừng sửa tay.',
             'Bản CSV để vẽ biểu đồ: `eval/training_runs.csv`. Số đo lấy từ `eval/run_eval.py` trên các tập đã khóa bằng hash,',
             'ngưỡng 0,25; khoảng trong ngoặc là CI95 bootstrap. Ô trống: chưa đo trên tập đó.', '',
             '## Detector (9 nhóm vật thể)', '',
             '| Lần train | Ngày | Model | Ảnh | Epoch (chạy/đặt) | Ảnh train | Phút | ' + ' | '.join(f'mAP50 {label}' for _, label in SETS)
             + ' | Recall vật nhỏ lề đường | ms/ảnh | 12 ảnh demo | Demo |',
             '|' + '---|' * (11 + len(SETS))]
    for r in rows:
        cells = [f"`{r['run']}`", r['date'], r['model'], fmt(r['imgsz']), f"{fmt(r['epochs'])}/{fmt(r['epochs_requested'])}",
                 fmt(r['train_images']), fmt(r['train_minutes'])]
        cells += [f"{fmt(r[f'{k}_map50'])} [{r[f'{k}_ci95']}]" if r[f'{k}_map50'] is not None else '' for k, _ in SETS]
        cells += [fmt(r['plitter_test_v1_small_recall']), fmt(r['plitter_test_v1_ms'] or r['smoke_v3_val_ms'], 1), r['demo_photos'], 'đang chạy' if r['deployed'] else '']
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines += ['', '### Thay đổi ở từng lần', ''] + [f"- `{r['run']}`: {r['note'] or '(chưa ghi chú)'}" for r in rows]
    lines += ['', '## Bộ sàng lọc pin (battery / not_battery)', '', '| Lần train | Ngưỡng | Precision test | Recall test | Ảnh train/val/test | Trạng thái |', '|---|---|---|---|---|---|']
    lines += [f"| `{b['run']}` | {fmt(b['threshold'], 2)} | {fmt(b['precision'])} | {fmt(b['recall'])} | {b['images']} | {b['status']} |" for b in battery_rows()]
    (ROOT / 'docs/TRAINING_LOG.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'{len(rows)} detector runs -> docs/TRAINING_LOG.md, eval/training_runs.csv')


if __name__ == '__main__':
    main()
