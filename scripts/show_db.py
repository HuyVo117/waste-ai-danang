"""Show what the system stores, read-only (for a demo or a check). Never writes, never needs the server.

  1. SQLite data/waste_history.db: every table, row count, recent rows (photos left out); seeded sample
     reports are marked [MẪU] (they are not real events).
  2. Review queue data/contributions/: photos sent with consent and the label feedback attached to them.
  3. What is deliberately NOT stored: pairing sessions and analyses live in RAM only, the history page lives
     in the browser, coordinates are never kept.

  backend/.venv-linux/bin/python scripts/show_db.py [--rows 10]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DB = ROOT / 'data/waste_history.db'
QUEUE = ROOT / 'data/contributions'
HIDDEN = {'image_base64', 'probabilities_json', 'top_predictions_json', 'quality_assessment_json', 'recommendation_json'}


def sample_keys() -> set:
    from backend.app.database import INITIAL_LITTER_REPORTS_SEED
    return {(round(i['latitude'], 5), round(i['longitude'], 5), i['address']) for i in INITIAL_LITTER_REPORTS_SEED}


def cut(value, n=48):
    text = '' if value is None else str(value).replace('\n', ' ')
    return text if len(text) <= n else text[:n - 1] + '…'


def show_sqlite(rows: int):
    print(f'== 1. SQLite {DB.relative_to(ROOT)} (chỉ đọc)')
    if not DB.exists():
        print('   chưa có file database'); return
    con = sqlite3.connect(f'file:{DB}?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    samples = sample_keys()
    for (table,) in con.execute("select name from sqlite_master where type='table' and name not like 'sqlite_%' order by name"):
        total = con.execute(f'select count(*) from "{table}"').fetchone()[0]
        cols = [c[1] for c in con.execute(f'pragma table_info("{table}")') if c[1] not in HIDDEN]
        print(f'\n-- bảng {table}: {total} dòng')
        if not total:
            continue
        print('   ' + ' | '.join(cols[:9]))
        for r in con.execute(f'select * from "{table}" order by id desc limit ?', (rows,)):
            tag = ''
            if table == 'litter_reports' and (round(r['latitude'], 5), round(r['longitude'], 5), r['address']) in samples:
                tag = '[MẪU] '
            print('   ' + tag + ' | '.join(cut(r[c], 28) for c in cols[:9]))
        if table == 'litter_reports':
            n = sum((round(r['latitude'], 5), round(r['longitude'], 5), r['address']) in samples
                    for r in con.execute('select latitude, longitude, address from litter_reports'))
            print(f'   -> {n}/{total} dòng là dữ liệu mẫu nạp sẵn, không phải phản ánh thật (trang Bản đồ ẩn mặc định).')


def show_queue(rows: int):
    print(f'\n== 2. Hàng đợi duyệt {QUEUE.relative_to(ROOT)}/ (ảnh gửi khi người dùng đồng ý)')
    records = sorted(QUEUE.glob('*/*.json'), key=lambda p: p.stat().st_mtime, reverse=True) if QUEUE.exists() else []
    feedback = [p for p in records if (json.loads(p.read_text(encoding='utf-8')).get('meta') or {}).get('feedback')]
    print(f'   {len(records)} bản ghi, {len(feedback)} có góp ý nhãn; mọi bản ghi never_test, ảnh đã xóa EXIF/GPS')
    for p in records[:rows]:
        r = json.loads(p.read_text(encoding='utf-8'))
        meta = r.get('meta') or {}
        fb = meta.get('feedback') or {}
        labels = ', '.join(f"{a['kind']}:{a.get('custom_label') or a.get('label') or ''}" for a in fb.get('annotations', []))
        flags = ' never_train' if r.get('never_train') else ''
        print(f"   {r['received_at'][11:16]} UTC | {p.parent.name}/{p.stem[:16]} | {meta.get('via') or '-'} | {meta.get('city') or '-'}"
              f" | {labels or '(chỉ ảnh)'} | {cut(fb.get('comment'), 40)}{flags}")


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--rows', type=int, default=10, help='số dòng mới nhất in ra cho mỗi bảng')
    args = parser.parse_args(argv)
    show_sqlite(args.rows)
    show_queue(args.rows)
    print('\n== 3. Không lưu (có chủ đích): phiên ghép đôi và kết quả phân tích chỉ nằm trong RAM (3 giờ),'
          '\n   lịch sử nằm trong trình duyệt từng máy, tọa độ GPS không bao giờ được lưu (chỉ tên thành phố).')
    return 0


if __name__ == '__main__':
    sys.exit(main())
