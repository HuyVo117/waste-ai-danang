"""data/train_pool: photos to label by hand on the web page #/label and later train on (detector classes).
Never put test-set photos here: the training script refuses any image hashed in an evaluation lock.

  backend/.venv-linux/bin/python scripts/train_pool.py [--set train_pool_2] init
  backend/.venv-linux/bin/python scripts/train_pool.py prepare --src <photos> --session "12/12 Hai Chau"
  backend/.venv-linux/bin/python scripts/train_pool.py import-external --src <images> --license MIT \
      --source-url https://www.kaggle.com/datasets/... --session "GD cardboard"

import-external: images of an outside dataset (train only, relabelled by hand; its own labels are not read).
Near-duplicates (dHash, 4 rotations, Hamming <= 4) of any locked evaluation image or of the demo photos are skipped.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'eval'))
sys.path.insert(0, str(ROOT / 'scripts'))
import handlabel as hl  # noqa: E402
from build_waste_multisource_v5 import NAMES, Known, rotations  # noqa: E402

DATA = ROOT / 'data/train_pool'
README = 'Ảnh để gắn nhãn tay trên trang #/label rồi dùng để train detector. Không chứa ảnh của tập test.\n'
DEMO_DIRS = ('data/demo_extra_buoichieu', 'data/demo_photos')
UNKNOWN_LICENSE = {'', 'unknown', 'none', 'n/a', '?'}
# ADR D18: the 9 detector groups + 2 taxonomy-v2 groups, appended so ids 0-8 and existing labels stay valid.
CLASSES = (*NAMES, 'styrofoam', 'medical')


def spec(data: Path = DATA) -> hl.SetSpec:
    return hl.SetSpec('train_pool', data, CLASSES, ('train',), README, external_split='train')


def protected(root: Path = ROOT) -> Known:
    """dHash of every locked evaluation image and every demo photo: none of them may enter the train pool."""
    known = Known()
    paths = [root / i['image'] for lock in sorted((root / 'eval/locks').glob('*.lock'))
             for i in json.loads(lock.read_text()).get('items', [])]
    paths += [p for d in DEMO_DIRS for p in (root / d).glob('*') if p.suffix.lower() in hl.IMG_EXT]
    for p in paths:
        if p.is_file():
            with Image.open(p) as im:
                known.add(ImageOps.exif_transpose(im))
    return known


def import_external(src: Path, license: str, source_url: str, session: str, data: Path = DATA,
                    known: Known | None = None) -> dict:
    if (license or '').strip().lower() in UNKNOWN_LICENSE:
        raise SystemExit('Thiếu --license rõ ràng (ví dụ "MIT", "CC BY 4.0"); không nhập ảnh không rõ giấy phép')
    url = urlparse((source_url or '').strip())
    if url.scheme not in ('http', 'https') or not url.netloc:
        raise SystemExit('Thiếu --source-url (link http/https tới trang dataset)')
    known = protected() if known is None else known
    skipped = 0
    with tempfile.TemporaryDirectory() as tmp:
        for p in sorted(q for q in Path(src).rglob('*') if q.suffix.lower() in hl.IMG_EXT):
            try:
                with Image.open(p) as im:
                    near = known.near(rotations(ImageOps.exif_transpose(im)))
            except Exception:   # noqa: BLE001  (ingest reports unreadable files)
                near = False
            if near:
                skipped += 1
                continue
            (Path(tmp) / p.name).symlink_to(p.resolve())
        result = hl.ingest(spec(data), Path(tmp), 'train', hl.clean_session(session), 'external',
                           {'license': license.strip(), 'source_url': url.geturl()})
    print(f'Bỏ {skipped} ảnh gần trùng với tập test đã khóa hoặc ảnh demo')
    return result | {'near_protected': skipped}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    parser.add_argument('--set', default='train_pool', help='data/<set>; one set per labeller, all named train_pool*')
    sub.add_parser('init')
    pr = sub.add_parser('prepare')
    pr.add_argument('--src', type=Path, required=True)
    pr.add_argument('--session', required=True)
    ex = sub.add_parser('import-external')
    ex.add_argument('--src', type=Path, required=True)
    ex.add_argument('--license', required=True)
    ex.add_argument('--source-url', required=True)
    ex.add_argument('--session', required=True)
    args = parser.parse_args(argv)
    if not args.set.startswith('train_pool') or not args.set.replace('_', '').isalnum():
        raise SystemExit('--set phải có dạng train_pool, train_pool_2, ...')
    data = ROOT / 'data' / args.set
    if args.cmd == 'init':
        return hl.init(spec(data))
    if args.cmd == 'import-external':
        import_external(args.src, args.license, args.source_url, args.session, data)
        return 0
    hl.ingest(spec(data), args.src, 'train', hl.clean_session(args.session), 'own')
    return 0


if __name__ == '__main__':
    sys.exit(main())
