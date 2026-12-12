"""data/train_pool: photos to label by hand on the web page #/label and later train on (detector classes).
Never put test-set photos here: the training script refuses any image hashed in an evaluation lock.

  backend/.venv-linux/bin/python scripts/train_pool.py init
  backend/.venv-linux/bin/python scripts/train_pool.py prepare --src <photos> --session "12/12 Hai Chau"
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'eval'))
import handlabel as hl  # noqa: E402
from vn_selfshot import detector_classes  # noqa: E402

DATA = ROOT / 'data/train_pool'
README = 'Ảnh để gắn nhãn tay trên trang #/label rồi dùng để train detector. Không chứa ảnh của tập test.\n'


def spec(data: Path = DATA) -> hl.SetSpec:
    return hl.SetSpec('train_pool', data, detector_classes(), ('train',), README)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    sub.add_parser('init')
    pr = sub.add_parser('prepare')
    pr.add_argument('--src', type=Path, required=True)
    pr.add_argument('--session', required=True)
    args = parser.parse_args(argv)
    if args.cmd == 'init':
        return hl.init(spec())
    hl.ingest(spec(), args.src, 'train', hl.clean_session(args.session), 'own')
    return 0


if __name__ == '__main__':
    sys.exit(main())
