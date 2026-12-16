import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import train_pool  # noqa: E402
from build_waste_multisource_v5 import Known  # noqa: E402


def make(path: Path, seed: int):
    import random
    rng = random.Random(seed)
    im = Image.new('RGB', (64, 48))
    im.putdata([(rng.randrange(256),) * 3 for _ in range(64 * 48)])
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return im


def test_import_external_skips_protected_and_records_license(tmp_path):
    data = tmp_path / 'train_pool'
    train_pool.hl.init(train_pool.spec(data))
    src = tmp_path / 'src'
    locked = make(src / 'locked_copy.png', 1)
    make(src / 'new.png', 2)
    known = Known(); known.add(locked)
    result = train_pool.import_external(src, 'MIT', 'https://example.org/ds', 'GD test', data, known)
    assert result['added'] == 1 and result['near_protected'] == 1
    rows = train_pool.hl.load_manifest(data)
    assert [(r['origin'], r['license'], r['source_name']) for r in rows] == [('external', 'MIT', 'new.png')]


@pytest.mark.parametrize('license, url', [('unknown', 'https://x.org'), ('MIT', 'not-a-url')])
def test_import_external_requires_license_and_url(tmp_path, license, url):
    with pytest.raises(SystemExit):
        train_pool.import_external(tmp_path, license, url, 's', tmp_path, Known())
