"""Download only the pLitterStreet images we use, straight out of the 13.7 GB Zenodo zip, via HTTP range requests.

Zenodo serves this file at ~0.3-0.7 MB/s, so the whole zip takes ~13 h; the images that survive the strict
label mapping (scripts/map_external_labels.py --out, non-empty labels only) are ~1.2 GB. Each member is
fetched as one byte range, decompressed if needed and CRC-checked against the zip directory.

  backend/.venv-linux/bin/python scripts/fetch_plitterstreet_images.py --labels <map out>/train <map out>/val ...
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import http.client
import io
import struct
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://zenodo.org/records/8288500/files/images.zip?download=1'
SIZE = 13728630001
OUT = ROOT / 'data/raw/plitterstreet/images'


def get(start: int, end: int) -> bytes:
    for attempt in range(5):
        try:
            req = urllib.request.Request(URL, headers={'Range': f'bytes={start}-{end}'})
            data = urllib.request.urlopen(req, timeout=120).read()
            if len(data) == end - start + 1:
                return data
        except (OSError, http.client.HTTPException):  # Zenodo drops connections now and then
            pass
        time.sleep(2 * (attempt + 1))
    raise OSError(f'range {start}-{end} failed')


class RangeFile(io.RawIOBase):
    """Just enough of a file for zipfile to read the central directory remotely."""
    pos = 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: SIZE + off}[whence]
        return self.pos

    def readinto(self, b):
        if not len(b) or self.pos >= SIZE:
            return 0
        data = get(self.pos, min(self.pos + len(b), SIZE) - 1)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch(info: zipfile.ZipInfo) -> int:
    target = OUT / Path(info.filename).name
    if target.is_file() and zlib.crc32(target.read_bytes()) == info.CRC:
        return 0
    blob = get(info.header_offset, min(SIZE - 1, info.header_offset + 30 + len(info.filename.encode()) + 1024 + info.compress_size))
    name_len, extra_len = struct.unpack('<HH', blob[26:30])
    data = blob[30 + name_len + extra_len:][:info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f'{info.filename}: compression {info.compress_type}')
    if zlib.crc32(data) != info.CRC:
        raise ValueError(f'{info.filename}: CRC mismatch')
    tmp = target.with_suffix('.part')
    tmp.write_bytes(data)
    tmp.replace(target)
    return len(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--labels', type=Path, nargs='+', required=True, help='map_external_labels --out folders')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    need = {p.stem for d in args.labels for p in (d / 'labels').rglob('*.txt') if p.stat().st_size > 0}
    infos = [i for i in zipfile.ZipFile(io.BufferedReader(RangeFile(), 4 << 20)).infolist()
             if not i.is_dir() and Path(i.filename).stem in need]
    missing = need - {Path(i.filename).stem for i in infos}
    if missing:
        raise SystemExit(f'{len(missing)} images not in the zip, e.g. {sorted(missing)[:3]}')
    OUT.mkdir(parents=True, exist_ok=True)
    done, total, start = 0, 0, time.time()
    with cf.ThreadPoolExecutor(args.workers) as pool:
        for n in pool.map(fetch, infos):
            done += 1
            total += n
            if done % 50 == 0 or done == len(infos):
                print(f'{done}/{len(infos)} images, {total / 1e6:.0f} MB, {total / 1e3 / (time.time() - start):.0f} KB/s', flush=True)


if __name__ == '__main__':
    main()
