"""Diagnosis 16/12 (plan section 11): how close each selection-val / smoke image is to the v5 train set.
warp gap = seconds to the nearest train photo from the same camera; plitter gap = frame-index distance in the same video.
  backend/.venv-linux/bin/python scripts/diag_selection_leak.py
"""
import json, re, sys
from datetime import datetime
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
ROOT = Path('.')
V5 = ROOT / 'data/processed/waste_multisource_v5'
man = json.loads((V5 / 'manifest.json').read_text())
train = [r for r in man if r['split'] == 'train' and not r.get('oversampled_copy')]
val = [r for r in man if r['split'] == 'val']
smoke = [{'image_file': i['image'], 'abs': True} for i in json.load(open('eval/locks/smoke_v3_val.lock'))['items']]

def name(r): return Path(r['image_file']).name
def warp_t(n):
    m = re.match(r'warp_(.*?)[_-]?(\d{1,2})-(\w{3})_(\d+)-(\d+)-(\d+)\.jpg', n)
    return None if not m else (m[1], datetime.strptime(f'2000 {m[2]}-{m[3]} {m[4]}:{m[5]}:{m[6]}', '%Y %d-%b %H:%M:%S').timestamp())
def plit(n):
    m = re.match(r'plitter_(.+)_(\d+)\.jpg', n); return None if not m else (m[1], int(m[2]))
def dh(p):
    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im).convert('L').resize((9, 8)); px = np.asarray(im, dtype=np.int16)
    return int(sum(int(b) << i for i, b in enumerate((px[:, :-1] > px[:, 1:]).flatten())))
train_d = np.array([dh(V5 / r['image_file']) for r in train], dtype=np.uint64)
warp_train = [warp_t(name(r)) for r in train if name(r).startswith('warp')]
plit_train = [plit(name(r)) for r in train if name(r).startswith('plitter')]

def report(label, rows, path):
    out = {}
    for r in rows:
        n = name(r); src = n.split('_')[0]
        d = int(np.bitwise_count(train_d ^ np.uint64(dh(path(r)))).min())
        near_t = None
        if src == 'warp' and (t := warp_t(n)):
            near_t = min((abs(t[1] - u[1]) for u in warp_train if u and u[0] == t[0]), default=None)
        if src == 'plitter' and (t := plit(n)):
            near_t = min((abs(t[1] - u[1]) for u in plit_train if u and u[0] == t[0]), default=None)
        o = out.setdefault(src, {'n': 0, 'dhash<=4': 0, 'dhash<=10': 0, 'gap': []})
        o['n'] += 1; o['dhash<=4'] += d <= 4; o['dhash<=10'] += d <= 10
        if near_t is not None: o['gap'].append(near_t)
    for src, o in out.items():
        g = sorted(o.pop('gap'))
        if g: o['nearest_train_gap_median'] = g[len(g)//2]; o['gap<=10'] = sum(x <= 10 for x in g); o['gap<=60'] = sum(x <= 60 for x in g)
        print(label, src, o)
report('select_val', val, lambda r: V5 / r['image_file'])
report('smoke', smoke, lambda r: ROOT / r['image_file'])
print('units: warp gap = seconds between photos; plitter gap = frame-index difference in the same video')
