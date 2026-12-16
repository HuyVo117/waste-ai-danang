"""Bin-level outcome on a locked set (ADR D16/D17): match each GT box to a prediction with the backend settings
(conf 0.25, CPU, manifest imgsz, IoU >= 0.5, highest confidence first), then run the Decision Engine (Da Nang rules)
on the matched prediction. Clean-item answers are assumed for CONFIRM. GT other_litter has no single right bin and is
counted apart. Unmatched predictions that still get a bin are counted as false alarms.
  backend/.venv-linux/bin/python scripts/diag_bins_lockset.py eval/locks/plitter_test_v1.lock
"""
import json, os, sys
from collections import Counter
from PIL import Image, ImageOps
sys.path.insert(0, '.')
from ultralytics import YOLO
from backend.app import decision_engine as de
N = ['bottle_jar', 'can', 'cup', 'carton', 'cap_lid', 'bag_film_wrapper', 'paper', 'cigarette', 'other_litter']
MODELS = (('v1.0', 'runs/waste_pilot/yolo26n_multisource30_v1/weights/best.pt', 640),
          ('v4_960', 'runs/waste_pilot/yolo26n_v4_960/weights/best.pt', 960),
          ('v7a', 'runs/waste_pilot/yolo26n_v7a_960/weights/best.pt', 960),
          ('v7b', 'runs/waste_pilot/yolo26n_v7b_960/weights/best.pt', 960),
          ('v7c', 'runs/waste_pilot/yolo26n_v7c_960/weights/best.pt', 960))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def bin_of(group, conf=0.99, box=None):
    d = de.decide(group, conf, box)
    if d.state == 'ACCEPT': return d.bin['id']
    if d.state == 'HAZARD': return 'hazardous'
    if d.state == 'CONFIRM':
        g = de.engine()['groups'][d.group]; m = g['material'].get('default') or g['material']['alternatives'][0]
        return de.resolve(de.ResolveRequest(group=d.group, material=m, food_residue='no')).bin['id']
    return 'REVIEW'


def group(name):
    """v1 adapter; the 2 classes added in ADR D18 are taxonomy-v2 groups already."""
    return de.adapt_group(name) or (name if name in de.engine()['groups'] else None)


def main(lock, only=None):
    items = json.load(open(lock))['items']
    true_bin = {k: (None if N[k] == 'other_litter' else bin_of(de.adapt_group(N[k]))) for k in range(len(N))}
    for label, w, sz in MODELS:
        if only and label not in only: continue
        model = YOLO(w); c = Counter(); names = model.names
        for it in items:
            im = ImageOps.exif_transpose(Image.open(it['image'])).convert('RGB'); W, H = im.size
            r = model.predict(im, imgsz=sz, conf=0.25, device='cpu', verbose=False)[0]
            preds = sorted(zip(r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist()), key=lambda p: -p[2])
            used = set()
            for line in open(it['label']):
                if not line.strip(): continue
                k, x, y, bw, bh = line.split(); k = int(k)
                x, y, bw, bh = float(x) * W, float(y) * H, float(bw) * W, float(bh) * H
                gb = [x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2]
                best = max(((iou(gb, p[0]), i) for i, p in enumerate(preds) if i not in used), default=(0, None))
                tag = 'GT other_litter: ' if true_bin[k] is None else ''
                if best[0] < 0.5: c[tag + 'bỏ sót'] += 1; continue
                used.add(best[1]); box, pk, pc = preds[best[1]]
                b = bin_of(group(names[pk]), pc, box)
                if tag: c[tag + ('REVIEW' if b == 'REVIEW' else 'ra thùng ' + b)] += 1
                else: c['đúng thùng' if b == true_bin[k] else 'REVIEW' if b == 'REVIEW' else 'sai thùng'] += 1
            for i, (box, pk, pc) in enumerate(preds):
                if i not in used and bin_of(group(names[pk]), pc, box) != 'REVIEW':
                    c['báo nhầm (box không khớp GT) vẫn ra thùng'] += 1
        n = sum(v for k, v in c.items() if not k.startswith(('GT other', 'báo nhầm')))
        print(f'{lock.split("/")[-1]} {label}: {n} vật có thùng đúng xác định ->', dict(sorted(c.items())), flush=True)


if __name__ == '__main__':
    only = os.environ.get('MODELS', '').split(',') if os.environ.get('MODELS') else None
    for lock in sys.argv[1:]:
        main(lock, only)
