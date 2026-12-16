# Used for ADR D16 (16/12/2026). Offline, CPU, backend settings; does not need a running server.
"""closeup_test_v1: match each GT box to a prediction (backend settings: conf 0.25, CPU, manifest imgsz, IoU>=0.5,
highest confidence first), then run the Decision Engine (Da Nang) on the matched prediction."""
import json, sys
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps
sys.path.insert(0, '.')
from ultralytics import YOLO
from backend.app import decision_engine as de
N = ['bottle_jar','can','cup','carton','cap_lid','bag_film_wrapper','paper','cigarette','other_litter']
items = json.load(open('eval/locks/closeup_test_v1.lock'))['items']
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)
def bin_of(cls, conf, box):
    d = de.decide(de.adapt_group(N[cls]), conf, box)
    if d.state == 'ACCEPT': return d.bin['id'], d.state
    if d.state == 'CONFIRM':
        g = de.engine()['groups'][d.group]; m = g['material'].get('default') or g['material']['alternatives'][0]
        return de.resolve(de.ResolveRequest(group=d.group, material=m, food_residue='no')).bin['id'], d.state
    return ('hazardous' if d.state == 'HAZARD' else 'REVIEW'), d.state
for label, w, sz in (('v1.0', 'runs/waste_pilot/yolo26n_multisource30_v1/weights/best.pt', 640), ('v4_960', 'runs/waste_pilot/yolo26n_v4_960/weights/best.pt', 960)):
    model = YOLO(w); c = Counter(); cls_pairs = Counter()
    for it in items:
        im = ImageOps.exif_transpose(Image.open(it['image'])).convert('RGB'); W, H = im.size
        r = model.predict(im, imgsz=sz, conf=0.25, device='cpu', verbose=False)[0]
        preds = sorted(zip(r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist()), key=lambda p: -p[2])
        gts = []
        for line in open(it['label']):
            if line.strip():
                k, x, y, bw, bh = line.split(); x, y, bw, bh = float(x)*W, float(y)*H, float(bw)*W, float(bh)*H
                gts.append((int(k), [x-bw/2, y-bh/2, x+bw/2, y+bh/2]))
        used = set()
        for gk, gb in gts:
            best = max(((iou(gb, p[0]), i) for i, p in enumerate(preds) if i not in used), default=(0, None))
            if best[0] < 0.5: c['bỏ sót (không box khớp)'] += 1; continue
            used.add(best[1]); box, pk, pc = preds[best[1]]
            b, st = bin_of(pk, pc, box); cls_pairs[(N[gk], N[pk])] += 1
            c['đúng thùng' if b == 'recyclable' else 'REVIEW (không chỉ thùng)' if b == 'REVIEW' else f'sai thùng ({b})'] += 1
    n = sum(c.values()); m = n - c['bỏ sót (không box khớp)']
    print(f'{label}: {n} vật GT, {m} có box khớp', dict(c))
    wrong = sum(v for k, v in c.items() if k.startswith('sai'))
    print(f'   tỉ lệ sai thùng trên box khớp: {wrong}/{m}; nhầm lớp trong box khớp:', {f'{a}->{b}': v for (a, b), v in cls_pairs.items() if a != b})
