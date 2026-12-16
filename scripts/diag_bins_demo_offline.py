"""Offline version of diag_bins_demo: model.predict (CPU, conf .25) -> Decision Engine bin per object, Da Nang default rules."""
import sys
sys.path[:0] = ['.', 'scripts']
from PIL import Image, ImageOps
from ultralytics import YOLO
from demo_closeup_check import EXPECTED, PHOTOS
from diag_bins_lockset import bin_of, group
TRUE_BIN = {k: 'recyclable' for k in EXPECTED}; TRUE_BIN['10'] = 'other'
# usage: diag_bins_demo_offline.py [label=weights:imgsz ...]  (default: v1.0)
MODELS = [('v1.0', 'runs/waste_pilot/yolo26n_multisource30_v1/weights/best.pt', 640)] + \
    [(a.split('=')[0], a.split('=')[1].rsplit(':', 1)[0], int(a.rsplit(':', 1)[1])) for a in sys.argv[1:]]
for label, w, sz in MODELS:
    m = YOLO(w); c = {'đúng thùng': 0, 'sai thùng': 0, 'không chỉ thùng': 0}; rows = []
    for p in sorted(q for q in PHOTOS.glob('*.jpg') if q.name[:2] in EXPECTED):
        im = ImageOps.exif_transpose(Image.open(p)).convert('RGB')
        r = m.predict(im, imgsz=sz, conf=0.25, device='cpu', verbose=False)[0]
        objs = [(m.names[int(k)], round(cf, 2), bin_of(group(m.names[int(k)]), cf, b)) for b, k, cf in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
        bins = {b for *_, b in objs if b != 'REVIEW'}; want = TRUE_BIN[p.name[:2]]
        v = 'sai thùng' if bins - {want} else 'đúng thùng' if want in bins else 'không chỉ thùng'
        c[v] += 1
        if v != 'đúng thùng': rows.append((p.name, v, objs))
    print(label, c)
    for r in rows: print('   ', *r)
