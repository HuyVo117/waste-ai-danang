"""Diagnosis 16/12 (plan section 11): smoke_v3_val mAP50 per source (WaRP / TACO) and per class, best vs last.pt.
Works on a COPY of the locked images in a scratch folder (nothing written next to the locked set); diagnosis only,
never for checkpoint selection. Numbers are ultralytics val (batch 8), a few thousandths off eval/run_eval.py.
  backend/.venv-linux/bin/python scripts/diag_smoke_per_source.py
"""
import json, shutil, sys
from pathlib import Path
from ultralytics import YOLO
S = Path('runs/diag/smoke_sub')
NAMES = ['bottle_jar','can','cup','carton','cap_lid','bag_film_wrapper','paper','cigarette','other_litter']
items = json.load(open('eval/locks/smoke_v3_val.lock'))['items']
groups = {'all': items, 'warp': [i for i in items if '/warp_' in i['image']], 'taco': [i for i in items if '/hftaco_' in i['image']]}
if not S.exists():
    for g, rows in groups.items():
        for sub in ('images', 'labels'): (S / g / sub / 'val').mkdir(parents=True)
        for i in rows:
            shutil.copy2(i['image'], S / g / 'images/val'); shutil.copy2(i['label'], S / g / 'labels/val')
        (S / f'{g}.yaml').write_text(f'path: {S/g}\ntrain: images/val\nval: images/val\nnames:\n' + ''.join(f'  {k}: {n}\n' for k, n in enumerate(NAMES)))
R = 'runs/waste_pilot/'
models = [('v1.0 best', R+'yolo26n_multisource30_v1/weights/best.pt', 640), ('v5a best', R+'yolo26n_v5a_960_e80/weights/best.pt', 960),
          ('v5a last', R+'yolo26n_v5a_960_e80/weights/last.pt', 960), ('v6 best', R+'yolo26n_v6_960/weights/best.pt', 960),
          ('v6 last', R+'yolo26n_v6_960/weights/last.pt', 960)]
out = {}
for label, w, sz in models:
    if not Path(w).exists(): print('missing', w); continue
    for g in groups:
        m = YOLO(w).val(data=str(S / f'{g}.yaml'), imgsz=sz, batch=8, workers=0, device=0, verbose=False, plots=False, project=str(S/'runs'), name='v', exist_ok=True)
        pc = {NAMES[c]: round(float(m.box.ap50[i]), 3) for i, c in enumerate(m.box.ap_class_index)}
        out[f'{label}|{g}'] = {'n': len(groups[g]), 'map50': round(float(m.box.map50), 3), 'per_class': pc}
        print(label, g, len(groups[g]), round(float(m.box.map50), 3), flush=True)
json.dump(out, open(S.parent / 'persource.json', 'w'), indent=1)
