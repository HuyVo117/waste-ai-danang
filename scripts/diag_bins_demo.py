# Used for ADR D16 (16/12/2026). Run while the main repo served v1.0 and a temporary git worktree (WT below)
# had the manifest/DEFAULT_RUN pointed at v4_960; after D16 the main repo serves v4_960 itself.
"""12 demo photos through /api/decision/analyze (city danang): which bin each object would end up in."""
import json, os, subprocess, sys, time
from pathlib import Path
import requests
MAIN = Path('/home/huy/Projects/ai-waste-classification'); WT = Path('/tmp/claude-1000/s/740959017693/scratchpad/wt_v4960')
sys.path.insert(0, str(MAIN)); sys.path.insert(0, str(MAIN / 'scripts'))
from demo_closeup_check import EXPECTED, PHOTOS
from backend.app import decision_engine as de
# Correct bin per photo (human): 10 foam tray = styrofoam -> residual -> other; 11 plastic ring = plastic -> recyclable.
TRUE_BIN = {k: 'recyclable' for k in EXPECTED}; TRUE_BIN['10'] = 'other'
def obj_bin(dec):
    if dec['state'] == 'ACCEPT': return dec['bin']['id']
    if dec['state'] == 'HAZARD': return 'hazardous'
    if dec['state'] == 'CONFIRM' and dec['group'] not in de.engine()['groups']: return 'REVIEW'   # open-vocab item: user picks
    if dec['state'] == 'CONFIRM':   # user answers truthfully: clean item, default (or first) material
        g = de.engine()['groups'][dec['group']]; mat = g['material'].get('default') or g['material']['alternatives'][0]
        return de.resolve(de.ResolveRequest(group=dec['group'], material=mat, food_residue='no')).bin['id']
    return 'REVIEW'
PY = str(MAIN / 'backend/.venv-linux/bin/python'); res = {}
for label, cwd, port in (('v1.0', MAIN, 8012), ('v4_960', WT, 8011)):
    env = {k: v for k, v in os.environ.items() if k != 'WASTE_ACCESS_CODE'}
    srv = subprocess.Popen([PY, '-m', 'uvicorn', 'backend.app.main:app', '--host', '127.0.0.1', '--port', str(port)], cwd=cwd, env=env,
                           stdout=subprocess.DEVNULL, stderr=open(f'/tmp/claude-1000/s/740959017693/scratchpad/srv{port}.log', 'w'))
    try:
        for _ in range(180):
            try: requests.get(f'http://127.0.0.1:{port}/api/yolo/capabilities', timeout=2); break
            except Exception: time.sleep(1)
        for ov in (False, True):
            rows = []
            for p in sorted(x for x in PHOTOS.glob('*.jpg') if x.name[:2] in EXPECTED):
                r = requests.post(f'http://127.0.0.1:{port}/api/decision/analyze', params={'city': 'danang', 'open_vocab': str(ov).lower()},
                                  files={'file': (p.name, p.read_bytes(), 'image/jpeg')}, timeout=300)
                r.raise_for_status(); d = r.json()
                objs = [(o['detection']['class_name'], round(o['detection']['confidence'], 2), o['decision']['state'], obj_bin(o['decision'])) for o in d['objects']]
                bins = {b for *_, b in objs if b != 'REVIEW'}; want = TRUE_BIN[p.name[:2]]
                verdict = 'sai thùng' if bins - {want} else 'đúng thùng' if want in bins else 'không chỉ thùng'
                rows.append({'photo': p.name, 'true_bin': want, 'verdict': verdict, 'objects': objs})
            res[f'{label}|open_vocab={ov}'] = rows
            c = {v: sum(r['verdict'] == v for r in rows) for v in ('đúng thùng', 'sai thùng', 'không chỉ thùng')}
            print(label, 'open_vocab', ov, c, flush=True)
            for r in rows:
                if r['verdict'] != 'đúng thùng': print('   ', r['photo'], r['verdict'], 'cần', r['true_bin'], r['objects'])
    finally:
        srv.terminate(); srv.wait()
json.dump(res, open('/tmp/claude-1000/s/740959017693/scratchpad/bin_demo.json', 'w'), ensure_ascii=False, indent=1)
