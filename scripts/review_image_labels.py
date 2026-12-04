"""Quick human pass over an image-level candidate manifest before a test set is frozen.

Each image shows its source label; the reviewer marks it
  keep         label is right and the image is usable,
  ambiguous    exclude: the label is debatable (e.g. a phone that contains a battery),
  wrong_label  exclude: the source label is wrong,
  unusable     exclude: broken, duplicate-looking, not a photo, faces/IDs, ...
Every click is saved at once (with reviewer name and time) to the review file. Only images
from the manifest are served. LAN use needs an access code, like the Teacher review server.

Usage (repo root):
  backend/.venv-linux/bin/python scripts/review_image_labels.py \
      --manifest manifests/test_hazard_v1_candidates.json --review data/review/test_hazard_v1.json --port 8020
  # 3 people in parallel: add --host 0.0.0.0 (an access code is printed) and --part 1/3, 2/3, 3/3
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import io
import json
import os
import secrets
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DECISIONS = ('keep', 'ambiguous', 'wrong_label', 'unusable')
LABEL_VI = {'battery': 'Có pin', 'not_battery': 'Không có pin', 'medical': 'Rác y tế (khẩu trang)'}


def load_manifest(path: Path, part: str | None):
    rows = json.loads(path.read_text(encoding='utf-8'))
    rows = sorted(rows, key=lambda r: r['sha256'])
    if part:
        k, n = (int(x) for x in part.split('/'))
        if not 1 <= k <= n:
            raise SystemExit('--part phải dạng k/n với 1 <= k <= n')
        rows = rows[k - 1::n]
    return rows


def create_app(manifest: Path, review: Path, part: str | None = None, access_code: str | None = None):
    rows = load_manifest(manifest, part)
    by_sha = {r['sha256']: r for r in rows}
    lock = threading.Lock()
    app = FastAPI(title='Duyệt nhãn cấp ảnh')

    def read_review():
        if review.is_file():
            return json.loads(review.read_text(encoding='utf-8'))
        return {'manifest': str(manifest), 'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(), 'decisions': {}}

    @app.middleware('http')
    async def guard(request: Request, call_next):
        if access_code:
            given = request.query_params.get('access') or request.cookies.get('label_review_access') or ''
            if not hmac.compare_digest(given.encode(), access_code.encode()):
                return JSONResponse({'detail': 'Cần mã truy cập'}, 401)
        response = await call_next(request)
        if access_code and request.query_params.get('access'):
            response.set_cookie('label_review_access', access_code, httponly=True, samesite='strict')
        return response

    @app.get('/api/items')
    def items():
        data = read_review()
        if data['manifest_sha256'] != hashlib.sha256(manifest.read_bytes()).hexdigest():
            raise HTTPException(409, 'Manifest đã đổi sau khi bắt đầu duyệt; tạo file review mới')
        return [{'sha256': r['sha256'], 'label': r['label'], 'label_vi': LABEL_VI.get(r['label'], r['label']),
                 'label_source': r.get('label_source'), 'source': r['source'],
                 'decision': data['decisions'].get(r['sha256'])} for r in rows]

    @app.get('/api/image/{sha}')
    def image(sha: str, size: int = 360):
        row = by_sha.get(sha)
        if row is None:
            raise HTTPException(404)
        with Image.open(ROOT / row['image']) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
            for h in row.get('hint_boxes') or []:
                ImageDraw.Draw(im).rectangle(h['box'], outline=(255, 0, 0), width=max(2, im.width // 150))
            im.thumbnail((min(size, 1600), min(size, 1600)))
            out = io.BytesIO(); im.save(out, format='JPEG', quality=85)
        return Response(out.getvalue(), media_type='image/jpeg', headers={'Cache-Control': 'private, max-age=3600'})

    @app.post('/api/decide')
    async def decide(request: Request):
        body = await request.json()
        sha, decision, reviewer = body.get('sha256'), body.get('decision'), str(body.get('reviewer', '')).strip()[:60]
        if sha not in by_sha or decision not in DECISIONS:
            raise HTTPException(400, 'Ảnh hoặc quyết định không hợp lệ')
        if not reviewer:
            raise HTTPException(400, 'Nhập tên người duyệt trước')
        with lock:
            data = read_review()
            data['decisions'][sha] = {'decision': decision, 'reviewer': reviewer, 'note': str(body.get('note', ''))[:300],
                                      'at': datetime.now(timezone.utc).isoformat(timespec='seconds')}
            review.parent.mkdir(parents=True, exist_ok=True)
            tmp = review.with_suffix('.tmp')
            tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding='utf-8')
            os.replace(tmp, review)
        return {'ok': True, 'reviewed': sum(1 for r in rows if r['sha256'] in data['decisions'])}

    @app.get('/', response_class=HTMLResponse)
    def page():
        return PAGE

    return app


PAGE = r"""<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Duyệt nhãn ảnh</title>
<style>
:root{--bg:#f6f8f7;--card:#fff;--text:#0f1c17;--muted:#5b6b64;--border:#d6dfdb;--keep:#15803d;--warn:#b45309;--bad:#c81e1e}
@media (prefers-color-scheme:dark){:root{--bg:#0e1513;--card:#16201d;--text:#e8efec;--muted:#9db0a8;--border:#2c3a35;--keep:#4ade80;--warn:#fbbf24;--bad:#f87171}}
body{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,sans-serif}
header{position:sticky;top:0;background:var(--card);border-bottom:1px solid var(--border);padding:10px 16px;display:flex;flex-wrap:wrap;gap:10px;align-items:center;z-index:2}
input,select,button{font:inherit;padding:6px 10px;border-radius:8px;border:1px solid var(--border);background:var(--card);color:var(--text)}
main{padding:12px 16px;display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}
.card{background:var(--card);border:2px solid var(--border);border-radius:12px;overflow:hidden}
.card.keep{border-color:var(--keep)}.card.ambiguous,.card.unusable{border-color:var(--warn)}.card.wrong_label{border-color:var(--bad)}
.card img{width:100%;height:220px;object-fit:contain;background:#000;cursor:zoom-in}
.meta{padding:6px 10px;font-size:.9rem}.meta b{font-size:1rem}
.btns{display:grid;grid-template-columns:1fr 1fr;gap:6px;padding:0 10px 10px}
.btns button.on{outline:3px solid currentColor;font-weight:700}
.k{color:var(--keep)}.a,.u{color:var(--warn)}.w{color:var(--bad)}
dialog{max-width:95vw;max-height:95vh;padding:0;border:0;background:#000}dialog img{max-width:95vw;max-height:90vh;display:block}
.muted{color:var(--muted);font-size:.85rem}
</style>
<header><b>Duyệt nhãn ảnh</b>
<label>Tên người duyệt <input id="who" size="12"></label>
<label>Lọc <select id="filter"><option value="todo">Chưa duyệt</option><option value="all">Tất cả</option><option value="excluded">Đã loại</option></select></label>
<label>Nhãn <select id="lab"><option value="">Mọi nhãn</option><option>battery</option><option>not_battery</option><option>medical</option></select></label>
<span id="progress"></span>
<span class="muted">Giữ = nhãn đúng, dùng được · Nhập nhằng / Nhãn sai / Không dùng được = loại khỏi test. Bấm ảnh để phóng to.</span></header>
<main id="grid"></main><dialog id="zoom"><img id="zimg" alt=""></dialog>
<script>
const who=document.getElementById('who');who.value=localStorage.getItem('reviewer')||'';who.onchange=()=>localStorage.setItem('reviewer',who.value.trim());
let items=[];const B=[['keep','Giữ','k'],['ambiguous','Nhập nhằng','a'],['wrong_label','Nhãn sai','w'],['unusable','Không dùng được','u']];
async function load(){const r=await fetch('api/items');if(!r.ok){document.body.textContent=(await r.json()).detail;return}items=await r.json();render()}
function render(){const f=document.getElementById('filter').value,l=document.getElementById('lab').value,g=document.getElementById('grid');g.innerHTML='';
 const done=items.filter(i=>i.decision).length;document.getElementById('progress').textContent=`${done}/${items.length} đã duyệt`;
 for(const it of items){const d=it.decision?.decision;if(l&&it.label!==l)continue;if(f==='todo'&&d)continue;if(f==='excluded'&&(!d||d==='keep'))continue;
  const c=document.createElement('div');c.className='card '+(d||'');
  c.innerHTML=`<img loading="lazy" src="api/image/${it.sha256}" alt=""><div class="meta"><b>${it.label_vi}</b> <span class="muted">${it.label_source||''} · ${it.source}</span>${it.decision?`<div class="muted">${it.decision.reviewer}: ${d}</div>`:''}</div><div class="btns"></div>`;
  c.querySelector('img').onclick=()=>{document.getElementById('zimg').src=`api/image/${it.sha256}?size=1600`;document.getElementById('zoom').showModal()};
  for(const [v,t,cls] of B){const b=document.createElement('button');b.textContent=t;b.className=cls+(d===v?' on':'');b.onclick=()=>decide(it,v);c.querySelector('.btns').append(b)}
  g.append(c)}}
async function decide(it,v){if(!who.value.trim()){alert('Nhập tên người duyệt trước');who.focus();return}
 const r=await fetch('api/decide',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sha256:it.sha256,decision:v,reviewer:who.value.trim()})});
 if(!r.ok){alert((await r.json()).detail);return}it.decision={decision:v,reviewer:who.value.trim()};render()}
document.getElementById('zoom').onclick=e=>e.target.closest('dialog').close();
document.getElementById('filter').onchange=render;document.getElementById('lab').onchange=render;load();
</script></html>"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--review', type=Path, required=True, help='JSON file the decisions are written to')
    ap.add_argument('--part', help='k/n: only every n-th image starting at k (split work between reviewers)')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8020)
    ap.add_argument('--access-code')
    a = ap.parse_args(argv)
    code = a.access_code
    if a.host not in ('127.0.0.1', 'localhost') and not code:
        code = secrets.token_urlsafe(12)
    if code and len(code) < 12:
        raise SystemExit('--access-code cần ít nhất 12 ký tự')
    import uvicorn
    app = create_app(a.manifest.resolve(), a.review.resolve(), a.part, code)
    print(f'Mở: http://{"<IP-máy-này>" if code else a.host}:{a.port}/' + (f'?access={code}' if code else ''), flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level='warning')
    return 0


if __name__ == '__main__':
    sys.exit(main())
