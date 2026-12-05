"""Phone -> big screen pairing for the demo (plan v2 section 9).

A display (laptop / projector) opens a session and shows a QR code; the phone opens that
link, takes a photo, and the result appears on both screens. Sessions, results and the
downscaled photos live in memory only, expire after SESSION_TTL_S and are never written to
disk (photos are stored only through the explicit consent route /api/decision/contribute).
"""
import io
import secrets
import socket
import threading
import time
from collections import deque
from urllib.parse import urlparse

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageOps

from . import decision_engine as de
from .decision_routes import analyze_bytes, read_upload
from .lan_access import access_code

router = APIRouter(prefix='/api/pair', tags=['Phone pairing (demo)'])

SESSION_TTL_S = 3 * 3600
MAX_SESSIONS = 50
KEEP_RESULTS = 5
DISPLAY_MAX_SIDE = 1280
_LOCK = threading.Lock()
_SESSIONS: dict[str, dict] = {}


def _now():
    return time.time()


def _prune():
    cutoff = _now() - SESSION_TTL_S
    for sid in [s for s, v in _SESSIONS.items() if v['last'] < cutoff]:
        del _SESSIONS[sid]
    while len(_SESSIONS) > MAX_SESSIONS:
        del _SESSIONS[min(_SESSIONS, key=lambda s: _SESSIONS[s]['last'])]


def _session(sid: str) -> dict:
    with _LOCK:
        _prune()
        session = _SESSIONS.get(sid)
        if session is None:
            raise HTTPException(404, 'Phiên ghép đôi không tồn tại hoặc đã hết hạn; mở lại màn hình hiển thị.')
        session['last'] = _now()
        return session


def lan_addresses() -> list[str]:
    """Best-effort IPv4 addresses other devices on the LAN/hotspot can reach (no packet is sent)."""
    found = []
    for probe in ('10.255.255.255', '192.168.255.255', '172.31.255.255'):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((probe, 1))
                ip = s.getsockname()[0]
            if not ip.startswith('127.') and ip not in found:
                found.append(ip)
        except OSError:
            continue
    return found


def _display_jpeg(contents: bytes) -> tuple[bytes, int, int]:
    with Image.open(io.BytesIO(contents)) as raw:
        image = ImageOps.exif_transpose(raw).convert('RGB')
    scale = min(1.0, DISPLAY_MAX_SIDE / max(image.size))
    width, height = image.size
    if scale < 1:
        image = image.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    image.save(out, format='JPEG', quality=85)
    return out.getvalue(), width, height


@router.post('/sessions')
def create_session(city: str = Query('danang', max_length=30)):
    from .decision_routes import check_city
    check_city(city)
    sid = secrets.token_urlsafe(9)
    with _LOCK:
        _prune()
        _SESSIONS[sid] = {'created': _now(), 'last': _now(), 'seq': 0, 'results': deque(maxlen=KEEP_RESULTS), 'city': city}
    return {'session_id': sid, 'expires_in_s': SESSION_TTL_S, 'access_code': access_code(),
            'lan_addresses': lan_addresses(), 'city': city}


def _public(entry, sid):
    return {'seq': entry['seq'], 'version': entry['version'], 'received_at': entry['received_at'],
            'source': entry['source'], 'result': entry['result'],
            'image_url': f"/api/pair/sessions/{sid}/results/{entry['seq']}/image.jpg"}


@router.get('/sessions/{sid}')
def session_state(sid: str):
    session = _session(sid)
    latest = session['results'][-1] if session['results'] else None
    return {'session_id': sid, 'seq': session['seq'], 'city': session.get('city', 'danang'),
            'latest': _public(latest, sid) if latest else None}


def _store(sid: str, result: dict, contents: bytes, source: str):
    image, width, height = _display_jpeg(contents)
    with _LOCK:
        session = _SESSIONS.get(sid)
        if session is None:
            raise HTTPException(404, 'Phiên ghép đôi đã hết hạn trong lúc xử lý.')
        session['seq'] += 1
        entry = {'seq': session['seq'], 'version': 1, 'received_at': _now(), 'result': result, 'image': image,
                 'source': source if source in ('phone', 'display', 'demo') else 'phone', 'size': (width, height)}
        session['results'].append(entry)
        session['last'] = _now()
        return _public(entry, sid)


@router.post('/sessions/{sid}/analyze')
def analyze_into_session(sid: str, file: UploadFile = File(...), source: str = Query('phone', max_length=20),
                         open_vocab: bool = Query(True)):
    session = _session(sid)
    try:
        contents = read_upload(file)
        result = analyze_bytes(contents, file.filename, session.get('city', 'danang'), open_vocab)
    finally:
        file.file.close()
    return _store(sid, result, contents, source)


@router.post('/sessions/{sid}/demo/{demo_id}')
def demo_into_session(sid: str, demo_id: str, open_vocab: bool = Query(True)):
    """Show a demo_set image on the big screen (live model, or replay if it fails / is forced)."""
    from .demo_routes import analyze_demo
    session = _session(sid)
    result, image = analyze_demo(demo_id, session.get('city', 'danang'), open_vocab)
    return _store(sid, result, image, 'demo')


def _entry(session, seq):
    entry = next((e for e in session['results'] if e['seq'] == seq), None)
    if entry is None:
        raise HTTPException(404, 'Kết quả này đã bị thay bằng ảnh mới hơn.')
    return entry


@router.get('/sessions/{sid}/results/{seq}/image.jpg')
def result_image(sid: str, seq: int):
    entry = _entry(_session(sid), seq)
    return Response(entry['image'], media_type='image/jpeg', headers={'Cache-Control': 'no-store'})


@router.post('/sessions/{sid}/results/{seq}/objects/{index}/resolve')
def resolve_in_session(sid: str, seq: int, index: int, request: de.ResolveRequest):
    """A CONFIRM answer given on either screen; the decision is recomputed here, never trusted from the client."""
    session = _session(sid)
    with _LOCK:
        entry = _entry(session, seq)
        objects = entry['result']['objects']
        if not 0 <= index < len(objects):
            raise HTTPException(404, 'Không có vật thể này.')
        current = objects[index]['decision']
        if not current.get('questions') or current['group'] != request.group:
            raise HTTPException(409, 'Vật thể này không chờ câu trả lời hoặc sai nhóm.')
        request = request.model_copy(update={'city': session.get('city', 'danang')})
        try:
            decision = de.resolve(request).model_dump()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        objects[index] = {**objects[index], 'decision': decision, 'answers': request.model_dump()}
        entry['result']['state_counts'] = de.summarize([de.Decision.model_validate(o['decision']) for o in objects])
        entry['version'] += 1
        return _public(entry, sid)


@router.get('/qr.svg')
def qr_svg(data: str = Query(..., max_length=400)):
    parsed = urlparse(data)
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        raise HTTPException(400, 'Chỉ tạo QR cho địa chỉ http(s).')
    import segno
    out = io.BytesIO()
    segno.make(data, error='m').save(out, kind='svg', scale=8, border=2, dark='#0f172a', light='#ffffff')
    return Response(out.getvalue(), media_type='image/svg+xml', headers={'Cache-Control': 'no-store'})


@router.get('/lan')
def lan():
    return {'lan_addresses': lan_addresses()}
