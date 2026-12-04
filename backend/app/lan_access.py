"""Optional LAN access code for the demo server (scripts/run_demo.sh sets WASTE_ACCESS_CODE).

When the variable is set, a non-loopback client must present the code once as `?access=<code>`
(the QR link carries it); the server then sets an httponly cookie. Loopback clients (the laptop
itself) are exempt. Without the variable nothing changes (local development, tests).
"""
import hmac
import os

from starlette.responses import HTMLResponse, JSONResponse

ENV = 'WASTE_ACCESS_CODE'
COOKIE = 'waste_access'
LOOPBACK = {'127.0.0.1', '::1', 'localhost', 'testclient'}


def access_code():
    code = os.getenv(ENV, '')
    return code if len(code) >= 12 else None


class AccessCodeMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        code = access_code()
        if scope['type'] != 'http' or code is None or (scope.get('client') or ('',))[0] in LOOPBACK:
            return await self.app(scope, receive, send)
        from starlette.requests import Request
        request = Request(scope)
        given = request.query_params.get('access') or request.cookies.get(COOKIE) or ''
        if not hmac.compare_digest(given.encode(), code.encode()):
            if request.url.path.startswith('/api/'):
                response = JSONResponse({'detail': 'Cần mã truy cập: mở đúng link hoặc quét mã QR trên màn hình demo.'}, 401)
            else:
                response = HTMLResponse('<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
                                        '<title>Cần mã truy cập</title><body style="font-family:sans-serif;padding:24px">'
                                        '<h1>Cần mã truy cập</h1><p>Quét mã QR trên màn hình demo hoặc mở đúng link được gửi.</p>', 401)
            return await response(scope, receive, send)
        if request.query_params.get('access'):
            async def send_with_cookie(message):
                if message['type'] == 'http.response.start':
                    headers = list(message.get('headers', []))
                    headers.append((b'set-cookie', f'{COOKIE}={code}; Path=/; HttpOnly; SameSite=Lax; Max-Age=43200'.encode()))
                    message = {**message, 'headers': headers}
                await send(message)
            return await self.app(scope, receive, send_with_cookie)
        return await self.app(scope, receive, send)
