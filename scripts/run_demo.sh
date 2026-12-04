#!/usr/bin/env bash
# One-command demo server for the defense: builds the web app if needed, then serves app + API on
# one port, reachable from phones on the same Wi-Fi / laptop hotspot. No Internet required.
#
#   scripts/run_demo.sh            # port 8000, random access code
#   PORT=8080 scripts/run_demo.sh
#   WASTE_ACCESS_CODE=<>=12 chars> scripts/run_demo.sh   # fixed code
#
# Open on the laptop:  http://localhost:$PORT/#/display   (shows the QR code for phones)
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${PORT:-8000}"
PY=backend/.venv-linux/bin/python
export PATH="$HOME/.local/node/bin:$PATH"

[ -x "$PY" ] || { echo "Thiếu $PY (xem docs/LOCAL_SETUP.md)"; exit 1; }

# Rebuild the frontend when any source file is newer than the last build.
if [ ! -f frontend/dist/index.html ] || [ -n "$(find frontend/src frontend/public frontend/index.html -newer frontend/dist/index.html -print -quit)" ]; then
  echo "Đang build giao diện…"
  npm --prefix frontend run build >/dev/null
fi

if [ -z "${WASTE_ACCESS_CODE:-}" ]; then
  WASTE_ACCESS_CODE="$("$PY" -c 'import secrets; print(secrets.token_urlsafe(12))')"
fi
if [ "${#WASTE_ACCESS_CODE}" -lt 12 ]; then echo "WASTE_ACCESS_CODE cần ít nhất 12 ký tự"; exit 1; fi
export WASTE_ACCESS_CODE

IPS="$("$PY" -c 'from backend.app.pairing import lan_addresses; print(" ".join(lan_addresses()))')"
echo
echo "  Máy này (màn hình lớn):  http://localhost:${PORT}/#/display"
for ip in $IPS; do
  echo "  Điện thoại / máy khác:   http://${ip}:${PORT}/?access=${WASTE_ACCESS_CODE}"
done
[ -n "$IPS" ] || echo "  (Chưa thấy địa chỉ LAN: bật Wi-Fi hoặc hotspot để điện thoại kết nối được.)"
echo "  Mã truy cập: ${WASTE_ACCESS_CODE}   — chỉ đưa cho người dùng demo."
echo

exec "$PY" -m uvicorn backend.app.main:app --host 0.0.0.0 --port "$PORT"
