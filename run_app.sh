#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

# Neu chay bang cach click tu file manager (khong co terminal), tu dong mo trong terminal
if [ ! -t 0 ] && [ ! -t 1 ] && { [ -n "${DISPLAY:-}" ] || [ -n "${WAYLAND_DISPLAY:-}" ]; }; then
    for term in konsole kitty alacritty foot wezterm gnome-terminal xfce4-terminal xterm; do
        if command -v "$term" >/dev/null 2>&1; then
            case "$term" in
                gnome-terminal) exec "$term" -- bash -c "'$SCRIPT_DIR/run_app.sh'; exec bash" ;;
                xfce4-terminal) exec "$term" -e "bash -c \"'$SCRIPT_DIR/run_app.sh'; exec bash\"" ;;
                *) exec "$term" -e bash -c "'$SCRIPT_DIR/run_app.sh'; echo; read -rp 'Nhan Enter de dong...' _" ;;
            esac
        fi
    done
fi

pause_and_exit() {
    local code="${1:-1}"
    echo
    read -rp "Nhan Enter de thoat..." _ || true
    exit "$code"
}

echo "=============================================================================="
echo "   HE THONG NHAN DIEN RAC THAI VA GOI Y TAI CHE THONG MINH - AI WASTE"
echo "   MobileNetV3-Large + FastAPI Backend + React / Vite Web and Mobile"
echo "=============================================================================="
echo

# 1. Tim hoac tu dong tao moi truong Python Backend
PYTHON_EXE=""
if [ -x "$SCRIPT_DIR/backend/.venv/bin/python" ]; then
    PYTHON_EXE="$SCRIPT_DIR/backend/.venv/bin/python"
elif [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    PYTHON_EXE="$SCRIPT_DIR/.venv/bin/python"
fi

if [ -z "$PYTHON_EXE" ]; then
    echo "[THONG BAO] Chua tim thay moi truong ao Python (.venv). Dang tu dong khoi tao..."
    SYS_PY=""
    if command -v python3 >/dev/null 2>&1; then
        SYS_PY="python3"
    elif command -v python >/dev/null 2>&1; then
        SYS_PY="python"
    fi

    if [ -z "$SYS_PY" ]; then
        echo "[LOI] Khong tim thay Python tren may! Hay cai dat: sudo pacman -S python"
        pause_and_exit 1
    fi

    echo "[THONG BAO] Dang tao moi truong ao tai backend/.venv bang $SYS_PY..."
    if ! "$SYS_PY" -m venv "$SCRIPT_DIR/backend/.venv"; then
        echo "[LOI] Khong the tao moi truong ao tai backend/.venv!"
        pause_and_exit 1
    fi
    PYTHON_EXE="$SCRIPT_DIR/backend/.venv/bin/python"
fi

# Kiem tra thu vien Backend, tu dong cai dat neu thieu
if ! "$PYTHON_EXE" -c "import fastapi, uvicorn, torch" >/dev/null 2>&1; then
    echo "[THONG BAO] Dang cai dat thu vien Backend tu backend/requirements.txt..."
    "$PYTHON_EXE" -m pip install --upgrade pip || true
    if ! "$PYTHON_EXE" -m pip install -r "$SCRIPT_DIR/backend/requirements.txt"; then
        echo "[LOI] Cai dat thu vien Backend that bai! Vui long kiem tra ket noi mang hoac Python."
        pause_and_exit 1
    fi
fi

# 2. Kiem tra Node.js va ma nguon Frontend
if [ ! -f "$SCRIPT_DIR/frontend/package.json" ]; then
    echo "[LOI] Khong tim thay thu muc frontend hoac package.json!"
    pause_and_exit 1
fi

if ! command -v npm >/dev/null 2>&1; then
    echo "[LOI] Khong tim thay Node.js / npm tren may! Hay cai dat: sudo pacman -S nodejs npm"
    pause_and_exit 1
fi

if [ ! -d "$SCRIPT_DIR/frontend/node_modules" ]; then
    echo "[THONG BAO] Dang cai dat thu vien Frontend qua npm install..."
    if ! (cd "$SCRIPT_DIR/frontend" && npm install); then
        echo "[LOI] Cai dat thu vien Frontend that bai!"
        pause_and_exit 1
    fi
fi

if [ ! -f "$SCRIPT_DIR/checkpoints/mobilenetv3_best.pth" ]; then
    echo "[CANH BAO] Chua tim thay file trong so checkpoints/mobilenetv3_best.pth."
    echo "            He thong van khoi dong nhung chuc nang nhan dien AI se bao chua nap model."
    echo
fi

# 3. Tu dong tim dia chi IP LAN / Wi-Fi an toan
LOCAL_IP="127.0.0.1"
if command -v ip >/dev/null 2>&1; then
    DETECTED_IP="$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src") {print $(i+1); exit}}')"
    if [ -n "${DETECTED_IP:-}" ]; then
        LOCAL_IP="$DETECTED_IP"
    fi
elif command -v hostname >/dev/null 2>&1; then
    DETECTED_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
    if [ -n "${DETECTED_IP:-}" ]; then
        LOCAL_IP="$DETECTED_IP"
    fi
fi

BACKEND_PID=""
FRONTEND_PID=""

cleanup() {
    echo
    echo "[THONG BAO] Dang dung Backend va Frontend..."
    if [ -n "${FRONTEND_PID:-}" ] && kill -0 "$FRONTEND_PID" 2>/dev/null; then
        kill "$FRONTEND_PID" 2>/dev/null || true
    fi
    if [ -n "${BACKEND_PID:-}" ] && kill -0 "$BACKEND_PID" 2>/dev/null; then
        kill "$BACKEND_PID" 2>/dev/null || true
    fi
    wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[1/3] Dang khoi dong Backend API - FastAPI tren Port 8000..."
"$PYTHON_EXE" -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload &
BACKEND_PID=$!

echo "[2/3] Dang khoi dong Frontend Web - React Vite tren Port 5173..."
(cd "$SCRIPT_DIR/frontend" && exec npm run dev -- --host) &
FRONTEND_PID=$!

echo "[3/3] Dang mo trinh duyet den giao dien he thong..."
sleep 3
if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "http://localhost:5173" >/dev/null 2>&1 &
fi

echo
echo "=============================================================================="
echo "  DA KHOI CHAY THANH CONG CA BACKEND VA FRONTEND!"
echo "=============================================================================="
echo
echo "  [1] TREN MAY TINH NAY:"
echo "      * Giao dien Web:        http://localhost:5173"
echo "      * Backend API Swagger:  http://localhost:8000/docs"
echo "      * Kiem tra he thong:    http://localhost:8000/api/health"
echo
echo "  [2] TREN DIEN THOAI (Ket noi cung mang Wi-Fi):"
echo "      * Mo trinh duyet tren dien thoai va truy cap:"
echo "        http://${LOCAL_IP}:5173"
echo
echo "  [Luu y]:"
echo "  - Nhan Ctrl+C trong cua so nay de dung ca Backend va Frontend."
echo "=============================================================================="
echo

wait
