#!/usr/bin/env bash
# ==============================================================================
# Pneumothorax AI & RL Diagnostic Portal - macOS Background Startup Script
# ==============================================================================

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$DIR"

# Determine Python environment
if [ -f "venv_mac/bin/python" ]; then
    PYTHON_EXEC="venv_mac/bin/python"
elif [ -f "venv/bin/python" ]; then
    PYTHON_EXEC="venv/bin/python"
else
    PYTHON_EXEC="python3"
fi

export PORT="${PORT:-5001}"

echo "================================================================================"
echo " Starting Pneumothorax AI Diagnostic Portal on macOS..."
echo " Python interpreter: $PYTHON_EXEC"
echo " Server Port:        $PORT (Avoids AirPlay port 5000 conflict)"
echo " Local URL:          http://localhost:${PORT} or http://127.0.0.1:${PORT}"
echo "================================================================================"

# Stop any existing instance
if [ -f "website/app.pid" ]; then
    OLD_PID=$(cat website/app.pid 2>/dev/null)
    if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
        echo "Stopping previous instance (PID: $OLD_PID)..."
        kill "$OLD_PID" 2>/dev/null || true
        sleep 1
    fi
    rm -f website/app.pid
fi

# Launch in background
nohup $PYTHON_EXEC website/app.py > website/app.log 2>&1 &
APP_PID=$!
echo $APP_PID > website/app.pid

sleep 2

# Verify server started
if kill -0 "$APP_PID" 2>/dev/null; then
    echo " [SUCCESS] Server running in background with PID: $APP_PID"
    echo " Access the diagnostic portal at: http://localhost:${PORT}"
    echo " Logs are being written to: website/app.log"
    echo " To stop the server, run: ./stop_mac.sh"
else
    echo " [ERROR] Server failed to start. Showing last 20 log lines:"
    tail -n 20 website/app.log
    exit 1
fi
