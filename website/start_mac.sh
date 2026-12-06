#!/bin/bash
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"

# Stop any previously running instance
if [ -f website/app.pid ]; then
    OLD_PID=$(cat website/app.pid || true)
    if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
        kill "$OLD_PID" || true
        sleep 1
    fi
fi

export PORT=5050
export MPLCONFIGDIR=/tmp/mpl_cache
nohup "$DIR/venv_mac/bin/python" "$DIR/website/app.py" > "$DIR/website/app.log" 2>&1 &
echo $! > "$DIR/website/app.pid"
echo "Always-running Pneumothorax AI & 3D AR Digital Twin started (PID $(cat $DIR/website/app.pid)) on http://127.0.0.1:$PORT"
