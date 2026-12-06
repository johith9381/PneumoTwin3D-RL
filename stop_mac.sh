#!/usr/bin/env bash
# ==============================================================================
# Pneumothorax AI & RL Diagnostic Portal - macOS Stop Script
# ==============================================================================

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$DIR"

if [ -f "website/app.pid" ]; then
    PID=$(cat website/app.pid)
    echo "Stopping server process (PID: $PID)..."
    kill "$PID" 2>/dev/null || true
    rm -f website/app.pid
    echo "Server stopped successfully."
else
    echo "No PID file found. Searching for running app.py processes..."
    PIDS=$(pgrep -f "website/app.py" || true)
    if [ -n "$PIDS" ]; then
        echo "Killing processes: $PIDS"
        kill $PIDS 2>/dev/null || true
        echo "Processes stopped."
    else
        echo "No running server instance found."
    fi
fi
