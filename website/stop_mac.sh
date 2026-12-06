#!/bin/bash
# macOS background stop script
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )"
if [ -f "$DIR/website/app.pid" ]; then
    PID=$(cat "$DIR/website/app.pid")
    echo "Stopping macOS background process PID $PID..."
    kill -9 $PID 2>/dev/null
    rm -f "$DIR/website/app.pid"
    echo "Stopped."
else
    echo "No PID file found. Checking port 5050..."
    lsof -ti:5050 | xargs kill -9 2>/dev/null
    echo "Port 5050 cleared."
fi
