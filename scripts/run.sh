#!/bin/sh
# Run SnapCal in this terminal until Ctrl+C. Replaces a copy that is already running.
cd "$(dirname "$0")/.." || exit 1
for pid in $(lsof -ti tcp:8000 -sTCP:LISTEN); do
    if ps -o command= -p "$pid" | grep -q "app.main:create_app"; then
        echo "Stopping the running copy ($pid)"
        kill "$pid"
        while kill -0 "$pid" 2>/dev/null; do sleep 1; done
    fi
done
export POLLING=true LOG_CONTENT="${LOG_CONTENT:-true}"
.venv/bin/python -m scripts.migrate || exit 1
set -- .venv/bin/uvicorn app.main:create_app --factory --port 8000
# macOS only: keep the Mac awake while the bot runs. Closing the lid still pauses it.
command -v caffeinate >/dev/null && set -- caffeinate -ims "$@"
exec "$@"
