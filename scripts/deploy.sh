#!/bin/bash
# Update and restart SnapCal on the server. Run by .github/workflows/deploy.yml after a push to main.
set -euo pipefail

main() {
    cd "$(dirname "$0")/.."
    git pull -q --ff-only
    export FASTEMBED_CACHE_PATH="$PWD/.fastembed_cache" HF_HUB_DISABLE_PROGRESS_BARS=1
    .venv/bin/pip install -q --disable-pip-version-check .
    .venv/bin/python -m app.rag
    .venv/bin/python -m scripts.migrate
    sudo systemctl restart snapcal

    # "active" alone is not enough: a bot that crashes on startup is active for a moment.
    for _ in $(seq 30); do
        sleep 2
        if curl -fs -m 3 http://127.0.0.1:8000/health | grep -q '"bot":"on"'; then
            sleep 5
            systemctl is-active snapcal
            [ "$(systemctl show snapcal -p NRestarts --value)" = 0 ]
            echo "deployed $(git rev-parse --short HEAD)"
            return
        fi
    done
    echo "snapcal did not start, see: journalctl -u snapcal" >&2
    return 1
}

main # a function is read completely before git pull can replace this file
exit
