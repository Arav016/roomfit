#!/usr/bin/env bash
# Started by the Sprite service manager (at boot, on crash and after a cold wake).
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/uvicorn roomfit.web.app:app --host 0.0.0.0 --port 8080 --proxy-headers --forwarded-allow-ips='*'
