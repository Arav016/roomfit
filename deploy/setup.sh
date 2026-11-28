#!/usr/bin/env bash
# Runs INSIDE the Sprite: install dependencies and (re)register the web service.
set -euo pipefail
APP="$(cd "$(dirname "$0")/.." && pwd)"
cd "$APP"

echo "==> Python: $(python3 --version)"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
fi
.venv/bin/pip install --quiet --upgrade pip
.venv/bin/pip install --quiet -e .
chmod +x deploy/run.sh

if [ ! -f .env ]; then
  echo "==> No .env yet; creating one from .env.example (edit it to configure RoomFit)"
  cp .env.example .env
fi

echo "==> Registering the roomfit service on port 8080"
sprite-env services delete roomfit >/dev/null 2>&1 || true
sprite-env services create roomfit --cmd bash --args "$APP/deploy/run.sh" --http-port 8080

sleep 3
if curl -fsS http://localhost:8080/api/health; then
  echo
  echo "==> RoomFit is up."
else
  echo "==> Service not answering yet. Logs: tail -f /.sprite/logs/services/roomfit.log"
fi

echo "==> Connectors visible to this Sprite:"
curl -fsS https://api.sprites.dev/v1/gateway/list || echo "(gateway list unavailable)"
echo
