#!/usr/bin/env bash
# Run on your laptop (macOS, Linux or Git Bash on Windows) with the `sprite` CLI logged in.
#
#   ./deploy/deploy.sh [sprite-name]
#
# Streams the committed code into the Sprite (works for private repos), copies
# .env.sprite to the Sprite's .env if present, installs, starts the service and
# prints the URL.
set -euo pipefail
NAME="${1:-roomfit}"
cd "$(dirname "$0")/.."

if ! sprite list 2>/dev/null | grep -qw "$NAME"; then
  echo "==> Creating sprite $NAME"
  sprite create "$NAME"
fi
sprite use "$NAME"

echo "==> Uploading code (git HEAD)"
git archive --format=tar HEAD | sprite exec -- bash -c 'mkdir -p ~/roomfit && tar -x -C ~/roomfit'

if [ -f .env.sprite ]; then
  echo "==> Uploading .env.sprite as the Sprite's .env"
  sprite exec -- bash -c 'cat > ~/roomfit/.env' < .env.sprite
fi

echo "==> Installing and starting"
sprite exec -- bash -c 'bash ~/roomfit/deploy/setup.sh'

echo "==> Making the URL public (protect it with ROOMFIT_ACCESS_TOKEN in .env.sprite)"
sprite config update --url-auth public || echo "(skipped: run 'sprite config update --url-auth public' yourself)"
sprite info
