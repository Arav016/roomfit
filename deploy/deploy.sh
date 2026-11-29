#!/usr/bin/env bash
# Run on your laptop (macOS, Linux or Git Bash on Windows) with the `sprite` CLI logged in.
#
#   ./deploy/deploy.sh [sprite-name]          # SPRITE_ORG=arav-jain picks the org
#
# Streams the committed code into the Sprite (works for private repos), copies
# .env.sprite to the Sprite's .env if present, installs, starts the service and
# prints the URL.
set -euo pipefail
NAME="${1:-roomfit}"
ORG_FLAG=()
if [ -n "${SPRITE_ORG:-}" ]; then ORG_FLAG=(-o "$SPRITE_ORG"); fi
cd "$(dirname "$0")/.."

if ! sprite list "${ORG_FLAG[@]}" 2>/dev/null | grep -qw "$NAME"; then
  echo "==> Creating sprite $NAME"
  sprite create "${ORG_FLAG[@]}" --skip-console "$NAME"
fi
sprite use "${ORG_FLAG[@]}" "$NAME"

echo "==> Uploading code (git HEAD)"
# Clear old code first so deleted files don't linger; .env, .venv and data/ are kept.
git archive --format=tar HEAD | sprite exec --stdin -- bash -c   'mkdir -p ~/roomfit && cd ~/roomfit && rm -rf roomfit tests deploy && tar -x -C ~/roomfit'

if [ -f .env.sprite ]; then
  echo "==> Uploading .env.sprite as the Sprite's .env"
  sprite exec --stdin -- bash -c 'cat > ~/roomfit/.env' < .env.sprite
fi

echo "==> Installing and starting"
sprite exec --no-stdin -- bash -c 'bash ~/roomfit/deploy/setup.sh'

echo "==> Making the URL public (protect it with ROOMFIT_ACCESS_TOKEN in .env.sprite)"
sprite config update --url-auth public || echo "(skipped: run 'sprite config update --url-auth public' yourself)"
sprite info
