"""Settings, read once from the environment (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env loader: KEY=VALUE lines. Values already in the environment win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if value[:1] in ('"', "'") and value[-1:] == value[:1]:
            value = value[1:-1]
        elif " #" in value:  # inline comment on an unquoted value
            value = value.split(" #", 1)[0].rstrip()
        os.environ.setdefault(key.strip(), value)


def _flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    agent_model: str
    search_model: str
    scan_model: str
    fallbacks: bool
    anthropic_gateway_url: str | None
    sprites_gateway_list_url: str
    product_source: str
    apify_gateway_url: str | None
    apify_actor: str
    walkway_cm: float
    over_budget_tolerance: float
    telegram_bot_token: str | None
    telegram_webhook_secret: str | None
    public_base_url: str | None
    max_upload_mb: int


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    _load_dotenv()
    env = os.environ.get
    data_dir = Path(env("DATA_DIR", "./data")).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        data_dir=data_dir,
        # Cost-tiered defaults: deal search reads whole web pages, so it gets the
        # cheapest model; the chat agent and the room scan get Sonnet.
        agent_model=env("ROOMFIT_AGENT_MODEL", "claude-sonnet-5-5"),
        search_model=env("ROOMFIT_SEARCH_MODEL", "claude-haiku-5-5"),
        scan_model=env("ROOMFIT_SCAN_MODEL", "claude-sonnet-5-5"),
        fallbacks=_flag("ROOMFIT_FALLBACKS", True),
        anthropic_gateway_url=env("ANTHROPIC_GATEWAY_URL") or None,
        sprites_gateway_list_url=env("SPRITES_GATEWAY_LIST_URL", "https://api.sprites.dev/v1/gateway/list"),
        product_source=env("ROOMFIT_PRODUCT_SOURCE", "web").lower(),
        apify_gateway_url=env("APIFY_GATEWAY_URL") or None,
        apify_actor=env("APIFY_ACTOR", "apify~google-search-scraper"),
        walkway_cm=float(env("ROOMFIT_WALKWAY_CM", "60")),
        over_budget_tolerance=float(env("ROOMFIT_OVER_BUDGET_TOLERANCE", "0.15")),
        telegram_bot_token=env("TELEGRAM_BOT_TOKEN") or None,
        telegram_webhook_secret=env("TELEGRAM_WEBHOOK_SECRET") or None,
        public_base_url=(env("PUBLIC_BASE_URL") or "").rstrip("/") or None,
        max_upload_mb=int(env("ROOMFIT_MAX_UPLOAD_MB", "300")),
    )
