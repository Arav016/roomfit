"""Claude access, through the Sprites Anthropic connector when running on a Sprite.

On a Sprite, outbound calls to ``https://api.sprites.dev/v1/gateway/<provider>/<conn>``
are signed by the platform, and the gateway injects the credential stored in
the Fly.io org's connector. The app never holds an API key. Off a Sprite (local
development), a normal ``ANTHROPIC_API_KEY`` works instead.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

import anthropic
import httpx

from .config import get_settings

log = logging.getLogger(__name__)

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMNotConfigured(RuntimeError):
    pass


def discover_gateway(provider: str) -> str | None:
    """Find a connected provider's gateway base URL via the Sprites gateway list.

    The list endpoint only answers from inside a Sprite. The response is walked
    defensively, because all we need is a ``gateway_base_url`` that names the provider.
    """
    s = get_settings()
    try:
        resp = httpx.get(s.sprites_gateway_list_url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:  # not on a Sprite, or the gateway is unreachable
        log.info("Sprites gateway discovery unavailable: %s", exc)
        return None

    found: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            url = node.get("gateway_base_url") or node.get("base_url")
            text = " ".join(str(v) for v in node.values() if isinstance(v, str)).lower()
            status = str(node.get("status", "connected")).lower()
            if isinstance(url, str) and provider in (url.lower() + " " + text) and "/gateway/" in url \
                    and status not in ("available", "disconnected", "not_connected"):
                found.append(url.rstrip("/"))
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(data)
    # The live list has {"available": [...providers...], "connections": [...]}. If a
    # connection names its provider and id but carries no URL, build the URL ourselves.
    conns = data.get("connections") if isinstance(data, dict) else None
    for c in conns if isinstance(conns, list) else []:
        if not isinstance(c, dict) or str(c.get("provider", "")).lower() != provider:
            continue
        conn_id = c.get("id") or c.get("connection_id")
        if conn_id and not any(str(conn_id) in u for u in found):
            base = s.sprites_gateway_list_url.rsplit("/list", 1)[0]
            found.append(f"{base}/{provider}/{conn_id}")
    # Prefer a URL that already includes a connection id: /gateway/<provider>/<conn>
    found.sort(key=lambda u: -u.count("/"))
    return found[0] if found else None


@lru_cache(maxsize=1)
def get_client() -> anthropic.Anthropic:
    import os

    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return anthropic.Anthropic(max_retries=3)
    s = get_settings()
    base = s.anthropic_gateway_url or discover_gateway("anthropic")
    if base:
        log.info("Using Claude through the Sprites gateway: %s", base)
        # The gateway authenticates the Sprite from its request signature and
        # injects the real key, and it expects no auth headers from us. The SDK
        # insists on a key, so give it a placeholder and strip both auth headers.
        return anthropic.Anthropic(
            base_url=base, api_key="sprites-connector", max_retries=3,
            default_headers={"X-Api-Key": anthropic.Omit(), "Authorization": anthropic.Omit()},
        )
    raise LLMNotConfigured(
        "No Claude access configured. On a Sprite, add the Anthropic connector in the Fly.io dashboard "
        "(or set ANTHROPIC_GATEWAY_URL). Locally, set ANTHROPIC_API_KEY."
    )


_fallbacks_supported = True


def create_message(**kwargs: Any):
    """messages.create, with the server-side refusal fallback when enabled.

    If a proxy in between rejects the fallback beta, retry once without it and
    stop sending it.
    """
    global _fallbacks_supported
    client = get_client()
    s = get_settings()
    kwargs.setdefault("model", s.model)
    if s.fallbacks and _fallbacks_supported:
        try:
            return client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **kwargs)
        except anthropic.BadRequestError as exc:
            if "fallback" not in str(exc).lower() and "beta" not in str(exc).lower():
                raise
            log.warning("Server-side fallbacks rejected (%s); continuing without them", exc)
            _fallbacks_supported = False
    return client.messages.create(**kwargs)


def text_of(message: Any) -> str:
    return "".join(b.text for b in message.content if getattr(b, "type", None) == "text")


class Refused(RuntimeError):
    pass


def ensure_not_refused(message: Any) -> None:
    if getattr(message, "stop_reason", None) == "refusal":
        details = getattr(message, "stop_details", None)
        raise Refused(getattr(details, "explanation", None) or "The model declined this request.")
