"""Claude access with a normal ``ANTHROPIC_API_KEY`` from the environment."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

import anthropic

from .config import get_settings

log = logging.getLogger(__name__)

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMNotConfigured(RuntimeError):
    pass


@lru_cache(maxsize=1)
def get_client() -> anthropic.Anthropic:
    import os

    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return anthropic.Anthropic(max_retries=3)
    raise LLMNotConfigured("No Claude access configured. Set ANTHROPIC_API_KEY.")


_fallbacks_supported = True

# Models that accept the server-side refusal fallback. Haiku 5.5 has none.
FALLBACK_MODELS = ("claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-")

# Models that take the dynamic-filtering web tools; others get the basic versions.
DYNAMIC_WEB_TOOL_MODELS = ("claude-opus-5", "claude-opus-4-", "claude-sonnet-5", "claude-sonnet-4-6",
                           "claude-fable-", "claude-mythos-")

Role = str  # "agent" | "search" | "scan"


def model_for(role: Role) -> str:
    s = get_settings()
    return {"agent": s.agent_model, "search": s.search_model, "scan": s.scan_model}.get(role, s.agent_model)


def web_tools(model: str, search_uses: int, fetch_uses: int, max_content_tokens: int,
              dynamic: bool = False) -> list[dict]:
    """Web search + fetch tool definitions.

    The dynamic-filtering versions have the model drive searches from code. For deal
    hunting that wasted the search budget (the same query re-run while its filtering
    code failed) and skipped opening product pages, so the plain tools are the default.
    """
    dynamic = dynamic and model.startswith(DYNAMIC_WEB_TOOL_MODELS)
    search_t = "web_search_20260209" if dynamic else "web_search_20250305"
    fetch_t = "web_fetch_20260209" if dynamic else "web_fetch_20250910"
    tools = []
    if search_uses:
        tools.append({"type": search_t, "name": "web_search", "max_uses": search_uses})
    if fetch_uses:
        tools.append({"type": fetch_t, "name": "web_fetch", "max_uses": fetch_uses,
                      "max_content_tokens": max_content_tokens})
    return tools


def create_message(role: Role = "agent", *, stream: bool = False, max_retries: int | None = None, **kwargs: Any):
    """messages.create for a role (agent / search / scan), with usage tracking.

    Adds the server-side refusal fallback on models that support it. If a proxy
    in between rejects the fallback beta, retries once without it and stops
    sending it.

    stream=True streams the response and returns the final message. Use it for
    long calls: proxies and load balancers can drop a request that sends nothing
    back for a couple of minutes, and a stream keeps the connection busy.
    """
    global _fallbacks_supported
    from .budget import guard
    guard()  # raises BudgetExceeded once today's hard cap is used up
    client = get_client()
    if max_retries is not None:
        client = client.with_options(max_retries=max_retries)
    s = get_settings()
    kwargs.setdefault("model", model_for(role))

    def call(api, **extra):
        if stream:
            with api.stream(**extra, **kwargs) as st:
                return st.get_final_message()
        return api.create(**extra, **kwargs)

    msg = None
    if s.fallbacks and _fallbacks_supported and kwargs["model"].startswith(FALLBACK_MODELS):
        try:
            msg = call(client.beta.messages, betas=[FALLBACK_BETA], fallbacks="default")
        except anthropic.BadRequestError as exc:
            if "fallback" not in str(exc).lower() and "beta" not in str(exc).lower():
                raise
            log.warning("Server-side fallbacks rejected (%s); continuing without them", exc)
            _fallbacks_supported = False
    if msg is None:
        msg = call(client.messages)
    try:
        from .usage import record
        record(role, kwargs["model"], msg)
    except Exception as exc:  # never fail a request because bookkeeping failed
        log.debug("usage tracking failed: %s", exc)
    return msg


def text_of(message: Any) -> str:
    return "".join(b.text for b in message.content if getattr(b, "type", None) == "text")


class Refused(RuntimeError):
    pass


def ensure_not_refused(message: Any) -> None:
    if getattr(message, "stop_reason", None) == "refusal":
        details = getattr(message, "stop_details", None)
        raise Refused(getattr(details, "explanation", None) or "The model declined this request.")
