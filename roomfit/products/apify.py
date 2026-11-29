"""Product discovery through the Sprites Apify connector.

An Apify actor (Google Search Scraper by default) finds current deal pages.
Claude then opens those exact URLs to read dimensions and prices, reusing the
web extractor's strict schema. Calls go to the gateway URL with no
Authorization header: the Sprite's request signature unlocks the Apify token
stored in the Fly.io org.
"""

from __future__ import annotations

import json
import logging
import os

import httpx

from ..config import get_settings
from ..llm import create_message, discover_gateway, ensure_not_refused, model_for, web_tools
from .base import ProductSearchError, SearchResult
from .web import FETCH_USES, MAX_PAGE_TOKENS, REPORT_TOOL, SYSTEM, _parse

log = logging.getLogger(__name__)


def _apify_base() -> str:
    s = get_settings()
    base = s.apify_gateway_url or discover_gateway("apify")
    if not base:
        raise ProductSearchError("The Apify connector isn't set up. Add it in the Fly.io dashboard, or set "
                                 "APIFY_GATEWAY_URL.")
    return base.rstrip("/")


def _actor_input(query: str) -> dict:
    template = os.environ.get("APIFY_INPUT_TEMPLATE")
    if template:
        return json.loads(template.replace("{query}", query.replace('"', "'")))
    return {"queries": query, "resultsPerPage": 10, "maxPagesPerQuery": 1, "mobileResults": False}


def find_urls(query: str, limit: int = 12) -> list[dict]:
    s = get_settings()
    url = f"{_apify_base()}/v2/acts/{s.apify_actor}/run-sync-get-dataset-items"
    resp = httpx.post(url, params={"timeout": 120}, json=_actor_input(query), timeout=180)
    if resp.status_code >= 400:
        raise ProductSearchError(f"Apify actor {s.apify_actor} failed ({resp.status_code}): {resp.text[:200]}")
    items = resp.json()
    hits: list[dict] = []
    for item in items if isinstance(items, list) else []:
        # Google Search Scraper nests results; e-commerce actors return flat product rows.
        rows = item.get("organicResults") or item.get("productResults") or [item]
        for r in rows:
            link = r.get("url") or r.get("link") or r.get("productUrl")
            if link and link not in {h["url"] for h in hits}:
                hits.append({"url": link, "title": r.get("title") or r.get("name") or "",
                             "snippet": (r.get("description") or "")[:300]})
    return hits[:limit]


def search_apify(category: str, description: str, budget: float | None, currency: str = "USD",
                 tolerance: float = 0.15, max_results: int = 8, country: str = "US") -> SearchResult:
    price_hint = f"under {currency} {budget:,.0f}" if budget else ""
    hits = find_urls(f"{description} {category} {price_hint} black friday deal dimensions".strip())
    if not hits:
        return SearchResult(products=[], source="apify", notes="The Apify search returned no pages.")

    listing = "\n".join(f"- {h['url']}  ({h['title']})" for h in hits)
    ceiling = f"{currency} {budget * (1 + tolerance):,.0f}" if budget else "any price"
    prompt = f"""An Apify search for "{description}" ({category}) returned these pages:
{listing}

Open the most relevant product pages (skip blog posts unless they link straight to a product) and read each product's exact assembled dimensions and current price. Keep products up to {ceiling}. Then call report_products once with up to {max_results} products."""
    messages: list[dict] = [{"role": "user", "content": prompt}]
    tools = web_tools(model_for("search"), 0, FETCH_USES, MAX_PAGE_TOKENS) + [REPORT_TOOL]
    for _ in range(4):
        msg = create_message("search", max_tokens=16000, system=SYSTEM, tools=tools, tool_choice={"type": "auto"},
                             messages=messages, output_config={"effort": "medium"})
        ensure_not_refused(msg)
        call = next((b for b in msg.content if getattr(b, "type", None) == "tool_use"
                     and b.name == "report_products"), None)
        if call is not None:
            res = _parse(call.input, currency)
            res.source = "apify"
            return res
        if msg.stop_reason == "pause_turn":
            messages = [messages[0], {"role": "assistant", "content": msg.content}]
            continue
        messages.append({"role": "assistant", "content": msg.content})
        messages.append({"role": "user", "content": "Now call report_products with what you found."})
    raise ProductSearchError("Couldn't extract products from the Apify results.")
