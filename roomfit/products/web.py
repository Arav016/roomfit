"""Find live deals with Claude's web search, and read real dimensions off product pages.

Claude searches, opens the product pages to read the exact dimensions and
current price, then hands back a structured list through a strict
``report_products`` tool. Inches are converted to cm here in code, not by
the model.
"""

from __future__ import annotations

import logging
import re
from datetime import date
from urllib.parse import urlparse

from ..llm import create_message, ensure_not_refused, model_for, web_tools
from ..room import FLOOR_COVERINGS, normalize_category
from .base import Product, ProductSearchError, SearchResult, link_kind, to_cm

log = logging.getLogger(__name__)

MAX_CONTINUATIONS = 3
# Cost caps: each search is $0.01 and every fetched page is billed as input tokens.
SEARCH_USES = 8
FETCH_USES = 8
MAX_PAGE_TOKENS = 7000
RESOLVER_MODEL = "claude-haiku-5-5"  # finding a product page by model number is easy work

REPORT_TOOL = {
    "name": "report_products",
    "description": "Report the products you found. Call this exactly once, at the end, with every candidate.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["products", "search_notes"],
        "properties": {
            "search_notes": {"type": "string", "description": "what you searched, and what was hard to find"},
            "products": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["title", "retailer", "url", "url_kind", "price", "currency", "original_price",
                                 "deal_note", "width", "depth", "height", "unit", "dims_source", "image_url"],
                    "properties": {
                        "title": {"type": "string"},
                        "retailer": {"type": "string"},
                        "url": {"type": "string", "description": "this exact product's own page"},
                        "url_kind": {"type": "string", "enum": ["product", "listing"],
                                     "description": "product = the page for this one item; listing = a search, "
                                                    "category, brand or deals page showing many items"},
                        "price": {"type": "number", "description": "current price you saw on the page"},
                        "currency": {"type": "string"},
                        "original_price": {"type": ["number", "null"], "description": "pre-sale price if shown"},
                        "deal_note": {"type": "string", "description": "e.g. 'Black Friday: 30% off until Dec 2'"},
                        "width": {"type": ["number", "null"], "description": "side to side, as listed"},
                        "depth": {"type": ["number", "null"], "description": "front to back, as listed"},
                        "height": {"type": ["number", "null"]},
                        "unit": {"type": "string", "enum": ["cm", "in"]},
                        "dims_source": {"type": "string", "enum": ["listing", "unknown"]},
                        "image_url": {"type": ["string", "null"]},
                    },
                },
            },
        },
    },
}

LINKS_TOOL = {
    "name": "report_links",
    "description": "Report the product pages you found. Call this once, at the end.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["links"],
        "properties": {
            "links": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["index", "url"],
                    "properties": {"index": {"type": "integer"}, "url": {"type": "string"}},
                },
            },
        },
    },
}


def _domain(url: str) -> str:
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def resolve_listing_links(products: list[Product], max_items: int = 4) -> int:
    """Swap listing-page links for the product's own page, found on the same store. Returns how many."""
    todo = [p for p in products if p.link == "listing" and _domain(p.url)][:max_items]
    if not todo:
        return 0
    domains = sorted({_domain(p.url) for p in todo})
    lines = "\n".join(f"{i}. {p.title} at {p.retailer or _domain(p.url)}, {p.currency} {p.price:,.2f}"
                       for i, p in enumerate(todo))
    prompt = f"""Each product below was only found on a search, category or deals page. For each one, search that store for the exact product (use the model number when the title has one) and find the product's own page, the page for that one item.

{lines}

Only use URLs that appear in your search results, exactly as they appear. Skip any product you can't find. Then call report_links once."""
    search = web_tools(RESOLVER_MODEL, len(todo) + 1, 0, MAX_PAGE_TOKENS)[0] | {"allowed_domains": domains}
    messages: list[dict] = [{"role": "user", "content": prompt}]
    found = 0
    for _ in range(3):
        msg = create_message("search", model=RESOLVER_MODEL, max_tokens=4000, tools=[search, LINKS_TOOL],
                             tool_choice={"type": "auto"},
                             messages=messages, output_config={"effort": "low"})
        ensure_not_refused(msg)
        call = next((b for b in msg.content if getattr(b, "type", None) == "tool_use"
                     and b.name == "report_links"), None)
        if call is not None:
            for item in call.input.get("links", []):
                i, url = item.get("index"), str(item.get("url", "")).strip()
                if isinstance(i, int) and 0 <= i < len(todo) and _domain(url) == _domain(todo[i].url) \
                        and link_kind(url) == "product":
                    todo[i].url, todo[i].link = url, "product"
                    found += 1
            return found
        if msg.stop_reason == "pause_turn":
            messages = [messages[0], {"role": "assistant", "content": msg.content}]
            continue
        messages.append({"role": "assistant", "content": msg.content})
        messages.append({"role": "user", "content": "Now call report_links with what you found."})
    return found


SYSTEM = """You are a meticulous deal hunter for furniture. Someone will decide whether a product physically fits in their room based on the dimensions you report, so:
- Only report dimensions you actually read for that exact product (dims_source "listing"): on its product page, a search-result snippet from the retailer's listing, or the manufacturer's spec page for the exact same model number. Many retailers hide TV and electronics dimensions, but the maker's spec page lists them, so search "<model number> dimensions" when the listing has none. Never guess or use "typical" sizes. If you can't find them, use null and dims_source "unknown".
- Report the overall assembled dimensions (including arms, legs and headboards), in the unit the page uses.
- Report the price you actually saw. If a sale price and an original price are both shown, give both.
- Link each product to its own page: the page for that exact item, such as walmart.com/ip/..., amazon.com/dp/..., target.com/p/..., bestbuy.com/site/....p, or a wayfair /pdp/ page. A search, category, brand or "deals" page is not a product page. Use product page URLs exactly as they appear in your search results. If you only have a listing page for an item, give it and set url_kind "listing".
- Prefer major retailers that ship to the shopper's country. Never invent products, prices or URLs, and never build a URL yourself."""


def search_web(category: str, description: str, budget: float | None, currency: str = "USD",
               tolerance: float = 0.15, max_results: int = 8, country: str = "US") -> SearchResult:
    if budget:
        price_rule = (f"The shopper's budget is {currency} {budget:,.0f}. Look for products that cost that or less "
                      f"right now. A near miss up to {currency} {budget * (1 + tolerance):,.0f} is worth including "
                      f"(they'll be told it's over budget), but anything pricier is useless to them.")
        query_hint = f'"{description} under ${budget:,.0f}"' if currency == "USD" else f'"{description} under {budget:,.0f}"'
    else:
        price_rule, query_hint = "There's no fixed budget.", f'"{description} deal"'
    prompt = f"""Today is {date.today():%A %B %d, %Y}: Black Friday / Cyber Monday sale season. Shipping to: {country}.

Find up to {max_results} {category} products currently for sale that match: "{description}".
{price_rule}

How to search well:
1. Put the price limit and the kind of product in your queries, e.g. {query_hint}, or the same with a retailer name. Generic "Black Friday deals" searches mostly return expensive items, so avoid them. If the budget implies a size (a TV under $150 is usually 24-43 inches), search for those sizes directly.
2. Search snippets sometimes show the dimensions; use them when they come from the retailer's own listing. Otherwise open the product pages of your best 3-5 candidates (web_fetch) and read the dimensions and price there. Only open URLs that appeared in your search results (fetching any other URL fails). If a page is blocked, try the maker's spec page for that model number, or move on.
3. If a deals or category page shows a product you want, search for that product by name or model number to find its own page, and use that URL.
4. Prefer a spread of sizes within budget, including compact ones, so some are likely to fit a small room.
5. Call report_products once with everything you found (products without listed dimensions included, marked unknown)."""

    model = model_for("search")
    tools = web_tools(model, SEARCH_USES, FETCH_USES, MAX_PAGE_TOKENS) + [REPORT_TOOL]
    messages: list[dict] = [{"role": "user", "content": prompt}]
    for _ in range(MAX_CONTINUATIONS + 1):
        msg = create_message(
            "search",
            max_tokens=16000,
            system=SYSTEM,
            tools=tools,
            tool_choice={"type": "auto"},
            messages=messages,
            output_config={"effort": "medium"},
        )
        ensure_not_refused(msg)
        call = next((b for b in msg.content if getattr(b, "type", None) == "tool_use"
                     and b.name == "report_products"), None)
        if call is not None:
            result = _parse(call.input, currency, category)
            try:
                resolve_listing_links(result.products + result.without_dims)
            except Exception as exc:  # a better link is nice to have; never lose the results over it
                log.warning("couldn't resolve listing links: %s", exc)
            return result
        if msg.stop_reason == "pause_turn":
            # The server-side search loop hit its iteration cap; resend to resume.
            messages = [messages[0], {"role": "assistant", "content": msg.content}]
            continue
        # Finished without reporting: ask for the report explicitly.
        messages.append({"role": "assistant", "content": msg.content})
        messages.append({"role": "user", "content": "Now call report_products with what you found."})
    raise ProductSearchError("The deal search didn't return a product list. Try again in a moment.")


_UNIT = r"(\"|''|in\b|inch(?:es)?\b|ft\b|feet\b|foot\b|'|cm\b)"
TITLE_DIMS = re.compile(rf"(\d+(?:\.\d+)?)\s*{_UNIT}?\s*[x×]\s*(\d+(?:\.\d+)?)\s*{_UNIT}?", re.I)


def dims_from_title(title: str) -> tuple[float, float] | None:
    """A rug's or mat's size from its title: '24 x 36 in', '5x7 ft', '60x90cm', '35x23'."""
    m = TITLE_DIMS.search(title)
    if not m:
        return None
    a, b = float(m.group(1)), float(m.group(3))
    unit = (m.group(4) or m.group(2) or "").lower()
    if unit.startswith(("ft", "fe", "fo", "'")) and unit != "''":
        f = 30.48
    elif unit == "cm":
        f = 1.0
    elif not unit and max(a, b) <= 12:
        f = 30.48  # "5x7" on a rug means feet
    else:
        f = 2.54
    a, b = a * f, b * f
    return (a, b) if 10 <= min(a, b) and max(a, b) <= 1200 else None


def _parse(data: dict, currency: str, category: str = "") -> SearchResult:
    flat = normalize_category(category) in FLOOR_COVERINGS if category else False
    products, without = [], []
    for raw in data.get("products", []):
        try:
            unit = raw.get("unit") or "in"
            p = Product(
                title=raw["title"].strip(),
                retailer=raw.get("retailer", "").strip(),
                url=raw.get("url", "").strip(),
                price=float(raw["price"]),
                currency=raw.get("currency") or currency,
                original_price=raw.get("original_price"),
                deal_note=raw.get("deal_note", ""),
                width_cm=to_cm(raw.get("width"), unit),
                depth_cm=to_cm(raw.get("depth"), unit),
                height_cm=to_cm(raw.get("height"), unit),
                dims_source=raw.get("dims_source", "unknown"),
                link=link_kind(raw.get("url", "").strip(), raw.get("url_kind")),
                image_url=raw.get("image_url"),
                source="web",
            )
        except (KeyError, TypeError, ValueError) as exc:
            log.warning("skipping malformed product %s: %s", raw, exc)
            continue
        if flat:
            # Rugs and mats are sold by length and width. The size is often only in the title,
            # and their thickness doesn't change where they fit.
            if not (p.width_cm and p.depth_cm) and (wd := dims_from_title(p.title)):
                p.width_cm, p.depth_cm = round(wd[0], 1), round(wd[1], 1)
                p.dims_source = "listing"
            if p.width_cm and p.depth_cm and not p.height_cm:
                p.height_cm = 1.0
        if p.has_dims and p.dims_source == "listing":
            products.append(p)
        else:
            p.dims_source = "unknown"
            without.append(p)
    return SearchResult(products=products, source="web", notes=data.get("search_notes", ""), without_dims=without)
