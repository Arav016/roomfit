"""Offline demo catalog: made-up products for tests and dry runs. Not real listings."""

from __future__ import annotations

import json
from pathlib import Path

from ..room import normalize_category
from .base import Product, SearchResult

CATALOG = Path(__file__).with_name("demo_catalog.json")


def search_demo(category: str, description: str, budget: float | None, currency: str = "USD",
                tolerance: float = 0.15, max_results: int = 8, country: str = "US") -> SearchResult:
    data = json.loads(CATALOG.read_text(encoding="utf-8"))
    cat = normalize_category(category)
    words = {w for w in description.lower().split() if len(w) > 3}
    hits = []
    for raw in data["products"]:
        p = Product.model_validate(raw)
        if normalize_category(p.category) != cat and cat not in p.title.lower():
            continue
        if budget and p.price > budget * (1 + max(tolerance, 0.5)):
            continue  # keep some over-budget items so that path can be demoed
        score = sum(1 for w in words if w in p.title.lower())
        hits.append((score, p))
    hits.sort(key=lambda t: (-t[0], t[1].price))
    return SearchResult(products=[p for _, p in hits[:max_results]], source="demo",
                        notes="DEMO CATALOG: these are made-up products for testing, not real deals.")
