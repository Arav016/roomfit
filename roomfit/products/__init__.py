"""Product search: pick a source by ROOMFIT_PRODUCT_SOURCE (web | apify | demo)."""

from __future__ import annotations

from ..config import get_settings
from .base import BudgetCheck, Product, ProductSearchError, SearchResult, check_budget


def search_products(category: str, description: str, budget: float | None, currency: str = "USD",
                    max_results: int = 8, country: str = "US", source: str | None = None,
                    flat: bool = False) -> SearchResult:
    s = get_settings()
    src = (source or s.product_source).lower()
    kwargs = dict(category=category, description=description, budget=budget, currency=currency,
                  tolerance=s.over_budget_tolerance, max_results=max_results, country=country)
    if src == "demo":
        from .demo import search_demo
        return search_demo(**kwargs)
    if src == "apify":
        from .apify import search_apify
        return search_apify(**kwargs)
    from .web import search_web
    return search_web(**kwargs, flat=flat)


__all__ = ["BudgetCheck", "Product", "ProductSearchError", "SearchResult", "check_budget", "search_products"]
