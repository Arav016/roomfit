"""Products, and the budget arithmetic that decides how each one is labelled."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

IN_TO_CM = 2.54

# URL shapes of a single product's page at common retailers, and of pages that list many.
PRODUCT_URL = re.compile(
    r"amazon\.[a-z.]+/(.+/)?(dp|gp/product)/|walmart\.com/ip/|target\.com/p/|bestbuy\.com/site/.+\.p(\?|$)"
    r"|bestbuy\.com/.*skuId=|wayfair\.[a-z.]+/.+/pdp/|ikea\.com/.+/p/|homedepot\.com/p/|lowes\.com/pd/"
    r"|costco\.com/.+\.product\.|overstock\.com/.+/product\.html|aosom\.com/item/|newegg\.com/p/"
    r"|bhphotovideo\.com/c/product/|westelm\.com/products/|potterybarn\.com/products/|article\.com/product/"
    r"|ashleyfurniture\.com/p/|/products?/[^/?#]+", re.I)
LISTING_URL = re.compile(
    r"/s\?|[?&](k|q|query|search|searchterm|st|keyword)=|/search|/browse/|/b/|/c/|/sb\d/|/category|/categories"
    r"|/collections?/|[/-]deals?\b|/shop/|/cp/|black-friday|cyber-monday|/l/|/brands?/|/promo/|/all-|/sale/", re.I)


def link_kind(url: str, claimed: str | None = None) -> str:
    """Is this the product's own page, or a page listing many products?"""
    if not url:
        return "none"
    if PRODUCT_URL.search(url):
        return "product"
    if LISTING_URL.search(url):
        return "listing"
    return claimed if claimed in ("product", "listing") else "product"


BudgetStatus = Literal["within_budget", "slightly_over_budget", "over_budget", "no_budget"]


class Product(BaseModel):
    id: str = ""
    title: str
    retailer: str = ""
    url: str = ""
    price: float = Field(ge=0)
    currency: str = "USD"
    original_price: float | None = None
    deal_note: str = ""
    category: str = ""
    # Footprint and height, cm. "width" is side to side as you face the front.
    width_cm: float | None = None
    depth_cm: float | None = None
    height_cm: float | None = None
    dims_source: Literal["listing", "estimated", "unknown"] = "unknown"
    link: Literal["product", "listing", "none"] = "product"  # is `url` this exact product's page?
    image_url: str | None = None
    source: str = "web"

    def model_post_init(self, __context) -> None:
        if not self.id:
            key = f"{self.retailer}|{self.url}|{self.title}".encode()
            self.id = "p_" + hashlib.sha1(key).hexdigest()[:8]

    @property
    def has_dims(self) -> bool:
        return all(v is not None and v > 0 for v in (self.width_cm, self.depth_cm, self.height_cm))

    def dims_text(self) -> str:
        if not self.has_dims:
            return "dimensions not listed"
        w, d, h = self.width_cm, self.depth_cm, self.height_cm
        return f"{w:.0f} W x {d:.0f} D x {h:.0f} H cm ({w / IN_TO_CM:.0f} x {d / IN_TO_CM:.0f} x {h / IN_TO_CM:.0f} in)"

    def discount_pct(self) -> float | None:
        if self.original_price and self.original_price > self.price > 0:
            return round(100 * (1 - self.price / self.original_price))
        return None


def to_cm(value: float | None, unit: str) -> float | None:
    if value is None or value <= 0:
        return None
    return round(value * IN_TO_CM, 1) if unit.lower().startswith("in") else round(float(value), 1)


@dataclass
class BudgetCheck:
    status: BudgetStatus
    over_by: float = 0.0
    over_pct: float = 0.0

    def text(self, currency: str = "USD") -> str:
        sym = "$" if currency.upper() == "USD" else f"{currency} "
        if self.status == "within_budget":
            return "within budget"
        if self.status == "no_budget":
            return "no budget given"
        return f"{sym}{self.over_by:,.0f} ({self.over_pct:.0f}%) OVER your budget"


def check_budget(price: float, budget: float | None, tolerance: float) -> BudgetCheck:
    """Within budget, or "slightly over" (up to ``tolerance``, e.g. 15%), or plainly over."""
    if budget is None or budget <= 0:
        return BudgetCheck("no_budget")
    if price <= budget + 1e-9:
        return BudgetCheck("within_budget")
    over = price - budget
    pct = 100 * over / budget
    return BudgetCheck("slightly_over_budget" if pct <= tolerance * 100 + 1e-9 else "over_budget", over, pct)


@dataclass
class SearchResult:
    products: list[Product]
    source: str
    notes: str = ""
    without_dims: list[Product] = field(default_factory=list)


class ProductSearchError(RuntimeError):
    pass
