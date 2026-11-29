from types import SimpleNamespace

from roomfit.products import check_budget, search_products
from roomfit.products import web as web_mod
from roomfit.products.base import Product, to_cm


def test_budget_labels():
    assert check_budget(180, 200, 0.15).status == "within_budget"
    b = check_budget(220, 200, 0.15)
    assert b.status == "slightly_over_budget" and round(b.over_pct) == 10
    assert "OVER" in b.text()
    assert check_budget(300, 200, 0.15).status == "over_budget"
    assert check_budget(300, None, 0.15).status == "no_budget"


def test_inches_converted_in_code():
    assert to_cm(30, "in") == 76.2
    assert to_cm(30, "cm") == 30
    assert to_cm(None, "in") is None


def test_product_ids_are_stable_and_dims_text():
    a = Product(title="Desk", retailer="R", url="u", price=10, width_cm=100, depth_cm=50, height_cm=75)
    b = Product(title="Desk", retailer="R", url="u", price=12)
    assert a.id == b.id
    assert "100 W x 50 D x 75 H cm" in a.dims_text()
    assert b.dims_text() == "dimensions not listed"


def test_demo_catalog_search():
    res = search_products("desk", "compact desk", 150, source="demo")
    assert res.products and all(p.category == "desk" for p in res.products)
    assert "DEMO" in res.notes


def test_web_search_parses_report_tool_and_separates_unknown_dims(monkeypatch):
    report = SimpleNamespace(type="tool_use", name="report_products", id="tu1", input={
        "search_notes": "searched sale pages",
        "products": [
            {"title": "Oak desk", "retailer": "Shop", "url": "https://www.walmart.com/ip/oak-desk/111", "price": 149.0, "currency": "USD",
             "original_price": 199.0, "deal_note": "BF 25% off", "width": 47.2, "depth": 23.6, "height": 29.5,
             "unit": "in", "dims_source": "listing", "image_url": None},
            {"title": "Mystery desk", "retailer": "Shop", "url": "https://www.walmart.com/ip/mystery-desk/222", "price": 99.0, "currency": "USD",
             "original_price": None, "deal_note": "", "width": None, "depth": None, "height": None,
             "unit": "in", "dims_source": "unknown", "image_url": None},
        ]})
    calls = []

    def fake_create(*a, **kw):
        calls.append(kw)
        if len(calls) == 1:  # first turn: the server-side search loop paused
            return SimpleNamespace(stop_reason="pause_turn", content=[SimpleNamespace(type="server_tool_use")])
        return SimpleNamespace(stop_reason="tool_use", content=[report])

    monkeypatch.setattr(web_mod, "create_message", fake_create)
    res = web_mod.search_web("desk", "oak desk", 150)
    assert len(calls) == 2
    assert calls[1]["messages"][1]["role"] == "assistant"  # resumed the paused turn, no extra user msg
    assert [p.title for p in res.products] == ["Oak desk"]
    assert res.products[0].width_cm == 119.9
    assert [p.title for p in res.without_dims] == ["Mystery desk"]


def test_link_kind_tells_product_pages_from_listings():
    from roomfit.products.base import link_kind
    product = [
        "https://www.walmart.com/ip/SAMSUNG-43-Class-Crystal-UHD/123456",
        "https://www.amazon.com/SAMSUNG-Class-UN43U8000HFXZA/dp/B0ABC123",
        "https://www.bestbuy.com/site/samsung-43-class-u8000h/6578901.p?skuId=6578901",
        "https://www.target.com/p/samsung-43-tv/-/A-123",
        "https://www.wayfair.com/furniture/pdp/daylon-desk-w001234.html",
        "https://www.ikea.com/us/en/p/micke-desk-white-80354276/",
        "https://www.aosom.com/item/sleek-desk~836-123.html",
    ]
    listing = [
        "https://www.walmart.com/search?q=samsung+tv",
        "https://www.amazon.com/s?k=samsung+43+tv",
        "https://www.wayfair.com/furniture/sb2/computer-desks-on-sale-c1780384-a69138~8.html",
        "https://www.bestbuy.com/site/promo/tv-deals",
        "https://www.samsung.com/us/televisions-home-theater/tvs/all-tvs/",
        "https://www.aosom.com/black-friday-deals/",
    ]
    assert all(link_kind(u) == "product" for u in product), [u for u in product if link_kind(u) != "product"]
    assert all(link_kind(u) == "listing" for u in listing), [u for u in listing if link_kind(u) != "listing"]
    assert link_kind("https://shop.example/thing-123", claimed="listing") == "listing"
    assert link_kind("") == "none"


def test_listing_links_are_resolved_to_product_pages(monkeypatch):
    listing = Product(title='Samsung 32" F6000F (UN32F6000FFXZA)', retailer="Best Buy", price=149.99,
                      url="https://www.bestbuy.com/site/searchpage.jsp?st=samsung+32", link="listing")
    other = Product(title="Desk", retailer="Wayfair", price=99, link="listing",
                    url="https://www.wayfair.com/furniture/sb2/desks-c1780384.html")
    calls = []

    def fake_create(*a, **kw):
        calls.append(kw)
        return SimpleNamespace(stop_reason="tool_use", content=[SimpleNamespace(
            type="tool_use", name="report_links", id="l1", input={"links": [
                {"index": 0, "url": "https://www.bestbuy.com/site/samsung-32-class-f6000f/6612345.p?skuId=6612345"},
                {"index": 1, "url": "https://www.amazon.com/dp/B000000"},  # different store: rejected
            ]})])

    monkeypatch.setattr(web_mod, "create_message", fake_create)
    assert web_mod.resolve_listing_links([listing, other]) == 1
    assert listing.link == "product" and "6612345.p" in listing.url
    assert other.link == "listing"  # a link to another store is never swapped in
    search_tool = calls[0]["tools"][0]
    assert search_tool["name"] == "web_search"
    assert set(search_tool["allowed_domains"]) == {"bestbuy.com", "wayfair.com"}


def test_rug_and_mat_sizes_come_from_the_title_when_the_listing_has_none():
    from roomfit.products.web import _parse, dims_from_title
    assert dims_from_title("Coir doormat, 24 x 36 in") == (24 * 2.54, 36 * 2.54)
    assert dims_from_title("Area rug 5x7") == (5 * 30.48, 7 * 30.48)
    assert dims_from_title("Bath mat 50x80cm") == (50, 80)
    assert dims_from_title("Set of 2 mats") is None
    raw = {"title": "Gorilla Grip doormat 35x23", "retailer": "Amazon", "url": "https://amazon.com/dp/X", "price": 20,
           "currency": "USD", "width": None, "depth": None, "height": None, "unit": "in", "dims_source": "unknown"}
    mats = _parse({"products": [raw]}, "USD", "mat")
    assert len(mats.products) == 1 and mats.products[0].height_cm == 1.0
    # Anything else still needs real dimensions from the listing.
    assert not _parse({"products": [raw | {"title": "Desk 35x23"}]}, "USD", "desk").products
