from types import SimpleNamespace

from roomfit import agent, llm, store, usage
from roomfit.config import get_settings


def test_default_models_are_cost_tiered():
    s = get_settings()
    assert s.search_model == "claude-sonnet-5-5"
    assert s.agent_model == "claude-sonnet-5-5"
    assert s.scan_model == "claude-sonnet-5-5"


def test_web_tool_versions_follow_the_model():
    haiku = {t["type"] for t in llm.web_tools("claude-haiku-5-5", 5, 6, 12000)}
    assert haiku == {"web_search_20250305", "web_fetch_20250910"}
    sonnet = {t["type"] for t in llm.web_tools("claude-sonnet-5-5", 5, 6, 12000)}
    assert sonnet == {"web_search_20250305", "web_fetch_20250910"}  # plain tools by default
    dynamic = {t["type"] for t in llm.web_tools("claude-sonnet-5-5", 5, 6, 12000, dynamic=True)}
    assert dynamic == {"web_search_20260209", "web_fetch_20260209"}
    fetch = next(t for t in llm.web_tools("claude-haiku-5-5", 0, 6, 12000))
    assert fetch["name"] == "web_fetch" and fetch["max_content_tokens"] == 12000


class _FakeMessages:
    def __init__(self, calls):
        self.calls = calls

    def create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(model=kw["model"], stop_reason="end_turn", content=[],
                               usage=SimpleNamespace(input_tokens=1000, output_tokens=100))


def test_fallbacks_only_on_models_that_support_them(monkeypatch):
    monkeypatch.setenv("ROOMFIT_SEARCH_MODEL", "claude-haiku-5-5")  # Haiku has no server-side fallback
    get_settings.cache_clear()
    calls = []
    fake = SimpleNamespace(messages=_FakeMessages(calls), beta=SimpleNamespace(messages=_FakeMessages(calls)))
    monkeypatch.setattr(llm, "get_client", lambda: fake)
    llm.create_message("search", max_tokens=10, messages=[])
    assert calls[-1]["model"] == "claude-haiku-5-5" and "fallbacks" not in calls[-1]
    llm.create_message("agent", max_tokens=10, messages=[])
    assert calls[-1]["model"] == "claude-sonnet-5-5" and calls[-1]["fallbacks"] == "default"
    assert usage.summary()["by_role"]["search"] > 0


def test_long_calls_stream_and_still_count(monkeypatch):
    calls, retries = [], []

    class Stream:
        def __init__(self, kw):
            self.kw = kw

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get_final_message(self):
            return SimpleNamespace(model=self.kw["model"], stop_reason="end_turn", content=[],
                                   usage=SimpleNamespace(input_tokens=30_000, output_tokens=8_000))

    class Msgs(_FakeMessages):
        def stream(self, **kw):
            self.calls.append(kw)
            return Stream(kw)

    fake = SimpleNamespace(messages=Msgs(calls), beta=SimpleNamespace(messages=Msgs(calls)))
    fake.with_options = lambda **kw: (retries.append(kw), fake)[1]
    monkeypatch.setattr(llm, "get_client", lambda: fake)
    llm.create_message("scan", stream=True, max_retries=1, max_tokens=10, messages=[])
    assert calls[-1]["fallbacks"] == "default" and "stream" not in calls[-1]
    assert retries == [{"max_retries": 1}]
    assert usage.summary()["by_role"]["scan"] > 0.1


def test_cost_estimate():
    u = SimpleNamespace(input_tokens=1_000_000, output_tokens=0,
                        server_tool_use=SimpleNamespace(web_search_requests=10, web_fetch_requests=2))
    assert usage.estimate("claude-haiku-5-5", SimpleNamespace(input_tokens=50_000, output_tokens=0))["usd"] == 0.005
    est = usage.estimate("claude-opus-5-5", u)
    assert est["usd"] == 4.10 and est["web_searches"] == 10


def test_same_search_is_not_paid_for_twice(monkeypatch, bedroom):
    monkeypatch.setenv("ROOMFIT_PRODUCT_SOURCE", "demo")
    get_settings.cache_clear()
    store.save_room(bedroom)
    chat = store.load_chat("web-cache1")
    chat["room_id"] = bedroom.id
    store.save_chat(chat)
    searches = []
    from roomfit import products
    real = products.search_products
    monkeypatch.setattr(agent, "search_products", lambda *a, **k: searches.append(a) or real(*a, **k))
    args = {"category": "desk", "description": "a desk", "budget": 200, "currency": "USD"}
    s1 = agent.Session("web-cache1")
    s1.find_furniture(args)
    store.save_chat(s1.chat)
    s2 = agent.Session("web-cache1")
    out = s2.find_furniture(args)
    assert len(searches) == 1 and out["results"]
    # And the per-message cap stops a runaway loop
    s3 = agent.Session("web-cache1")
    for i in range(3):
        last = s3.find_furniture(args | {"description": f"desk {i}"})
    assert "limit" in last["error"]
