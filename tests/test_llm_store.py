import httpx

from roomfit import llm, store
from roomfit.config import get_settings


class _Resp:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


def test_discover_gateway_finds_connected_provider(monkeypatch):
    payload = {
        "connected": [
            {"provider": "apify", "status": "connected",
             "gateway_base_url": "https://api.sprites.dev/v1/gateway/apify/conn_ap1"},
            {"provider": "anthropic", "status": "connected",
             "gateway_base_url": "https://api.sprites.dev/v1/gateway/anthropic/conn_an1"},
        ],
        "available": [{"provider": "openai", "status": "available",
                       "gateway_base_url": "https://api.sprites.dev/v1/gateway/openai"}],
    }
    monkeypatch.setattr(httpx, "get", lambda *a, **k: _Resp(payload))
    assert llm.discover_gateway("anthropic") == "https://api.sprites.dev/v1/gateway/anthropic/conn_an1"
    assert llm.discover_gateway("apify") == "https://api.sprites.dev/v1/gateway/apify/conn_ap1"
    assert llm.discover_gateway("openai") is None  # available but not connected


def test_discover_gateway_off_sprite_returns_none(monkeypatch):
    def boom(*a, **k):
        raise httpx.ConnectError("no sprite here")

    monkeypatch.setattr(httpx, "get", boom)
    assert llm.discover_gateway("anthropic") is None


def test_room_and_chat_roundtrip(tmp_path, monkeypatch, bedroom):
    store.save_room(bedroom)
    assert store.load_room(bedroom.id).objects[0].name == "Queen bed"
    chat = store.load_chat("telegram:42")
    chat["history"].append({"role": "user", "content": "hi"})
    store.save_chat(chat)
    assert store.load_chat("telegram:42")["history"][0]["content"] == "hi"


def test_gateway_client_sends_no_auth_headers(monkeypatch):
    import anthropic
    import httpx2

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("ANTHROPIC_GATEWAY_URL", "https://api.sprites.dev/v1/gateway/anthropic/conn_x")
    get_settings.cache_clear()
    llm.get_client.cache_clear()
    seen = {}

    def handler(req):
        seen["headers"] = {k.lower() for k in req.headers}
        seen["url"] = str(req.url)
        return httpx2.Response(200, json={
            "id": "m", "type": "message", "role": "assistant", "model": "x", "stop_reason": "end_turn",
            "stop_sequence": None, "content": [{"type": "text", "text": "hi"}],
            "usage": {"input_tokens": 1, "output_tokens": 1}})

    client = llm.get_client()
    client = client.with_options(http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)))
    client.messages.create(model="claude-opus-5-5", max_tokens=5, messages=[{"role": "user", "content": "hi"}])
    llm.get_client.cache_clear()
    assert seen["url"] == "https://api.sprites.dev/v1/gateway/anthropic/conn_x/v1/messages"
    assert "x-api-key" not in seen["headers"] and "authorization" not in seen["headers"]


def test_discover_gateway_live_list_shape(monkeypatch):
    # The shape the real endpoint returns: providers under "available" (no URLs),
    # live ones under "connections".
    payload = {
        "available": [{"provider": "anthropic", "display_name": "Anthropic", "default_scopes": []}],
        "connections": [{"provider": "anthropic", "id": "conn_abc123", "display_name": "Anthropic"}],
    }
    monkeypatch.setattr(httpx, "get", lambda *a, **k: _Resp(payload))
    assert llm.discover_gateway("anthropic") == "https://api.sprites.dev/v1/gateway/anthropic/conn_abc123"
    payload["connections"] = []
    assert llm.discover_gateway("anthropic") is None  # available is not connected
