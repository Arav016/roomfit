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
