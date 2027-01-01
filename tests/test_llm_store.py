from roomfit import llm, store


def test_room_and_chat_roundtrip(tmp_path, monkeypatch, bedroom):
    store.save_room(bedroom)
    assert store.load_room(bedroom.id).objects[0].name == "Queen bed"
    chat = store.load_chat("web-42")
    chat["history"].append({"role": "user", "content": "hi"})
    store.save_chat(chat)
    assert store.load_chat("web-42")["history"][0]["content"] == "hi"


def test_client_needs_an_api_key(monkeypatch):
    import pytest

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    llm.get_client.cache_clear()
    with pytest.raises(llm.LLMNotConfigured):
        llm.get_client()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    llm.get_client.cache_clear()
    assert llm.get_client().api_key == "sk-ant-test"
    llm.get_client.cache_clear()
