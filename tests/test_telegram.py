from fastapi import FastAPI
from fastapi.testclient import TestClient

from roomfit.agent import AgentReply
from roomfit.channels import telegram
from roomfit.config import get_settings


def _app(monkeypatch, allowed=""):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setenv("TELEGRAM_WEBHOOK_SECRET", "hook_secret_1")
    monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_IDS", allowed)
    get_settings.cache_clear()
    sent = []
    monkeypatch.setattr(telegram, "tg", lambda method, **kw: sent.append((method, kw)) or {"ok": True})
    app = FastAPI()
    app.include_router(telegram.router)
    return TestClient(app), sent


def _update(text, chat_id=42):
    return {"update_id": 1, "message": {"message_id": 1, "chat": {"id": chat_id}, "text": text}}


HDR = {"X-Telegram-Bot-Api-Secret-Token": "hook_secret_1"}


def test_rejects_wrong_secret(monkeypatch):
    c, _ = _app(monkeypatch)
    assert c.post("/telegram/webhook/nope", json=_update("hi"), headers=HDR).status_code == 403
    assert c.post("/telegram/webhook/hook_secret_1", json=_update("hi")).status_code == 403


def test_start_and_text_round_trip(monkeypatch):
    c, sent = _app(monkeypatch)
    monkeypatch.setattr(telegram, "run_agent", lambda key, text: AgentReply(text=f"echo {text} for {key}"))
    assert c.post("/telegram/webhook/hook_secret_1", json=_update("/start"), headers=HDR).status_code == 200
    assert "chat id is 42" in sent[-1][1]["text"]
    c.post("/telegram/webhook/hook_secret_1", json=_update("desk under $200"), headers=HDR)
    texts = [kw.get("text") for m, kw in sent if m == "sendMessage"]
    assert "echo desk under $200 for telegram-42" in texts


def test_allow_list(monkeypatch):
    c, sent = _app(monkeypatch, allowed="7")
    monkeypatch.setattr(telegram, "run_agent", lambda *a: AgentReply(text="should not run"))
    c.post("/telegram/webhook/hook_secret_1", json=_update("desk"), headers=HDR)
    assert sent[-1][1]["text"] == "Sorry, this RoomFit agent is private."


def test_long_replies_are_split():
    sent = []
    orig = telegram.tg
    telegram.tg = lambda method, **kw: sent.append(kw["text"]) or {"ok": True}
    try:
        telegram.send_text(1, ("line\n" * 2000).strip())
    finally:
        telegram.tg = orig
    assert len(sent) >= 3 and all(len(s) <= telegram.TG_LIMIT for s in sent)
