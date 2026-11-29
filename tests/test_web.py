from types import SimpleNamespace

from fastapi.testclient import TestClient

from roomfit import agent


def _client(monkeypatch, token=None):
    if token:
        monkeypatch.setenv("ROOMFIT_ACCESS_TOKEN", token)
    from roomfit.web.app import app
    return TestClient(app)


def test_index_and_health(monkeypatch):
    c = _client(monkeypatch)
    assert "RoomFit" in c.get("/").text
    h = c.get("/api/health").json()
    assert h["ok"] and h["auth_required"] is False


def test_token_is_enforced(monkeypatch):
    c = _client(monkeypatch, token="s3cret")
    assert c.get("/api/rooms").status_code == 401
    assert c.get("/api/rooms", headers={"X-RoomFit-Token": "s3cret"}).status_code == 200
    assert c.get("/api/rooms?token=s3cret").status_code == 200


def test_sample_room_chat_and_layout(monkeypatch):
    monkeypatch.setenv("ROOMFIT_PRODUCT_SOURCE", "demo")
    from roomfit.config import get_settings
    get_settings.cache_clear()
    c = _client(monkeypatch)
    room = c.post("/api/rooms/sample", json={"chat_key": "abcd1234"}).json()
    assert c.get(f"/api/rooms/{room['id']}/plan.png").headers["content-type"] == "image/png"
    assert c.get("/api/chat/abcd1234").json()["room_id"] == room["id"]

    turns = iter([
        SimpleNamespace(stop_reason="tool_use", content=[SimpleNamespace(
            type="tool_use", id="t1", name="check_item_fit",
            input={"name": "Sofa", "category": "sofa", "width_cm": 150, "depth_cm": 85, "height_cm": 84})]),
        SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="It fits.")]),
    ])
    monkeypatch.setattr(agent, "create_message", lambda *a, **kw: next(turns))
    r = c.post("/api/chat", json={"chat_key": "abcd1234", "message": "will a 150 cm sofa fit?"}).json()
    assert r["text"] == "It fits."
    assert r["layouts"], "a fitting item should come with its layout"
    card = r["cards"][0]
    assert card["title"] == "Sofa" and card["fit"]["status"] in ("fits", "fits_with_rearrangement")
    assert card["fit"]["layout_id"] == r["layouts"][0]["id"]
    lay = r["layouts"][0]
    assert c.get(lay["url"]).headers["content-type"] == "image/png"
    meta = c.get(f"/api/layouts/{lay['id']}").json()
    assert any(o["id"] == "__new__" for o in meta["room_after"]["objects"])


def test_bad_chat_key_rejected(monkeypatch):
    c = _client(monkeypatch)
    assert c.post("/api/rooms/sample", json={"chat_key": "../../etc"}).status_code == 400
