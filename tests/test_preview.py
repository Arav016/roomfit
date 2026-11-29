import base64
import io
import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
from PIL import Image

from roomfit import preview, store
from roomfit.config import get_settings


def _jpeg(color=(200, 180, 150), size=(640, 480)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


def _scanned_room(bedroom, owner: str) -> str:
    """A room scanned from a video: a job with frames, and one layout of a deal in it."""
    bedroom.owner, bedroom.source = owner, "video"
    store.save_room(bedroom)
    data = get_settings().data_dir
    frames = data / "uploads" / "job_0000000001" / "frames"
    frames.mkdir(parents=True)
    for i in range(3):
        (frames / f"{i:02d}.jpg").write_bytes(_jpeg((60 * i, 100, 100)))
    store.save_job("job_0000000001", {"id": "job_0000000001", "owner": owner, "state": "done",
                                      "room_id": bedroom.id})
    return store.save_layout(_jpeg(), {
        "room_id": bedroom.id, "owner": owner, "title": "Oak desk", "fit": {"summary": "Fits against the east wall"},
        "item": {"name": "Oak desk", "category": "desk", "width": 120, "depth": 60, "height": 75},
        "image_url": None})


def _fake_models(monkeypatch, calls: dict):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    def fake_claude(*a, **kw):
        calls["claude"] = calls.get("claude", 0) + 1
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=json.dumps({
            "views": [{"frame": 2, "where_in_photo": "against the right-hand wall, lower middle",
                       "size_reference": "the bed beside it, about 60 cm high"},
                      {"frame": 9, "where_in_photo": "nonsense frame", "size_reference": ""},
                      {"frame": 0, "where_in_photo": "far left, beside the bed",
                       "size_reference": "the bed, about 60 cm high"}]}))])

    def fake_post(url, json=None, headers=None, timeout=None):
        calls["paint"] = calls.get("paint", 0) + 1
        calls["body"] = json
        calls.setdefault("bodies", []).append(json)
        picture = base64.b64encode(_jpeg((10, 20, 30))).decode()
        return SimpleNamespace(status_code=200, text="", json=lambda: {
            "choices": [{"message": {"images": [{"image_url": {"url": f"data:image/png;base64,{picture}"}}]}}],
            "usage": {"cost": 0.021}})

    monkeypatch.setattr(preview, "create_message", fake_claude)
    monkeypatch.setattr(preview.httpx, "post", fake_post)


def _client():
    from roomfit.web.app import app
    c = TestClient(app)
    c.get("/")
    return c


def test_picture_of_a_deal_in_your_own_room(monkeypatch, bedroom):
    calls: dict = {}
    _fake_models(monkeypatch, calls)
    a, b = _client(), _client()
    lid = _scanned_room(bedroom, a.cookies["rf_owner"])

    r = a.post(f"/api/layouts/{lid}/photo").json()
    assert r["url"] == f"/photos/{lid}.jpg" and r["view"] == 0 and r["cost_usd"] == 0.021
    assert r["made"] == [0] and r["more"]  # another angle is on offer (a made-up frame number was dropped)
    # The frame the picker chose went to the image model, with the item's real size and the spot.
    prompt = calls["body"]["messages"][0]["content"][0]["text"]
    assert "120 cm wide" in prompt and "right-hand wall" in prompt and "60 cm high" in prompt
    assert a.get(r["url"]).headers["content-type"] == "image/jpeg"

    # Made once: asking again costs nothing.
    a.post(f"/api/layouts/{lid}/photo")
    assert calls["claude"] == 1 and calls["paint"] == 1

    # Another angle: a different frame, painted to match the first picture (sent along as the last image).
    r2 = a.post(f"/api/layouts/{lid}/photo?view=1").json()
    assert r2["url"] == f"/photos/{lid}/1.jpg" and r2["made"] == [0, 1] and not r2["more"]
    second = calls["bodies"][-1]["messages"][0]["content"]
    assert "far left, beside the bed" in second[0]["text"] and "same item" in second[0]["text"]
    assert len(second) == 3 and calls["claude"] == 1  # the frames were picked once
    assert a.get(r2["url"]).status_code == 200
    assert "No other part" in a.post(f"/api/layouts/{lid}/photo?view=2").json()["error"]

    # Someone else can't make it or see it.
    assert b.post(f"/api/layouts/{lid}/photo").status_code == 404
    assert b.get(r["url"]).status_code == 404 and b.get(r2["url"]).status_code == 404

    # Deleting the room deletes its pictures.
    a.delete(f"/api/rooms/{bedroom.id}")
    assert not preview.preview_path(lid).exists() and not preview.preview_path(lid, 1).exists()


def test_pictures_have_their_own_daily_limit(monkeypatch, bedroom):
    calls: dict = {}
    _fake_models(monkeypatch, calls)
    monkeypatch.setenv("ROOMFIT_PICTURES_PER_VISITOR", "1")
    a = _client()
    owner = a.cookies["rf_owner"]
    lid = _scanned_room(bedroom, owner)
    second = store.save_layout(_jpeg(), store.load_layout_meta(lid) | {"id": None})
    assert "url" in a.post(f"/api/layouts/{lid}/photo").json()
    r = a.post(f"/api/layouts/{second}/photo").json()
    assert r.get("paused") and "daily limit" in r["error"] and calls["paint"] == 1


def test_the_sample_room_has_no_video_to_picture(monkeypatch, bedroom):
    _fake_models(monkeypatch, {})
    a = _client()
    owner = a.cookies["rf_owner"]
    bedroom.owner = owner
    store.save_room(bedroom)
    lid = store.save_layout(_jpeg(), {"room_id": bedroom.id, "owner": owner, "title": "Desk", "fit": {},
                                      "item": {"name": "Desk", "category": "desk", "width": 1, "depth": 1,
                                               "height": 1}})
    assert "video" in a.post(f"/api/layouts/{lid}/photo").json()["error"]
