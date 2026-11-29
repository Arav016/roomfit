from types import SimpleNamespace

from fastapi.testclient import TestClient

from roomfit import agent, store


def _client(monkeypatch, token=None):
    if token:
        monkeypatch.setenv("ROOMFIT_ACCESS_TOKEN", token)
    from roomfit.web.app import app
    c = TestClient(app)
    c.get("/")  # first page load issues the private owner cookie
    return c


def _stub_check_fit(monkeypatch):
    turns = iter([
        SimpleNamespace(stop_reason="tool_use", content=[SimpleNamespace(
            type="tool_use", id="t1", name="check_item_fit",
            input={"name": "Sofa", "category": "sofa", "width_cm": 150, "depth_cm": 85, "height_cm": 84})]),
        SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="It fits.")]),
    ])
    monkeypatch.setattr(agent, "create_message", lambda *a, **kw: next(turns))


def test_index_sets_private_httponly_cookie(monkeypatch):
    from roomfit.web.app import app
    r = TestClient(app).get("/")
    assert "RoomFit" in r.text
    cookie = r.headers["set-cookie"]
    assert cookie.startswith("rf_owner=") and "HttpOnly" in cookie and "SameSite=lax" in cookie
    assert r.cookies.get("rf_owner") and len(r.cookies["rf_owner"]) >= 40


def test_site_is_open_and_code_only_lifts_limits(monkeypatch):
    c = _client(monkeypatch, token="s3cret")
    assert c.get("/api/rooms").status_code == 200          # no code needed to use it
    assert c.get("/api/usage").status_code == 401          # spend details stay operator-only
    assert c.get("/api/usage?token=s3cret").status_code == 200
    assert c.get("/api/allowance").json()["tier"] == "public"
    assert c.get("/api/allowance", headers={"X-RoomFit-Token": "s3cret"}).json()["tier"] == "code"
    assert c.get("/api/allowance?token=wrong").json()["tier"] == "public"


def test_sample_is_shared_and_read_only(monkeypatch):
    a, b = _client(monkeypatch), _client(monkeypatch)
    for c in (a, b):
        rooms = c.get("/api/rooms").json()
        assert [r["id"] for r in rooms] == ["sample"] and rooms[0]["shared"]
        assert c.get("/api/rooms/sample").json()["name"] == "Sample bedroom"
        assert "owner" not in c.get("/api/rooms/sample").json()
    assert a.put("/api/rooms/sample", json={}).status_code == 403


def test_chat_on_sample_and_layout_belongs_to_you(monkeypatch):
    a, b = _client(monkeypatch), _client(monkeypatch)
    assert a.post("/api/rooms/sample/activate").json()["ok"]
    assert a.get("/api/chat").json()["room_id"] == "sample"
    assert b.get("/api/chat").json()["room_id"] is None  # b's chat is separate

    _stub_check_fit(monkeypatch)
    r = a.post("/api/chat", json={"message": "will a 150 cm sofa fit?"}).json()
    assert r["text"] == "It fits." and r["layouts"]
    card = r["cards"][0]
    assert card["title"] == "Sofa" and card["fit"]["status"] in ("fits", "fits_with_rearrangement")
    lay = r["layouts"][0]
    assert a.get(lay["url"]).headers["content-type"] == "image/png"
    meta = a.get(f"/api/layouts/{lay['id']}").json()
    assert "owner" not in meta and "owner" not in meta["room_after"]
    assert any(o["id"] == "__new__" for o in meta["room_after"]["objects"])
    # Someone else can't see a's layout, as data or as a picture
    assert b.get(f"/api/layouts/{lay['id']}").status_code == 404
    assert b.get(lay["url"]).status_code == 404
    assert b.get("/api/chat").json()["history"] == []


def test_your_rooms_are_invisible_to_everyone_else(monkeypatch, bedroom):
    a, b = _client(monkeypatch), _client(monkeypatch)
    owner_a = a.cookies["rf_owner"]
    bedroom.owner = owner_a
    store.save_room(bedroom)

    assert bedroom.id in [r["id"] for r in a.get("/api/rooms").json()]
    assert a.get(f"/api/rooms/{bedroom.id}").status_code == 200
    assert "owner" not in a.get(f"/api/rooms/{bedroom.id}").json()

    assert bedroom.id not in [r["id"] for r in b.get("/api/rooms").json()]
    assert b.get(f"/api/rooms/{bedroom.id}").status_code == 404
    assert b.get(f"/api/rooms/{bedroom.id}/plan.png").status_code == 404
    assert b.post(f"/api/rooms/{bedroom.id}/activate").status_code == 404
    assert b.put(f"/api/rooms/{bedroom.id}", json=bedroom.public()).status_code == 404
    # Even a cookie-less client gets nothing
    from roomfit.web.app import app
    stranger = TestClient(app)
    assert stranger.get(f"/api/rooms/{bedroom.id}").status_code == 404


def test_scan_jobs_and_frames_are_private(monkeypatch, tmp_path):
    a, b = _client(monkeypatch), _client(monkeypatch)
    from roomfit.web import app as webapp
    started = {}
    monkeypatch.setattr(webapp, "run_scan", lambda *args: started.setdefault("args", args))
    job_id = a.post("/api/scan", files={"files": ("room.mp4", b"fake video", "video/mp4")},
                    data={"name": "Bedroom"}).json()["job_id"]
    assert started["args"][5] == a.cookies["rf_owner"]  # the scan is tagged with its owner (job, media, hint, name, chat, owner, layout)
    frames = store.get_settings().data_dir / "uploads" / job_id / "frames"
    frames.mkdir(parents=True)
    (frames / "00.jpg").write_bytes(b"\xff\xd8 photo of a's room")

    assert a.get(f"/api/jobs/{job_id}").json()["state"] == "queued"
    assert "owner" not in a.get(f"/api/jobs/{job_id}").json()
    assert a.get(f"/api/jobs/{job_id}/frames/0.jpg").status_code == 200
    assert b.get(f"/api/jobs/{job_id}").status_code == 404
    assert b.get(f"/api/jobs/{job_id}/frames/0.jpg").status_code == 404


def test_editing_the_sample_makes_a_private_copy(monkeypatch):
    a, b = _client(monkeypatch), _client(monkeypatch)
    a.post("/api/rooms/sample/activate")
    nulls = dict(width=None, depth=None, height=None, x=None, y=None, factor=None, movable=None, name=None,
                 category=None)
    turns = iter([
        SimpleNamespace(stop_reason="tool_use", content=[SimpleNamespace(
            type="tool_use", id="t1", name="update_room",
            input={"changes": [{"action": "remove_object", "target": "Armchair", "values": nulls}]})]),
        SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="Removed it.")]),
    ])
    monkeypatch.setattr(agent, "create_message", lambda *a_, **kw: next(turns))
    r = a.post("/api/chat", json={"message": "the armchair is gone"}).json()

    copy_id = r["room_id"]
    assert copy_id != "sample"
    copy = a.get(f"/api/rooms/{copy_id}").json()
    assert not any(o["name"] == "Armchair" for o in copy["objects"])
    # The shared sample is untouched, and nobody else can see the copy
    assert any(o["name"] == "Armchair" for o in b.get("/api/rooms/sample").json()["objects"])
    assert b.get(f"/api/rooms/{copy_id}").status_code == 404
    assert copy_id not in [x["id"] for x in b.get("/api/rooms").json()]


def test_each_room_has_its_own_chat_and_can_be_deleted(monkeypatch, bedroom):
    a, b = _client(monkeypatch), _client(monkeypatch)
    owner = a.cookies["rf_owner"]
    bedroom.owner = owner
    store.save_room(bedroom)
    _stub_check_fit(monkeypatch)
    a.post("/api/chat", json={"message": "will a 150 cm sofa fit?", "room_id": bedroom.id})
    hist = a.get(f"/api/chat?room_id={bedroom.id}").json()["history"]
    assert hist[0]["content"] == "will a 150 cm sofa fit?" and hist[1]["cards"]
    assert a.get("/api/chat?room_id=sample").json()["history"] == []  # another room, another chat
    assert a.get("/api/chat").json()["room_id"] == bedroom.id

    assert b.delete(f"/api/rooms/{bedroom.id}").status_code == 404  # not yours
    assert a.delete("/api/rooms/sample").status_code == 403
    assert a.delete(f"/api/rooms/{bedroom.id}").json()["ok"]
    assert a.get(f"/api/rooms/{bedroom.id}").status_code == 404
    assert store.load_room_chat(f"web-{owner}", bedroom.id)["history"] == []
    assert a.get("/api/chat").json()["room_id"] is None
