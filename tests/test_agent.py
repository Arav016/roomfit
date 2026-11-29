import json
from types import SimpleNamespace

from roomfit import agent, store


def _tool(name, args, id_):
    return SimpleNamespace(type="tool_use", name=name, input=args, id=id_)


def _text(t):
    return SimpleNamespace(type="text", text=t)


def test_agent_searches_checks_fit_and_attaches_layout(monkeypatch, bedroom):
    monkeypatch.setenv("ROOMFIT_PRODUCT_SOURCE", "demo")
    from roomfit.config import get_settings
    get_settings.cache_clear()

    store.save_room(bedroom)
    chat = store.load_chat("web-1")
    chat["room_id"] = bedroom.id
    store.save_chat(chat)

    seen = {}
    turns = iter([
        SimpleNamespace(stop_reason="tool_use", content=[_tool("find_furniture", {
            "category": "desk", "description": "a desk", "budget": 200, "currency": "USD"}, "t1")]),
        None,  # filled in below once we've seen the tool result
        SimpleNamespace(stop_reason="end_turn", content=[_text("Here are desks that fit.")]),
    ])

    def fake_create(*a, **kw):
        nxt = next(turns)
        if nxt is None:
            result = json.loads(kw["messages"][-1]["content"][0]["content"])
            seen["result"] = result
            lid = next(r["fit"]["layout_id"] for r in result["results"] if "layout_id" in r["fit"])
            return SimpleNamespace(stop_reason="tool_use", content=[_tool("show_layout", {"layout_id": lid}, "t2")])
        return nxt

    monkeypatch.setattr(agent, "create_message", fake_create)
    reply = agent.run_agent("web-1", "find me a desk under $200")

    res = seen["result"]
    statuses = [r["fit"]["status"] for r in res["results"]]
    # Results are ordered: fits, then rearrangement, then does-not-fit.
    rank = {"fits": 0, "fits_with_rearrangement": 1, "does_not_fit": 3}
    assert statuses == sorted(statuses, key=rank.get)
    # Nothing far over budget is offered; slightly-over items are labelled as such.
    for r in res["results"]:
        assert r["price"] <= 200 * 1.15
        if r["price"] > 200:
            assert "OVER" in r["budget"]
    assert reply.text == "Here are desks that fit."
    assert len(reply.layouts) == 1 and store.layout_png_path(reply.layouts[0]).exists()
    # The turn is kept with the room it was about, price tags included.
    hist = store.load_room_chat("web-1", bedroom.id)["history"]
    assert hist[-2]["content"] == "find me a desk under $200"
    assert hist[-1]["cards"] and hist[-1]["cards"][0]["fit"]["status"]
    assert store.load_chat("web-1")["room_id"] == bedroom.id


def test_agent_without_room_still_answers(monkeypatch):
    monkeypatch.setattr(agent, "create_message", lambda *a, **kw: SimpleNamespace(
        stop_reason="end_turn", content=[_text("Send me a video of your room first.")]))
    reply = agent.run_agent("tg-9", "find me a sofa")
    assert "video" in reply.text and reply.layouts == []


def test_update_room_tool(bedroom):
    store.save_room(bedroom)
    chat = store.load_chat("web-2")
    chat["room_id"] = bedroom.id
    store.save_chat(chat)
    sess = agent.Session("web-2")
    nulls = dict(width=None, depth=None, height=None, x=None, y=None, factor=None, movable=None, name=None,
                 category=None)
    out = sess.update_room({"changes": [
        {"action": "remove_object", "target": "Armchair", "values": nulls},
        {"action": "set_movable", "target": "wardrobe", "values": nulls | {"movable": False}},
        {"action": "set_room_size", "target": "", "values": nulls | {"width": 380}},
    ]})
    assert not out["problems"]
    room = store.load_room(bedroom.id)
    assert room.find("armchair") is None
    assert room.find("wardrobe").movable is False
    assert room.width == 380
