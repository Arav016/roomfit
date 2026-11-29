from roomfit import agent, store
from roomfit.room import Opening, Room, RoomObject

OWNER = "o" * 43


def _home():
    """A two-floor home: a small bedroom upstairs, a big living room and a kitchen downstairs."""
    door = lambda: Opening(kind="door", wall="south", offset=10, width=85, height=205)  # noqa: E731
    bed = Room(id="room_bed", name="Bedroom, 1st floor", width=280, depth=300, owner=OWNER, openings=[door()],
               objects=[RoomObject(id="b1", name="Bed", category="bed", x=60, y=95, w=152, d=203, h=55,
                                   facing="south", movable=False)])
    living = Room(id="room_living", name="Living room, ground floor", width=520, depth=450, owner=OWNER,
                  openings=[door()])
    kitchen = Room(id="room_kitchen", name="Kitchen, ground floor", width=300, depth=280, owner=OWNER,
                   openings=[door()])
    for r in (bed, living, kitchen):
        store.save_room(r.sanitize())
    stranger = Room(id="room_other", name="Living room, someone else", width=900, depth=900, owner="x" * 43)
    store.save_room(stranger)
    chat = store.load_chat("web-home")
    chat["room_id"] = "room_bed"
    store.save_chat(chat)
    return agent.Session("web-home", OWNER)


SOFA = {"name": "Big sofa", "category": "sofa", "width_cm": 240, "depth_cm": 95, "height_cm": 85}


def test_lists_only_your_rooms():
    s = _home()
    names = {r["name"] for r in s.list_rooms({})["rooms"]}
    assert names == {"Bedroom, 1st floor", "Living room, ground floor", "Kitchen, ground floor"}


def test_check_every_room_picks_where_it_fits():
    s = _home()
    fit = s.check_item_fit(SOFA | {"room": "all"})
    assert fit["status"] == "fits" and fit["room_name"] == "Living room, ground floor"
    others = {o["room_name"]: o["status"] for o in fit["other_rooms"]}
    assert others["Bedroom, 1st floor"] == "does_not_fit"
    assert "Living room, someone else" not in others  # never someone else's room
    meta = store.load_layout_meta(fit["layout_id"])
    assert meta["room_id"] == "room_living" and meta["room_name"] == "Living room, ground floor"


def test_named_room_by_its_words():
    s = _home()
    fit = s.check_item_fit(SOFA | {"room": "the bedroom upstairs on the 1st floor"})
    assert fit["room_name"] == "Bedroom, 1st floor" and fit["status"] == "does_not_fit"
    fit = s.check_item_fit(SOFA | {"room": "living room"})
    assert fit["room_name"] == "Living room, ground floor"


def test_unknown_room_gets_a_helpful_error():
    s = _home()
    out = s.check_item_fit(SOFA | {"room": "garage"})
    assert "error" in out and "Kitchen, ground floor" in out["error"]


def test_switch_room():
    s = _home()
    out = s.switch_room({"room": "kitchen"})
    assert out["active_room"] == "Kitchen, ground floor" and s.chat["room_id"] == "room_kitchen"
    assert "Their other rooms" in agent._context_line(s.room, s._my_rooms())
