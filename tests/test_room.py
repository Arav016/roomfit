from roomfit.geometry import Rect, rect_against_wall
from roomfit.room import Room, RoomObject, normalize_category


def test_rect_overlap_and_gap():
    a, b = Rect(0, 0, 100, 50), Rect(100, 0, 50, 50)
    assert not a.overlaps(b)  # touching edges is fine
    assert a.overlaps(b, gap=5)  # closer than the required gap
    assert a.distance_to(Rect(110, 0, 10, 10)) == 10


def test_front_zone_points_into_room():
    desk = rect_against_wall("north", offset=50, along=120, into=60, width=300, depth=400)
    zone = desk.front_zone("south", 75)
    assert zone == Rect(50, 400 - 60 - 75, 120, 75)


def test_sanitize_clamps_objects_and_infers_facing():
    room = Room(width=300, depth=300, objects=[
        RoomObject(name="Dresser", category="chest of drawers", x=280, y=-10, w=100, d=50, h=90,
                   access_clearance=60),
    ]).sanitize()
    o = room.objects[0]
    assert o.category == "dresser"
    assert o.rect.inside(room.bounds)
    assert o.facing == "north"  # used from the front and pushed against the south wall, so it faces north


def test_find_by_name_and_category(bedroom):
    assert bedroom.find("queen bed").id == "bed"
    assert bedroom.find("wardrobe").id == "wardrobe"
    assert bedroom.find("nope") is None


def test_normalize_category():
    assert normalize_category("Book-case") == "book_case"
    assert normalize_category("bookcase") == "bookshelf"
    assert normalize_category("Loveseat") == "sofa"


def test_sample_room_ids_are_stable():
    # Layout moves refer to object ids; the sample is rebuilt on every load,
    # so its ids must be the same every time or moves silently disappear.
    from roomfit.samples import sample_bedroom
    a, b = sample_bedroom(), sample_bedroom()
    assert [o.id for o in a.objects] == [o.id for o in b.objects]
    assert [o.id for o in a.openings] == [o.id for o in b.openings]
