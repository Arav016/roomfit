import time

from roomfit.fit import FitChecker, ItemSpec, apply_result, check_fit
from roomfit.room import Opening, Room, RoomObject


def test_small_desk_fits_without_moving_anything(bedroom):
    r = check_fit(bedroom, ItemSpec("Desk", 120, 60, 75, "desk"))
    assert r.status == "fits"
    assert r.placement.rect.inside(bedroom.bounds)
    # Never in the door swing
    door_zone = bedroom.openings[0].keep_clear_zone(bedroom)
    assert not r.placement.rect.overlaps(door_zone)


def test_too_tall_is_a_clear_no(bedroom):
    r = check_fit(bedroom, ItemSpec("Armoire", 100, 60, 260, "wardrobe"))
    assert r.status == "does_not_fit"
    assert "ceiling" in r.reasons[0]


def test_bigger_than_room_is_a_clear_no(bedroom):
    r = check_fit(bedroom, ItemSpec("Sectional", 500, 100, 80, "sofa"))
    assert r.status == "does_not_fit"
    assert "bigger than the room" in r.reasons[0]


def test_tall_bookshelf_never_blocks_the_window(bedroom):
    r = check_fit(bedroom, ItemSpec("Bookshelf", 80, 30, 180, "bookshelf"))
    assert r.status in ("fits", "fits_with_rearrangement")
    window = bedroom.openings[1].span_rect(bedroom, into=15)
    assert not r.placement.rect.overlaps(window)


def test_rearrangement_when_the_only_spot_is_taken():
    # A 300 x 300 room. The only wall long enough for a 180 cm dresser is taken by a
    # movable bench, and there is space for the bench elsewhere.
    room = Room(width=300, depth=300, openings=[
        Opening(id="d", kind="door", wall="south", offset=0, width=80, height=205),
    ], objects=[
        RoomObject(id="bench", name="Bench", category="bench", x=60, y=255, w=120, d=45, h=45),
        RoomObject(id="bed", name="Single bed", category="bed", x=200, y=0, w=100, d=200, h=50, movable=False),
    ]).sanitize()
    r = check_fit(room, ItemSpec("Dresser", 180, 45, 80, "dresser"))
    assert r.status == "fits_with_rearrangement", r.summary(room)
    assert [m.object_id for m in r.moves] == ["bench"]
    after = apply_result(room, r, "Dresser")
    rects = [o.rect for o in after.objects]
    for i, a in enumerate(rects):
        for b in rects[i + 1:]:
            assert not a.overlaps(b), "layout after the moves must not overlap"


def test_fixed_furniture_is_never_moved():
    room = Room(width=300, depth=300, openings=[
        Opening(id="d", kind="door", wall="south", offset=0, width=80, height=205),
    ], objects=[
        RoomObject(id="radiator", name="Radiator", category="radiator", x=60, y=280, w=120, d=20, h=60),
        RoomObject(id="bed", name="Bed", category="bed", x=200, y=0, w=100, d=200, h=50, movable=False),
    ]).sanitize()
    r = check_fit(room, ItemSpec("Wide dresser", 200, 50, 80, "dresser"))
    assert all(m.object_id != "radiator" for m in r.moves)


def test_no_spot_even_in_empty_room_explains_itself():
    room = Room(width=250, depth=250, openings=[
        Opening(kind="door", wall="south", offset=0, width=80, height=205),
        Opening(kind="door", wall="north", offset=0, width=80, height=205),
        Opening(kind="window", wall="east", offset=0, width=250, height=120, sill=60),
        Opening(kind="window", wall="west", offset=0, width=250, height=120, sill=60),
    ])
    r = check_fit(room, ItemSpec("Tall wardrobe", 200, 60, 200, "wardrobe"))
    assert r.status == "does_not_fit"
    assert any("even if every movable" in x for x in r.reasons)


def test_search_is_fast(bedroom):
    fc = FitChecker(bedroom)
    t = time.perf_counter()
    for spec in [ItemSpec("Sofa", 200, 90, 85, "sofa"), ItemSpec("Sectional", 280, 160, 85, "sofa")]:
        fc.check(spec)
    assert time.perf_counter() - t < 5


def test_no_fit_suggests_a_size_that_would(bedroom):
    from roomfit.samples import sample_bedroom
    room = sample_bedroom()
    r = check_fit(room, ItemSpec("Three-seat sofa", 210, 92, 86, "sofa"))
    assert r.status == "does_not_fit"
    assert r.max_width_as_is_cm is not None and r.max_width_as_is_cm < 210
    assert any("would fit" in x for x in r.reasons)
    # And the suggestion is honest: that width really fits as-is.
    smaller = check_fit(room, ItemSpec("Loveseat", r.max_width_as_is_cm, 92, 86, "sofa"))
    assert smaller.status == "fits"
