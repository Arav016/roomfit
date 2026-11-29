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


# --- TVs and other wall items -------------------------------------------------

def _sample():
    from roomfit.samples import sample_bedroom
    return sample_bedroom()


def test_tv_is_never_put_on_the_floor():
    room = _sample()
    r = check_fit(room, ItemSpec("43in TV", 96, 16, 61, "television"))
    assert r.status == "fits"
    assert r.placement.mount == "wall" and r.placement.z > 50
    # The bed faces south, so the TV goes on the south wall where you can see it from bed
    assert r.placement.wall == "south"
    assert "mounted on the south wall" in r.summary(room)
    assert any("wall mount" in w for w in r.warnings)


def test_tv_prefers_an_existing_tv_stand():
    from roomfit.room import RoomObject
    room = _sample()
    room.objects.append(RoomObject(id="stand", name="TV stand", category="tv_stand", x=230, y=0, w=110, d=40,
                                   h=50, facing="north"))
    r = check_fit(room, ItemSpec("43in TV", 96, 16, 61, "tv"))
    assert r.placement.mount == "surface" and r.placement.support_id == "stand"
    assert r.placement.z == 50
    after = apply_result(room, r, "TV")
    assert after.get("__new__").support == "stand" and after.get("__new__").z == 50


def test_tv_never_goes_over_a_window_or_door():
    room = _sample()
    r = check_fit(room, ItemSpec("43in TV", 96, 16, 61, "tv"))
    p = r.placement
    for op in room.openings:
        if op.wall == p.wall:
            a0 = p.rect.x if p.wall in ("north", "south") else p.rect.y
            span = (a0, a0 + 96)
            assert span[1] <= op.offset or span[0] >= op.offset + op.width


def test_tv_with_nowhere_sensible_is_a_clear_no():
    room = Room(width=200, depth=200, openings=[Opening(kind="door", wall="south", offset=0, width=90, height=205)]
                + [Opening(kind="window", wall=w, offset=0, width=200, height=150, sill=40)
                   for w in ("north", "east", "west")])
    r = check_fit(room, ItemSpec("Big TV", 150, 20, 90, "tv"))
    assert r.status == "does_not_fit"
    assert "floor" in r.reasons[0]


def test_low_furniture_can_go_under_a_mounted_tv_but_tall_cannot():
    from roomfit.room import RoomObject
    room = Room(width=300, depth=300, openings=[Opening(kind="door", wall="south", offset=0, width=80, height=205)],
                objects=[RoomObject(id="tv", name="TV", category="tv", x=100, y=294, w=100, d=6, h=60, z=90,
                                    facing="south", movable=False)])
    low = check_fit(room, ItemSpec("Low console", 100, 35, 50, "media_console"))
    assert low.status == "fits"
    tall = check_fit(room, ItemSpec("Shelf", 280, 35, 180, "bookshelf"))
    if tall.placement and tall.placement.wall == "north":
        assert not tall.placement.rect.overlaps(room.get("tv").rect)


def test_tv_is_only_offered_where_you_can_watch_it_from_bed():
    import math
    room = _sample()
    r = check_fit(room, ItemSpec("43in TV", 96, 16, 61, "tv"))
    bed = room.get("s_bed")
    seat = (bed.rect.center[0], bed.rect.center[1] + bed.d * .3)  # sitting up against the headboard
    for opt in [r] + r.options:
        cx, cy = opt.placement.rect.center
        vx, vy = cx - seat[0], cy - seat[1]
        angle = math.degrees(math.acos((vx * 0 + vy * -1) / math.hypot(vx, vy)))  # bed faces south
        assert angle <= 40, f"{opt.label} is {angle:.0f} degrees off to the side"
        assert opt.placement.wall != "east" and opt.placement.wall != "west"


def test_tv_offers_more_than_one_way_to_place_it():
    room = _sample()
    r = check_fit(room, ItemSpec("43in TV", 96, 16, 61, "tv"))
    labels = [r.label] + [o.label for o in r.options]
    assert "Mounted on the wall" in labels and "On a new TV stand" in labels
    stand_opt = next(o for o in [r] + r.options if o.companion)
    stand, where = stand_opt.companion
    assert stand.width >= 80 and where.facing == "north"  # it faces the bed
    after = apply_result(room, stand_opt, "TV")
    assert after.get("__new__").support == "__new_stand__" and after.get("__new__").z == stand.height
    d = r.to_dict(room)
    assert d["options"] and d["options"][0]["label"]


def test_a_tv_stand_on_its_own_must_face_the_bed():
    room = _sample()
    r = check_fit(room, ItemSpec("TV stand", 110, 40, 55, "tv_stand"))
    assert r.status != "does_not_fit"
    assert r.placement.facing == "north"


# --- rugs, mats and things that go on furniture -------------------------------

def _dorm() -> Room:
    """Two beds, two desks with chairs, a wardrobe: a typical shared dorm room."""
    return Room(width=290, depth=395, openings=[
        Opening(id="d", kind="door", wall="south", offset=35, width=90, height=205),
        Opening(id="w", kind="window", wall="north", offset=95, width=100, sill=90),
    ], objects=[
        RoomObject(id="wr", name="Wardrobe", category="wardrobe", x=160, y=0, w=130, d=55, h=200, facing="north",
                   movable=False),
        RoomObject(id="dw", name="Desk west", category="desk", x=0, y=85, w=60, d=110, h=75, facing="east"),
        RoomObject(id="cw", name="Chair west", category="chair", x=60, y=105, w=45, d=45, h=85, facing="west"),
        RoomObject(id="bw", name="Bed west", category="bed", x=0, y=204, w=97, d=191, h=60, facing="east"),
        RoomObject(id="be", name="Bed east", category="bed", x=193, y=204, w=97, d=191, h=60, facing="west"),
        RoomObject(id="de", name="Desk east", category="desk", x=230, y=75, w=60, d=110, h=75, facing="west"),
    ])


def test_a_mat_lies_where_it_is_used_not_like_a_cabinet():
    room = _dorm()
    fc = FitChecker(room)
    standing = fc.check(ItemSpec("Anti-fatigue comfort mat", 152, 51, 1, "mat"))
    assert standing.status == "fits" and "in front of the Desk" in standing.summary(room)
    assert standing.placement.rect.d == 152  # the long side runs along the desk (both desks face east-west)
    chair = fc.check(ItemSpec("Office chair mat", 90, 120, .5, "mat", purpose="chair mat"))
    assert chair.status == "fits" and "under the desk chair" in chair.summary(room)
    door = fc.check(ItemSpec("Coir doormat", 61, 91, 1, "mat", purpose="doormat"))
    assert door.status == "fits" and "inside the door" in door.summary(room)
    yoga = fc.check(ItemSpec("Yoga mat", 61, 173, .6, "mat", purpose="yoga mat"))
    assert yoga.status == "fits"
    for r in (chair, yoga):  # only a doormat may lie where the door swings
        assert not r.placement.rect.overlaps(room.openings[0].keep_clear_zone(room))


def test_a_rug_can_go_partly_under_furniture():
    room = _dorm()
    r = check_fit(room, ItemSpec("Area rug 5 x 7 ft", 152, 213, 1, "rug"))
    assert r.status == "fits" and "partly under the" in r.summary(room)
    # It doesn't count as an obstacle for what comes next.
    after = apply_result(room, r, "Rug")
    assert check_fit(after, ItemSpec("Ottoman", 40, 40, 40, "ottoman")).status != "does_not_fit"


def test_a_vase_goes_on_furniture_not_the_floor(bedroom):
    r = check_fit(bedroom, ItemSpec("Glass bud vase with roses", 10, 10, 20, "vase"))
    assert r.status == "fits" and r.placement.mount == "surface" and r.placement.z > 30
    assert r.placement.rect.inside(bedroom.get(r.placement.support_id).rect)
    lamp = check_fit(bedroom, ItemSpec("Table lamp", 25, 25, 45, "table_lamp"))
    assert lamp.placement.mount == "surface"
    # A floor vase is a different thing: it stands on the floor, by a wall.
    tall = check_fit(bedroom, ItemSpec("Floor vase", 25, 25, 90, "vase"))
    assert tall.status != "does_not_fit" and tall.placement.mount is None and tall.placement.wall


def test_a_vase_with_nowhere_to_stand_says_so():
    room = Room(width=300, depth=300, objects=[
        RoomObject(name="Bed", category="bed", x=0, y=0, w=150, d=200, h=60, facing="north")])
    r = check_fit(room, ItemSpec("Vase", 12, 12, 25, "vase"))
    assert r.status == "does_not_fit" and "table, dresser or shelf" in r.reasons[0]
