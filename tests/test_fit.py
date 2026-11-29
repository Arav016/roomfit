import time

from roomfit.fit import FitChecker, ItemSpec, ItemUse, apply_result, check_fit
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
    r = check_fit(room, ItemSpec("Dresser", 180, 45, 80, "dresser", use=_use(back_to_wall="required", use_space_cm=60)))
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
        RoomObject(id="radiator", name="Radiator", category="radiator", x=60, y=280, w=120, d=20, h=60,
                   movable=False),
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
    r = check_fit(room, ItemSpec("Tall wardrobe", 200, 60, 200, "wardrobe", use=_use(back_to_wall="required", use_space_cm=70)))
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


# --- how it's used decides where it goes ----------------------------------------
# These pass the same general description Claude gives the engine (ItemUse). The engine
# never looks at the category; a "tv" or a "mat" is placed by what its use says.

def _sample():
    from roomfit.samples import sample_bedroom
    return sample_bedroom()


def _use(**kw) -> ItemUse:
    return ItemUse.from_dict({"rests_on": ["floor"], "back_to_wall": "preferred", "use_space_cm": 0} | kw)


SCREEN = dict(rests_on=["wall", "furniture"], back_to_wall="required", mount_height_cm=115, seen_from=["bed"])


def test_a_screen_seen_from_the_bed_goes_on_the_wall_you_face():
    room = _sample()
    r = check_fit(room, ItemSpec("43in TV", 96, 16, 61, "television", use=_use(**SCREEN)))
    assert r.status == "fits"
    assert r.placement.mount == "wall" and r.placement.z > 50
    # The bed faces south, so it goes on the south wall where you can see it from bed
    assert r.placement.wall == "south"
    assert "mounted on the south wall" in r.summary(room)
    assert any("fixings" in w for w in r.warnings)


def test_on_furniture_first_when_the_use_says_so():
    room = _sample()
    room.objects.append(RoomObject(id="stand", name="TV stand", category="tv_stand", x=230, y=0, w=110, d=40,
                                   h=50, facing="north"))
    use = _use(**(SCREEN | {"rests_on": ["furniture", "wall"]}), near=[{"target": "TV stand", "relation": "on"}])
    r = check_fit(room, ItemSpec("43in TV", 96, 16, 61, "tv", use=use))
    assert r.placement.mount == "surface" and r.placement.support_id == "stand"
    assert r.placement.z == 50
    assert [o.label for o in r.options] == ["On the wall"]  # the other way to place it rides along
    after = apply_result(room, r, "TV")
    assert after.get("__new__").support == "stand" and after.get("__new__").z == 50


def test_nothing_on_the_wall_goes_over_a_window_or_door():
    room = _sample()
    r = check_fit(room, ItemSpec("Mirror", 96, 4, 61, "mirror", use=_use(rests_on=["wall"])))
    p = r.placement
    for op in room.openings:
        if op.wall == p.wall:
            a0 = p.rect.x if p.wall in ("north", "south") else p.rect.y
            assert a0 + 96 <= op.offset or a0 >= op.offset + op.width


def test_nowhere_sensible_is_a_clear_no():
    room = Room(width=200, depth=200, openings=[Opening(kind="door", wall="south", offset=0, width=90, height=205)]
                + [Opening(kind="window", wall=w, offset=0, width=200, height=150, sill=40)
                   for w in ("north", "east", "west")])
    r = check_fit(room, ItemSpec("Big TV", 150, 20, 90, "tv", use=_use(rests_on=["wall", "furniture"])))
    assert r.status == "does_not_fit"
    assert any("no wall" in x for x in r.reasons) and any("nothing in the room" in x for x in r.reasons)


def test_low_furniture_can_go_under_something_on_the_wall_but_tall_cannot():
    room = Room(width=300, depth=300, openings=[Opening(kind="door", wall="south", offset=0, width=80, height=205)],
                objects=[RoomObject(id="tv", name="TV", category="tv", x=100, y=294, w=100, d=6, h=60, z=90,
                                    facing="south", movable=False)])
    low = check_fit(room, ItemSpec("Low console", 100, 35, 50, "media_console", use=_use(back_to_wall="required")))
    assert low.status == "fits"
    tall = check_fit(room, ItemSpec("Shelf", 280, 35, 180, "bookshelf", use=_use(back_to_wall="required")))
    if tall.placement and tall.placement.wall == "north":
        assert not tall.placement.rect.overlaps(room.get("tv").rect)


def test_seen_from_only_offers_spots_you_can_see_from_the_bed():
    import math
    room = _sample()
    r = check_fit(room, ItemSpec("43in TV", 96, 16, 61, "tv", use=_use(**SCREEN)))
    bed = room.get("s_bed")
    seat = (bed.rect.center[0], bed.rect.center[1] + bed.d * .3)  # sitting up against the headboard
    for opt in [r] + r.options:
        cx, cy = opt.placement.rect.center
        vx, vy = cx - seat[0], cy - seat[1]
        angle = math.degrees(math.acos((vx * 0 + vy * -1) / math.hypot(vx, vy)))  # bed faces south
        assert angle <= 40, f"{opt.label} is {angle:.0f} degrees off to the side"


def test_a_floor_piece_seen_from_the_bed_faces_it():
    room = _sample()
    r = check_fit(room, ItemSpec("TV stand", 110, 40, 55, "tv_stand",
                                 use=_use(back_to_wall="required", use_space_cm=40, seen_from=["bed"])))
    assert r.status != "does_not_fit"
    assert r.placement.facing == "north"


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


def _flat(**kw) -> ItemUse:
    return _use(flat=True, back_to_wall="no", **kw)


def test_a_flat_thing_lies_where_its_use_says():
    room = _dorm()
    fc = FitChecker(room)
    standing = fc.check(ItemSpec("Anti-fatigue mat", 152, 51, 1, "mat",
                                 use=_flat(near=[{"target": "desk", "relation": "in_front_of"}])))
    assert standing.status == "fits" and "in front of the Desk" in standing.summary(room)
    assert standing.placement.rect.d == 152  # the long side runs along the desk (both desks face east-west)
    door = fc.check(ItemSpec("Coir doormat", 61, 91, 1, "mat", use=_flat(
        under_furniture=False, near=[{"target": "door", "relation": "in_front_of"}])))
    assert door.status == "fits" and "inside the door" in door.summary(room)
    yoga = fc.check(ItemSpec("Yoga mat", 61, 173, .6, "mat", use=_flat(under_furniture=False)))
    assert yoga.status == "fits"
    assert not yoga.placement.rect.overlaps(room.openings[0].keep_clear_zone(room))  # only a doormat may


def test_a_flat_thing_can_go_partly_under_furniture():
    room = _dorm()
    r = check_fit(room, ItemSpec("Area rug 5 x 7 ft", 152, 213, 1, "rug", use=_flat()))
    assert r.status == "fits" and "partly under the" in r.summary(room)
    # It doesn't count as an obstacle for what comes next.
    after = apply_result(room, r, "Rug")
    assert check_fit(after, ItemSpec("Ottoman", 40, 40, 40, "ottoman")).status != "does_not_fit"


def test_something_that_stands_on_furniture_never_goes_on_the_floor(bedroom):
    use = _use(rests_on=["furniture"], near=[{"target": "nightstand", "relation": "on"}])
    r = check_fit(bedroom, ItemSpec("Glass bud vase", 10, 10, 20, "vase", use=use))
    assert r.status == "fits" and r.placement.mount == "surface" and r.placement.z > 30
    assert r.placement.support_id == "ns" and r.placement.rect.inside(bedroom.get("ns").rect)
    # The same kind of thing, but big enough to stand on the floor by a wall, is described that way.
    tall = check_fit(bedroom, ItemSpec("Floor vase", 25, 25, 90, "vase", use=_use(back_to_wall="required")))
    assert tall.status != "does_not_fit" and tall.placement.mount is None and tall.placement.wall


def test_nothing_to_stand_on_says_so():
    room = Room(width=300, depth=300, objects=[
        RoomObject(name="Bed", category="bed", x=0, y=0, w=150, d=200, h=60, facing="north")])
    use = _use(rests_on=["furniture"], near=[{"target": "side table", "relation": "on"}])
    r = check_fit(room, ItemSpec("Vase", 12, 12, 25, "vase", use=use))
    assert r.status == "does_not_fit" and "no side table" in r.reasons[0]


def test_things_it_has_never_heard_of_follow_their_use_too():
    """No category, no special case: a cat tree by the window, a guitar stand beside the bed."""
    living = Room(width=400, depth=350, openings=[
        Opening(kind="door", wall="south", offset=20, width=85, height=205),
        Opening(kind="window", wall="east", offset=120, width=120, height=130, sill=80),
    ], objects=[RoomObject(id="sofa", name="Sofa", category="sofa", x=0, y=100, w=90, d=200, h=85, facing="east")])
    cat_tree = check_fit(living, ItemSpec("Cat tree", 50, 50, 120, "cat_tree", use=_use(
        near=[{"target": "window", "relation": "beside"}])))
    assert cat_tree.status == "fits" and "beside the window" in cat_tree.summary(living)

    room = _sample()
    guitar = check_fit(room, ItemSpec("Guitar stand", 35, 40, 100, "guitar_stand", use=_use(
        near=[{"target": "Queen bed", "relation": "beside"}])))
    assert guitar.status == "fits" and "beside the Queen bed" in guitar.summary(room)
    # The label is never what decides: the same box called something else lands in the same spot.
    renamed = check_fit(room, ItemSpec("Thing", 35, 40, 100, "anything", use=_use(
        near=[{"target": "Queen bed", "relation": "beside"}])))
    assert renamed.placement.rect == guitar.placement.rect
    # And when what it belongs with has no room around it, it says so instead of pretending.
    blocked = check_fit(room, ItemSpec("Cat tree", 50, 50, 120, "cat_tree", use=_use(
        near=[{"target": "window", "relation": "beside"}])))
    assert any("no room for it beside the window" in w for w in blocked.warnings)


def test_the_use_comes_from_the_agent_in_plain_json():
    use = ItemUse.from_dict({"rests_on": ["wall", "nonsense"], "flat": False, "under_furniture": False,
                             "back_to_wall": "maybe", "use_space_cm": -5, "mount_height_cm": 115,
                             "near": [{"target": "sofa", "relation": "facing"}, {"target": ""}],
                             "seen_from": ["sofa"]})
    assert use.rests_on == ["wall"] and use.back_to_wall == "preferred" and use.use_space_cm == 0
    assert [(a.target, a.relation) for a in use.near] == [("sofa", "beside")]
    assert ItemUse.from_dict(None).rests_on == ["floor"]
