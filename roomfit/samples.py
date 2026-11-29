"""A sample room, so you can try the agent before scanning your own."""

from __future__ import annotations

from .room import Opening, Room, RoomObject

# The one shared room. Everyone can see it; nobody can change it (editing it
# through the agent gives you your own private copy).
SAMPLE_ID = "sample"


def sample_bedroom() -> Room:
    # Fixed ids matter: layouts say "move s_armchair", and the 3D view must find the
    # same piece every time the sample is loaded.
    return Room(
        id=SAMPLE_ID,
        name="Sample bedroom",
        created_at="2026-11-28T00:00:00+00:00",
        width=360,
        depth=420,
        height=250,
        source="demo",
        uncertainty_cm=10,
        scale_note="Hand-made sample room, not a scan.",
        openings=[
            Opening(id="s_door", kind="door", wall="south", offset=15, width=82, height=205, label="Entrance"),
            Opening(id="s_window", kind="window", wall="north", offset=105, width=150, height=130, sill=90),
            Opening(id="s_closet", kind="door", wall="east", offset=200, width=100, height=205, swing=0, label="Closet (sliding)"),
        ],
        objects=[
            RoomObject(id="s_bed", name="Queen bed", category="bed", x=104, y=217, w=152, d=203, h=60, facing="south"),
            RoomObject(id="s_nightstand", name="Nightstand", category="nightstand", x=55, y=375, w=45, d=45, h=55),
            RoomObject(id="s_nightstand2", name="Nightstand 2", category="nightstand", x=260, y=375, w=45, d=45, h=55),
            RoomObject(id="s_dresser", name="Dresser", category="dresser", x=320, y=30, w=40, d=120, h=85, facing="west"),
            RoomObject(id="s_armchair", name="Armchair", category="chair", x=130, y=10, w=75, d=75, h=85),
            RoomObject(id="s_basket", name="Laundry basket", category="basket", x=0, y=120, w=45, d=35, h=55),
            RoomObject(id="s_radiator", name="Radiator", category="radiator", x=0, y=230, w=12, d=100, h=60, movable=False),
        ],
    ).sanitize()
