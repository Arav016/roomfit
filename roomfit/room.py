"""The room model: a top-down plan with walls, openings and furniture boxes.

This is the "3D model" the agent reasons over. Every object is a box: a
floor footprint plus a height. That is coarser than a photogrammetry mesh,
but it is all you need to answer "will this sofa fit?", and the browser
viewer renders it in 3D.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from .geometry import OPPOSITE, Rect, Wall, rect_against_wall

# Parts of the building (alcove walls, partitions, pillars) that the scan marks as "structure". They never move.
STRUCTURE = "structure"

# Floor kept clear in front of a piece whose use space nobody measured (rooms scanned before
# scans recorded it): anything with a front gets a modest strip, so nothing is pushed right up against it.
FALLBACK_USE_SPACE_CM = 45.0


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def normalize_category(raw: str) -> str:
    c = raw.strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "couch": "sofa", "loveseat": "sofa", "sectional": "sofa",
        "bookcase": "bookshelf", "shelves": "bookshelf", "shelving": "bookshelf",
        "night_stand": "nightstand", "bedside_table": "nightstand",
        "tv_unit": "tv_stand", "tv_console": "media_console",
        "armoire": "wardrobe", "chest_of_drawers": "dresser",
        "office_chair": "chair", "desk_chair": "chair", "armchair": "chair",
        "computer_desk": "desk", "writing_desk": "desk",
        "television": "tv", "smart_tv": "tv", "tv_set": "tv", "flat_screen_tv": "tv", "led_tv": "tv",
        "oled_tv": "tv", "4k_tv": "tv", "monitor_tv": "tv", "wall_mirror": "mirror", "floating_shelves": "floating_shelf",
        "partition": "structure", "partition_wall": "structure", "half_wall": "structure", "pillar": "structure",
        "column": "structure", "wall": "structure", "wall_section": "structure", "alcove": "structure",
        "area_rug": "rug", "runner": "rug", "runner_rug": "rug", "rug_runner": "rug", "carpet": "rug",
        "doormat": "mat", "door_mat": "mat", "floor_mat": "mat", "bath_mat": "mat", "kitchen_mat": "mat",
        "anti_fatigue_mat": "mat", "standing_mat": "mat", "standing_desk_mat": "mat", "yoga_mat": "mat",
        "exercise_mat": "mat", "chair_mat": "mat", "office_chair_mat": "mat", "play_mat": "mat", "mats": "mat",
        "rugs": "rug", "flower_vase": "vase", "vases": "vase", "flowers": "vase", "bouquet": "vase",
        "floral_arrangement": "vase", "artificial_flowers": "vase", "faux_flowers": "vase",
        "desk_lamp": "table_lamp", "bedside_lamp": "table_lamp", "potted_plant": "plant", "houseplant": "plant",
        "faux_plant": "plant", "artificial_plant": "plant", "plants": "plant", "candles": "candle",
        "candle_holder": "candle", "photo_frame": "picture_frame", "computer_monitor": "monitor",
        "decoration": "decor", "home_decor": "decor", "table_decor": "decor", "ornament": "decor",
        "figurine": "decor", "statue": "sculpture", "bookends": "decor",
    }
    return aliases.get(c, c)


class Opening(BaseModel):
    """A door, window or open doorway set into a wall."""

    id: str = Field(default_factory=lambda: new_id("open"))
    kind: Literal["door", "window", "opening"]
    wall: Wall
    offset: float = Field(ge=0, description="cm from the wall's low end to the opening's near edge")
    width: float = Field(gt=0)
    height: float = Field(default=0, ge=0, description="cm; door height or window height")
    sill: float = Field(default=0, ge=0, description="window sill height above floor, cm")
    swing: float | None = Field(default=None, description="door swing depth into room, cm; 0 for sliding")
    label: str = ""

    def keep_clear_zone(self, room: Room) -> Rect | None:
        """Floor that must stay empty so the door can open and you can walk through."""
        if self.kind == "window":
            return None
        depth = self.width if self.swing is None else self.swing
        depth = max(depth, 60.0 if self.kind == "door" else 50.0)
        return rect_against_wall(self.wall, self.offset, self.width, depth, room.width, room.depth)

    def span_rect(self, room: Room, into: float = 1.0) -> Rect:
        return rect_against_wall(self.wall, self.offset, self.width, into, room.width, room.depth)


class RoomObject(BaseModel):
    """A piece of furniture, or a fixture, as a box."""

    id: str = Field(default_factory=lambda: new_id("obj"))
    name: str
    category: str = "other"
    x: float
    y: float
    w: float = Field(gt=0, description="footprint extent along x, cm")
    d: float = Field(gt=0, description="footprint extent along y, cm")
    h: float = Field(gt=0, description="height, cm")
    facing: Wall | None = Field(default=None, description="direction the usable front faces")
    movable: bool = True
    z: float = Field(default=0, ge=0, description="height of the bottom above the floor, cm (wall-mounted or on furniture)")
    support: str | None = Field(default=None, description="id of the furniture this stands on, if any")
    access_clearance: float | None = None
    confidence: float = Field(default=0.6, ge=0, le=1)
    notes: str = ""

    @field_validator("category")
    @classmethod
    def _norm_cat(cls, v: str) -> str:
        return normalize_category(v)

    @property
    def rect(self) -> Rect:
        return Rect(self.x, self.y, self.w, self.d)

    @property
    def clearance(self) -> float:
        """Free floor needed in front of it to use it (open drawers, sit, pull out a chair)."""
        if self.access_clearance is not None:
            return self.access_clearance
        return FALLBACK_USE_SPACE_CM if self.facing else 0.0

    def access_zone(self) -> Rect | None:
        return self.rect.front_zone(self.facing, self.clearance)


class Room(BaseModel):
    id: str = Field(default_factory=lambda: new_id("room"))
    name: str = "My room"
    width: float = Field(gt=0, description="extent along x (west to east), cm")
    depth: float = Field(gt=0, description="extent along y (south to north), cm")
    height: float = Field(default=250, gt=0, description="ceiling height, cm")
    objects: list[RoomObject] = Field(default_factory=list)
    openings: list[Opening] = Field(default_factory=list)
    source: Literal["video", "manual", "demo"] = "manual"
    # Who may see this room: the private owner id from the visitor's cookie.
    # None only for the built-in sample room, which everyone shares read-only.
    owner: str | None = None
    scale_note: str = ""
    uncertainty_cm: float = Field(default=10, ge=0, description="rough +/- error of measurements")
    notes: str = ""
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def bounds(self) -> Rect:
        return Rect(0.0, 0.0, self.width, self.depth)

    def public(self) -> dict:
        """The room as sent to a browser: never includes the owner id."""
        return self.model_dump(exclude={"owner"})

    def get(self, object_id: str) -> RoomObject | None:
        return next((o for o in self.objects if o.id == object_id), None)

    def find(self, ref: str) -> RoomObject | None:
        """Look an object up by id, or by a case-insensitive name match."""
        hit = self.get(ref)
        if hit:
            return hit
        ref_l = ref.strip().lower()
        for o in self.objects:
            if o.name.lower() == ref_l:
                return o
        for o in self.objects:
            if ref_l in o.name.lower() or ref_l == o.category:
                return o
        return None

    def doors(self) -> list[Opening]:
        return [o for o in self.openings if o.kind in ("door", "opening")]

    def windows(self) -> list[Opening]:
        return [o for o in self.openings if o.kind == "window"]

    def sanitize(self) -> Room:
        """Clamp everything into the room so downstream geometry is sane.

        Vision estimates are noisy. Objects can come back hanging through a
        wall, or with a facing that points into the wall behind them.
        """
        for o in self.objects:
            o.w = min(o.w, self.width)
            o.d = min(o.d, self.depth)
            o.h = min(o.h, self.height)
            o.x = min(max(o.x, 0.0), self.width - o.w)
            o.y = min(max(o.y, 0.0), self.depth - o.d)
            if o.category == STRUCTURE:
                o.movable = False
            if o.facing is None and (o.access_clearance or 0) > 0:
                walls = o.rect.touches_wall(self.bounds, tol=8)
                if walls:
                    o.facing = OPPOSITE[walls[0]]
        for op in self.openings:
            wall_len = self.width if op.wall in ("north", "south") else self.depth
            op.width = min(op.width, wall_len)
            op.offset = min(max(op.offset, 0.0), wall_len - op.width)
        return self

    def summary(self) -> dict:
        """A compact description for the LLM and for humans."""
        return {
            "room_id": self.id,
            "name": self.name,
            "size_cm": {"width_x": round(self.width), "depth_y": round(self.depth), "ceiling": round(self.height)},
            "floor_area_m2": round(self.width * self.depth / 10000, 2),
            "measurement_uncertainty_cm": self.uncertainty_cm,
            "coordinate_system": "origin at south-west corner; x grows east, y grows north; cm",
            "openings": [
                {
                    "id": op.id, "kind": op.kind, "wall": op.wall, "offset": round(op.offset),
                    "width": round(op.width), **({"sill": round(op.sill)} if op.kind == "window" else {}),
                    **({"label": op.label} if op.label else {}),
                }
                for op in self.openings
            ],
            "objects": [
                {
                    "id": o.id, "name": o.name, "category": o.category,
                    "footprint": o.rect.as_dict(), "height": round(o.h),
                    "movable": o.movable, **({"facing": o.facing} if o.facing else {}),
                }
                for o in self.objects
            ],
            "free_floor_m2": round(self.free_floor_area() / 10000, 2),
            "notes": self.notes,
        }

    def free_floor_area(self) -> float:
        # Objects should not overlap once sanitized, so a plain sum is close enough.
        used = sum(o.rect.area for o in self.objects)
        return max(self.width * self.depth - used, 0.0)
