"""Will it fit? A deterministic placement and rearrangement search.

The LLM never decides whether something fits. This module does, and the
agent reports what it found. For a product with dimensions W x D x H it:

1. Tries every placement against each wall (5 cm steps), and free-standing
   placements for items that don't need a wall, in both orientations.
2. Rejects placements that overlap furniture, sit in a door's swing, block a
   window with something taller than the sill, leave no room to use the item,
   block another item's drawers or doors, or cut off walking routes from the
   door (checked on a 5 cm occupancy grid with a 60 cm walkway).
3. If nothing works, tries moving one movable item, then two, somewhere else.
4. If that fails too, explains why: too tall, too big for any wall, or the
   space is taken by things that can't move.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Callable, Literal

import cv2
import numpy as np

from .geometry import OPPOSITE, WALLS, Rect, Wall, rect_against_wall, wall_length
from .room import (CENTRE_SURFACES, DEFAULT_ACCESS_CLEARANCE, FIXED_CATEGORIES, FLOOR_COVERINGS, SURFACE_PREFS,
                   SURFACES, TABLETOP_CATEGORIES, TV_SURFACES, WALL_CATEGORIES, WALL_MOUNT_CATEGORIES, Room,
                   RoomObject, is_tabletop, normalize_category)

FitStatus = Literal["fits", "fits_with_rearrangement", "does_not_fit"]

FACE_VEC: dict[str, tuple[float, float]] = {"north": (0, 1), "south": (0, -1), "east": (1, 0), "west": (-1, 0)}
VIEW_CONE = math.cos(math.radians(40))  # a screen within 40 degrees of where you look is comfortable
TV_STAND_CATEGORIES = {"tv_stand", "media_console"}

GRID = 5.0  # cm per occupancy cell
STEP = 5.0  # cm between candidate positions
OBJECT_GAP = 2.0  # cm kept between furniture pieces
MAX_VALIDATE = 250  # candidates checked for walkway connectivity, per search


@dataclass
class ItemSpec:
    """The thing we want to buy, reduced to a box."""

    name: str
    width: float  # side-to-side, cm
    depth: float  # front-to-back, cm
    height: float
    category: str = "other"
    needs_wall: bool | None = None
    front_clearance: float | None = None
    # What it's for, in the shopper's words ("chair mat for my desk"): decides where a mat goes.
    purpose: str = ""
    # Extra rule a placement must pass (e.g. a TV stand must face the bed). Not applied to moved furniture.
    placement_filter: Callable[["Placement"], bool] | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        self.category = normalize_category(self.category)
        if self.needs_wall is None:
            # A floor vase, floor lamp or big plant stands by a wall or in a corner, not mid-floor.
            self.needs_wall = self.category in WALL_CATEGORIES or self.category in TABLETOP_CATEGORIES
        if self.front_clearance is None:
            self.front_clearance = float(DEFAULT_ACCESS_CLEARANCE.get(self.category, 0))


@dataclass
class Placement:
    rect: Rect
    facing: Wall | None
    wall: Wall | None
    score: float
    z: float = 0.0  # height of the bottom above the floor, cm
    mount: str | None = None  # None (on the floor), "wall", or "surface"
    support_id: str | None = None
    support_name: str | None = None
    spare: float | None = None  # free space either side, for wall and surface placements
    where: str | None = None  # a plain description that beats the generic one ("in front of the desk")

    def to_dict(self) -> dict:
        d = {"footprint": self.rect.as_dict(), "facing": self.facing, "against_wall": self.wall}
        if self.where:
            d["where"] = self.where
        if self.mount:
            d |= {"mount": self.mount, "elevation_cm": round(self.z), "on": self.support_name}
        return d


@dataclass
class Move:
    object_id: str
    name: str
    old: Rect
    new: Placement

    def describe(self, room: Room) -> str:
        new = self.new.rect
        old_walls = self.old.touches_wall(room.bounds)
        same_shape = abs(new.w - self.old.w) < 1 and abs(new.d - self.old.d) < 1
        moved = math.hypot(new.x - self.old.x, new.y - self.old.y)
        if self.new.wall and self.new.wall in old_walls and same_shape and moved <= 120:
            dx, dy = new.x - self.old.x, new.y - self.old.y
            if abs(dx) >= abs(dy):
                dist, direction = abs(dx), "east" if dx > 0 else "west"
            else:
                dist, direction = abs(dy), "north" if dy > 0 else "south"
            return f"slide the {self.name} about {dist:.0f} cm {direction} along the {self.new.wall} wall"
        return f"move the {self.name} to {describe_location(self.new, room)}"

    def to_dict(self) -> dict:
        return {"object_id": self.object_id, "name": self.name, "from": self.old.as_dict(), "to": self.new.to_dict()}


@dataclass
class FitResult:
    item: ItemSpec
    status: FitStatus
    placement: Placement | None = None
    moves: list[Move] = field(default_factory=list)
    spare_cm: float | None = None
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # Widest version of this item (same depth and height) that would fit with nothing moved.
    max_width_as_is_cm: float | None = None
    # For items with several sensible spots (TVs): a short name for this option, and the others.
    label: str | None = None
    options: list["FitResult"] = field(default_factory=list)
    # Something else you'd need to buy for this option, and where it goes (a TV stand).
    companion: tuple[ItemSpec, Placement] | None = None

    def summary(self, room: Room) -> str:
        if self.status == "does_not_fit":
            return "Does not fit: " + "; ".join(self.reasons)
        where = describe_location(self.placement, room)
        if self.companion:
            stand, sp = self.companion
            where = f"on a TV stand you'd add (at least {stand.width:.0f} cm wide), {describe_location(sp, room)}"
        if self.status == "fits":
            return f"Fits {where}" + (f" with about {self.spare_cm:.0f} cm to spare" if self.spare_cm is not None else "")
        moves = ", and ".join(m.describe(room) for m in self.moves)
        return f"Fits {where} if you {moves}"

    def to_dict(self, room: Room) -> dict:
        return {
            "status": self.status,
            "summary": self.summary(room),
            "placement": self.placement.to_dict() if self.placement else None,
            "moves": [m.to_dict() | {"instruction": m.describe(room)} for m in self.moves],
            "spare_cm": None if self.spare_cm is None else round(self.spare_cm),
            "reasons": self.reasons,
            "warnings": self.warnings,
            "max_width_that_fits_as_is_cm": None if self.max_width_as_is_cm is None
            else round(self.max_width_as_is_cm),
            "label": self.label,
            "options": [o.to_dict(room) for o in self.options],
            "companion": None if not self.companion else {
                "item": self.companion[0].name, "category": self.companion[0].category,
                "min_width_cm": round(self.companion[0].width), "depth_cm": round(self.companion[0].depth),
                "height_cm": round(self.companion[0].height), "placement": self.companion[1].to_dict()},
        }


def describe_location(p: Placement | None, room: Room) -> str:
    if p is None:
        return "nowhere"
    if p.where:
        return p.where
    if p.mount == "surface":
        return f"on top of the {p.support_name}"
    cx, cy = p.rect.center
    if p.wall:
        along = cx if p.wall in ("north", "south") else cy
        length = wall_length(p.wall, room.width, room.depth)
        third = "middle" if length / 3 <= along <= 2 * length / 3 else (
            ("west end" if along < length / 3 else "east end") if p.wall in ("north", "south")
            else ("south end" if along < length / 3 else "north end"))
        if p.mount == "wall":
            return f"mounted on the {p.wall} wall ({third}), bottom edge {p.z:.0f} cm above the floor"
        return f"against the {p.wall} wall ({third})"
    ns = "north" if cy > room.depth * 0.6 else "south" if cy < room.depth * 0.4 else ""
    ew = "east" if cx > room.width * 0.6 else "west" if cx < room.width * 0.4 else ""
    zone = f"{ns}{'-' if ns and ew else ''}{ew}".strip("-")
    return f"free-standing in the {zone + ' part of the' if zone else 'middle of the'} room"


# ---------------------------------------------------------------------------
# Scene: the room with some objects possibly removed or relocated
# ---------------------------------------------------------------------------


@dataclass
class Scene:
    room: Room
    # object id -> (rect, facing). Objects absent from here are "lifted" (being moved).
    placed: dict[str, tuple[Rect, Wall | None]]
    extra: list[tuple[str, Rect, Wall | None, float]] = field(default_factory=list)  # new items: name, rect, facing, clearance
    # Things off the floor (wall-mounted, or standing on furniture): footprint and bottom height.
    elevated: list[tuple[Rect, float]] = field(default_factory=list)

    @classmethod
    def of(cls, room: Room) -> Scene:
        # Rugs and mats are floor, not obstacles: furniture stands on them.
        return cls(room, {o.id: (o.rect, o.facing) for o in room.objects
                          if o.z <= 0 and o.category not in FLOOR_COVERINGS},
                   elevated=[(o.rect, o.z) for o in room.objects if o.z > 0])

    def copy(self) -> Scene:
        return Scene(self.room, dict(self.placed), list(self.extra), list(self.elevated))

    def obstacles(self) -> list[Rect]:
        return [r for r, _ in self.placed.values()] + [r for _, r, _, _ in self.extra]

    def access_zones(self) -> list[Rect]:
        zones = []
        for oid, (rect, facing) in self.placed.items():
            obj = self.room.get(oid)
            if obj is None:
                continue
            z = rect.front_zone(facing, obj.clearance)
            if z is not None and (z := z.clip(self.room.bounds)) is not None:
                zones.append(z)
        for _, rect, facing, clr in self.extra:
            z = rect.front_zone(facing, clr)
            if z is not None and (z := z.clip(self.room.bounds)) is not None:
                zones.append(z)
        return zones

    def door_zones(self) -> list[Rect]:
        return [z for op in self.room.doors() if (z := op.keep_clear_zone(self.room)) is not None]


def _overlap_area(a: Rect, b: Rect) -> float:
    return max(min(a.x2, b.x2) - max(a.x, b.x), 0) * max(min(a.y2, b.y2) - max(a.y, b.y), 0)


def _is_free(scene: Scene, rect: Rect, facing: Wall | None, clearance: float, height: float) -> bool:
    """Static checks for one footprint (no walkway connectivity yet)."""
    room = scene.room
    if not rect.inside(room.bounds):
        return False
    for ob in scene.obstacles():
        if rect.overlaps(ob, gap=OBJECT_GAP):
            return False
    for dz in scene.door_zones():
        if rect.overlaps(dz):
            return False
    for er, ez in scene.elevated:  # fine underneath a wall-mounted TV, if it's low enough
        if height > ez - 2 and rect.overlaps(er):
            return False
    for az in scene.access_zones():
        if rect.overlaps(az):
            return False
    # Tall things can't stand in front of a window.
    for win in room.windows():
        if height > win.sill + 5 and rect.overlaps(win.span_rect(room, into=15)):
            return False
    # Our own front zone must be on the floor and empty.
    zone = rect.front_zone(facing, clearance)
    if zone is not None:
        if not zone.inside(room.bounds):
            return False
        for ob in scene.obstacles():
            if zone.overlaps(ob):
                return False
    return True


def _candidates(room: Room, w: float, d: float, needs_wall: bool, category: str) -> list[Placement]:
    """Every footprint worth trying for a w x d item, scored, best first."""
    out: list[Placement] = []
    door_centers = [op.span_rect(room).center for op in room.doors()]

    def door_dist(r: Rect) -> float:
        if not door_centers:
            return 300.0
        cx, cy = r.center
        return min(math.hypot(cx - dx, cy - dy) for dx, dy in door_centers)

    orientations = [(w, d, 0.0)]
    if category == "bed" and abs(w - d) > 1:
        orientations.append((d, w, -15.0))  # long side against the wall: allowed, less ideal

    for wall in WALLS:
        length = wall_length(wall, room.width, room.depth)
        for along, into, penalty in orientations:
            if along > length + 1e-6:
                continue
            steps = int((length - along) // STEP)
            offsets = [i * STEP for i in range(steps + 1)]
            if length - along - (offsets[-1] if offsets else 0) > 1e-6:
                offsets.append(length - along)  # flush against the far corner too
            for off in offsets:
                r = rect_against_wall(wall, off, along, into, room.width, room.depth)
                corner = off < 1 or abs(off + along - length) < 1
                score = 100 + penalty + (12 if corner else 0) + min(door_dist(r), 300) * 0.05
                out.append(Placement(r, OPPOSITE[wall], wall, score))

    if not needs_wall:
        for fw, fd in {(w, d), (d, w)}:
            ys = np.arange(0, room.depth - fd + 1e-6, STEP * 2)
            xs = np.arange(0, room.width - fw + 1e-6, STEP * 2)
            for y in ys:
                for x in xs:
                    r = Rect(float(x), float(y), fw, fd)
                    if r.touches_wall(room.bounds):
                        continue  # covered by wall placements above
                    cx, cy = r.center
                    central = 1 - (abs(cx - room.width / 2) / room.width + abs(cy - room.depth / 2) / room.depth)
                    out.append(Placement(r, None, None, 40 + 20 * central + min(door_dist(r), 300) * 0.03))

    out.sort(key=lambda p: -p.score)
    return out


# ---------------------------------------------------------------------------
# Walkway connectivity
# ---------------------------------------------------------------------------


class Walkway:
    """Can a person still get from the door to everything that matters?

    Floor is rasterised at 5 cm. Obstacles are grown by half the walkway width,
    so a free cell means a walkway's worth of space is centred there. A target
    counts as reachable if any free cell in its approach ring connects to the
    entrance door.
    """

    def __init__(self, room: Room, walkway: float) -> None:
        self.room = room
        self.r = walkway / 2
        self.nx = max(int(math.ceil(room.width / GRID)), 1)
        self.ny = max(int(math.ceil(room.depth / GRID)), 1)

    def _cells(self, rect: Rect) -> tuple[slice, slice] | None:
        c = rect.clip(self.room.bounds)
        if c is None:
            return None
        x0, x1 = int(c.x // GRID), int(math.ceil(c.x2 / GRID))
        y0, y1 = int(c.y // GRID), int(math.ceil(c.y2 / GRID))
        return slice(y0, max(y1, y0 + 1)), slice(x0, max(x1, x0 + 1))

    def _free_mask(self, obstacles: list[Rect]) -> np.ndarray:
        free = np.ones((self.ny, self.nx), dtype=np.uint8)
        # A person's centre can't be closer than r to a wall.
        k = max(int(self.r // GRID), 1)
        free[:k, :] = 0
        free[-k:, :] = 0
        free[:, :k] = 0
        free[:, -k:] = 0
        for ob in obstacles:
            # Rasterising rounds outward by up to one cell, so inflate one cell less.
            if (s := self._cells(ob.inflate(max(self.r - GRID, 0)))) is not None:
                free[s] = 0
        return free

    def targets(self, scene: Scene, extra_rects: list[Rect]) -> dict[str, Rect]:
        ring = self.r + 15
        t: dict[str, Rect] = {}
        for oid, (rect, _) in scene.placed.items():
            t[oid] = rect.inflate(ring)
        for i, r in enumerate(extra_rects):
            t[f"__new{i}"] = r.inflate(ring)
        for op in scene.room.doors():
            t[f"door:{op.id}"] = op.span_rect(scene.room, into=self.r + 25)
        return t

    def reachable(self, scene: Scene, extra_rects: list[Rect]) -> set[str]:
        doors = scene.room.doors()
        if not doors:
            return set(self.targets(scene, extra_rects))  # nothing to anchor on, so don't constrain
        free = self._free_mask(scene.obstacles())
        n, labels = cv2.connectedComponents(free, connectivity=4)
        entrance = doors[0]
        es = self._cells(entrance.span_rect(scene.room, into=self.r + 25))
        if es is None:
            return set()
        entry_labels = set(np.unique(labels[es][free[es] > 0]).tolist()) - {0}
        if not entry_labels:
            return set()
        hit: set[str] = set()
        for name, rect in self.targets(scene, extra_rects).items():
            s = self._cells(rect)
            if s is None:
                continue
            region = labels[s]
            if np.isin(region, list(entry_labels)).any():
                hit.add(name)
        return hit


# ---------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------


class FitChecker:
    def __init__(self, room: Room, walkway: float = 60.0, max_moves: int = 2) -> None:
        self.room = room
        self.walkway = walkway
        self.max_moves = max_moves
        self.walk = Walkway(room, walkway)
        self._cand_cache: dict[tuple, list[Placement]] = {}
        base = Scene.of(room)
        self.baseline_reachable = self.walk.reachable(base, [])

    # -- helpers -------------------------------------------------------------

    def _connected_ok(self, scene: Scene, new_rects: list[Rect]) -> bool:
        if not self.baseline_reachable:
            # The scanned room has no walkable route from the door at all (usually a
            # reconstruction artefact). Don't let that veto every placement.
            return True
        reach = self.walk.reachable(scene, new_rects)
        # Everything you could reach before must stay reachable, and so must the new item.
        must = {k for k in self.baseline_reachable if k in scene.placed or k.startswith("door:")}
        must |= {f"__new{i}" for i in range(len(new_rects))}
        return must <= reach

    def _valid_placements(self, scene: Scene, spec: ItemSpec, limit: int | None = None,
                          near: list[Rect] | None = None) -> list[Placement]:
        key = (round(spec.width, 1), round(spec.depth, 1), bool(spec.needs_wall), spec.category)
        if key not in self._cand_cache:
            self._cand_cache[key] = _candidates(self.room, spec.width, spec.depth, bool(spec.needs_wall),
                                                spec.category)
        out = []
        for p in self._cand_cache[key]:
            if near is not None and not any(p.rect.overlaps(n, gap=self.walkway) for n in near):
                continue
            if spec.placement_filter is not None and not spec.placement_filter(p):
                continue
            if _is_free(scene, p.rect, p.facing, spec.front_clearance or 0, spec.height):
                out.append(p)
                if limit and len(out) >= limit:
                    break
        return out

    def _place(self, scene: Scene, spec: ItemSpec) -> Placement | None:
        for p in self._valid_placements(scene, spec, limit=MAX_VALIDATE):
            trial = scene.copy()
            trial.extra.append((spec.name, p.rect, p.facing, spec.front_clearance or 0))
            if self._connected_ok(trial, [p.rect]):
                return p
        return None

    def _spare(self, scene: Scene, spec: ItemSpec, p: Placement) -> float:
        """Smallest gap between the placed item and its nearest neighbour or opening (cm)."""
        others = scene.obstacles() + scene.door_zones()
        gaps = [p.rect.distance_to(o) for o in others]
        # Distance to walls the item is not pushed against
        b = self.room.bounds
        sides = {"west": p.rect.x - b.x, "east": b.x2 - p.rect.x2, "south": p.rect.y - b.y, "north": b.y2 - p.rect.y2}
        gaps += [v for k, v in sides.items() if v > 1 and k != p.wall]
        return min(gaps) if gaps else 999.0

    def max_width_as_is(self, spec: ItemSpec, floor: float = 30.0) -> float | None:
        """Binary-search the widest variant (same depth/height) that fits with nothing moved."""
        base = Scene.of(self.room)

        def fits(width: float) -> bool:
            trial = ItemSpec(spec.name, width, spec.depth, spec.height, spec.category, spec.needs_wall,
                             spec.front_clearance)
            return self._place(base, trial) is not None

        lo, hi = floor, spec.width
        if not fits(lo):
            return None
        while hi - lo > 5:
            mid = (lo + hi) / 2
            if fits(mid):
                lo = mid
            else:
                hi = mid
        return float(int(lo // 5) * 5)

    def _object_spec_for_wall(self, obj: RoomObject) -> list[ItemSpec]:
        """An existing object's footprint can be re-oriented when moved."""
        if obj.facing in ("north", "south") or obj.facing is None:
            along, into = obj.w, obj.d
        else:
            along, into = obj.d, obj.w
        spec = ItemSpec(obj.name, along, into, obj.h, obj.category, front_clearance=obj.clearance)
        return [spec]

    # -- public --------------------------------------------------------------

    def check(self, spec: ItemSpec) -> FitResult:
        room = self.room
        res = FitResult(item=spec, status="does_not_fit")

        # Hard physical limits first: clear "no" answers.
        if spec.height > room.height - 2:
            res.reasons.append(f"it is {spec.height:.0f} cm tall and your ceiling is about {room.height:.0f} cm")
            return res
        longest_wall = max(room.width, room.depth)
        if min(spec.width, spec.depth) > min(room.width, room.depth) or max(spec.width, spec.depth) > longest_wall:
            res.reasons.append(
                f"its {spec.width:.0f} x {spec.depth:.0f} cm footprint is bigger than the room "
                f"({room.width:.0f} x {room.depth:.0f} cm)")
            return res

        if spec.category in FLOOR_COVERINGS:
            return self._check_floor_covering(spec, res)
        if is_tabletop(spec.category, spec.height):
            return self._check_tabletop(spec, res)
        self._delivery_warning(spec, res)
        if spec.category in WALL_MOUNT_CATEGORIES:
            return self._check_mounted(spec, res)
        if spec.category in TV_STAND_CATEGORIES and spec.placement_filter is None and self._seats():
            spec.placement_filter = self._faces_seat

        base = Scene.of(room)
        p = self._place(base, spec)
        if p is not None:
            res.status, res.placement = "fits", p
            res.spare_cm = self._spare(base, spec, p)
            self._tightness_warning(res)
            return res

        res.max_width_as_is_cm = self.max_width_as_is(spec)
        moves = self._search_rearrangement(base, spec)
        if moves is not None:
            placement, mv = moves
            res.status, res.placement, res.moves = "fits_with_rearrangement", placement, mv
            scene = base.copy()
            for m in mv:
                scene.placed[m.object_id] = (m.new.rect, m.new.facing)
            res.spare_cm = self._spare(scene, spec, placement)
            self._tightness_warning(res)
            return res

        res.reasons.extend(self._explain_failure(spec))
        if res.max_width_as_is_cm is not None:
            res.reasons.append(f"a {spec.category.replace('_', ' ')} up to about {res.max_width_as_is_cm:.0f} cm wide "
                               f"(at this depth) would fit; this one is {spec.width:.0f} cm")
        return res

    # -- things that go on a wall or on top of furniture ------------------------

    def _seats(self) -> list[tuple[float, float, float, float, float]]:
        """Where you'd watch from: (x, y, look_x, look_y, weight) for each bed and sofa."""
        seats = []
        for o in self.room.objects:
            if o.category not in ("bed", "sofa") or not o.facing:
                continue
            fx, fy = FACE_VEC[o.facing]
            cx, cy = o.rect.center
            if o.category == "bed":  # you sit up against the headboard
                length = o.d if o.facing in ("north", "south") else o.w
                seats.append((cx - fx * length * .3, cy - fy * length * .3, fx, fy, 1.0))
            else:
                seats.append((cx, cy, fx, fy, .9))
        return seats

    def _view_score(self, x: float, y: float) -> float | None:
        """How comfortably you'd see something at (x, y) from your seat (0..1), or None if you can't."""
        seats = self._seats()
        if not seats:
            return .5
        best = None
        for px, py, fx, fy, w in seats:
            vx, vy = x - px, y - py
            dist = math.hypot(vx, vy)
            if dist < 100:
                continue  # right on top of you
            cos = (vx * fx + vy * fy) / dist
            if cos >= VIEW_CONE:
                best = max(best or 0.0, w * cos)
        return best

    def _faces_seat(self, p: Placement) -> bool:
        """Is this spot in view from your seat, with its front turned towards you?"""
        cx, cy = p.rect.center
        if self._view_score(cx, cy) is None:
            return False
        if not p.facing:
            return True
        fx, fy = FACE_VEC[p.facing]
        for sx, sy, *_ in self._seats():
            vx, vy = sx - cx, sy - cy
            dist = math.hypot(vx, vy) or 1
            if (vx * fx + vy * fy) / dist > .5:
                return True
        return False

    @staticmethod
    def _panel_height(spec: ItemSpec) -> float:
        return spec.height * (.93 if spec.category == "tv" else 1.0)  # listed TV heights include the stand

    def _mount_height(self, spec: ItemSpec) -> float:
        centre = {"tv": 115.0, "mirror": 150.0, "wall_art": 150.0, "painting": 150.0, "clock": 170.0}.get(
            spec.category, 140.0)
        h = self._panel_height(spec)
        bottom = max(centre - h / 2, 45.0)
        return min(bottom, self.room.height - 10 - h)

    def _wall_spans(self, spec: ItemSpec, bottom: float) -> list[Placement]:
        room = self.room
        top = bottom + self._panel_height(spec)
        out = []
        for wall in WALLS:
            length = wall_length(wall, room.width, room.depth)
            if spec.width > length - 10:
                continue
            horizontal = wall in ("north", "south")
            # Stretches of this wall that can't take it at this height
            bad: list[tuple[float, float]] = []
            for op in room.openings:
                if op.wall != wall:
                    continue
                if op.kind == "window":
                    w_top = op.sill + (op.height or 120)
                    if bottom < w_top and top > op.sill:
                        bad.append((op.offset - 5, op.offset + op.width + 5))
                else:
                    bad.append((op.offset - 10, op.offset + op.width + 10))
            for o in room.objects:
                if wall not in o.rect.touches_wall(room.bounds, tol=8):
                    continue
                o_top = o.z + o.h + (45 if o.category == "bed" else 0)  # beds have headboards
                if o_top > bottom - 5:
                    a0, a1 = (o.x, o.x + o.w) if horizontal else (o.y, o.y + o.d)
                    bad.append((a0 - 3, a1 + 3))
            n = int((length - 10 - spec.width) // STEP) + 1
            for i in range(max(n, 0)):
                off = 5 + i * STEP
                if not all(off + spec.width <= b0 or off >= b1 for b0, b1 in bad):
                    continue
                r = rect_against_wall(wall, off, spec.width, 6.0, room.width, room.depth)
                view = self._view_score(*r.center) if spec.category == "tv" else .5
                if view is None:
                    continue  # you couldn't watch it from the bed or sofa
                centre_pull = 1 - abs((off + spec.width / 2) - length / 2) / (length / 2)
                score = 80 + 50 * view + 15 * centre_pull
                left = min([off - b1 for b0, b1 in bad if b1 <= off] + [off - 5])
                right = min([b0 - (off + spec.width) for b0, b1 in bad if b0 >= off + spec.width]
                            + [length - 5 - (off + spec.width)])
                out.append(Placement(r, OPPOSITE[wall], wall, score, z=bottom, mount="wall",
                                     spare=max(min(left, right), 0)))
        return out

    def _surfaces(self, spec: ItemSpec) -> list[Placement]:
        room = self.room
        if spec.category != "tv":
            return []
        occupied = {o.support for o in room.objects if o.support}
        out = []
        for o in room.objects:
            if o.category not in TV_SURFACES or o.z > 0 or o.id in occupied:
                continue
            along, deep = (o.d, o.w) if o.facing in ("east", "west") else (o.w, o.d)
            if spec.width > along * 1.15 or spec.depth > deep + 2:
                continue
            if o.h > 110 or o.h + spec.height > room.height - 5:
                continue
            cx, cy = o.rect.center
            if o.facing in ("east", "west"):
                r = Rect(cx - spec.depth / 2, cy - spec.width / 2, spec.depth, spec.width)
            else:
                r = Rect(cx - spec.width / 2, cy - spec.depth / 2, spec.width, spec.depth)
            facing = o.facing
            if facing is None:
                walls = o.rect.touches_wall(room.bounds, tol=8)
                facing = OPPOSITE[walls[0]] if walls else "south"
            back_wall = OPPOSITE[facing]
            p = Placement(r, facing, back_wall, 0, z=o.h, mount="surface", support_id=o.id,
                          support_name=o.name, spare=max((along - spec.width) / 2, 0))
            if not self._faces_seat(p):
                continue  # beside the bed or turned away: not a place to watch from
            p.score = TV_SURFACES[o.category] + 50 * (self._view_score(*r.center) or 0)
            out.append(p)
        return out

    def _new_stand_option(self, spec: ItemSpec) -> FitResult | None:
        """Where a TV stand you'd buy could go, facing your seat, moving things if needed."""
        width = max(80.0, math.ceil((spec.width * .8 + 10) / 10) * 10)
        stand = ItemSpec("TV stand", width, 40, 50, "tv_stand", placement_filter=self._faces_seat)
        r = self.check(stand)
        if r.status == "does_not_fit" or r.placement is None:
            return None
        sp = r.placement
        cx, cy = sp.rect.center
        if sp.facing in ("east", "west"):
            tv_rect = Rect(cx - spec.depth / 2, cy - spec.width / 2, spec.depth, spec.width)
        else:
            tv_rect = Rect(cx - spec.width / 2, cy - spec.depth / 2, spec.width, spec.depth)
        view = self._view_score(*tv_rect.center) or 0
        tv = Placement(tv_rect, sp.facing, sp.wall, 70 + 50 * view - 8 * len(r.moves), z=stand.height,
                       mount="surface", support_id="__new_stand__", support_name="TV stand you'd add",
                       spare=r.spare_cm)
        return FitResult(item=spec, status=r.status, placement=tv, moves=r.moves, spare_cm=r.spare_cm,
                         warnings=r.warnings, label="On a new TV stand", companion=(stand, sp))

    def _check_mounted(self, spec: ItemSpec, res: FitResult) -> FitResult:
        """TVs, mirrors and art go on a wall or (TVs) on furniture, never on the floor.

        A TV gets up to three options, best first: mounted where you can see it from the bed or
        sofa, standing on furniture you already have, and on a TV stand you'd add.
        """
        options: list[FitResult] = []
        walls = self._wall_spans(spec, self._mount_height(spec))
        if walls:
            best = max(walls, key=lambda p: p.score)
            w = FitResult(item=spec, status="fits", placement=best, spare_cm=best.spare,
                          warnings=list(res.warnings), label="Mounted on the wall")
            w.warnings.append("you'll need a TV wall mount (often sold separately), fixed into studs or rated "
                              "anchors" if spec.category == "tv" else "hang it on anchors rated for its weight")
            options.append(w)
        surfaces = self._surfaces(spec)
        if surfaces:
            best = max(surfaces, key=lambda p: p.score)
            options.append(FitResult(item=spec, status="fits", placement=best, spare_cm=best.spare,
                                     warnings=list(res.warnings), label=f"On the {best.support_name}"))
        if spec.category == "tv" and not any(o.placement.support_id and self.room.get(o.placement.support_id)
                                             and self.room.get(o.placement.support_id).category
                                             in TV_STAND_CATEGORIES for o in options):
            stand = self._new_stand_option(spec)
            if stand is not None:
                options.append(stand)
        if not options:
            res.reasons.append(
                "it doesn't belong on the floor, and there's nowhere to mount it or stand it where you could see "
                "it from the bed or sofa (windows, doors or tall furniture are in the way)"
                if spec.category == "tv" else
                "it doesn't belong on the floor, and no wall has a free stretch at the right height")
            if spec.category == "tv":
                res.reasons.append("a smaller screen would have more places to go")
            return res
        options.sort(key=lambda o: -o.placement.score)
        best, rest = options[0], options[1:]
        best.options = rest
        best.reasons = res.reasons
        return best

    # -- things that sit on furniture: a vase, a table lamp, a small plant ----------

    def _surface_spot(self, spec: ItemSpec, o: RoomObject, taken: list[Rect]) -> Placement | None:
        """The best clear spot for the item on top of one piece of furniture, if there is one."""
        room = self.room
        if o.h < 30 or o.h > 160 or o.h + spec.height > room.height - 5:
            return None  # too low to be a surface, or too high to reach and see
        cx, cy = o.rect.center
        if o.category in CENTRE_SURFACES or not o.facing:
            tx, ty = cx, cy  # the middle of a coffee or dining table
        else:
            # At the back, against the wall, towards one end: where people actually stand things,
            # out of the way of whatever you do at the front.
            fx, fy = FACE_VEC[o.facing]
            if o.facing in ("east", "west"):
                tx, ty = cx - fx * o.w / 2, o.y + o.d * .25
            else:
                tx, ty = o.x + o.w * .25, cy - fy * o.d / 2
        best: tuple[float, Rect] | None = None
        for w, d in {(spec.width, spec.depth), (spec.depth, spec.width)}:
            if w > o.w + 1e-6 or d > o.d + 1e-6:
                continue
            xs = np.arange(o.x, o.x + o.w - w + 1e-6, 2.5)
            ys = np.arange(o.y, o.y + o.d - d + 1e-6, 2.5)
            for x in xs:
                for y in ys:
                    r = Rect(float(x), float(y), w, d)
                    if any(r.overlaps(t, gap=OBJECT_GAP) for t in taken):
                        continue
                    rx, ry = r.center
                    dist = math.hypot(rx - tx, ry - ty)
                    if best is None or dist < best[0]:
                        best = (dist, r)
        if best is None:
            return None
        r = best[1]
        prefs = SURFACE_PREFS.get(spec.category, SURFACES)
        score = prefs.get(o.category, 0) + (5 if o.category in CENTRE_SURFACES else 0)
        return Placement(r, o.facing, None, score, z=o.h, mount="surface", support_id=o.id, support_name=o.name)

    def _check_tabletop(self, spec: ItemSpec, res: FitResult) -> FitResult:
        """Small decor and lamps go on a table, dresser or shelf, never on the floor."""
        room = self.room
        prefs = SURFACE_PREFS.get(spec.category, SURFACES)
        on_top: dict[str, list[Rect]] = {}
        for o in room.objects:
            if o.support:
                on_top.setdefault(o.support, []).append(o.rect)
        spots = []
        for o in room.objects:
            if o.z > 0 or o.category not in prefs:
                continue
            p = self._surface_spot(spec, o, on_top.get(o.id, []))
            if p is not None:
                spots.append(p)
        what = spec.category.replace("_", " ")
        if not spots:
            has_any = any(o.category in prefs and o.z <= 0 for o in room.objects)
            res.reasons.append(
                f"a {what} this size goes on a table, dresser or shelf, and none of yours has room for it"
                if has_any else
                f"a {what} this size goes on a table, dresser or shelf, and the scan found none in the room")
            res.reasons.append("a small side table or a shelf would give it a place")
            return res
        spots.sort(key=lambda p: -p.score)
        options = []
        for p in spots[:3]:
            r = FitResult(item=spec, status="fits", placement=p, label=f"On the {p.support_name}")
            r.warnings.append(f"the scan can't see what's already on the {p.support_name}, so make sure it has a "
                              f"clear spot about {spec.width:.0f} x {spec.depth:.0f} cm")
            options.append(r)
        best, best.options = options[0], options[1:]
        return best

    # -- rugs and mats: flat, under or beside the furniture ---------------------

    @staticmethod
    def _mat_kind(spec: ItemSpec) -> str:
        """What a mat is for: door, chair, standing, open (yoga, play) or rug."""
        if spec.category == "rug":
            return "rug"
        text = f"{spec.name} {spec.purpose}".lower()
        for kind, words in (("chair", ("chair mat", "office chair", "rolling chair", "carpet protector",
                                       "floor protector")),
                            ("door", ("door", "entry", "entrance", "welcome", "outdoor", "boot")),
                            ("standing", ("anti-fatigue", "anti fatigue", "standing", "comfort", "kitchen",
                                          "cushioned")),
                            ("open", ("yoga", "exercise", "workout", "fitness", "gym", "play mat", "playmat",
                                      "pilates"))):
            if any(w in text for w in words):
                return kind
        return "rug"

    def _check_floor_covering(self, spec: ItemSpec, res: FitResult) -> FitResult:
        """A rug or mat lies flat, so it can go under furniture and you walk over it.

        Where it goes depends on what it's for: a doormat inside the door, a chair mat under the desk chair,
        an anti-fatigue mat where you stand at the desk or counter, a yoga mat on open floor, and a rug
        on the open floor it's meant to cover, partly under the furniture around it.
        """
        room = self.room
        kind = self._mat_kind(spec)
        solid = [o for o in room.objects if o.z <= 0 and o.category not in FLOOR_COVERINGS]
        fixed = [o.rect for o in solid if not o.movable or o.category in FIXED_CATEGORIES]
        loose = [o for o in solid if o.movable and o.category not in FIXED_CATEGORIES]
        entrance = room.doors()[0] if room.doors() else None
        door_zones = [(op, z) for op in room.doors() if (z := op.keep_clear_zone(room)) is not None]
        thin = spec.height <= 2.0

        def covered(r: Rect, ignore: tuple[str, ...] = ()) -> tuple[float, list[RoomObject]]:
            area, under = 0.0, []
            for o in loose:
                if o.category in ignore:
                    continue
                ov = _overlap_area(r, o.rect)
                if ov > 1:
                    area += ov
                    under.append(o)
            return min(area / r.area, 1.0), under

        def allowed(r: Rect, at_door: bool = False) -> bool:
            if not r.inside(room.bounds) or any(r.overlaps(f) for f in fixed):
                return False
            for op, z in door_zones:
                if r.overlaps(z) and not (at_door and op is entrance and thin):
                    return False  # a door would catch on it
            return True

        def near(o: RoomObject, along: float, into: float, overlap: float, shift: float = 0) -> Rect | None:
            """A mat on o's front edge (`along` it, `into` the room), reaching `overlap` cm under it,
            centred on it or slid `shift` cm sideways."""
            if not o.facing:
                return None
            cx, cy = o.rect.center
            cx, cy = (cx + shift, cy) if o.facing in ("north", "south") else (cx, cy + shift)
            fx, fy = FACE_VEC[o.facing]
            if o.facing in ("north", "south"):
                edge = o.y + o.d if fy > 0 else o.y
                y = edge - overlap if fy > 0 else edge + overlap - into
                return Rect(cx - along / 2, y, along, into)
            edge = o.x + o.w if fx > 0 else o.x
            x = edge - overlap if fx > 0 else edge + overlap - into
            return Rect(x, cy - along / 2, into, along)

        def name_list(objs: list[RoomObject]) -> str:
            names = [o.name for o in objs[:3]]
            return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]

        spots: list[Placement] = []
        sizes = {(spec.width, spec.depth), (spec.depth, spec.width)}

        if kind == "door" and entrance is not None:
            for w, d in sizes:
                off = entrance.offset + entrance.width / 2 - w / 2
                wall_len = wall_length(entrance.wall, room.width, room.depth)
                off = min(max(off, 0), wall_len - w)
                r = rect_against_wall(entrance.wall, off, w, d, room.width, room.depth)
                if allowed(r, at_door=True) and covered(r)[0] < .1:
                    spots.append(Placement(r, None, None, 100 - abs(w - entrance.width) * .1,
                                           where="just inside the door"))
            if spots and not thin:
                res.warnings.append(f"it's {spec.height:.0f} cm thick, so check the door can open over it")

        if kind in ("chair", "standing"):
            hosts = [o for o in solid
                     if o.category in ("desk", "vanity") or (kind == "standing" and o.category in
                                                             ("counter", "kitchen_island", "sink", "stove"))]
            for o in hosts:
                for along, into in sizes:
                    for shift in sorted(np.arange(-60, 61, 5), key=abs):
                        if kind == "chair":
                            r = near(o, along, into, overlap=min(25.0, into * .3), shift=float(shift))
                            where = f"in front of the {o.name}, under the desk chair"
                        else:
                            r = near(o, along, into, overlap=0.0, shift=float(shift))
                            where = f"in front of the {o.name}, where you stand"
                        if r is None or not allowed(r):
                            continue
                        frac, _ = covered(r, ignore=("chair", "stool", "desk", "vanity"))
                        if frac < .1:
                            # Long side along the desk, the way you'd stand at it, and as centred as it can be.
                            spots.append(Placement(r, None, None, 100 - frac * 50 - abs(shift) * .2
                                                   - (20 if along < into else 0), where=where))
                            break
            if not spots:
                res.warnings.append("the scan has no desk with room in front of it, so this spot is just open floor"
                                    if kind == "chair" else "the scan has no desk or counter with room in front of "
                                                            "it, so this spot is just open floor")

        if not spots:
            # Open floor: a rug wants mostly open floor (a little under the furniture is how rugs look best);
            # a yoga or play mat needs all of it free.
            need_free = .97 if kind in ("open", "door", "chair", "standing") else .45
            step = 5.0 if spec.width * spec.depth < 20000 else 10.0
            anchors = [o for o in loose if o.category in ("sofa", "bed", "coffee_table", "chair", "desk")]
            for w, d in sizes:
                for x in np.arange(0, room.width - w + 1e-6, step):
                    for y in np.arange(0, room.depth - d + 1e-6, step):
                        r = Rect(float(x), float(y), w, d)
                        if not allowed(r):
                            continue
                        frac, under = covered(r)
                        if 1 - frac < need_free:
                            continue
                        cx, cy = r.center
                        central = 1 - (abs(cx - room.width / 2) / room.width + abs(cy - room.depth / 2) / room.depth)
                        anchored = any(r.overlaps(a.rect) or r.distance_to(a.rect) < 15 for a in anchors)
                        score = 50 * (1 - frac) + 30 * central + (15 if anchored else 0)
                        where = describe_location(Placement(r, None, None, 0), room).replace("free-standing ", "")
                        where = f"on the floor {where}"
                        under = [o for o in under if o.category not in ("chair", "stool", "ottoman")]
                        if under:
                            where += f", partly under the {name_list(under)}"
                        spots.append(Placement(r, None, None, score, where=where))

        if not spots:
            if kind == "open":
                res.reasons.append("there's no stretch of open floor that big, once doors are kept clear")
            else:
                res.reasons.append("every spot that size would block a door or run into built-in fixtures, or "
                                   "would be almost entirely under furniture")
            return res
        spots.sort(key=lambda p: -p.score)
        res.status, res.placement = "fits", spots[0]
        if kind == "rug" and any(o.category in ("wardrobe", "bookshelf", "dresser") for o in
                                 covered(spots[0].rect)[1]):
            res.warnings.append("heavy furniture would stand on part of it")
        return res

    def _search_rearrangement(self, base: Scene, spec: ItemSpec) -> tuple[Placement, list[Move]] | None:
        supports = {o.support for o in self.room.objects if o.support}
        movable = sorted((o for o in self.room.objects if o.movable and o.z <= 0 and o.id not in supports
                          and o.category not in FLOOR_COVERINGS),
                         key=lambda o: o.rect.area)
        if not movable or self.max_moves < 1:
            return None
        combos: list[tuple[RoomObject, ...]] = [(o,) for o in movable[:10]]
        if self.max_moves >= 2:
            combos += list(itertools.combinations(movable[:6], 2))

        best: tuple[float, Placement, list[Move]] | None = None
        for combo in combos:
            if best is not None and len(combo) > len(best[2]):
                break  # fewer moves always wins
            lifted = base.copy()
            for o in combo:
                lifted.placed.pop(o.id)
            # Only placements near the lifted pieces can have been unlocked by moving them.
            near = [o.rect for o in combo]
            for p in self._valid_placements(lifted, spec, limit=20 if len(combo) == 1 else 8, near=near):
                with_new = lifted.copy()
                with_new.extra.append((spec.name, p.rect, p.facing, spec.front_clearance or 0))
                moves = self._relocate(with_new, combo)
                if moves is None:
                    continue
                final = with_new.copy()
                for m in moves:
                    final.placed[m.object_id] = (m.new.rect, m.new.facing)
                if not self._connected_ok(final, [p.rect]):
                    continue
                cost = sum(m.old.area for m in moves) / 1000 - p.score
                if best is None or cost < best[0]:
                    best = (cost, p, moves)
                break  # best placement for this combo found; try next combo
        return None if best is None else (best[1], best[2])

    def _relocate(self, scene: Scene, objs: tuple[RoomObject, ...]) -> list[Move] | None:
        """Find new homes for the lifted objects, in order, without moving anything else."""
        for order in itertools.permutations(objs):
            trial = scene.copy()
            moves: list[Move] = []
            for o in order:
                found = None
                for spec in self._object_spec_for_wall(o):
                    for cand in self._valid_placements(trial, spec, limit=40):
                        if cand.rect.overlaps(o.rect.inflate(-1)) and cand.rect.distance_to(o.rect) == 0 and \
                                abs(cand.rect.x - o.x) < 1 and abs(cand.rect.y - o.y) < 1:
                            continue  # same spot is not a move
                        found = cand
                        break
                    if found:
                        break
                if found is None:
                    break
                trial.placed[o.id] = (found.rect, found.facing)
                moves.append(Move(o.id, o.name, o.rect, found))
            if len(moves) == len(order):
                return moves
        return None

    def _explain_failure(self, spec: ItemSpec) -> list[str]:
        room = self.room
        reasons = []
        longest = max(room.width, room.depth)
        if spec.needs_wall and spec.width > longest:
            reasons.append(f"it is {spec.width:.0f} cm wide and your longest wall is about {longest:.0f} cm")
        # Would it fit in the empty room?
        empty = Scene(room, {o.id: (o.rect, o.facing) for o in room.objects if not o.movable})
        if self._place(empty, spec) is None:
            reasons.append("there is no spot for it even if every movable piece of furniture were moved, "
                           "once door swing, windows and a walkway are kept clear")
        else:
            reasons.append("the spots big enough for it are taken, and moving one or two pieces of furniture "
                           "doesn't free up a spot that still leaves a walkway")
        return reasons

    def _delivery_warning(self, spec: ItemSpec, res: FitResult) -> None:
        doors = [d for d in self.room.doors() if d.kind == "door"]
        if not doors:
            return
        door = max(doors, key=lambda d: d.width)
        door_h = door.height or 200
        dims = sorted([spec.width, spec.depth, spec.height])
        # It has to pass through the doorway on its two smallest sides (tilting allowed).
        diag = math.hypot(door.width, door_h)
        if dims[0] > door.width - 2 or dims[1] > diag - 2:
            res.warnings.append(
                f"it may not get through your {door.width:.0f} cm doorway fully assembled; check it ships flat-packed")

    def _tightness_warning(self, res: FitResult) -> None:
        tol = self.room.uncertainty_cm
        if res.spare_cm is not None and res.spare_cm < tol:
            res.warnings.append(
                f"it's a tight fit (about {res.spare_cm:.0f} cm spare, and the room scan is accurate to roughly "
                f"+/-{tol:.0f} cm), so measure that spot with a tape before buying")


def check_fit(room: Room, spec: ItemSpec, walkway: float = 60.0) -> FitResult:
    return FitChecker(room, walkway=walkway).check(spec)


def apply_result(room: Room, result: FitResult, product_name: str) -> Room:
    """The room as it would look after buying the item and making the moves."""
    new = room.model_copy(deep=True)
    for m in result.moves:
        obj = new.get(m.object_id)
        if obj:
            obj.x, obj.y, obj.w, obj.d = m.new.rect.x, m.new.rect.y, m.new.rect.w, m.new.rect.d
            obj.facing = m.new.facing
    if result.companion:
        stand, sp = result.companion
        new.objects.append(RoomObject(
            id="__new_stand__", name="TV stand you'd add", category=stand.category, x=sp.rect.x, y=sp.rect.y,
            w=sp.rect.w, d=sp.rect.d, h=stand.height, facing=sp.facing, notes="suggested purchase"))
    if result.placement:
        r = result.placement.rect
        new.objects.append(RoomObject(
            id="__new__", name=product_name, category=result.item.category, x=r.x, y=r.y, w=r.w, d=r.d,
            h=result.item.height, facing=result.placement.facing, notes="proposed purchase",
            access_clearance=result.item.front_clearance, z=result.placement.z,
            support=result.placement.support_id,
        ))
    return new
