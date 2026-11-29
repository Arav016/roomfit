"""Will it fit? A deterministic placement and rearrangement search.

The LLM never decides whether something fits: this module does, and the agent reports
what it found. This module also never decides what a thing *is* or how it's used. Claude
describes that in a few general terms (ItemUse), and the search treats a desk, a doormat
and a cat tree the same way, by those terms alone:

  rests_on         where it can go, best first: the floor, the top of furniture, a wall
  flat             it lies flat on the floor: furniture can stand on it and you walk over it
  under_furniture  a flat thing may lie partly under furniture, or needs clear floor
  back_to_wall     its back must, should, or needn't be against a wall
  use_space_cm     free floor you need in front of it to use it
  mount_height_cm  on a wall: how high its centre goes
  near             pieces of this room it belongs on, in front of or beside (or the door)
  seen_from        pieces whose user should see its front (a screen, from the bed)

For something on the floor it:
1. Tries every placement against each wall (5 cm steps), and free-standing ones unless
   it must stand against a wall, in both orientations.
2. Rejects placements that overlap furniture, sit in a door's swing, block a window with
   something taller than the sill, leave no room to use it, block another piece's use
   space, or cut off walking routes from the door (a 5 cm grid with a 60 cm walkway).
3. Prefers spots next to what it belongs with, and in view of where it's seen from.
4. If nothing works, tries moving one movable piece, then two, somewhere else.
5. If that fails too, explains why: too tall, too big for any wall, or the space is
   taken by things that can't move.
Something on furniture goes on top of a piece it belongs on, at the back if that piece
stands against a wall. Something on a wall goes at its height, clear of windows, doors
and furniture that reaches that high.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass, field
from typing import Callable, Literal

import cv2
import numpy as np

from .geometry import OPPOSITE, WALLS, Rect, Wall, rect_against_wall, wall_length
from .room import Room, RoomObject, normalize_category

FitStatus = Literal["fits", "fits_with_rearrangement", "does_not_fit"]
Relation = Literal["on", "in_front_of", "beside"]

FACE_VEC: dict[str, tuple[float, float]] = {"north": (0, 1), "south": (0, -1), "east": (1, 0), "west": (-1, 0)}
VIEW_CONE = math.cos(math.radians(40))  # within 40 degrees of where you look is comfortable

GRID = 5.0  # cm per occupancy cell
STEP = 5.0  # cm between candidate positions
OBJECT_GAP = 2.0  # cm kept between furniture pieces
MAX_VALIDATE = 250  # candidates checked for walkway connectivity, per search
FLAT_CM = 3.0  # anything this thin lies flat: it isn't an obstacle
BESIDE_CM = 35.0  # this close to a piece counts as beside it
THIN_ENOUGH_FOR_A_DOOR = 2.0  # cm: a door opens over something this thin
DEFAULT_MOUNT_CM = 145.0  # eye level, for a wall thing with no height given

DOOR_WORDS = ("door", "entrance", "entry", "doorway")


# ---------------------------------------------------------------------------
# What we're placing, and how it's used
# ---------------------------------------------------------------------------


@dataclass
class Anchor:
    """A piece of the room (an id, a name or a kind like "desk"), or "door"/"window"."""

    target: str
    relation: Relation = "beside"


@dataclass
class ItemUse:
    """How a thing is used, in general terms. Claude fills this in; the search follows it."""

    rests_on: list[str] = field(default_factory=lambda: ["floor"])
    flat: bool = False
    under_furniture: bool = True
    back_to_wall: Literal["required", "preferred", "no"] = "preferred"
    use_space_cm: float = 0.0
    mount_height_cm: float | None = None
    near: list[Anchor] = field(default_factory=list)
    seen_from: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict | None) -> ItemUse:
        """Read the agent's description, keeping only values that make sense."""
        if not isinstance(d, dict):
            return cls()
        rests = [r for r in (d.get("rests_on") or []) if r in ("floor", "furniture", "wall")]
        btw = d.get("back_to_wall") if d.get("back_to_wall") in ("required", "preferred", "no") else "preferred"
        near = []
        for a in d.get("near") or []:
            if isinstance(a, dict) and str(a.get("target") or "").strip():
                rel = a.get("relation") if a.get("relation") in ("on", "in_front_of", "beside") else "beside"
                near.append(Anchor(str(a["target"]).strip(), rel))
        mh = d.get("mount_height_cm")
        try:
            space = min(max(float(d.get("use_space_cm") or 0), 0.0), 200.0)
        except (TypeError, ValueError):
            space = 0.0
        return cls(rests_on=list(dict.fromkeys(rests)) or ["floor"], flat=bool(d.get("flat")),
                   under_furniture=bool(d.get("under_furniture", True)), back_to_wall=btw, use_space_cm=space,
                   mount_height_cm=float(mh) if isinstance(mh, (int, float)) and 0 < mh < 400 else None,
                   near=near, seen_from=[str(s) for s in (d.get("seen_from") or []) if str(s).strip()])

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ItemSpec:
    """The thing we want to buy, reduced to a box, plus how it's used."""

    name: str
    width: float  # side-to-side, cm
    depth: float  # front-to-back, cm
    height: float
    category: str = "other"  # a label for people and the 3D view; placement never reads it
    use: ItemUse | None = None
    needs_wall: bool | None = None
    front_clearance: float | None = None
    # Extra rule a placement must pass (e.g. it must be in view from the bed). Not applied to moved furniture.
    placement_filter: Callable[["Placement"], bool] | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        self.category = normalize_category(self.category)
        if self.use is None:
            self.use = ItemUse()
        if self.height <= FLAT_CM:
            self.use.flat = True  # a mat-thin thing lies flat, whatever it is
        if self.use.flat:
            self.use.rests_on = ["floor"]
        if self.needs_wall is None:
            self.needs_wall = self.use.back_to_wall == "required"
        if self.front_clearance is None:
            self.front_clearance = self.use.use_space_cm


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
    # When there are several sensible ways to place it: a short name for this one, and the others.
    label: str | None = None
    options: list["FitResult"] = field(default_factory=list)

    def summary(self, room: Room) -> str:
        if self.status == "does_not_fit":
            return "Does not fit: " + "; ".join(self.reasons)
        where = describe_location(self.placement, room)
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


def _overlap_area(a: Rect, b: Rect) -> float:
    return max(min(a.x2, b.x2) - max(a.x, b.x), 0) * max(min(a.y2, b.y2) - max(a.y, b.y), 0)


def _names(objs: list[RoomObject]) -> str:
    names = list(dict.fromkeys(o.name for o in objs))[:3]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _is_flat(o: RoomObject) -> bool:
    return o.h <= FLAT_CM and o.z <= 0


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
        return cls(room, {o.id: (o.rect, o.facing) for o in room.objects if o.z <= 0 and not _is_flat(o)},
                   elevated=[(o.rect, o.z) for o in room.objects if o.z > 0])

    def copy(self) -> Scene:
        return Scene(self.room, dict(self.placed), list(self.extra), list(self.elevated))

    def obstacles(self) -> list[Rect]:
        return [r for r, _ in self.placed.values()] + [r for _, r, _, _ in self.extra]

    def access_zones(self, skip: frozenset[str] = frozenset()) -> list[Rect]:
        zones = []
        for oid, (rect, facing) in self.placed.items():
            obj = self.room.get(oid)
            if obj is None or oid in skip:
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


def _is_free(scene: Scene, rect: Rect, facing: Wall | None, clearance: float, height: float,
             skip_zones: frozenset[str] = frozenset()) -> bool:
    """Static checks for one footprint (no walkway connectivity yet).

    ``skip_zones``: pieces whose use space this item may stand in, because it's used with them
    (a coffee table in front of the sofa, a chair at the desk).
    """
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
    for az in scene.access_zones(skip_zones):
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


def _candidates(room: Room, w: float, d: float, needs_wall: bool, wall_first: bool) -> list[Placement]:
    """Every footprint worth trying for a w x d item, scored, best first."""
    out: list[Placement] = []
    door_centers = [op.span_rect(room).center for op in room.doors()]

    def door_dist(r: Rect) -> float:
        if not door_centers:
            return 300.0
        cx, cy = r.center
        return min(math.hypot(cx - dx, cy - dy) for dx, dy in door_centers)

    base = 100 if wall_first else 40
    for wall in WALLS:
        length = wall_length(wall, room.width, room.depth)
        if w > length + 1e-6:
            continue
        steps = int((length - w) // STEP)
        offsets = [i * STEP for i in range(steps + 1)]
        if length - w - (offsets[-1] if offsets else 0) > 1e-6:
            offsets.append(length - w)  # flush against the far corner too
        for off in offsets:
            r = rect_against_wall(wall, off, w, d, room.width, room.depth)
            corner = off < 1 or abs(off + w - length) < 1
            score = base + (12 if corner else 0) + min(door_dist(r), 300) * 0.05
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


@dataclass
class _Target:
    """Something an item can belong with: a piece of furniture, or a door or window."""

    rect: Rect
    facing: Wall | None  # its front (for a door or window: into the room)
    name: str
    obj: RoomObject | None = None


class FitChecker:
    def __init__(self, room: Room, walkway: float = 60.0, max_moves: int = 2) -> None:
        self.room = room
        self.walkway = walkway
        self.max_moves = max_moves
        self.walk = Walkway(room, walkway)
        self._cand_cache: dict[tuple, list[Placement]] = {}
        base = Scene.of(room)
        self.baseline_reachable = self.walk.reachable(base, [])

    # -- what an item belongs with ---------------------------------------------

    def resolve(self, ref: str) -> list[RoomObject]:
        """Pieces of this room an anchor names: an id, a name, or a kind ("desk" means every desk)."""
        r = ref.strip().lower()
        if not r:
            return []
        if (hit := self.room.get(ref.strip())) is not None:
            return [hit]
        exact = [o for o in self.room.objects if o.name.lower() == r]
        if exact:
            return exact
        # A kind of furniture means every piece of that kind ("desk": the desks, not the desk chair).
        kind = normalize_category(r)
        by_kind = [o for o in self.room.objects if o.category == kind]
        if by_kind:
            return by_kind
        return [o for o in self.room.objects if r in o.name.lower() or (len(o.name) > 3 and o.name.lower() in r)]

    def _targets(self, a: Anchor) -> list[_Target]:
        t = a.target.strip().lower()
        if any(w in t for w in DOOR_WORDS) and not self.resolve(a.target):
            return [_Target(op.span_rect(self.room, into=1), OPPOSITE[op.wall], "door") for op in self.room.doors()]
        if "window" in t and not self.resolve(a.target):
            return [_Target(op.span_rect(self.room, into=1), OPPOSITE[op.wall], "window")
                    for op in self.room.windows()]
        return [_Target(o.rect, o.facing, o.name, o) for o in self.resolve(a.target)]

    def _anchor_bonus(self, r: Rect, spec: ItemSpec) -> tuple[float, str | None]:
        """How well a floor spot sits with what the item belongs with (0 if it doesn't), and with what."""
        best: tuple[float, str | None] = (0.0, None)
        for rank, a in enumerate(spec.use.near):
            if a.relation == "on":
                continue  # that's for things that stand on furniture
            weight = max(80.0 - 15 * rank, 30.0)
            for t in self._targets(a):
                bonus = 0.0
                if a.relation == "in_front_of" and t.facing:
                    zone = t.rect.front_zone(t.facing, max(spec.depth, spec.width) + 80)
                    frac = _overlap_area(r, zone) / max(r.area, 1)
                    if frac > .5 and r.distance_to(t.rect) <= 80:
                        bonus = weight * frac * (1 - r.distance_to(t.rect) / 160)
                else:
                    dist = r.distance_to(t.rect)
                    if dist <= BESIDE_CM:
                        bonus = weight * (1 - dist / (2 * BESIDE_CM))
                if bonus > best[0]:
                    best = (bonus, f"{a.relation.replace('_', ' ')} the {t.name}")
        return best

    def _used_with(self, spec: ItemSpec) -> frozenset[str]:
        """Pieces whose use space this item may stand in, because it's used with them."""
        ids = set()
        for a in spec.use.near:
            if a.relation == "in_front_of":
                ids |= {t.obj.id for t in self._targets(a) if t.obj is not None}
        return frozenset(ids)

    # -- where it's seen from ---------------------------------------------------

    def _viewers(self, spec: ItemSpec) -> list[tuple[float, float, float, float]]:
        """Where you'd look from: (x, y, look_x, look_y) for each piece it's seen from."""
        out = []
        for ref in spec.use.seen_from:
            for o in self.resolve(ref):
                cx, cy = o.rect.center
                if o.facing:
                    fx, fy = FACE_VEC[o.facing]
                    depth = o.d if o.facing in ("north", "south") else o.w
                    out.append((cx - fx * depth * .3, cy - fy * depth * .3, fx, fy))  # sitting back on it
                else:
                    out.append((cx, cy, 0.0, 0.0))  # no front: you can face any way
        return out

    @staticmethod
    def _view_score(x: float, y: float, viewers: list) -> float | None:
        """How comfortably you'd see something at (x, y) (0..1), or None if you can't."""
        best = None
        for px, py, fx, fy in viewers:
            vx, vy = x - px, y - py
            dist = math.hypot(vx, vy)
            if dist < 100:
                continue  # right on top of you
            cos = 1.0 if fx == fy == 0 else (vx * fx + vy * fy) / dist
            if cos >= VIEW_CONE:
                best = max(best or 0.0, cos)
        return best

    def _faces(self, p: Placement, viewers: list) -> bool:
        """Is this spot in view, with its front (if it has one) turned towards you?"""
        cx, cy = p.rect.center
        if self._view_score(cx, cy, viewers) is None:
            return False
        if not p.facing:
            return True
        fx, fy = FACE_VEC[p.facing]
        return any((vx - cx) * fx + (vy - cy) * fy > .5 * (math.hypot(vx - cx, vy - cy) or 1)
                   for vx, vy, *_ in viewers)

    # -- floor helpers -------------------------------------------------------------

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

    def _scored(self, spec: ItemSpec) -> list[Placement]:
        key = (round(spec.width, 1), round(spec.depth, 1), bool(spec.needs_wall), spec.use.back_to_wall,
               tuple((a.target, a.relation) for a in spec.use.near), tuple(spec.use.seen_from))
        if key not in self._cand_cache:
            cands = _candidates(self.room, spec.width, spec.depth, bool(spec.needs_wall),
                                wall_first=spec.use.back_to_wall != "no")
            viewers = self._viewers(spec)
            if spec.use.near or viewers:
                for p in cands:
                    p.score += self._anchor_bonus(p.rect, spec)[0]
                    if viewers:
                        p.score += 30 * (self._view_score(*p.rect.center, viewers) or 0)
                cands.sort(key=lambda p: -p.score)
            self._cand_cache[key] = cands
        return self._cand_cache[key]

    def _valid_placements(self, scene: Scene, spec: ItemSpec, limit: int | None = None,
                          near: list[Rect] | None = None) -> list[Placement]:
        skip = self._used_with(spec)
        out = []
        for p in self._scored(spec):
            if near is not None and not any(p.rect.overlaps(n, gap=self.walkway) for n in near):
                continue
            if spec.placement_filter is not None and not spec.placement_filter(p):
                continue
            if _is_free(scene, p.rect, p.facing, spec.front_clearance or 0, spec.height, skip):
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
        b = self.room.bounds
        sides = {"west": p.rect.x - b.x, "east": b.x2 - p.rect.x2, "south": p.rect.y - b.y, "north": b.y2 - p.rect.y2}
        gaps += [v for k, v in sides.items() if v > 1 and k != p.wall]
        return min(gaps) if gaps else 999.0

    def max_width_as_is(self, spec: ItemSpec, floor: float = 30.0) -> float | None:
        """Binary-search the widest variant (same depth/height) that fits with nothing moved."""
        base = Scene.of(self.room)

        def fits(width: float) -> bool:
            trial = ItemSpec(spec.name, width, spec.depth, spec.height, spec.category, use=spec.use,
                             needs_wall=spec.needs_wall, front_clearance=spec.front_clearance,
                             placement_filter=spec.placement_filter)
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

    def _object_spec(self, obj: RoomObject) -> ItemSpec:
        """A piece being moved keeps how it's used now: against a wall if it stands against one."""
        if obj.facing in ("north", "south") or obj.facing is None:
            along, into = obj.w, obj.d
        else:
            along, into = obj.d, obj.w
        walled = bool(obj.rect.touches_wall(self.room.bounds, tol=8))
        return ItemSpec(obj.name, along, into, obj.h, obj.category,
                        use=ItemUse(back_to_wall="required" if walled else "no", use_space_cm=obj.clearance))

    # -- public --------------------------------------------------------------

    def check(self, spec: ItemSpec) -> FitResult:
        """Every way the item's use allows, best first: the best one, with the others as options."""
        viewers = self._viewers(spec)
        if viewers and spec.placement_filter is None:
            spec.placement_filter = lambda p: self._faces(p, viewers)
        found: list[FitResult] = []
        failed: list[FitResult] = []
        for mode in spec.use.rests_on:
            if mode == "wall":
                results = self._check_wall(spec, viewers)
            elif mode == "furniture":
                results = self._check_surface(spec, viewers)
            elif spec.use.flat:
                results = [self._check_flat(spec)]
            else:
                results = [self._check_floor(spec)]
            for r in results:
                r.label = r.label or {"wall": "On the wall", "floor": "On the floor"}.get(mode)
                (failed if r.status == "does_not_fit" else found).append(r)
        if not found:
            res = FitResult(item=spec, status="does_not_fit")
            for f in failed:
                res.reasons += [x for x in f.reasons if x not in res.reasons]
                res.warnings += [x for x in f.warnings if x not in res.warnings]
                res.max_width_as_is_cm = res.max_width_as_is_cm or f.max_width_as_is_cm
            return res
        # Fits as it is beats needing to move things; otherwise the order the use gives.
        found.sort(key=lambda r: r.status != "fits")
        best, best.options = found[0], found[1:4]
        if not best.options:
            best.label = None
        if not spec.use.flat:
            self._delivery_warning(spec, best)
        return best

    # -- on the floor ------------------------------------------------------------

    def _check_floor(self, spec: ItemSpec) -> FitResult:
        room = self.room
        res = FitResult(item=spec, status="does_not_fit")
        if spec.height > room.height - 2:
            res.reasons.append(f"it is {spec.height:.0f} cm tall and your ceiling is about {room.height:.0f} cm")
            return res
        if min(spec.width, spec.depth) > min(room.width, room.depth) or \
                max(spec.width, spec.depth) > max(room.width, room.depth):
            res.reasons.append(f"its {spec.width:.0f} x {spec.depth:.0f} cm footprint is bigger than the room "
                               f"({room.width:.0f} x {room.depth:.0f} cm)")
            return res

        base = Scene.of(room)
        p = self._place(base, spec)
        if p is not None:
            res.status, res.placement = "fits", p
            res.spare_cm = self._spare(base, spec, p)
            self._near_notes(spec, p, res)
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
            self._near_notes(spec, placement, res)
            self._tightness_warning(res)
            return res

        res.reasons.extend(self._explain_failure(spec))
        if res.max_width_as_is_cm is not None:
            res.reasons.append(f"one up to about {res.max_width_as_is_cm:.0f} cm wide (at this depth) would fit; "
                               f"this one is {spec.width:.0f} cm")
        return res

    def _near_notes(self, spec: ItemSpec, p: Placement, res: FitResult) -> None:
        """Say where it is relative to what it belongs with, or that it couldn't go there."""
        wanted = [a for a in spec.use.near if a.relation != "on"]
        if not wanted:
            return
        bonus, where = self._anchor_bonus(p.rect, spec)
        if bonus > 0 and where:
            p.where = f"{describe_location(Placement(p.rect, p.facing, p.wall, 0), self.room)}, {where}"
        else:
            res.warnings.append(f"there's no room for it {wanted[0].relation.replace('_', ' ')} the "
                                f"{wanted[0].target}, so this spot is elsewhere")

    # -- flat on the floor: rugs, mats ----------------------------------------------

    def _check_flat(self, spec: ItemSpec) -> FitResult:
        """It lies flat, so furniture can stand on it and it never blocks a walkway.

        It goes where it's used (in front of or beside what it belongs with), else on open floor.
        If it may go under furniture, up to about half of it can be covered; if not, the floor must be clear.
        """
        room, use = self.room, spec.use
        res = FitResult(item=spec, status="does_not_fit")
        solid = [o for o in room.objects if o.z <= 0 and not _is_flat(o)]
        fixed = [o.rect for o in solid if not o.movable]
        loose = [o for o in solid if o.movable]
        at_door = any(t.name == "door" for a in use.near for t in self._targets(a))
        door_zones = [z for op in room.doors() if (z := op.keep_clear_zone(room)) is not None]

        def too_covered(frac: float, under: list[RoomObject]) -> bool:
            # Up to about half under furniture if it may go there; otherwise clear floor means clear.
            return frac > .55 if use.under_furniture else bool(under)

        def covered(r: Rect, own: frozenset[str] = frozenset()) -> tuple[float, list[RoomObject]]:
            area, under = 0.0, []
            for o in loose:
                if o.id in own:
                    continue
                ov = _overlap_area(r, o.rect)
                if ov > 1:
                    area += ov
                    under.append(o)
            return min(area / r.area, 1.0), under

        def allowed(r: Rect) -> bool:
            if not r.inside(room.bounds) or any(r.overlaps(f) for f in fixed):
                return False
            # A door would catch on it, unless it's thin and it belongs at the door.
            return not any(r.overlaps(z) for z in door_zones) or (at_door and spec.height <= THIN_ENOUGH_FOR_A_DOOR)

        def along_front(t: _Target, along: float, into: float, shift: float) -> Rect:
            cx, cy = t.rect.center
            fx, fy = FACE_VEC[t.facing]
            if t.facing in ("north", "south"):
                y = t.rect.y2 if fy > 0 else t.rect.y - into
                return Rect(cx + shift - along / 2, y, along, into)
            x = t.rect.x2 if fx > 0 else t.rect.x - into
            return Rect(x, cy + shift - along / 2, into, along)

        def beside(t: _Target, w: float, d: float) -> list[Rect]:
            r = t.rect
            cx, cy = r.center
            return [Rect(r.x - w - 2, cy - d / 2, w, d), Rect(r.x2 + 2, cy - d / 2, w, d),
                    Rect(cx - w / 2, r.y - d - 2, w, d), Rect(cx - w / 2, r.y2 + 2, w, d)]

        def where_text(r: Rect, base: str, own: frozenset[str]) -> str:
            under = covered(r, own)[1]
            return base + (f", partly under the {_names(under)}" if under else "")

        spots: list[Placement] = []
        sizes = {(spec.width, spec.depth), (spec.depth, spec.width)}
        for rank, a in enumerate(use.near):
            for t in self._targets(a):
                own = frozenset({t.obj.id}) if t.obj is not None else frozenset()
                rects: list[tuple[Rect, float]] = []
                if a.relation == "in_front_of" and t.facing:
                    for along, into in sizes:
                        for shift in sorted(np.arange(-60, 61, 5), key=abs):
                            # Long side along its front, the way you stand at it, and as centred as it can be.
                            rects.append((along_front(t, along, into, float(shift)),
                                          -abs(shift) * .2 - (20 if along < into else 0)))
                else:
                    rects = [(r, 0.0) for w, d in sizes for r in beside(t, w, d)]
                for r, adj in rects:
                    if not allowed(r):
                        continue
                    frac, under = covered(r, own)
                    if too_covered(frac, under):
                        continue
                    text = "just inside the door" if t.name == "door" else \
                        f"{a.relation.replace('_', ' ')} the {t.name}"
                    spots.append(Placement(r, None, None, 200 - 30 * rank + adj - 50 * frac,
                                           where=where_text(r, text, own)))
        if use.near and not spots:
            res.warnings.append(f"there's no room for it {use.near[0].relation.replace('_', ' ')} the "
                                f"{use.near[0].target}, so this spot is open floor")

        if not spots:
            step = 5.0 if spec.width * spec.depth < 20000 else 10.0
            for w, d in sizes:
                for x in np.arange(0, room.width - w + 1e-6, step):
                    for y in np.arange(0, room.depth - d + 1e-6, step):
                        r = Rect(float(x), float(y), w, d)
                        if not allowed(r):
                            continue
                        frac, under = covered(r)
                        if too_covered(frac, under):
                            continue
                        cx, cy = r.center
                        central = 1 - (abs(cx - room.width / 2) / room.width + abs(cy - room.depth / 2) / room.depth)
                        zone = describe_location(Placement(r, None, None, 0), room).replace("free-standing ", "")
                        spots.append(Placement(r, None, None, 50 * (1 - frac) + 30 * central,
                                               where=where_text(r, f"on the floor {zone}", frozenset())))
        if not spots:
            res.reasons.append("there's no stretch of floor that size that doesn't run into a door, built-in "
                               "fixtures or " + ("mostly furniture" if use.under_furniture else "furniture"))
            return res
        spots.sort(key=lambda p: -p.score)
        res.status, res.placement = "fits", spots[0]
        if at_door and any(spots[0].rect.overlaps(z) for z in door_zones):
            res.warnings.append(f"it's {spec.height:.1f} cm thick, so check the door opens over it")
        return res

    # -- on top of furniture --------------------------------------------------------

    def _surface_spot(self, spec: ItemSpec, o: RoomObject, taken: list[Rect]) -> Placement | None:
        """The clear spot on top of one piece nearest where people put things on it."""
        room = self.room
        if o.h + spec.height > room.height - 5:
            return None
        cx, cy = o.rect.center
        walls = o.rect.touches_wall(room.bounds, tol=8)
        facing = o.facing or (OPPOSITE[walls[0]] if walls else None)
        if walls and facing:
            # At the back, against the wall, towards one end: out of the way of whatever you do at the front.
            fx, fy = FACE_VEC[facing]
            if facing in ("east", "west"):
                tx, ty = cx - fx * o.w / 2, o.y + o.d * .25
            else:
                tx, ty = o.x + o.w * .25, cy - fy * o.d / 2
        else:
            tx, ty = cx, cy  # a free-standing table: the middle
        best: tuple[float, Rect] | None = None
        for w, d in {(spec.width, spec.depth), (spec.depth, spec.width)}:
            if w > o.w + 1e-6 or d > o.d + 1e-6:
                continue
            for x in np.arange(o.x, o.x + o.w - w + 1e-6, 2.5):
                for y in np.arange(o.y, o.y + o.d - d + 1e-6, 2.5):
                    r = Rect(float(x), float(y), w, d)
                    if any(r.overlaps(t, gap=OBJECT_GAP) for t in taken):
                        continue
                    dist = math.hypot(r.center[0] - tx, r.center[1] - ty)
                    if best is None or dist < best[0]:
                        best = (dist, r)
        if best is None:
            return None
        return Placement(best[1], facing, None, 0, z=o.h, mount="surface", support_id=o.id, support_name=o.name)

    def _check_surface(self, spec: ItemSpec, viewers: list) -> list[FitResult]:
        """On top of the pieces it belongs on, in the order given."""
        room = self.room
        on = [a for a in spec.use.near if a.relation == "on"]
        named = [(rank, o) for rank, a in enumerate(on) for o in self.resolve(a.target)]
        if not on:
            # Nothing named: any piece with a top at table-to-shelf height.
            named = [(5, o) for o in room.objects if o.z <= 0 and 40 <= o.h <= 130 and not _is_flat(o)]
        on_top: dict[str, list[Rect]] = {}
        for o in room.objects:
            if o.support:
                on_top.setdefault(o.support, []).append(o.rect)
        out, seen = [], set()
        for rank, o in named:
            if o.id in seen or o.z > 0:
                continue
            seen.add(o.id)
            p = self._surface_spot(spec, o, on_top.get(o.id, []))
            if p is None or (viewers and not self._faces(p, viewers)):
                continue
            view = (self._view_score(*p.rect.center, viewers) or 0) if viewers else 0
            p.score = 100 - 10 * rank + 30 * view
            r = FitResult(item=spec, status="fits", placement=p, label=f"On the {o.name}")
            r.warnings.append(f"the scan can't see what's already on the {o.name}, so make sure it has a clear "
                              f"spot about {spec.width:.0f} x {spec.depth:.0f} cm")
            out.append(r)
        out.sort(key=lambda r: -r.placement.score)
        if out:
            return out[:3]
        res = FitResult(item=spec, status="does_not_fit")
        if named:
            res.reasons.append(f"there's no clear spot big enough for it on the {_names([o for _, o in named])}"
                               + (" that you can see from where you sit" if viewers else ""))
        else:
            res.reasons.append("there's nothing in the room it can stand on" if not on else
                               f"the room has no {on[0].target} to put it on")
        return [res]

    # -- on a wall ---------------------------------------------------------------------

    def _check_wall(self, spec: ItemSpec, viewers: list) -> list[FitResult]:
        room = self.room
        centre = spec.use.mount_height_cm or DEFAULT_MOUNT_CM
        bottom = min(max(centre - spec.height / 2, 5.0), room.height - 10 - spec.height)
        res = FitResult(item=spec, status="does_not_fit")
        if bottom < 0:
            res.reasons.append(f"it is {spec.height:.0f} cm tall and your ceiling is about {room.height:.0f} cm")
            return [res]
        top = bottom + spec.height
        anchors = [t for a in spec.use.near for t in self._targets(a)]
        spans = []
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
                    if bottom < op.sill + (op.height or 120) and top > op.sill:
                        bad.append((op.offset - 5, op.offset + op.width + 5))
                else:
                    bad.append((op.offset - 10, op.offset + op.width + 10))
            for o in room.objects:
                if wall not in o.rect.touches_wall(room.bounds, tol=8):
                    continue
                if o.z + o.h > bottom - 5:
                    a0, a1 = (o.x, o.x + o.w) if horizontal else (o.y, o.y + o.d)
                    bad.append((a0 - 3, a1 + 3))
            n = int((length - 10 - spec.width) // STEP) + 1
            for i in range(max(n, 0)):
                off = 5 + i * STEP
                if not all(off + spec.width <= b0 or off >= b1 for b0, b1 in bad):
                    continue
                r = rect_against_wall(wall, off, spec.width, min(spec.depth, 15.0), room.width, room.depth)
                view = self._view_score(*r.center, viewers) if viewers else .5
                if view is None:
                    continue  # you couldn't see it from where you sit
                centre_pull = 1 - abs((off + spec.width / 2) - length / 2) / (length / 2)
                near = 0.0
                for t in anchors:  # above or beside what it belongs with, on the same wall
                    if wall in t.rect.touches_wall(room.bounds, tol=8):
                        a0, a1 = (t.rect.x, t.rect.x2) if horizontal else (t.rect.y, t.rect.y2)
                        gap = max(a0 - (off + spec.width), off - a1, 0)
                        near = max(near, 60 * (1 - min(gap, 100) / 100))
                score = 80 + 50 * view + 15 * centre_pull + near
                left = min([off - b1 for b0, b1 in bad if b1 <= off] + [off - 5])
                right = min([b0 - (off + spec.width) for b0, b1 in bad if b0 >= off + spec.width]
                            + [length - 5 - (off + spec.width)])
                spans.append(Placement(r, OPPOSITE[wall], wall, score, z=bottom, mount="wall",
                                       spare=max(min(left, right), 0)))
        if not spans:
            res.reasons.append(f"no wall has a free stretch {spec.width:.0f} cm wide at {bottom:.0f}-{top:.0f} cm up, "
                               "clear of windows, doors and tall furniture"
                               + (", where you can see it from where you sit" if viewers else ""))
            return [res]
        best = max(spans, key=lambda p: p.score)
        r = FitResult(item=spec, status="fits", placement=best, spare_cm=best.spare, label="On the wall")
        r.warnings.append("it hangs on the wall: use fixings rated for its weight (into studs for anything heavy)")
        return [r]

    # -- moving furniture to make room -------------------------------------------------

    def _search_rearrangement(self, base: Scene, spec: ItemSpec) -> tuple[Placement, list[Move]] | None:
        supports = {o.support for o in self.room.objects if o.support}
        movable = sorted((o for o in self.room.objects if o.movable and o.z <= 0 and o.id not in supports
                          and not _is_flat(o)), key=lambda o: o.rect.area)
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
                for cand in self._valid_placements(trial, self._object_spec(o), limit=40):
                    if abs(cand.rect.x - o.x) < 1 and abs(cand.rect.y - o.y) < 1:
                        continue  # same spot is not a move
                    found = cand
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
        empty = Scene(room, {o.id: (o.rect, o.facing) for o in room.objects if not o.movable and not _is_flat(o)})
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
    if result.placement:
        r = result.placement.rect
        new.objects.append(RoomObject(
            id="__new__", name=product_name, category=result.item.category, x=r.x, y=r.y, w=r.w, d=r.d,
            h=max(result.item.height, .5), facing=result.placement.facing, notes="proposed purchase",
            access_clearance=result.item.front_clearance, z=result.placement.z,
            support=result.placement.support_id,
        ))
    return new
