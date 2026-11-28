"""Axis-aligned rectangle geometry on the room's floor plan.

Coordinates are centimetres. The room occupies x in [0, width] and
y in [0, depth]; walls are named by compass direction:

    south: y = 0        north: y = depth
    west:  x = 0        east:  x = width

Every footprint is axis-aligned. Furniture is almost always parallel to a
wall, and keeping rectangles axis-aligned makes the fit search exact and fast.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Wall = Literal["north", "south", "east", "west"]
WALLS: tuple[Wall, ...] = ("south", "north", "west", "east")

# The direction a piece of furniture's front faces, i.e. where you stand to use it.
OPPOSITE: dict[Wall, Wall] = {"north": "south", "south": "north", "east": "west", "west": "east"}

EPS = 1e-6


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    w: float  # extent along x
    d: float  # extent along y

    @property
    def x2(self) -> float:
        return self.x + self.w

    @property
    def y2(self) -> float:
        return self.y + self.d

    @property
    def area(self) -> float:
        return max(self.w, 0.0) * max(self.d, 0.0)

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2, self.y + self.d / 2)

    def overlaps(self, other: Rect, gap: float = 0.0) -> bool:
        """True if the rectangles overlap, or are closer than ``gap``."""
        return (
            self.x < other.x2 + gap - EPS
            and other.x < self.x2 + gap - EPS
            and self.y < other.y2 + gap - EPS
            and other.y < self.y2 + gap - EPS
        )

    def intersection(self, other: Rect) -> Rect | None:
        x, y = max(self.x, other.x), max(self.y, other.y)
        x2, y2 = min(self.x2, other.x2), min(self.y2, other.y2)
        if x2 - x <= EPS or y2 - y <= EPS:
            return None
        return Rect(x, y, x2 - x, y2 - y)

    def inside(self, outer: Rect) -> bool:
        return (
            self.x >= outer.x - EPS
            and self.y >= outer.y - EPS
            and self.x2 <= outer.x2 + EPS
            and self.y2 <= outer.y2 + EPS
        )

    def inflate(self, by: float) -> Rect:
        return Rect(self.x - by, self.y - by, self.w + 2 * by, self.d + 2 * by)

    def clip(self, outer: Rect) -> Rect | None:
        return self.intersection(outer)

    def distance_to(self, other: Rect) -> float:
        """Shortest gap between two rectangles (0 if they touch or overlap)."""
        dx = max(other.x - self.x2, self.x - other.x2, 0.0)
        dy = max(other.y - self.y2, self.y - other.y2, 0.0)
        return (dx * dx + dy * dy) ** 0.5

    def front_zone(self, facing: Wall | None, depth: float) -> Rect | None:
        """The strip of floor in front of this footprint, ``depth`` cm deep.

        ``facing`` is the compass direction the front faces. A desk against the
        north wall faces south, so its front zone lies at smaller y.
        """
        if facing is None or depth <= 0:
            return None
        if facing == "south":
            return Rect(self.x, self.y - depth, self.w, depth)
        if facing == "north":
            return Rect(self.x, self.y2, self.w, depth)
        if facing == "west":
            return Rect(self.x - depth, self.y, depth, self.d)
        return Rect(self.x2, self.y, depth, self.d)

    def touches_wall(self, room: Rect, tol: float = 1.0) -> list[Wall]:
        walls: list[Wall] = []
        if abs(self.y - room.y) <= tol:
            walls.append("south")
        if abs(self.y2 - room.y2) <= tol:
            walls.append("north")
        if abs(self.x - room.x) <= tol:
            walls.append("west")
        if abs(self.x2 - room.x2) <= tol:
            walls.append("east")
        return walls

    def as_dict(self) -> dict[str, float]:
        return {"x": round(self.x, 1), "y": round(self.y, 1), "w": round(self.w, 1), "d": round(self.d, 1)}


def wall_length(wall: Wall, width: float, depth: float) -> float:
    return width if wall in ("north", "south") else depth


def rect_against_wall(
    wall: Wall, offset: float, along: float, into: float, width: float, depth: float
) -> Rect:
    """Footprint touching ``wall``: ``along`` cm along the wall, ``into`` cm into the room.

    ``offset`` is measured from the wall's low end (x = 0 for north/south walls,
    y = 0 for east/west walls).
    """
    if wall == "south":
        return Rect(offset, 0.0, along, into)
    if wall == "north":
        return Rect(offset, depth - into, along, into)
    if wall == "west":
        return Rect(0.0, offset, into, along)
    return Rect(width - into, offset, into, along)
