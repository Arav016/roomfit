"""Top-down floor-plan images: the room as-is, or a proposed layout.

A proposed layout shows the new item in a highlight colour. Each piece that has
to move is drawn as a dashed ghost where it is now, plus an arrow to where it goes.
PNG output, so the chat can show it inline and you can save or share it.
"""

from __future__ import annotations

import io
import math

from PIL import Image, ImageDraw, ImageFont

from .fit import FitResult
from .geometry import Rect
from .room import FLOOR_COVERINGS, Room

BG = (250, 248, 244)
FLOOR = (255, 255, 255)
WALL = (40, 40, 46)
GRID = (236, 233, 227)
OBJ_FILL = (214, 220, 228)
OBJ_FIXED = (190, 190, 196)
OBJ_EDGE = (92, 104, 120)
NEW_FILL = (255, 196, 92)
NEW_EDGE = (196, 112, 0)
MOVED_FILL = (170, 214, 188)
MOVED_EDGE = (36, 122, 74)
DOOR = (150, 96, 40)
WINDOW = (64, 150, 220)
ZONE = (255, 232, 196)
TEXT = (30, 30, 36)
MUTED = (110, 110, 120)


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "Arial.ttf", "arial.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


class _Canvas:
    def __init__(self, room: Room, px: int = 900, header: int = 70, footer: int = 0) -> None:
        self.room = room
        margin = 50
        self.scale = (px - 2 * margin) / max(room.width, room.depth)
        self.w = int(room.width * self.scale) + 2 * margin
        self.h = int(room.depth * self.scale) + 2 * margin + header + footer
        self.ox, self.oy = margin, margin + header
        self.img = Image.new("RGB", (self.w, self.h), BG)
        self.d = ImageDraw.Draw(self.img)

    def pt(self, x: float, y: float) -> tuple[float, float]:
        # Room y grows north; image y grows down, so north is at the top of the image.
        return (self.ox + x * self.scale, self.oy + (self.room.depth - y) * self.scale)

    def box(self, r: Rect) -> tuple[float, float, float, float]:
        x0, y0 = self.pt(r.x, r.y2)
        x1, y1 = self.pt(r.x2, r.y)
        return (x0, y0, x1, y1)

    def dashed_rect(self, r: Rect, color, width: int = 2, dash: int = 8) -> None:
        x0, y0, x1, y1 = self.box(r)
        for (ax, ay, bx, by) in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
            length = math.hypot(bx - ax, by - ay)
            n = max(int(length // dash), 1)
            for i in range(0, n, 2):
                t0, t1 = i / n, min((i + 1) / n, 1)
                self.d.line((ax + (bx - ax) * t0, ay + (by - ay) * t0, ax + (bx - ax) * t1, ay + (by - ay) * t1),
                            fill=color, width=width)

    def arrow(self, a: tuple[float, float], b: tuple[float, float], color, width: int = 3) -> None:
        self.d.line((*a, *b), fill=color, width=width)
        ang = math.atan2(b[1] - a[1], b[0] - a[0])
        size = 14
        p1 = (b[0] - size * math.cos(ang - 0.45), b[1] - size * math.sin(ang - 0.45))
        p2 = (b[0] - size * math.cos(ang + 0.45), b[1] - size * math.sin(ang + 0.45))
        self.d.polygon([b, p1, p2], fill=color)

    def label(self, r: Rect, text: str, font, color=TEXT) -> None:
        x0, y0, x1, y1 = self.box(r)
        max_w = max(x1 - x0 - 6, 20)
        words, lines, cur = text.split(), [], ""
        for w_ in words:
            trial = f"{cur} {w_}".strip()
            if self.d.textlength(trial, font=font) <= max_w or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = w_
        if cur:
            lines.append(cur)
        lines = lines[:3]
        lh = font.size + 2 if hasattr(font, "size") else 14
        total = lh * len(lines)
        cy = (y0 + y1) / 2 - total / 2
        widest = max(self.d.textlength(ln, font=font) for ln in lines)
        cx = (x0 + x1) / 2
        self.d.rounded_rectangle((cx - widest / 2 - 4, cy - 2, cx + widest / 2 + 4, cy + total + 1),
                                 radius=4, fill=(255, 255, 255))
        for ln in lines:
            tw = self.d.textlength(ln, font=font)
            self.d.text((cx - tw / 2, cy), ln, fill=color, font=font)
            cy += lh


def _draw_room(c: _Canvas, room: Room, skip_ids: set[str] = frozenset(), show_zones: bool = True,
               under: Rect | None = None) -> None:
    f_small = _font(13)
    c.d.rectangle(c.box(room.bounds), fill=FLOOR)
    # 50 cm grid so the scale is readable at a glance
    step = 50
    for gx in range(step, int(room.width), step):
        c.d.line((*c.pt(gx, 0), *c.pt(gx, room.depth)), fill=GRID, width=1)
    for gy in range(step, int(room.depth), step):
        c.d.line((*c.pt(0, gy), *c.pt(room.width, gy)), fill=GRID, width=1)

    if show_zones:
        for op in room.doors():
            z = op.keep_clear_zone(room)
            if z:
                c.d.rectangle(c.box(z), fill=ZONE)

    c.d.rectangle(c.box(room.bounds), outline=WALL, width=6)

    for op in room.openings:
        span = op.span_rect(room, into=0.01)
        x0, y0, x1, y1 = c.box(span)
        color = WINDOW if op.kind == "window" else DOOR
        if op.kind == "window":
            c.d.rectangle((x0 - 3, y0 - 3, x1 + 3, y1 + 3), fill=color)
        else:
            c.d.rectangle((x0 - 4, y0 - 4, x1 + 4, y1 + 4), fill=FLOOR)
            # Door leaf swing arc
            if op.kind == "door" and (op.swing is None or op.swing > 0):
                z = op.keep_clear_zone(room)
                zx0, zy0, zx1, zy1 = c.box(z)
                c.d.rectangle((zx0, zy0, zx1, zy1), outline=color, width=1)
            c.d.rectangle((x0 - 2, y0 - 2, x1 + 2, y1 + 2), outline=color, width=3)

    if under is not None:  # a new rug or mat: the furniture stands on it
        c.d.rectangle(c.box(under), fill=NEW_FILL, outline=NEW_EDGE, width=3)
    for o in room.objects:
        if o.id in skip_ids or o.id == "__new__":
            continue
        fill = OBJ_FILL if o.movable else OBJ_FIXED
        c.d.rectangle(c.box(o.rect), fill=fill, outline=OBJ_EDGE, width=2)
        c.label(o.rect, o.name, f_small)


def _header(c: _Canvas, title: str, subtitle: str) -> None:
    c.d.text((c.ox, 16), title, fill=TEXT, font=_font(22))
    c.d.text((c.ox, 44), subtitle, fill=MUTED, font=_font(14))


def _compass(c: _Canvas) -> None:
    x, y = c.w - 40, 30
    c.d.text((x - 5, y - 22), "N", fill=MUTED, font=_font(14))
    c.arrow((x, y + 22), (x, y), MUTED, width=2)


def render_room(room: Room, px: int = 900) -> bytes:
    c = _Canvas(room, px)
    _draw_room(c, room)
    _header(c, room.name, f"{room.width:.0f} x {room.depth:.0f} cm, ceiling {room.height:.0f} cm. "
                          f"Grey: fixed. Blue-grey: movable. Orange zone: keep clear for the door.")
    _compass(c)
    return _png(c.img)


def render_layout(room: Room, result: FitResult, product_name: str, price_note: str = "", px: int = 900) -> bytes:
    """The room with the proposed item placed and any moves drawn as arrows."""
    c = _Canvas(room, px, footer=110)
    moved = {m.object_id for m in result.moves}
    flat = result.item.category in FLOOR_COVERINGS and result.placement is not None
    _draw_room(c, room, skip_ids=moved, under=result.placement.rect if flat else None)
    f_small, f_bold = _font(13), _font(15)

    for m in result.moves:
        c.dashed_rect(m.old, MOVED_EDGE)
    for m in result.moves:
        c.d.rectangle(c.box(m.new.rect), fill=MOVED_FILL, outline=MOVED_EDGE, width=3)
    if result.companion:  # something else you'd buy for this option, e.g. a TV stand
        _, sp = result.companion
        c.d.rectangle(c.box(sp.rect), fill=(214, 232, 248), outline=NEW_EDGE, width=2)
        c.dashed_rect(sp.rect, NEW_EDGE, width=2)
    if result.placement:
        r = result.placement.rect
        if flat:
            c.dashed_rect(r, NEW_EDGE, width=3)
        else:
            c.d.rectangle(c.box(r), fill=NEW_FILL, outline=NEW_EDGE, width=4)
        if result.placement.facing:
            front = r.front_zone(result.placement.facing, result.item.front_clearance or 0)
            if front is not None and front.area > 0:
                c.dashed_rect(front, NEW_EDGE, width=1, dash=6)
    for m in result.moves:
        a = c.pt(*m.old.center)
        b = c.pt(*m.new.rect.center)
        if math.hypot(b[0] - a[0], b[1] - a[1]) > 12:
            c.arrow(a, b, MOVED_EDGE)
    for m in result.moves:
        c.label(m.new.rect, f"{m.name} (moved)", f_small, color=MOVED_EDGE)
    if result.placement:
        c.label(result.placement.rect, product_name, f_bold)

    status = {"fits": "Fits as-is", "fits_with_rearrangement": "Fits if you move things",
              "does_not_fit": "Does not fit"}[result.status]
    _header(c, f"{status}: {product_name}"[:70], price_note or f"{result.item.width:.0f} x {result.item.depth:.0f} x "
                                                              f"{result.item.height:.0f} cm")
    _compass(c)

    # Footer: the plain-English instructions, wrapped
    y = c.h - 100
    max_w = c.w - 2 * c.ox
    for i, para in enumerate([result.summary(room) + "."] + [f"Note: {w}." for w in result.warnings[:2]]):
        for ln in _wrap(c, para, f_small, max_w):
            if y > c.h - 18:
                break
            c.d.text((c.ox, y), ln, fill=TEXT if i == 0 else MUTED, font=f_small)
            y += 18
    return _png(c.img)


def _wrap(c: _Canvas, text: str, font, max_w: float) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if c.d.textlength(trial, font=font) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()
