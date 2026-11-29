"""Turn keyframes into a room model with Claude's vision.

The model gets the frames in order, and returns a structured top-down plan:
room size, doors and windows, and each piece of furniture as a box. Scale
comes from objects of known size (doors, beds, outlets, ceiling height),
plus any measurement the user gives.
"""

from __future__ import annotations

import base64
import json
import logging

from ..llm import create_message, ensure_not_refused, text_of
from ..room import Opening, Room, RoomObject
from .frames import Frame

log = logging.getLogger(__name__)

WALL_ENUM = ["north", "south", "east", "west"]

ROOM_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["room_name", "width_cm", "depth_cm", "height_cm", "scale_reasoning", "uncertainty_cm",
                 "openings", "objects", "coverage_gaps", "notes", "single_room", "other_spaces"],
    "properties": {
        "room_name": {"type": "string"},
        "width_cm": {"type": "number", "description": "west-to-east interior size"},
        "depth_cm": {"type": "number", "description": "south-to-north interior size"},
        "height_cm": {"type": "number"},
        "scale_reasoning": {"type": "string"},
        "uncertainty_cm": {"type": "number"},
        "openings": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["kind", "wall", "offset_cm", "width_cm", "height_cm", "sill_cm", "label"],
                "properties": {
                    "kind": {"type": "string", "enum": ["door", "window", "opening"]},
                    "wall": {"type": "string", "enum": WALL_ENUM},
                    "offset_cm": {"type": "number"},
                    "width_cm": {"type": "number"},
                    "height_cm": {"type": "number"},
                    "sill_cm": {"type": "number"},
                    "label": {"type": "string"},
                },
            },
        },
        "objects": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "category", "x_cm", "y_cm", "size_x_cm", "size_y_cm", "height_cm", "facing",
                             "movable", "confidence"],
                "properties": {
                    "name": {"type": "string"},
                    "category": {"type": "string"},
                    "x_cm": {"type": "number", "description": "west edge of the footprint"},
                    "y_cm": {"type": "number", "description": "south edge of the footprint"},
                    "size_x_cm": {"type": "number"},
                    "size_y_cm": {"type": "number"},
                    "height_cm": {"type": "number"},
                    "facing": {"type": "string", "enum": WALL_ENUM + ["none"]},
                    "movable": {"type": "boolean"},
                    "confidence": {"type": "number"},
                },
            },
        },
        "coverage_gaps": {"type": "string"},
        "single_room": {"type": "boolean", "description": "false if the video walks through more than one room or floor"},
        "other_spaces": {"type": "string", "description": "the other rooms or floors seen, if any"},
        "notes": {"type": "string"},
    },
}

SYSTEM = """You are a careful interior surveyor. You turn a phone walk-through of a room into an accurate top-down floor plan that a furniture-fitting program will rely on. Mistakes mean someone buys a sofa that doesn't fit, so precision and honesty about uncertainty matter more than completeness."""

INSTRUCTIONS = """These {n} frames are in order from a video walking around one room.

Build the floor plan in centimetres with this convention:
- The wall the camera faces in FRAME 1 is NORTH. East is to its right, south behind the camera, west to its left.
- Origin is the south-west interior corner. x grows east (0 to width_cm), y grows north (0 to depth_cm).
- Openings: `offset_cm` is measured along the wall from its low end (from x=0 for north/south walls, from y=0 for east/west walls) to the opening's near edge. Use sill_cm 0 for doors.
- Objects: axis-aligned footprint boxes. x_cm/y_cm are the west and south edges; size_x_cm/size_y_cm are the extents along x and y. `facing` is the compass direction the usable front faces (a desk against the north wall faces south; drawers face out). Use "none" for things with no front (rugs, round tables, plants).
- Furniture against a wall should touch that wall exactly (e.g. y_cm + size_y_cm == depth_cm for the north wall). Footprints must not overlap and must stay inside the room.
- movable=false for built-ins, radiators, fixed closets, sinks and anything attached to the building.
- Include everything that takes floor space: beds, desks, chairs, shelves, dressers, plants, bins, floor lamps, rugs (as category "rug", height 1). Skip small items on top of furniture.

Getting scale right is the most important part. Anchor on objects with standard sizes and cross-check several:
interior doors ~80-90 cm wide and ~203-210 cm tall; door handles ~95 cm high; ceilings usually 240-275 cm; outlets ~30 cm and light switches ~120 cm high; twin bed 97x191, full 137x191, queen 152x203, king 193x203; desks ~75 cm high; dining chairs seat ~45 cm; standard floor tiles 30-60 cm; kitchen counters 90 cm.
Explain your anchors in scale_reasoning, and give an honest uncertainty_cm (typically 10-30).
If parts of the room were not visible, say which in coverage_gaps and make a conservative guess (assume a wall there, not open floor).
If the video moves through more than one room or floor (walking through a doorway into another room, up stairs, a hallway), set single_room to false, list the other spaces in other_spaces, and model ONLY the room that appears in most frames. Never merge several rooms into one plan.
{user_hint}
Return only the JSON."""


def reconstruct_room(frames: list[Frame], user_hint: str = "", name: str | None = None) -> tuple[Room, str | None]:
    """Returns the room, and a warning if the video covered more than one room or floor."""
    if not frames:
        raise ValueError("no frames to reconstruct from")
    content: list[dict] = []
    for i, f in enumerate(frames, start=1):
        content.append({"type": "text", "text": f"Frame {i} (t={f.t_sec:.1f}s)"})
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(f.jpeg).decode()},
        })
    hint = ""
    if user_hint.strip():
        hint = (f"\nThe owner says: \"{user_hint.strip()}\". Treat concrete measurements in it as ground truth "
                f"and scale everything else to match.")
    content.append({"type": "text", "text": INSTRUCTIONS.format(n=len(frames), user_hint=hint)})

    msg = create_message(
        "scan",
        max_tokens=16000,
        system=SYSTEM,
        messages=[{"role": "user", "content": content}],
        output_config={"effort": "high", "format": {"type": "json_schema", "schema": ROOM_SCHEMA}},
    )
    ensure_not_refused(msg)
    data = json.loads(text_of(msg))
    warning = None
    if data.get("single_room") is False:
        others = (data.get("other_spaces") or "other rooms").strip()
        warning = (f"This video seems to cover more than one space ({others}). I modelled only the main room. "
                   f"For the others, scan each room separately with its own video.")
    return room_from_scan(data, name=name), warning


def room_from_scan(data: dict, name: str | None = None) -> Room:
    """Convert the vision JSON into a sanitized Room."""
    width = max(float(data["width_cm"]), 100.0)
    depth = max(float(data["depth_cm"]), 100.0)
    room = Room(
        name=name or data.get("room_name") or "My room",
        width=width,
        depth=depth,
        height=max(float(data.get("height_cm") or 250), 180.0),
        source="video",
        scale_note=data.get("scale_reasoning", ""),
        uncertainty_cm=max(float(data.get("uncertainty_cm") or 15), 5.0),
        notes="; ".join(x for x in [data.get("coverage_gaps", ""), data.get("notes", "")] if x),
    )
    for op in data.get("openings", []):
        try:
            room.openings.append(Opening(
                kind=op["kind"], wall=op["wall"], offset=max(float(op["offset_cm"]), 0.0),
                width=max(float(op["width_cm"]), 30.0), height=max(float(op.get("height_cm") or 0), 0.0),
                sill=max(float(op.get("sill_cm") or 0), 0.0), label=op.get("label", ""),
            ))
        except (KeyError, ValueError) as exc:
            log.warning("skipping malformed opening %s: %s", op, exc)
    used_names: dict[str, int] = {}
    for ob in data.get("objects", []):
        try:
            nm = ob["name"].strip() or ob["category"]
            used_names[nm.lower()] = used_names.get(nm.lower(), 0) + 1
            if used_names[nm.lower()] > 1:
                nm = f"{nm} {used_names[nm.lower()]}"
            room.objects.append(RoomObject(
                name=nm, category=ob.get("category", "other"),
                x=float(ob["x_cm"]), y=float(ob["y_cm"]),
                w=max(float(ob["size_x_cm"]), 5.0), d=max(float(ob["size_y_cm"]), 5.0),
                h=max(float(ob["height_cm"]), 1.0),
                facing=None if ob.get("facing") in (None, "none") else ob["facing"],
                movable=bool(ob.get("movable", True)),
                confidence=min(max(float(ob.get("confidence", 0.6)), 0.0), 1.0),
            ))
        except (KeyError, ValueError) as exc:
            log.warning("skipping malformed object %s: %s", ob, exc)
    # Rugs don't block placement: furniture stands on them.
    room.objects = [o for o in room.objects if o.category != "rug"]
    return room.sanitize()
