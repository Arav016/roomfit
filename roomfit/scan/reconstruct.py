"""Turn keyframes into a room model with Claude's vision.

Two passes over the same frames:
  1. Draft: the model logs what each frame shows (which wall, tilted or overhead),
     then returns a structured top-down plan: room size, doors and windows, and
     each piece of furniture as a box.
  2. Check: the draft is drawn as a floor plan and shown back next to the frames,
     and the model corrects positions, sizes and anything it missed.
The frames are prompt-cached, so the second pass costs little extra.
Scale comes from objects of known size (doors, beds, outlets, ceiling height),
plus any measurement the user gives.
"""

from __future__ import annotations

import base64
import json
import logging

from ..budget import BudgetExceeded
from ..llm import create_message, ensure_not_refused, text_of
from ..render import render_room
from ..room import Opening, Room, RoomObject
from .frames import Frame

log = logging.getLogger(__name__)

WALL_ENUM = ["north", "south", "east", "west"]

ROOM_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["frame_log", "layout_reasoning", "room_name", "width_cm", "depth_cm", "height_cm",
                 "scale_reasoning", "uncertainty_cm", "openings", "objects", "coverage_gaps", "notes",
                 "single_room", "other_spaces"],
    "properties": {
        "frame_log": {
            "type": "array",
            "description": "one short entry per frame, in order, written before the plan",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["frame", "turn", "camera_faces", "view", "sees"],
                "properties": {
                    "frame": {"type": "integer"},
                    "turn": {"type": "string", "enum": ["start", "same", "left", "right", "around", "unclear"],
                             "description": "which way the camera turned since the previous frame"},
                    "camera_faces": {"type": "string", "enum": WALL_ENUM + ["unclear"]},
                    "view": {"type": "string", "enum": ["level", "tilted", "sideways", "looking_down", "close_up"]},
                    "sees": {"type": "string", "description": "a few words: the main things in view and where"},
                },
            },
        },
        "layout_reasoning": {"type": "string",
                             "description": "how the frames fit together: what is along each wall and in the middle"},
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
                "required": ["name", "category", "x_cm", "y_cm", "size_x_cm", "size_y_cm", "height_cm", "z_cm",
                             "facing", "movable", "use_space_cm", "confidence"],
                "properties": {
                    "name": {"type": "string"},
                    "category": {"type": "string"},
                    "x_cm": {"type": "number", "description": "west edge of the footprint"},
                    "y_cm": {"type": "number", "description": "south edge of the footprint"},
                    "size_x_cm": {"type": "number"},
                    "size_y_cm": {"type": "number"},
                    "height_cm": {"type": "number"},
                    "z_cm": {"type": "number", "description": "bottom edge above the floor; 0 unless wall-mounted"},
                    "facing": {"type": "string", "enum": WALL_ENUM + ["none"]},
                    "movable": {"type": "boolean"},
                    "use_space_cm": {"type": "number",
                                     "description": "free floor needed in front of it to use it: to open its "
                                                    "drawers or doors, sit on it, pull out a chair, walk to it. "
                                                    "0 if nothing is used from the front"},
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

INSTRUCTIONS = """These {n} frames are in order from a phone video walking around one room.

First fill frame_log: for every frame, which way the camera turned since the previous frame, which wall it faces, how it was held, and what it shows. Track the heading through the walk: compare what each frame shares with the one before, and turn left or right from there instead of guessing each frame on its own. People film casually: the phone is often tilted, turned sideways, raised overhead or pointed down. In a sideways frame, find the floor first: that side is down, which tells you which way the phone was rotated and so which side is the person's left. Getting left and right the wrong way round mirrors the whole room, so check it. Frames looking down from above are the best evidence for where things are relative to each other, so lean on them. Close-ups say what an object is, not where it is. Then, in layout_reasoning, connect the frames: follow the walk around the room, and say what stands along each wall and in the middle and what is next to what. Use the same object in several frames to tie views together.

Then build the floor plan in centimetres with this convention:
- The wall with the entrance (the door the person comes in through, usually the first door seen) is SOUTH. Standing in that doorway looking into the room, the far wall is NORTH, your left is WEST and your right is EAST. If no entrance door is visible, the wall the camera faces in frame 1 is NORTH.
- Origin is the south-west interior corner. x grows east (0 to width_cm), y grows north (0 to depth_cm).
- Openings: `offset_cm` is measured along the wall from its low end (from x=0 for north/south walls, from y=0 for east/west walls) to the opening's near edge. Use sill_cm 0 for doors. Glass walls count as windows.
- Objects: axis-aligned footprint boxes. x_cm/y_cm are the west and south edges; size_x_cm/size_y_cm are the extents along x and y. `facing` is the compass direction the usable front faces (a desk against the north wall faces south; a sofa faces where you look when sitting on it). Use "none" for things with no front (round tables, ottomans, plants).
- Furniture against a wall should touch that wall exactly (e.g. y_cm + size_y_cm == depth_cm for the north wall). Footprints must not overlap and must stay inside the room. Keep the real gaps between pieces: walkways matter.
- movable=false for built-ins, radiators, fixed closets, sinks, booths fixed to the floor and anything attached to the building.
- Include everything that takes floor space: beds, sofas, desks, tables, chairs and stools (each one), shelves, dressers, ottomans, plants, bins, floor lamps, rugs (as category "rug", height 1). Skip small items on top of furniture.
- Wall-mounted things (TVs, mirrors, shelves, whiteboards): include them against their wall with a shallow size (5-10 cm deep) and z_cm = height of their bottom edge. They don't take floor space. Everything else has z_cm 0.

Not every space is a plain box. Lounges, studios and open-plan rooms have alcoves, nooks, partitions, pillars and booths. Model the rectangle that bounds the usable floor, then fill every part of it that you can't walk on or place furniture in (alcove side walls, partition walls, pillars, a missing corner of an L-shaped room) with category "structure" boxes: movable=false, full ceiling height for walls and pillars, the real height for half-walls. A built-in nook with a desk is a "desk" (movable=false) between two "structure" walls.

Getting scale right matters most. Anchor on objects with standard sizes and cross-check several:
interior doors ~80-90 cm wide and ~203-210 cm tall; door handles ~95 cm high; ceilings usually 240-275 cm; outlets ~30 cm and light switches ~120 cm high; twin bed 97x191, full 137x191, queen 152x203, king 193x203; desks ~75 cm high; dining chairs seat ~45 cm and bar stools ~65-75 cm; sofa seats ~45 cm high and ~85-95 cm deep, ~70 cm per seat cushion; carpet tiles are usually 50x50 cm or 25x100 cm planks, floor tiles 30-60 cm; ceiling tiles 60 cm; kitchen counters 90 cm.
Count repeating units (floor tiles, ceiling tiles, seat cushions, window panes) along each wall to get its length. Explain your anchors in scale_reasoning, and give an honest uncertainty_cm (typically 10-40).
If parts of the room were not visible, say which in coverage_gaps and make a conservative guess (assume a wall there, not open floor).
If the video moves through more than one room or floor (walking through a doorway into another room, up stairs, a hallway), set single_room to false, list the other spaces in other_spaces, and model ONLY the room that appears in most frames. Never merge several rooms into one plan.
{user_hint}{layout}
Return only the JSON."""

CHECK = """Here is your draft plan drawn from above: north is up, x grows to the right (east), y grows up (north). Furniture is labelled by name.

Check it against the frames, piece by piece. First, stand in the entrance on the south wall and look north: is everything on the correct side, left (west) or right (east)? If the owner described the room, it must match their description. A mirrored plan is the most common mistake. For each object, find the frames that show it and confirm which wall it is against, what it stands next to, which way it faces, and that its size matches the things around it. Check the room's proportions against the counted floor tiles and the door. Look for anything that takes floor space but is missing, any duplicates (the same piece seen from two angles counted twice), and alcoves or partitions that should be "structure".

Return the complete corrected plan in the same format, with an updated frame_log and layout_reasoning. If the draft is right, return it unchanged."""


def _frame_content(frames: list[Frame]) -> list[dict]:
    content: list[dict] = []
    for i, f in enumerate(frames, start=1):
        content.append({"type": "text", "text": f"Frame {i} (t={f.t_sec:.1f}s)"})
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(f.jpeg).decode()},
        })
    # Cache the frames: the check pass sends the same prefix again.
    content[-1]["cache_control"] = {"type": "ephemeral"}
    return content


def _ask(messages: list[dict]):
    msg = create_message(
        "scan",
        stream=True,  # a long call; streaming keeps the gateway connection alive
        max_retries=1,  # a retried scan pays again for the whole video
        max_tokens=32000,
        system=SYSTEM,
        messages=messages,
        # The frame log and layout notes are the reasoning, written out; medium effort
        # keeps hidden thinking from eating the output budget.
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": ROOM_SCHEMA}},
    )
    ensure_not_refused(msg)
    if getattr(msg, "stop_reason", None) == "max_tokens":
        raise ValueError("The room description ran too long. Try a shorter video.")
    return json.loads(text_of(msg)), msg


def reconstruct_room(frames: list[Frame], user_hint: str = "", name: str | None = None,
                     check: bool = True, layout: str = "") -> tuple[Room, str | None]:
    """Returns the room, and a warning if the video covered more than one room or floor."""
    if not frames:
        raise ValueError("no frames to reconstruct from")
    hint = ""
    if user_hint.strip():
        hint = (f"\nThe owner says: \"{user_hint.strip()}\". Treat concrete measurements in it as ground truth "
                f"and scale everything else to match.")
    described = ""
    if layout.strip():
        described = (f"\nThe owner describes the room as you walk in: \"{layout.strip()}\". They were there, so this is "
                     f"fact: \"on the left as you walk in\" means the west side and \"on the right\" the east side. "
                     f"Where the frames are unclear, follow the description.")
    first = {"role": "user", "content": _frame_content(frames) + [
        {"type": "text", "text": INSTRUCTIONS.format(n=len(frames), user_hint=hint, layout=described)}]}
    data, msg = _ask([first])

    if check:
        try:
            draft = room_from_scan(data, name=name)
            plan = base64.standard_b64encode(render_room(draft)).decode()
            data, _ = _ask([first, {"role": "assistant", "content": msg.content}, {"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": plan}},
                {"type": "text", "text": CHECK},
            ]}])
        except BudgetExceeded:
            raise
        except Exception as exc:  # the draft is still a usable plan; never lose it over the check
            log.warning("scan check pass failed, keeping the draft: %s", exc)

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
                z=max(float(ob.get("z_cm") or 0), 0.0),
                facing=None if ob.get("facing") in (None, "none") else ob["facing"],
                movable=bool(ob.get("movable", True)),
                access_clearance=_use_space(ob.get("use_space_cm")),
                confidence=min(max(float(ob.get("confidence", 0.6)), 0.0), 1.0),
            ))
        except (KeyError, ValueError) as exc:
            log.warning("skipping malformed object %s: %s", ob, exc)
    # Rugs and other flat things don't block placement: furniture stands on them.
    room.objects = [o for o in room.objects if o.h > 3 or o.z > 0]
    return room.sanitize()


def _use_space(v) -> float | None:
    try:
        return min(max(float(v), 0.0), 200.0)
    except (TypeError, ValueError):
        return None
