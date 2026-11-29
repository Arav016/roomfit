"""The personal shopping agent: a Claude tool-use loop over the room and the deal search.

Claude decides what to search for and how to explain results. Code decides
what is true: every product's fit verdict comes from fit.py, and every budget
label from products.check_budget. The agent cannot call something "within
budget" or "fits" unless the tools said so.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from . import store
from .budget import BudgetExceeded
from .config import get_settings
from .fit import FitChecker, ItemSpec, ItemUse, apply_result
from .llm import create_message, ensure_not_refused, text_of
from .products import ProductSearchError, check_budget, search_products
from .products.base import Product, SearchResult
from .render import render_layout
from .room import Opening, Room, RoomObject, new_id
from .samples import SAMPLE_ID

log = logging.getLogger(__name__)

MAX_TURNS = 8
HISTORY_TURNS = 12
MAX_SEARCHES_PER_MESSAGE = 2  # each deal search costs real money; don't let the loop spiral
SEARCH_CACHE_SECONDS = 30 * 60

SYSTEM = """You are RoomFit, a personal shopping agent. You know the owner's room from a scan of a phone video, and you find furniture deals that actually fit in it. The owner chats with you on the RoomFit website, next to a 3D model of their room.

How you work:
- For "find me a <thing> under <budget>" requests, call find_furniture. It searches live deals, then checks every product against the room model with a geometric fit engine. Its verdicts and budget labels are the ground truth: never contradict them or round them in your favour.
- Searching costs money. Search once per request. If find_furniture returns an error, tell the owner plainly instead of retrying. Never repeat the same search.
- If the owner gives exact dimensions or a specific product, use check_item_fit.
- The owner may have several rooms (each scanned separately, e.g. "Bedroom, 1st floor"). Their room names are in the context line. If they mean a particular room, pass room="<name>"; if they ask where something would fit, or which room suits it, pass room="all" (fit checks are free; it's still one deal search). Use switch_room when they want to work on another room. Say which room each answer is about.
- If the owner corrects the room ("the room is actually 3.2 m wide", "the desk is gone", "the wardrobe is built in"), apply it with update_room before searching again.
- When you recommend an option that needs furniture moved, ALWAYS call show_layout for it, so the owner sees what you mean. Also show the layout for the top option that fits as-is.

Where things go (think it through for every item, including ones you've never placed before):
- The fit engine knows geometry, not what things are. With every find_furniture and check_item_fit you describe how the item is used, in "placement", and the engine follows that description for every product it checks. Think like someone who owns one: where does it stand, what is it used with, how do you use it?
  - rests_on: where it can go, best first. "floor", "furniture" (on top of a table, dresser, nightstand, desk or shelf) or "wall" (hung or mounted). Give every sensible option, e.g. a TV: ["wall", "furniture"]; a small vase: ["furniture"]; a floor lamp: ["floor"].
  - flat: true for things that lie flat on the floor (rugs, mats, play mats). Furniture can stand on them and you walk over them. under_furniture: may it lie partly under furniture (an area rug, a chair mat under a rolling chair) or does it need clear floor (a yoga mat, a doormat)?
  - back_to_wall: "required" if its back goes against a wall (bed headboard, dresser, bookshelf, desk), "preferred" if it usually does, "no" if it stands free (coffee table, rug, armchair in a reading corner).
  - use_space_cm: free floor needed in front of it to use it: drawers or doors opening, sitting down, pulling out a chair, standing at it. 0 for things you don't use from the front.
  - mount_height_cm: for "wall", how high its centre goes (eye level about 145, a TV seen from a bed or sofa about 110-120, a shelf above a desk about 120). Otherwise null.
  - near: what it belongs with in THIS room, best first, using names from the context line, a kind of furniture ("desk"), or "door"/"window". relation "on" (it stands on top of that piece), "in_front_of" (where you use that piece: a chair at a desk, a coffee table before the sofa, a doormat at the door, an anti-fatigue mat where you stand at the desk) or "beside" (a nightstand by the bed, a floor lamp by the armchair). Empty if it goes anywhere.
  - seen_from: pieces whose user must see its front, e.g. ["bed", "sofa"] for a TV. Empty for most things.
- Before you recommend a spot, ask yourself whether a person would really put it there. If the spot looks odd for how the thing is used, say so plainly and give the sensible alternative from its options. A spot "on the Desk" assumes there's a clear patch there, so say that.
- When something has no sensible place (a TV with nothing to stand on and no free wall), say what would make it work, e.g. a stand you could add, and offer to search for one.

How you answer (this matters most):
- Lead with the answer. Group the options in this order, and skip empty groups:
  1. Fits and within budget
  2. Fits if you rearrange: say exactly what moves where, in plain words
  3. Fits, but OVER budget: say clearly how much over, e.g. "$24 (12%) over your $200 budget"
- If nothing fits, say so plainly: "I checked N <things> on sale right now and none of them fit your room", then why (too deep for the free wall, too tall, and so on), and what size would fit. Never soften this into a maybe.
- Mention products whose dimensions weren't listed only as a short "couldn't verify" note. Never present them as fitting.
- If the fit tool warns that a fit is tight or the item may not fit through the door, pass that on.
- Say how it's placed, in the engine's words: "mounted on the south wall, facing the bed", "on top of the dresser", "in front of the desk". Mention fixings for anything that hangs on a wall.
- A result can come with "options": other sensible ways to place it (on the wall, on furniture they already have, on the floor, with any moves). Give the best one, then each other option in one short line.
- The website shows a price tag for every product you checked, with its price, discount, link, size and fit verdict, so don't repeat those details. Your message is the summary on top: 2-6 short lines. Say how many you checked, what the best pick is and why, what has to move for it, and anything over budget or tight.
- Plain text, short lines, "-" bullets if needed, no tables, no markdown headings, no links.
- If there's no room scan yet, tell the owner to upload a video walking slowly around the room (with "Scan my room": corners, doors and windows, about 30-60 seconds), and offer to search anyway without checking fit.
- Be honest about uncertainty: the room model comes from a video, so it is accurate to about the stated +/- cm."""


PLACEMENT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "description": "how the item is used, so the fit engine places it the way people really do",
    "required": ["rests_on", "flat", "under_furniture", "back_to_wall", "use_space_cm", "mount_height_cm", "near",
                 "seen_from"],
    "properties": {
        "rests_on": {"type": "array", "items": {"type": "string", "enum": ["floor", "furniture", "wall"]},
                     "description": "where it can go, best first"},
        "flat": {"type": "boolean", "description": "lies flat on the floor; furniture can stand on it"},
        "under_furniture": {"type": "boolean", "description": "for flat things: may lie partly under furniture"},
        "back_to_wall": {"type": "string", "enum": ["required", "preferred", "no"]},
        "use_space_cm": {"type": "number", "description": "free floor needed in front of it to use it"},
        "mount_height_cm": {"type": ["number", "null"], "description": "on a wall: height of its centre"},
        "near": {"type": "array", "description": "what it belongs with in this room, best first",
                 "items": {"type": "object", "additionalProperties": False, "required": ["target", "relation"],
                           "properties": {
                               "target": {"type": "string",
                                          "description": "a piece's name or id, a kind like 'desk', or 'door'/'window'"},
                               "relation": {"type": "string", "enum": ["on", "in_front_of", "beside"]}}}},
        "seen_from": {"type": "array", "items": {"type": "string"},
                      "description": "pieces whose user must see its front, e.g. the bed for a TV"},
    },
}


TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_rooms",
        "description": "List the owner's rooms (name, size, pieces) and which one is active.",
        "strict": True,
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {}, "required": []},
    },
    {
        "name": "switch_room",
        "description": "Make another of the owner's rooms the active one (the website switches to it too).",
        "strict": True,
        "input_schema": {"type": "object", "additionalProperties": False, "required": ["room"],
                         "properties": {"room": {"type": "string", "description": "room name or id"}}},
    },
    {
        "name": "get_room",
        "description": "Get the owner's current room model: size, doors, windows and furniture with positions (cm).",
        "strict": True,
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {}, "required": []},
    },
    {
        "name": "find_furniture",
        "description": "Search current deals for a type of furniture and check every result against the room. "
                       "Returns each product with its budget label and fit verdict (fits / fits_with_rearrangement "
                       "/ does_not_fit) and a layout_id for those that fit.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["category", "description", "budget", "currency", "room", "placement"],
            "properties": {
                "placement": PLACEMENT_SCHEMA,
                "room": {"type": ["string", "null"],
                         "description": "which of the owner's rooms: a name like 'bedroom upstairs', 'all' to "
                                        "check every room, or null for the active room"},
                "category": {"type": "string", "description": "e.g. desk, sofa, bookshelf, dresser, bed, wardrobe"},
                "description": {"type": "string", "description": "the owner's wording plus any style or size wishes"},
                "budget": {"type": ["number", "null"], "description": "maximum price, or null if none given"},
                "currency": {"type": "string", "description": "ISO code, default USD"},
            },
        },
    },
    {
        "name": "check_item_fit",
        "description": "Check whether an item with known dimensions fits in a room (or in every room).",
        "strict": True,
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["name", "category", "width_cm", "depth_cm", "height_cm", "room", "placement"],
            "properties": {
                "placement": PLACEMENT_SCHEMA,
                "room": {"type": ["string", "null"],
                         "description": "which of the owner's rooms: a name like 'bedroom upstairs', 'all' to "
                                        "check every room, or null for the active room"},
                "name": {"type": "string"},
                "category": {"type": "string"},
                "width_cm": {"type": "number", "description": "side to side as you face its front"},
                "depth_cm": {"type": "number", "description": "front to back"},
                "height_cm": {"type": "number"},
            },
        },
    },
    {
        "name": "update_room",
        "description": "Apply corrections from the owner to the room model.",
        # Not strict: with the placement schema, all strict tools together exceed the grammar size limit.
        # update_room reads its input defensively instead.
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["changes"],
            "properties": {
                "changes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["action", "target", "values"],
                        "properties": {
                            "action": {"type": "string",
                                       "enum": ["set_room_size", "rescale", "edit_object", "remove_object",
                                                "add_object", "set_movable"]},
                            "target": {"type": "string",
                                       "description": "object id or name; empty for room-level actions"},
                            "values": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["width", "depth", "height", "x", "y", "factor", "movable", "name",
                                             "category"],
                                "properties": {
                                    "width": {"type": ["number", "null"], "description": "cm; x-extent for objects"},
                                    "depth": {"type": ["number", "null"], "description": "cm; y-extent for objects"},
                                    "height": {"type": ["number", "null"]},
                                    "x": {"type": ["number", "null"]},
                                    "y": {"type": ["number", "null"]},
                                    "factor": {"type": ["number", "null"], "description": "for rescale"},
                                    "movable": {"type": ["boolean", "null"]},
                                    "name": {"type": ["string", "null"]},
                                    "category": {"type": ["string", "null"]},
                                },
                            },
                        },
                    },
                },
            },
        },
    },
    {
        "name": "show_layout",
        "description": "Attach a layout picture (from find_furniture or check_item_fit) to your reply.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["layout_id"],
            "properties": {"layout_id": {"type": "string"}},
        },
    },
]


@dataclass
class AgentReply:
    text: str
    layouts: list[str] = field(default_factory=list)
    room_id: str | None = None
    cards: list[dict] = field(default_factory=list)  # every product checked this turn, for the UI


class Session:
    """One reply's worth of state: the chat, the room, and what to attach."""

    def __init__(self, chat_key: str, owner: str | None = None, room_id: str | None = None) -> None:
        self.owner = owner
        self.chat_key = chat_key
        # The owner's own record says which room is active; each room has its own conversation.
        self.home = store.load_chat(chat_key)
        room_id = room_id or self.home.get("room_id")
        room = store.load_room(room_id) if room_id else None
        # Never work on a room this visitor isn't allowed to see.
        self.room: Room | None = room if store.owns(owner, room) or owner is None else None
        self.chat = store.load_room_chat(chat_key, self.room.id if self.room else None)
        self.layouts: list[str] = []
        self.cards: list[dict] = []
        self.produced_rearrangements: list[str] = []
        self.produced_fits: list[str] = []
        self.searches = 0
        self.settings = get_settings()

    # -- tools ----------------------------------------------------------------

    def get_room(self, _: dict) -> dict:
        if self.room is None:
            return {"error": "No room scanned yet. Ask the owner to send a video of the room."}
        return self.room.summary()

    # -- rooms ---------------------------------------------------------------

    def _my_rooms(self) -> list[Room]:
        """The owner's rooms; the shared sample only while they're using it."""
        rooms = store.list_rooms(self.owner) if self.owner else []
        if self.room is not None and all(r.id != self.room.id for r in rooms):
            rooms.append(self.room)
        return rooms

    def _resolve(self, ref: str | None) -> list[Room] | dict:
        """Which room(s) a request is about: the active one, a named one, or all of them."""
        if not ref or not ref.strip():
            return [self.room] if self.room else {"error": "No room scanned yet."}
        ref_l = ref.strip().lower()
        rooms = self._my_rooms()
        if ref_l in ("all", "all rooms", "every room", "any", "any room", "*"):
            return rooms or {"error": "No room scanned yet."}
        hit = next((r for r in rooms if r.id == ref or r.name.lower() == ref_l), None)
        if hit is None:
            words = [w for w in ref_l.replace(",", " ").split() if len(w) > 2]
            scored = sorted(((sum(w in r.name.lower() for w in words), r) for r in rooms), key=lambda t: -t[0])
            if scored and scored[0][0] > 0 and (len(scored) == 1 or scored[0][0] > scored[1][0]):
                hit = scored[0][1]
        if hit is None:
            names = ", ".join(r.name for r in rooms) or "none yet"
            return {"error": f"No room matching '{ref}'. Their rooms: {names}."}
        return [hit]

    def list_rooms(self, _: dict) -> dict:
        return {"rooms": [{"id": r.id, "name": r.name, "size_cm": f"{r.width:.0f} x {r.depth:.0f}",
                           "pieces": len(r.objects), "active": self.room is not None and r.id == self.room.id}
                          for r in self._my_rooms()]}

    def switch_room(self, args: dict) -> dict:
        rooms = self._resolve(args.get("room"))
        if isinstance(rooms, dict):
            return rooms
        if len(rooms) != 1:
            return {"error": "Name one room to switch to."}
        self.room = rooms[0]
        return {"ok": True, "active_room": self.room.name, "room": self.room.summary()}

    def _save_layout(self, res, out: dict, title: str, price_note: str, room: Room | None = None) -> str:
        room = room or self.room
        png = render_layout(room, res, title[:40], price_note)
        after = apply_result(room, res, title)
        return store.save_layout(png, {"room_id": room.id, "room_name": room.name, "owner": self.owner,
                                       "title": title, "price_note": price_note, "fit": out,
                                       "room_after": after.model_dump()})

    def _fit_rooms(self, rooms: list[Room], spec: ItemSpec, title: str, price_note: str) -> dict:
        """Fit-check in each room. The best room's verdict leads; the others ride along."""
        rank = {"fits": 0, "fits_with_rearrangement": 1, "does_not_fit": 2}
        results = []
        for room in rooms:
            checker = FitChecker(room, walkway=self.settings.walkway_cm)
            fit = self._fit_and_render(checker, ItemSpec(spec.name, spec.width, spec.depth, spec.height,
                                                         spec.category, use=ItemUse.from_dict(spec.use.to_dict())),
                                       title, price_note, room=room)
            fit["room_id"], fit["room_name"] = room.id, room.name
            results.append(fit)
        active = self.room.id if self.room else None
        results.sort(key=lambda f: (
            rank.get(f["status"], 3),
            -(f.get("spare_cm") or 0),
            f["room_id"] != active))
        best = results[0]
        if len(results) > 1:
            best["other_rooms"] = [{"room_id": f["room_id"], "room_name": f["room_name"], "status": f["status"],
                                    "summary": f["summary"], "layout_id": f.get("layout_id")} for f in results[1:]]
        return best

    def _fit_and_render(self, checker: FitChecker, spec: ItemSpec, title: str, price_note: str,
                        room: Room | None = None) -> dict:
        room = room or self.room
        res = checker.check(spec)
        out = res.to_dict(room)
        if res.status != "does_not_fit":
            layout_id = self._save_layout(res, out, title, price_note, room)
            out["layout_id"] = layout_id
            bucket = self.produced_rearrangements if res.status == "fits_with_rearrangement" else self.produced_fits
            bucket.append(layout_id)
            # Other sensible ways to place it (on the wall, on furniture, on the floor)
            for opt, opt_out in zip(res.options, out.get("options", [])):
                opt_out["layout_id"] = self._save_layout(opt, opt_out, title, price_note, room)
        return out

    def find_furniture(self, args: dict) -> dict:
        targets = self._resolve(args.get("room")) if (args.get("room") or self.room) else []
        if isinstance(targets, dict):
            return targets
        budget = args.get("budget")
        currency = (args.get("currency") or "USD").upper()
        use = ItemUse.from_dict(args.get("placement"))
        key = json.dumps([args["category"].strip().lower(), args["description"].strip().lower(), budget, currency])
        cache = {k: v for k, v in self.chat.get("search_cache", {}).items()
                 if time.time() - v["t"] < SEARCH_CACHE_SECONDS}
        if key in cache:
            found = SearchResult(products=[Product.model_validate(p) for p in cache[key]["products"]],
                                 source=cache[key]["source"], notes=cache[key]["notes"],
                                 without_dims=[Product.model_validate(p) for p in cache[key]["without_dims"]])
        else:
            if self.searches >= MAX_SEARCHES_PER_MESSAGE:
                return {"error": "Search limit for this message reached. Answer with what you already have."}
            self.searches += 1
            try:
                found = search_products(args["category"], args["description"], budget, currency,
                                        flat=use.flat)
            except ProductSearchError as exc:
                return {"error": str(exc)}
            cache[key] = {"t": time.time(), "source": found.source, "notes": found.notes,
                          "products": [p.model_dump() for p in found.products],
                          "without_dims": [p.model_dump() for p in found.without_dims]}
        self.chat["search_cache"] = dict(list(cache.items())[-5:])
        tol = self.settings.over_budget_tolerance
        rows: list[dict] = []
        way_over = 0
        for p in found.products:
            b = check_budget(p.price, budget, tol)
            if b.status == "over_budget":
                way_over += 1
                continue
            row = _product_row(p, b.text(currency))
            row["budget_status"] = b.status
            if not targets:
                row["fit"] = {"status": "unknown", "summary": "No room scan yet, so fit wasn't checked."}
            else:
                spec = ItemSpec(p.title, p.width_cm, p.depth_cm, p.height_cm, args["category"],
                                use=ItemUse.from_dict(use.to_dict()))
                note = f"${p.price:,.0f}" if currency == "USD" else f"{currency} {p.price:,.0f}"
                if b.status != "within_budget" and b.status != "no_budget":
                    note += f" - {b.text(currency)}"
                row["fit"] = self._fit_rooms(targets, spec, p.title, note)
            rows.append(row)
            self.cards.append(row)

        for p in found.without_dims[:5]:
            b = check_budget(p.price, budget, tol)
            if b.status != "over_budget":
                self.cards.append(_product_row(p, b.text(currency)) | {
                    "budget_status": b.status,
                    "fit": {"status": "unverified",
                            "summary": "The listing doesn't give dimensions, so I can't check the fit."}})

        order = {"fits": 0, "fits_with_rearrangement": 1, "unknown": 2, "does_not_fit": 3}
        border = {"within_budget": 0, "no_budget": 0, "slightly_over_budget": 1}
        rows.sort(key=lambda r: (order[r["fit"]["status"]], border.get(r["budget_status"], 2), r["price"]))
        result = {
            "source": found.source,
            "search_notes": found.notes,
            "checked": len(rows),
            "excluded_far_over_budget": way_over,
            "results": rows,
            "dimensions_not_listed": [{"title": p.title, "price": p.price, "url": p.url}
                                      for p in found.without_dims][:5],
            "fit_counts": {k: sum(1 for r in rows if r["fit"]["status"] == k)
                           for k in ("fits", "fits_with_rearrangement", "does_not_fit")},
        }
        if targets:
            result["rooms_checked"] = [r.name for r in targets]
            result["room_uncertainty_cm"] = max(r.uncertainty_cm for r in targets)
        self.chat["last_results"] = {"category": args["category"], "results": rows}
        return result

    def check_item_fit(self, args: dict) -> dict:
        targets = self._resolve(args.get("room"))
        if isinstance(targets, dict):
            return targets
        spec = ItemSpec(args["name"], args["width_cm"], args["depth_cm"], args["height_cm"], args["category"],
                        use=ItemUse.from_dict(args.get("placement")))
        fit = self._fit_rooms(targets, spec, args["name"], f"{args['width_cm']:.0f} x {args['depth_cm']:.0f} x "
                                                           f"{args['height_cm']:.0f} cm")
        self.cards.append({"product_id": f"custom-{len(self.cards)}", "title": args["name"], "retailer": "", "url": "",
                           "price": None, "currency": "USD", "original_price": None, "discount_pct": None,
                           "deal_note": "", "budget": "", "budget_status": "no_budget", "source": "custom",
                           "dimensions": f"{args['width_cm']:.0f} W x {args['depth_cm']:.0f} D x "
                                         f"{args['height_cm']:.0f} H cm", "fit": fit})
        return fit

    def update_room(self, args: dict) -> dict:
        if self.room is None:
            return {"error": "No room scanned yet."}
        applied, problems = [], []
        room = self.room.model_copy(deep=True)
        if room.id == SAMPLE_ID:
            # The sample is shared, so edits go into the owner's own private copy of it.
            room.id = new_id("room")
            room.name = "My copy of the sample bedroom"
            room.owner = self.owner
        for ch in args.get("changes", []):
            v = {k: val for k, val in (ch.get("values") or {}).items() if val is not None}
            action, target = ch["action"], ch.get("target", "")
            try:
                if action == "set_room_size":
                    room.width = v.get("width", room.width)
                    room.depth = v.get("depth", room.depth)
                    room.height = v.get("height", room.height)
                elif action == "rescale":
                    f = float(v["factor"])
                    room.width *= f
                    room.depth *= f
                    for o in room.objects:
                        o.x, o.y, o.w, o.d = o.x * f, o.y * f, o.w * f, o.d * f
                    for op in room.openings:
                        op.offset, op.width = op.offset * f, op.width * f
                elif action == "add_object":
                    room.objects.append(RoomObject(
                        name=v.get("name") or target or "Item", category=v.get("category", "other"),
                        x=v.get("x", 0), y=v.get("y", 0), w=v["width"], d=v["depth"], h=v.get("height", 75),
                        movable=v.get("movable", True)))
                else:
                    obj = room.find(target)
                    if obj is None:
                        problems.append(f"no object called '{target}'")
                        continue
                    if action == "remove_object":
                        room.objects.remove(obj)
                    elif action == "set_movable":
                        obj.movable = bool(v.get("movable", True))
                    elif action == "edit_object":
                        obj.w, obj.d, obj.h = v.get("width", obj.w), v.get("depth", obj.d), v.get("height", obj.h)
                        obj.x, obj.y = v.get("x", obj.x), v.get("y", obj.y)
                        obj.name = v.get("name", obj.name)
                        if "category" in v:
                            obj.category = v["category"]
                        if "movable" in v:
                            obj.movable = v["movable"]
                applied.append(f"{action} {target}".strip())
            except (KeyError, ValueError, TypeError) as exc:
                problems.append(f"{action} {target}: {exc}")
        self.room = room.sanitize()
        store.save_room(self.room)
        return {"applied": applied, "problems": problems, "room": self.room.summary()}

    def show_layout(self, args: dict) -> dict:
        lid = args["layout_id"]
        if store.load_layout_meta(lid) is None:
            return {"error": f"unknown layout_id {lid}"}
        if lid not in self.layouts:
            self.layouts.append(lid)
        return {"ok": True, "attached": lid}

    def dispatch(self, name: str, args: dict) -> dict:
        fn = getattr(self, name, None)
        if name not in {t["name"] for t in TOOLS} or fn is None:
            return {"error": f"unknown tool {name}"}
        return fn(args)


def _product_row(p: Product, budget_text: str) -> dict:
    return {
        "product_id": p.id, "title": p.title, "retailer": p.retailer, "url": p.url, "link": p.link,
        "price": p.price, "currency": p.currency, "original_price": p.original_price,
        "discount_pct": p.discount_pct(), "deal_note": p.deal_note, "dimensions": p.dims_text(),
        "budget": budget_text, "source": p.source,
    }


def _context_line(room: Room | None, rooms: list[Room] | None = None) -> str:
    if room is None:
        return "[No room scanned yet for this owner.]"
    others = [r.name for r in (rooms or []) if r.id != room.id]
    extra = f" Their other rooms: {', '.join(others)}." if others else ""
    pieces = ", ".join(f"{o.name} ({o.category}{', on the wall' if o.z > 0 else ''})" for o in room.objects[:40])
    return (f"[Active room: {room.name}, {room.width:.0f} x {room.depth:.0f} cm, "
            f"measurements +/-{room.uncertainty_cm:.0f} cm. In it: {pieces or 'nothing yet'}.{extra}]")


def run_agent(chat_key: str, user_text: str, owner: str | None = None, room_id: str | None = None) -> AgentReply:
    sess = Session(chat_key, owner, room_id)
    started_in = sess.room.id if sess.room else None
    history = sess.chat.get("history", [])[-HISTORY_TURNS * 2:]
    while history and history[0]["role"] != "user":
        history = history[1:]  # e.g. the scan's "Done" note: the conversation must open with the owner
    messages: list[dict] = [{"role": h["role"], "content": h["content"]} for h in history]
    messages.append({"role": "user", "content": f"{_context_line(sess.room, sess._my_rooms())}\n\n{user_text}"})

    final_text = ""
    for _ in range(MAX_TURNS):
        msg = create_message(
            "agent",
            max_tokens=16000,
            system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
            tools=TOOLS,
            tool_choice={"type": "auto"},
            messages=messages,
            output_config={"effort": "medium"},
        )
        ensure_not_refused(msg)
        if msg.stop_reason == "pause_turn":
            messages.append({"role": "assistant", "content": msg.content})
            continue
        calls = [b for b in msg.content if getattr(b, "type", None) == "tool_use"]
        if not calls:
            final_text = text_of(msg).strip()
            break
        messages.append({"role": "assistant", "content": msg.content})
        results = []
        for call in calls:
            try:
                out = sess.dispatch(call.name, dict(call.input))
                results.append({"type": "tool_result", "tool_use_id": call.id,
                                "content": json.dumps(out, ensure_ascii=False)})
            except BudgetExceeded:
                raise  # out of money for today: stop the whole turn, not just this tool
            except Exception as exc:  # report tool failures to the model instead of crashing the chat
                log.exception("tool %s failed", call.name)
                results.append({"type": "tool_result", "tool_use_id": call.id, "is_error": True,
                                "content": f"{type(exc).__name__}: {exc}"})
        messages.append({"role": "user", "content": results})
    else:
        final_text = "Sorry, that took too many steps. Could you ask in a simpler way?"

    # Safety net: if the model attached no pictures, attach the best option of each
    # kind, so a "move your bed" suggestion never arrives without its layout.
    if not sess.layouts:
        sess.layouts += sess.produced_fits[:1] + sess.produced_rearrangements[:1]

    turn = [{"role": "user", "content": user_text},
            # The price tags ride along so the website can show them again when you come back to this room.
            {"role": "assistant", "content": final_text or "(no reply)", "cards": sess.cards}]
    ended_in = sess.room.id if sess.room else None
    if ended_in != started_in:
        # The agent switched rooms, or made a private copy of the sample: the turn belongs to the room it ended in.
        store.save_chat(sess.chat)  # keeps the search cache
        target = store.load_room_chat(chat_key, ended_in)
        copied = sess.room is not None and started_in == SAMPLE_ID and not target.get("history")
        if copied:
            target["history"] = list(sess.chat.get("history", []))
        target["search_cache"] = sess.chat.get("search_cache", {})
        target["last_results"] = sess.chat.get("last_results")
        sess.chat = target
    sess.chat.setdefault("history", []).extend(turn)
    store.save_chat(sess.chat)
    sess.home["room_id"] = ended_in
    store.save_chat(sess.home)
    return AgentReply(text=final_text, layouts=sess.layouts[:4], room_id=ended_in, cards=sess.cards)
