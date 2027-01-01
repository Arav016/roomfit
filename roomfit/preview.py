"""See it in your room: paint a deal into a real photo from your own scan video.

The 3D model says whether something fits. This shows what it would look like:

1. Find the frames of the scan video that show the spot where the item goes: the widest
   view of the room first, then other angles. Claude (Haiku, cheap) compares the frames with
   the layout plan and says which, and where in each photo the item belongs.
2. An image-editing model (through OpenRouter) adds the product to the widest view, at that
   spot, at real size, leaving the rest of the room as it is. Another angle is painted only when
   asked for, matching the first picture so both show the same piece.

The picture is an illustration, not a measurement: the fit verdict always comes from fit.py.
Pictures cost real money (OpenRouter credits), so they have their own small daily caps,
separate from the Claude budget, and each one is made once and kept.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import threading
import time
from pathlib import Path

import httpx
from PIL import Image

from . import ledger, store
from .ledger import LedgerUnavailable
from .config import get_settings
from .llm import create_message, ensure_not_refused, text_of

log = logging.getLogger(__name__)

PICKER_MODEL = "claude-haiku-5-5"
DEFAULT_IMAGE_MODEL = "google/gemini-3.1-flash-image"
OPENROUTER_URL = "https://openrouter.ai/api/v1"
PICTURE_ESTIMATE = 0.08  # headroom per picture; a Gemini 3.1 Flash Image picture measured $0.068

_lock = threading.Lock()


class PreviewError(RuntimeError):
    """Something the visitor should be told in plain words."""


# --- caps -------------------------------------------------------------------

def _cap(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


# Pictures that were paid for but couldn't be saved to the ledger yet.
_unsaved: list[tuple[str, float]] = []


def _ledger() -> dict:
    today = time.strftime("%Y-%m-%d", time.gmtime())
    data = ledger.read("picture_spend")  # raises LedgerUnavailable
    return data if data.get("day") == today else {"day": today, "total": 0.0, "pictures": {}}


def _flush_locked() -> bool:
    if not _unsaved:
        return True
    try:
        data = _ledger()
        for owner, usd in _unsaved:
            data["total"] = round(data["total"] + usd, 5)
            data["pictures"][owner] = data["pictures"].get(owner, 0) + 1
        ledger.write("picture_spend", data)
    except LedgerUnavailable as exc:
        log.warning("Picture spend not saved yet: %s", exc)
        return False
    _unsaved.clear()
    return True


def blocked(owner: str, tier: str) -> str | None:
    """None if this visitor may make another picture today, else why not."""
    try:
        with _lock:
            if not _flush_locked():
                raise LedgerUnavailable("earlier pictures haven't been saved yet")
            data = _ledger()
    except LedgerUnavailable:
        return "RoomFit can't check its picture budget right now. Try again in a few minutes."
    if data["total"] + PICTURE_ESTIMATE > _cap("ROOMFIT_PICTURE_DAILY_CAP_USD", 0.50):
        return "RoomFit has made today's share of room pictures. Try again after midnight UTC."
    limit = _cap("ROOMFIT_PICTURES_PER_CODE", 15) if tier == "code" else _cap("ROOMFIT_PICTURES_PER_VISITOR", 3)
    if data["pictures"].get(owner, 0) >= limit:
        return f"You've made {int(limit)} room pictures today, which is the daily limit. They reset at midnight UTC."
    return None


def _record(owner: str, usd: float) -> None:
    with _lock:
        _unsaved.append((owner, usd))
        _flush_locked()


# --- the frames from the room's scan ---------------------------------------------

def room_frames(room_id: str, owner: str) -> list[Path]:
    """The keyframes picked from the video this room was scanned from (empty for the sample)."""
    jobs = get_settings().data_dir / "jobs"
    for p in sorted(jobs.glob("*.json"), key=lambda q: q.stat().st_mtime, reverse=True):
        try:
            job = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if job.get("room_id") == room_id and job.get("owner") == owner:
            folder = get_settings().data_dir / "uploads" / job["id"] / "frames"
            return sorted(folder.glob("*.jpg"))
    return []


def _jpeg(img: Image.Image, side: int, quality: int = 85) -> bytes:
    img = img.convert("RGB")
    img.thumbnail((side, side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def _b64(data: bytes) -> str:
    return base64.standard_b64encode(data).decode()


MAX_VIEWS = 3
VIEW_PROPS = {
    "frame": {"type": "integer", "description": "number of the photo"},
    "where_in_photo": {"type": "string",
                       "description": "where the new item goes in that photo, in photo terms: which wall or piece "
                                      "of furniture it is next to or on, and which part of the image"},
    "size_reference": {"type": "string",
                       "description": "something visible near the spot whose real size helps scale the item, with "
                                      "that size, e.g. 'the desk beside it, about 75 cm high'"},
}
PICK_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["views"],
    "properties": {"views": {
        "type": "array",
        "description": f"up to {MAX_VIEWS} photos in which the spot is clearly visible, best first; empty if none",
        "items": {"type": "object", "additionalProperties": False, "required": list(VIEW_PROPS),
                  "properties": VIEW_PROPS}}},
}


def pick_views(frames: list[Path], plan_png: bytes, item: str, where: str) -> list[dict]:
    """The photos that show the spot, widest view first, and where in each the item goes. One cheap Haiku call."""
    content: list[dict] = [
        {"type": "text", "text": f"This is the floor plan of a room. The new item, \"{item}\", is the orange box: "
                                 f"{where}."},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _b64(plan_png)}},
        {"type": "text", "text": "These are photos of the same room, taken from a phone video:"},
    ]
    for i, f in enumerate(frames):
        content.append({"type": "text", "text": f"Photo {i}:"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": _b64(_jpeg(Image.open(f), 448, 70))}})
    content.append({"type": "text", "text": (
        f"Find up to {MAX_VIEWS} photos in which the empty spot where the new item would go is clearly visible. "
        "Match the photos to the plan by the furniture you can see. Put first the photo that shows the most of the "
        "room while the spot is still clearly in it: a wide view from across the room, not a close-up. Then photos "
        "that show the spot from other directions, so together they show the item from around the room. Skip "
        "blurry photos and near-duplicates. For each, say where in that photo the item goes, in terms of what's "
        "visible in it, and give a nearby size reference. If no photo shows the spot, return no views.")})
    msg = create_message("agent", model=PICKER_MODEL, max_tokens=2500, messages=[{"role": "user", "content": content}],
                         output_config={"format": {"type": "json_schema", "schema": PICK_SCHEMA}})
    ensure_not_refused(msg)
    views, seen = [], set()
    for v in json.loads(text_of(msg)).get("views") or []:
        f = v.get("frame")
        if isinstance(f, int) and 0 <= f < len(frames) and f not in seen:
            seen.add(f)
            views.append({"frame": f, "where_in_photo": str(v.get("where_in_photo", "")),
                          "size_reference": str(v.get("size_reference", ""))})
    if not views:
        raise PreviewError("None of the frames from your video shows that spot well enough to picture it there.")
    return views[:MAX_VIEWS]


# --- painting the item in ----------------------------------------------------------

def _openrouter() -> tuple[str, dict]:
    """Where to send image requests, and the auth header."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise PreviewError("Room pictures aren't set up on this server yet.")
    return OPENROUTER_URL, {"Authorization": f"Bearer {key}"}


def _product_image(url: str | None) -> bytes | None:
    """The product's own photo from the listing, if the store lets us have it."""
    if not url or not url.startswith("https://"):
        return None
    try:
        with httpx.stream("GET", url, timeout=8, follow_redirects=True,
                          headers={"User-Agent": "Mozilla/5.0 RoomFit"}) as r:
            if r.status_code != 200 or not r.headers.get("content-type", "").startswith("image/"):
                return None
            data = b""
            for chunk in r.iter_bytes():
                data += chunk
                if len(data) > 5_000_000:
                    return None
        return _jpeg(Image.open(io.BytesIO(data)), 768)
    except Exception as exc:  # a missing product photo just means a text description
        log.info("no product image from %s: %s", url, exc)
        return None


def _aspect(img: Image.Image) -> str:
    r = img.width / img.height
    options = {"16:9": 16 / 9, "4:3": 4 / 3, "1:1": 1.0, "3:4": 3 / 4, "9:16": 9 / 16}
    return min(options, key=lambda k: abs(options[k] - r))


def paint(frame: Path, item: dict, where_in_photo: str, size_reference: str,
          product_jpeg: bytes | None, same_as: bytes | None = None) -> tuple[bytes, float]:
    """Add the item to the photo. Returns the new picture (JPEG) and what it cost (USD).

    ``same_as``: a picture already made of this item in this room, from another angle. The new one
    must show the very same item, so the views agree.
    """
    base, auth = _openrouter()
    photo = Image.open(frame)
    dims = f"{item['width']:.0f} cm wide, {item['depth']:.0f} cm deep and {item['height']:.0f} cm tall"
    prompt = (
        f"Edit this photo of a real room. Add one item to it: {item['name']} ({dims}). "
        f"Put it here: {where_in_photo}. "
        f"Make it the right size for the room: {size_reference}. "
        "It must look like it's really there: same camera angle and lens, same lighting, colour and shadows, "
        "standing on the floor or the furniture properly. The new item is the only change: every other object, "
        "shelf, wall and surface stays exactly as it is in this photo. Don't move, remove or restyle anything, and "
        "don't add anything else, not even small objects."
        + (" The next image shows the product: match its shape, colour and material." if product_jpeg else "")
        + (" The last image shows this same item already placed in this room, seen from another angle. Use it only "
           "to make the item look exactly the same (shape, colour, material, size). Ignore everything else in it: "
           "the rest of the room comes only from the first photo." if same_as else ""))
    content = [{"type": "text", "text": prompt},
               {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_b64(_jpeg(photo, 1280))}"}}]
    for extra in (product_jpeg, same_as):
        if extra:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_b64(_jpeg(Image.open(io.BytesIO(extra)), 1024))}"}})
    body = {"model": os.environ.get("ROOMFIT_IMAGE_MODEL", DEFAULT_IMAGE_MODEL),
            "messages": [{"role": "user", "content": content}],
            "modalities": ["image", "text"],
            "image_config": {"aspect_ratio": _aspect(photo)},
            "usage": {"include": True}}
    try:
        r = httpx.post(f"{base}/chat/completions", json=body, headers=auth, timeout=180)
    except httpx.HTTPError as exc:
        raise PreviewError("The picture service didn't answer. Try again in a minute.") from exc
    if r.status_code != 200:
        log.warning("image model error %s: %s", r.status_code, r.text[:500])
        raise PreviewError("The picture service couldn't make this one. Try again in a minute."
                           if r.status_code >= 500 or r.status_code == 429 else
                           "The picture service turned this one down.")
    data = r.json()
    cost = float((data.get("usage") or {}).get("cost") or PICTURE_ESTIMATE)
    images = ((data.get("choices") or [{}])[0].get("message") or {}).get("images") or []
    if not images:
        raise PreviewError("The picture service didn't send a picture back. Try again in a minute.")
    url = images[0]["image_url"]["url"]
    raw = base64.b64decode(url.split(",", 1)[1])
    return _jpeg(Image.open(io.BytesIO(raw)), 1600, 88), cost


# --- the whole thing -------------------------------------------------------------------

def preview_path(layout_id: str, view: int = 0) -> Path:
    """Picture number ``view`` of this layout (0 is the widest view)."""
    return store.layout_png_path(layout_id).with_suffix(".photo.jpg" if view == 0 else f".photo{view}.jpg")


def photo_url(layout_id: str, view: int) -> str:
    return f"/photos/{layout_id}.jpg" if view == 0 else f"/photos/{layout_id}/{view}.jpg"


def _info(layout_id: str, photo: dict, view: int, cost: float | None = None) -> dict:
    views = photo.get("views") or []
    made = [v for v in range(max(len(views), 1)) if preview_path(layout_id, v).exists()]
    out = {"url": photo_url(layout_id, view), "view": view, "made": made, "more": len(made) < len(views),
           "where": (views[view]["where_in_photo"] if view < len(views) else photo.get("where", ""))}
    if cost is not None:
        out["cost_usd"] = round(cost, 4)
    return out


def make_preview(layout_id: str, owner: str, view: int = 0) -> dict:
    """Make (once) picture number ``view`` of this layout's item in the owner's real room.

    View 0 is the widest view of the spot. Each later view shows the same item from another part of the
    video, painted to match the first picture.
    """
    meta = store.load_layout_meta(layout_id)
    if meta is None or meta.get("owner") != owner:
        raise PreviewError("That layout isn't yours.")
    photo = meta.get("photo") or {}
    if preview_path(layout_id, view).exists():
        return _info(layout_id, photo, view)
    item = meta.get("item")
    if not item:
        raise PreviewError("This layout is from before room pictures existed. Ask for it again to picture it.")
    if view > 0 and not preview_path(layout_id, 0).exists():
        raise PreviewError("Make the first picture before another angle.")
    frames = room_frames(meta["room_id"], owner)
    if not frames:
        raise PreviewError("Room pictures need a room you scanned from a video; the sample room has none.")
    if not photo.get("views"):
        where = (meta.get("fit") or {}).get("summary", "")
        photo = {"views": pick_views(frames, store.layout_png_path(layout_id).read_bytes(), item["name"], where),
                 "model": os.environ.get("ROOMFIT_IMAGE_MODEL", DEFAULT_IMAGE_MODEL), "cost_usd": 0.0}
    if view >= len(photo["views"]):
        raise PreviewError("No other part of your video shows that spot clearly.")
    v = photo["views"][view]
    same_as = preview_path(layout_id, 0).read_bytes() if view > 0 else None
    jpeg, cost = paint(frames[v["frame"]], item, v["where_in_photo"], v["size_reference"],
                       _product_image(meta.get("image_url")), same_as)
    _record(owner, cost)
    preview_path(layout_id, view).write_bytes(jpeg)
    photo["cost_usd"] = round(photo.get("cost_usd", 0.0) + cost, 4)
    meta["photo"] = photo
    (store.layout_png_path(layout_id).with_suffix(".json")).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("room picture %s view %s: frame %s, $%.4f", layout_id, view, v["frame"], cost)
    return _info(layout_id, photo, view, cost)
