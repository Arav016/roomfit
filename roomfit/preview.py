"""See it in your room: paint a deal into a real photo from your own scan video.

The 3D model says whether something fits. This shows what it would look like:

1. Pick the frame from the scan video that best shows the spot where the item goes.
   Claude (Haiku, cheap) compares the frames with the layout plan and says which one,
   and where in that photo the item belongs.
2. An image-editing model (through OpenRouter) adds the product to that photo,
   at that spot, at real size, leaving the rest of the room as it is.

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

from . import store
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


def _ledger_path() -> Path:
    return get_settings().data_dir / "picture_spend.json"


def _ledger() -> dict:
    today = time.strftime("%Y-%m-%d", time.gmtime())
    try:
        data = json.loads(_ledger_path().read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        data = {}
    return data if data.get("day") == today else {"day": today, "total": 0.0, "pictures": {}}


def blocked(owner: str, tier: str) -> str | None:
    """None if this visitor may make another picture today, else why not."""
    data = _ledger()
    if data["total"] + PICTURE_ESTIMATE > _cap("ROOMFIT_PICTURE_DAILY_CAP_USD", 0.50):
        return "RoomFit has made today's share of room pictures. Try again after midnight UTC."
    limit = _cap("ROOMFIT_PICTURES_PER_CODE", 15) if tier == "code" else _cap("ROOMFIT_PICTURES_PER_VISITOR", 3)
    if data["pictures"].get(owner, 0) >= limit:
        return f"You've made {int(limit)} room pictures today, which is the daily limit. They reset at midnight UTC."
    return None


def _record(owner: str, usd: float) -> None:
    with _lock:
        data = _ledger()
        data["total"] = round(data["total"] + usd, 5)
        data["pictures"][owner] = data["pictures"].get(owner, 0) + 1
        _ledger_path().parent.mkdir(parents=True, exist_ok=True)
        _ledger_path().write_text(json.dumps(data), encoding="utf-8")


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


PICK_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["frame", "visible", "where_in_photo", "size_reference"],
    "properties": {
        "frame": {"type": "integer", "description": "number of the photo that best shows the spot"},
        "visible": {"type": "boolean", "description": "false if no photo shows the spot clearly"},
        "where_in_photo": {"type": "string",
                           "description": "where the new item goes in that photo, in photo terms: which wall or "
                                          "piece of furniture it is next to or on, and which part of the image"},
        "size_reference": {"type": "string",
                           "description": "something visible next to the spot whose real size helps scale the "
                                          "item, with that size, e.g. 'the desk beside it, about 75 cm high'"},
    },
}


def pick_frame(frames: list[Path], plan_png: bytes, item: str, where: str) -> dict:
    """Which photo shows the spot, and where in it the item goes. One cheap Haiku call."""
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
        "Pick the photo that best shows the empty spot where the new item would go: the spot itself and the "
        "furniture around it in view, not too close up, and not blurry. Match the photos to the plan by the "
        "furniture you can see. Say where in that photo the item goes, in terms of what's visible in it, and give "
        "a nearby size reference. If no photo shows that spot, set visible to false.")})
    msg = create_message("agent", model=PICKER_MODEL, max_tokens=1500, messages=[{"role": "user", "content": content}],
                         output_config={"format": {"type": "json_schema", "schema": PICK_SCHEMA}})
    ensure_not_refused(msg)
    out = json.loads(text_of(msg))
    if not out.get("visible") or not 0 <= int(out.get("frame", -1)) < len(frames):
        raise PreviewError("None of the frames from your video shows that spot well enough to picture it there.")
    return out


# --- painting the item in ----------------------------------------------------------

def _openrouter() -> tuple[str, dict]:
    """Where to send image requests, and the auth header. A Sprites Custom API connector wins if set."""
    gateway = os.environ.get("OPENROUTER_GATEWAY_URL")
    if gateway:
        return gateway.rstrip("/"), {}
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
          product_jpeg: bytes | None) -> tuple[bytes, float]:
    """Add the item to the photo. Returns the new picture (JPEG) and what it cost (USD)."""
    base, auth = _openrouter()
    photo = Image.open(frame)
    dims = f"{item['width']:.0f} cm wide, {item['depth']:.0f} cm deep and {item['height']:.0f} cm tall"
    prompt = (
        f"Edit this photo of a real room. Add one item to it: {item['name']} ({dims}). "
        f"Put it here: {where_in_photo}. "
        f"Make it the right size for the room: {size_reference}. "
        "It must look like it's really there: same camera angle and lens, same lighting, colour and shadows, "
        "standing on the floor or the furniture properly. Keep everything else in the photo exactly as it is; "
        "don't move, remove or restyle anything else, and don't add anything else."
        + (" The second image shows the product: match its shape, colour and material." if product_jpeg else ""))
    content = [{"type": "text", "text": prompt},
               {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_b64(_jpeg(photo, 1280))}"}}]
    if product_jpeg:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_b64(product_jpeg)}"}})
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

def preview_path(layout_id: str) -> Path:
    return store.layout_png_path(layout_id).with_suffix(".photo.jpg")


def make_preview(layout_id: str, owner: str) -> dict:
    """Make (once) the photo of this layout's item in the owner's real room."""
    meta = store.load_layout_meta(layout_id)
    if meta is None or meta.get("owner") != owner:
        raise PreviewError("That layout isn't yours.")
    out = preview_path(layout_id)
    if out.exists():
        return meta.get("photo") or {}
    item = meta.get("item")
    if not item:
        raise PreviewError("This layout is from before room pictures existed. Ask for it again to picture it.")
    frames = room_frames(meta["room_id"], owner)
    if not frames:
        raise PreviewError("Room pictures need a room you scanned from a video; the sample room has none.")
    where = (meta.get("fit") or {}).get("summary", "")
    pick = pick_frame(frames, store.layout_png_path(layout_id).read_bytes(), item["name"], where)
    jpeg, cost = paint(frames[int(pick["frame"])], item, pick["where_in_photo"], pick["size_reference"],
                       _product_image(meta.get("image_url")))
    _record(owner, cost)
    out.write_bytes(jpeg)
    info = {"frame": int(pick["frame"]), "where": pick["where_in_photo"], "cost_usd": round(cost, 4),
            "model": os.environ.get("ROOMFIT_IMAGE_MODEL", DEFAULT_IMAGE_MODEL)}
    meta["photo"] = info
    (store.layout_png_path(layout_id).with_suffix(".json")).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("room picture for %s: frame %s, $%.4f", layout_id, info["frame"], cost)
    return info
