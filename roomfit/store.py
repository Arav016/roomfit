"""Tiny JSON-on-disk persistence for rooms, scans and chats.

On hosts that wipe files on restart (Hugging Face Spaces), these go with them, which
is fine for a demo: the sample room ships with the app and visitors can scan again.
The spend totals are the one thing that must survive, so they live in ledger.py.

Layout under DATA_DIR:
    rooms/<room_id>.json        room models
    layouts/<id>.png|.json      rendered proposals
    uploads/<job_id>/...        raw videos and extracted frames
    jobs/<job_id>.json          scan job status
    chats/<chat_key>.json       conversation history + active room per user
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from pathlib import Path
from typing import Any

from .config import get_settings
from .room import Room

_lock = threading.RLock()
_SAFE = re.compile(r"[^A-Za-z0-9_.-]")


def _dir(name: str) -> Path:
    d = get_settings().data_dir / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _safe(key: str) -> str:
    return _SAFE.sub("_", key)[:120]


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


# --- rooms ---------------------------------------------------------------

def save_room(room: Room) -> Room:
    from .samples import SAMPLE_ID
    if room.id == SAMPLE_ID:
        raise ValueError("the shared sample room is read-only; save a copy instead")
    with _lock:
        _write_json(_dir("rooms") / f"{_safe(room.id)}.json", room.model_dump())
    return room


def load_room(room_id: str) -> Room | None:
    """Load a room by id. Callers must check ownership; see owns()."""
    from .samples import SAMPLE_ID, sample_bedroom
    if room_id == SAMPLE_ID:
        return sample_bedroom()
    data = _read_json(_dir("rooms") / f"{_safe(room_id)}.json")
    return Room.model_validate(data) if data else None


def owns(owner: str | None, room: Room | None) -> bool:
    """May this visitor see this room? The sample is shared; every other room is private."""
    from .samples import SAMPLE_ID
    if room is None:
        return False
    return room.id == SAMPLE_ID or (owner is not None and room.owner == owner)


def list_rooms(owner: str) -> list[Room]:
    """This visitor's own rooms (the shared sample is not included)."""
    rooms = []
    for p in _dir("rooms").glob("*.json"):
        data = _read_json(p)
        if data and data.get("owner") == owner:
            rooms.append(Room.model_validate(data))
    return sorted(rooms, key=lambda r: r.created_at, reverse=True)


# --- layouts -------------------------------------------------------------

def save_layout(png: bytes, meta: dict) -> str:
    layout_id = f"lay_{uuid.uuid4().hex[:10]}"
    with _lock:
        (_dir("layouts") / f"{layout_id}.png").write_bytes(png)
        _write_json(_dir("layouts") / f"{layout_id}.json", meta | {"id": layout_id})
    return layout_id


def layout_png_path(layout_id: str) -> Path:
    return _dir("layouts") / f"{_safe(layout_id)}.png"


def load_layout_meta(layout_id: str) -> dict | None:
    return _read_json(_dir("layouts") / f"{_safe(layout_id)}.json")


# --- scan jobs -----------------------------------------------------------

def new_job_dir() -> tuple[str, Path]:
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    d = _dir("uploads") / job_id
    d.mkdir(parents=True, exist_ok=True)
    return job_id, d


def save_job(job_id: str, data: dict) -> None:
    with _lock:
        _write_json(_dir("jobs") / f"{_safe(job_id)}.json", data)


def load_job(job_id: str) -> dict | None:
    return _read_json(_dir("jobs") / f"{_safe(job_id)}.json")


# --- chats ---------------------------------------------------------------

def load_chat(chat_key: str) -> dict:
    return _read_json(_dir("chats") / f"{_safe(chat_key)}.json", default=None) or {
        "chat_key": chat_key, "room_id": None, "history": [],
    }


def save_chat(chat: dict) -> None:
    with _lock:
        # Keep the stored history bounded; the agent only replays recent turns.
        chat["history"] = chat.get("history", [])[-40:]
        _write_json(_dir("chats") / f"{_safe(chat['chat_key'])}.json", chat)


def room_chat_key(chat_key: str, room_id: str | None) -> str:
    return f"{chat_key}.{room_id}" if room_id else chat_key


def load_room_chat(chat_key: str, room_id: str | None) -> dict:
    """The conversation about one room. ``chat_key`` alone holds which room is active."""
    if not room_id:
        return load_chat(chat_key)
    chat = load_chat(room_chat_key(chat_key, room_id))
    chat["room_id"] = room_id
    if not chat.get("history"):
        # Chats from before each room had its own: they carry on in the room that was active.
        home = load_chat(chat_key)
        if home.get("history") and home.get("room_id") == room_id:
            chat["history"] = home.pop("history")
            save_chat(chat)
            home["history"] = []
            save_chat(home)
    return chat


# --- deleting a room -----------------------------------------------------

def delete_room(room_id: str, owner: str) -> None:
    """Delete a room and everything made from it: its chats, its layouts, and the video it was scanned from."""
    import shutil
    safe = _safe(room_id)
    with _lock:
        (_dir("rooms") / f"{safe}.json").unlink(missing_ok=True)
        for p in _dir("chats").glob(f"*.{safe}.json"):
            p.unlink(missing_ok=True)
        for p in _dir("layouts").glob("*.json"):
            meta = _read_json(p) or {}
            if meta.get("room_id") == room_id and meta.get("owner") == owner:
                p.with_suffix(".png").unlink(missing_ok=True)
                for photo in p.parent.glob(f"{p.stem}.photo*.jpg"):  # pictures of the room with the item in it
                    photo.unlink(missing_ok=True)
                p.unlink(missing_ok=True)
        for p in _dir("jobs").glob("*.json"):
            job = _read_json(p) or {}
            if job.get("room_id") == room_id and job.get("owner") == owner:
                shutil.rmtree(_dir("uploads") / _safe(job.get("id") or p.stem), ignore_errors=True)
                p.unlink(missing_ok=True)
