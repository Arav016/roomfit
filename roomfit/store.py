"""Tiny JSON-on-disk persistence. A Sprite's filesystem persists across sleeps,
so plain files are all this needs.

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
