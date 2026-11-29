"""Video in, saved room model out, with job status for the UI to poll."""

from __future__ import annotations

import logging
import time
import traceback
from pathlib import Path

from .. import store
from ..budget import BudgetExceeded
from ..sprite import keep_awake
from .frames import IMAGE_EXTS, extract_keyframes, load_images
from .reconstruct import reconstruct_room

log = logging.getLogger(__name__)


def _status(job_id: str, **fields) -> None:
    job = store.load_job(job_id) or {"id": job_id}
    job.update(fields, updated_at=time.time())
    store.save_job(job_id, job)


def run_scan(job_id: str, media: list[Path], hint: str = "", name: str | None = None,
             chat_key: str | None = None, owner: str | None = None, layout: str = "") -> str | None:
    """Extract frames, reconstruct, save. Returns the new room id, or None on failure."""
    with keep_awake("roomfit-scan"):
        try:
            _status(job_id, state="extracting", message="Picking the sharpest frames from your video...")
            if all(p.suffix.lower() in IMAGE_EXTS for p in media):
                frames = load_images(media)
            else:
                video = next(p for p in media if p.suffix.lower() not in IMAGE_EXTS)
                frames = extract_keyframes(video)
            frames_dir = media[0].parent / "frames"
            frames_dir.mkdir(exist_ok=True)
            for i, f in enumerate(frames):
                (frames_dir / f"{i:02d}.jpg").write_bytes(f.jpeg)

            _status(job_id, state="reconstructing", frames=len(frames),
                    message=f"Measuring your room from {len(frames)} frames (this takes a minute or two)...")
            room, warning = reconstruct_room(frames, user_hint=hint, name=name, layout=layout)
            if warning:
                room.notes = f"{warning} {room.notes}".strip()
            room.owner = owner  # private to whoever uploaded the video
            store.save_room(room)
            if chat_key:
                chat = store.load_chat(chat_key)
                chat["room_id"] = room.id
                store.save_chat(chat)
            _status(job_id, state="done", room_id=room.id, warning=warning,
                    message=f"Done: {room.name}, about {room.width:.0f} x {room.depth:.0f} cm with "
                            f"{len(room.objects)} pieces of furniture.")
            return room.id
        except BudgetExceeded as exc:
            _status(job_id, state="error", paused=True, message=str(exc))
            return None
        except Exception as exc:
            log.error("scan %s failed: %s\n%s", job_id, exc, traceback.format_exc())
            _status(job_id, state="error", message=f"Scan failed: {exc}")
            return None
