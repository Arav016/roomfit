"""HTTP API and web UI. Run with: uvicorn roomfit.web.app:app --host 0.0.0.0 --port 8080"""

from __future__ import annotations

import hmac
import logging
import os
import re
import shutil
from pathlib import Path

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .. import store
from ..agent import run_agent
from ..config import get_settings
from ..llm import LLMNotConfigured, Refused
from ..render import render_room
from ..room import Room
from ..samples import sample_bedroom
from ..scan.pipeline import run_scan
from ..sprite import keep_awake, on_sprite

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
log = logging.getLogger("roomfit")

STATIC = Path(__file__).with_name("static")
MEDIA_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv", ".jpg", ".jpeg", ".png", ".webp"}
CHAT_KEY = re.compile(r"^[A-Za-z0-9_-]{4,64}$")

app = FastAPI(title="RoomFit", version="0.1.0")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def require_token(x_roomfit_token: str | None = Header(default=None), token: str | None = Query(default=None)):
    """If ROOMFIT_ACCESS_TOKEN is set, every API call must carry it.

    A Sprite URL can be public, and each chat spends model credits, so this
    keeps strangers out without a full login system.
    """
    expected = os.environ.get("ROOMFIT_ACCESS_TOKEN")
    if not expected:
        return
    given = x_roomfit_token or token or ""
    if not hmac.compare_digest(given, expected):
        raise HTTPException(401, "Missing or wrong access token")


def _chat_key(raw: str) -> str:
    if not CHAT_KEY.match(raw or ""):
        raise HTTPException(400, "bad chat key")
    return f"web-{raw}"


# --- pages --------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict:
    s = get_settings()
    return {"ok": True, "on_sprite": on_sprite(), "product_source": s.product_source,
            "models": {"agent": s.agent_model, "search": s.search_model, "scan": s.scan_model},
            "auth_required": bool(os.environ.get("ROOMFIT_ACCESS_TOKEN"))}


@app.get("/api/usage", dependencies=[Depends(require_token)])
def usage() -> dict:
    """Estimated Claude spend so far (list prices; the Anthropic Console is authoritative)."""
    from ..usage import summary
    return summary()


# --- rooms --------------------------------------------------------------

@app.get("/api/rooms", dependencies=[Depends(require_token)])
def rooms() -> list[dict]:
    return [{"id": r.id, "name": r.name, "width": r.width, "depth": r.depth, "objects": len(r.objects),
             "source": r.source, "created_at": r.created_at} for r in store.list_rooms()]


@app.get("/api/rooms/{room_id}", dependencies=[Depends(require_token)])
def room(room_id: str) -> dict:
    r = store.load_room(room_id)
    if r is None:
        raise HTTPException(404, "room not found")
    return r.model_dump()


@app.put("/api/rooms/{room_id}", dependencies=[Depends(require_token)])
def replace_room(room_id: str, body: dict) -> dict:
    if store.load_room(room_id) is None:
        raise HTTPException(404, "room not found")
    try:
        r = Room.model_validate(body | {"id": room_id}).sanitize()
    except Exception as exc:
        raise HTTPException(422, f"invalid room: {exc}") from exc
    store.save_room(r)
    return r.model_dump()


@app.get("/api/rooms/{room_id}/plan.png", dependencies=[Depends(require_token)])
def room_plan(room_id: str) -> Response:
    r = store.load_room(room_id)
    if r is None:
        raise HTTPException(404, "room not found")
    return Response(render_room(r), media_type="image/png")


class Activate(BaseModel):
    chat_key: str


@app.post("/api/rooms/{room_id}/activate", dependencies=[Depends(require_token)])
def activate(room_id: str, body: Activate) -> dict:
    if store.load_room(room_id) is None:
        raise HTTPException(404, "room not found")
    chat = store.load_chat(_chat_key(body.chat_key))
    chat["room_id"] = room_id
    store.save_chat(chat)
    return {"ok": True}


@app.get("/api/sample-preview")
def sample_preview() -> dict:
    """The sample room as data, without saving it, for the first-visit backdrop."""
    return sample_bedroom().model_dump()


@app.post("/api/rooms/sample", dependencies=[Depends(require_token)])
def create_sample(body: Activate) -> dict:
    r = store.save_room(sample_bedroom())
    chat = store.load_chat(_chat_key(body.chat_key))
    chat["room_id"] = r.id
    store.save_chat(chat)
    return r.model_dump()


# --- scanning -----------------------------------------------------------

@app.post("/api/scan", dependencies=[Depends(require_token)])
async def scan(background: BackgroundTasks, files: list[UploadFile] = File(...), hint: str = Form(""),
               name: str = Form(""), chat_key: str = Form(...)) -> dict:
    key = _chat_key(chat_key)
    s = get_settings()
    job_id, folder = store.new_job_dir()
    saved: list[Path] = []
    limit = s.max_upload_mb * 1024 * 1024
    total = 0
    for i, f in enumerate(files[:30]):
        ext = Path(f.filename or "").suffix.lower()
        if ext not in MEDIA_EXTS:
            raise HTTPException(415, f"unsupported file type {ext or '(none)'}; send a video or photos")
        dest = folder / f"input_{i:02d}{ext}"
        with dest.open("wb") as out:
            while chunk := await f.read(1024 * 1024):
                total += len(chunk)
                if total > limit:
                    shutil.rmtree(folder, ignore_errors=True)
                    raise HTTPException(413, f"upload too large (max {s.max_upload_mb} MB)")
                out.write(chunk)
        saved.append(dest)
    if not saved:
        raise HTTPException(400, "no files")
    store.save_job(job_id, {"id": job_id, "state": "queued", "message": "Upload received."})
    background.add_task(run_scan, job_id, saved, hint, name or None, key)
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}/frames/{index}.jpg", dependencies=[Depends(require_token)])
def job_frame(job_id: str, index: int) -> FileResponse:
    """The keyframes picked from the video, so the scan screen can show what's being measured."""
    if not re.fullmatch(r"job_[0-9a-f]{10}", job_id) or not 0 <= index < 100:
        raise HTTPException(404, "frame not found")
    p = get_settings().data_dir / "uploads" / job_id / "frames" / f"{index:02d}.jpg"
    if not p.exists():
        raise HTTPException(404, "frame not found")
    return FileResponse(p, media_type="image/jpeg")


@app.get("/api/jobs/{job_id}", dependencies=[Depends(require_token)])
def job(job_id: str) -> dict:
    j = store.load_job(job_id)
    if j is None:
        raise HTTPException(404, "job not found")
    return j


# --- chat ---------------------------------------------------------------

class ChatIn(BaseModel):
    chat_key: str
    message: str


def _layout_view(lid: str) -> dict:
    meta = store.load_layout_meta(lid) or {}
    return {"id": lid, "url": f"/layouts/{lid}.png", "title": meta.get("title", ""),
            "status": (meta.get("fit") or {}).get("status")}


@app.get("/api/chat/{chat_key}", dependencies=[Depends(require_token)])
def chat_history(chat_key: str) -> dict:
    chat = store.load_chat(_chat_key(chat_key))
    return {"room_id": chat.get("room_id"), "history": chat.get("history", [])}


@app.post("/api/chat", dependencies=[Depends(require_token)])
def chat(body: ChatIn) -> dict:
    # A plain def runs in FastAPI's threadpool, so a long agent turn doesn't block the server.
    msg = body.message.strip()
    if not msg:
        raise HTTPException(400, "empty message")
    try:
        with keep_awake("roomfit-chat"):
            reply = run_agent(_chat_key(body.chat_key), msg[:4000])
    except LLMNotConfigured as exc:
        raise HTTPException(503, str(exc)) from exc
    except Refused as exc:
        return {"text": f"I can't help with that one: {exc}", "layouts": [], "room_id": None, "cards": []}
    return {"text": reply.text, "layouts": [_layout_view(l) for l in reply.layouts], "room_id": reply.room_id,
            "cards": reply.cards}


# --- layouts ------------------------------------------------------------

@app.get("/layouts/{layout_id}.png")
def layout_png(layout_id: str) -> FileResponse:
    # Unguessable ids, served without the token so <img> tags and shared links can load them.
    p = store.layout_png_path(layout_id)
    if not p.exists():
        raise HTTPException(404, "layout not found")
    return FileResponse(p, media_type="image/png")


@app.get("/api/layouts/{layout_id}", dependencies=[Depends(require_token)])
def layout_meta(layout_id: str) -> dict:
    meta = store.load_layout_meta(layout_id)
    if meta is None:
        raise HTTPException(404, "layout not found")
    return meta
