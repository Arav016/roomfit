"""HTTP API and web UI. Run with: uvicorn roomfit.web.app:app --host 0.0.0.0 --port 8080

Privacy model: every visitor gets a random private id in an HttpOnly cookie on
their first page load. Rooms, chats, layouts, uploads and scan frames are tagged
with that id, and every endpoint checks it. Something that belongs to someone else
answers 404, exactly like something that doesn't exist. The one exception is the
built-in sample bedroom, which everyone shares read-only.
"""

from __future__ import annotations

import hmac
import logging
import os
import re
import secrets
import shutil
from pathlib import Path

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .. import budget, preview, store
from ..agent import run_agent
from ..config import get_settings
from ..llm import LLMNotConfigured, Refused
from ..render import render_room
from ..room import Room
from ..samples import SAMPLE_ID, sample_bedroom
from ..scan.pipeline import run_scan
from ..sprite import keep_awake, on_sprite

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
log = logging.getLogger("roomfit")

STATIC = Path(__file__).with_name("static")
MEDIA_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv", ".jpg", ".jpeg", ".png", ".webp"}
OWNER_COOKIE = "rf_owner"
OWNER_RE = re.compile(r"^[A-Za-z0-9_-]{40,64}$")
COOKIE_MAX_AGE = 60 * 60 * 24 * 365 * 2

app = FastAPI(title="RoomFit", version="0.2.0")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


# --- access -------------------------------------------------------------

def _has_code(header: str | None, query: str | None) -> bool:
    expected = os.environ.get("ROOMFIT_ACCESS_TOKEN")
    return bool(expected) and hmac.compare_digest(header or query or "", expected)


def tier(x_roomfit_token: str | None = Header(default=None), token: str | None = Query(default=None)) -> str:
    """Anyone can use RoomFit. An access code (ROOMFIT_ACCESS_TOKEN) only lifts the
    visitor spending limits, up to the daily hard cap (see budget.py)."""
    return "code" if _has_code(x_roomfit_token, token) else "public"


def require_code(x_roomfit_token: str | None = Header(default=None), token: str | None = Query(default=None)):
    """For the operator-only endpoints. Open when no code is configured (local dev)."""
    if os.environ.get("ROOMFIT_ACCESS_TOKEN") and not _has_code(x_roomfit_token, token):
        raise HTTPException(401, "Missing or wrong access code")


def _cookie_owner(request: Request) -> str | None:
    v = request.cookies.get(OWNER_COOKIE)
    return v if v and OWNER_RE.match(v) else None


def _set_owner_cookie(request: Request, response: Response, owner: str) -> None:
    https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
    response.set_cookie(OWNER_COOKIE, owner, max_age=COOKIE_MAX_AGE, httponly=True, secure=https,
                        samesite="lax", path="/")


def owner_id(request: Request, response: Response) -> str:
    """This visitor's private id, issued on first contact."""
    owner = _cookie_owner(request)
    if owner is None:
        owner = secrets.token_urlsafe(32)
        _set_owner_cookie(request, response, owner)
    return owner


def existing_owner(request: Request) -> str:
    """For file responses: no cookie means nothing here can be yours."""
    owner = _cookie_owner(request)
    if owner is None:
        raise HTTPException(404, "not found")
    return owner


def _chat_key(owner: str) -> str:
    return f"web-{owner}"


def _room_for(owner: str, room_id: str) -> Room:
    r = store.load_room(room_id)
    if not store.owns(owner, r):
        raise HTTPException(404, "room not found")
    return r


def _layout_for(owner: str, layout_id: str) -> dict:
    meta = store.load_layout_meta(layout_id)
    if meta is None or meta.get("owner") != owner:
        raise HTTPException(404, "layout not found")
    return meta


def _job_for(owner: str, job_id: str) -> dict:
    if not re.fullmatch(r"job_[0-9a-f]{10}", job_id):
        raise HTTPException(404, "job not found")
    j = store.load_job(job_id)
    if j is None or j.get("owner") != owner:
        raise HTTPException(404, "job not found")
    return j


def _public_job(j: dict) -> dict:
    return {k: v for k, v in j.items() if k != "owner"}


# --- pages --------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    resp = HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))
    if _cookie_owner(request) is None:
        _set_owner_cookie(request, resp, secrets.token_urlsafe(32))
    return resp


@app.get("/api/health")
def health() -> dict:
    s = get_settings()
    return {"ok": True, "on_sprite": on_sprite(), "product_source": s.product_source,
            "models": {"agent": s.agent_model, "search": s.search_model, "scan": s.scan_model},
            "codes_enabled": bool(os.environ.get("ROOMFIT_ACCESS_TOKEN"))}


@app.get("/api/allowance")
def allowance(request: Request, level: str = Depends(tier)) -> dict:
    """What this visitor may still spend today, and whether their access code worked."""
    return budget.status(_cookie_owner(request), level)


@app.get("/api/usage", dependencies=[Depends(require_code)])
def usage() -> dict:
    """Estimated Claude spend so far, all visitors together (list prices; the Console is authoritative)."""
    from ..usage import summary
    return summary()


# --- rooms --------------------------------------------------------------

def _room_card(r: Room) -> dict:
    return {"id": r.id, "name": r.name, "width": r.width, "depth": r.depth, "objects": len(r.objects),
            "source": r.source, "created_at": r.created_at, "shared": r.id == SAMPLE_ID}


@app.get("/api/rooms")
def rooms(owner: str = Depends(owner_id)) -> list[dict]:
    """Your own rooms, newest first, then the shared sample."""
    return [_room_card(r) for r in store.list_rooms(owner)] + [_room_card(sample_bedroom())]


@app.get("/api/rooms/{room_id}")
def room(room_id: str, owner: str = Depends(owner_id)) -> dict:
    return _room_for(owner, room_id).public()


@app.put("/api/rooms/{room_id}")
def replace_room(room_id: str, body: dict, owner: str = Depends(owner_id)) -> dict:
    if room_id == SAMPLE_ID:
        raise HTTPException(403, "The sample room is shared and can't be changed.")
    _room_for(owner, room_id)
    try:
        r = Room.model_validate(body | {"id": room_id, "owner": owner}).sanitize()
    except Exception as exc:
        raise HTTPException(422, f"invalid room: {exc}") from exc
    store.save_room(r)
    return r.public()


@app.delete("/api/rooms/{room_id}")
def delete_room(room_id: str, owner: str = Depends(owner_id)) -> dict:
    """Delete one of your rooms, with its chat, its layouts and the video it was scanned from."""
    if room_id == SAMPLE_ID:
        raise HTTPException(403, "The sample room is shared and can't be deleted.")
    _room_for(owner, room_id)
    store.delete_room(room_id, owner)
    home = store.load_chat(_chat_key(owner))
    if home.get("room_id") == room_id:
        home["room_id"] = None
        store.save_chat(home)
    return {"ok": True}


@app.get("/api/rooms/{room_id}/plan.png")
def room_plan(room_id: str, owner: str = Depends(owner_id)) -> Response:
    return Response(render_room(_room_for(owner, room_id)), media_type="image/png")


@app.post("/api/rooms/{room_id}/activate")
def activate(room_id: str, owner: str = Depends(owner_id)) -> dict:
    _room_for(owner, room_id)
    chat = store.load_chat(_chat_key(owner))
    chat["room_id"] = room_id
    store.save_chat(chat)
    return {"ok": True}


@app.get("/api/sample-preview")
def sample_preview() -> dict:
    """The shared sample room, for the first-visit backdrop."""
    return sample_bedroom().public()


# --- scanning -----------------------------------------------------------

@app.post("/api/scan")
async def scan(background: BackgroundTasks, files: list[UploadFile] = File(...), hint: str = Form(""),
               name: str = Form(""), layout: str = Form(""), owner: str = Depends(owner_id),
               level: str = Depends(tier)) -> dict:
    blocked = budget.check(owner, level, budget.SCAN_ESTIMATE)
    if blocked:
        raise HTTPException(429, blocked)
    s = get_settings()
    job_id, folder = store.new_job_dir()
    saved: list[Path] = []
    limit = s.max_upload_mb * 1024 * 1024
    total = 0
    for i, f in enumerate(files[:30]):
        ext = Path(f.filename or "").suffix.lower()
        if ext not in MEDIA_EXTS:
            shutil.rmtree(folder, ignore_errors=True)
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
    store.save_job(job_id, {"id": job_id, "owner": owner, "state": "queued", "message": "Upload received."})
    background.add_task(_scan_as, level, job_id, saved, hint[:300], name or None, _chat_key(owner), owner,
                        layout[:1000])
    return {"job_id": job_id}


def _scan_as(level: str, job_id: str, *args) -> None:
    owner = args[4]  # media, hint, name, chat_key, owner, layout
    with budget.spending_as(owner, level):
        try:
            run_scan(job_id, *args)
        except budget.BudgetExceeded as exc:
            store.save_job(job_id, {"id": job_id, "owner": owner, "state": "error", "message": str(exc)})


@app.get("/api/jobs/{job_id}/frames/{index}.jpg")
def job_frame(job_id: str, index: int, owner: str = Depends(existing_owner)) -> FileResponse:
    """The keyframes picked from your video. Photos of your room, so they're yours only."""
    _job_for(owner, job_id)
    if not 0 <= index < 100:
        raise HTTPException(404, "frame not found")
    p = get_settings().data_dir / "uploads" / job_id / "frames" / f"{index:02d}.jpg"
    if not p.exists():
        raise HTTPException(404, "frame not found")
    return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


@app.get("/api/jobs/{job_id}")
def job(job_id: str, owner: str = Depends(owner_id)) -> dict:
    return _public_job(_job_for(owner, job_id))


# --- chat ---------------------------------------------------------------

class ChatIn(BaseModel):
    message: str
    room_id: str | None = None  # the room on screen; each room has its own conversation


def _layout_view(lid: str) -> dict:
    meta = store.load_layout_meta(lid) or {}
    return {"id": lid, "url": f"/layouts/{lid}.png", "title": meta.get("title", ""),
            "status": (meta.get("fit") or {}).get("status")}


def _my_room_id(owner: str, room_id: str | None) -> str | None:
    """The room asked for if it's yours, else your active room, else none."""
    if room_id and store.owns(owner, store.load_room(room_id)):
        return room_id
    active = store.load_chat(_chat_key(owner)).get("room_id")
    return active if active and store.owns(owner, store.load_room(active)) else None


@app.get("/api/chat")
def chat_history(room_id: str | None = None, owner: str = Depends(owner_id)) -> dict:
    """The conversation about one room (your active room if none is named)."""
    rid = _my_room_id(owner, room_id)
    chat = store.load_room_chat(_chat_key(owner), rid) if rid else {"history": []}
    return {"room_id": rid, "history": chat.get("history", [])}


@app.post("/api/chat")
def chat(body: ChatIn, owner: str = Depends(owner_id), level: str = Depends(tier)) -> dict:
    # A plain def runs in FastAPI's threadpool, so a long agent turn doesn't block the server.
    msg = body.message.strip()
    if not msg:
        raise HTTPException(400, "empty message")
    blocked = budget.check(owner, level, budget.CHAT_ESTIMATE)
    if blocked:
        return {"text": blocked, "paused": True, "tier": level, "layouts": [], "room_id": None, "cards": []}
    try:
        with keep_awake("roomfit-chat"), budget.spending_as(owner, level):
            reply = run_agent(_chat_key(owner), msg[:4000], owner=owner,
                              room_id=_my_room_id(owner, body.room_id))
    except budget.BudgetExceeded as exc:
        return {"text": str(exc), "paused": True, "tier": level, "layouts": [], "room_id": None, "cards": []}
    except LLMNotConfigured as exc:
        raise HTTPException(503, str(exc)) from exc
    except Refused as exc:
        return {"text": f"I can't help with that one: {exc}", "layouts": [], "room_id": None, "cards": []}
    return {"text": reply.text, "layouts": [_layout_view(l) for l in reply.layouts], "room_id": reply.room_id,
            "cards": reply.cards}


# --- layouts ------------------------------------------------------------

@app.get("/layouts/{layout_id}.png")
def layout_png(layout_id: str, owner: str = Depends(existing_owner)) -> FileResponse:
    _layout_for(owner, layout_id)
    p = store.layout_png_path(layout_id)
    if not p.exists():
        raise HTTPException(404, "layout not found")
    return FileResponse(p, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


@app.post("/api/layouts/{layout_id}/photo")
def layout_photo(layout_id: str, view: int = Query(0, ge=0, le=5), owner: str = Depends(owner_id),
                 level: str = Depends(tier)) -> dict:
    """Picture this deal in your real room. View 0 is the widest view; later views are other angles."""
    _layout_for(owner, layout_id)
    if preview.preview_path(layout_id, view).exists():
        return preview.make_preview(layout_id, owner, view)
    why = preview.blocked(owner, level) or budget.check(owner, level, 0.03)
    if why:
        return {"error": why, "paused": True, "tier": level}
    try:
        with keep_awake("roomfit-photo"), budget.spending_as(owner, level):
            return preview.make_preview(layout_id, owner, view)
    except (preview.PreviewError, budget.BudgetExceeded) as exc:
        return {"error": str(exc)}
    except LLMNotConfigured as exc:
        raise HTTPException(503, str(exc)) from exc


def _photo_file(owner: str, layout_id: str, view: int) -> FileResponse:
    """A picture of your own room, so only you can open it."""
    _layout_for(owner, layout_id)
    p = preview.preview_path(layout_id, view)
    if not p.exists():
        raise HTTPException(404, "picture not found")
    return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


@app.get("/photos/{layout_id}.jpg")
def photo_jpg(layout_id: str, owner: str = Depends(existing_owner)) -> FileResponse:
    return _photo_file(owner, layout_id, 0)


@app.get("/photos/{layout_id}/{view}.jpg")
def photo_view_jpg(layout_id: str, view: int, owner: str = Depends(existing_owner)) -> FileResponse:
    if not 0 <= view <= 5:
        raise HTTPException(404, "picture not found")
    return _photo_file(owner, layout_id, view)


@app.get("/api/layouts/{layout_id}")
def layout_meta(layout_id: str, owner: str = Depends(owner_id)) -> dict:
    meta = {k: v for k, v in _layout_for(owner, layout_id).items() if k != "owner"}
    if isinstance(meta.get("room_after"), dict):
        meta["room_after"] = {k: v for k, v in meta["room_after"].items() if k != "owner"}
    return meta
