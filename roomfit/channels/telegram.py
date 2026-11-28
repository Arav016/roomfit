"""Text your agent: a Telegram bot channel.

Send it a video of your room to scan it, then message it things like "find me
a desk under $200". Replies come back as text plus layout pictures.

Setup:
    1. Create a bot with @BotFather and set TELEGRAM_BOT_TOKEN.
    2. Set TELEGRAM_WEBHOOK_SECRET (any long random string) and PUBLIC_BASE_URL
       (your Sprite URL, with url-auth public).
    3. python -m roomfit.channels.telegram set-webhook
    4. Optional but recommended: TELEGRAM_ALLOWED_CHAT_IDS=<your chat id>, so
       only you can spend your credits. The bot tells you your id on /start.
"""

from __future__ import annotations

import hmac
import logging
import os
import sys
from pathlib import Path

import httpx
from fastapi import APIRouter, BackgroundTasks, Header, HTTPException, Request

from .. import store
from ..agent import run_agent
from ..config import get_settings
from ..llm import LLMNotConfigured, Refused
from ..render import render_room
from ..scan.pipeline import run_scan
from ..sprite import keep_awake

log = logging.getLogger(__name__)
router = APIRouter()

TG_LIMIT = 4000  # Telegram caps messages at 4096 characters
MAX_DOWNLOAD = 20 * 1024 * 1024  # Bot API getFile limit

WELCOME = (
    "Hi! I'm RoomFit, your furniture-deal agent.\n\n"
    "1) Send me a video walking slowly around your room (30-60 s, every wall, corners, doors and windows). "
    "I'll measure it and build a model.\n"
    "2) Then tell me what you want, e.g. \"a desk under $200\". I'll check this week's deals and tell you what fits, "
    "what fits if you move something (with a picture), what's over budget, and when nothing fits.\n\n"
    "Tip: add a caption to the video with a measurement you know, like \"the window wall is 3.4 m\"."
)


def _api(method: str) -> str:
    return f"https://api.telegram.org/bot{get_settings().telegram_bot_token}/{method}"


def tg(method: str, **kwargs) -> dict:
    files = kwargs.pop("files", None)
    resp = httpx.post(_api(method), data=kwargs if files else None, json=None if files else kwargs,
                      files=files, timeout=60)
    data = resp.json()
    if not data.get("ok"):
        log.warning("telegram %s failed: %s", method, data)
    return data


def send_text(chat_id: int, text: str) -> None:
    text = text or "(no reply)"
    while text:
        chunk, text = text[:TG_LIMIT], text[TG_LIMIT:]
        if text and "\n" in chunk:  # split on a line break when we can
            cut = chunk.rfind("\n")
            chunk, text = chunk[:cut], chunk[cut + 1:] + text
        tg("sendMessage", chat_id=chat_id, text=chunk, disable_web_page_preview=True)


def send_photo(chat_id: int, png: bytes, caption: str = "") -> None:
    tg("sendPhoto", chat_id=chat_id, caption=caption[:1000], files={"photo": ("layout.png", png, "image/png")})


def _allowed(chat_id: int) -> bool:
    raw = os.environ.get("TELEGRAM_ALLOWED_CHAT_IDS", "").strip()
    if not raw:
        return True
    return str(chat_id) in {x.strip() for x in raw.split(",")}


def handle_text(chat_id: int, text: str) -> None:
    key = f"telegram-{chat_id}"
    with keep_awake("roomfit-tg"):
        tg("sendChatAction", chat_id=chat_id, action="typing")
        try:
            reply = run_agent(key, text)
        except LLMNotConfigured as exc:
            send_text(chat_id, f"I'm not connected to Claude yet: {exc}")
            return
        except Refused as exc:
            send_text(chat_id, f"I can't help with that one: {exc}")
            return
        except Exception:
            log.exception("agent failed")
            send_text(chat_id, "Sorry, something went wrong while I was searching. Please try again.")
            return
        send_text(chat_id, reply.text)
        for lid in reply.layouts:
            meta = store.load_layout_meta(lid) or {}
            p = store.layout_png_path(lid)
            if p.exists():
                send_photo(chat_id, p.read_bytes(), (meta.get("fit") or {}).get("summary", meta.get("title", "")))


def handle_video(chat_id: int, file_id: str, file_size: int, caption: str) -> None:
    if file_size and file_size > MAX_DOWNLOAD:
        send_text(chat_id, "That video is over Telegram's 20 MB limit for bots. Try a shorter clip (30-40 s, or "
                           "lower resolution), or upload it on the RoomFit web page.")
        return
    with keep_awake("roomfit-tg-scan"):
        send_text(chat_id, "Got the video. Measuring your room now; this takes a minute or two...")
        info = tg("getFile", file_id=file_id)
        path = (info.get("result") or {}).get("file_path")
        if not path:
            send_text(chat_id, "I couldn't download that video from Telegram. Please try sending it again.")
            return
        job_id, folder = store.new_job_dir()
        dest = folder / f"input_00{Path(path).suffix or '.mp4'}"
        url = f"https://api.telegram.org/file/bot{get_settings().telegram_bot_token}/{path}"
        with httpx.stream("GET", url, timeout=120) as r, dest.open("wb") as out:
            for chunk in r.iter_bytes():
                out.write(chunk)
        store.save_job(job_id, {"id": job_id, "state": "queued"})
        room_id = run_scan(job_id, [dest], hint=caption, chat_key=f"telegram-{chat_id}")
        job = store.load_job(job_id) or {}
        if not room_id:
            send_text(chat_id, f"{job.get('message', 'The scan failed.')} Try again with a slower, steadier video.")
            return
        room = store.load_room(room_id)
        send_photo(chat_id, render_room(room), f"{room.name}: about {room.width / 100:.2f} x {room.depth / 100:.2f} m")
        items = ", ".join(o.name for o in room.objects[:12]) or "no furniture"
        send_text(chat_id, f"{job.get('message', 'Done.')}\nI see: {items}.\n\nAnything wrong? Tell me (e.g. "
                           "\"the room is 3.2 m wide\", \"the wardrobe is built in\"). Otherwise, what are you "
                           "looking for?")


@router.post("/telegram/webhook/{secret}")
async def webhook(secret: str, request: Request, background: BackgroundTasks,
                  x_telegram_bot_api_secret_token: str | None = Header(default=None)) -> dict:
    expected = get_settings().telegram_webhook_secret or ""
    if not expected or not hmac.compare_digest(secret, expected) or \
            not hmac.compare_digest(x_telegram_bot_api_secret_token or "", expected):
        raise HTTPException(403, "forbidden")
    update = await request.json()
    msg = update.get("message") or update.get("edited_message")
    if not msg:
        return {"ok": True}
    chat_id = msg["chat"]["id"]
    text = (msg.get("text") or "").strip()

    if text.startswith("/start") or text.startswith("/help"):
        background.add_task(send_text, chat_id, WELCOME + f"\n\n(Your chat id is {chat_id}.)")
        return {"ok": True}
    if not _allowed(chat_id):
        background.add_task(send_text, chat_id, "Sorry, this RoomFit agent is private.")
        return {"ok": True}

    video = msg.get("video") or msg.get("video_note")
    doc = msg.get("document")
    if not video and doc and str(doc.get("mime_type", "")).startswith("video/"):
        video = doc
    if video:
        background.add_task(handle_video, chat_id, video["file_id"], video.get("file_size") or 0,
                            msg.get("caption", ""))
    elif msg.get("photo"):
        background.add_task(send_text, chat_id, "Photos alone aren't enough to measure a room. Please send a short "
                                                "video walking around it.")
    elif text:
        background.add_task(handle_text, chat_id, text)
    # Answer Telegram right away; the work continues in the background.
    return {"ok": True}


def set_webhook() -> None:
    s = get_settings()
    if not (s.telegram_bot_token and s.telegram_webhook_secret and s.public_base_url):
        sys.exit("Set TELEGRAM_BOT_TOKEN, TELEGRAM_WEBHOOK_SECRET and PUBLIC_BASE_URL first.")
    url = f"{s.public_base_url}/telegram/webhook/{s.telegram_webhook_secret}"
    out = tg("setWebhook", url=url, secret_token=s.telegram_webhook_secret,
             allowed_updates=["message", "edited_message"], drop_pending_updates=True)
    print("setWebhook:", out.get("description", out))
    tg("setMyCommands", commands=[{"command": "start", "description": "How to use RoomFit"}])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "set-webhook":
        set_webhook()
    else:
        print("usage: python -m roomfit.channels.telegram set-webhook")
