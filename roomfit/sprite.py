"""Keep the Sprite awake while long work runs.

Sprites pause after about 30 s with no inbound activity. A room scan or a deal
hunt can take a minute or two, so long jobs register a task with the Sprite's
local API (``/.sprite/api.sock``) and delete it when done. Off a Sprite this
does nothing.
"""

from __future__ import annotations

import logging
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path

import httpx

log = logging.getLogger(__name__)
SOCK = Path("/.sprite/api.sock")


def on_sprite() -> bool:
    return SOCK.exists()


def _client() -> httpx.Client:
    return httpx.Client(transport=httpx.HTTPTransport(uds=str(SOCK)), base_url="http://sprite", timeout=5)


@contextmanager
def keep_awake(label: str = "roomfit", minutes: int = 20):
    if not on_sprite():
        yield
        return
    name = f"{label}-{uuid.uuid4().hex[:6]}"
    stop = threading.Event()
    try:
        with _client() as c:
            c.post("/v1/tasks", json={"name": name, "expire": f"{minutes}m"})
    except Exception as exc:  # never fail the job because keep-alive failed
        log.warning("could not register sprite task: %s", exc)

    def heartbeat() -> None:
        while not stop.wait(240):
            try:
                with _client() as c:
                    c.put(f"/v1/tasks/{name}", json={"expire": f"{minutes}m"})
            except Exception as exc:
                log.debug("sprite heartbeat failed: %s", exc)

    t = threading.Thread(target=heartbeat, daemon=True)
    t.start()
    try:
        yield
    finally:
        stop.set()
        try:
            with _client() as c:
                c.delete(f"/v1/tasks/{name}")
        except Exception:
            pass
