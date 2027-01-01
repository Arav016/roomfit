"""Daily spending caps, so a public link can't run the Claude credits dry.

Four limits, in estimated USD (see usage.py for how a call is priced):

  * TOTAL_CAP: the most RoomFit may ever spend, across all days, so prepaid credit
    can't be used up by steady daily traffic. Claude calls stop once it's reached.
  * DAILY_CAP: the hard ceiling for everyone together per UTC day.
  * PUBLIC_CAP: visitors without an access code stop here, which keeps the rest of
    the day's money for people with the code (hackathon judges).
  * VISITOR_CAP: one visitor (one browser cookie) without a code, so a single
    person can't use up everyone's share.

Who is spending is carried in a context variable, set by the web layer around each
request or scan, and usage.record() adds each call's cost to today's ledger.

The totals live in ledger.py (MongoDB when ROOMFIT_LEDGER_URI is set, else a file). If
they can't be read or saved, spending stops until they can: the caps fail closed.
"""

from __future__ import annotations

import contextvars
import logging
import os
import threading
import time
from contextlib import contextmanager
from typing import Iterator, Literal

from . import ledger
from .ledger import LedgerUnavailable

log = logging.getLogger(__name__)

Tier = Literal["public", "code"]

# Rough cost of one action, used as headroom so the hard cap isn't overshot.
CHAT_ESTIMATE = 0.60
SCAN_ESTIMATE = 0.40

_lock = threading.Lock()
# Costs that happened but couldn't be saved yet. They're added on the next save, and
# nothing new may start until that works.
_unsaved: list[tuple[float, str | None, str]] = []
_who: contextvars.ContextVar[tuple[str | None, Tier] | None] = contextvars.ContextVar("roomfit_spender",
                                                                                      default=None)


class BudgetExceeded(RuntimeError):
    """Raised before a Claude call once today's hard cap is used up."""


def _cap(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def caps() -> dict[str, float]:
    return {"total": _cap("ROOMFIT_TOTAL_CAP_USD", 15.0),
            "daily": _cap("ROOMFIT_DAILY_CAP_USD", 1.5),
            "public": _cap("ROOMFIT_PUBLIC_CAP_USD", 0.75),
            "visitor": _cap("ROOMFIT_VISITOR_CAP_USD", 0.30)}


def _today() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


def _load() -> dict:
    data = ledger.read("spend")  # raises LedgerUnavailable
    all_time = float(data.get("all_time", 0.0) or 0.0)  # never resets
    if data.get("day") != _today():  # a new day starts from zero
        data = {"day": _today(), "total": 0.0, "public": 0.0, "code": 0.0, "visitors": {}}
    data["all_time"] = all_time
    return data


@contextmanager
def spending_as(owner: str | None, tier: Tier) -> Iterator[None]:
    token = _who.set((owner, tier))
    try:
        yield
    finally:
        _who.reset(token)


def _flush_locked() -> bool:
    """Save any unsaved costs. Call with _lock held. False if the ledger is unreachable."""
    if not _unsaved:
        return True
    try:
        data = _load()
        for usd, owner, tier in _unsaved:
            data["total"] = round(data["total"] + usd, 5)
            data["all_time"] = round(data["all_time"] + usd, 5)
            data[tier] = round(data.get(tier, 0.0) + usd, 5)
            if owner and tier == "public":
                data["visitors"][owner] = round(data["visitors"].get(owner, 0.0) + usd, 5)
        ledger.write("spend", data)
    except LedgerUnavailable as exc:
        log.warning("Spend not saved yet (%d cost(s) waiting): %s", len(_unsaved), exc)
        return False
    _unsaved.clear()
    return True


def _current() -> dict:
    """Today's totals, with every cost saved. Raises LedgerUnavailable otherwise."""
    with _lock:
        if not _flush_locked():
            raise LedgerUnavailable("earlier spending hasn't been saved yet")
        return _load()


def add(usd: float) -> None:
    """Add a call's cost to today's ledger, under whoever is spending right now."""
    owner, tier = _who.get() or (None, "public")
    with _lock:
        _unsaved.append((usd, owner, tier))
        _flush_locked()


def guard() -> None:
    """Called before every Claude call: stop mid-task once a hard cap is reached."""
    try:
        c, data = caps(), _current()
    except LedgerUnavailable as exc:
        log.warning("Claude call blocked: %s", exc)
        raise BudgetExceeded(UNAVAILABLE) from exc
    if data["all_time"] >= c["total"]:
        raise BudgetExceeded(SPENT)
    if data["total"] >= c["daily"]:
        raise BudgetExceeded(PAUSED)


SPENT = ("RoomFit has used the AI budget set aside for this demo, so new searches are off. "
         "The sample room and 3D view still work, and the demo video shows the rest.")
PAUSED = ("RoomFit has used today's budget for AI and deal searches, so it's paused until "
          "midnight UTC. The sample room and 3D view still work.")
PUBLIC_DONE = ("RoomFit has used today's budget for visitors, so new searches are paused until "
               "midnight UTC. If you have an access code, enter it to keep going.")
UNAVAILABLE = ("RoomFit can't check its AI budget right now, so new searches are paused. "
               "Try again in a few minutes. The sample room and 3D view still work.")
VISITOR_DONE = ("You've used your share of today's searches. They reset at midnight UTC. "
                "If you have an access code, enter it to keep going.")


def check(owner: str | None, tier: Tier, estimate: float) -> str | None:
    """None if this visitor may start something costing about `estimate`, else why not."""
    try:
        c, data = caps(), _current()
    except LedgerUnavailable:
        return UNAVAILABLE
    if data["all_time"] + estimate > c["total"]:
        return SPENT
    if data["total"] + estimate > c["daily"]:
        return PAUSED
    if tier == "public":
        if data["public"] >= c["public"]:
            return PUBLIC_DONE
        if owner and data["visitors"].get(owner, 0.0) >= c["visitor"]:
            return VISITOR_DONE
    return None


def status(owner: str | None, tier: Tier) -> dict:
    c = caps()
    try:
        data = _current()
    except LedgerUnavailable:
        return {"day": _today(), "tier": tier, "daily_cap": c["daily"], "total_cap": c["total"],
                "blocked": UNAVAILABLE}
    out = {"day": data["day"], "tier": tier, "spent_today": round(data["total"], 2),
           "daily_cap": c["daily"], "spent_all_time": round(data["all_time"], 2), "total_cap": c["total"]}
    if tier == "public":
        out["your_spend_today"] = round(data["visitors"].get(owner or "", 0.0), 2)
        out["your_cap"] = c["visitor"]
    out["blocked"] = check(owner, tier, 0.0)
    return out
