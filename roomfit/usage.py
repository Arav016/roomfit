"""Track what each Claude call costs, so spend is visible at /api/usage and in the logs.

Prices are list prices in USD per million tokens (2026-11) and are only an estimate:
the Anthropic Console is the source of truth for billing.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

from .config import get_settings

log = logging.getLogger(__name__)
_lock = threading.Lock()

# model prefix -> (input $/MTok, output $/MTok, cache read $/MTok)
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-sonnet-5": (2.00, 10.00, 0.20),
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-opus-5": (5.00, 25.00, 0.50),
}
HAIKU_LONG_PROMPT = (0.50, 2.50, 0.05)  # Haiku 5.5 above 100K prompt tokens
WEB_SEARCH_PER_CALL = 10.00 / 1000


def _price(model: str, prompt_tokens: int) -> tuple[float, float, float]:
    if model.startswith("claude-haiku-5-5") and prompt_tokens > 100_000:
        return HAIKU_LONG_PROMPT
    for prefix in sorted(PRICES, key=len, reverse=True):
        if model.startswith(prefix):
            return PRICES[prefix]
    return PRICES["claude-opus-5-5"]  # unknown model: assume the expensive end


def estimate(model: str, usage: Any) -> dict:
    g = lambda name: int(getattr(usage, name, 0) or 0)  # noqa: E731
    inp, out = g("input_tokens"), g("output_tokens")
    c_write, c_read = g("cache_creation_input_tokens"), g("cache_read_input_tokens")
    stu = getattr(usage, "server_tool_use", None)
    searches = int(getattr(stu, "web_search_requests", 0) or 0) if stu else 0
    fetches = int(getattr(stu, "web_fetch_requests", 0) or 0) if stu else 0
    p_in, p_out, p_read = _price(model, inp + c_write + c_read)
    usd = (inp * p_in + c_write * p_in * 1.25 + c_read * p_read + out * p_out) / 1e6 + searches * WEB_SEARCH_PER_CALL
    return {"input": inp, "output": out, "cache_write": c_write, "cache_read": c_read,
            "web_searches": searches, "web_fetches": fetches, "usd": round(usd, 5)}


def record(role: str, model: str, msg: Any) -> dict:
    served_by = getattr(msg, "model", None) or model
    est = estimate(served_by, getattr(msg, "usage", None))
    log.info("claude %s %s: in=%d out=%d searches=%d fetches=%d ~$%.4f", role, served_by, est["input"],
             est["output"], est["web_searches"], est["web_fetches"], est["usd"])
    path = get_settings().data_dir / "usage.json"
    with _lock:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            data = {"total_usd": 0.0, "by_role": {}, "by_model": {}, "recent": []}
        data["total_usd"] = round(data["total_usd"] + est["usd"], 5)
        for bucket, key in (("by_role", role), ("by_model", served_by)):
            data[bucket][key] = round(data[bucket].get(key, 0.0) + est["usd"], 5)
        data["recent"] = (data["recent"] + [{"t": round(time.time()), "role": role, "model": served_by, **est}])[-50:]
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    from . import budget
    budget.add(est["usd"])
    return est


def summary() -> dict:
    path = get_settings().data_dir / "usage.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {"total_usd": 0.0, "by_role": {}, "by_model": {}, "recent": []}
