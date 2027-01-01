"""Where the spend totals live, so the caps survive restarts.

With ROOMFIT_LEDGER_URI set (a MongoDB address), each ledger is one document in the
database's `ledgers` collection. Hosts such as Hugging Face Spaces wipe local files
on every restart, and a spending cap that resets with them isn't a cap.

Without it, each ledger is a JSON file in DATA_DIR, which is fine on your own computer.

If the database can't be reached, read() and write() raise LedgerUnavailable, and the
callers treat that as "stop spending": the caps fail closed.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from .config import get_settings


class LedgerUnavailable(RuntimeError):
    """The spend totals can't be read or saved right now."""


@lru_cache(maxsize=1)
def _collection():
    uri = os.environ.get("ROOMFIT_LEDGER_URI", "").strip()
    if not uri:
        return None
    from pymongo import MongoClient

    client = MongoClient(uri, serverSelectionTimeoutMS=5000, connectTimeoutMS=5000, appname="roomfit")
    return client.get_default_database(default="roomfit")["ledgers"]


def backend() -> str:
    return "mongodb" if os.environ.get("ROOMFIT_LEDGER_URI", "").strip() else "file"


def _path(name: str) -> Path:
    return get_settings().data_dir / f"{name}.json"


def read(name: str) -> dict:
    """The ledger called `name`, or {} if it doesn't exist yet."""
    col = _collection()
    if col is None:
        try:
            return json.loads(_path(name).read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}
    try:
        doc = col.find_one({"_id": name})
    except Exception as exc:  # network, auth or DNS trouble
        raise LedgerUnavailable(f"can't read the {name} ledger: {exc}") from exc
    if not doc:
        return {}
    # Stored as a JSON string: visitor ids become keys, and Mongo is picky about key names.
    return json.loads(doc.get("json") or "{}")


def write(name: str, data: dict) -> None:
    col = _collection()
    text = json.dumps(data)
    if col is None:
        path = _path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
        return
    try:
        col.replace_one({"_id": name}, {"_id": name, "json": text}, upsert=True)
    except Exception as exc:
        raise LedgerUnavailable(f"can't save the {name} ledger: {exc}") from exc
