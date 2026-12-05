"""City-independent analyses kept in memory so a city change re-runs only the rule layer (ADR D11 addendum).

One entry per analysed photo: what the models saw (objects, boxes, groups, material and battery signals) and
the Vietnamese decisions, before any city mapping. Never written to disk; the id is an unguessable token so
another device on the LAN cannot read someone else's result. Expired or evicted -> the caller asks for the
photo again; the models are never re-run implicitly.
"""
from __future__ import annotations

import copy
import secrets
import threading
import time
from collections import OrderedDict

TTL_SECONDS = 3 * 60 * 60
MAX_ENTRIES = 200
_lock = threading.Lock()
_entries: OrderedDict[str, tuple[float, dict]] = OrderedDict()


def _expire(now: float):
    for key in [k for k, (at, _) in _entries.items() if now - at > TTL_SECONDS]:
        del _entries[key]
    while len(_entries) > MAX_ENTRIES:
        _entries.popitem(last=False)


def put(base: dict) -> str:
    key = secrets.token_urlsafe(16)
    with _lock:
        now = time.monotonic()
        _entries[key] = (now, copy.deepcopy(base))
        _expire(now)
    return key


def get(key: str) -> dict | None:
    with _lock:
        _expire(time.monotonic())
        entry = _entries.get(key)
        if entry is None:
            return None
        _entries.move_to_end(key)
        return copy.deepcopy(entry[1])


def clear():
    with _lock:
        _entries.clear()
