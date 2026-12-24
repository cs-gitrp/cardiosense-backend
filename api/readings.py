"""Keeping readings across devices, for the people who choose an account. Nobody has to.

  GET    /v1/readings/status     whether sync is available here, and its limits
  GET    /v1/readings            the signed-in person's readings: ids, sizes and dates, never contents
  PUT    /v1/readings/{id}       store or replace one encrypted reading
  GET    /v1/readings/{id}       fetch it back
  DELETE /v1/readings/{id}       remove it; gone means gone

The server cannot read what it keeps. The browser encrypts each reading with a key derived from the account, which is
never sent here, exactly as share links already work: what arrives is base64url and opaque. So this endpoint can hold
somebody's heart recordings without being able to look at them, and a leak of this table is a leak of ciphertext.

Who can reach what is guarded twice over, and neither layer trusts the other:
  - the table's row level security ties rows to auth.uid(), so a browser talking to Supabase directly sees only its
    own (db/cs_readings.sql);
  - this API verifies the token itself and scopes every single query by the user id from that token, because it
    connects with the project's secret key, which bypasses RLS by design.
`api/tests/test_readings_api.py` tries to reach another person's reading through every verb and must get nothing.

Nothing here is needed to read an ECG. Readings live in the browser by default; this is the opt-in copy.
"""
from __future__ import annotations

import logging
import os
import re
import threading
from datetime import datetime, timezone
from functools import lru_cache

import httpx
from fastapi import APIRouter, HTTPException, Path, Request
from pydantic import BaseModel, Field

from api.accounts import required
from api.shares import Unavailable, _secret

log = logging.getLogger("cardiosense.api")

TABLE = "cs_readings"
MAX_CHARS = 2_800_000          # about 2 MB encrypted; a 10 s 12-lead reading is well under 0.5 MB
MAX_PER_PERSON = 50            # the free database is 500 MB in all; 50 x 2 MB is a fair share of it
# The browser writes one tiny sealed item at setup and reads it back to check the recovery key still opens things.
# It is housekeeping, not one of the person's readings, so it does not use up a slot: otherwise somebody with 48 saved
# readings would be shown "49 of 50" and reasonably think something had gone wrong. Kept out of the count and the
# limit, but NOT hidden - the server does hold it, and `counted: false` says which items are in the number.
UNCOUNTED = frozenset({"cs-key-check"})
ID = r"^[A-Za-z0-9_-]{8,64}$"
OFF = "Keeping readings across devices is not set up on this server. Readings still work in your browser."
SLOW = "The store is not answering right now. Your reading is still in this browser. Try again in a minute."
FULL = (f"That would be more than {MAX_PER_PERSON} kept readings. Remove one you no longer need, or keep the rest in "
        "this browser only.")
GONE = ("That account no longer exists, so there is nothing to sync to. Your readings are still in this browser - "
        "export them before signing in again.")


class Reading(BaseModel):
    data: str = Field(min_length=40, max_length=MAX_CHARS, pattern=r"^[A-Za-z0-9_-]+$")  # base64url, opaque here


def _now() -> datetime:
    return datetime.now(timezone.utc)


class MemoryStore:
    """Development and tests. Keyed the same way as the table: (person, id)."""

    def __init__(self) -> None:
        self.rows: dict[tuple[str, str], dict] = {}
        self.lock = threading.Lock()

    def put(self, person: str, rid: str, data: str) -> None:
        with self.lock:
            kept = sum(1 for (p, r) in self.rows if p == person and r not in UNCOUNTED)
            if (person, rid) not in self.rows and rid not in UNCOUNTED and kept >= MAX_PER_PERSON:
                raise Full()
            was = self.rows.get((person, rid))
            self.rows[(person, rid)] = {"id": rid, "data": data, "bytes": len(data),
                                        "created_at": (was or {}).get("created_at", _now()), "updated_at": _now()}

    def get(self, person: str, rid: str) -> dict | None:
        with self.lock:
            return self.rows.get((person, rid))

    def list(self, person: str) -> list[dict]:
        with self.lock:
            rows = [r for (p, _), r in self.rows.items() if p == person]
        return sorted(rows, key=lambda r: r["updated_at"], reverse=True)

    def delete(self, person: str, rid: str) -> bool:
        with self.lock:
            return self.rows.pop((person, rid), None) is not None


class Full(Exception):
    """Too many kept readings for one person."""


class NoSuchAccount(Exception):
    """The token names an account the database does not have - it was deleted while the token was still alive."""


class SupabaseStore:
    def __init__(self, url: str, key: str, client: httpx.Client | None = None):
        headers = {"apikey": key}
        if key.startswith("eyJ"):  # the older kind of key is a token as well; the new kind must not go here
            headers["Authorization"] = f"Bearer {key}"
        self.url, self.headers = f"{url.rstrip('/')}/rest/v1/{TABLE}", headers
        self.http = client or httpx.Client(timeout=20)

    def _call(self, method: str, params: dict, **kw) -> httpx.Response:
        try:
            r = self.http.request(method, self.url, params=params,
                                  headers={**self.headers, **kw.pop("headers", {})}, **kw)
        except httpx.HTTPError as e:
            raise Unavailable(type(e).__name__) from None
        if r.status_code >= 400:
            raise Unavailable(f"HTTP {r.status_code}")
        return r

    def put(self, person: str, rid: str, data: str) -> None:
        if rid not in UNCOUNTED and self.get(person, rid) is None and counted(self.list(person)) >= MAX_PER_PERSON:
            raise Full()
        row = {"user_id": person, "id": rid, "data": data, "bytes": len(data),
               "updated_at": _now().isoformat()}
        try:
            self._call("POST", {"on_conflict": "user_id,id"}, json=row,
                       headers={"Prefer": "resolution=merge-duplicates,return=minimal"})
        except Unavailable as e:
            # the table's foreign key to auth.users: a token can outlive the account it names by up to an hour
            if str(e) == "HTTP 409":
                raise NoSuchAccount() from None
            raise

    def get(self, person: str, rid: str) -> dict | None:
        rows = self._call("GET", {"user_id": f"eq.{person}", "id": f"eq.{rid}",
                                  "select": "id,data,bytes,created_at,updated_at"}).json()
        return rows[0] if rows else None

    def list(self, person: str) -> list[dict]:
        return self._call("GET", {"user_id": f"eq.{person}", "select": "id,bytes,created_at,updated_at",
                                  "order": "updated_at.desc"}).json()

    def delete(self, person: str, rid: str) -> bool:
        r = self._call("DELETE", {"user_id": f"eq.{person}", "id": f"eq.{rid}"},
                       headers={"Prefer": "return=representation"})
        return bool(r.json()) if r.content else True


@lru_cache(maxsize=1)
def store():
    if os.environ.get("CARDIOSENSE_SHARES") == "memory":
        return MemoryStore()
    from cardiosense_ml.guide.providers import get_key

    url, key = get_key("SUPABASE_URL"), get_key("SUPABASE_SECRET_KEY")
    if not url or not key:
        return None
    if not url.startswith("https://") or not _secret(key):
        log.error("keeping readings is off: SUPABASE_URL must be https and SUPABASE_SECRET_KEY the secret key")
        return None
    return SupabaseStore(url, key)


def _on():
    s = store()
    if s is None:
        raise HTTPException(503, OFF)
    return s


def _try(what: str, f, *a):
    try:
        return f(*a)
    except Full:
        raise HTTPException(409, FULL) from None
    except NoSuchAccount:
        raise HTTPException(401, GONE) from None
    except Unavailable as e:
        log.warning("readings store: %s failed (%s)", what, e)
        raise HTTPException(503, SLOW) from None


def counted(rows: list[dict]) -> int:
    """How many of a person's items are their readings: what the website shows as "n of 50"."""
    return sum(1 for r in rows if r["id"] not in UNCOUNTED)


def _seen(row: dict) -> dict:
    """What the website is told about a reading it has not asked to open: never the contents."""
    return {"id": row["id"], "bytes": row["bytes"], "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]), "counted": row["id"] not in UNCOUNTED}


def create_router() -> APIRouter:
    router = APIRouter()

    @router.get("/v1/readings/status")
    def status():
        return {"available": store() is not None, "max_bytes": MAX_CHARS, "max_readings": MAX_PER_PERSON,
                "uncounted_ids": sorted(UNCOUNTED),
                "needs_an_account": True,
                "note": "Readings are kept in your browser whether or not you sign in. This copy is encrypted before "
                        "it leaves the browser, with a key this server never receives.",
                "server_can_read_them": False}

    @router.get("/v1/readings")
    def index(request: Request):
        person = required(request)
        rows = _try("list", _on().list, person.id)
        return {"readings": [_seen(r) for r in rows], "kept": counted(rows), "max_readings": MAX_PER_PERSON,
                "uncounted_ids": sorted(UNCOUNTED)}

    @router.put("/v1/readings/{rid}", status_code=204)
    def put(request: Request, body: Reading, rid: str = Path(pattern=ID)):
        person = required(request)
        _try("put", _on().put, person.id, rid, body.data)
        return None

    @router.get("/v1/readings/{rid}")
    def get(request: Request, rid: str = Path(pattern=ID)):
        person = required(request)
        row = _try("get", _on().get, person.id, rid)
        if row is None:
            raise HTTPException(404, "No kept reading with that name.")
        return {**_seen(row), "data": row["data"]}

    @router.delete("/v1/readings/{rid}")
    def remove(request: Request, rid: str = Path(pattern=ID)):
        person = required(request)
        if not _try("delete", _on().delete, person.id, rid):
            raise HTTPException(404, "No kept reading with that name.")
        return {"removed": rid}

    return router
