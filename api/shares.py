"""Share links: an encrypted copy of one reading that a doctor or a relative can open until it expires or is stopped.

  GET  /v1/shares/status          {"available": bool, "default_days", "max_days", "max_bytes"}
  POST /v1/shares                 {"data", "revoke_hash", "days"} -> {"id", "expires_at"}
  GET  /v1/shares/{id}            {"data", "expires_at"}; 410 once it expired, was stopped, or never existed
  POST /v1/shares/{id}/revoke     {"token"} -> {"stopped": true}; it stops working at that moment

The server cannot read what it keeps. The browser encrypts the reading with a key it makes up and puts that key only in
the link, after the "#", which browsers never send. It also makes up the token that stops the link and sends only its
SHA-256. Nothing here asks who anyone is, and neither ids nor contents are logged.

Kept in Supabase (table cs_shares, db/cs_shares.sql) through its REST interface with the secret key: SUPABASE_URL and
SUPABASE_SECRET_KEY, from the environment or .env. CARDIOSENSE_SHARES=memory keeps them in this process instead
(development and tests). With neither, sharing is off and /status says so.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import logging
import os
import secrets
import threading
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import httpx
from fastapi import APIRouter, HTTPException, Path, Response
from pydantic import BaseModel, Field

log = logging.getLogger("cardiosense.api")
DEFAULT_DAYS, MAX_DAYS = 30, 30
MAX_CHARS = 2_800_000  # about 2 MB encrypted; a 10 s 12-lead reading is well under 0.5 MB
TABLE = "cs_shares"
GONE = "This link no longer works: it expired, was stopped by the person who made it, or was copied incompletely."
OFF = "Sharing is not available on this server right now."
ID = r"^[A-Za-z0-9_-]{22}$"


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Unavailable(Exception):
    """The store did not answer; its reason is for the server log only."""


class MemoryStore:
    def __init__(self):
        self.rows, self.lock = {}, threading.Lock()

    def put(self, row: dict) -> None:
        with self.lock:
            now = _now()
            self.rows = {k: r for k, r in self.rows.items() if r["expires_at"] > now}
            self.rows[row["id"]] = row

    def get(self, sid: str) -> dict | None:
        r = self.rows.get(sid)
        return r if r and r["expires_at"] > _now() else None

    def delete(self, sid: str) -> None:
        with self.lock:
            self.rows.pop(sid, None)


class SupabaseStore:
    def __init__(self, url: str, key: str, client: httpx.Client | None = None):
        headers = {"apikey": key}
        if key.startswith("eyJ"):  # the older kind of key is a token and goes here as well; the new kind must not
            headers["Authorization"] = f"Bearer {key}"
        self.url, self.headers = f"{url.rstrip('/')}/rest/v1/{TABLE}", headers
        self.http = client or httpx.Client(timeout=15)

    def _call(self, method: str, params: dict, **kw) -> httpx.Response:
        try:
            r = self.http.request(method, self.url, params=params, headers={**self.headers, **kw.pop("headers", {})}, **kw)
        except httpx.HTTPError as e:
            raise Unavailable(type(e).__name__) from None
        if r.status_code >= 400:
            raise Unavailable(f"HTTP {r.status_code}")
        return r

    def put(self, row: dict) -> None:
        try:
            self._call("DELETE", {"expires_at": f"lt.{_now().isoformat()}"})  # sweep what has expired
        except Unavailable:
            pass  # expired rows are never served anyway
        self._call("POST", {}, json={**row, **{k: row[k].isoformat() for k in ("created_at", "expires_at")}},
                   headers={"Prefer": "return=minimal"})

    def get(self, sid: str) -> dict | None:
        rows = self._call("GET", {"id": f"eq.{sid}", "expires_at": f"gt.{_now().isoformat()}",
                                  "select": "data,revoke_hash,expires_at"}).json()
        return {**rows[0], "expires_at": datetime.fromisoformat(rows[0]["expires_at"])} if rows else None

    def delete(self, sid: str) -> None:
        self._call("DELETE", {"id": f"eq.{sid}"})


def _secret(key: str) -> bool:
    """Only the project's secret key may be used: the public one could not write, and must never be mistaken for it."""
    if key.startswith("sb_secret_"):
        return True
    try:
        body = key.split(".")[1]
        return json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4))).get("role") == "service_role"
    except (IndexError, ValueError, AttributeError, binascii.Error):
        return False


@lru_cache(maxsize=1)
def store():
    if os.environ.get("CARDIOSENSE_SHARES") == "memory":
        return MemoryStore()
    from cardiosense_ml.guide.providers import get_key

    url, key = get_key("SUPABASE_URL"), get_key("SUPABASE_SECRET_KEY")
    if not url or not key:
        return None
    if not url.startswith("https://") or not _secret(key):
        log.error("sharing is off: SUPABASE_URL must be https and SUPABASE_SECRET_KEY the project's secret key")
        return None
    return SupabaseStore(url, key)


class NewShare(BaseModel):
    data: str = Field(min_length=40, max_length=MAX_CHARS, pattern=r"^[A-Za-z0-9_-]+$")  # base64url
    revoke_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    days: int = Field(DEFAULT_DAYS, ge=1, le=MAX_DAYS)


class Revoke(BaseModel):
    token: str = Field(min_length=20, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")


def _on():
    s = store()
    if s is None:
        raise HTTPException(503, OFF)
    return s


def _try(what: str, f, *a):
    try:
        return f(*a)
    except Unavailable as e:
        log.warning("share store: %s failed (%s)", what, e)
        raise HTTPException(503, "Sharing is not answering right now. Try again in a minute.") from None


def create_router() -> APIRouter:
    r = APIRouter(prefix="/v1/shares", tags=["shares"])

    @r.get("/status")
    def status():
        return {"available": store() is not None, "default_days": DEFAULT_DAYS, "max_days": MAX_DAYS,
                "max_bytes": MAX_CHARS * 3 // 4}

    @r.post("", status_code=201)
    def create(s: NewShare, response: Response):
        kept, now = _on(), _now()
        row = {"id": secrets.token_urlsafe(16), "data": s.data, "revoke_hash": s.revoke_hash, "created_at": now,
               "expires_at": now + timedelta(days=s.days)}
        _try("saving", kept.put, row)
        response.headers["Cache-Control"] = "no-store"
        return {"id": row["id"], "expires_at": row["expires_at"].isoformat()}

    @r.get("/{sid}")
    def read(response: Response, sid: str = Path(pattern=ID)):
        row = _try("reading", _on().get, sid)
        if row is None:
            raise HTTPException(410, GONE, headers={"Cache-Control": "no-store"})
        response.headers["Cache-Control"] = "no-store"  # a stopped link must not live on in a cache
        return {"data": row["data"], "expires_at": row["expires_at"].isoformat()}

    @r.post("/{sid}/revoke")
    def revoke(body: Revoke, sid: str = Path(pattern=ID)):
        kept = _on()
        row = _try("reading", kept.get, sid)
        if row is not None:  # already gone: what was asked for is already true
            if not hmac.compare_digest(hashlib.sha256(body.token.encode()).hexdigest(), row["revoke_hash"]):
                raise HTTPException(403, "Only the browser that made this link can stop it.")
            _try("stopping", kept.delete, sid)
        return {"stopped": True}

    return r
