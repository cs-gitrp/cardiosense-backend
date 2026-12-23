""""Was this clear?" on an atlas page or the guide: two counts per page, and nothing else.

  POST /v1/clear          {"page": "/learn/afib", "clear": true|false} -> 204, empty
  GET  /v1/clear?page=... {"page", "yes", "no", "since", "counts_are", "caveat"}
  GET  /v1/clear          {"pages": {path: {"yes", "no"}}, "since", "known_pages", "counts_are", "caveat"}

What is stored is two integers per page. There is no row per answer and no timestamp on an answer: a table of
individual presses would record when each person read each page, and with any other log that narrows down who they
were, while two counts cannot. Nothing identifies anyone, nothing is logged, and no cookie is set.

Because nothing identifies anyone, nothing stops the same person answering twice - the browser's own note is a
courtesy. So every answer the endpoint gives carries that caveat in its own body, where it travels with the numbers
onto whichever page shows them.

`page` is checked against a list this module computes from the site's own data (the guide's site.json and the library's
findings), never a list kept by hand: an unknown path is 422, so this can never become a store of free text.

Kept in Supabase (table cs_clear and function cs_clear_add, db/cs_clear.sql) with the same secret key as share links;
CARDIOSENSE_SHARES=memory keeps the counts in this process instead. With neither, counting is off and both verbs say
so with 503.
"""
from __future__ import annotations

import logging
import os
import re
import threading
from datetime import date
from functools import lru_cache

import httpx
from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, Field

from api.shares import Unavailable, _secret

log = logging.getLogger("cardiosense.api")
TABLE = "cs_clear"
OFF = "Counting whether a page was clear is not switched on on this server."
SLOW = "The counter is not answering right now. Try again in a minute."
COUNTS_ARE = "rough"
CAVEAT = ("One answer per browser is a courtesy, not a guarantee: nothing identifies anyone, so nothing stops the "
          "same person answering twice.")
PAGE = r"^/[A-Za-z0-9/_-]{0,80}$"


@lru_cache(maxsize=1)
def pages() -> frozenset[str]:
    """Every page that may be answered about, worked out from the site's own data rather than kept by hand: the guide's
    site.json paths, and one atlas page per library finding. The atlas slug comes from library.slug_of, which is the
    website's own rule (src/lib/cardiosense/findings/slug.ts) - a second copy of it here could drift from the routes
    and silently drop a page's answers."""
    from cardiosense_ml.guide import library

    out = {p["path"] for p in library.site()["pages"] if p.get("path")}
    out |= {f"/learn/{library.slug_of(code)}" for code in library.findings()}
    return frozenset(p for p in out if re.match(PAGE, p))


class Answer(BaseModel):
    page: str = Field(min_length=1, max_length=81, pattern=PAGE)
    clear: bool


# --------------------------------------------------------------------------------------------------------- stores

class MemoryStore:
    def __init__(self) -> None:
        self.counts: dict[str, list[int]] = {}
        self.since = date.today().isoformat()
        self.lock = threading.Lock()

    def add(self, page: str, clear: bool) -> None:
        with self.lock:
            row = self.counts.setdefault(page, [0, 0])
            row[0 if clear else 1] += 1

    def all(self) -> tuple[dict[str, dict[str, int]], str]:
        with self.lock:
            return {p: {"yes": y, "no": n} for p, (y, n) in self.counts.items()}, self.since


class SupabaseStore:
    def __init__(self, url: str, key: str, client: httpx.Client | None = None):
        headers = {"apikey": key}
        if key.startswith("eyJ"):  # the older kind of key is a token as well; the new kind must not go here
            headers["Authorization"] = f"Bearer {key}"
        self.base, self.headers = url.rstrip("/"), headers
        self.http = client or httpx.Client(timeout=15)

    def _call(self, method: str, path: str, **kw) -> httpx.Response:
        try:
            r = self.http.request(method, f"{self.base}/rest/v1/{path}",
                                  headers={**self.headers, **kw.pop("headers", {})}, **kw)
        except httpx.HTTPError as e:
            raise Unavailable(type(e).__name__) from None
        if r.status_code >= 400:
            raise Unavailable(f"HTTP {r.status_code}")
        return r

    def add(self, page: str, clear: bool) -> None:
        # one round trip, and the row is never read back: the database does the adding (db/cs_clear.sql)
        self._call("POST", "rpc/cs_clear_add", json={"p_page": page, "p_clear": clear},
                   headers={"Prefer": "return=minimal"})

    def all(self) -> tuple[dict[str, dict[str, int]], str]:
        rows = self._call("GET", TABLE, params={"select": "page,yes,no"}).json()
        counts = {r["page"]: {"yes": int(r["yes"]), "no": int(r["no"])} for r in rows
                  if (int(r["yes"]) or int(r["no"]))}
        try:
            meta = self._call("GET", "cs_clear_meta", params={"select": "since", "limit": "1"}).json()
            since = meta[0]["since"] if meta else None
        except Unavailable:
            since = None
        return counts, since


@lru_cache(maxsize=1)
def store():
    if os.environ.get("CARDIOSENSE_SHARES") == "memory":
        return MemoryStore()
    from cardiosense_ml.guide.providers import get_key

    url, key = get_key("SUPABASE_URL"), get_key("SUPABASE_SECRET_KEY")
    if not url or not key:
        return None
    if not url.startswith("https://") or not _secret(key):
        log.error("the clear counter is off: SUPABASE_URL must be https and SUPABASE_SECRET_KEY the secret key")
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
    except Unavailable as e:
        log.warning("clear counter: %s failed (%s)", what, e)
        raise HTTPException(503, SLOW) from None


def create_router() -> APIRouter:
    router = APIRouter()

    @router.post("/v1/clear", status_code=204)
    def say(answer: Answer):
        if answer.page not in pages():
            raise HTTPException(422, "That is not a page of this site.")
        _try("add", _on().add, answer.page, answer.clear)
        return Response(status_code=204)

    @router.get("/v1/clear")
    def counts(page: str | None = Query(None, max_length=81)):
        s = _on()
        if page is not None and page not in pages():
            raise HTTPException(422, "That is not a page of this site.")
        got, since = _try("read", s.all)
        common = {"since": since, "counts_are": COUNTS_ARE, "caveat": CAVEAT}
        if page is None:
            return {"pages": got, "known_pages": len(pages()), **common}
        return {"page": page, **got.get(page, {"yes": 0, "no": 0}), **common}

    return router
