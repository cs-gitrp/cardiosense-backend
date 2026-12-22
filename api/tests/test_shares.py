"""Share links: opened until they expire or are stopped, only by whoever has the link, stoppable only by their maker."""
from __future__ import annotations

import base64
import hashlib
import json
import logging
from datetime import timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

import api.main as m
from api import shares

TOKEN = "t" * 32
DATA = "A1_-" * 20
NEW = {"data": DATA, "revoke_hash": hashlib.sha256(TOKEN.encode()).hexdigest()}


class Table:
    """Supabase's REST interface for one table, as far as the store uses it."""

    def __init__(self):
        self.rows, self.seen, self.down = {}, [], None

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.seen.append(req)
        if self.down:
            if isinstance(self.down, Exception):
                raise self.down
            return httpx.Response(self.down, json={"message": "secret detail"})
        assert req.url.path == "/rest/v1/cs_shares"
        q = dict(req.url.params)

        def hit(r):
            return all({"eq": r[k] == v, "gt": r[k] > v, "lt": r[k] < v}[op] for k, (op, v) in
                       ((k, v.split(".", 1)) for k, v in q.items() if k != "select"))
        if req.method == "POST":
            r = json.loads(req.content)
            self.rows[r["id"]] = r
            return httpx.Response(201)
        found = [r for r in self.rows.values() if hit(r)]
        if req.method == "DELETE":
            assert q, "never delete without a filter"
            for r in found:
                del self.rows[r["id"]]
            return httpx.Response(204)
        return httpx.Response(200, json=[{k: r[k] for k in q["select"].split(",")} for r in found])


@pytest.fixture(params=["memory", "supabase"])
def client(request, monkeypatch):
    monkeypatch.setenv("CARDIOSENSE_SHARES_PER_MINUTE", "1000")
    table = Table()
    s = shares.MemoryStore() if request.param == "memory" else shares.SupabaseStore(
        "https://x.supabase.co/", "sb_secret_abc", httpx.Client(transport=httpx.MockTransport(table)))
    monkeypatch.setattr(shares, "store", lambda: s)
    c = TestClient(m.create_app())
    c.table = table
    return c


def make(c, **kw):
    r = c.post("/v1/shares", json={**NEW, **kw})
    assert r.status_code == 201, r.text
    return r.json()


def test_a_link_opens_until_it_is_stopped_and_then_never_again(client):
    a, b = make(client), make(client)
    assert a["id"] != b["id"] and len(a["id"]) == 22
    r = client.get(f"/v1/shares/{a['id']}")
    assert r.json() == {"data": DATA, "expires_at": a["expires_at"]} and r.headers["cache-control"] == "no-store"
    assert client.post(f"/v1/shares/{a['id']}/revoke", json={"token": TOKEN}).json() == {"stopped": True}
    gone = client.get(f"/v1/shares/{a['id']}")
    assert gone.status_code == 410 and "no longer works" in gone.json()["error"] and "data" not in gone.json()
    assert client.get(f"/v1/shares/{b['id']}").status_code == 200  # only the one that was stopped
    assert client.post(f"/v1/shares/{a['id']}/revoke", json={"token": TOKEN}).status_code == 200  # again: still true


def test_only_its_maker_can_stop_a_link(client):
    a = make(client)
    assert client.post(f"/v1/shares/{a['id']}/revoke", json={"token": "x" * 32}).status_code == 403
    assert client.post(f"/v1/shares/{a['id']}/revoke", json={"token": NEW["revoke_hash"]}).status_code == 403
    assert client.get(f"/v1/shares/{a['id']}").status_code == 200


def test_it_expires(client, monkeypatch):
    a, now = make(client, days=2), shares._now()
    monkeypatch.setattr(shares, "_now", lambda: now + timedelta(days=1, hours=23))
    assert client.get(f"/v1/shares/{a['id']}").status_code == 200
    monkeypatch.setattr(shares, "_now", lambda: now + timedelta(days=2, minutes=1))
    assert client.get(f"/v1/shares/{a['id']}").status_code == 410
    make(client)  # a new share sweeps the expired ones away
    kept = client.table.rows or shares.store().rows
    assert a["id"] not in kept and len(kept) == 1


@pytest.mark.parametrize("bad", [{"data": "short"}, {"data": "<script>" * 10}, {"data": "A" * (shares.MAX_CHARS + 1)}, {"days": 0},
                                 {"days": 31}, {"revoke_hash": "nothex"}])
def test_bad_requests_are_refused(client, bad):
    r = client.post("/v1/shares", json={**NEW, **bad})
    assert r.status_code == 422 and len(r.text) < 2000  # and never echo megabytes back


def test_strange_ids_never_reach_the_store(client):
    n = len(client.table.seen)
    for sid in ("short", "a" * 21 + "%20", "*" * 22, "eq." + "a" * 19):
        assert client.get(f"/v1/shares/{sid}").status_code == 422
    assert len(client.table.seen) == n


def test_a_store_that_fails_is_a_clear_503_with_no_details(monkeypatch, caplog):
    table = Table()
    s = shares.SupabaseStore("https://x.supabase.co", "sb_secret_abc", httpx.Client(transport=httpx.MockTransport(table)))
    monkeypatch.setattr(shares, "store", lambda: s)
    c = TestClient(m.create_app())
    a = make(c)
    caplog.set_level(logging.DEBUG, "cardiosense.api")
    for down in (500, 401, 521, httpx.ConnectTimeout("x")):
        table.down = down
        for r in (c.get(f"/v1/shares/{a['id']}"), c.post("/v1/shares", json=NEW)):
            assert r.status_code == 503 and "minute" in r.json()["error"] and "secret" not in r.text
    assert a["id"] not in caplog.text and DATA not in caplog.text


def test_off_without_a_store(monkeypatch):
    monkeypatch.setattr(shares, "store", lambda: None)
    c = TestClient(m.create_app())
    assert c.get("/v1/shares/status").json()["available"] is False
    assert c.post("/v1/shares", json=NEW).status_code == 503


def test_only_a_secret_key_is_used(monkeypatch):
    import cardiosense_ml.guide.providers as p

    def jwt(role):
        return "eyJhbGciOiJIUzI1NiJ9." + base64.urlsafe_b64encode(json.dumps({"role": role}).encode()).decode().rstrip("=") + ".sig"
    make_store = shares.store.__wrapped__
    monkeypatch.delenv("CARDIOSENSE_SHARES", raising=False)
    for key, url, on in ((jwt("service_role"), "https://x.supabase.co", True), ("sb_secret_1", "https://x.supabase.co", True),
                         (jwt("anon"), "https://x.supabase.co", False), ("sb_publishable_1", "https://x.supabase.co", False),
                         ("rubbish", "https://x.supabase.co", False), ("sb_secret_1", "http://x", False), (None, None, False)):
        monkeypatch.setattr(p, "get_key", lambda n, k=key, u=url: u if n == "SUPABASE_URL" else k)
        s = make_store()
        assert (s is not None) == on, key
        if on:
            assert ("Authorization" in s.headers) == key.startswith("eyJ")


def test_making_links_is_rate_limited_and_opening_them_is_not(monkeypatch):
    monkeypatch.setenv("CARDIOSENSE_SHARES_PER_MINUTE", "3")
    s = shares.MemoryStore()
    monkeypatch.setattr(shares, "store", lambda: s)
    c = TestClient(m.create_app())
    codes = [c.post("/v1/shares", json=NEW).status_code for _ in range(5)]
    assert codes == [201, 201, 201, 429, 429]
    sid = next(iter(s.rows))
    assert all(c.get(f"/v1/shares/{sid}").status_code == 200 for _ in range(10))
