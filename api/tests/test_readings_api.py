"""Readings kept across devices: that one person can never reach another's, and that the server cannot read any.

Tokens are real ES256 tokens minted here, as in test_accounts_api.py, so the scoping is exercised through the actual
verifier rather than a stubbed identity.
"""
from __future__ import annotations

import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi.testclient import TestClient

from api import accounts, main, readings

URL = "https://project.supabase.co"
ISS = f"{URL}/auth/v1"
ALICE = "aaaaaaaa-0000-0000-0000-000000000001"
BOB = "bbbbbbbb-0000-0000-0000-000000000002"


@pytest.fixture(scope="module")
def key():
    return ec.generate_private_key(ec.SECP256R1())


def bearer(key, person: str) -> dict:
    now = int(time.time())
    return {"Authorization": "Bearer " + jwt.encode(
        {"sub": person, "aud": "authenticated", "iss": ISS, "iat": now, "exp": now + 3600}, key, algorithm="ES256")}


@pytest.fixture
def served(monkeypatch, key):
    class _Key:
        def __init__(self, k):
            self.key = k

    class _Client:
        def get_signing_key_from_jwt(self, token):
            return _Key(key.public_key())

    monkeypatch.setenv("CARDIOSENSE_SHARES", "memory")
    monkeypatch.setattr(accounts, "project_url", lambda: URL)
    monkeypatch.setattr(accounts._keys, "client_for", lambda url: _Client())
    readings.store.cache_clear()
    try:
        with TestClient(main.app) as c:
            yield c
    finally:
        readings.store.cache_clear()


BLOB = "A" * 120
OTHER = "B" * 120


# ------------------------------------------------------------------- one person can never reach another's

def test_a_reading_is_invisible_to_everyone_but_its_owner(served, key):
    assert served.put("/v1/readings/alices-own", json={"data": BLOB}, headers=bearer(key, ALICE)).status_code == 204

    # Bob, properly signed in, tries every verb against Alice's reading
    assert served.get("/v1/readings/alices-own", headers=bearer(key, BOB)).status_code == 404
    assert served.delete("/v1/readings/alices-own", headers=bearer(key, BOB)).status_code == 404
    assert served.get("/v1/readings", headers=bearer(key, BOB)).json()["readings"] == []

    # and Alice's is untouched by Bob's attempts
    got = served.get("/v1/readings/alices-own", headers=bearer(key, ALICE))
    assert got.status_code == 200 and got.json()["data"] == BLOB


def test_one_person_cannot_overwrite_another_s_reading(served, key):
    served.put("/v1/readings/same-name-here", json={"data": BLOB}, headers=bearer(key, ALICE))
    served.put("/v1/readings/same-name-here", json={"data": OTHER}, headers=bearer(key, BOB))
    assert served.get("/v1/readings/same-name-here", headers=bearer(key, ALICE)).json()["data"] == BLOB
    assert served.get("/v1/readings/same-name-here", headers=bearer(key, BOB)).json()["data"] == OTHER


def test_the_store_is_keyed_by_the_token_not_by_anything_the_caller_sends(served, key):
    """A caller who puts a user id in the body or the query must not be able to write as somebody else."""
    served.put("/v1/readings/sneaky-one", json={"data": BLOB, "user_id": BOB}, headers=bearer(key, ALICE))
    served.put("/v1/readings/sneaky-two?user_id=" + BOB, json={"data": BLOB}, headers=bearer(key, ALICE))
    assert served.get("/v1/readings", headers=bearer(key, BOB)).json()["readings"] == []
    assert len(served.get("/v1/readings", headers=bearer(key, ALICE)).json()["readings"]) == 2


# ------------------------------------------------------------------------------ nothing here without an account

@pytest.mark.parametrize("call", ["get_index", "get_one", "put", "delete"])
def test_every_verb_needs_an_account(served, call):
    f = {"get_index": lambda: served.get("/v1/readings"),
         "get_one": lambda: served.get("/v1/readings/anything-here"),
         "put": lambda: served.put("/v1/readings/anything-here", json={"data": BLOB}),
         "delete": lambda: served.delete("/v1/readings/anything-here")}[call]
    assert f().status_code == 401


def test_a_bad_token_cannot_reach_readings(served):
    h = {"Authorization": "Bearer not.a.real.token"}
    assert served.get("/v1/readings", headers=h).status_code == 401
    assert served.put("/v1/readings/anything-here", json={"data": BLOB}, headers=h).status_code == 401


def test_reading_an_ecg_still_needs_no_account(served):
    assert served.get("/v1/samples").status_code == 200


# ------------------------------------------------------------------------------------- what the server can see

def test_the_list_never_carries_the_contents(served, key):
    served.put("/v1/readings/kept-one", json={"data": BLOB}, headers=bearer(key, ALICE))
    body = served.get("/v1/readings", headers=bearer(key, ALICE)).json()
    assert body["readings"][0]["id"] == "kept-one" and body["readings"][0]["bytes"] == len(BLOB)
    assert "data" not in body["readings"][0]
    assert BLOB not in str(body)


def test_what_arrives_is_opaque_and_must_look_it(served, key):
    """The browser encrypts before sending. Anything that is not base64url is a sign something unencrypted is being
    posted, so it is refused rather than stored."""
    for bad in ['{"ecg": [1,2,3]}', "has spaces in it", "a" * 39, "contains/slash+plus="]:
        r = served.put("/v1/readings/shape-check", json={"data": bad}, headers=bearer(key, ALICE))
        assert r.status_code == 422, bad


def test_a_reading_too_large_is_refused(served, key):
    r = served.put("/v1/readings/too-big-here", json={"data": "A" * (readings.MAX_CHARS + 1)},
                   headers=bearer(key, ALICE))
    assert r.status_code == 422


# ----------------------------------------------------------------------------------- keeping, replacing, removing

def test_putting_the_same_name_replaces_rather_than_piling_up(served, key):
    served.put("/v1/readings/one-reading", json={"data": BLOB}, headers=bearer(key, ALICE))
    served.put("/v1/readings/one-reading", json={"data": OTHER}, headers=bearer(key, ALICE))
    body = served.get("/v1/readings", headers=bearer(key, ALICE)).json()
    assert len(body["readings"]) == 1
    assert served.get("/v1/readings/one-reading", headers=bearer(key, ALICE)).json()["data"] == OTHER


def test_removing_means_gone(served, key):
    served.put("/v1/readings/goes-away", json={"data": BLOB}, headers=bearer(key, ALICE))
    assert served.delete("/v1/readings/goes-away", headers=bearer(key, ALICE)).status_code == 200
    assert served.get("/v1/readings/goes-away", headers=bearer(key, ALICE)).status_code == 404
    assert served.delete("/v1/readings/goes-away", headers=bearer(key, ALICE)).status_code == 404


def test_a_person_is_told_when_they_have_kept_enough(served, key):
    for i in range(readings.MAX_PER_PERSON):
        assert served.put(f"/v1/readings/kept-{i:04d}", json={"data": BLOB},
                          headers=bearer(key, ALICE)).status_code == 204
    r = served.put("/v1/readings/one-too-many", json={"data": BLOB}, headers=bearer(key, ALICE))
    assert r.status_code == 409 and "Remove one" in r.json()["error"]
    # but replacing one they already have still works
    assert served.put("/v1/readings/kept-0000", json={"data": OTHER},
                      headers=bearer(key, ALICE)).status_code == 204


def test_one_person_filling_up_does_not_block_another(served, key):
    for i in range(readings.MAX_PER_PERSON):
        served.put(f"/v1/readings/kept-{i:04d}", json={"data": BLOB}, headers=bearer(key, ALICE))
    assert served.put("/v1/readings/bobs-first", json={"data": BLOB},
                      headers=bearer(key, BOB)).status_code == 204


@pytest.mark.parametrize("rid", ["short", "has space", "slash/here", "dots..", "x" * 65, ""])
def test_a_name_that_is_not_a_name_is_refused(served, key, rid):
    """404 or 422 for a bad name; 405 for the empty one, which addresses the collection, where PUT has no meaning."""
    assert served.put(f"/v1/readings/{rid}", json={"data": BLOB},
                      headers=bearer(key, ALICE)).status_code in (404, 405, 422)


# ------------------------------------------------------------------------------------- sync switched off

def test_with_no_store_a_person_is_told_their_reading_is_still_here(monkeypatch, key):
    class _Key:
        def __init__(self, k):
            self.key = k

    class _Client:
        def get_signing_key_from_jwt(self, token):
            return _Key(key.public_key())

    monkeypatch.setattr(accounts, "project_url", lambda: URL)
    monkeypatch.setattr(accounts._keys, "client_for", lambda url: _Client())
    monkeypatch.setattr(readings, "store", lambda: None)
    with TestClient(main.app) as c:
        assert c.get("/v1/readings/status").json()["available"] is False
        r = c.get("/v1/readings", headers=bearer(key, ALICE))
        assert r.status_code == 503 and "still work in your browser" in r.json()["error"]


def test_the_sql_matches_what_this_module_expects():
    """db/cs_readings.sql is run by hand, so nothing catches a mismatch at runtime: check the names and the guards."""
    from pathlib import Path

    sql = (Path(__file__).resolve().parents[2] / "db" / "cs_readings.sql").read_text(encoding="utf-8")
    assert "create table if not exists public.cs_readings" in sql
    assert "primary key (user_id, id)" in sql                    # the scoping this module relies on
    assert "enable row level security" in sql
    assert "auth.uid() = user_id" in sql                         # the second layer, for a browser talking direct
    assert "on delete cascade" in sql                            # deleting the account deletes the readings
    assert f"length(data) <= {readings.MAX_CHARS}" in sql
