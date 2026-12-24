"""Signing in: the tokens this API refuses, and the promise that nothing on the site needs one.

Tokens are minted here with a throwaway ES256 key and the key client is pointed at it, so every check below is the
real verifier doing real cryptography - no mocking of the decision itself.
"""
from __future__ import annotations

import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi.testclient import TestClient

from api import accounts, main

URL = "https://project.supabase.co"
ISS = f"{URL}/auth/v1"


@pytest.fixture(scope="module")
def key():
    return ec.generate_private_key(ec.SECP256R1())


@pytest.fixture
def served(monkeypatch, key):
    """The API, accepting tokens signed by this test's key as if they were the project's."""
    class _Key:
        def __init__(self, k):
            self.key = k

    class _Client:
        def get_signing_key_from_jwt(self, token):
            return _Key(key.public_key())

    monkeypatch.setattr(accounts, "project_url", lambda: URL)
    monkeypatch.setattr(accounts._keys, "client_for", lambda url: _Client())
    with TestClient(main.app) as c:
        yield c


def token(key, **over) -> str:
    now = int(time.time())
    claims = {"sub": "11111111-2222-3333-4444-555555555555", "aud": "authenticated", "iss": ISS,
              "iat": now, "exp": now + 3600, "role": "authenticated", **over}
    return jwt.encode(claims, key, algorithm="ES256")


# -------------------------------------------------------------------- nothing on the site needs an account

OPEN_ENDPOINTS = ["/v1/samples", "/v1/model", "/v1/clinical/form", "/v1/map/meta", "/v1/twin/model",
                  "/v1/image/status", "/v1/guide/status", "/v1/account/status", "/v1/research", "/v1/clear",
                  "/v1/failures", "/v1/evidence/subgroups", "/v1/heart-age/model", "/v1/council/model"]


@pytest.mark.parametrize("path", OPEN_ENDPOINTS)
def test_every_endpoint_still_works_with_no_account(path):
    """The promise this whole file exists to guard: an account adds the ability to keep readings, never permission
    to use the site. If one of these ever answers 401, a demo has been broken."""
    with TestClient(main.app) as c:
        assert c.get(path).status_code != 401, f"{path} now demands an account"


def test_a_whole_reading_needs_no_account():
    with TestClient(main.app) as c:
        r = c.get("/v1/samples/ptbxl00057_norm/analyze")
        assert r.status_code == 200 and r.json()["measurements"]


def test_the_status_endpoint_says_what_an_account_is_not_needed_for():
    with TestClient(main.app) as c:
        body = c.get("/v1/account/status").json()
    assert "reading an ECG" in body["never_needed_for"]
    assert body["needed_for"] == ["keeping readings across devices"]
    assert "cannot sign a token" in body["checked_with"]


# ------------------------------------------------------------------------------- tokens that must be refused

def test_a_valid_token_names_the_person(served, key):
    r = served.get("/v1/account", headers={"Authorization": f"Bearer {token(key)}"})
    assert r.status_code == 200
    assert r.json()["id"] == "11111111-2222-3333-4444-555555555555"


def test_an_unsigned_token_is_refused(served, key):
    """alg "none": the oldest trick there is."""
    bad = jwt.encode({"sub": "someone-else", "aud": "authenticated", "iss": ISS,
                      "iat": int(time.time()), "exp": int(time.time()) + 3600}, None, algorithm="none")
    assert served.get("/v1/account", headers={"Authorization": f"Bearer {bad}"}).status_code == 401


def test_the_public_key_cannot_be_used_as_a_shared_secret(served, key):
    """Algorithm confusion: sign with HS256 using the PUBLIC key's bytes as the secret. A verifier that trusts the
    header's alg accepts this and hands the attacker any account it likes. Ours must not."""
    import base64
    import hashlib
    import hmac
    import json

    from cryptography.hazmat.primitives import serialization

    pub = key.public_key().public_bytes(serialization.Encoding.PEM,
                                        serialization.PublicFormat.SubjectPublicKeyInfo)
    now = int(time.time())

    # PyJWT refuses to MINT this (it guards against using an asymmetric key as an HMAC secret), so the attacker's
    # token is assembled by hand here - otherwise the test would pass without ever reaching our verifier.
    def b64(raw: bytes) -> bytes:
        return base64.urlsafe_b64encode(raw).rstrip(b"=")

    head = b64(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    body = b64(json.dumps({"sub": "someone-else", "aud": "authenticated", "iss": ISS,
                           "iat": now, "exp": now + 3600}).encode())
    sig = b64(hmac.new(pub, head + b"." + body, hashlib.sha256).digest())
    bad = (head + b"." + body + b"." + sig).decode()

    assert served.get("/v1/account", headers={"Authorization": f"Bearer {bad}"}).status_code == 401


def test_a_token_signed_by_another_key_is_refused(served):
    other = ec.generate_private_key(ec.SECP256R1())
    assert served.get("/v1/account", headers={"Authorization": f"Bearer {token(other)}"}).status_code == 401


def test_a_token_from_another_supabase_project_is_refused(served, key):
    """Validly signed by this key, but minted for a different project: the issuer must match."""
    bad = token(key, iss="https://someone-elses.supabase.co/auth/v1")
    assert served.get("/v1/account", headers={"Authorization": f"Bearer {bad}"}).status_code == 401


def test_a_token_for_another_audience_is_refused(served, key):
    assert served.get("/v1/account", headers={"Authorization": f"Bearer {token(key, aud='anon')}"}).status_code == 401


def test_an_expired_token_is_refused(served, key):
    now = int(time.time())
    assert served.get("/v1/account",
                      headers={"Authorization": f"Bearer {token(key, iat=now - 7200, exp=now - 3600)}"}
                      ).status_code == 401


def test_a_token_that_names_nobody_is_refused(served, key):
    now = int(time.time())
    bad = jwt.encode({"aud": "authenticated", "iss": ISS, "iat": now, "exp": now + 3600}, key, algorithm="ES256")
    assert served.get("/v1/account", headers={"Authorization": f"Bearer {bad}"}).status_code == 401


def test_a_token_with_no_expiry_is_refused(served, key):
    """A token that never expires is a password that cannot be changed."""
    bad = jwt.encode({"sub": "x", "aud": "authenticated", "iss": ISS, "iat": int(time.time())}, key,
                     algorithm="ES256")
    assert served.get("/v1/account", headers={"Authorization": f"Bearer {bad}"}).status_code == 401


@pytest.mark.parametrize("header", ["", "Bearer", "Bearer ", "Basic abc", "bearer", "Token abc"])
def test_a_header_that_is_not_a_bearer_token_is_treated_as_no_account(header):
    """Not an error: somebody without an account is the normal case, not a failure."""
    with TestClient(main.app) as c:
        assert c.get("/v1/samples", headers={"Authorization": header} if header else {}).status_code == 200


def test_a_bad_token_never_reaches_the_log(served, key, caplog):
    import logging

    caplog.set_level(logging.INFO, logger="cardiosense.api")
    secret = token(key, iss="https://someone-elses.supabase.co/auth/v1")
    served.get("/v1/account", headers={"Authorization": f"Bearer {secret}"})
    assert any("sign-in refused" in r.getMessage() for r in caplog.records), "the refusal should be logged"
    for r in caplog.records:
        assert secret not in r.getMessage()


def test_the_refusal_tells_a_person_the_site_still_works(served, key):
    r = served.get("/v1/account", headers={"Authorization": "Bearer rubbish"})
    assert r.status_code == 401 and "needs one" in r.json()["error"]


# ------------------------------------------------------------------------------------ sign-in switched off

def test_with_accounts_off_a_token_is_not_silently_ignored(monkeypatch):
    """Quietly treating a signed-in person as anonymous would lose their readings without saying so."""
    monkeypatch.setattr(accounts, "project_url", lambda: None)
    with TestClient(main.app) as c:
        assert c.get("/v1/account/status").json()["sign_in_available"] is False
        r = c.get("/v1/account", headers={"Authorization": "Bearer whatever"})
        assert r.status_code == 503 and "not set up" in r.json()["error"]
        assert c.get("/v1/samples").status_code == 200      # and the site still works


# ------------------------------------------------------------ the development signer, and its blast radius

@pytest.fixture
def dev(monkeypatch):
    monkeypatch.setenv("CARDIOSENSE_ACCOUNTS", "dev")
    accounts.dev_key.cache_clear()
    try:
        with TestClient(main.app) as c:
            yield c
    finally:
        accounts.dev_key.cache_clear()


def test_a_development_server_can_mint_its_own_token(dev):
    """So the browser can be tested locally without the real project."""
    t = dev.post("/v1/account/dev-token", json={"id": "alice"}).json()
    r = dev.get("/v1/account", headers={"Authorization": "Bearer " + t["token"]})
    assert r.status_code == 200 and r.json()["id"] == "alice"


def test_a_development_server_says_so_in_plain_words(dev):
    body = dev.get("/v1/account/status").json()
    assert body["mode"] == "development"
    assert "local work only" in body["checked_with"] and "real server refuses" in body["checked_with"]


def test_the_minting_endpoint_does_not_exist_on_a_normal_server(monkeypatch):
    """Not 403 but 404: there is nothing there to find."""
    monkeypatch.delenv("CARDIOSENSE_ACCOUNTS", raising=False)
    monkeypatch.setattr(accounts, "project_url", lambda: URL)
    with TestClient(main.app) as c:
        assert c.post("/v1/account/dev-token", json={"id": "alice"}).status_code == 404


def test_a_development_token_is_refused_by_a_normal_server(monkeypatch, key):
    """The blast radius: even if a dev token leaked, its issuer is not a Supabase one, so a real server says no."""
    now = int(time.time())
    dev_token = jwt.encode({"sub": "alice", "aud": "authenticated", "iss": accounts.DEV_ISS,
                            "iat": now, "exp": now + 3600}, key, algorithm="ES256")

    class _Key:
        def __init__(self, k):
            self.key = k

    class _Client:
        def get_signing_key_from_jwt(self, token):
            return _Key(key.public_key())

    monkeypatch.delenv("CARDIOSENSE_ACCOUNTS", raising=False)
    monkeypatch.setattr(accounts, "project_url", lambda: URL)
    monkeypatch.setattr(accounts._keys, "client_for", lambda url: _Client())
    with TestClient(main.app) as c:
        assert c.get("/v1/account", headers={"Authorization": f"Bearer {dev_token}"}).status_code == 401


def test_a_real_project_token_is_refused_by_a_development_server(dev, key):
    """And the other way, so the two can never be confused for one another."""
    assert dev.get("/v1/account", headers=dict(Authorization=f"Bearer {token(key)}")).status_code == 401


def test_the_development_token_expires(dev):
    t = dev.post("/v1/account/dev-token", json={"id": "alice", "minutes": 100000}).json()
    assert t["expires_in_minutes"] == 24 * 60      # a day at most, even if more is asked for


@pytest.mark.parametrize("bad", ["has space", "x" * 65, "slash/here", "with.dot"])
def test_the_development_token_checks_the_id_it_is_asked_for(dev, bad):
    assert dev.post("/v1/account/dev-token", json={"id": bad}).status_code == 422


def test_asking_for_no_id_gives_a_default_one(dev):
    """So a browser test can get a token with an empty body."""
    for body in ({}, {"id": ""}, None):
        r = dev.post("/v1/account/dev-token", json=body)
        assert r.status_code == 200 and r.json()["id"]
