"""Signing in, which nothing on this site requires.

  GET /v1/account/status      whether sign-in is available here, and how it is checked
  GET /v1/account             who the token says you are (401 without a valid one)

Reading an ECG, the demos, the atlas, the guide, the map, the twin and every other endpoint work with no account and
no token, and `api/tests/test_accounts_api.py` asserts that for each of them: an account only ever adds the ability to
keep readings across devices, never permission to use the site. A person can go the whole way through a reading and
never see a sign-in prompt.

How it is checked, and why this way
-----------------------------------
Supabase issues the token; this API only verifies it, with the **public** key from the project's JWKS endpoint
(`/auth/v1/.well-known/jwks.json`, ES256). That is the point of the design: a server that can verify a token cannot
forge one, so a break-in here cannot mint a session for somebody else's account. The older arrangement in `app/`
(the live site) signs and verifies with one shared secret, which does not have that property.

Checked on every token, by PyJWT rather than by hand (alg confusion and a missing `kid` check are exactly the
mistakes a hand-written verifier makes):
  - the signature, against the JWKS key whose `kid` the header names;
  - `alg` must be ES256 - a token saying `none`, or HS256 signed with the public key as if it were a secret, is refused;
  - `exp` and `iat`, with 30 s of leeway for clock drift;
  - `aud` is "authenticated" and `iss` is this project's /auth/v1, so a token minted by another Supabase project is
    refused even though it is validly signed;
  - `sub` must be there: it is the only thing we keep, and we keep it only for as long as the request.

No password, no e-mail address and no name is stored by this API, and none is logged. Sign-in itself (the e-mail link
or Google) happens in the browser against Supabase; this API never sees a credential.
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from functools import lru_cache
from dataclasses import dataclass

from fastapi import APIRouter, HTTPException, Request

log = logging.getLogger("cardiosense.api")

ALGS = ["ES256"]          # the only algorithm this API will accept
AUDIENCE = "authenticated"
LEEWAY = 30               # seconds of clock drift allowed on exp/iat
JWKS_TTL = 600            # how long a fetched key set is reused before being fetched again
DEV_ISS = "http://localhost/auth/v1"   # deliberately not a Supabase issuer: see dev_key()
OFF = "Signing in is not set up on this server. Everything else works without it."
BAD = "That sign-in has expired or is not valid here. Nothing on the site needs one."


@dataclass(frozen=True)
class Person:
    """Who the token says this is. `id` is Supabase's user id; nothing else is kept."""

    id: str
    issued_at: int | None = None


class _Keys:
    """The project's public keys, fetched once and reused for JWKS_TTL."""

    def __init__(self) -> None:
        self.client = None
        self.at = 0.0
        self.lock = threading.Lock()

    def client_for(self, url: str):
        from jwt import PyJWKClient

        with self.lock:
            if self.client is None or time.time() - self.at > JWKS_TTL:
                self.client = PyJWKClient(f"{url}/auth/v1/.well-known/jwks.json", cache_keys=True, timeout=10)
                self.at = time.time()
            return self.client


_keys = _Keys()


def project_url() -> str | None:
    """The Supabase project this API accepts tokens from, or None when sign-in is not set up here."""
    if os.environ.get("CARDIOSENSE_ACCOUNTS") == "off":
        return None
    try:
        from cardiosense_ml.guide.providers import get_key

        url = get_key("SUPABASE_URL")
    except Exception:  # noqa: BLE001 - a server without the guide's settings simply has no accounts
        return None
    if not url or not url.startswith("https://"):
        return None
    return url.rstrip("/")


def mode() -> str:
    """"supabase" (the real thing), "dev" (a key this process made, for local work), or "off"."""
    chosen = os.environ.get("CARDIOSENSE_ACCOUNTS", "")
    if chosen == "dev":
        return "dev"
    if chosen == "off":
        return "off"
    return "supabase" if project_url() else "off"


@lru_cache(maxsize=1)
def dev_key():
    """A keypair this process makes at startup, for local work and browser tests without the real project.

    Three things keep it from becoming a way in on a real server: it exists only when CARDIOSENSE_ACCOUNTS=dev, it is
    generated fresh in memory so there is no private key in this repository for anyone to find, and it issues under
    DEV_ISS rather than a Supabase issuer - so a token it mints is refused by a real server, and a real Supabase token
    is refused here. /v1/account/status says "development" outright, so nobody can mistake one for the other.
    """
    from cryptography.hazmat.primitives.asymmetric import ec

    log.warning("CARDIOSENSE_ACCOUNTS=dev: sign-in accepts tokens this process signs. Never set this on a real server.")
    return ec.generate_private_key(ec.SECP256R1())


def verify_dev(token: str) -> Person:
    import jwt

    try:
        claims = jwt.decode(token, dev_key().public_key(), algorithms=ALGS, audience=AUDIENCE, issuer=DEV_ISS,
                            leeway=LEEWAY, options={"require": ["exp", "iat", "sub", "aud", "iss"]})
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"{type(e).__name__}: {e}"[:200]) from None
    if not isinstance(claims.get("sub"), str) or not claims["sub"]:
        raise ValueError("the token names nobody")
    return Person(id=claims["sub"], issued_at=claims.get("iat"))


def verify(token: str, url: str) -> Person:
    """The person a token names, or ValueError. Never raises anything else for a bad token."""
    import jwt

    try:
        key = _keys.client_for(url).get_signing_key_from_jwt(token).key
        claims = jwt.decode(token, key, algorithms=ALGS, audience=AUDIENCE,
                            issuer=f"{url}/auth/v1", leeway=LEEWAY,
                            options={"require": ["exp", "iat", "sub", "aud", "iss"]})
    except Exception as e:  # noqa: BLE001 - every failure is the same answer to the caller
        raise ValueError(f"{type(e).__name__}: {e}"[:200]) from None
    sub = claims.get("sub")
    if not isinstance(sub, str) or not sub:
        raise ValueError("the token names nobody")
    return Person(id=sub, issued_at=claims.get("iat"))


def who(request: Request) -> Person | None:
    """The signed-in person, or None when there is no token. A BAD token is an error; no token is not."""
    header = request.headers.get("authorization") or ""
    if not header.lower().startswith("bearer "):
        return None
    token = header[7:].strip()
    if not token:
        return None
    m = mode()
    if m == "off":
        raise HTTPException(503, OFF)
    try:
        return verify_dev(token) if m == "dev" else verify(token, project_url())
    except ValueError as e:
        log.info("sign-in refused: %s", e)       # the reason, never the token
        raise HTTPException(401, BAD) from None


def required(request: Request) -> Person:
    """For the few endpoints that keep something for a person. Everything else must not use this."""
    person = who(request)
    if person is None:
        raise HTTPException(401, "Sign in to keep readings across your devices. Reading an ECG needs no account.")
    return person


def create_router() -> APIRouter:
    router = APIRouter()

    @router.post("/v1/account/dev-token")
    def dev_token(body: dict | None = None):
        """Local work only: a token for the id you ask for. 404 unless CARDIOSENSE_ACCOUNTS=dev, so a real server has
        no such endpoint to find."""
        if mode() != "dev":
            raise HTTPException(404, "Not found.")
        import jwt

        who_for = (body or {}).get("id") or "00000000-0000-4000-8000-000000000001"
        if not isinstance(who_for, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", who_for):
            raise HTTPException(422, "id must be up to 64 letters, digits, dashes or underscores.")
        now = int(time.time())
        minutes = int((body or {}).get("minutes") or 60)
        claims = {"sub": who_for, "aud": AUDIENCE, "iss": DEV_ISS, "iat": now,
                  "exp": now + max(1, min(minutes, 24 * 60)) * 60, "role": "authenticated"}
        return {"token": jwt.encode(claims, dev_key(), algorithm="ES256"), "id": who_for,
                "expires_in_minutes": max(1, min(minutes, 24 * 60)),
                "warning": "a development token: this server signed it itself, and a real server refuses it"}

    @router.get("/v1/account/status")
    def status():
        how = mode()
        return {
            "sign_in_available": how != "off",
            "mode": "development" if how == "dev" else ("supabase" if how == "supabase" else "off"),
            "needed_for": ["keeping readings across devices"],
            "never_needed_for": ["reading an ECG", "the demos", "photos", "the guide", "the atlas", "the map",
                                 "the normal twin", "share links", "everything else"],
            "checked_with": ("a key this process made at startup, for local work only - a real server refuses these "
                             "tokens" if how == "dev" else
                             "the project's public ES256 key (JWKS); this server cannot sign a token, only check one"),
            "algorithms": ALGS,
            "stored_by_this_api": "nothing: no password, no e-mail address, no name. Sign-in happens in the browser "
                                  "against Supabase, and this API only ever sees the signed token.",
        }

    @router.get("/v1/account")
    def account(request: Request):
        person = required(request)
        return {"id": person.id, "signed_in": True,
                "note": "Your readings stay in your browser. Sync encrypts them before they leave it, with a key this "
                        "server never receives."}

    return router
