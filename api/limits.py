"""Request limits for a public API: body size enforced while bytes arrive, and a per-client rate limit.

Both are plain ASGI middleware so they act before FastAPI parses (and spools) a multipart body.
"""
from __future__ import annotations

import json
import time
from collections import OrderedDict

from fastapi import HTTPException


def _reply(status: int, message: str, headers: list[tuple[bytes, bytes]] | None = None):
    body = json.dumps({"detail": message}).encode()
    start = {"type": "http.response.start", "status": status,
             "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                         *(headers or [])]}
    return start, {"type": "http.response.body", "body": body}


class BodyLimit:
    """Refuse request bodies over max_bytes with 413, counting bytes as they arrive (a missing or false
    Content-Length cannot get past it)."""

    def __init__(self, app, max_bytes: int):
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        message = f"The upload is larger than {self.max_bytes // 1_000_000} MB."
        declared = dict(scope.get("headers") or []).get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > self.max_bytes:
            for m in _reply(413, message):
                await send(m)
            return
        seen, exceeded = 0, False

        async def limited_receive():
            nonlocal seen, exceeded
            m = await receive()
            if m["type"] == "http.request":
                seen += len(m.get("body", b""))
                if seen > self.max_bytes:
                    exceeded = True
                    raise HTTPException(413, message)
            return m

        replaced = False

        async def guarded_send(m):
            # FastAPI turns an error raised while parsing a form into a 400; whatever answer follows an exceeded
            # limit, the client gets the 413 that explains it
            nonlocal replaced
            if exceeded:
                if m["type"] == "http.response.start" and not replaced:
                    replaced = True
                    for r in _reply(413, message):
                        await send(r)
                return
            await send(m)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except Exception:
            if not exceeded:
                raise
        if exceeded and not replaced:  # the app gave up without answering
            for r in _reply(413, message):
                await send(r)


class RateLimit:
    """Token bucket per client address for paths under `prefix` (POST only): `per_minute` requests a minute with
    bursts up to the same number. Remembers at most `max_clients` addresses (least recently seen forgotten first).
    Behind a proxy, set trust_forwarded so the client's address comes from X-Forwarded-For."""

    def __init__(self, app, per_minute: int, prefix: str = "/v1/ecg/", trust_forwarded: bool = False,
                 max_clients: int = 10_000, clock=time.monotonic):
        self.app, self.rate, self.prefix = app, per_minute / 60.0, prefix
        self.capacity, self.trust, self.max_clients, self.clock = float(per_minute), trust_forwarded, max_clients, clock
        self.buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def _client(self, scope) -> str:
        if self.trust:
            fwd = dict(scope.get("headers") or []).get(b"x-forwarded-for")
            if fwd:
                return fwd.decode("latin-1").split(",")[0].strip()
        client = scope.get("client")
        return client[0] if client else "unknown"

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or not scope["path"].startswith(self.prefix):
            return await self.app(scope, receive, send)
        key, now = self._client(scope), self.clock()
        tokens, last = self.buckets.pop(key, (self.capacity, now))
        tokens = min(self.capacity, tokens + (now - last) * self.rate)
        if tokens < 1:
            self.buckets[key] = (tokens, now)
            wait = max(1, int((1 - tokens) / self.rate + 0.999))
            for m in _reply(429, f"Too many requests; try again in {wait} s.", [(b"retry-after", str(wait).encode())]):
                await send(m)
            return
        self.buckets[key] = (tokens - 1, now)
        while len(self.buckets) > self.max_clients:
            self.buckets.popitem(last=False)
        await self.app(scope, receive, send)
