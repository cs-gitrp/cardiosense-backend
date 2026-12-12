"""Request limits for a public API: body size enforced while bytes arrive, and a per-client rate limit.

Both are plain ASGI middleware so they act before FastAPI parses (and spools) a multipart body.
"""
from __future__ import annotations

import json
import math
import time
from collections import OrderedDict

from fastapi import HTTPException


def _reply(status: int, message: str, headers: list[tuple[bytes, bytes]] | None = None):
    body = json.dumps({"error": message}).encode()
    start = {"type": "http.response.start", "status": status,
             "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                         *(headers or [])]}
    return start, {"type": "http.response.body", "body": body}


class BodyLimit:
    """Refuse request bodies over max_bytes with 413, counting bytes as they arrive (a missing or false
    Content-Length cannot get past it)."""

    def __init__(self, app, max_bytes: int, message: str | None = None):
        self.app, self.max_bytes = app, max_bytes
        self.message = message or f"The upload is larger than {max_bytes // 1_000_000} MB."

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        message = self.message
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
    """Token bucket per client address for POSTs to paths starting with one of `prefixes`: `per_minute` requests a
    minute with bursts up to the same number. Remembers at most `max_clients` addresses (least recently seen
    forgotten first). Buckets live in this process: with several workers the limit applies per worker.

    Behind proxies, set trusted_hops to how many proxies append to X-Forwarded-For; the client address is the entry
    that many places from the right (the leftmost entries are whatever the client sent, so never trust them)."""

    def __init__(self, app, per_minute: int, prefixes: tuple[str, ...] = ("/v1/ecg/",), trusted_hops: int = 0,
                 max_clients: int = 10_000, clock=time.monotonic):
        if per_minute <= 0:
            raise ValueError("per_minute must be positive")
        self.app, self.rate, self.prefixes = app, per_minute / 60.0, tuple(prefixes)
        self.capacity, self.hops, self.max_clients, self.clock = float(per_minute), trusted_hops, max_clients, clock
        self.buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def _client(self, scope) -> str:
        if self.hops:
            fwd = dict(scope.get("headers") or []).get(b"x-forwarded-for")
            if fwd:
                parts = [p.strip() for p in fwd.decode("latin-1").split(",") if p.strip()]
                if len(parts) >= self.hops:
                    return parts[-self.hops]
        client = scope.get("client")
        return client[0] if client else "unknown"

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or not scope["path"].startswith(self.prefixes):
            return await self.app(scope, receive, send)
        key, now = self._client(scope), self.clock()
        tokens, last = self.buckets.pop(key, (self.capacity, now))
        tokens = min(self.capacity, tokens + (now - last) * self.rate)
        if tokens < 1:
            self.buckets[key] = (tokens, now)
            wait = max(1, math.ceil((1 - tokens) / self.rate))
            for m in _reply(429, f"Too many requests; try again in {wait} s.", [(b"retry-after", str(wait).encode())]):
                await send(m)
            return
        self.buckets[key] = (tokens - 1, now)
        while len(self.buckets) > self.max_clients:
            self.buckets.popitem(last=False)
        await self.app(scope, receive, send)
