"""Request limits: body size counted as it arrives, and the per-client rate limit."""
from __future__ import annotations

import pytest
from fastapi import FastAPI, File, UploadFile
from fastapi.testclient import TestClient

from api import main
from api.limits import BodyLimit, RateLimit


def _app(**rate):
    app = FastAPI()

    @app.post("/v1/ecg/echo")
    async def echo(files: list[UploadFile] = File(...)):
        return {"bytes": sum([len(await f.read()) for f in files])}

    @app.get("/v1/ecg/get")
    def get():
        return {"ok": True}

    app.add_middleware(BodyLimit, max_bytes=10_000)
    if rate:
        app.add_middleware(RateLimit, **rate)
    return app


def test_body_limit_with_and_without_content_length():
    c = TestClient(_app())
    assert c.post("/v1/ecg/echo", files=[("files", ("a.bin", b"x" * 5_000))]).json() == {"bytes": 5_000}
    r = c.post("/v1/ecg/echo", files=[("files", ("a.bin", b"x" * 20_000))])
    assert r.status_code == 413 and "larger than" in r.json()["error"]
    boundary = "b0undary"
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"a.bin\"\r\n"
            f"Content-Type: application/octet-stream\r\n\r\n").encode() + b"x" * 50_000 + f"\r\n--{boundary}--\r\n".encode()

    def chunks():  # no Content-Length: sent chunked
        for i in range(0, len(body), 4096):
            yield body[i : i + 4096]

    r = c.post("/v1/ecg/echo", content=chunks(), headers={"content-type": f"multipart/form-data; boundary={boundary}"})
    assert r.status_code == 413, (r.status_code, r.text)


def test_rate_limit_per_client_and_refill():
    t = [0.0]
    app = _app(per_minute=3, clock=lambda: t[0], trusted_hops=1)
    c = TestClient(app)
    files = [("files", ("a.bin", b"x"))]
    ok = [c.post("/v1/ecg/echo", files=files, headers={"x-forwarded-for": "1.1.1.1"}).status_code for _ in range(3)]
    assert ok == [200, 200, 200]
    r = c.post("/v1/ecg/echo", files=files, headers={"x-forwarded-for": "1.1.1.1"})
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1
    assert c.post("/v1/ecg/echo", files=files, headers={"x-forwarded-for": "2.2.2.2"}).status_code == 200
    assert c.get("/v1/ecg/get").status_code == 200  # only POSTs are limited
    t[0] += 20.0  # one token back after 20 s at 3 per minute
    assert c.post("/v1/ecg/echo", files=files, headers={"x-forwarded-for": "1.1.1.1"}).status_code == 200
    assert c.post("/v1/ecg/echo", files=files, headers={"x-forwarded-for": "1.1.1.1"}).status_code == 429


def test_spoofed_forwarded_entries_do_not_buy_fresh_buckets():
    app = _app(per_minute=2, clock=lambda: 0.0, trusted_hops=1)
    c = TestClient(app)
    files = [("files", ("a.bin", b"x"))]
    codes = [c.post("/v1/ecg/echo", files=files, headers={"x-forwarded-for": f"6.6.6.{i}, 203.0.113.9"}).status_code
             for i in range(5)]
    assert codes == [200, 200, 429, 429, 429]  # the proxy-appended (rightmost) address is the client


def test_zero_rate_is_a_configuration_error():
    with pytest.raises(ValueError, match="positive"):
        TestClient(_app(per_minute=0)).get("/v1/ecg/get")


def test_forwarded_header_ignored_unless_trusted():
    app = _app(per_minute=1, clock=lambda: 0.0)
    c = TestClient(app)
    files = [("files", ("a.bin", b"x"))]
    assert c.post("/v1/ecg/echo", files=files, headers={"x-forwarded-for": "1.1.1.1"}).status_code == 200
    # a spoofed header does not buy a fresh bucket when the proxy is not trusted
    assert c.post("/v1/ecg/echo", files=files, headers={"x-forwarded-for": "9.9.9.9"}).status_code == 429


def test_client_memory_is_bounded():
    app = _app(per_minute=5, clock=lambda: 0.0, trusted_hops=1, max_clients=3)
    c = TestClient(app)
    for i in range(10):
        c.post("/v1/ecg/echo", files=[("files", ("a.bin", b"x"))], headers={"x-forwarded-for": f"10.0.0.{i}"})
    rl = app.middleware_stack  # built on first request
    while not isinstance(rl, RateLimit):
        rl = rl.app
    assert len(rl.buckets) == 3


def test_real_api_answers_limits_with_cors_headers():
    from api.main import app

    c = TestClient(app)
    big = b"x" * (27 * 1024 * 1024)
    r = c.post("/v1/ecg/inspect", files=[("files", ("a.csv", big))], headers={"origin": "http://localhost:3000"})
    assert r.status_code == 413 and r.headers.get("access-control-allow-origin") == "http://localhost:3000"


# ---------------------------------------------------- a browser's preflight (found missing in a real browser, 24 Dec)

@pytest.mark.parametrize("method", ["GET", "POST", "PUT", "DELETE"])
def test_cors_preflight_allows_every_method_the_api_offers(monkeypatch, method):
    """A TestClient never sends a preflight, so unit tests cannot see this: with PUT and DELETE missing from
    allow_methods, /v1/readings was unusable from a page even though every test passed."""
    monkeypatch.setenv("CARDIOSENSE_ORIGINS", "http://localhost:3000")
    with TestClient(main.create_app()) as c:
        r = c.options("/v1/readings/some-reading", headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": method,
            "Access-Control-Request-Headers": "authorization,content-type"})
    assert r.status_code == 200, f"{method} preflight refused: {r.text}"
    allowed = r.headers.get("access-control-allow-methods", "")
    assert method in allowed, f"{method} missing from {allowed!r}"


def test_cors_preflight_refuses_an_origin_we_do_not_serve(monkeypatch):
    monkeypatch.setenv("CARDIOSENSE_ORIGINS", "http://localhost:3000")
    with TestClient(main.create_app()) as c:
        r = c.options("/v1/readings/some-reading", headers={
            "Origin": "https://somewhere-else.example",
            "Access-Control-Request-Method": "PUT"})
    assert "access-control-allow-origin" not in {k.lower() for k in r.headers}
