""""Was this clear?": two counts per page, an allowlist that cannot become a free-text store, and nothing about a person.

The checks that matter here are the ones about what is NOT kept: no row per answer, no timestamp, no identifier, and a
page that the site does not have is refused rather than stored.
"""
from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from api import clear, main


def _client(monkeypatch, per_minute: int = 1000) -> TestClient:
    """A fresh app, so each test gets its own rate-limit bucket: the real limit is 10 a minute, which these tests
    would trip on their own long before a person would."""
    monkeypatch.setenv("CARDIOSENSE_CLEAR_PER_MINUTE", str(per_minute))
    return TestClient(main.create_app())


@pytest.fixture
def mem(monkeypatch):
    monkeypatch.setenv("CARDIOSENSE_SHARES", "memory")
    clear.store.cache_clear()
    try:
        with _client(monkeypatch) as c:
            yield c
    finally:
        clear.store.cache_clear()


# ------------------------------------------------------------------------------------------- which pages exist

def test_the_allowlist_is_the_site_s_own_pages():
    from cardiosense_ml.guide import library

    ps = clear.pages()
    assert "/learn/afib" in ps and "/guide" in ps and "/evidence" in ps
    for code in library.findings():
        assert f"/learn/{library.slug_of(code)}" in ps, code
    assert len(ps) >= len(library.findings())


def test_the_atlas_slug_is_the_website_s_own_rule():
    """A second copy of the rule here could drift from the routes and silently drop a page's answers, so the module
    uses library.slug_of, which mirrors src/lib/cardiosense/findings/slug.ts."""
    from cardiosense_ml.guide import library

    for code, want in (("PRC(S)", "prc-s"), ("LAO/LAE", "lao-lae"), ("RAO/RAE", "rao-rae"), ("ISC_", "isc"),
                       ("NST_", "nst"), ("2AVB", "2avb"), ("AFIB", "afib"), ("A_B", "ab")):
        assert library.slug_of(code) == want, code


def test_a_page_the_site_does_not_have_is_refused(mem):
    for page in ("/learn/nope", "/", "/learn/afib/extra", "/admin"):
        if page in clear.pages():
            continue
        assert mem.post("/v1/clear", json={"page": page, "clear": True}).status_code == 422, page


def test_free_text_never_reaches_the_store(mem):
    """The point of the allowlist: this can never become a place to write arbitrary strings."""
    for page in ("not a path", "/learn/<script>", "/" + "x" * 200, "../etc/passwd", "", None, 7, {"a": 1}):
        r = mem.post("/v1/clear", json={"page": page, "clear": True})
        assert r.status_code == 422, page
    assert mem.get("/v1/clear").json()["pages"] == {}


# ------------------------------------------------------------------------------------------------- the counting

def test_yes_and_no_are_counted_separately(mem):
    for _ in range(3):
        assert mem.post("/v1/clear", json={"page": "/learn/afib", "clear": True}).status_code == 204
    assert mem.post("/v1/clear", json={"page": "/learn/afib", "clear": False}).status_code == 204
    got = mem.get("/v1/clear?page=/learn/afib").json()
    assert got["yes"] == 3 and got["no"] == 1 and got["page"] == "/learn/afib"


def test_a_page_nobody_has_answered_reads_as_zero_not_as_missing(mem):
    got = mem.get("/v1/clear?page=/learn/lvh").json()
    assert got["yes"] == 0 and got["no"] == 0


def test_the_list_holds_only_pages_with_an_answer(mem):
    mem.post("/v1/clear", json={"page": "/learn/afib", "clear": True})
    body = mem.get("/v1/clear").json()
    assert body["pages"] == {"/learn/afib": {"yes": 1, "no": 0}}
    assert body["known_pages"] == len(clear.pages())


def test_asking_about_an_unknown_page_is_refused_not_answered_with_zero(mem):
    assert mem.get("/v1/clear?page=/learn/nope").status_code == 422


def test_the_answer_carries_its_own_caveat(mem):
    """Nothing identifies anyone, so nothing stops a second answer. Whatever page shows the number must be able to say
    so from the number's own payload."""
    for url in ("/v1/clear", "/v1/clear?page=/learn/afib"):
        body = mem.get(url).json()
        assert body["counts_are"] == "rough"
        assert "not a guarantee" in body["caveat"] and "twice" in body["caveat"]


def test_nothing_about_a_person_is_kept(mem):
    """A posted answer leaves two integers and no trace of who, when or from where."""
    mem.post("/v1/clear", json={"page": "/learn/afib", "clear": True},
             headers={"User-Agent": "a-very-identifying-agent", "X-Forwarded-For": "203.0.113.9"})
    kept = json.dumps(clear.store().counts)
    assert kept == '{"/learn/afib": [1, 0]}'
    for trace in ("203.0.113.9", "a-very-identifying-agent", "2026-12"):
        assert trace not in kept


def test_a_post_answers_with_nothing(mem):
    r = mem.post("/v1/clear", json={"page": "/learn/afib", "clear": True})
    assert r.status_code == 204 and not r.content
    assert "set-cookie" not in {k.lower() for k in r.headers}


def test_clear_must_be_said_and_must_be_a_yes_or_a_no(mem):
    assert mem.post("/v1/clear", json={"page": "/learn/afib"}).status_code == 422
    assert mem.post("/v1/clear", json={"page": "/learn/afib", "clear": "maybe"}).status_code == 422


# ----------------------------------------------------------------------------------------- without a store at all

def test_counting_off_says_so_rather_than_pretending_to_count(monkeypatch):
    monkeypatch.delenv("CARDIOSENSE_SHARES", raising=False)
    monkeypatch.setattr(clear, "store", lambda: None)
    with _client(monkeypatch) as c:
        for r in (c.post("/v1/clear", json={"page": "/learn/afib", "clear": True}), c.get("/v1/clear")):
            assert r.status_code == 503
            assert "not switched on" in r.json()["error"]


# --------------------------------------------------------------------------- the Supabase side, against a stand-in

def _supabase(calls, rows=None, fail=False):
    def handle(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url), json.loads(request.content) if request.content else None))
        if fail:
            return httpx.Response(500)
        if "rpc/cs_clear_add" in str(request.url):
            return httpx.Response(204)
        if "cs_clear_meta" in str(request.url):
            return httpx.Response(200, json=[{"since": "2026-12-23"}])
        return httpx.Response(200, json=rows or [])
    return clear.SupabaseStore("https://x.supabase.co", "sb_secret_abc",
                               httpx.Client(transport=httpx.MockTransport(handle)))


def test_the_database_does_the_adding_in_one_round_trip():
    """The row is never read back and never written whole: two answers racing cannot lose one."""
    calls = []
    _supabase(calls).add("/learn/afib", True)
    assert len(calls) == 1
    method, url, body = calls[0]
    assert method == "POST" and url.endswith("/rest/v1/rpc/cs_clear_add")
    assert body == {"p_page": "/learn/afib", "p_clear": True}


def test_reading_asks_only_for_the_counts():
    calls = []
    got, since = _supabase(calls, rows=[{"page": "/learn/afib", "yes": 4, "no": 1},
                                        {"page": "/learn/lvh", "yes": 0, "no": 0}]).all()
    assert got == {"/learn/afib": {"yes": 4, "no": 1}}       # a row at zero is not a page anyone answered
    assert since == "2026-12-23"
    assert any("select=page%2Cyes%2Cno" in url or "select=page,yes,no" in url for _, url, _ in calls)


def test_a_store_that_is_not_answering_says_try_again(monkeypatch):
    calls = []
    monkeypatch.setattr(clear, "store", lambda: _supabase(calls, fail=True))
    with _client(monkeypatch) as c:
        r = c.post("/v1/clear", json={"page": "/learn/afib", "clear": True})
        assert r.status_code == 503 and "Try again" in r.json()["error"]


def test_the_sql_matches_what_the_module_calls():
    """db/cs_clear.sql is run by hand in Supabase, so nothing here can catch a mismatch at runtime: check the names."""
    from pathlib import Path

    sql = (Path(__file__).resolve().parents[2] / "db" / "cs_clear.sql").read_text(encoding="utf-8")
    assert "create table if not exists public.cs_clear" in sql
    assert "cs_clear_add(p_page text, p_clear boolean)" in sql
    assert "cs_clear_meta" in sql
    assert "enable row level security" in sql and "revoke all on public.cs_clear from anon" in sql
    assert "on conflict (page) do update" in sql      # two answers at once must not lose one
    assert "timestamptz" not in sql.split("cs_clear_meta")[0]   # no time is kept against an answer


def test_the_counter_has_its_own_rate_limit(monkeypatch):
    """Its own bucket, so hammering it cannot use up the allowance for reading an ECG."""
    monkeypatch.setenv("CARDIOSENSE_SHARES", "memory")
    clear.store.cache_clear()
    try:
        with _client(monkeypatch, per_minute=3) as c:
            codes = [c.post("/v1/clear", json={"page": "/learn/afib", "clear": True}).status_code for _ in range(6)]
        assert codes[:3] == [204, 204, 204] and 429 in codes
        assert clear.store().counts["/learn/afib"] == [3, 0]   # the refused ones were not counted
    finally:
        clear.store.cache_clear()
