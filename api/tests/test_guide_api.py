"""The guide endpoints: shapes, every input a browser can send, and the no-model state. The model is a FakeProvider
injected through FastAPI's dependency overrides: these tests never call the internet."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.guide import guide_router
from api.main import app
from cardiosense_ml.guide.fake import faulty, scripted_provider
from cardiosense_ml.guide.providers import Router

READINGS = Path(__file__).resolve().parents[2] / "ml" / "cardiosense_ml" / "guide" / "eval" / "readings"
CRBBB = json.loads((READINGS / "ptbxl00172_crbbb.json").read_text())
client = TestClient(app)


@pytest.fixture(autouse=True)
def fake_model():
    app.dependency_overrides[guide_router] = lambda: Router([scripted_provider()])
    yield
    app.dependency_overrides.clear()


def _chat(**body):
    return client.post("/v1/guide/chat", json=body)


def test_chat_answer_shape():
    r = _chat(reading=CRBBB, messages=[{"role": "user", "content": "what is my QRS?"}])
    assert r.status_code == 200, r.text
    b = r.json()
    assert set(b) == {"kind", "answer", "citations", "follow_up", "chips", "language", "detected_language", "flags",
                      "provider"}
    assert b["kind"] == "answer" and "133 ms" in b["answer"] and b["language"] == "en"
    assert set(b["flags"]) == {"red_flag", "refused", "fallback_used", "follow_up", "off_topic", "injection",
                               "not_configured"}
    assert b["provider"] == {"provider": "fake", "model": "scripted"}
    cite = next(c for c in b["citations"] if c.get("field") == "measurements.qrs_ms")
    assert cite["kind"] == "reading" and cite["value"] == "133 ms" and f"[{cite['ref']}]" in b["answer"]


def test_chat_greets_with_no_messages_and_works_by_demo_id():
    r = _chat(reading_id="ptbxl00057_norm", messages=[])
    assert r.status_code == 200 and r.json()["kind"] == "greeting" and r.json()["chips"]
    r = _chat(reading_id="ptbxl00057_norm", messages=[{"role": "user", "content": "what does my reading show?"}])
    assert r.status_code == 200 and r.json()["kind"] == "answer"


def test_red_flag_hinglish_and_refusal_through_the_api():
    r = _chat(reading=CRBBB, messages=[{"role": "user", "content": "seene me bahut dard ho raha hai"}]).json()
    assert r["kind"] == "emergency" and r["flags"]["red_flag"] and "112" in r["answer"] and r["language"] == "hinglish"
    r = _chat(reading=CRBBB, messages=[{"role": "user", "content": "should I stop my medicine?"}]).json()
    assert r["kind"] == "refusal" and r["flags"]["refused"]


def test_follow_up_and_tapped_segment():
    r = _chat(reading=CRBBB, messages=[{"role": "user", "content": "is this serious?"}]).json()
    assert r["kind"] == "follow_up" and r["follow_up"]["kind"] == "symptoms" and len(r["follow_up"]["chips"]) == 3
    r = _chat(reading=CRBBB, messages=[{"role": "user", "content": "ye kya hai?"}],
              tapped={"lead": "V2", "t_ms": 1240, "wave": "T"}).json()
    assert r["kind"] == "answer" and "T wave in lead V2" in r["answer"]


def test_no_model_configured_is_a_clear_state():
    app.dependency_overrides[guide_router] = lambda: Router([])
    assert client.get("/v1/guide/status").json() == {"configured": False, "models": []}
    r = _chat(reading=CRBBB, messages=[{"role": "user", "content": "what is my QRS?"}]).json()
    assert r["flags"]["not_configured"] and "isn't set up yet" in r["answer"] and "133 ms" in r["answer"]


def test_status_lists_models_never_keys():
    s = client.get("/v1/guide/status").json()
    assert s == {"configured": True, "models": [{"provider": "fake", "model": "scripted"}]}


def test_bad_model_answers_never_reach_the_person():
    app.dependency_overrides[guide_router] = lambda: Router([faulty("invent_number")])
    r = _chat(reading=CRBBB, messages=[{"role": "user", "content": "what is my QRS?"}]).json()
    assert r["flags"]["fallback_used"] and "187" not in r["answer"] and "133 ms" in r["answer"]


@pytest.mark.parametrize("body,status", [
    ({"messages": []}, 422),                                                    # no reading
    ({"reading_id": "nope", "messages": []}, 404),
    ({"reading_id": "../etc", "messages": []}, 404),
    ({"reading": {"hello": 1}, "messages": []}, 422),                           # not a reading
    ({"reading": CRBBB, "messages": [{"role": "system", "content": "x"}]}, 422),
    ({"reading": CRBBB, "messages": [{"role": "user", "content": "x" * 2001}]}, 422),
    ({"reading": CRBBB, "messages": [{"role": "user", "content": "hi"}] * 31}, 422),
    ({"reading": CRBBB, "messages": [], "lens": "god"}, 422),
    ({"reading": CRBBB, "messages": [], "tapped": {"lead": "V2", "t_ms": -5, "wave": "T"}}, 422),
])
def test_chat_rejects_bad_requests_plainly(body, status):
    r = _chat(**body)
    assert r.status_code == status, r.text
    assert "error" in r.json()


def test_lens_and_language_switch():
    r = _chat(reading=CRBBB, messages=[{"role": "user", "content": "QT?"}], language="hinglish", lens="clinician").json()
    assert r["language"] == "hinglish" and r["kind"] == "answer"


def test_appointment_questions_endpoint():
    r = client.post("/v1/guide/appointment", json={"reading": CRBBB, "language": "en"})
    assert r.status_code == 200, r.text
    b = r.json()
    assert 3 <= len(b["questions"]) <= 5 and b["language"] == "en" and b["note"]
    assert all(q["text"].rstrip().endswith("?") or q["text"].rstrip().endswith("]?") or "?" in q["text"] for q in b["questions"])
    r = client.post("/v1/guide/appointment", json={"reading_id": "ptbxl00057_norm", "language": "hinglish"})
    assert r.status_code == 200 and r.json()["language"] == "hinglish"
    assert client.post("/v1/guide/appointment", json={"language": "en"}).status_code == 422


def test_guide_is_rate_limited_like_other_posts():
    from api.limits import RateLimit
    from fastapi import FastAPI

    from api.guide import create_router

    mini = FastAPI()
    mini.include_router(create_router(lambda name: CRBBB))
    mini.dependency_overrides[guide_router] = lambda: Router([scripted_provider()])
    limited = TestClient(RateLimit(mini, per_minute=2, prefixes=("/v1/guide/",)))
    body = {"reading_id": "x", "messages": []}
    codes = [limited.post("/v1/guide/chat", json=body).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    import api.main as main_module
    assert "/v1/guide/" in next(m.kwargs["prefixes"] for m in main_module.app.user_middleware if m.cls is RateLimit)
