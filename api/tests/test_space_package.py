"""What the Space is sent must hold every results file the API reads: a missing one fails silently there (the endpoint
answers "not available") while every test here passes, because the repo has the files."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def test_the_space_gets_the_evidence_the_api_reads(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("assemble", REPO / "deploy" / "hf-space" / "assemble.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    monkeypatch.setattr(tool, "BUNDLES", [])  # the models are checked by the tool itself, and are 400 MB
    out = tmp_path / "space"
    tool.assemble(out)
    sent = out / "ml" / "results" / "evidence"
    for f in ("subgroups.json", "failures.json", "call_accuracy.json", "map/meta.json"):
        assert json.loads((sent / f).read_text(encoding="utf-8")), f
    here = {p.relative_to(REPO / "ml/results/evidence") for p in (REPO / "ml/results/evidence").rglob("*") if p.is_file()}
    assert here == {p.relative_to(sent) for p in sent.rglob("*") if p.is_file()}
    for f in ("card.json", "library.npz"):  # the normal twin's library (it searches in the map, sent above)
        assert (out / "ml/registry/normal-twin-v1" / f).read_bytes() == (REPO / "ml/registry/normal-twin-v1" / f).read_bytes()
    for f in ("card.json", "neighbours.npz"):  # the beats behind GET /v1/neighbours/{ecg_id}
        assert (out / "ml/registry/map-neighbours-v1" / f).read_bytes() == (REPO / "ml/registry/map-neighbours-v1" / f).read_bytes()


def test_the_space_gets_the_measured_cards_without_the_eval_answers(tmp_path, monkeypatch):
    """GET /v1/guide/model and /v1/image/model read these. A Space's files are public, so the guide's run travels as
    counts only: the questions it failed and the answers it gave stay here."""
    spec = importlib.util.spec_from_file_location("assemble", REPO / "deploy" / "hf-space" / "assemble.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    monkeypatch.setattr(tool, "BUNDLES", [])
    out = tmp_path / "space"
    tool.assemble(out)

    sent = out / "ml" / "results"
    bench = json.loads((sent / "digitisation" / "digitisation_bench.json").read_text(encoding="utf-8"))
    assert bench["by_tool_source_variant"] and bench["code_commit"]
    assert json.loads((sent / "photo_e2e_kaggle.json").read_text(encoding="utf-8"))["by_kind"]

    run = json.loads((sent / "guide_eval_live.json").read_text(encoding="utf-8"))
    here = json.loads((REPO / "ml/results/guide_eval_live.json").read_text(encoding="utf-8"))
    assert run["summary"] == here["summary"] and run["date"] == here["date"]
    assert "failures" not in run
    for f in (here.get("failures") or [])[:20]:
        assert f["question"] not in (sent / "guide_eval_live.json").read_text(encoding="utf-8")


def test_the_space_card_endpoints_work_against_what_was_sent(tmp_path, monkeypatch):
    """The real check: point the API at the Space's own results folder and ask for both cards."""
    from fastapi.testclient import TestClient

    from api import main, measured

    spec = importlib.util.spec_from_file_location("assemble", REPO / "deploy" / "hf-space" / "assemble.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    monkeypatch.setattr(tool, "BUNDLES", [])
    out = tmp_path / "space"
    tool.assemble(out)

    monkeypatch.setattr(measured, "RESULTS_DIR", out / "ml" / "results")
    measured._results.cache_clear()
    try:
        with TestClient(main.app) as c:
            guide, photo = c.get("/v1/guide/model"), c.get("/v1/image/model")
        assert guide.status_code == 200 and photo.status_code == 200
        assert guide.json()["checks"] and photo.json()["by_source"]
    finally:
        measured._results.cache_clear()
