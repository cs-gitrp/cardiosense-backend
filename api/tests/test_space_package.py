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
