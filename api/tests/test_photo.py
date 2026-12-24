"""POST /v1/ecg/image: the digitiser faked with recorded or synthetic outputs (unit tests), the NaN path to the
lead-presence-aware model, refusals, OCR and overlay failures that must not fail the reading, and one slow test with
the real digitiser (runs only when CARDIOSENSE_DIGITISER is configured; mark: slow)."""
from __future__ import annotations

import io
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import api.main as main
from cardiosense_ml.io.ecg import LEADS
from cardiosense_ml.io.readers import read_ecg
from cardiosense_ml.vision import ocr, photo
from cardiosense_ml.vision.render import render_printout

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / "ml" / "registry"
DATA = Path(__file__).with_name("data")
BENCH_SIGNALS = Path(os.environ.get("CARDIOSENSE_BENCH_SIGNALS",
                                    "E:/chandan/.tools/kaggle/digit/out-ahus-d0b/digit/signals"))
client = TestClient(main.app)


def _real(p: Path) -> bool:
    return p.exists() and not p.read_bytes()[:40].startswith(b"version https://git-lfs")


HAVE_BUNDLES = all(_real(REG / n / "bundle.json") for n in ("ptbxl71-light-v1", "ptbxl71-partial-v1"))


@lru_cache(maxsize=1)
def _registry():
    from cardiosense_ml.diagnose import Registry

    # the served order for anything that is not a full 10 s 12-lead file: light first, then the partial model
    return Registry([REG / "ptbxl71-light-v1", REG / "ptbxl71-partial-v1"])


def _demo(name="ptbxl00057_norm"):
    h = ROOT / "ml" / "samples" / f"{name}.hea"
    return read_ecg({h.name: h.read_bytes(), h.with_suffix(".dat").name: h.with_suffix(".dat").read_bytes()})


HEADER = ["Name: Test Person", "Age: 47 Yrs   Sex: Female", "Date: 12/11/2026  10:41", "Vent. rate 64 BPM",
          "PR interval 160 ms", "QRS duration 90 ms", "QT/QTc 400/412 ms", "P-R-T axes 50 40 45"]
STATEMENTS = ["Sinus rhythm", "Possible Left atrial enlargement", "Borderline ECG", "Unconfirmed report"]


def _page(ecg=None, header=HEADER, statements=STATEMENTS, fmt="PNG") -> tuple[bytes, object]:
    e = ecg or _demo()
    im = render_printout(e.signal, e.fs, header=header, statements=statements)
    b = io.BytesIO()
    im.save(b, fmt)
    return b.getvalue(), im


def _tiny_png() -> bytes:
    """A thumbnail: a real PNG, under the 300-pixel short side the reader needs."""
    from PIL import Image

    b = io.BytesIO()
    Image.new("RGB", (200, 140), (255, 255, 255)).save(b, "PNG")
    return b.getvalue()


class Fake:
    """A digitiser that returns a prepared output (the runner's format) and records what it was asked."""
    name = "fake"

    def __init__(self, out):
        self.out, self.calls = out, []

    def __call__(self, rgb, layout_hint=None):
        self.calls.append((rgb.shape, layout_hint))
        return self.out(layout_hint) if callable(self.out) else self.out


@pytest.fixture
def served(monkeypatch):
    if not HAVE_BUNDLES:
        pytest.skip("light + partial bundles not checked out (git LFS)")
    monkeypatch.setattr(main, "diagnoser", _registry)
    yield
    main._DIGITISER.clear()


def _post(data: bytes, name="printout.png", layout=None):
    return client.post("/v1/ecg/image", files={"file": (name, data)}, data={"layout": layout} if layout else {})


def test_photo_reading_end_to_end_with_synthetic_output(served):
    e = _demo()
    data, im = _page(e)
    fake = Fake(photo.synthetic_output(e.signal, e.fs, width=im.width, height=im.height))
    main.set_digitiser(fake)
    r = _post(data)
    assert r.status_code == 200, r.text
    j = r.json()
    assert fake.calls and fake.calls[0][1] is None
    # the NaN path: a 3x4 printout reaches the lead-presence-aware model directly (about 69% of the grid is NaN)
    d = j["diagnosis"]
    assert d["model"]["name"].startswith("ptbxl71-partial") and d["leads"]["scenario"] == "print3x4"
    assert d["status"] in ("ok", "caution") and d["statements"]
    assert j["summary"]["source"] == "photo" and len(j["display"]["signal"]) == 5000
    ii = [row[1] for row in j["display"]["signal"]]
    v1 = [row[LEADS.index("V1")] for row in j["display"]["signal"]]
    assert all(v is not None for v in ii) and abs(sum(v is None for v in v1) - 3750) <= 5
    img = j["image"]
    assert (img["width"], img["height"]) == im.size and img["layout"] == "3x4" and img["kind"] == "png"
    assert set(img["leads"]) == set(LEADS) and all(img["leads"][l]["boxes"] for l in LEADS)
    assert img["quality"]["leads"]["V1"] == {"recovered": 1.0, "confidence": 0.8, "level": "full"}
    assert "not a doubt about the reading" in img["quality"]["what"]
    assert img["digitiser"]["licence"] == "CC BY-SA 4.0"
    assert set(j["timings"]) == {"digitiser_s", "text_s", "reading_s", "total_s"}
    p = j["printout"]
    if p["available"]:  # the OCR engine is installed
        assert p["header"]["date"]["iso"] == "2026-11-12" and p["header"]["age_years"] == 47
        assert j["summary"]["notes"] and any("read from the printout" in n for n in j["summary"]["notes"])
        st = {s["matched"]: s for s in p["statements"]}
        assert {"SINUS_RHYTHM", "LAE", "BORDERLINE_ECG", "UNCONFIRMED"} <= set(st)
        assert st["SINUS_RHYTHM"]["our_call"]["code"] == "SR" and st["BORDERLINE_ECG"]["our_call"] is None
        assert st["LAE"]["machine_unsure"] == "possible"
        mvp = {row["field"]: row for row in p["measured_vs_printed"]}
        assert {"heart_rate_bpm", "pr_ms", "qrs_ms", "qt_ms", "qtc_ms", "qrs_axis_deg"} <= set(mvp)
        assert mvp["heart_rate_bpm"]["printed"] == 64
        assert p["general_overrule"]["rate"] == pytest.approx(0.313)
        assert "Test Person" not in r.text


@pytest.mark.skipif(not (DATA / "photo_recorded_1avb.npz").exists(), reason="recorded output missing")
def test_recorded_real_digitiser_output_through_the_endpoint(served):
    """Recorded output of the real tool (resample 1000) for our rendered 1AVB printout."""
    e = _demo("ptbxl00218_1avb")
    data, _ = _page(e, header=["Age: 61 Yrs   Sex: Male", "Date: 05-03-24  09:15"],
                    statements=["Sinus rhythm with 1st degree A-V block", "Borderline ECG"])
    main.set_digitiser(Fake(photo.load_output(DATA / "photo_recorded_1avb.npz")))
    r = _post(data)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["diagnosis"]["model"]["name"].startswith("ptbxl71-partial")
    assert j["image"]["layout_detail"]["tool_layout"] == "3x4+1R"
    assert j["image"]["quality"]["leads"]["V4"]["level"] == "little"  # half of V4 was not traced in that run
    if j["printout"]["available"]:
        st = j["printout"]["statements"][0]
        assert [p["matched"] for p in st["parts"]] == ["SINUS_RHYTHM", "FIRST_DEGREE_AVB"]
        assert st["parts"][1]["our_call"]["code"] == "1AVB"
        assert j["printout"]["header"]["date"]["iso"] == "2024-03-05"


def _bench_signal(key="D0_010806_02"):
    for f in sorted(BENCH_SIGNALS.glob("*.npz")) if BENCH_SIGNALS.exists() else []:
        z = np.load(f)
        if key in z.files:
            return z[key]
    return None


def test_benchmark_recorded_signal_reaches_partial_model(served):
    """A signal the digitiser produced in the benchmark (Kaggle, resample 3000, D0_010806 clean render): its NaN
    pattern is the real one. Skipped where the benchmark outputs are not on disk (they are not in the repo)."""
    sig = _bench_signal()
    if sig is None:
        pytest.skip("benchmark signals not on this machine")
    data, im = _page(header=None, statements=None)
    out = photo.synthetic_output(np.nan_to_num(sig), 500.0, width=im.width, height=im.height)
    # keep the benchmark's own NaN where it recovered nothing
    canon = out["canonical_uv"].copy()
    k = np.clip(np.round(np.linspace(0, len(sig) - 1, canon.shape[1])).astype(int), 0, len(sig) - 1)
    canon[np.isnan(sig[k].T)] = np.nan
    out["canonical_uv"] = canon
    main.set_digitiser(Fake(out))
    r = _post(data)
    assert r.status_code == 200, r.text
    d = r.json()["diagnosis"]
    assert d["model"]["name"].startswith("ptbxl71-partial") and d["statements"]


def test_refusals(served):
    e = _demo()
    data, im = _page(e, header=None, statements=None)
    base = photo.synthetic_output(e.signal, e.fs, width=im.width, height=im.height)
    main.set_digitiser(Fake({**base, "rows_px": np.full((0, 10), np.nan), "n_detected": 0}))
    r = _post(data)
    assert r.status_code == 422 and r.json()["code"] == "not_ecg" and "doesn't look like an ECG" in r.json()["error"]
    assert r.json()["ecg_found"] is False

    fake = Fake(lambda hint: base if hint else {**base, "n_detected": 1, "layout_cost": float("inf")})
    main.set_digitiser(fake)
    r = _post(data)
    assert r.status_code == 422 and r.json()["code"] == "layout_unknown"
    assert r.json()["layouts"] == ["3x4", "6x2", "12x1"]
    # no lead labels were read, so the person is not told their picture holds an ECG (ml/results/photo_refusal.json)
    assert r.json()["ecg_found"] is False and "ECG traces" not in r.json()["error"]
    assert "If it is a printout, pick its layout." in r.json()["error"]
    r = _post(data, layout="3x4")  # the person picks the layout: read
    assert r.status_code == 200 and fake.calls[-1][1] == "3x4"
    assert r.json()["image"]["layout_detail"]["picked_by_person"] == "3x4"

    main.set_digitiser(Fake(lambda hint: base if hint else {**base, "n_detected": 11,
                                                            "layout_cost": float("inf")}))
    r = _post(data)   # labels read off the page: saying so is honest, and the wording stays as it was
    assert r.json()["ecg_found"] is True and "We found ECG traces" in r.json()["error"]

    main.set_digitiser(Fake({**base, "canonical_uv": np.full_like(base["canonical_uv"], np.nan)}))
    r = _post(data)
    assert r.status_code == 422 and r.json()["code"] == "unreadable" and "leads" in r.json()
    # the two fields are independent: this page's lead labels were read, it is the traces that did not come out
    assert r.json()["reason"] == "too_little_traced" and r.json()["ecg_found"] is True
    tiny = _post(_tiny_png(), "tiny.png")   # a thumbnail: never examined for labels, so no ecg_found at all
    assert tiny.status_code == 422 and tiny.json()["code"] == "unreadable"
    assert tiny.json()["reason"] == "too_small" and "ecg_found" not in tiny.json()

    assert _post(b"hello, not an image", "notes.txt").status_code == 415
    assert _post(b"", "empty.png").status_code == 422
    r = _post(data, layout="5x5")
    assert r.status_code == 422 and "3x4" in r.json()["error"]


def test_digitiser_unavailable(monkeypatch):
    main._DIGITISER.clear()
    monkeypatch.setenv("CARDIOSENSE_DIGITISER", "off")
    data, _ = _page(header=None, statements=None)
    r = _post(data)
    assert r.status_code == 503 and r.json()["code"] == "digitiser_unavailable"
    s = client.get("/v1/image/status").json()
    assert s["photo_reading"] is False and "CC BY-SA 4.0" in s["licences"]["digitiser"]
    main._DIGITISER.clear()


def test_digitiser_failure_is_a_clear_error(served):
    def broken(rgb, layout_hint=None):
        raise photo.PhotoError("digitiser_failed", "The digitiser could not read this image.", detail="boom")

    main.set_digitiser(broken)
    data, _ = _page(header=None, statements=None)
    r = _post(data)
    assert r.status_code == 422 and r.json()["code"] == "digitiser_failed" and "detail" not in r.json()


def test_ocr_and_overlay_failures_do_not_fail_the_reading(served, monkeypatch):
    e = _demo()
    data, im = _page(e)
    main.set_digitiser(Fake(photo.synthetic_output(e.signal, e.fs, width=im.width, height=im.height)))

    def boom(*a, **k):
        raise RuntimeError("broken")

    monkeypatch.setattr(ocr, "read_printout", boom)
    monkeypatch.setattr(photo, "overlay_and_quality", boom)
    r = _post(data)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["printout"]["available"] is False and j["printout"]["statements"] == []
    assert all(v["boxes"] == [] for v in j["image"]["leads"].values())
    assert j["diagnosis"]["statements"]


def test_too_large(served):
    big = b"\x89PNG\r\n\x1a\n" + b"\x00" * (main.IMAGE_MAX_BYTES + 10)
    r = _post(big)
    assert r.status_code == 413


def test_pdf_upload(served):
    pytest.importorskip("pypdfium2")
    e = _demo()
    _, im = _page(e)
    b = io.BytesIO()
    im.save(b, "PDF", resolution=200)
    def call(rgb, layout_hint=None):  # the rendered PDF page, whatever size it was rendered at
        return photo.synthetic_output(e.signal, e.fs, width=rgb.shape[1], height=rgb.shape[0])

    main.set_digitiser(call)
    r = _post(b.getvalue(), "printout.pdf")
    assert r.status_code == 200, r.text
    assert r.json()["image"]["kind"] == "pdf"


@pytest.mark.slow
def test_real_digitiser_on_rendered_printout(served):
    """The real tool, as configured by CARDIOSENSE_DIGITISER (+ _DIR, _PYTHON, _RESAMPLE). Slow (10 s to minutes,
    up to 2 GB of memory at resample 1000); skipped unless configured. Run: pytest -m slow api/tests/test_photo.py"""
    if os.environ.get("CARDIOSENSE_DIGITISER", "off") == "off":
        pytest.skip("CARDIOSENSE_DIGITISER not configured")
    main._DIGITISER.clear()
    e = _demo("ptbxl00218_1avb")
    data, _ = _page(e, header=["Age: 61 Yrs   Sex: Male", "Date: 05-03-24  09:15"],
                    statements=["Sinus rhythm with 1st degree A-V block", "Borderline ECG"])
    r = _post(data)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["image"]["layout"] == "3x4" and j["diagnosis"]["leads"]["scenario"] in ("print3x4", "other")
    assert sum(q["level"] != "not_found" for q in j["image"]["quality"]["leads"].values()) >= 10
