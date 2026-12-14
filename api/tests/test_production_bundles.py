"""The production bundles (git LFS, large): load, route and read real demo ECGs. Skips when not checked out."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / "ml" / "registry"
NAMES = ["ptbxl71-combined-v1", "ptbxl71-light-v1", "ptbxl71-partial-v1"]


def _real(path: Path) -> bool:
    return path.exists() and not path.read_bytes()[:40].startswith(b"version https://git-lfs")


pytestmark = pytest.mark.skipif(not all(_real(REG / n / "bundle.json") for n in NAMES)
                                or not _real(REG / "ptbxl71-combined-v1" / "ecgfounder.onnx"),
                                reason="production bundles not checked out (git LFS)")


def _demo(name):
    from cardiosense_ml.io.readers import read_ecg

    h = ROOT / "ml" / "samples" / f"{name}.hea"
    return read_ecg({h.name: h.read_bytes(), h.with_suffix(".dat").name: h.with_suffix(".dat").read_bytes()})


@pytest.fixture(scope="module")
def reg():
    from cardiosense_ml.diagnose import Registry

    return Registry([REG / n for n in NAMES])


def test_combined_reads_rhythm_and_conduction(reg):
    af = reg(_demo("ptbxl08215_afib"))
    assert af["model"]["name"] == "ptbxl71-combined" and af["statements"][0]["code"] == "AFIB"
    rbbb = {s["code"]: s for s in reg(_demo("ptbxl00172_crbbb"))["statements"]}
    assert rbbb["CRBBB"]["call"] == "likely" and rbbb["CRBBB"]["probability"] > 0.8
    norm = reg(_demo("ptbxl00057_norm"))
    assert norm["statements"][0]["code"] in ("NORM", "SR")


def test_routing_by_what_each_bundle_can_read(reg):
    e = _demo("ptbxl00057_norm")
    assert reg(replace(e, signal=e.signal[:3000]))["model"]["name"] == "ptbxl71-light"  # 6 s
    limb = replace(e, signal=np.where(np.arange(12) < 6, e.signal, np.nan).astype(np.float32))
    r = reg(limb)
    assert r["model"]["name"] == "ptbxl71-partial" and r["leads"]["scenario"] == "limb6"
    assert r["leads"]["test_macro_auc"] == pytest.approx(0.881, abs=0.01)
