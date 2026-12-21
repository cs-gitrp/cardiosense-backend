"""The council of readers in a reading ("council") and its card (GET /v1/council/model).

Three readers per finding: the deep model's call, the classical reader's (cardiosense_ml/classical, trees on our own
measurements) and the textbook rules'. Added next to everything else: it never changes another field and never fails a
reading; where it does not apply it says why. The classical reader works in its own thread while the deep model reads, so
it adds almost nothing to the waiting time.
"""
from __future__ import annotations

import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, HTTPException

log = logging.getLogger("cardiosense.api")
CLASSICAL_DIR = Path(os.environ.get("CARDIOSENSE_CLASSICAL_MODEL",
                                    Path(__file__).resolve().parents[1] / "ml" / "registry" / "classical-ptbxl-v1"))
_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="council")
_LOCK = threading.Lock()
WAIT_SECONDS = 20  # it needs a few hundredths of a second; far beyond that something is wrong and it is left out


@lru_cache(maxsize=1)
def _load():
    from cardiosense_ml.classical.reader import ClassicalReader

    try:
        return ClassicalReader(CLASSICAL_DIR)
    except Exception:
        log.exception("classical reader at %s could not be loaded: no council", CLASSICAL_DIR)
        return None


def classical_reader():
    """The classical reader, loaded once (one thread at a time); None if this server has none or its files are wrong."""
    with _LOCK:
        return _load()


def start(ecg, base: dict, applies: bool):
    """Start the classical reader on an ECG the combined bundle reads. None where the council does not apply."""
    return _POOL.submit(_read, ecg, base["measurements"], base["quality"]) if applies else None


def _read(ecg, measurements: dict, quality: dict):
    r = classical_reader()
    return None if r is None else (r, r(ecg, measurements, quality))


def finish(started, diagnosis: dict, criteria: dict, bundle: str) -> dict:
    """The "council" field. bundle: the name (prefix) of the deep model it was measured with."""
    from cardiosense_ml.classical import council

    try:
        if diagnosis.get("status") == "unavailable":
            return council.unavailable("No model is loaded on this server.")
        if diagnosis.get("status") == "refused":
            return council.unavailable("The deep model gave no reading of this ECG.")
        if started is None or not (diagnosis.get("model") or {}).get("name", "").startswith(bundle):
            return council.unavailable("The readers are compared only on full 12-lead recordings of at least 10 seconds, "
                                       "where their agreement was measured.")
        done = started.result(timeout=WAIT_SECONDS)
        if done is None:
            return council.unavailable("The classical reader is not available on this server.")
        return council.read(*done, criteria, diagnosis)
    except Exception:
        log.exception("council failed")
        return council.unavailable("The council could not be computed for this recording.")


def card() -> dict | None:
    """The classical reader's card and what the readers' agreement was worth on PTB-XL fold 10."""
    r = classical_reader()
    if r is None:
        return None
    b = r.bundle
    return {**{k: b[k] for k in ("name", "version", "created", "not_shown", "rules", "test", "statements", "council")},
            "measurements": len(b["features"]), "note": council_note(),
            "method": "Gradient-boosted trees (LightGBM), one per finding, on measurements this server computes itself; Platt "
                      "scaling and class-conditional conformal calls on PTB-XL fold 9 with the deep model's error rates; "
                      "reasons are exact Shapley contributions. Trained on PTB-XL folds 1-8."}


def council_note() -> str:
    from cardiosense_ml.classical.council import NOTE

    return NOTE


def create_router(clean) -> APIRouter:
    r = APIRouter(prefix="/v1/council", tags=["council"])

    @r.get("/model")
    def council_model():
        c = card()
        if c is None:
            raise HTTPException(503, "The classical reader is not available on this server.")
        return clean(c)

    return r
