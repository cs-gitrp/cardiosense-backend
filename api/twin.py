"""The normal twin in a reading ("twin") and its card (GET /v1/twin/model).

"What would normal look like": the person's median beat next to a real normal ECG of another person
(cardiosense_ml/twin). Added next to everything else: it never changes another field and never fails a reading; where it
does not apply it says why. It starts from the vector the map already made of the ECG, so it needs no model pass of its
own, and without the map's data there is no twin.
"""
from __future__ import annotations

import logging
import os
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException

log = logging.getLogger("cardiosense.api")
TWIN_DIR = Path(os.environ.get("CARDIOSENSE_TWIN_LIBRARY",
                               Path(__file__).resolve().parents[1] / "ml" / "registry" / "normal-twin-v1"))
_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _load(placer, folder: Path):
    from cardiosense_ml.twin.library import CARD_FILE, Library

    if not (folder / CARD_FILE).exists():
        return None
    try:
        return Library(folder, placer.ecg_id, placer.z_lay)
    except Exception:
        log.exception("normal twin library at %s could not be loaded: no twin", folder)
        return None


def library():
    """The library of normal ECGs, loaded once for the map this server has (one thread at a time); None without a map,
    or if this server has no library or its files are wrong."""
    from api.main import map_placer

    placer = map_placer()
    if placer is None:
        return None
    with _LOCK:
        return _load(placer, TWIN_DIR)


def finish(ecg, base: dict, diagnosis: dict, measured: list[dict], placed: dict | None, bundle: str) -> dict | None:
    """The "twin" field: a normal ECG close to this one, or a plain reason why there is none; None when this server has
    no library or something failed. placed: the map's answer for this ECG; bundle: the deep model (prefix) that made it."""
    from cardiosense_ml import criteria
    from cardiosense_ml.twin import serve

    try:
        lib = library()
        if lib is None or diagnosis.get("status") == "unavailable":
            return None
        if diagnosis.get("status") == "refused":
            return serve.unavailable("refused", "The recording could not be read reliably, so there is nothing fair to "
                                                "compare.")
        if ecg.source == "photo":
            return serve.unavailable("photo", "This comparison was only tested on recorded signals, not on lines traced "
                                              "from a photo or scan.")
        if ecg.age is not None and ecg.age < serve.MIN_AGE:
            return serve.unavailable("child", "The normal ECGs we compare with are from adults, and a younger heart has "
                                              "different normal values.")
        if not (diagnosis.get("model") or {}).get("name", "").startswith(bundle):
            return serve.unavailable("needs_full_12_leads", "The comparison needs all 12 leads recorded for at least 10 "
                                                            "seconds, and this recording has less.")
        if placed is None:
            return None
        from api.main import map_placer

        placer = map_placer()
        z = placed["_vector"].astype(np.float32) * placer.scale + placer.offset
        sig, fs = criteria.measurement_signal(ecg)  # the signal inspect() measured
        return serve.twin_block(lib, z, sig, fs, base["measurements"], base["quality"], diagnosis, measured, ecg.sex,
                                ecg.age)
    except Exception:
        log.exception("normal twin failed")
        return None


router = APIRouter()


@router.get("/v1/twin/model")
def twin_model():
    """The library's card: how it was chosen, its calibration, its fold-10 results (failures included), the licence."""
    lib = library()
    if lib is None:
        raise HTTPException(503, "The comparison with a normal ECG is not available on this server.")
    return lib.card
