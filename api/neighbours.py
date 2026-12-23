"""Opening one map neighbour beside your own beat: GET /v1/neighbours/{ecg_id} and its card (GET /v1/neighbours/model).

A reading's "map" block names the 15 recordings nearest to it in what the model sees. This serves one of them: its
average beat, its measurements, and what cardiologists wrote on it. Only recordings the map holds can be opened, so the
id must be one a reading has already named. Nothing here is compared, scored or marked: see
cardiosense_ml/evidence/neighbours.py for why a neighbour is not a twin.
"""
from __future__ import annotations

import logging
import os
import threading
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, HTTPException

log = logging.getLogger("cardiosense.api")
NEIGHBOURS_DIR = Path(os.environ.get("CARDIOSENSE_NEIGHBOURS",
                                    Path(__file__).resolve().parents[1] / "ml" / "registry" / "map-neighbours-v1"))
OFF = "Opening a neighbouring recording is not available on this server."
NOTE = ("This is a different person's recording, one of the ones the model's map puts nearest to yours. It was not "
        "matched to you and nothing here is compared: a difference between two people is not a finding.")
LABELS_NOTE = "What cardiologists wrote on this recording, from PTB-XL. It is not our model's reading of it."
_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _load(folder: Path):
    from cardiosense_ml.evidence.neighbours import CARD_FILE, Neighbours

    if not (folder / CARD_FILE).exists():
        return None
    try:
        return Neighbours(folder)
    except Exception:
        log.exception("the neighbours bundle at %s could not be loaded: neighbours cannot be opened", folder)
        return None


def bundle():
    """The neighbours bundle, loaded once (one thread at a time); None if this server has none or its files are wrong."""
    with _LOCK:
        return _load(NEIGHBOURS_DIR)


@lru_cache(maxsize=1)
def _labels(folder: Path):
    """ecg_id -> what cardiologists wrote, read straight from the map's files (no model needed). None without a map."""
    import json

    import numpy as np

    meta_file = folder / "meta.json"
    if not meta_file.exists():
        return None
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        ids = np.fromfile(folder / "ecg_id_i32.bin", np.int32)
        codes = [s["code"] for s in meta["statements"]]
        names = {s["code"]: s["name"] for s in meta["statements"]}
        sup = meta["superclasses"]
        bits = np.unpackbits(np.fromfile(folder / "labels_bits_u8.bin", np.uint8).reshape(len(ids), -1), axis=1,
                             bitorder="little")[:, :len(codes)].astype(bool)
        dom = np.fromfile(folder / "dominant_u8.bin", np.uint8)
        scl = np.fromfile(folder / "superclass_u8.bin", np.uint8)
        fold = np.fromfile(folder / "fold_u8.bin", np.uint8)
        row = {int(e): i for i, e in enumerate(ids)}
        return {"row": row, "codes": codes, "names": names, "superclasses": sup, "bits": bits, "dominant": dom,
                "superclass": scl, "fold": fold}
    except Exception:
        log.exception("the map's labels at %s could not be read", folder)
        return None


def labels_of(ecg_id: int) -> dict | None:
    """The cardiologists' statements on one map recording, or None when this server has no map data."""
    from api.main import EVIDENCE_DIR

    with _LOCK:
        m = _labels(EVIDENCE_DIR / "map")
    if m is None or int(ecg_id) not in m["row"]:
        return None
    i = m["row"][int(ecg_id)]
    d, s = int(m["dominant"][i]), int(m["superclass"][i])
    return {
        "fold": int(m["fold"][i]),
        "dominant": None if d == 255 else {"code": m["codes"][d], "name": m["names"][m["codes"][d]]},
        "superclass": None if s == 255 else m["superclasses"][s],
        "statements": [{"code": c, "name": m["names"][c]} for c, on in zip(m["codes"], m["bits"][i]) if on],
        "about": LABELS_NOTE,
    }


def create_router() -> APIRouter:
    router = APIRouter()

    @router.get("/v1/neighbours/model")
    def neighbours_model():
        """The bundle's card: where the beats come from, how many there are, and what is deliberately not done."""
        n = bundle()
        if n is None:
            raise HTTPException(503, OFF)
        return n.card

    @router.get("/v1/neighbours/{ecg_id}")
    def neighbour(ecg_id: int):
        """One map recording's average beat, measurements and cardiologists' labels."""
        n = bundle()
        if n is None:
            raise HTTPException(503, OFF)
        if ecg_id not in n:
            raise HTTPException(404, "No neighbouring recording with this number has an average beat we can show.")
        rec = n.record(ecg_id)
        return {"version": n.card["version"], **rec, "labels": labels_of(ecg_id), "note": NOTE,
                "source": n.card["source"], "licence": n.card["licence"]}

    return router
