"""CardioSense API (v2). Separate from the old `app/` (the live site keeps running it until the rebuild ships).

Endpoints so far:
  GET  /health
  GET  /v1/samples                 demo ECGs (PTB-XL fold 10) with their cardiologist labels
  GET  /v1/samples/{name}          a demo ECG, inspected
  POST /v1/ecg/inspect             upload an ECG (one or more files); returns the clean signal for the viewer, every
                                   assumption made while reading it, the quality check and the measurements

Nothing uploaded is stored or logged. Errors a person can fix come back as 422 with a plain message.
"""
from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from cardiosense_ml.io.ecg import LEADS, ECG, ECGInputError, resample
from cardiosense_ml.io.readers import MAX_UPLOAD_BYTES, read_ecg
from cardiosense_ml.measure import measure, quality

VERSION = "2.0.0-dev"
SAMPLES = Path(os.environ.get("CARDIOSENSE_SAMPLES", Path(__file__).resolve().parents[1] / "ml" / "samples"))
DISPLAY_MAX_FS = 500.0
DISPLAY_MAX_SECONDS = 60.0


def _clean(v):
    """JSON-safe: NaN/inf -> null, numpy -> python."""
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, (np.floating, float)):
        return None if not math.isfinite(float(v)) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    return v


def inspect(ecg: ECG) -> dict:
    """Everything the viewer and the report need from one ECG, without any model."""
    notes = list(ecg.notes)
    fs = min(ecg.fs, DISPLAY_MAX_FS)
    sig = resample(ecg, fs) if fs != ecg.fs else ecg.signal
    if ecg.fs > DISPLAY_MAX_FS:
        notes.append(f"Shown at {fs:g} Hz (recorded at {ecg.fs:g} Hz).")
    if len(sig) > DISPLAY_MAX_SECONDS * fs:
        sig = sig[: int(DISPLAY_MAX_SECONDS * fs)]
        notes.append(f"The viewer shows the first {DISPLAY_MAX_SECONDS:g} s.")
    meas_fs = 500.0 if ecg.fs >= 250 else ecg.fs
    meas_sig = resample(ecg, meas_fs) if meas_fs != ecg.fs else ecg.signal
    try:
        m = measure(meas_sig, int(meas_fs))
    except Exception:  # measurement must never take the whole response down
        m = {"ok": False, "reason": "measurements could not be computed for this recording"}
    q = quality(meas_sig, int(meas_fs))
    signal = [[None if not math.isfinite(float(x)) else round(float(x), 3) for x in row] for row in sig]
    return _clean({
        "summary": {**ecg.summary(), "notes": notes},
        "patient": {"age": ecg.age, "sex": ecg.sex},
        "quality": q,
        "measurements": m,
        "display": {"fs": fs, "units": "mV", "leads": list(LEADS), "signal": signal},
    })


@lru_cache(maxsize=32)
def _sample(name: str) -> dict:
    hea, dat = SAMPLES / f"{name}.hea", SAMPLES / f"{name}.dat"
    if not (hea.exists() and dat.exists()):
        raise KeyError(name)
    return inspect(read_ecg({hea.name: hea.read_bytes(), dat.name: dat.read_bytes()}))


def create_app() -> FastAPI:
    app = FastAPI(title="CardioSense API", version=VERSION,
                  description="Research demonstration, not a medical device, not for clinical use.")
    origins = [o for o in os.environ.get("CARDIOSENSE_ORIGINS", "http://localhost:3000").split(",") if o]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])
    app.add_middleware(GZipMiddleware, minimum_size=2048)  # signals compress about 4x

    @app.exception_handler(ECGInputError)
    async def _input_error(_: Request, exc: ECGInputError):
        return JSONResponse(status_code=422, content={"error": str(exc)})

    @app.get("/health")
    def health():
        return {"status": "ok", "version": VERSION}

    @app.get("/v1/samples")
    def samples():
        index = SAMPLES / "index.json"
        return json.loads(index.read_text()) if index.exists() else []

    @app.get("/v1/samples/{name}")
    def sample(name: str):
        if not name.replace("_", "").isalnum():
            raise HTTPException(404, "No such sample.")
        try:
            return _sample(name)
        except KeyError:
            raise HTTPException(404, "No such sample.") from None

    @app.post("/v1/ecg/inspect")
    async def inspect_upload(request: Request, files: list[UploadFile] = File(...),
                             fs: float | None = Form(None), units: str | None = Form(None)):
        declared = int(request.headers.get("content-length") or 0)
        if declared > MAX_UPLOAD_BYTES + 1_000_000:
            raise HTTPException(413, f"The upload is larger than {MAX_UPLOAD_BYTES // 1_000_000} MB.")
        data, total = {}, 0
        for f in files:
            body = await f.read(MAX_UPLOAD_BYTES + 1)
            total += len(body)
            if total > MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"The upload is larger than {MAX_UPLOAD_BYTES // 1_000_000} MB.")
            data[f.filename or "upload"] = body
        if fs is not None and not (0 < fs < 100000):
            raise HTTPException(422, "The sampling rate must be a positive number of hertz.")
        return inspect(read_ecg(data, fs=fs, units=units or None))

    return app


app = create_app()
