"""CardioSense API (v2). Separate from the old `app/` (the live site keeps running it until the rebuild ships).

Endpoints so far:
  GET  /health
  GET  /v1/samples                 demo ECGs (PTB-XL fold 10) with their cardiologist labels
  GET  /v1/samples/{name}          a demo ECG, inspected
  GET  /v1/samples/{name}/analyze  a demo ECG, inspected and diagnosed (with the textbook criteria)
  GET  /v1/ecg/formats             the file formats an upload may have, and what each reader was checked on
  POST /v1/ecg/inspect             upload an ECG (one or more files); returns the clean signal for the viewer, every
                                   assumption made while reading it, the quality check and the measurements
  POST /v1/ecg/analyze             the same, plus the model's reading (or the reason it declines to give one)
  POST /v1/ecg/perturb             break it yourself: a demo ECG with chosen damage, read the normal way
  GET  /v1/model                   the served model: its statements, cut-offs and test-set numbers
  GET  /v1/clinical/form           Clinical Risk Lab: the fields, their accepted values, and which ones the model uses
  POST /v1/clinical/predict        a heart-disease risk estimate from clinical details (JSON object of fields)
  GET  /v1/clinical/model          its model card (how it was validated, what it cannot do)
  GET  /v1/evidence/subgroups      every finding's fold-10 numbers by sex and age band, with intervals and n
  GET  /v1/failures, /v1/failures/{code}   the failure gallery: misreads chosen by rule, with likely reasons
  GET  /v1/map/meta                the model's map: sizes, k, quantisation, familiarity calibration, asset files
                                   (every full 12-lead analysis also says where that ECG lands: "map")
  GET  /v1/twin/model              the normal twin's card: how its library was chosen, calibrated and tested (every
                                   analysis has "twin": a real normal ECG close to this one, or why there is none)
  GET  /v1/council/model           the council's card: the classical reader finding by finding, and what the three
                                   readers' agreement was worth (every full 12-lead analysis has their "council")
  GET  /v1/heart-age/model         heart age's card: data, conformal 90% range, test and external coverage, limits
                                   (every full 12-lead analysis also has "heart_age": a 90% range, or null)
  POST /v1/ecg/image               a photo, scan or PDF of a paper ECG: the digitised signal, where each lead sits on
                                   the image (boxes, traced lines, image quality per lead), the printed text (statements
                                   in plain words, header, printed vs measured), then the normal reading
  GET  /v1/shares/status, POST /v1/shares, GET /v1/shares/{id}, POST /v1/shares/{id}/revoke
                                   share links: a reading encrypted in the browser, expiring, stoppable
  GET  /v1/image/status            whether photo reading and text reading are available here, layouts, licences
  POST /v1/ecg/watch               watch exports (Apple Health export.zip or its CSVs, watch PDFs): every strip with its
                                   beats and their classes, rate, noise, the reason for the watch's label, the lead-I
                                   rhythm reading and a display signal; errors per file
                                   with two or more strips the answer also carries "trends": the diary across them -
                                   rate per strip, what the watch said against what this reading said, where the two
                                   disagree, extra beats, and the limits that must travel with those numbers
  GET  /v1/watch/model             the beat classifier's card (AAMI test numbers) and the rules' sources
  GET  /v1/external/model          how the served path scores on hospitals it never trained on, each beside this
                                   model's own macro over exactly the findings that hospital labels
  GET  /v1/research                the research desk: each experiment's question, the rule fixed before the answer,
                                   what happened, and every figure read from the results file that produced it
  GET  /v1/guide/model             how well CardioBot did on its own question set, check by check, with intervals
  GET  /v1/image/model             how well the photo digitiser recovers the signal, by source and by lead, and what
                                   the served endpoint managed end to end
  POST /v1/clear, GET /v1/clear     "Was this clear?" on an atlas page or the guide: two counts per page and nothing
                                   else - no text, no reading, no id, no cookie, and no row per answer
  GET  /v1/account/status, GET /v1/account   signing in, which nothing on this site requires: an account only adds
                                   keeping readings across devices. Tokens are Supabase's, checked here with the
                                   project's PUBLIC key, so this server can verify a token but never mint one
  GET  /v1/readings/status, GET/PUT/GET/DELETE /v1/readings[/{id}]   the one thing an account adds: readings kept
                                   across devices, encrypted in the browser so this server cannot read them
  GET  /v1/guide/status            whether the guide (CardioBot) has a model set up
  POST /v1/guide/chat              the guide: one checked answer about a reading (see api/guide.py)
  POST /v1/guide/chat/stream       the same answer, with "stage" events while it works; the model's draft is
                                   never streamed, so nothing unchecked is ever shown
  POST /v1/guide/appointment       3-5 questions for the doctor, built from a reading

Nothing uploaded is stored or logged. Errors a person can fix come back as 422 with a plain message.
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from api import accounts, clear, council, neighbours, readings, research, twin
from api import measured as measured_cards
from api.limits import BodyLimit, RateLimit
from api import shares
from cardiosense_ml.diagnose import INTENDED_USE, Diagnoser, Registry
from cardiosense_ml.io.ecg import LEADS, ECG, ECGInputError, resample
from cardiosense_ml.io.readers import MAX_UPLOAD_BYTES, read_ecg
from cardiosense_ml.delineation.measure_learned import measure_learned
from cardiosense_ml.measure import quality

VERSION = "2.0.0-dev"
SAMPLES = Path(os.environ.get("CARDIOSENSE_SAMPLES", Path(__file__).resolve().parents[1] / "ml" / "samples"))
DISPLAY_MAX_FS = 500.0
DISPLAY_MAX_SECONDS = 60.0
REGISTRY = Path(__file__).resolve().parents[1] / "ml" / "registry"
# best first: ECGFounder + resnet1d_wang x5 (full 12-lead, 10 s), then the light model (2.5 s and up), then the
# lead-presence-aware one (printouts, missing leads); each ECG goes to the first that can read it. Routed bundles
# (bundle.json "route") take over from the one they replace for ECGs with baseline wander (wander_bundles.py).
MODEL_DIR = Path(os.environ.get("CARDIOSENSE_MODEL", REGISTRY / "ptbxl71-combined-v1"))
_EXTRA = os.environ.get("CARDIOSENSE_EXTRA_MODELS", ",".join(str(REGISTRY / n) for n in (
    "ptbxl71-light-v1", "ptbxl71-partial-v1", "ptbxl71-combined-wander-v1", "ptbxl71-light-wander-v1")))
EXTRA_MODEL_DIRS = [Path(d.strip()) for d in _EXTRA.split(",") if d.strip()]
# watch strips: the beat classifier (beats.py) and the lead-presence-aware model reading lead I alone for rhythm
BEAT_MODEL_DIR = Path(os.environ.get("CARDIOSENSE_BEAT_MODEL", REGISTRY / "beats-mitbih-v1"))
WATCH_RHYTHM_DIR = Path(os.environ.get("CARDIOSENSE_WATCH_RHYTHM_MODEL", REGISTRY / "ptbxl71-partial-v1"))
MAX_WATCH_FILES = 200
# heart age (cardiosense_ml/heart_age.py): ECGFounder fine-tuned on CODE-15%, a conformal 90% range; absent = null
HEART_AGE_DIR = Path(os.environ.get("CARDIOSENSE_HEART_AGE_MODEL", REGISTRY / "heart-age-v1"))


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
    from cardiosense_ml.criteria import measurement_signal

    meas_sig, meas_fs = measurement_signal(ecg)  # 500 Hz when recorded at >= 250 Hz, else as recorded
    try:
        # learned wave boundaries (fold 10 vs GE 12SL: QT 3.8 ms, QRS 2.6 ms, PR 3.6 ms median error), classical
        # values where the model may not run; m["delineation"] says which source each interval came from
        m = measure_learned(meas_sig, int(meas_fs))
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


log = logging.getLogger("cardiosense.api")


@lru_cache(maxsize=1)
def diagnoser() -> Registry | None:
    """The served models, loaded once. A bundle that is absent or does not match its files (e.g. a git LFS pointer
    instead of the model) is skipped with a logged error; with no primary model the API says none is loaded."""
    loaded = []
    for d in [MODEL_DIR, *EXTRA_MODEL_DIRS]:
        try:
            loaded.append(Diagnoser(d))
        except Exception:
            log.exception("model bundle at %s could not be loaded", d)
            if d == MODEL_DIR:
                return None
    return Registry(loaded)


WITHHELD = {"ok": False, "reason": "Nothing was measured, because this recording could not be read."}


def _untrustworthy(ecg: ECG, base: dict, diagnosis: dict) -> bool:
    """A refused reading of a trace we could not read carries no numbers either: they are as unreliable as the reading
    would have been, and the rules, the findings, CardioBot and the doctor's questions would all repeat them (a refused
    photo once said "first-degree AV block, PR 314 ms"). A clean recording that is refused only because no model
    reads its kind, one lead for example, keeps its measurements."""
    if diagnosis.get("status") != "refused":
        return False
    verdicts = {(q or {}).get("verdict") for q in (base.get("quality"), diagnosis.get("quality"))}
    return ecg.source == "photo" or "unreadable" in verdicts


def analyze(ecg: ECG) -> dict:
    """inspect() plus the model's reading. Never mutates inspect's result (samples are cached)."""
    d = diagnoser()
    # where the ECG lands on the model's map: computed alongside the reading (its own ECGFounder pass)
    full = d is not None and _map_applies(d, ecg)
    placing = _MAP_POOL.submit(_place, ecg) if full else None
    aging = _MAP_POOL.submit(_heart_age, ecg) if full else None  # heart age: the same full 12-lead readings
    base = inspect(ecg)
    classical = council.start(ecg, base, full)  # reads while the deep model does
    if d is None:
        diagnosis = {"status": "unavailable", "reason": "No model is loaded on this server.", "statements": []}
    else:
        diagnosis = d(ecg)
    from cardiosense_ml.measured_findings import findings

    if _untrustworthy(ecg, base, diagnosis):
        base = {**base, "measurements": dict(WITHHELD)}
    deadline = time.monotonic() + SIDE_WAIT_S  # one wait for the map and heart age together, not one each
    # findings defined by a measurement, each with its value and definition (next to the model's reading, never
    # instead of it): a classifier inherits its training set's labelling habits, a stated definition travels
    measured = _clean(findings(base["measurements"], ecg.sex))
    criteria = reading_criteria(ecg, base, diagnosis)
    placed = _side_result(placing, diagnosis, deadline, "map placement")
    return {**base, "diagnosis": with_testing(_clean(diagnosis)), "measured_findings": measured,
            "intended_use": d.bundle["intended_use"] if d else None, "criteria": criteria,
            "map": reading_map(placing, diagnosis, deadline),
            "twin": _clean(twin.finish(ecg, base, diagnosis, measured, placed, MAP_BUNDLE)),
            "heart_age": reading_heart_age(aging, diagnosis, deadline),
            "council": _clean(council.finish(classical, diagnosis, criteria, MAP_BUNDLE))}


def with_testing(diagnosis: dict) -> dict:
    """Each statement's "in_testing": the word its "likely" call has earned ("likely" or "possible") and how often that
    call was right on test ECGs (ml/cardiosense_ml/evidence/calls.py). The call itself is untouched."""
    from cardiosense_ml.evidence.calls import in_testing, shipped

    try:
        report = shipped()
        return diagnosis if report is None else in_testing(report, diagnosis)
    except Exception:  # a note beside the reading must never take the reading down
        log.exception("in_testing failed")
        return diagnosis


def reading_criteria(ecg: ECG, base: dict, diagnosis: dict | None) -> dict:
    """Textbook criteria (published thresholds) on the same measurements, and their agreement with the model per
    PTB-XL statement. Added next to everything else; it never changes another field and never fails the reading."""
    from cardiosense_ml import criteria

    try:
        sig, fs = criteria.measurement_signal(ecg)  # the signal inspect() measured
        return _clean(criteria.read(sig, fs, base["measurements"], base["quality"], ecg.sex, ecg.age, diagnosis))
    except Exception:
        log.exception("criteria failed")
        return {"version": criteria.VERSION, "rules": [], "statements": [], "morphology": {"ok": False,
                "reason": "the criteria could not be computed for this recording"}}


MAP_BUNDLE = "ptbxl71-combined"  # the bundle whose ECGFounder made the map (meta.json "embedding")
SIDE_WAIT_S = 60.0
_MAP_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="map")  # the map and heart age


def _map_bundle(reg: Registry) -> Diagnoser | None:
    return next((m for m in reg.models if m.bundle["name"] == MAP_BUNDLE), None)


def _map_applies(reg: Registry, ecg: ECG) -> bool:
    """The map is for full 12-lead ECGs the combined bundle (or its wander twin) reads."""
    try:
        m = _map_bundle(reg)
        return m is not None and m.can_read(ecg) is None
    except Exception:  # the map must never take the reading down
        log.exception("map check failed")
        return False


@lru_cache(maxsize=1)
def map_placer():
    """The map's data and embedding model (cardiosense_ml/evidence/place.py), loaded once; None if unavailable."""
    reg = diagnoser()
    m = _map_bundle(reg) if reg is not None else None
    founder = next((x for x in m.members if x.get("prep") == "ecgfounder"), None) if m is not None else None
    if founder is None:
        return None
    try:
        return map_placer_for(m.dir, founder["file"])
    except Exception:
        log.exception("the model's map could not be loaded")
        return None


def map_placer_for(bundle_dir: Path, founder_file: str = "ecgfounder.onnx"):
    from cardiosense_ml.evidence.place import MapPlacer

    return MapPlacer(EVIDENCE_DIR / "map", Path(bundle_dir) / founder_file)


def _place(ecg: ECG) -> dict | None:
    p = map_placer()
    return None if p is None else p(ecg)


def reading_map(placing, diagnosis: dict, deadline: float | None = None) -> dict | None:
    """Where the ECG lands on the model's map, or None (no full 12-lead combined reading, no map on this server, or
    it failed). Added next to everything else; it never changes another field and never fails the reading."""
    out = _side_result(placing, diagnosis, deadline, "map placement")
    if out is None:
        return None
    return _clean(_openable({k: v for k, v in out.items() if k != "_vector"}))  # _vector is the twin's, not JSON


def _openable(m: dict) -> dict:
    """Mark each neighbour the website can actually open beside this reading (GET /v1/neighbours/{id}). A few map
    recordings have no measurable average beat; without the bundle nothing is claimed and the key is left out."""
    held = neighbours.bundle()
    if held is not None:
        for n in m.get("neighbours") or ():
            n["can_open"] = int(n["ecg_id"]) in held
    return m


def _side_result(future, diagnosis: dict, deadline: float | None, what: str) -> dict | None:
    """The result of work done alongside the reading, or None: not asked for, the reading is refused or came from
    another bundle (then nothing is waited for), it failed, or the deadline the side results share has passed."""
    if future is None:
        return None
    name = (diagnosis.get("model") or {}).get("name", "")
    if diagnosis.get("status") == "refused" or not name.startswith(MAP_BUNDLE):
        future.cancel()
        return None
    try:
        left = SIDE_WAIT_S if deadline is None else max(0.0, deadline - time.monotonic())
        return future.result(timeout=left)
    except Exception:
        log.exception("%s failed", what)
        return None


_HEART_AGE_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _load_heart_age():
    from cardiosense_ml.heart_age import HeartAge

    if not (HEART_AGE_DIR / "bundle.json").exists():
        log.info("no heart-age bundle at %s: heart_age is null", HEART_AGE_DIR)
        return None
    try:
        return HeartAge(HEART_AGE_DIR)
    except Exception:
        log.exception("heart-age bundle at %s could not be loaded", HEART_AGE_DIR)
        return None


def heart_age_model():
    """The heart-age model, loaded once (one thread at a time); None if this server has none (or its file does not
    match bundle.json)."""
    with _HEART_AGE_LOCK:
        return _load_heart_age()


heart_age_model.cache_clear = _load_heart_age.cache_clear


def _heart_age(ecg: ECG) -> dict | None:
    m = heart_age_model()
    if m is None or not _heart_age_applies(ecg):
        return None
    return m(ecg)


def _heart_age_applies(ecg: ECG) -> bool:
    """Not for a signal traced from a photo or scan (heart age was only tested on recorded signals), and not for
    anyone younger than the people the model learned from."""
    from cardiosense_ml.heart_age import MIN_TRAINED_AGE

    return ecg.source != "photo" and (ecg.age is None or ecg.age >= MIN_TRAINED_AGE)


def reading_heart_age(aging, diagnosis: dict, deadline: float | None = None) -> dict | None:
    """The age this ECG looks typical for, as a 90% range, or None (not a full 12-lead reading of the combined
    bundle, no model on this server, or it failed). Added next to everything else; it never changes another field
    and never fails the reading."""
    out = _side_result(aging, diagnosis, deadline, "heart age")
    return None if out is None else _clean(out)


def heart_age_card() -> dict | None:
    """What the evidence page shows about heart age: data, method, numbers on held-out and external data, limits."""
    m = heart_age_model()
    if m is None:
        return None
    b = m.bundle
    return _clean({k: b[k] for k in ("name", "version", "created", "note", "card", "data", "conformal", "results",
                                     "intended_use") if k in b})


CLINICAL_DIR = Path(__file__).resolve().parents[1] / "ml" / "results" / "clinical"
# evidence files built by ml/cardiosense_ml/evidence (subgroups.json, failures.json, map/meta.json); the map's binary
# assets are hosted by the website as static files, not served here
EVIDENCE_DIR = Path(os.environ.get("CARDIOSENSE_EVIDENCE",
                                   Path(__file__).resolve().parents[1] / "ml" / "results" / "evidence"))
_CODE_CHARS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_")


@lru_cache(maxsize=8)
def _evidence(name: str) -> dict:
    """An evidence file, loaded once. KeyError if this server does not have it."""
    f = EVIDENCE_DIR / name
    if not f.exists():
        raise KeyError(name)
    return json.loads(f.read_text(encoding="utf-8"))


def _evidence_or_503(name: str) -> dict:
    try:
        return _evidence(name)
    except KeyError:
        raise HTTPException(503, "The evidence data is not available on this server.") from None


def _finding(code: str, known) -> str:
    """The statement code as stored (codes are case-insensitive in the URL); 404 if unknown."""
    if not code or len(code) > 12 or not set(code) <= _CODE_CHARS:
        raise HTTPException(404, "No such finding.")
    for c in known:
        if c.upper() == code.upper():
            return c
    raise HTTPException(404, "No such finding.")


@lru_cache(maxsize=1)
def clinical_model() -> dict | None:
    """Our own clinical model file (joblib runs code on load: never point this anywhere else). None if absent."""
    from cardiosense_ml.clinical.predict import DEFAULT_MODEL, load_model

    try:
        return load_model(DEFAULT_MODEL)
    except Exception:
        log.exception("clinical model at %s could not be loaded", DEFAULT_MODEL)
        return None


@lru_cache(maxsize=32)
def _sample_ecg(name: str) -> ECG:
    hea, dat = SAMPLES / f"{name}.hea", SAMPLES / f"{name}.dat"
    if not (hea.exists() and dat.exists()):
        raise KeyError(name)
    return read_ecg({hea.name: hea.read_bytes(), dat.name: dat.read_bytes()})


@lru_cache(maxsize=32)
def _sample(name: str) -> dict:
    return inspect(_sample_ecg(name))


@lru_cache(maxsize=32)
def _sample_analysis(name: str) -> dict:
    return analyze(_sample_ecg(name))


async def _read_bodies(request: Request, files: list[UploadFile]) -> dict[str, bytes]:
    declared = int(request.headers.get("content-length") or 0)
    if declared > MAX_UPLOAD_BYTES + 1_000_000:
        raise HTTPException(413, f"The upload is larger than {MAX_UPLOAD_BYTES // 1_000_000} MB.")
    data, total = {}, 0
    for f in files:
        body = await f.read(MAX_UPLOAD_BYTES + 1)
        total += len(body)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"The upload is larger than {MAX_UPLOAD_BYTES // 1_000_000} MB.")
        name, k = f.filename or "upload", 1
        while name in data:  # two files with one name: keep both
            k += 1
            name = f"{Path(f.filename or 'upload').stem} ({k}){Path(f.filename or 'upload').suffix}"
        data[name] = body
    return data


async def _read_upload(request: Request, files: list[UploadFile], fs: float | None, units: str | None) -> ECG:
    data = await _read_bodies(request, files)
    if fs is not None and not (0 < fs < 100000):
        raise HTTPException(422, "The sampling rate must be a positive number of hertz.")
    return await run_in_threadpool(read_ecg, data, fs=fs, units=units or None)


@lru_cache(maxsize=1)
def watch_models() -> tuple:
    """(beat classifier, rhythm model) for watch strips, loaded once; either is None if it cannot be loaded (the
    strips are still read: beats found but not classified, or no rhythm reading, and the response says so)."""
    from cardiosense_ml.beats import BeatClassifier

    loaded = []
    for d, load in ((BEAT_MODEL_DIR, BeatClassifier), (WATCH_RHYTHM_DIR, Diagnoser)):
        try:
            loaded.append(load(d))
        except Exception:
            log.exception("watch model bundle at %s could not be loaded", d)
            loaded.append(None)
    return tuple(loaded)


def watch(files: dict[str, bytes]) -> dict:
    """Every strip in a watch upload, analysed (see cardiosense_ml/watch/pipeline.py)."""
    from cardiosense_ml.watch.pipeline import analyse_files

    beat, rhythm = watch_models()
    res = analyse_files(files, beat, rhythm)
    if not res["strips"]:
        raise WatchUploadError(res["errors"])
    res["models"] = {
        "beats": {"name": beat.bundle["name"], "version": beat.bundle["version"]} if beat else None,
        "rhythm": ({"name": rhythm.bundle["name"], "version": rhythm.bundle["version"],
                    "lead_i_test_macro_auc": ((rhythm.bundle["test"].get("by_scenario") or {}).get("lead1") or {})
                    .get("macro_auc")} if rhythm else None),
    }
    res["intended_use"] = INTENDED_USE
    return _clean(res)


# ---------------------------------------------------------------------------------------------- photo reading

IMAGE_MAX_BYTES = 20 * 1024 * 1024
_DIGITISER: dict = {}


def set_digitiser(d) -> None:
    """Use this digitiser for /v1/ecg/image (the Space installs its ZeroGPU one; tests install a fake)."""
    _DIGITISER["d"] = d


def photo_digitiser():
    """The digitiser set by set_digitiser, else the one CARDIOSENSE_DIGITISER configures; None when photo reading
    is off on this server."""
    if "d" not in _DIGITISER:
        from cardiosense_ml.vision.photo import digitiser_from_env

        try:
            _DIGITISER["d"] = digitiser_from_env()
        except Exception:
            log.exception("digitiser could not be set up")
            _DIGITISER["d"] = None
    return _DIGITISER["d"]


def read_image(data: bytes, layout: str | None = None) -> dict:
    """One image or PDF page -> analyze() of the digitised signal, plus "image" and "printout"."""
    import time

    from cardiosense_ml.vision import ocr, photo

    t0 = time.time()
    page = photo.load_page(data)
    dig = photo_digitiser()
    if dig is None:
        raise photo.PhotoError("digitiser_unavailable", "Reading photos is not available on this server right "
                                                        "now. You can upload an ECG file instead.", status=503)
    out = photo.digitise(dig, page, layout)
    t_dig = time.time()
    reading = photo.read_page(page, out, layout)
    try:  # the printed text: never fails the reading
        printout = ocr.read_printout(page.rgb, page.pdf_text)
    except Exception:
        log.exception("reading the printout's text failed")
        printout = {"available": False, "reason": "The printed text could not be read from this image.",
                    "statements": [], "header": None}
    t_ocr = time.time()
    header = printout.get("header") or {}
    notes = list(reading.notes)
    age, sex = header.get("age_years"), header.get("sex")
    if age is not None or sex is not None:
        notes.append("Age and sex were read from the printout's header.")
    ecg = ECG(signal=reading.signal, fs=reading.fs, source="photo", notes=notes, age=age, sex=sex)
    res = analyze(ecg)
    calls = {st["code"]: st for st in (res["diagnosis"].get("statements") or [])}

    def ours(code):
        st = calls.get(code) if code else None
        return None if st is None else {"code": code, "name": st.get("name"), "call": st.get("call"),
                                        "probability": st.get("probability")}

    for st in printout.get("statements") or []:
        st["our_call"] = ours(st.get("ptbxl"))
        for part in st.get("parts") or []:
            part["our_call"] = ours(part.get("ptbxl"))
    if printout.get("available"):
        printout["measured_vs_printed"] = ocr.measured_vs_printed(header, res.get("measurements"))
        from cardiosense_ml.vision.statements import dictionary

        printout["general_overrule"] = dictionary()["general_overrule"]
    res["image"] = reading.image
    res["printout"] = _clean(printout)
    res["timings"] = {"digitiser_s": round(t_dig - t0, 2), "text_s": round(t_ocr - t_dig, 2),
                      "reading_s": round(time.time() - t_ocr, 2), "total_s": round(time.time() - t0, 2)}
    return res


class WatchUploadError(Exception):
    def __init__(self, errors: list[dict]):
        super().__init__("No watch ECG could be read from this upload.")
        self.errors = errors


def warm_up() -> dict:
    """Load every model and read one demo ECG end to end, so the first visitor does not pay for it."""
    import time

    t0, done = time.time(), {}
    done["models"] = diagnoser() is not None
    done["clinical"] = clinical_model() is not None
    done["council"] = council.classical_reader() is not None
    done["twin"] = twin.library() is not None
    try:
        h = heart_age_model()
        done["heart_age"] = h is not None and h.session() is not None
    except Exception:
        log.exception("heart-age warm-up failed")
        done["heart_age"] = False
    try:
        p = map_placer()
        done["map"] = p is not None and p.session() is not None
    except Exception:
        log.exception("map warm-up failed")
        done["map"] = False
    try:
        names = [s["name"] for s in json.loads((SAMPLES / "index.json").read_text())]
        if names:
            _sample_analysis(names[0])
            done["demo_reading"] = True
    except Exception:
        log.exception("warm-up reading failed")
        done["demo_reading"] = False
    done["seconds"] = round(time.time() - t0, 1)
    log.info("warm-up: %s", done)
    return done


def create_app() -> FastAPI:
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(_app):
        if os.environ.get("CARDIOSENSE_WARM_UP", "1") == "1":
            await run_in_threadpool(warm_up)
        yield

    app = FastAPI(title="CardioSense API", version=VERSION, lifespan=lifespan,
                  description="Research demonstration, not a medical device, not for clinical use.")
    origins = [o for o in os.environ.get("CARDIOSENSE_ORIGINS", "http://localhost:3000").split(",") if o]
    # the last added runs first: CORS outermost so browsers can read 413/429 answers too
    app.add_middleware(GZipMiddleware, minimum_size=2048)  # signals compress about 4x
    app.add_middleware(BodyLimit, max_bytes=MAX_UPLOAD_BYTES + 1_000_000,  # files + multipart overhead
                       message=f"The upload is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    app.add_middleware(RateLimit, per_minute=int(os.environ.get("CARDIOSENSE_SHARES_PER_MINUTE", "12")),
                       prefixes=("/v1/shares",), trusted_hops=int(os.environ.get("CARDIOSENSE_PROXY_HOPS", "0")))
    app.add_middleware(RateLimit, per_minute=int(os.environ.get("CARDIOSENSE_CLEAR_PER_MINUTE", "10")),
                       prefixes=("/v1/clear",), trusted_hops=int(os.environ.get("CARDIOSENSE_PROXY_HOPS", "0")))
    app.add_middleware(RateLimit, per_minute=int(os.environ.get("CARDIOSENSE_RATE_PER_MINUTE", "30")),
                       prefixes=("/v1/ecg/", "/v1/clinical/predict", "/v1/guide/"),
                       trusted_hops=int(os.environ.get("CARDIOSENSE_PROXY_HOPS", "0")))
    # PUT and DELETE are here for /v1/readings: without them a browser's preflight fails and sync cannot work at
    # all from a page, which the TestClient cannot show because it never sends a preflight (found in a real
    # browser, 24 Dec 2026). test_cors_preflight_* send real OPTIONS requests.
    app.add_middleware(CORSMiddleware, allow_origins=origins,
                       allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"], allow_headers=["*"])

    # one error shape everywhere: {"error": message, "problems": [...] when there are several}
    @app.exception_handler(ECGInputError)
    async def _input_error(_: Request, exc: ECGInputError):
        return JSONResponse(status_code=422, content={"error": str(exc)})

    from cardiosense_ml.vision.photo import PhotoError

    @app.exception_handler(PhotoError)
    async def _photo_error(_: Request, exc: PhotoError):
        extra = dict(exc.extra)
        if "detail" in extra:  # the tool's own message: for the server log only (it can name server paths)
            log.warning("photo reading failed (%s): %s", exc.code, extra.pop("detail"))
        return JSONResponse(status_code=exc.status, content=_clean({"error": str(exc), "code": exc.code, **extra}))

    @app.exception_handler(WatchUploadError)
    async def _watch_error(_: Request, exc: WatchUploadError):
        return JSONResponse(status_code=422, content={"error": str(exc), "problems": [
            f"{e['file']}: {e['error']}" for e in exc.errors]})

    @app.exception_handler(StarletteHTTPException)  # also the router's own 404/405, not only ours
    async def _http_error(_: Request, exc: StarletteHTTPException):
        return JSONResponse(status_code=exc.status_code, content={"error": str(exc.detail)},
                            headers=getattr(exc, "headers", None))

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError):
        problems = [f"{'.'.join(str(x) for x in e.get('loc', ()) if x != 'body') or 'request'}: {e.get('msg')}"
                    for e in exc.errors()]
        return JSONResponse(status_code=422, content={"error": "The request is not valid.", "problems": problems})

    @app.get("/health")
    def health():
        return {"status": "ok", "version": VERSION}

    @app.get("/v1/samples")
    def samples():
        index = SAMPLES / "index.json"
        return json.loads(index.read_text()) if index.exists() else []

    def _named(name: str, fn):
        if not name.replace("_", "").isalnum():
            raise HTTPException(404, "No such sample.")
        try:
            _sample_ecg(name)
        except KeyError:
            raise HTTPException(404, "No such sample.") from None
        return fn(name)

    @app.get("/v1/samples/{name}")
    def sample(name: str):
        return _named(name, _sample)

    @app.get("/v1/samples/{name}/analyze")
    def sample_analysis(name: str):
        return _named(name, _sample_analysis)

    @app.get("/v1/model")
    def model():
        d = diagnoser()
        if d is None:
            raise HTTPException(503, "No model is loaded on this server.")
        return _clean(d.primary.info())

    @app.get("/v1/models")
    def models():
        d = diagnoser()
        if d is None:
            raise HTTPException(503, "No model is loaded on this server.")
        return _clean([{**m.info(), "role": "primary" if i == 0 else "missing leads"
                        if m.bundle["input"]["accepts_missing"] else "extra"} for i, m in enumerate(d.models)]
                      + [{**m.info(), "role": f"routed: replaces {m.route['replaces']} above "
                                              f"{m.route['above']:g} mV of baseline wander"} for m in d.routed])

    @app.get("/v1/heart-age/model")
    def heart_age_model_card():
        card = heart_age_card()
        if card is None:
            raise HTTPException(503, "Heart age is not available on this server.")
        return card

    @app.get("/v1/clinical/form")
    def clinical_form():
        from cardiosense_ml.clinical.data import encoding_table

        m = clinical_model()
        used = set(m["features_used"]) if m else set()
        return {"fields": [{**row, "used_by_model": row["uci_name"] in used} for row in encoding_table()],
                "model_loaded": m is not None}

    @app.post("/v1/clinical/predict")
    def clinical_predict(form: dict = Body(..., examples=[{"age": 58, "sex": "male", "chest_pain": "asymptomatic",
                                                         "max_heart_rate": 125, "exercise_angina": "yes",
                                                         "st_depression": 1.8}]),
                         uci_codes: bool = False):
        from cardiosense_ml.clinical.data import InputError
        from cardiosense_ml.clinical.predict import predict

        m = clinical_model()
        if m is None:
            raise HTTPException(503, "The clinical model is not loaded on this server.")
        if len(form) > 40:
            raise HTTPException(422, "Too many fields (at most 40).")
        try:
            return _clean(predict(form, model=m, uci_codes=uci_codes))
        except InputError as e:
            return JSONResponse(status_code=422, content={"error": str(e), "problems": e.problems})

    @app.get("/v1/clinical/model")
    def clinical_card():
        card = CLINICAL_DIR / "model_card.md"
        m = clinical_model()
        if m is None or not card.exists():
            raise HTTPException(503, "The clinical model is not loaded on this server.")
        return {"model_card_markdown": card.read_text(encoding="utf-8"), "features_used": m["features_used"],
                "training_rows": m["training_rows"], "threshold": m.get("threshold")}

    @app.get("/v1/evidence/subgroups")
    def evidence_subgroups(code: str | None = None):
        s = _evidence_or_503("subgroups.json")
        if code is None:
            return s
        c = _finding(code, [st["code"] for st in s["statements"]])
        return {**s, "statements": [st for st in s["statements"] if st["code"] == c]}

    @app.get("/v1/failures")
    def failures_index():
        f = _evidence_or_503("failures.json")
        head = {k: v for k, v in f.items() if k != "statements"}
        return {**head, "statements": [{k: e[k] for k in ("code", "name", "positives", "no_test_positives",
                                                           "has_calls", "counts", "rates")}
                                       for e in f["statements"].values()]}

    @app.get("/v1/failures/{code}")
    def failures(code: str):
        f = _evidence_or_503("failures.json")
        c = _finding(code, f["statements"])
        return {**{k: v for k, v in f.items() if k != "statements"}, **f["statements"][c]}

    @app.get("/v1/map/meta")
    def map_meta():
        return _evidence_or_503("map/meta.json")

    @app.get("/v1/ecg/formats")
    def ecg_formats():
        from cardiosense_ml.io.formats import describe

        return describe(MAX_UPLOAD_BYTES // (1024 * 1024))

    @app.post("/v1/ecg/inspect")
    async def inspect_upload(request: Request, files: list[UploadFile] = File(...),
                             fs: float | None = Form(None), units: str | None = Form(None)):
        return await run_in_threadpool(inspect, await _read_upload(request, files, fs, units))

    @app.post("/v1/ecg/analyze")
    async def analyze_upload(request: Request, files: list[UploadFile] = File(...),
                             fs: float | None = Form(None), units: str | None = Form(None)):
        return await run_in_threadpool(analyze, await _read_upload(request, files, fs, units))

    @app.post("/v1/ecg/perturb")
    async def perturb_sample(body: dict = Body(...)):
        """Break it yourself: a demo ECG with chosen damage (noise, mains hum, muscle bursts, baseline wander, leads
        off or missing, a limb-electrode swap), read through the normal product path."""
        from cardiosense_ml.perturb import PerturbError, apply

        name = str(body.get("sample") or "")
        try:
            ecg = _sample_ecg(name)
        except KeyError:
            raise HTTPException(404, f"No demo ECG named {name!r}.")
        try:
            seed = int(body.get("seed") or 0)
            damaged, spec = apply(ecg, dict(body.get("damage") or {}), seed=seed)
        except (PerturbError, TypeError, ValueError) as e:
            raise HTTPException(422, str(e))
        out = await run_in_threadpool(analyze, damaged)
        out["perturbation"] = {"sample": name, "seed": seed, "damage": spec}
        return out

    @app.post("/v1/ecg/image")
    async def image_upload(request: Request, file: UploadFile = File(...), layout: str | None = Form(None)):
        """A photo (PNG, JPG, HEIC, WebP) or PDF of a paper ECG: digitised, its text read, then read like a file."""
        from cardiosense_ml.vision.photo import LAYOUTS_OFFERED

        if layout and layout not in (*LAYOUTS_OFFERED, "6x1"):
            raise HTTPException(422, f"Unknown layout {layout!r}; choose one of {', '.join(LAYOUTS_OFFERED)}.")
        body = await file.read(IMAGE_MAX_BYTES + 1)
        if len(body) > IMAGE_MAX_BYTES:
            raise HTTPException(413, f"The image is larger than {IMAGE_MAX_BYTES // (1024 * 1024)} MB.")
        if not body:
            raise HTTPException(422, "The file is empty.")
        return await run_in_threadpool(read_image, body, layout or None)

    @app.get("/v1/image/status")
    def image_status():
        from cardiosense_ml.vision import ocr, photo

        d = photo_digitiser()
        return {"photo_reading": d is not None, "digitiser": getattr(d, "name", None) if d else None,
                "text_reading": ocr.engine() is not None, "layouts": list(photo.LAYOUTS_OFFERED),
                "formats": ["png", "jpeg", "heic", "webp", "pdf"], "max_bytes": IMAGE_MAX_BYTES,
                "licences": {"digitiser": "Open-ECG-Digitizer (Stenhede et al., Akershus University Hospital), "
                                          "CC BY-SA 4.0, https://github.com/Ahus-AIM/Open-ECG-Digitizer",
                             "ocr": "RapidOCR (Apache-2.0) with PaddleOCR PP-OCRv4 models (Apache-2.0)"}}

    @app.post("/v1/ecg/watch")
    async def watch_upload(request: Request, files: list[UploadFile] = File(...)):
        if len(files) > MAX_WATCH_FILES:
            raise HTTPException(422, f"Too many files ({len(files)}); at most {MAX_WATCH_FILES}, or upload the "
                                     "Apple Health export.zip.")
        return await run_in_threadpool(watch, await _read_bodies(request, files))

    @app.get("/v1/watch/model")
    def watch_model():
        from cardiosense_ml.watch import explain

        beat, rhythm = watch_models()
        return _clean({
            "beats": beat.info() if beat else None,
            "rhythm": {"name": rhythm.bundle["name"], "version": rhythm.bundle["version"],
                       "lead_i": {k: v for k, v in ((rhythm.bundle["test"].get("by_scenario") or {}).get("lead1")
                                                    or {}).items() if k != "conformal"}} if rhythm else None,
            "rules": {"sources": {k: {"url": u, "kind": kind} for k, (u, kind) in explain.SOURCES.items()},
                      "extra_beats_inconclusive": explain.EXTRA_BEATS_INCONCLUSIVE,
                      "nrmssd_irregular": explain.NRMSSD_IRREGULAR, "segment_seconds": explain.SEGMENT_SECONDS,
                      "explained": (explain.__doc__ or "").strip()},
            "intended_use": INTENDED_USE,
        })

    from api.guide import create_router

    app.include_router(create_router(_sample_analysis))
    app.include_router(council.create_router(_clean))
    app.include_router(twin.router)
    app.include_router(neighbours.create_router())
    app.include_router(measured_cards.create_router())
    app.include_router(clear.create_router())
    app.include_router(research.create_router())
    app.include_router(accounts.create_router())
    app.include_router(readings.create_router())
    app.include_router(shares.create_router())
    return app


app = create_app()
