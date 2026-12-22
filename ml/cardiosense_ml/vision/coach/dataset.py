"""Which pictures the camera coach study uses, and the truth of each. Fixed before any label was computed
(pre-registration: ml/kaggle/job_coach_train.py). Runs inside the Kaggle jobs.

Every item: {key, source, capture, record, split, family, layout_name, path, n, fs, leads}. Splits: train | val | test.
"""
from __future__ import annotations

import io
import json
import re
import zlib
from pathlib import Path

import numpy as np

from ...data.wfdb_lite import read_record
from ...io.ecg import LEADS, canonical_lead
from .. import bench
from .layouts import LAYOUTS, printed_window

SEED = 2026
SYNTH = {"train": 10_000, "val": 1_000, "test": 1_000}
EMPTY = {"train": 2_000, "val": 200, "test": 200}           # frames with no ECG page (never digitised)
EXTRA_VIEWS = 10_000                                        # more training renders for layout and corners only
LAYOUT_MIX = {"3x4": 0.10, "3x4+1R": 0.34, "3x4+3R": 0.10, "6x2": 0.12, "6x2+1R": 0.08, "12x1": 0.12,
              "6x1_limb": 0.03, "6x1_cabrera": 0.04, "6x1_chest": 0.07}

# what each variant of ECG-Image-Database is (image_variants.json)
D01_CAPTURE = {"02": "render", "15": "render", "04": "scan", "05": "scan", "06": "phone photo", "07": "monitor photo",
               "10": "crumpled photo", "11": "stained photo", "12": "damaged scan", "13": "damaged scan"}
D2_CAPTURE = {"00": "thermal scan", "01": "thermal iPhone photo", "02": "thermal OnePlus photo"}
D0_TRAIN = {"records": 400, "per_record": 5}                # research arm R only
D1_RECORDS, D2_RECORDS = 250, 130
PM_KINDS = {"photos_iphone": "phone photo", "photos_samsung": "phone photo", "photos_doogee": "phone photo",
            "photos_bents": "bent page photo", "photos_crumbles": "crumpled photo", "photos_scans": "scan",
            "photos_screens": "monitor photo"}
PM_URL = "https://zenodo.org/records/13617673/files/pmcardio_ecg_image_database.zip?download=1"


# ------------------------------------------------------------------------------------------------ renders (PTB-XL)

def synth_records(meta, held_ids: set[int]) -> dict[str, np.ndarray]:
    """ecg_ids per split: folds 1-8 / 9 / 10, without any patient who has an ECG in the real photo sources."""
    patients = set(meta.loc[meta.index.isin(held_ids), "patient_id"])
    m = meta[~meta.patient_id.isin(patients)]
    rng = np.random.default_rng(SEED)
    out = {}
    for split, folds in (("train", range(1, 9)), ("val", (9,)), ("test", (10,))):
        ids = np.sort(m.index[m.strat_fold.isin(folds)].to_numpy())
        out[split] = rng.permutation(ids)
    return out


def synth_plan(records: dict[str, np.ndarray]) -> list[dict]:
    """One picture per record (records repeat only if a split has fewer records than pictures)."""
    names, p = list(LAYOUT_MIX), np.array(list(LAYOUT_MIX.values()))
    plan = []
    for split, n in SYNTH.items():
        for role, count in (("label", n), ("view", EXTRA_VIEWS if split == "train" else 0)):
            ids = records[split]
            for k in range(count):
                key = f"S_{split}_{role}_{k:05d}"
                seed = zlib.crc32(key.encode()) ^ SEED
                name = str(np.random.default_rng(seed).choice(names, p=p))
                plan.append({"key": key, "source": "renders", "capture": "render", "split": split, "role": role,
                             "record": int(ids[k % len(ids)]), "seed": seed, "layout_name": name})
        for k in range(EMPTY[split]):
            key = f"S_{split}_empty_{k:05d}"
            plan.append({"key": key, "source": "renders", "capture": "empty", "split": split, "role": "empty",
                         "record": -1, "seed": zlib.crc32(key.encode()) ^ SEED, "layout_name": "none"})
    return plan


def load_ptbxl_signal(root: str | Path, filename_hr: str) -> np.ndarray:
    """[5000, 12] mV, 500 Hz, LEADS order."""
    x, hdr = read_record(Path(root) / filename_hr)
    order = [[canonical_lead(n) for n in hdr.leads].index(l) for l in LEADS]
    assert hdr.fs == 500, hdr.fs
    return np.nan_to_num(np.asarray(x, np.float64)[:, order])


# ------------------------------------------------------------------------------------------------ real sources

def _item(key, source, capture, record, split, layout_name, path, n, fs) -> dict:
    lay = LAYOUTS[layout_name]
    return {"key": key, "source": source, "capture": capture, "record": record, "split": split, "family": lay.family,
            "layout_name": layout_name, "path": path, "n": n, "fs": fs, "leads": list(lay.leads)}


def d01_items(base: str) -> list[dict]:
    """D0: fold 9 = val, fold 10 = test (all ten image variants); 400 records of folds 1-8 with five variants each =
    train (research arm only). D1: 250 records x 4 variants = test."""
    pm = pm_record_ids()
    out = []
    rng = np.random.default_rng(SEED)
    for rec in bench.list_records(base, "D0"):
        split = bench.ptbxl_split(rec)
        if split in ("val", "test"):
            variants = bench.D0_VARIANTS
        else:
            continue
        out += [_item(f"{rec}_{v}", "D0", D01_CAPTURE[v], rec, split, "3x4+1R", p, 5000, 500)
                for v in variants if (p := bench.image_path(base, "D0", rec, v))]
    pool = [r for r in bench.list_records(base, "D0") if bench.ptbxl_split(r) == "train" and int(r[3:]) not in pm]
    for rec in sorted(rng.choice(pool, D0_TRAIN["records"], replace=False).tolist()):
        for v in sorted(rng.choice(bench.D0_VARIANTS, D0_TRAIN["per_record"], replace=False).tolist()):
            if p := bench.image_path(base, "D0", rec, v):
                out.append(_item(f"{rec}_{v}", "D0", D01_CAPTURE[v], rec, "train", "3x4+1R", p, 5000, 500))
    for rec in bench.sample_records(base, "D1", D1_RECORDS, seed=SEED):
        out += [_item(f"{rec}_{v}", "D1", D01_CAPTURE[v], rec, "test", "3x4+1R", p, 5000, 500)
                for v in bench.D1_VARIANTS if (p := bench.image_path(base, "D1", rec, v))]
    return out


def d2_items(base: str) -> list[dict]:
    """130 thermal-paper ECGs x 3 captures x 2 pages; every page is its own picture (six leads)."""
    out = []
    for rec in bench.sample_records(base, "D2", D2_RECORDS, seed=SEED):
        for v, cap in D2_CAPTURE.items():
            for pg, name in (("l", "6x1_cabrera"), ("p", "6x1_chest")):
                if p := bench.image_path(base, "D2", rec, f"{pg}{v}"):
                    out.append(_item(f"{rec}_{pg}{v}", "D2", cap, rec, "test", name, p, 5000, 1000))
    return out


def pm_record_ids() -> set[int]:
    """PTB-XL ecg_ids of PM-ECG-ID's 100 base ECGs (from its metadata.csv)."""
    return set(json.loads(Path(__file__).with_name("pm_ecg_ids.json").read_text())["ecg_ids"])


class RemoteZip(io.RawIOBase):
    """Read a zip over HTTP range requests, so 3 GB of real photos can be taken from a 34 GB archive."""

    def __init__(self, url: str):
        import urllib.request

        self._rq = urllib.request
        self.url, self.pos = url, 0
        with self._open("bytes=0-0") as f:
            self.size = int(f.headers["Content-Range"].split("/")[1])

    def _open(self, rng: str):
        import time

        for k in range(6):
            try:
                return self._rq.urlopen(self._rq.Request(self.url, headers={"Range": rng, "User-Agent": "python"}),
                                        timeout=120)
            except Exception as e:
                if k == 5:
                    raise
                print("retry", e, flush=True)
                time.sleep(5 * 2 ** k)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        end = min(self.size, self.pos + len(b))
        if end <= self.pos:
            return 0
        with self._open(f"bytes={self.pos}-{end - 1}") as f:
            d = f.read()
        b[:len(d)] = d
        self.pos += len(d)
        return len(d)


def fetch_pm(out: str | Path) -> Path:
    """The seven real-capture folders and the truth of PM-ECG-ID, into `out`. Idempotent."""
    import zipfile

    out = Path(out)
    z = zipfile.ZipFile(io.BufferedReader(RemoteZip(PM_URL), 1 << 16))  # small: a member header is 30 bytes
    for i in z.infolist():
        m = re.match(r"final_data/((?:data/)?[^/]+\.(?:csv|npz)|visual_data/(photos_\w+)/.+)$", i.filename)
        if i.is_dir() or not m or (m.group(2) and m.group(2) not in PM_KINDS):
            continue
        dst = out / (Path("data") / Path(i.filename).name if not m.group(2) else Path(m.group(2)) / Path(i.filename).name)
        if dst.exists() and dst.stat().st_size == i.file_size:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(z.read(i))
    return out


def pm_items(root: str | Path) -> list[dict]:
    """Every real capture of the ECGs printed whole on one page (94 of 100); two- and four-page ECGs are left out:
    the reader has no layout for a quarter of a page."""
    import pandas as pd

    root = Path(root)
    m = pd.read_csv(next(root.glob("data/metadata.csv")))
    out = []
    for r in m.to_dict("records"):
        kind = r["Image relative path"].split("/")[0]
        if kind not in PM_KINDS or r["ECG number of pages"] != 1:
            continue
        p = root / r["Image relative path"]
        if not p.exists():
            print("missing", p)
            continue
        ecg = int(re.search(r"LPAE_(\d+)_", r["ECG ID"]).group(1))
        rec = f"PM_{ecg:05d}"
        out.append(_item(f"{rec}_{kind[7:]}", "PM", PM_KINDS[kind], rec, "test", r["ECG format"], str(p), 5000, 500)
                   | {"ecg_key": r["ECG ID"]})
    return out


def pm_truth(root: str | Path, items: list[dict]) -> dict[str, np.ndarray]:
    """{record: [5000, 12] mV}: each lead's printed stretch at its own time (checked: the rhythm strip equals the
    columns at 0, 5 and 7.5 s), rhythm leads over the whole 10 s; NaN where the page shows nothing."""
    leads, rhythms = np.load(next(Path(root).glob("data/leads.npz"))), np.load(next(Path(root).glob("data/rhythms.npz")))
    out = {}
    for it in items:
        if it["record"] in out:
            continue
        lay = LAYOUTS[it["layout_name"]]
        a, r = leads[it["ecg_key"]], rhythms[it["ecg_key"]]
        x = np.full((5000, 12), np.nan)
        w = int(5000 / lay.cols)
        assert a.shape == (w, 12), (it["key"], a.shape)
        for lead in LEADS:
            c = lay.cell(lead)[1]
            x[c * w:(c + 1) * w, LEADS.index(lead)] = a[:, LEADS.index(lead)]
        for k in range(r.shape[1]):  # which lead the strip repeats is found, not assumed
            v = r[:, k]
            fit = {l: np.nanmean(np.abs(x[:, LEADS.index(l)] - v)) for l in LEADS}
            best = min(fit, key=fit.get)
            assert fit[best] < 1e-3, (it["key"], k, best, fit[best])
            x[:, LEADS.index(best)] = v
        out[it["record"]] = x
    return out


def truth_and_mask(it: dict, base: str | None, pm: dict[str, np.ndarray] | None) -> tuple[np.ndarray, np.ndarray]:
    lay = LAYOUTS[it["layout_name"]]
    if it["source"] == "PM":
        x = pm[it["record"]]
        return np.nan_to_num(x), np.isfinite(x)
    x, fs = bench.load_truth(base, it["source"], it["record"])
    assert fs == it["fs"], (it["key"], fs)
    return x, printed_window(lay, len(x), fs)


