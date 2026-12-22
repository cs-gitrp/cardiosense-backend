"""Where a new ECG lands on the model's map (feature 21), served with the reading.

Exactly the pre-registered rules of mapping.py (17 Dec 2026), applied to one ECG at request time:

* embedding: the penultimate layer of the served combined bundle's ecgfounder.onnx (extract.embedding_graph: the
  same graph with the final dense layer's input as an extra output), input built by serving.ecgfounder as for any
  upload; whichever bundle then reads the ECG (the wander twin included), the map uses this one model, as the map did;
* PCA-128 and int8 with the committed projection.npz, then dequantised (what the browser holds);
* the k = 15 nearest folds 1-9 points (exact Euclidean), the five nearest "glow";
* the 3D position: distance-weighted mean (w = 1 / (d + 1e-6)) of those 15 points' positions;
* familiarity: mean distance to the 15 nearest folds 1-8 points, as a percentile against fold 9; "unfamiliar" above
  the 99th. Measured power is weak (FINDINGS, 17 Dec 2026: AUC 0.64 for external hospitals, 0.50 for baseline
  wander), so this is a rare extra signal, never the reason for "can't tell".

Every asset is checked against meta.json's SHA-256 when loaded. Nothing about the ECG is kept.
"""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

import numpy as np

from . import mapping

VERSION = 1
# files the server needs (the browser also loads coords, labels and the rest as static assets)
_FILES = {"embeddings_int8.bin": np.int8, "coords_f32.bin": np.float32, "ecg_id_i32.bin": np.int32,
          "fold_u8.bin": np.uint8, "dominant_u8.bin": np.uint8, "superclass_u8.bin": np.uint8,
          "labels_bits_u8.bin": np.uint8}


def _load_bin(folder: Path, name: str, spec: dict, dtype) -> np.ndarray:
    data = (folder / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise RuntimeError(f"{name} does not match map/meta.json (wrong or corrupted file, or a git LFS pointer)")
    return np.frombuffer(data, np.dtype(dtype).newbyteorder("<")).reshape(spec["shape"]).astype(dtype)


class MapPlacer:
    """The map's data (about 15 MB in memory) and the embedding model, loaded once. Thread-safe."""

    def __init__(self, map_dir: str | Path, founder_onnx: str | Path):
        folder = Path(map_dir)
        self.meta = meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        a = {n: _load_bin(folder, n, meta["files"][n], t) for n, t in _FILES.items()}
        proj = np.load(folder / "projection.npz")
        self.pca = {"mean": proj["mean"].astype(np.float32), "components": proj["components"].astype(np.float32)}
        self.scale = np.asarray(meta["quantisation"]["scale"], np.float32)
        self.offset = np.asarray(meta["quantisation"]["offset"], np.float32)
        if not (np.allclose(self.scale, proj["scale"]) and np.allclose(self.offset, proj["offset"])):
            raise RuntimeError("projection.npz and meta.json disagree on the int8 scale/offset")
        zq = mapping.dequantise(a["embeddings_int8.bin"], self.scale, self.offset)
        fold = a["fold_u8.bin"]
        lay, ref = fold <= 9, fold <= 8
        self.z_lay, self.z_ref = zq[lay], zq[ref]
        self.coords_lay = a["coords_f32.bin"][lay]
        self.ecg_id = a["ecg_id_i32.bin"][lay]
        self.fold = fold[lay]
        self.dominant = a["dominant_u8.bin"][lay]
        self.superclass = a["superclass_u8.bin"][lay]
        n_codes = len(meta["statements"])
        self.labels = np.unpackbits(a["labels_bits_u8.bin"][lay], axis=1, bitorder="little")[:, :n_codes].astype(bool)
        self.codes = [s["code"] for s in meta["statements"]]
        self.k, self.glow = int(meta["k"]), int(meta["glow"])
        fam = meta["familiarity"]
        self.quantiles = np.asarray(fam["quantiles"], np.float64)
        self.unfamiliar_pct = float(fam["unfamiliar_above_percentile"])
        self.unfamiliar_above = float(fam["thresholds"]["p99"])
        self.founder_onnx = Path(founder_onnx)
        self._session = None
        self._out = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------------------------------------ embedding
    def session(self):
        with self._lock:
            if self._session is None:
                from ..ort_session import ort_session
                from .extract import embedding_graph

                m, self._out = embedding_graph(self.founder_onnx)
                self._session = ort_session(m.SerializeToString(), threads=2)
        return self._session

    def embed(self, ecg) -> np.ndarray:
        """The 1024-value ECGFounder embedding of one ECG (raises ECGInputError if ECGFounder cannot read it)."""
        from .. import serving

        x = serving.ecgfounder(ecg)[0]
        s = self.session()
        outs = s.run([self._out], {s.get_inputs()[0].name: x.T[None].astype(np.float32)})
        return np.asarray(outs[0], np.float32).reshape(-1)

    # ------------------------------------------------------------------------------------------------ placement
    def quantised(self, emb: np.ndarray) -> np.ndarray:
        z = mapping.project(np.asarray(emb, np.float32)[None], self.pca)
        return mapping.quantise(z, self.scale, self.offset)

    def place_quantised(self, q: np.ndarray) -> dict:
        """Neighbours, position and familiarity of one int8 vector [1, 128] (what the browser would compute)."""
        zq = mapping.dequantise(np.asarray(q, np.int8).reshape(1, -1), self.scale, self.offset)
        d, i = mapping.knn(zq, self.z_lay, self.k)
        pos = mapping.place(d, i, self.coords_lay)[0]
        score = float(mapping.familiarity_score(zq, self.z_ref, self.k)[0])
        pct = float(mapping.percentile(np.array([score]), self.quantiles)[0])
        sup = self.meta["superclasses"]
        neighbours = []
        for dist, j in zip(d[0], i[0]):
            dom, sc = int(self.dominant[j]), int(self.superclass[j])
            neighbours.append({
                "ecg_id": int(self.ecg_id[j]), "fold": int(self.fold[j]), "distance": round(float(dist), 4),
                "dominant": self.codes[dom] if dom != 255 else None,
                "superclass": sup[sc] if sc != 255 else None,
                "labels": [c for c, on in zip(self.codes, self.labels[j]) if on]})
        return {
            "version": VERSION, "k": self.k, "glow": self.glow,
            "position": [round(float(v), 5) for v in pos],
            "neighbours": neighbours,
            "familiarity": {"score": round(score, 4), "percentile": round(pct, 2),
                            "unfamiliar": bool(score > self.unfamiliar_above),
                            "unfamiliar_above_percentile": self.unfamiliar_pct},
        }

    def __call__(self, ecg) -> dict:
        """place_quantised() of one ECG, plus "_vector": its int8 vector, where the normal twin's search starts (not for
        the response: api.main.reading_map leaves it out)."""
        q = self.quantised(self.embed(ecg))
        return {**self.place_quantised(q), "_vector": q}
