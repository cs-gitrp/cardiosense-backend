"""Single-lead beats: find them, build the classifier's inputs, and classify them (normal / atrial / ventricular extra).

The same functions build the inputs when the classifier is trained and tested (beats_train.py, on MIT-BIH and INCART)
and when a watch strip is read (watch/pipeline.py), so the test numbers describe exactly what a user gets.

Every strip is read on its own, as a watch records it (about 30 s): the training and test records are cut into
30 s strips and each strip goes through prepare() -> detect() -> beat_inputs() like an upload does.

  prepare      any rate -> MODEL_FS (250 Hz), 0.5-40 Hz band-pass, millivolts
  detect       R peaks (our QRS detector, measure._r_peaks: NeuroKit2), each moved to the largest deflection
               within 50 ms so that the training annotations and the detector put a beat at the same point
  beat_inputs  per beat: [2, 160] = the beat (0.256 s before R, 0.384 s after) and the strip's median beat, both
               centred and divided by the median beat's height (so lead and gain differences cancel), plus 5 rhythm
               numbers: RR before and after, each over the strip's median RR, and the three RRs in seconds.
               The median beat is the strip's dominant beat: a beat that differs from it, or comes early, stands out.

Classes follow the AAMI EC57 groups: N (normal, bundle branch block, escape), S (supraventricular ectopic: atrial,
aberrated atrial, nodal premature), V (ventricular ectopic, ventricular escape). Fusion (F) and unclassifiable (Q)
beats are not trained on; they are reported in the confusion matrix.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

MODEL_FS = 250
PRE, POST = 64, 96                    # samples at MODEL_FS around R: 0.256 s and 0.384 s
WIN = PRE + POST
STRIP_SECONDS = 30.0
REFINE_S = 0.05
CLASSES = ("N", "S", "V")
CLASS_NAMES = {"N": "normal beat", "S": "early beat from the upper chambers (atrial, PAC)",
               "V": "early beat from the lower chambers (ventricular, PVC)"}
# MIT-BIH / INCART beat annotation symbols -> AAMI EC57 class
AAMI = {**{s: "N" for s in "NLRejnB"}, **{s: "S" for s in "AaJS"}, **{s: "V" for s in "VEr"}, "F": "F",
        **{s: "Q" for s in "/fQ"}}  # n (supraventricular escape), B (bundle branch block), r (R-on-T): INCART
N_RR = 5


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(x: np.ndarray, fs: float) -> np.ndarray:
    """One lead in mV at fs -> MODEL_FS, band-passed 0.5-40 Hz. NaN (gaps) become 0 after the edges are held."""
    from fractions import Fraction

    from scipy.signal import butter, filtfilt, resample_poly

    x = np.asarray(x, np.float64).ravel()
    if not np.isfinite(x).all():
        ok = np.isfinite(x)
        if not ok.any():
            return np.zeros(int(round(len(x) * MODEL_FS / fs)))
        x = np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])
    if abs(fs - MODEL_FS) > 1e-6:
        fr = Fraction(MODEL_FS / float(fs)).limit_denominator(1000)
        x = resample_poly(x - x[0], fr.numerator, fr.denominator) + x[0]
    if len(x) < 30:
        return x - np.median(x)
    b, a = butter(2, [0.5, 40.0], btype="bandpass", fs=MODEL_FS)
    return filtfilt(b, a, x)


def refine_each(x: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Each R moved to the largest |deflection| from the local median within REFINE_S (same length and order)."""
    w = int(REFINE_S * MODEL_FS)
    r = np.clip(np.asarray(r, int), 0, max(len(x) - 1, 0))
    out = np.empty(len(r), int)
    for i, k in enumerate(r):
        a, b = max(0, k - w), min(len(x), k + w + 1)
        seg = x[a:b]
        out[i] = a + int(np.argmax(np.abs(seg - np.median(seg)))) if len(seg) else k
    return out


def refine(x: np.ndarray, r: np.ndarray) -> np.ndarray:
    """refine_each, sorted and unique (for detector output)."""
    return np.unique(refine_each(x, r))


def detect(x: np.ndarray) -> np.ndarray:
    """R peaks in a prepared strip (MODEL_FS). Empty if none can be found."""
    from .measure import _r_peaks

    if len(x) < 2 * MODEL_FS or np.ptp(x) < 1e-3:
        return np.array([], int)
    try:
        r = _r_peaks(x, MODEL_FS)
    except Exception:
        return np.array([], int)
    r = refine(x, r)
    if len(r) > 1:  # two marks on one beat: keep the larger
        keep = [0]
        for i in range(1, len(r)):
            if r[i] - r[keep[-1]] < 0.2 * MODEL_FS:
                if abs(x[r[i]]) > abs(x[r[keep[-1]]]):
                    keep[-1] = i
            else:
                keep.append(i)
        r = r[keep]
    return r


def beat_inputs(x: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Classifier inputs for the beats at r in one prepared strip: ([n, 2, WIN] float32, [n, N_RR] float32)."""
    r = np.asarray(r, int)
    n = len(r)
    if n == 0:
        return np.zeros((0, 2, WIN), np.float32), np.zeros((0, N_RR), np.float32)
    xp = np.pad(np.asarray(x, np.float64), (PRE, POST), mode="edge")
    idx = r[:, None] + np.arange(WIN)[None, :]  # r shifted by PRE in the padded signal
    beats = xp[idx]
    beats = beats - np.median(beats, axis=1, keepdims=True)
    template = np.median(beats, axis=0)
    scale = float(np.ptp(template))
    scale = scale if scale > 0.05 else max(float(np.median(np.ptp(beats, axis=1))), 0.05)
    out = np.empty((n, 2, WIN), np.float32)
    out[:, 0] = beats / scale
    out[:, 1] = template[None, :] / scale
    rr = np.diff(r) / MODEL_FS
    local = float(np.median(rr)) if len(rr) else 1.0
    local = local if local > 0 else 1.0
    pre = np.r_[local, rr]     # the first beat has no RR before it in the strip: the strip's median stands in
    post = np.r_[rr, local]
    feats = np.stack([pre / local, post / local, pre, post, np.full(n, local)], axis=1)
    return out, np.clip(feats, 0, 5).astype(np.float32)


def strips(n_samples: int, fs: float, seconds: float = STRIP_SECONDS) -> list[tuple[int, int]]:
    """Cut a long record into consecutive strips of `seconds` (the last one kept if at least half as long)."""
    step = int(round(seconds * fs))
    out = [(a, min(a + step, n_samples)) for a in range(0, n_samples, step)]
    if len(out) > 1 and out[-1][1] - out[-1][0] < step / 2:
        a, _ = out.pop()
        out[-1] = (out[-1][0], n_samples)
    return out


# ------------------------------------------------------------------------------------------------- the model

def build_net(n_classes: int = len(CLASSES)):
    """The beat network (PyTorch; imported only for training and the parity test)."""
    import torch
    import torch.nn as nn

    def block(i, o, k):
        return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU())

    class BeatNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(block(2, 16, 7), nn.MaxPool1d(2), block(16, 32, 5), nn.MaxPool1d(2),
                                      block(32, 64, 5), nn.MaxPool1d(2), block(64, 64, 3))
            self.rr = nn.Sequential(nn.Linear(N_RR, 16), nn.ReLU())
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128 + 16, 64), nn.ReLU(), nn.Dropout(0.3),
                                      nn.Linear(64, n_classes))

        def forward(self, beats, rr):
            h = self.conv(beats)
            h = torch.cat([h.mean(dim=2), h.amax(dim=2), self.rr(rr)], dim=1)
            return self.head(h)

    return BeatNet()


def build_ensemble(members: list):
    """Members' softmax probabilities averaged: the exported graph ([n,2,WIN], [n,N_RR]) -> [n, classes]."""
    import torch
    import torch.nn as nn

    class Ensemble(nn.Module):
        def __init__(self):
            super().__init__()
            self.members = nn.ModuleList(members)

        def forward(self, beats, rr):
            return torch.stack([torch.softmax(m(beats, rr), dim=1) for m in self.members]).mean(dim=0)

    return Ensemble().eval()


def export_onnx(ensemble, path: str | Path) -> None:
    import torch

    beats = torch.zeros(4, 2, WIN)
    rr = torch.ones(4, N_RR)
    torch.onnx.export(ensemble, (beats, rr), str(path), input_names=["beats", "rr"], output_names=["probabilities"],
                      dynamic_axes={"beats": {0: "n"}, "rr": {0: "n"}, "probabilities": {0: "n"}}, opset_version=17,
                      dynamo=False)


# ------------------------------------------------------------------------------------------------- serving

class BeatClassifier:
    """A beat-classifier bundle: bundle.json (classes, decision offsets, test numbers) and the ONNX file it names,
    checked against its SHA-256 on load, with one dummy run."""

    def __init__(self, bundle_dir: str | Path):
        self.dir = Path(bundle_dir)
        self.bundle = b = json.loads((self.dir / "bundle.json").read_text())
        f = self.dir / b["model"]["file"]
        if _sha256(f) != b["model"]["sha256"]:
            raise RuntimeError(f"{f} does not match its bundle.json (wrong or corrupted file, or a git LFS pointer)")
        if tuple(b["classes"]) != CLASSES or b["input"]["fs"] != MODEL_FS or b["input"]["window"] != [PRE, POST]:
            raise RuntimeError("the beat bundle was built for other inputs than this code builds")
        from .ort_session import ort_session

        self.session = ort_session(f, threads=1)
        self.offsets = np.asarray(b.get("decision", {}).get("log_offsets", [0.0] * len(CLASSES)), float)
        p = self.probabilities(np.zeros((2, 2, WIN), np.float32), np.ones((2, N_RR), np.float32))
        if p.shape != (2, len(CLASSES)):
            raise RuntimeError("the beat model gives the wrong output shape")

    def probabilities(self, beats: np.ndarray, rr: np.ndarray) -> np.ndarray:
        if len(beats) == 0:
            return np.zeros((0, len(CLASSES)))
        return self.session.run(None, {"beats": beats.astype(np.float32), "rr": rr.astype(np.float32)})[0]

    def decide(self, p: np.ndarray) -> np.ndarray:
        """Class index per beat: argmax of log p plus the offsets chosen on the training records (bundle.json)."""
        if len(p) == 0:
            return np.zeros(0, int)
        return np.argmax(np.log(np.clip(p, 1e-9, 1)) + self.offsets[None, :], axis=1)

    def classify(self, x: np.ndarray, r: np.ndarray) -> tuple[list[str], np.ndarray]:
        """Labels and probabilities for the beats at r in a prepared strip."""
        beats, rr = beat_inputs(x, r)
        p = self.probabilities(beats, rr)
        return [CLASSES[i] for i in self.decide(p)], p

    def info(self) -> dict:
        b = self.bundle
        return {k: b.get(k) for k in ("name", "version", "classes", "input", "train", "test", "decision",
                                      "limitations", "intended_use")}
