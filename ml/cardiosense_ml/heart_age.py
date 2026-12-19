"""Heart age: the age an ECG looks typical for, shown as a 90% range (plan v2 feature 17, B3.7).

The rules were written down before any training, in the docstring of `ml/kaggle/job_heart_age.py` (18 Dec 2026).
In short: ECGFounder (the backbone the combined bundle serves) fine-tuned on CODE-15% (Brazil, Zenodo 4916206,
CC BY 4.0) to predict three age quantiles (5%, 50%, 95%) with the pinball loss; split by patient; the 90% range is
conformalized quantile regression (CQR, Romano et al. 2019) on a held-out calibration part; judged on a held-out test
part (coverage 90% +- 2 overall and by sex) and on PTB-XL fold 10 (Germany, other devices) as an external check.

This module holds what both the training job and the API use, so the two cannot drift apart:

  split_of          patient -> train / val / calib / test (a hash of the patient id: stable, no state)
  code15_signal     a CODE-15% tracing without its zero padding, or None if it is shorter than 10 s
  founder_input     the served ECGFounder input (serving.ecgfounder), with a faster but identical median filter
  AgeNet            ECGFounder with three outputs; quantiles cannot cross (q05 <= q50 <= q95 by construction)
  pinball, cqr_qhat, coverage_table   the loss, the conformal correction and the summaries
  HeartAge          the served model: one ONNX file, its conformal correction and its card (bundle.json)

Not a diagnosis: a gap between heart age and calendar age is a published marker of risk in groups of people, not a
finding about one person.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

TAUS = (0.05, 0.5, 0.95)
ALPHA = 0.10                    # 90% ranges
CENTER, SCALE = 50.0, 20.0      # the networks see (age - 50) / 20
MIN_TRAINED_AGE = 17            # the youngest age in CODE-15%
MIN_AGE = 16                    # CODE-15% ages 17-100; the model is not for children
SPLITS = (("train", 0.80), ("val", 0.85), ("calib", 0.90), ("test", 1.0))
CODE15_FS = 400.0
FOUNDER_FS, FOUNDER_SAMPLES = 500, 5000
INPUT_NAME = "ecg_500hz_preprocessed"
AGE_BANDS = ((16, 30), (30, 45), (45, 60), (60, 75), (75, 200))


def split_of(patient_id) -> str:
    """Every ECG of one patient lands in the same part. sha256 of "code15:<id>" read as a number in [0, 1)."""
    u = int(hashlib.sha256(f"code15:{int(patient_id)}".encode()).hexdigest()[:13], 16) / 16 ** 13
    return next(name for name, edge in SPLITS if u < edge)


def code15_signal(tracing: np.ndarray, fs: float = CODE15_FS, seconds: float = 10.0) -> np.ndarray | None:
    """CODE-15% tracings are [4096, 12] (DI, DII, DIII, aVR, aVL, aVF, V1-V6, mV) with the recording centred
    between zeros (7 s or 10 s recordings). Returns the recorded part, or None if it is shorter than `seconds`
    (ECGFounder reads exactly 10 s, as it is served)."""
    x = np.asarray(tracing, np.float64)
    rows = np.flatnonzero(np.abs(x).sum(1) > 0)
    if not len(rows):
        return None
    x = x[rows[0]: rows[-1] + 1]
    return x if len(x) >= int(round(seconds * fs)) else None


def _median_filter(x: np.ndarray, k: int) -> np.ndarray:
    """scipy.signal.medfilt(row, k) for every row (zero padding at both ends), 20x faster with bottleneck.
    Exact: both take the true median of the same k numbers (tests/test_heart_age.py checks equality)."""
    try:
        import bottleneck as bn
    except ImportError:
        from scipy.signal import medfilt

        return np.stack([medfilt(r, kernel_size=k) for r in x])
    h = k // 2
    return bn.move_median(np.pad(x, ((0, 0), (h, h))), k, axis=1)[:, 2 * h:]


def founder_preprocess(sig: np.ndarray, fs: int = FOUNDER_FS) -> np.ndarray:
    """data.prepare.ecgfounder_preprocess with the fast median filter: [time, leads] -> [time, leads] float32."""
    from scipy.signal import butter, filtfilt, iirnotch

    x = np.nan_to_num(sig.T.astype(np.float64))
    b, a = iirnotch(50, 30, fs)
    x = filtfilt(b, a, x, axis=1)
    b, a = butter(N=4, Wn=[0.67, 40], btype="bandpass", fs=fs)
    x = filtfilt(b, a, x, axis=1)
    k = int(0.4 * fs) + 1
    k += (k % 2 == 0)
    x = x - _median_filter(x, k)
    x = (x - x.mean()) / (x.std() + 1e-8)
    return x.T.astype(np.float32)


def founder_input(ecg) -> np.ndarray:
    """serving.ecgfounder(ecg)[0] (the combined bundle's ECGFounder input, [5000, 12]) computed faster. Same checks
    (all 12 leads, at least 10 s), same resampling, same filters."""
    from .io.ecg import ECGInputError, resample
    from .serving import FOUNDER_SECONDS

    if ecg.missing or not np.isfinite(ecg.signal).all():
        raise ECGInputError("This model needs all 12 leads recorded throughout.")
    if ecg.seconds < FOUNDER_SECONDS - 1e-6:
        raise ECGInputError(f"This model reads exactly {FOUNDER_SECONDS:g} s; the recording is {ecg.seconds:.1f} s.")
    x = resample(ecg, FOUNDER_FS)[:FOUNDER_SAMPLES]
    return founder_preprocess(x, FOUNDER_FS)


def code15_input(tracing: np.ndarray) -> np.ndarray | None:
    """A CODE-15% tracing as the served model would read it after upload, [12, 5000] float32; None if < 10 s."""
    from .io.ecg import ECG

    sig = code15_signal(tracing)
    if sig is None:
        return None
    return founder_input(ECG(signal=sig.astype(np.float32), fs=CODE15_FS, source="code15")).T.copy()


# --- model and loss (torch is imported only here, so the API does not need it) ---

def age_net(checkpoint: str | None = None):
    """ECGFounder (Net1D, the served architecture) with three outputs -> years [B, 3] = (q05, q50, q95).
    The middle output is the median; the outer two are the median minus / plus a softplus, so they never cross."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from .nn.models import ecgfounder

    class AgeNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = ecgfounder(3, checkpoint)

        def forward(self, x):  # x: [B, 12, 5000] from founder_input
            z = self.net(x)
            mid = z[:, 1]
            q = torch.stack([mid - F.softplus(z[:, 0]), mid, mid + F.softplus(z[:, 2])], dim=1)
            return CENTER + SCALE * q

    return AgeNet()


def pinball(pred_years, age_years):
    """Pinball loss summed over the three quantiles (mean over ECGs), in units of SCALE years (1.0 = 20 years)."""
    import torch

    taus = torch.tensor(TAUS, device=pred_years.device, dtype=pred_years.dtype)
    e = (age_years[:, None] - pred_years) / SCALE
    return torch.maximum(taus * e, (taus - 1) * e).sum(1).mean()


# --- conformal range and summaries (numpy) ---

def cqr_scores(q: np.ndarray, age: np.ndarray) -> np.ndarray:
    """Conformity score of CQR: how far the age falls outside [q05, q95] (negative when inside)."""
    return np.maximum(q[:, 0] - age, age - q[:, 2])


def cqr_qhat(q: np.ndarray, age: np.ndarray, alpha: float = ALPHA) -> float:
    """The ceil((n + 1)(1 - alpha))-th smallest score on the calibration part (split conformal, finite-sample)."""
    s = np.sort(cqr_scores(q, age))
    k = math.ceil((len(s) + 1) * (1 - alpha))
    if k > len(s):
        raise ValueError(f"{len(s)} calibration ECGs are too few for alpha={alpha}")
    return float(s[k - 1])


def ranges(q: np.ndarray, qhat: float) -> np.ndarray:
    """[n, 2] conformal 90% ranges, in years (not rounded, not clipped: the evaluation uses these)."""
    return np.stack([q[:, 0] - qhat, q[:, 2] + qhat], 1)


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def summary(age: np.ndarray, q: np.ndarray, qhat: float) -> dict:
    """Coverage (with a 95% Wilson interval), widths, the median's error and the heart-age gap (median - age)."""
    r = ranges(q, qhat)
    inside = (age >= r[:, 0]) & (age <= r[:, 1])
    gap = q[:, 1] - age
    n = int(len(age))
    if n == 0:
        return {"n": 0}
    return {"n": n, "coverage": float(inside.mean()), "coverage_ci95": wilson(int(inside.sum()), n),
            "width_mean": float((r[:, 1] - r[:, 0]).mean()), "width_median": float(np.median(r[:, 1] - r[:, 0])),
            "mae": float(np.abs(gap).mean()), "r": float(np.corrcoef(q[:, 1], age)[0, 1]) if n > 2 else None,
            "gap_mean": float(gap.mean()), "gap_sd": float(gap.std()),
            "gap_percentiles": {str(p): float(np.percentile(gap, p)) for p in (5, 25, 50, 75, 95)}}


def coverage_table(age: np.ndarray, q: np.ndarray, qhat: float, male: np.ndarray | None = None,
                   extra: dict | None = None) -> dict:
    """summary() overall, by sex, by age band and for any extra boolean masks (name -> mask)."""
    out = {"overall": summary(age, q, qhat)}
    if male is not None:
        out["by_sex"] = {"male": summary(age[male], q[male], qhat), "female": summary(age[~male], q[~male], qhat)}
    out["by_age"] = {f"{lo}-{hi - 1}" if hi < 200 else f"{lo}+": summary(age[(age >= lo) & (age < hi)],
                                                                         q[(age >= lo) & (age < hi)], qhat)
                     for lo, hi in AGE_BANDS}
    for name, m in (extra or {}).items():
        out[name] = summary(age[m], q[m], qhat)
    return out


def acceptance(test: dict, target: float = 1 - ALPHA, tol: float = 0.02) -> dict:
    """The pre-registered rule: coverage within target +- tol overall and for each sex (point estimates)."""
    parts = {"overall": test["overall"]["coverage"], "male": test["by_sex"]["male"]["coverage"],
             "female": test["by_sex"]["female"]["coverage"]}
    ok = {k: abs(v - target) <= tol + 1e-12 for k, v in parts.items()}
    return {"target": target, "tolerance": tol, "coverage": parts, "passed": ok, "all_passed": all(ok.values())}


# --- serving ---

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class HeartAge:
    """The served heart-age model (ml/registry/heart-age-v1): ONNX [1, 12, 5000] -> years (q05, q50, q95), plus the
    conformal correction from bundle.json. Refuses (ECGInputError) what ECGFounder cannot read."""

    def __init__(self, bundle_dir: str | Path, threads: int = 2):
        self.dir = Path(bundle_dir)
        self.bundle = json.loads((self.dir / "bundle.json").read_text())
        m = self.bundle["model"]
        path = self.dir / m["file"]
        if _sha256(path) != m["sha256"]:
            raise ValueError(f"{path} does not match its SHA-256 in bundle.json (a git LFS pointer?)")
        self.qhat = float(self.bundle["conformal"]["qhat_years"])
        self._path, self._threads, self._sess = path, threads, None
        import threading

        self._lock = threading.Lock()

    def session(self):
        with self._lock:  # called from the API's thread pool: one session, never two
            if self._sess is None:
                from .ort_session import ort_session

                self._sess = ort_session(self._path, threads=self._threads)
        return self._sess

    def quantiles(self, x: np.ndarray) -> np.ndarray:
        """x: [5000, 12] from founder_input -> [3] years (q05, q50, q95)."""
        return self.session().run(None, {INPUT_NAME: x.T[None].astype(np.float32)})[0][0]

    def for_age(self, age) -> dict | None:
        """What the test showed for people of this calendar age. Any age model pulls towards the middle of its
        training ages, so the young read older and the old read younger: the gap only means something next to the
        usual gap at that age."""
        if age is None or not MIN_AGE <= float(age) <= 110:
            return None
        for lo, hi in AGE_BANDS:
            if lo <= float(age) < hi:
                name = f"{lo}-{hi - 1}" if hi < 200 else f"{lo}+"
                t = self.bundle["results"]["test"].get("by_age", {}).get(name)
                return None if not t else {
                    "band": name, "coverage_test": t["coverage"], "usual_gap_years": t["gap_percentiles"]["50"],
                    "middle_90_gap_years": [t["gap_percentiles"]["5"], t["gap_percentiles"]["95"]], "n": t["n"]}
        return None

    def __call__(self, ecg) -> dict:
        age = getattr(ecg, "age", None)
        from .io.ecg import ECGInputError

        if age is not None and float(age) < MIN_TRAINED_AGE:
            raise ECGInputError(f"heart age is not for under-{MIN_TRAINED_AGE}s: the model never saw their ECGs")
        q = self.quantiles(founder_input(ecg))
        b = self.bundle
        external = [v["overall"]["coverage"] for v in b["results"].get("external", {}).values()
                    if "coverage" in v.get("overall", {})]
        lo, hi = q[0] - self.qhat, q[2] + self.qhat
        return {"estimate_years": max(MIN_AGE, int(math.floor(float(q[1]) + 0.5))),
                "interval_90": [max(MIN_AGE, math.floor(lo)), max(MIN_AGE, math.ceil(hi))],
                "calibrated_on": b["conformal"]["calibrated_on"],
                "coverage_test": b["results"]["test"]["overall"]["coverage"],
                "coverage_external": [min(external), max(external)] if external else None,
                "for_your_age": self.for_age(age),
                "model": {"name": b["name"], "version": b["version"]},
                "note": b["note"]}


NOTE = ("A range, not a diagnosis: the ages whose ECGs usually look like this one. A heart age above your age is a "
        "risk marker studied in large groups of people, not a finding about you; it moves with many things "
        "(medicines, the electrode placement, the device) and is not a reason to worry on its own.")

LIMITS = [
    "Trained on ECGs from Brazilian primary care (CODE-15%), ages 17-100: not for children or teenagers.",
    "Needs a full 12-lead ECG of at least 10 s (the same recordings the combined model reads).",
    "The 90% range is calibrated on held-out CODE-15% patients; on other hospitals and devices its coverage is what the "
    "external checks measured, not a guarantee.",
    "It leans towards middle age, like any age model: in the test, people of 75 and over read about 6 years too young "
    "(median) and people under 30 about 3 years too old. Compare a gap with the usual gap at that age.",
    "The range is wide (28 years on average in the test) because hearts of the same age differ a lot.",
    "A gap between heart age and calendar age is a population-level risk marker, not a diagnosis; it says nothing "
    "about any one disease.",
    "Not a medical device; research demonstration only.",
]


def make_bundle(results_json: str | Path, onnx_path: str | Path, out_dir: str | Path, version: str = "1.0.0") -> dict:
    """ml/registry/heart-age-v1 from the Kaggle job's results.json and heart_age.onnx. Refuses to build when the
    pre-registered acceptance failed (the product rule: heart age then stays off) or the file is not the one the job
    measured."""
    import shutil

    r = json.loads(Path(results_json).read_text())
    if not r["acceptance"]["all_passed"]:
        raise ValueError(f"acceptance failed, heart age stays off: {r['acceptance']['coverage']}")
    onnx_path, out = Path(onnx_path), Path(out_dir)
    sha = _sha256(onnx_path)
    if sha != r["export"]["sha256"]:
        raise ValueError("heart_age.onnx is not the file the job measured")
    out.mkdir(parents=True, exist_ok=True)
    if onnx_path.resolve() != (out / "heart_age.onnx").resolve():
        shutil.copy(onnx_path, out / "heart_age.onnx")

    bundle = {
        "name": "heart-age", "version": version, "task": "age", "created": r["created"],
        "model": {"file": "heart_age.onnx", "sha256": sha, "bytes": (out / "heart_age.onnx").stat().st_size,
                  "arch": "ecgfounder", "prep": "ecgfounder", "fs": FOUNDER_FS, "input": INPUT_NAME,
                  "input_shape": [1, 12, FOUNDER_SAMPLES], "output": "years [1, 3]: 5%, 50%, 95% quantiles",
                  "parity_max_abs_years": r["export"]["parity_max_abs_years"]},
        "input": {"leads": ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"],
                  "min_seconds": 10.0, "accepts_missing": False},
        "data": {"source": "CODE-15% (Ribeiro et al., Zenodo 4916206, CC BY 4.0), Brazilian primary care, ages 17-100",
                 "mirror": "kaggle ccf002/code-15-ecg-complete; exams.csv MD5 matches Zenodo, HDF5s checked by "
                           "structure (Zenodo lists MD5s of the zipped parts only)",
                 "split": "by patient: 80% train, 5% validation, 5% calibration, 10% test",
                 "used": r["data"], "pretrained_from": "PKUDigitalHealth/ECGFounder (10M ECGs)"},
        "conformal": {"method": "CQR (conformalized quantile regression), one correction for everyone",
                      "alpha": r["conformal"]["alpha"], "qhat_years": r["conformal"]["qhat_years"],
                      "n_calib": r["conformal"]["n_calib"],
                      "calibrated_on": f"{r['conformal']['n_calib']:,} held-out CODE-15% ECGs (Brazil)"},
        "results": {"test": r["test"], "acceptance": r["acceptance"],
                    "external": r.get("external", {}),
                    "comparison_absolute_residual": r["comparison_absolute_residual"],
                    "reference_nn_predicted_age_mae_test": r["reference_nn_predicted_age_mae_test"]},
        "note": NOTE,
        "card": {"what": "The age range whose ECGs usually look like this one (90% range).", "limits": LIMITS,
                 "preregistered": "ml/kaggle/job_heart_age.py docstring (18 Dec 2026)"},
        "intended_use": "Research demonstration, not a medical device, not for clinical use.",
    }
    (out / "bundle.json").write_text(json.dumps(bundle, indent=1))
    return bundle
