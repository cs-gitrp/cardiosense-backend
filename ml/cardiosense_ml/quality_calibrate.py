"""Set the quality gate's strictness from what actually hurts the model (PTB-XL fold 10).

For graded damage (white noise, mains hum, muscle-like high-frequency noise, baseline wander, leads off) at several
levels: the classifier's macro AUC and calibration on the damaged test fold, and the gate's verdicts on the same
records. A level is "harmful" if macro AUC drops by more than `harm_auc` (default 0.01) from clean. The gate
should refuse harmful levels and pass harmless ones; the report shows where it agrees and where it does not.
Signals are judged at 500 Hz (as uploaded) and classified at 100 Hz (as the model was trained).

Levels are amplitudes added at 500 Hz. The model sees them after the same anti-aliased 500 -> 100 Hz resampling the
API uses, which removes most energy above 50 Hz: white noise reaches it at about 0.43x, muscle-band noise mostly
not at all, and 50 Hz mains at 0-0.5x depending on the hum's phase (random per record). So "harmless to the model"
here means harmless after the API's own resampling, which is the path a real 500 Hz upload takes.
"""
from __future__ import annotations

import glob
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import metrics, plots, results
from .data.ptbxl import PTBXL
from .data.wfdb_lite import read_record
from .measure import quality

FS = 500
RECORD_HARM = 0.10  # a record's reading is "changed" if any statement's probability moves by more than this
GATE_SCORE = {"good": 0, "usable": 1, "unreadable": 2}
DAMAGE_LEVELS = {
    "white_noise_mV": [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5],
    "mains_50hz_mV": [0.05, 0.1, 0.3, 0.6],
    "emg_burst_mV": [0.05, 0.1, 0.2, 0.4],
    "wander_mV": [0.5, 1.0, 2.0, 4.0],
    "leads_off": [1, 2, 3, 6],
}


def damage(x: np.ndarray, kind: str, level: float, rng: np.random.Generator) -> np.ndarray:
    n = len(x)
    t = np.arange(n) / FS
    y = x.copy()
    if kind == "white_noise_mV":
        y = y + rng.normal(0, level, y.shape)
    elif kind == "mains_50hz_mV":
        y = y + level * np.sin(2 * np.pi * 50 * t + rng.uniform(0, 2 * np.pi))[:, None]
    elif kind == "emg_burst_mV":  # 20-150 Hz bursts over ~40% of the record
        from scipy.signal import butter, filtfilt

        b, a = butter(2, [20, 150], btype="band", fs=FS)
        burst = filtfilt(b, a, rng.normal(0, 1, y.shape), axis=0)
        burst = burst / (burst.std() + 1e-9) * level
        gate = (np.sin(2 * np.pi * 0.3 * t + rng.uniform(0, 6.28)) > 0.2).astype(float)[:, None]
        y = y + burst * gate
    elif kind == "wander_mV":
        y = y + level * np.sin(2 * np.pi * rng.uniform(0.15, 0.4) * t + rng.uniform(0, 6.28))[:, None]
    elif kind == "leads_off":
        y[:, rng.choice(12, int(level), replace=False)] = 0.0
    else:
        raise ValueError(kind)
    return y


def _case(args):
    path, kind, level, seed = args
    rng = np.random.default_rng(seed)
    x = read_record(path)[0][:5000].astype(np.float64)
    y = damage(x, kind, level, rng) if (kind, level) != ("white_noise_mV", 0.0) else x
    v = quality(y, FS)["verdict"]
    from scipy.signal import resample_poly

    x100 = resample_poly(y, 1, 5, axis=0)  # anti-aliased 500 -> 100 Hz
    return v, x100.astype(np.float32)


def highpass(x100: np.ndarray, cutoff: float = 0.5) -> np.ndarray:
    """Baseline-wander removal at 100 Hz (2nd-order Butterworth, zero phase) over the time axis of [n, T, 12]."""
    from scipy.signal import butter, filtfilt

    b, a = butter(2, cutoff, btype="high", fs=100)
    return filtfilt(b, a, x100, axis=1).astype(np.float32)


def run(run_dirs: list[Path], out: str, n_records: int | None = None, harm_auc: float = 0.01, workers: int = 4,
        name: str = "quality_gate_vs_model", with_highpass: bool = False) -> dict:
    """with_highpass: also score each damage level with a 0.5 Hz high-pass before the model, to see whether
    removing baseline wander undoes its harm, and what it costs on clean records."""
    from .evaluate import sigmoid
    from .infer import load_run, predict_logits

    out = Path(out)
    ds = PTBXL.load(Path(glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)[0]).parent)
    y_all, classes = ds.labels("superdiagnostic")
    test = y_all.index[ds.meta.loc[y_all.index, "strat_fold"].eq(10).values]
    if n_records:
        test = test[:n_records]
    paths = [str(ds.root / ds.meta.at[i, "filename_hr"]) for i in test]
    yt = y_all.loc[test].to_numpy()
    if not run_dirs:
        raise ValueError("no model runs given")
    if len({Path(d).name for d in run_dirs}) != len(run_dirs):
        raise ValueError("the same run was given twice")
    models = [load_run(d) for d in run_dirs]
    for (_, ck, _), d in zip(models, run_dirs):
        if ck["classes"] != list(classes):
            raise ValueError(f"{d}: model classes differ from the superdiagnostic task")
        if ck["config"]["arch"] == "ecgfounder" or ck["config"].get("masked"):
            raise ValueError(f"{d}: only plain 12-lead 100 Hz models are calibrated here")

    rows, per_record, p_clean = [], [], None
    cases = [("white_noise_mV", 0.0)] + [(k, l) for k, ls in DAMAGE_LEVELS.items() for l in ls if (k, l) != ("white_noise_mV", 0.0)]
    with ProcessPoolExecutor(workers) as pool:
        for kind, level in cases:
            res = list(pool.map(_case, [(p, kind, level, i) for i, p in enumerate(paths)], chunksize=16))
            verdicts = np.array([v for v, _ in res])
            x = np.stack([s for _, s in res])
            z = np.mean([predict_logits(m, ck, x, dev) for m, ck, dev in models], axis=0)
            p = sigmoid(z)
            if p_clean is None:
                p_clean = p
            harm = np.abs(p - p_clean).max(axis=1)  # per record: the largest change in any statement's probability
            harmed, refused, flagged = harm > RECORD_HARM, verdicts == "unreadable", verdicts != "good"
            frac = lambda a, m: float(a[m].mean()) if m.any() else None
            row = {"damage": kind, "level": level, "n": int(len(yt)),
                   "records_changed": float(harmed.mean()),
                   "refused_when_changed": frac(refused, harmed), "refused_when_unchanged": frac(refused, ~harmed),
                   "flagged_when_changed": frac(flagged, harmed), "flagged_when_unchanged": frac(flagged, ~harmed),
                   "macro_auc": metrics.macro_auc(yt, p),
                   "label_ece": float(np.mean([metrics.ece(yt[:, j], p[:, j]) for j in range(yt.shape[1])])),
                   "gate_refused": float((verdicts == "unreadable").mean()),
                   "gate_warned": float((verdicts == "usable").mean())}
            if with_highpass:
                ph = sigmoid(np.mean([predict_logits(m, ck, highpass(x), dev) for m, ck, dev in models], axis=0))
                row["macro_auc_highpass"] = metrics.macro_auc(yt, ph)
            rows.append(row)
            if (kind, level) != cases[0]:
                per_record += [(kind, level, i, v, float(h)) for i, (v, h) in enumerate(zip(verdicts, harm))]
            print(row, flush=True)
    clean = rows[0]["macro_auc"]
    for r in rows:
        r["auc_drop"] = clean - r["macro_auc"]
        if with_highpass:  # measured from the same clean, unfiltered baseline
            r["auc_drop_highpass"] = clean - r["macro_auc_highpass"]
        r["harmful"] = r["auc_drop"] > harm_auc
        # agreement: harmful levels should be refused, harmless ones should pass
        r["gate_agrees"] = (r["gate_refused"] >= 0.5) == r["harmful"]

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(DAMAGE_LEVELS), figsize=(4 * len(DAMAGE_LEVELS), 3.2))
    for ax, kind in zip(axes, DAMAGE_LEVELS):
        rs = [rows[0]] + [r for r in rows if r["damage"] == kind and r is not rows[0]]
        lv = [0 if r is rows[0] else r["level"] for r in rs]
        ax.plot(lv, [r["auc_drop"] for r in rs], "o-", label="AUC drop")
        if with_highpass:
            ax.plot(lv, [r["auc_drop_highpass"] for r in rs], "^:", color="C1", label="AUC drop, 0.5 Hz high-pass first")
        ax.axhline(harm_auc, ls="--", color="C3", lw=0.8)
        ax2 = ax.twinx()
        ax2.plot(lv, [r["gate_refused"] for r in rs], "s--", color="C2", label="gate refuses")
        ax2.set_ylim(-0.05, 1.05)
        ax.set(title=kind.replace("_", " "), xlabel="level", ylabel="macro AUC drop")
    fig.suptitle("What damage actually hurts the model, and what the quality gate refuses (PTB-XL fold 10)", y=1.04)
    fig.tight_layout()
    axes[0].legend(fontsize=7)
    plots._save(fig, out / "figures" / "quality", name.replace("quality_", ""))
    import pandas as pd
    from sklearn.metrics import roc_auc_score

    pr = pd.DataFrame(per_record, columns=["damage", "level", "record", "verdict", "harm"])
    out.mkdir(parents=True, exist_ok=True)
    pr.to_csv(out / f"{name}_per_record.csv", index=False)
    changed = (pr["harm"] > RECORD_HARM).to_numpy()
    gate = pr["verdict"].map(GATE_SCORE).to_numpy()
    per_record_summary = {
        "definition": f"a damaged record's reading changed: some statement's probability moved by > {RECORD_HARM}",
        "n": int(len(pr)), "changed": float(changed.mean()),
        "refused_when_changed": float((gate[changed] == 2).mean()) if changed.any() else None,
        "refused_when_unchanged": float((gate[~changed] == 2).mean()) if (~changed).any() else None,
        "gate_auc_for_change": float(roc_auc_score(changed, gate)) if 0 < changed.sum() < len(changed) else None,
    }
    report = {"model_runs": [Path(d).name for d in run_dirs], "task": "superdiagnostic", "harm_auc": harm_auc,
              "per_record": per_record_summary,
              "levels": "amplitudes added at 500 Hz, before the API's 500 -> 100 Hz resampling for the model",
              "clean_macro_auc": clean, "rows": rows,
              "gate_agreement": float(np.mean([r["gate_agrees"] for r in rows]))}
    results.write(out, name, report)
    return report
