"""Train and test the beat classifier (beats.py) by the AAMI inter-patient protocol, and build its bundle.

Protocol (de Chazal, O'Dwyer and Reilly, IEEE TBME 2004): MIT-BIH Arrhythmia records split by patient into DS1
(training) and DS2 (test); the four paced records are left out. Nothing about DS2 is used to choose anything:
  * 3 members, each trained on two thirds of the DS1 records and stopped early on the other third (records split so
    that the atrial and ventricular extra beats are spread across thirds);
  * per-class decision offsets chosen on those out-of-fold DS1 predictions (best mean F1 of S and V);
  * the served variant ("both": every MIT-BIH lead as a separate single-lead example, because watches record lead I,
    which MIT-BIH does not have) was fixed before any test number; "mlii" (MLII only) is reported as an ablation.
Tests: DS2 lead MLII at the reference beat positions (the standard AAMI numbers), the same through our own beat
detector (end to end, beats matched within 150 ms as in EC57), DS2 resampled to 512 Hz first (a watch's rate), and
INCART (St Petersburg, 75 records, 257 Hz) leads I and II as an external test. Each record is cut into 30 s strips
read on their own, as a watch records them.

Sensitivity and positive predictivity per class, 95% CIs by resampling records (beats of one person are not
independent). Strict counting: a fusion (F) or unclassifiable (Q) beat called V or S counts against positive
predictivity.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import beats as B

DS1 = (101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230)
DS2 = (100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234)
PACED = (102, 104, 107, 217)
TRUE = ("N", "S", "V", "F", "Q")
MATCH_S = 0.15


# ------------------------------------------------------------------------------------------------- data

def load_record(path: str | Path, lead: str | int):
    """(signal mV, fs, annotation samples, symbols) for one WFDB record and lead (name, or channel index)."""
    import wfdb

    rec = wfdb.rdrecord(str(path))
    names = [n.strip() for n in rec.sig_name]
    j = lead if isinstance(lead, int) else names.index(lead)
    ann = wfdb.rdann(str(path), "atr")
    return rec.p_signal[:, j].astype(np.float64), float(rec.fs), np.asarray(ann.sample, int), list(ann.symbol)


def record_examples(x, fs, ann_sample, ann_symbol, record, detector: bool = False) -> dict:
    """Cut one record into 30 s strips and build each strip's beat inputs as an upload would be.

    detector=False: inputs at the reference beats (labels AAMI classes). detector=True: inputs at our detector's beats;
    each is labelled with the reference beat within MATCH_S (or "-" for a false detection) and the reference beats
    nobody found are counted in "missed" (by class)."""
    keep = [i for i, s in enumerate(ann_symbol) if s in B.AAMI]
    pos = np.asarray(ann_sample, int)[keep]
    lab = np.array([B.AAMI[ann_symbol[i]] for i in keep])
    X, R, Y, S = [], [], [], []
    missed = {c: 0 for c in TRUE}
    for si, (a, b) in enumerate(B.strips(len(x), fs)):
        inside = (pos >= a) & (pos < b)
        xp = B.prepare(x[a:b], fs)
        ref = np.round((pos[inside] - a) * B.MODEL_FS / fs).astype(int)
        ref_lab = lab[inside]
        if detector:
            r = B.detect(xp)
            y = np.full(len(r), "-", dtype="<U1")
            used = np.zeros(len(ref), bool)
            for k, rk in enumerate(r):
                if len(ref):
                    d = np.abs(ref - rk)
                    d[used] = 10 ** 9
                    m = int(np.argmin(d))
                    if d[m] <= MATCH_S * B.MODEL_FS:
                        y[k], used[m] = ref_lab[m], True
            for c in ref_lab[~used]:
                missed[str(c)] += 1
        else:
            if not len(ref):
                continue
            r, y = B.refine_each(xp, ref), ref_lab
        if not len(r):
            continue
        bx, rr = B.beat_inputs(xp, r)
        X.append(bx)
        R.append(rr)
        Y.append(np.asarray(y))
        S.append(np.full(len(r), si))
    if not X:
        return {"X": np.zeros((0, 2, B.WIN), np.float32), "R": np.zeros((0, B.N_RR), np.float32),
                "y": np.zeros(0, "<U1"), "record": np.zeros(0, "<U8"), "missed": missed}
    y = np.concatenate(Y)
    return {"X": np.concatenate(X), "R": np.concatenate(R), "y": y, "record": np.full(len(y), str(record)),
            "missed": missed}


def concat(parts: list[dict]) -> dict:
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("X", "R", "y", "record")}
    out["missed"] = {c: sum(p["missed"][c] for p in parts) for c in TRUE}
    return out


def fold_records(per_record: dict[str, dict], k: int = 3) -> list[list[str]]:
    """Split records into k groups spreading S, then V beats (greedy, deterministic)."""
    count = lambda r, c: int((per_record[r]["y"] == c).sum())
    order = sorted(per_record, key=lambda r: (-count(r, "S"), -count(r, "V"), r))
    folds = [[] for _ in range(k)]
    tot = [[0, 0, 0] for _ in range(k)]
    for r in order:
        f = min(range(k), key=lambda i: (tot[i][0], tot[i][1], tot[i][2]))
        folds[f].append(r)
        tot[f][0] += count(r, "S")
        tot[f][1] += count(r, "V")
        tot[f][2] += len(per_record[r]["y"])
    return [sorted(f) for f in folds]


# ------------------------------------------------------------------------------------------------- training

def _augment(bx, rr, g):
    import torch

    n = bx.shape[0]
    bx = bx.clone()
    scale = 0.8 + 0.4 * torch.rand(n, 1, generator=g)
    bx[:, 0] = bx[:, 0] * scale
    t = torch.linspace(-1, 1, bx.shape[2])
    bx[:, 0] += (0.1 * (torch.rand(n, 1, generator=g) - 0.5)) * t[None, :]
    bx[:, 0] += torch.randn(bx[:, 0].shape, generator=g) * (0.05 * torch.rand(n, 1, generator=g))
    shift = int(torch.randint(-3, 4, (1,), generator=g))
    if shift:
        bx[:, 0] = torch.roll(bx[:, 0], shift, dims=1)
    rr = rr * (0.97 + 0.06 * torch.rand(rr.shape, generator=g))
    return bx, rr


def _f1(y, p, c):
    tp = int(((y == c) & (p == c)).sum())
    fp = int(((y != c) & (p == c)).sum())
    fn = int(((y == c) & (p != c)).sum())
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def train_member(train: dict, val: dict, seed: int, epochs: int = 30, batch: int = 512, device: str = "cpu",
                 log=print):
    """One BeatNet on train (N/S/V beats), the epoch with the best mean F1(S, V) on val kept."""
    import torch

    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    ci = {c: i for i, c in enumerate(B.CLASSES)}
    m_tr = np.isin(train["y"], B.CLASSES)
    Xt = torch.tensor(train["X"][m_tr])
    Rt = torch.tensor(train["R"][m_tr])
    yt = torch.tensor([ci[c] for c in train["y"][m_tr]])
    m_va = np.isin(val["y"], B.CLASSES)
    yv = np.array([ci[c] for c in val["y"][m_va]])
    counts = np.bincount(yt.numpy(), minlength=len(B.CLASSES)).astype(float)
    w = torch.tensor((counts.sum() / np.maximum(counts, 1)) ** 0.5, dtype=torch.float32)
    net = B.build_net().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = torch.nn.CrossEntropyLoss(weight=w.to(device))
    best, best_state = -1.0, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(yt), generator=g)
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            bx, rr = _augment(Xt[idx], Rt[idx], g)
            opt.zero_grad()
            loss = lossf(net(bx.to(device), rr.to(device)), yt[idx].to(device))
            loss.backward()
            opt.step()
        sched.step()
        p = predict([net], val["X"][m_va], val["R"][m_va], device).argmax(1)
        score = (_f1(yv, p, 1) + _f1(yv, p, 2)) / 2
        log(f"  seed {seed} epoch {ep + 1}: val mean F1(S,V) {score:.3f}")
        if score > best:
            best = score
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net.cpu().eval(), best


def predict(members, X, R, device="cpu", batch=4096) -> np.ndarray:
    import torch

    out = []
    with torch.no_grad():
        for m in members:
            m.eval()
        for i in range(0, len(X), batch):
            bx = torch.tensor(X[i:i + batch]).to(device)
            rr = torch.tensor(R[i:i + batch]).to(device)
            out.append(torch.stack([torch.softmax(m.to(device)(bx, rr), 1) for m in members]).mean(0).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(B.CLASSES)))


def choose_offsets(y: np.ndarray, p: np.ndarray, grid=np.arange(-3, 3.01, 0.25)) -> tuple[list[float], float]:
    """Log-probability offsets for S and V (N fixed at 0) maximising mean F1(S, V) on out-of-fold predictions."""
    ci = {c: i for i, c in enumerate(B.CLASSES)}
    yi = np.array([ci.get(c, -1) for c in y])
    lp = np.log(np.clip(p, 1e-9, 1))
    best = (-1.0, 0.0, 0.0)
    for s in grid:
        for v in grid:
            d = np.argmax(lp + np.array([0, s, v]), axis=1)
            f = (_f1(yi, d, 1) + _f1(yi, d, 2)) / 2
            if f > best[0] + 1e-12:
                best = (f, float(s), float(v))
    return [0.0, best[1], best[2]], best[0]


# ------------------------------------------------------------------------------------------------- statistics

def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rows = list(TRUE) + (["-"] if (y_true == "-").any() else [])
    return {t: {p: int(((y_true == t) & (y_pred == p)).sum()) for p in B.CLASSES} for t in rows}


def class_stats(y_true, y_pred, c: str, missed: int = 0) -> dict:
    """Se = TP / (all true c, missed by the detector included); +P = TP / (all called c). Strict: F, Q, and false
    detections called c count against +P."""
    tp = int(((y_true == c) & (y_pred == c)).sum())
    pos = int((y_true == c).sum()) + missed
    called = int((y_pred == c).sum())
    return {"se": tp / pos if pos else None, "ppv": tp / called if called else None, "tp": tp, "true": pos,
            "called": called}


def evaluate(y_true, y_pred, record, missed: dict | None = None, n_boot: int = 1000, seed: int = 0) -> dict:
    """Per-class Se/+P with record-resampling 95% CIs, the confusion matrix, and counts."""
    y_true, y_pred, record = map(np.asarray, (y_true, y_pred, record))
    missed = missed or {}
    out = {"beats": int(len(y_true)), "records": int(len(np.unique(record))), "confusion": confusion(y_true, y_pred),
           "missed_by_detector": {k: v for k, v in missed.items() if v} or None, "classes": {}}
    recs = np.unique(record)
    by = {r: np.flatnonzero(record == r) for r in recs}
    rng = np.random.default_rng(seed)
    boots = {c: {"se": [], "ppv": []} for c in B.CLASSES}
    for _ in range(n_boot):
        idx = np.concatenate([by[r] for r in rng.choice(recs, len(recs))])
        for c in B.CLASSES:
            s = class_stats(y_true[idx], y_pred[idx], c)  # detector misses are not resampled: CI on matched beats
            for k in ("se", "ppv"):
                if s[k] is not None:
                    boots[c][k].append(s[k])
    for c in B.CLASSES:
        s = class_stats(y_true, y_pred, c, missed.get(c, 0))
        for k in ("se", "ppv"):
            b = boots[c][k]
            s[f"{k}_ci95"] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if len(b) > 10 else None
        out["classes"][c] = s
    acc = (y_true == y_pred)[np.isin(y_true, B.CLASSES)]
    out["accuracy_nsv"] = float(acc.mean()) if len(acc) else None
    return out


# ------------------------------------------------------------------------------------------------- bundle

def make_bundle(members, offsets, out_dir: str | Path, *, parity: tuple[np.ndarray, np.ndarray], train: dict,
                test: dict, name: str = "beats-mitbih", version: str = "1.0.0", created: str = "") -> dict:
    """ONNX of the members' averaged probabilities + members.pt + parity beats + bundle.json (SHA-256 of each)."""
    import torch

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ens = B.build_ensemble(members)
    B.export_onnx(ens, out / "beats.onnx")
    torch.save([m.state_dict() for m in members], out / "members.pt")
    bx, rr = parity
    with torch.no_grad():
        p_torch = ens(torch.tensor(bx), torch.tensor(rr)).numpy()
    np.savez_compressed(out / "parity.npz", beats=bx, rr=rr, probabilities=p_torch)
    from .ort_session import ort_session

    s = ort_session(out / "beats.onnx", threads=1)
    p_onnx = s.run(None, {"beats": bx, "rr": rr})[0]
    diff = float(np.abs(p_onnx - p_torch).max())
    if diff > 1e-4:
        raise RuntimeError(f"ONNX and PyTorch disagree by {diff}")
    files = {k: {"file": f, "sha256": B._sha256(out / f), "bytes": (out / f).stat().st_size}
             for k, f in (("model", "beats.onnx"), ("members", "members.pt"), ("parity", "parity.npz"))}
    bundle = {
        "name": name, "version": version, "created": created, "task": "beat classes (AAMI N / S / V), single lead",
        "classes": list(B.CLASSES), "class_names": B.CLASS_NAMES,
        "input": {"fs": B.MODEL_FS, "window": [B.PRE, B.POST], "strip_seconds": B.STRIP_SECONDS,
                  "built_by": "cardiosense_ml.beats.prepare / detect / beat_inputs", "rr_features": B.N_RR},
        **files, "parity_max_abs_diff": diff,
        "decision": {"log_offsets": [float(o) for o in offsets],
                     "rule": "argmax(log p + offsets); offsets chosen on out-of-fold DS1 predictions (mean F1 of S, V)"},
        "train": train, "test": test,
        "limitations": [
            "Trained on MIT-BIH (47 people, 1975-1979, Holter leads MLII and V1/V2/V4/V5); watches record lead I, "
            "which MIT-BIH does not have. Its lead I numbers come from INCART only.",
            "One lead only: no P-wave comparison across leads, so atrial extra beats are found mostly from timing "
            "(how early) and are missed when they come barely early.",
            "Fusion beats, paced beats and aberrated conduction are rare in training: they are often misread.",
            "Judges each beat against the strip's own dominant beat: in a strip where most beats are extra beats "
            "(bigeminy) the dominant beat may be the wrong reference.",
        ],
        "intended_use": "Research demonstration. Not a medical device; every result must be read by a qualified "
                        "clinician.",
    }
    (out / "bundle.json").write_text(json.dumps(bundle, indent=1))
    return bundle


# ------------------------------------------------------------------------------------------------- the whole job

def _mitbih_leads(path) -> list[str]:
    import wfdb

    return [n.strip() for n in wfdb.rdheader(str(path)).sig_name]


def run(mitdb: str | Path, out: str | Path, incartdb: str | Path | None = None, *, epochs: int = 30,
        device: str = "cpu", records: tuple[tuple[int, ...], tuple[int, ...]] = (DS1, DS2), n_boot: int = 1000,
        created: str = "", log=print) -> dict:
    """Train both variants, choose offsets on DS1 out of fold, test on DS2 (+ INCART), build the served bundle."""
    from scipy.signal import resample_poly

    from . import results

    mitdb, out = Path(mitdb), Path(out)
    ds1, ds2 = records
    data = {"mlii": {}, "both": {}}
    for r in ds1:
        leads = _mitbih_leads(mitdb / str(r))
        parts = []
        for li, lead in enumerate(leads):
            ex = record_examples(*load_record(mitdb / str(r), li), record=str(r))
            parts.append(ex)
            if lead == "MLII":
                data["mlii"][str(r)] = ex
        data["both"][str(r)] = concat(parts)
        log(f"DS1 {r}: leads {leads}, beats {len(parts[0]['y'])}")
    folds = fold_records(data["mlii"])
    log(f"DS1 folds: {folds}")

    report = {"protocol": __doc__.strip().split("\n\n")[1], "ds1": list(ds1), "ds2": list(ds2),
              "paced_excluded": list(PACED), "folds": folds, "variants": {}, "served_variant": "both"}
    served = None
    for variant in ("both", "mlii"):
        per = data[variant]
        members, oof_y, oof_p, val_scores = [], [], [], []
        for k, val_recs in enumerate(folds):
            tr = concat([per[r] for r in per if r not in val_recs])
            va = concat([per[r] for r in val_recs])
            log(f"[{variant}] member {k}: train {len(tr['y'])} beats, val {len(va['y'])} beats")
            net, score = train_member(tr, va, seed=k, epochs=epochs, device=device, log=log)
            members.append(net)
            val_scores.append(score)
            # out-of-fold predictions on the MLII lead of the held-out records (what the offsets are chosen for)
            vm = concat([data["mlii"][r] for r in val_recs])
            oof_y.append(vm["y"])
            oof_p.append(predict([net], vm["X"], vm["R"], device))
        oof_y, oof_p = np.concatenate(oof_y), np.concatenate(oof_p)
        offsets, oof_f1 = choose_offsets(oof_y, oof_p)
        log(f"[{variant}] offsets {offsets} (out-of-fold mean F1 S,V {oof_f1:.3f})")
        decide = lambda p: np.array(B.CLASSES)[np.argmax(np.log(np.clip(p, 1e-9, 1)) + np.array(offsets), axis=1)]
        oof_eval = evaluate(oof_y, decide(oof_p), np.zeros(len(oof_y)), n_boot=0)
        tests = {}

        def test(name, parts):
            d = concat(parts)
            p = predict(members, d["X"], d["R"], device)
            tests[name] = evaluate(d["y"], decide(p), d["record"], d["missed"], n_boot=n_boot)
            c = tests[name]["classes"]
            log(f"[{variant}] {name}: S Se {c['S']['se']} +P {c['S']['ppv']} | V Se {c['V']['se']} +P {c['V']['ppv']}")
            return d

        ds2_parts, det_parts, up_parts, other_parts = [], [], [], []
        for r in ds2:
            leads = _mitbih_leads(mitdb / str(r))
            x, fs, s, sym = load_record(mitdb / str(r), "MLII")
            ds2_parts.append(record_examples(x, fs, s, sym, record=str(r)))
            det_parts.append(record_examples(x, fs, s, sym, record=str(r), detector=True))
            x512 = resample_poly(x, 512, 360)
            up_parts.append(record_examples(x512, 512.0, np.round(np.asarray(s) * 512 / 360).astype(int), sym,
                                            record=str(r)))
            other = [i for i, l in enumerate(leads) if l != "MLII"]
            if other:
                other_parts.append(record_examples(*load_record(mitdb / str(r), other[0]), record=str(r)))
        ds2_ref = test("mitbih_ds2_mlii", ds2_parts)
        test("mitbih_ds2_mlii_our_detector", det_parts)
        test("mitbih_ds2_mlii_at_512hz", up_parts)
        test("mitbih_ds2_second_lead", other_parts)
        if incartdb is not None and Path(incartdb).exists():
            names = sorted(p.stem for p in Path(incartdb).glob("I*.hea"))
            for lead in ("I", "II"):
                parts, det = [], []
                for nm in names:
                    try:
                        rec = load_record(Path(incartdb) / nm, lead)
                    except Exception as e:  # a damaged record is reported, never silently dropped
                        log(f"INCART {nm} lead {lead}: {e}")
                        continue
                    parts.append(record_examples(*rec, record=nm))
                    if lead == "I":
                        det.append(record_examples(*rec, record=nm, detector=True))
                test(f"incart_lead_{lead}", parts)
                if det:
                    test("incart_lead_I_our_detector", det)
        report["variants"][variant] = {"offsets": offsets, "val_mean_f1_sv": val_scores, "oof_mean_f1_sv": oof_f1,
                                       "oof_ds1_mlii": oof_eval, "test": tests}
        if variant == report["served_variant"]:
            rng = np.random.default_rng(0)
            pick = np.concatenate([rng.choice(np.flatnonzero(ds2_ref["y"] == c), min(16, int((ds2_ref["y"] == c).sum())),
                                              replace=False) for c in B.CLASSES])
            served = (members, offsets, (ds2_ref["X"][pick], ds2_ref["R"][pick]), tests, oof_f1)
    members, offsets, parity, tests, oof_f1 = served
    bundle = make_bundle(members, offsets, out / "bundle" / "beats-mitbih-v1", parity=parity, created=created,
                         train={"data": "MIT-BIH Arrhythmia DS1 (22 records), every lead as a single-lead example",
                                "members": len(members), "epochs": epochs, "oof_mean_f1_sv": oof_f1},
                         test={k: {kk: v[kk] for kk in ("beats", "records", "classes", "confusion",
                                                         "missed_by_detector", "accuracy_nsv")}
                               for k, v in tests.items()})
    report["bundle_sha256"] = bundle["model"]["sha256"]
    results.write(out / "results", "beats_mitbih", report)
    return report
