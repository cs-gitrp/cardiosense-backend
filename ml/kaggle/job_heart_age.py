"""Kaggle GPU job (T4 x2): heart age. ECGFounder fine-tuned on CODE-15% for age quantiles, conformal 90% ranges.

PRE-REGISTRATION (written 18 Dec 2026, before any training or look at CODE-15% signals; not changed after results)
===============================================================================================================

Data
  CODE-15% (Ribeiro et al., Zenodo 4916206, CC BY 4.0), Kaggle mirror ccf002/code-15-ecg-complete: 345,779 exams of
  233,770 patients, Brazilian primary care (Telehealth Network of Minas Gerais), 400 Hz, ages 17-100.
  Integrity: exams.csv must match Zenodo's published MD5 (0107516d3f63864498fb77d15799cc95). Zenodo publishes MD5s
  of the zipped HDF5 parts only, and the mirror holds the unzipped HDF5s, so each HDF5 is checked by structure: shape
  [n, 4096, 12] float32, its exam_id list equal to the exams of exams.csv that name it (as a set), file size equal
  to n x 4096 x 12 x 4 bytes plus overhead under 1 MB. Any failure stops the job.
  Used ECGs: age >= 16 and a recorded part of at least 10 s (ECGFounder is served on exactly 10 s; CODE-15% also
  has 7 s recordings, which are excluded, and their share is reported).
  Split by patient (cardiosense_ml.heart_age.split_of: sha256 of the patient id): 80% train, 5% validation (choice
  of checkpoint only), 5% calibration (conformal correction only), 10% test (read once, at the end).

Model
  ECGFounder's Net1D (the backbone the combined bundle serves, same input: serving.ecgfounder's 10 s, 500 Hz,
  ECGFounder preprocessing), initialised from the public pretrained checkpoint (PKUDigitalHealth/ECGFounder, 10M
  ECGs), fully fine-tuned with three outputs: the 5%, 50% and 95% age quantiles (non-crossing by construction).
  Why fine-tune rather than a head on frozen embeddings: the served embedding was tuned for 71 PTB-XL statements, not
  age, and end-to-end training is what the ECG-age literature (Attia 2019, Lima 2021) found works; 270k training
  ECGs are plenty for it. Why the pretrained checkpoint and not the PTB-XL-tuned served weights: the same network,
  but its 10M-ECG pretraining is broader than 17k PTB-XL records, and the served weights exist only as ONNX.
  Training: pinball loss (sum over the three quantiles, target (age - 50) / 20), AdamW (lr 3e-4, weight decay 1e-4),
  500 warm-up steps then cosine decay, batch 64 (32 per T4), fp16 autocast, as many steps as fit in 7 hours of
  training (capped at 3 epochs); checkpoint chosen by validation pinball loss (5,000 fixed validation ECGs,
  evaluated 8 times).
  Point estimate = the 50% quantile. Heart-age gap = point estimate - calendar age.

The 90% range
  Conformalized quantile regression (CQR, Romano et al. 2019): score = max(q05 - age, age - q95) on the calibration
  part; qhat = the ceil((n + 1) x 0.9)-th smallest score; range = [q05 - qhat, q95 + qhat]. One qhat for everyone
  (sex is not known for most uploads, so no per-sex correction). A plain absolute-residual split-conformal range
  (|age - q50|) is reported next to it for comparison only.

Acceptance (on the CODE-15% test part, read once)
  Coverage of the 90% range within 90% +- 2 (88-92%) overall, for men and for women (point estimates).
  Reported, not targets: MAE of the point estimate; the heart-age-gap distribution (mean, SD, percentiles); coverage
  and width by age band (16-29, 30-44, 45-59, 60-74, 75+); MAE among ECGs read as normal (normal_ecg); the
  CODE-15% file's own nn_predicted_age (Lima et al. 2021) MAE on the same test ECGs, for reference only (that model
  was trained on the full CODE data, which may include these patients).
External checks (reported honestly whether they pass or fail; not used for any choice)
  PTB-XL fold 10 (Germany, Schiller devices, ages 16-89; PTB-XL hides ages over 89): coverage overall and by sex,
  MAE, gap. Secondary: up to 3,000 random records each of Georgia (USA) and Ningbo (China) with age >= 16 and at
  least 10 s.
Product rule: the API shows the range (rounded outwards, floored at 16) as the main thing; the bundle is shipped only
  if the CODE-15% acceptance passes. If it fails, the result is still reported (FINDINGS) and heart age stays off.

AMENDMENT (18 Dec 2026, after a 0.12-hour smoke run that checked the pipeline end to end; its model was not
  used for anything, but note that it did read the test part once, with a barely trained model):
  - Only 38% of CODE-15% recordings are 10 s long (the rest are 7 s), so about 105k training ECGs, not 276k. The
    step plan now counts the 10-s recordings (found from where the zero padding ends, before training) so that the
    cosine schedule ends where training ends, and the cap becomes 10 epochs of those ECGs (3 epochs of 105k would be
    46 minutes of a 7-hour budget). Nothing else changes: same model, loss, checkpoint rule, conformal method,
    acceptance targets.
  - The Ningbo folder is not in the attached Shaoxing/Ningbo mirror; Chapman-Shaoxing (China) from the same mirror
    is used as the second secondary external set (Ningbo too, if found).

Outputs (/kaggle/working/heart_age): heart_age.onnx (+ parity against PyTorch), results.json, predictions_*.npz.
"""
# %% Setup
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bottleneck", "onnx", "onnxruntime", "onnxscript",
                "h5py"], check=True)
CODE = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0]))
sys.path.insert(0, CODE)
OUT = Path("/kaggle/working/heart_age")
OUT.mkdir(parents=True, exist_ok=True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from cardiosense_ml import heart_age as H  # noqa: E402
from cardiosense_ml.runner import fetch_ecgfounder  # noqa: E402

TRAIN_HOURS = float(os.environ.get("HA_TRAIN_HOURS", "7.0"))
MAX_EPOCHS, BATCH, LR, WD, WARMUP, N_VAL, N_EVALS = 10, 64, 3e-4, 1e-4, 500, 5000, 8
print("code build:", open(os.path.join(CODE, "cardiosense_ml", "BUILD")).read().strip(),
      "| CPUs", os.cpu_count(), "| GPUs", torch.cuda.device_count(), [torch.cuda.get_device_name(i)
                                                                     for i in range(torch.cuda.device_count())])
import bottleneck  # noqa: E402,F401  (the fast median filter must be the one in use)


def one(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    return Path(hits[0]) if hits else None


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# %% CODE-15%: integrity checks (exams.csv against Zenodo's MD5, every HDF5 by structure)
import h5py  # noqa: E402

csv = one("exams.csv")
assert csv is not None, "CODE-15% is not attached"
ROOT = csv.parent
integrity = {"exams.csv_md5": md5(csv), "zenodo_md5": "0107516d3f63864498fb77d15799cc95"}
assert integrity["exams.csv_md5"] == integrity["zenodo_md5"], integrity
ex = pd.read_csv(csv)
FILES = {}
for name, grp in ex.groupby("trace_file"):
    p = one(name)
    assert p is not None, f"{name} missing"
    with h5py.File(p, "r") as f:
        ids = np.asarray(f["exam_id"][:])
        shape, dtype = f["tracings"].shape, f["tracings"].dtype
    real = ids[ids != 0]
    n = shape[0]
    over = p.stat().st_size - n * 4096 * 12 * 4
    ok = (shape[1:] == (4096, 12) and dtype == np.float32 and set(real.tolist()) == set(grp.exam_id.tolist())
          and len(real) == len(grp) and 0 <= over < 1_000_000)
    integrity[name] = {"n": int(n), "exams": int(len(grp)), "bytes": p.stat().st_size, "ok": bool(ok)}
    assert ok, (name, integrity[name])
    FILES[name] = {"path": str(p), "row": {int(e): i for i, e in enumerate(ids) if e != 0}}
print(json.dumps({k: v for k, v in integrity.items() if not isinstance(v, dict)}, indent=1),
      "| all", len(FILES), "HDF5 files ok")

# %% Split by patient; rows to read
ex = ex[ex.age >= H.MIN_AGE].copy()
ex["split"] = [H.split_of(p) for p in ex.patient_id]
ex["row"] = [FILES[t]["row"][int(e)] for t, e in zip(ex.trace_file, ex.exam_id)]
# 10-s recordings fill the 4096 rows from row 48, 7-s ones from about row 648: samples 60-67 tell them apart (the
# exact check, code15_signal, still runs on every ECG read)
ten = {}
for t, info in FILES.items():
    with h5py.File(info["path"], "r") as f:
        head = np.abs(f["tracings"][:, 60:68, :]).sum(axis=(1, 2)) > 0
    ten[t] = head
ex["ten_s"] = [bool(ten[t][r]) for t, r in zip(ex.trace_file, ex.row)]
print("10-s share by split:", ex.groupby("split").ten_s.mean().round(4).to_dict(), f"| {time.time() - T0:.0f} s")
ALL_EXAMS = {k: int(v) for k, v in ex.groupby("split").size().items()}
ALL_PATIENTS = {k: int(v) for k, v in ex.groupby("split").patient_id.nunique().items()}
TEN_SHARE = float(ex.ten_s.mean())
ex = ex[ex.ten_s]
ex["is_male"] = ex.is_male.astype(bool)
print(ex.groupby("split").agg(exams=("exam_id", "size"), patients=("patient_id", "nunique"),
                              age=("age", "mean"), male=("is_male", "mean")))
assert ex.groupby("patient_id").split.nunique().max() == 1

# %% Readers: blocks of consecutive rows (fast HDF5 reads), the 10-s check and the served preprocessing in workers
from torch.utils.data import DataLoader, IterableDataset  # noqa: E402

BLOCK = 256


def blocks_of(df):
    out = []
    for t, g in df.groupby("trace_file"):
        g = g.sort_values("row")
        for b, gb in g.groupby(g.row // BLOCK):
            out.append((FILES[t]["path"], gb.row.to_numpy(), gb.age.to_numpy(np.float32),
                        gb.exam_id.to_numpy()))
    return out


class Code15(IterableDataset):
    def __init__(self, blocks, shuffle, seed=0, epochs=1):
        self.blocks, self.shuffle, self.seed, self.epochs = blocks, shuffle, seed, epochs

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        handles = {}
        for ep in range(self.epochs):
            order = np.arange(len(self.blocks))
            rng = np.random.default_rng(self.seed + 1000 * ep + wid)
            if self.shuffle:
                order = np.random.default_rng(self.seed + 1000 * ep).permutation(order)
            for bi in order[wid::nw]:
                path, rows, ages, ids = self.blocks[bi]
                if path not in handles:
                    handles[path] = h5py.File(path, "r")["tracings"]
                x = handles[path][int(rows.min()): int(rows.max()) + 1]
                idx = rng.permutation(len(rows)) if self.shuffle else np.arange(len(rows))
                for k in idx:
                    inp = H.code15_input(x[rows[k] - rows.min()])
                    if inp is not None:
                        yield torch.from_numpy(inp), torch.tensor(ages[k]), torch.tensor(int(ids[k]))


def loader(df, shuffle, epochs=1, seed=0):
    return DataLoader(Code15(blocks_of(df), shuffle, seed, epochs), batch_size=BATCH,
                      num_workers=os.cpu_count() or 4, pin_memory=True, prefetch_factor=4, persistent_workers=False)


# %% Check the training input against the served path (serving.ecgfounder on the same ECG): must be identical
from cardiosense_ml import serving  # noqa: E402
from cardiosense_ml.io.ecg import ECG  # noqa: E402

probe = ex[ex.split == "test"].head(40)
worst, n10, n_all = 0.0, 0, 0
with h5py.File(FILES[probe.trace_file.iloc[0]]["path"], "r") as f:
    for _, r in probe[probe.trace_file == probe.trace_file.iloc[0]].iterrows():
        tr = f["tracings"][int(r.row)]
        n_all += 1
        sig = H.code15_signal(tr)
        if sig is None:
            continue
        n10 += 1
        ref = serving.ecgfounder(ECG(signal=sig.astype(np.float32), fs=400.0, source="code15"))[0].T
        worst = max(worst, float(np.abs(H.code15_input(tr) - ref).max()))
        amp = np.ptp(sig, axis=0).max()
print(f"10-s records {n10}/{n_all}; training input vs served path, max abs diff {worst:.2e}; last peak-to-peak "
      f"{amp:.2f} (mV expected: about 1-5)")
assert n10 > 0 and worst < 1e-5

# %% Validation set in memory (5,000 fixed ECGs), for choosing the checkpoint
val_df = ex[ex.split == "val"].sample(frac=1, random_state=0)
xv, av = [], []
for x, a, _ in loader(val_df, shuffle=False):
    xv.append(x.half())
    av.append(a)
    if sum(len(t) for t in xv) >= N_VAL:
        break
XV, AV = torch.cat(xv)[:N_VAL], torch.cat(av)[:N_VAL]
print("validation ECGs:", len(XV), f"| {time.time() - T0:.0f} s since start")

# %% Model: ECGFounder pretrained, three quantile outputs, both T4s
dev = torch.device("cuda")
ckpt = fetch_ecgfounder(Path("/kaggle/temp/ecgfounder"))
net = H.age_net(ckpt).to(dev)
model = torch.nn.DataParallel(net) if torch.cuda.device_count() > 1 else net
opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
plan = {"total": 10 ** 9}


def lr_at(step):
    if step < WARMUP:
        return (step + 1) / WARMUP
    t = min(1.0, (step - WARMUP) / max(1, plan["total"] - WARMUP))
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t))


sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
scaler = torch.amp.GradScaler("cuda")


@torch.no_grad()
def predict(xs, bs=128, half=False):
    model.eval()
    out = []
    for i in range(0, len(xs), bs):
        xb = xs[i: i + bs].to(dev).float()
        with torch.autocast("cuda", dtype=torch.float16, enabled=half):
            out.append(model(xb).float().cpu())
    model.train()
    return torch.cat(out)


def val_loss():
    return float(H.pinball(predict(XV, half=True), AV.float()))


# %% Train: as many steps as fit in TRAIN_HOURS (capped at 3 epochs), best validation checkpoint kept
train_df = ex[ex.split == "train"]
n_train_est = len(train_df)
history, best = [], {"loss": float("inf"), "step": -1}
step, t_train, seen = 0, time.time(), 0
eval_every = None
model.train()
for x, a, _ in loader(train_df, shuffle=True, epochs=MAX_EPOCHS, seed=1):
    x, a = x.to(dev, non_blocking=True), a.to(dev, non_blocking=True)
    with torch.autocast("cuda", dtype=torch.float16):
        pred = model(x)
    loss = H.pinball(pred.float(), a)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
    scaler.step(opt)
    scaler.update()
    sched.step()
    step += 1
    seen += len(x)
    if step == 300:  # plan the schedule from the measured speed
        rate = step / (time.time() - t_train)
        plan["total"] = int(min(rate * TRAIN_HOURS * 3600 * 0.93, MAX_EPOCHS * n_train_est / BATCH))
        eval_every = max(500, plan["total"] // N_EVALS)
        print(f"{rate:.2f} steps/s ({rate * BATCH:.0f} ECG/s) -> {plan['total']} steps "
              f"({plan['total'] * BATCH / n_train_est:.2f} epochs of up to {n_train_est} ECGs), eval every {eval_every}")
    if step % 100 == 0 and step <= 1000 or eval_every and step % 2000 == 0:
        print(f"step {step} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t_train:.0f} s")
    if eval_every and (step % eval_every == 0 or step >= plan["total"]):
        vl = val_loss()
        history.append({"step": step, "seen": seen, "val_pinball": vl, "seconds": time.time() - t_train})
        print("EVAL", history[-1])
        if vl < best["loss"]:
            best = {"loss": vl, "step": step}
            torch.save(net.state_dict(), OUT / "best.pt")
    if step >= plan["total"] or time.time() - t_train > TRAIN_HOURS * 3600:
        break
if not (OUT / "best.pt").exists() or step % (eval_every or 1):
    vl = val_loss()
    history.append({"step": step, "seen": seen, "val_pinball": vl, "seconds": time.time() - t_train})
    if vl < best["loss"]:
        best = {"loss": vl, "step": step}
        torch.save(net.state_dict(), OUT / "best.pt")
print("trained", step, "steps,", seen, "ECGs seen; best", best, f"| {(time.time() - T0) / 3600:.2f} h since start")
net.load_state_dict(torch.load(OUT / "best.pt", map_location=dev))


# %% Predict calibration and test parts (fp32, as served)
def predict_df(df):
    q, ages, ids = [], [], []
    for x, a, i in loader(df, shuffle=False):
        q.append(predict(x))
        ages.append(a)
        ids.append(i)
    return torch.cat(q).numpy(), torch.cat(ages).numpy(), torch.cat(ids).numpy()


parts = {}
for name in ("calib", "test"):
    df = ex[ex.split == name]
    q, age, ids = predict_df(df)
    meta = df.set_index("exam_id").loc[ids]
    parts[name] = {"q": q, "age": age, "id": ids, "male": meta.is_male.to_numpy(bool),
                   "normal": meta.normal_ecg.to_numpy(bool), "nn_age": meta.nn_predicted_age.to_numpy(float),
                   "n_listed": int(len(df))}
    np.savez_compressed(OUT / f"predictions_{name}.npz", **{k: v for k, v in parts[name].items() if k != "n_listed"})
    print(name, len(ids), "of", len(df), "listed ECGs are >= 10 s", f"| {(time.time() - T0) / 3600:.2f} h")

# %% The conformal correction (calibration part only) and the test numbers, read once
c, t = parts["calib"], parts["test"]
qhat = H.cqr_qhat(c["q"], c["age"])
res_cal = np.abs(c["age"] - c["q"][:, 1])
abs_qhat = float(np.sort(res_cal)[math.ceil((len(res_cal) + 1) * 0.9) - 1])
test = H.coverage_table(t["age"], t["q"], qhat, t["male"], extra={"normal_ecg": t["normal"]})
acc = H.acceptance(test)
abs_cov = float((np.abs(t["age"] - t["q"][:, 1]) <= abs_qhat).mean())
results = {
    "created": time.strftime("%Y-%m-%d"), "integrity": integrity,
    "data": {"all_exams_age16": ALL_EXAMS, "all_patients_age16": ALL_PATIENTS, "ten_second_share": TEN_SHARE,
             "ten_second": {s: int((ex.split == s).sum()) for s in ("train", "val", "calib", "test")},
             "ten_second_patients": {s: int(ex[ex.split == s].patient_id.nunique())
                                     for s in ("train", "val", "calib", "test")},
             "exact_check_kept_calib_test": (len(c["id"]) + len(t["id"])) / (c["n_listed"] + t["n_listed"]),
             "calib_n": int(len(c["id"])), "test_n": int(len(t["id"]))},
    "training": {"steps": step, "ecgs_seen": seen, "best": best, "history": history, "batch": BATCH, "lr": LR,
                 "train_hours_budget": TRAIN_HOURS, "planned_steps": plan["total"]},
    "conformal": {"method": "CQR", "alpha": H.ALPHA, "qhat_years": qhat, "n_calib": int(len(c["id"])),
                  "calibration_coverage": float(H.summary(c["age"], c["q"], qhat)["coverage"])},
    "test": test, "acceptance": acc,
    "comparison_absolute_residual": {"qhat_years": abs_qhat, "test_coverage": abs_cov, "width": 2 * abs_qhat},
    "reference_nn_predicted_age_mae_test": float(np.abs(t["nn_age"] - t["age"]).mean()),
}
print(json.dumps({"acceptance": acc, "mae": test["overall"]["mae"], "width": test["overall"]["width_mean"],
                  "qhat": qhat, "by_age": {k: (v.get("coverage"), v.get("mae")) for k, v in test["by_age"].items()},
                  "abs_residual": results["comparison_absolute_residual"],
                  "lima_mae": results["reference_nn_predicted_age_mae_test"]}, indent=1))
(OUT / "results.json").write_text(json.dumps(results, indent=1, default=float))

# %% External: PTB-XL fold 10 (Germany), then Georgia, Shaoxing and Ningbo (secondary), through the served input path
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

from cardiosense_ml.data.challenge import parse_comments  # noqa: E402
from cardiosense_ml.evidence.extract import ptbxl_ecg  # noqa: E402
from cardiosense_ml.io.readers import read_ecg  # noqa: E402


def _ptbxl_one(path):
    try:
        return H.founder_input(ptbxl_ecg(path)).T.copy()
    except Exception:
        return None


def _challenge_one(hea):
    hea = Path(hea)
    try:
        files = {hea.name: hea.read_bytes()}
        for ext in (".mat", ".dat"):
            if hea.with_suffix(ext).exists():
                files[hea.with_suffix(ext).name] = hea.with_suffix(ext).read_bytes()
        return H.founder_input(read_ecg(files)).T.copy()
    except Exception:
        return None


def external(xs_fn, items, ages, male):
    with ProcessPoolExecutor(os.cpu_count() or 4) as pool:
        xs = list(pool.map(xs_fn, items, chunksize=16))
    keep = np.array([x is not None for x in xs])
    q = predict(torch.from_numpy(np.stack([x for x in xs if x is not None])))
    q = q.numpy()
    a, m = np.asarray(ages, float)[keep], np.asarray(male, bool)[keep]
    return {"n_listed": int(len(items)), "n_read": int(keep.sum()),
            **H.coverage_table(a, q, qhat, m)}, q, a, m


ext = {}
db = one("ptbxl_database.csv")
if db is not None:
    meta = pd.read_csv(db, index_col="ecg_id")
    f10 = meta[(meta.strat_fold == 10) & (meta.age >= H.MIN_AGE) & (meta.age <= 89)]
    ext["ptbxl_fold10"], q, a, m = external(_ptbxl_one, [str(db.parent / p) for p in f10.filename_hr],
                                            f10.age.to_numpy(), (f10.sex == 0).to_numpy())
    np.savez_compressed(OUT / "predictions_ptbxl_fold10.npz", q=q, age=a, male=m)
rng = np.random.default_rng(0)
for name, pat in (("georgia", "Georgia"), ("shaoxing", "WFDB_ShaoxingUniv"), ("ningbo", "WFDB_Ningbo")):
    root = one(pat)
    if root is None:
        continue
    heas = sorted(root.rglob("*.hea"))
    info = [parse_comments(h) for h in heas]
    ok = [i for i, d in enumerate(info) if np.isfinite(d["age"]) and d["age"] >= H.MIN_AGE and d["sex"] in ("m", "f")]
    pick = sorted(rng.choice(ok, min(3000, len(ok)), replace=False))
    ext[name], *_ = external(_challenge_one, [str(heas[i]) for i in pick], [info[i]["age"] for i in pick],
                             [info[i]["sex"] == "m" for i in pick])
for k, v in ext.items():
    print(k, v["n_read"], "/", v["n_listed"], "coverage", round(v["overall"]["coverage"], 4), "by sex",
          {s: round(v["by_sex"][s]["coverage"], 4) for s in v["by_sex"]}, "MAE", round(v["overall"]["mae"], 2),
          "gap mean", round(v["overall"]["gap_mean"], 2))
results["external"] = ext
(OUT / "results.json").write_text(json.dumps(results, indent=1, default=float))

# %% Export: ONNX [1, 12, 5000] -> years (q05, q50, q95); parity with PyTorch on PTB-XL / test inputs
import onnxruntime as ort  # noqa: E402

net_cpu = H.age_net(None)
net_cpu.load_state_dict(torch.load(OUT / "best.pt", map_location="cpu"))
net_cpu.eval()
onnx_path = OUT / "heart_age.onnx"
try:
    torch.onnx.export(net_cpu, (torch.zeros(1, 12, 5000),), str(onnx_path), input_names=[H.INPUT_NAME],
                      output_names=["age_quantiles_years"], dynamo=True, external_data=False, opset_version=18)
except Exception as e:
    print("dynamo export failed, falling back:", type(e).__name__, str(e)[:200])
    torch.onnx.export(net_cpu, (torch.zeros(1, 12, 5000),), str(onnx_path), input_names=[H.INPUT_NAME],
                      output_names=["age_quantiles_years"], dynamo=False, opset_version=17)
opts = ort.SessionOptions()
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL  # as served (ort_session.py)
sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
with h5py.File(FILES[ex.trace_file.iloc[0]]["path"], "r") as f:
    sample = [H.code15_input(f["tracings"][i]) for i in range(60)]
sample = [s for s in sample if s is not None][:30]
diff = 0.0
with torch.no_grad():
    for s in sample:
        o = sess.run(None, {H.INPUT_NAME: s[None]})[0][0]
        r = net_cpu(torch.from_numpy(s[None])).numpy()[0]
        diff = max(diff, float(np.abs(o - r).max()))
sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
results["export"] = {"file": "heart_age.onnx", "sha256": sha, "bytes": onnx_path.stat().st_size,
                     "parity_n": len(sample), "parity_max_abs_years": diff}
print(results["export"])
assert diff < 0.05
(OUT / "results.json").write_text(json.dumps(results, indent=1, default=float))
print(f"done in {(time.time() - T0) / 3600:.2f} h")
