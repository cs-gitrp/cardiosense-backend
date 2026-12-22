"""Kaggle GPU job (T4): the generative normal twin, a conditional diffusion model on 12-lead median beats.

PRE-REGISTRATION (written 19 Dec 2026, before any training or any look at a generated beat; not changed after results)
======================================================================================================================

The question: can a model redraw only the abnormal part of a person's own median beat, as a normal beat, well enough to
show it next to the retrieved twin? Plan A6.13 / B3.7. If ANY of the three checks fails, only retrieval ships and
FINDINGS says why.

Data      PTB-XL 1.0.3 median beats from kaggle/job_twin_extract.py (the product's code). Folds 1-8 train, fold 9 makes
          every choice, fold 10 is read once. Folds share no patients. Every record with a beat trains the model, with
          its own labels.
Beat      leads I, II, V1-V6 (the other four limb leads are exact sums of I and II), 0.05-40 Hz, 125 Hz, QRS onset
          fixed. Every check below compares real and generated beats in this same form: in particular no discriminator
          is shown the four derived leads, which are exact sums only in generated beats.
Model     twin/generative.py: a 1D U-Net, v-prediction, that fills a masked region (P; QRS; ST-T) of a beat given the
          rest of it, age, sex, rate, axis, PR and the class (five PTB-XL superclasses and "clean normal" = the Stage 1
          label and signal rules). Training regions: ST-T 35%, QRS+ST-T 35%, P 15%, everything 15%; the region's QRS end
          is jittered by up to 2 samples; class dropped 15% of the time, each covariate 20%. Loss on the region only.
          AdamW 2e-4, batch 256, 40,000 steps, EMA 0.999; the EMA weights with the lowest fold-9 loss (fixed noise, every
          2,000 steps) are kept.
Use       class = NORM and clean normal; the person's age, sex and rate; axis moved into -30..90 degrees if the QRS is
          redrawn; PR left unknown if the P region is redrawn; regions = generative.abnormal_regions(labels). DDIM, 50
          steps, one beat per person, seed 0. No check's model ever guides the sampling.
Population for the checks: no NORM statement, at least one diagnostic statement, at least one region, a PR interval
          measured, and none of AFIB, AFLT, SVTAC, PSVT, PACE, 2AVB, 3AVB (no comparable P wave).

CHECK 1, reads normal: "our classifier reads at least 95% of generated beats as normal".
  The served classifier reads 10 s of rhythm, not one averaged beat, and feeding it a repeated beat would test its
  reaction to an artificial strip. Stand-in: a 1D ResNet trained on the median beats alone (folds 1-7, early stopping on
  fold 8, five superclasses, mean of 3 seeds, the same architecture for all; sees no generated beat). A beat reads as
  normal when its NORM probability is at or above the cut-off with the best F1 on fold 9, the product's own rule
  (diagnose.f1_threshold). The stand-in counts as valid only if its fold-10 AUC for NORM on real beats is at least
  0.90; if not, check 1 cannot be passed. Reported next to it: the share of real clean-normal fold-10 beats, of the
  original abnormal beats and of the Stage 1 retrieved twins that read as normal.
  PASS: share of fold-10 generated beats reading normal >= 0.95 (point estimate).

CHECK 2, realism: "a realism discriminator cannot tell them from real beats better than 0.65 AUC".
  Two discriminators: the same ResNet (3 seeds averaged) and boosted trees on PCA scores, band energies and peaks; the
  LARGER of the two AUCs counts. Trained on generated beats of folds 1-8 against real clean-normal beats of folds 1-8,
  paired one to one by sex and nearest age, rate and (moved) axis so that who the people are gives nothing away; tested
  on fold 10, paired the same way.
  PASS: fold-10 AUC <= 0.65 (point estimate).
  Two controls make the number mean something. Positive: the same discriminators against real clean-normal beats with
  0.02 mV of 40-Hz-limited noise added must reach at least 0.75, or the test is called too weak and check 2 cannot be
  passed. Null: retrieved twins (real beats) against their paired real normals, expected near 0.5.

CHECK 3, confinement: "differences are confined to the abnormal segment in at least 90% of cases".
  Both beats, before and after, are measured by the product's code (generative_eval.measure_beat: learned delineation on
  the beat, criteria.lead_morphology) and compared by twin/compare.py with the Stage 1 calibration. A case is confined
  when every segment marked notable is one its labels are about (P; QRS with the ST-T after it; ST-T). A beat whose QRS
  cannot be measured after generation counts as not confined.
  What is outside the region is the person's own by construction, so this check mostly tests the joins and whether the
  redrawn part moves the measured boundaries of the rest; that is said wherever the result is shown.
  PASS: share confined on fold 10 >= 0.90.

Choice made on fold 9: classifier-free guidance scale from 1, 1.5, 2, 3: the lowest fold-9 discriminator AUC among the
  scales whose fold-9 beats read normal at least 95% of the time; if none does, the scale with the highest share.
Reported, not targets: nearest-training-beat distances (memorising), check 2 on held-out normal people with the same
  region redrawn, results by region, how often the target segment changes notably at all.

Outputs (/kaggle/working/twin_diffusion): results.json, generator.pt (EMA, best fold 9), fold10.npz (original, generated,
  ids), fold 9 and training curves, figures.
"""
# %% Setup
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "neurokit2", "onnxruntime"], check=True)
CODE = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0]))
sys.path.insert(0, CODE)
OUT = Path("/kaggle/working/twin_diffusion")
OUT.mkdir(parents=True, exist_ok=True)
SMOKE = bool(int(os.environ.get("TWIN_SMOKE", "0")))
STEPS, EVAL_EVERY, BATCH, LR, EMA = (600 if SMOKE else 40_000), (200 if SMOKE else 2_000), 256, 2e-4, 0.999
SCALES = (1.0, 2.0) if SMOKE else (1.0, 1.5, 2.0, 3.0)
EPOCHS = 3 if SMOKE else 40
SEEDS = (0,) if SMOKE else (0, 1, 2)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from cardiosense_ml.delineation.measure_learned import onnx_runner  # noqa: E402
from cardiosense_ml.diagnose import f1_threshold  # noqa: E402
from cardiosense_ml.evidence import labels as L  # noqa: E402
from cardiosense_ml.twin import build as B  # noqa: E402
from cardiosense_ml.twin import generative as G  # noqa: E402
from cardiosense_ml.twin import generative_eval as E  # noqa: E402
from cardiosense_ml.twin.library import IVS, Library  # noqa: E402
from cardiosense_ml.twin.reading import NO_P_CODES  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("code build:", open(os.path.join(CODE, "cardiosense_ml", "BUILD")).read().strip(), "| smoke", SMOKE, "|", DEV,
      torch.cuda.get_device_name(0) if DEV == "cuda" else "", "| torch", torch.__version__)
META = Path(glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)[0]).parent
EXTRACT = Path(glob.glob("/kaggle/input/**/twin/beats.npz", recursive=True)[0]).parent
MAP = Path(glob.glob("/kaggle/input/**/map/embeddings_int8.bin", recursive=True)[0]).parent
CARD_DIR = Path(glob.glob("/kaggle/input/**/normal-twin-v1/card.json", recursive=True)[0]).parent
CAL = json.loads((CARD_DIR / "card.json").read_text())["calibration"]

# %% Data
data = B.Data(EXTRACT, META, MAP)
_, scp = L.load_meta(META)
DIAG_CLASS = {c: r for c, r in scp["diagnostic_class"].where(scp["diagnostic"] == 1).items() if isinstance(r, str)}
clean = data.label_ok & data.signal_ok
tr = np.flatnonzero(data.fold <= 8)
beats = G.Beats(data.b, data.codes, DIAG_CLASS, clean, sd=G.to_model(G.unpack(data.b["wave"][tr])).std(axis=(0, 2)))
pr = data.b["intervals"][:, IVS.index("pr_ms")]
eligible = np.array([bool(c & data.diagnostic) and "NORM" not in c and not c & set(NO_P_CODES)
                     and bool(G.abnormal_regions(c)) for c in data.codes]) & np.isfinite(pr)
print("beats", len(beats.x), "| train", len(tr), "| clean normal by fold group",
      [int((clean & f).sum()) for f in (data.fold <= 8, data.fold == 9, data.fold == 10)],
      "| eligible", [int((eligible & f).sum()) for f in (data.fold <= 8, data.fold == 9, data.fold == 10)])

# %% Training regions and batches
REGION_CHOICES = [(("STT",), 0.35), (("QRS", "STT"), 0.35), (("P",), 0.15), (G.REGIONS, 0.15)]
P_REGION = np.array([p for _, p in REGION_CHOICES])


def masks_for(rows, rng):
    pick = rng.choice(len(REGION_CHOICES), len(rows), p=P_REGION)
    jit = rng.integers(-2, 3, len(rows))
    return np.stack([G.region_mask(REGION_CHOICES[k][0], beats.off[r], j) for k, r, j in zip(pick, rows, jit)])


put = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=DEV)
X, COV, KNOWN, Y = put(beats.x), put(beats.cov), put(beats.known), put(beats.y)


def batch(rows, rng, train=True):
    m = put(masks_for(rows, rng))
    i = torch.as_tensor(rows, device=DEV)
    known, use = KNOWN[i], torch.ones(len(rows), device=DEV)
    if train:
        known = known * put(rng.random(known.shape) > 0.20)
        use = put(rng.random(len(rows)) > 0.15)
    return X[i], m, COV[i], known, Y[i], use


# %% Train the generator
torch.manual_seed(0)
rng = np.random.default_rng(0)
net, ema = G.build_unet().to(DEV), G.build_unet().to(DEV)
ema.load_state_dict(net.state_dict())
print("parameters", sum(p.numel() for p in net.parameters()))
opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 1000) * 0.5 * (1 + np.cos(np.pi * s / STEPS)))
scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
val_rows = np.flatnonzero(data.fold == 9)
vrng = np.random.default_rng(9)
VAL = [(batch(r, vrng, train=False), put(vrng.random(len(r))), put(vrng.normal(size=(len(r), 8, G.PAD))))
       for r in np.array_split(val_rows, max(1, len(val_rows) // BATCH))]


def val_loss(n):
    n.eval()
    with torch.no_grad(), torch.autocast(DEV, enabled=DEV == "cuda"):
        return float(torch.cat([G.diffusion_loss(n, *b, t, z) for b, t, z in VAL]).mean())


curve, best, t1 = [], (np.inf, 0), time.time()
run = 0.0
for step in range(1, STEPS + 1):
    net.train()
    b = batch(rng.choice(tr, BATCH), rng)
    with torch.autocast(DEV, enabled=DEV == "cuda"):
        loss = G.diffusion_loss(net, *b, torch.rand(BATCH, device=DEV), torch.randn(BATCH, 8, G.PAD, device=DEV)).mean()
    opt.zero_grad()
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    sched.step()
    d = min(EMA, step / (step + 100))
    with torch.no_grad():
        for p, q in zip(ema.parameters(), net.parameters()):
            p.lerp_(q, 1 - d)
    run = 0.98 * run + 0.02 * float(loss) if step > 1 else float(loss)
    if step % EVAL_EVERY == 0:
        v = val_loss(ema)
        curve.append({"step": step, "train": round(run, 5), "fold9": round(v, 5)})
        if v < best[0]:
            best = (v, step)
            torch.save({"state": {k: t.cpu() for k, t in ema.state_dict().items()}, "sd": beats.sd, "step": step},
                       OUT / "generator.pt")
        print(f"step {step}: train {run:.4f} fold 9 {v:.4f} (best {best[0]:.4f} at {best[1]}) | {time.time() - t1:.0f} s",
              flush=True)
ema.load_state_dict(torch.load(OUT / "generator.pt", weights_only=False)["state"])
ema.eval()

# %% Drawing a normal version of a person's beat
COV_CLAMPED = put(G.covariates(data.b, clamp=True)[0])
NORMAL = torch.zeros(G.N_COND, device=DEV)
NORMAL[[0, G.N_COND - 1]] = 1


def draw(rows, scale, regions=None, seed=0):
    """Generated beats [n, 8, 140] mV for these rows; regions: the same for everyone, else from each one's labels."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    out = []
    for r in np.array_split(rows, max(1, len(rows) // 512)):
        reg = [regions or G.abnormal_regions(data.codes[i]) for i in r]
        m = put(np.stack([G.region_mask(g, beats.off[i]) for g, i in zip(reg, r)]))
        i = torch.as_tensor(r, device=DEV)
        qrs = torch.tensor(["QRS" in g for g in reg], device=DEV)
        p = torch.tensor(["P" in g for g in reg], device=DEV)
        cov = torch.where(qrs[:, None], COV_CLAMPED[i], COV[i])
        known = KNOWN[i].clone()
        known[p, G.COV.index("pr")] = 0
        with torch.no_grad(), torch.autocast(DEV, enabled=DEV == "cuda"):
            x = G.sample(ema, X[i], m, cov, known, NORMAL.expand(len(r), -1), steps=50, guidance=scale, generator=gen)
        out.append(x.float().cpu().numpy())
    x = beats.to_mv(np.concatenate(out))
    return (np.round(x / 0.002) * 0.002).astype(np.float32)  # the stored beats' own 2 uV steps


REAL = (np.round(beats.mv / 0.002) * 0.002).astype(np.float32)
lim = (lambda a: a[:300]) if SMOKE else (lambda a: a)
rows_of = {f: lim(np.flatnonzero(eligible & k)) for f, k in (("train", data.fold <= 8), ("9", data.fold == 9),
                                                             ("10", data.fold == 10))}
norm_of = {f: lim(np.flatnonzero(clean & k)) for f, k in (("train", data.fold <= 8), ("9", data.fold == 9),
                                                          ("10", data.fold == 10))}
print({k: len(v) for k, v in rows_of.items()}, {k: len(v) for k, v in norm_of.items()})

# %% Check 1's classifier: five superclasses from the median beat alone
y5 = beats.y[:, :5]
has = y5.sum(axis=1) > 0
f17, f8 = np.flatnonzero((data.fold <= 7) & has), np.flatnonzero((data.fold == 8) & has)
SD = REAL[f17].std(axis=(0, 2), keepdims=True)
clf = [E.train_net(REAL[f17] / SD, y5[f17], REAL[f8] / SD, y5[f8], DEV, seed=s, epochs=EPOCHS)[0] for s in SEEDS]
p_norm = lambda x: np.mean([E.predict(n, x / SD, DEV)[:, 0] for n in clf], axis=0)
from sklearn.metrics import roc_auc_score  # noqa: E402

f9, f10 = np.flatnonzero((data.fold == 9) & has), np.flatnonzero((data.fold == 10) & has)
CUT = f1_threshold(y5[f9, 0], p_norm(REAL[f9]))
clf_auc = float(roc_auc_score(y5[f10, 0], p_norm(REAL[f10])))
reads = lambda x: B.share(int((p_norm(x) >= CUT).sum()), len(x))
print(f"classifier: fold-10 NORM AUC {clf_auc:.4f}, cut-off {CUT:.3f}")

# %% Check 2's pairs
cov3 = lambda rows: np.stack([np.nan_to_num(data.b["age"][rows], nan=60.0), data.b["intervals"][rows, 0],
                              [G.clamp_axis(a) if np.isfinite(a) else 45.0 for a in data.b["intervals"][rows, IVS.index("axis_deg")]]], axis=1)


def pairs(f):
    return E.matched_pairs(cov3(rows_of[f]), data.b["sex"][rows_of[f]], cov3(norm_of[f]), data.b["sex"][norm_of[f]])


PAIRS = {f: pairs(f) for f in rows_of}


def realism(gen, test="10"):
    (a, b), (c, d) = PAIRS["train"], PAIRS[test]
    return E.realism((gen["train"][a], REAL[norm_of["train"][b]]), (gen[test][c], REAL[norm_of[test][d]]), DEV, SEEDS)


# %% The guidance scale, on fold 9
choice = {}
for s in SCALES:
    g = {f: draw(rows_of[f], s) for f in ("train", "9")}
    choice[s] = {"reads_normal": reads(g["9"]), "realism": realism(g, "9")}
    print(s, json.dumps(choice[s]), f"| {time.time() - T0:.0f} s", flush=True)
good = [s for s in SCALES if choice[s]["reads_normal"]["share"] >= 0.95]
SCALE = min(good, key=lambda s: choice[s]["realism"]["auc"]) if good else \
    max(SCALES, key=lambda s: choice[s]["reads_normal"]["share"])
print("chosen guidance:", SCALE)

# %% Fold 10, once
gen = {f: draw(rows_of[f], SCALE) for f in ("train", "10")}
r10 = rows_of["10"]
np.savez_compressed(OUT / "fold10.npz", ecg_id=data.b["ecg_id"][r10], before=REAL[r10], after=gen["10"])
lib = data.library()
twin_rows, kept = [], []
for k, r in enumerate(r10):
    try:
        twin_rows.append(B.twin_of(data, lib, int(r))["row"])
        kept.append(k)
    except B.NoMatch:
        pass
lib_rows = np.flatnonzero(data.library_mask())
check1 = {**reads(gen["10"]), "needs": 0.95, "classifier_fold10_auc": round(clf_auc, 4), "classifier_needs_auc": 0.90,
          "cut_off": round(float(CUT), 4), "real_clean_normals": reads(REAL[norm_of["10"]]),
          "original_abnormal_beats": reads(REAL[r10]), "retrieved_twins": reads(REAL[lib_rows[twin_rows]])}
check1["passes"] = check1["share"] >= 0.95 and clf_auc >= 0.90
print("check 1:", json.dumps(check1, indent=1), flush=True)

# %% Check 2 with its controls
check2 = {**realism(gen), "needs_at_most": 0.65}


def noisy(x, seed):
    from scipy.signal import butter, sosfiltfilt

    z = np.random.default_rng(seed).normal(size=x.shape)
    z = sosfiltfilt(butter(4, 40.0, fs=G.FS, output="sos"), z, axis=2)
    return (x + 0.02 * z / z.std()).astype(np.float32)


(a, b), (c, d) = PAIRS["train"], PAIRS["10"]
half = np.random.default_rng(1).permutation(len(norm_of["train"]))
h1, h2 = np.array_split(norm_of["train"][half], 2)
t1_, t2_ = np.array_split(np.random.default_rng(2).permutation(norm_of["10"]), 2)
check2["positive_control_noise"] = E.realism((noisy(REAL[h1], 1), REAL[h2]), (noisy(REAL[t1_], 2), REAL[t2_]), DEV, SEEDS)
check2["positive_control_needs"] = 0.75


def twins_for(rows):
    t, k = [], []
    for j, r in enumerate(rows):
        try:
            t.append(lib_rows[B.twin_of(data, lib, int(r))["row"]])
            k.append(j)
        except B.NoMatch:
            pass
    return np.array(t), np.array(k)


tt, tk = twins_for(rows_of["train"][a])
te, ek = twins_for(r10[c])
check2["null_control_retrieved_twins"] = E.realism((REAL[tt], REAL[norm_of["train"][b][tk]]),
                                                   (REAL[te], REAL[norm_of["10"][d][ek]]), DEV, SEEDS)
check2["passes"] = check2["auc"] <= 0.65 and check2["positive_control_noise"]["auc"] >= 0.75
print("check 2:", json.dumps(check2, indent=1), flush=True)

# %% Check 2 on normal people with the same regions redrawn (reported)
held = {f: draw(norm_of[f], SCALE, regions=("QRS", "STT")) for f in ("train", "10")}
half10 = np.array_split(np.random.default_rng(3).permutation(len(norm_of["10"])), 2)
halftr = np.array_split(np.random.default_rng(4).permutation(len(norm_of["train"])), 2)
redrawn_normals = E.realism((held["train"][halftr[0]], REAL[norm_of["train"][halftr[1]]]),
                            (held["10"][half10[0]], REAL[norm_of["10"][half10[1]]]), DEV, SEEDS)
print("normal people redrawn:", redrawn_normals)

# %% Check 3: the product's measurements before and after
runner = onnx_runner()
rate = data.b["intervals"][:, 0]
res, agree = [], []
for k, r in enumerate(r10):
    before = E.measure_beat(REAL[r], float(rate[r]), runner)
    after = E.measure_beat(gen["10"][k], float(rate[r]), runner)
    if before is None:
        res.append(None)  # the original itself cannot be measured in this form: not a case
        continue
    agree.append(abs(before["intervals"]["qrs_ms"] - data.b["intervals"][r, IVS.index("qrs_ms")]))
    res.append({"confined": False, "notable": [], "outside": ["not measurable"]} if after is None
               else E.confined(before, after, data.codes[r], CAL))
cases = [x for x in res if x is not None]
check3 = {**B.share(sum(x["confined"] for x in cases), len(cases)), "needs": 0.90,
          "originals_not_measurable": sum(x is None for x in res),
          "qrs_vs_reading_median_abs_ms": round(float(np.median(agree)), 2),
          "outside": {s: sum(s in x["outside"] for x in cases) for s in ("P", "QRS", "ST", "T", "not measurable")}}
by_region = {}
for k, r in enumerate(r10):
    if res[k] is not None:
        e = by_region.setdefault("+".join(G.abnormal_regions(data.codes[r])), {"n": 0, "confined": 0, "target_changed": 0})
        e["n"] += 1
        e["confined"] += int(res[k]["confined"])
        e["target_changed"] += int(bool(set(res[k]["notable"]) - set(res[k]["outside"])))
check3["by_region"] = by_region
check3["passes"] = check3["share"] >= 0.90
print("check 3:", json.dumps(check3, indent=1), flush=True)

# %% The verdict
pn = p_norm(gen["10"]) >= CUT
regions10 = np.array(["+".join(G.abnormal_regions(data.codes[r])) for r in r10])
results = {
    "ships": bool(check1["passes"] and check2["passes"] and check3["passes"]),
    "check1_reads_normal": check1, "check2_realism": check2, "check3_confined": check3,
    "guidance": {"chosen": SCALE, "fold9": {str(k): v for k, v in choice.items()}},
    "reads_normal_by_region": {g: B.share(int(pn[regions10 == g].sum()), int((regions10 == g).sum())) for g in np.unique(regions10)},
    "normal_people_redrawn": redrawn_normals,
    "memorised": E.memorised(gen["10"], REAL[norm_of["train"]], REAL[norm_of["10"]]),
    "training": {"steps": STEPS, "best_step": best[1], "fold9_loss": best[0], "curve": curve,
                 "parameters": sum(p.numel() for p in net.parameters())},
    "n": {"train_beats": int(len(tr)), "fold10_people": int(len(r10)), "pairs_train": int(len(a)), "pairs_fold10": int(len(c))},
    "smoke": SMOKE, "minutes": round((time.time() - T0) / 60, 1),
    "preregistration": "ml/kaggle/job_twin_diffusion.py docstring (19 Dec 2026)",
}
(OUT / "results.json").write_text(json.dumps(results, indent=1))
print(json.dumps({k: results[k] for k in ("ships", "reads_normal_by_region", "normal_people_redrawn", "memorised", "minutes")},
                 indent=1))

# %% Twelve fold-10 people, before (grey) and after (red), lead by lead
import matplotlib.pyplot as plt  # noqa: E402

show = np.random.default_rng(0).choice(len(r10), 12, replace=False)
fig, ax = plt.subplots(12, 8, figsize=(18, 20), sharex=True)
ms = (np.arange(G.N) - G.ON) * 8
for i, k in enumerate(show):
    for j, lead in enumerate(G.IND):
        ax[i, j].plot(ms, REAL[r10[k]][j], color="0.6", lw=1)
        ax[i, j].plot(ms, gen["10"][k][j], color="crimson", lw=1)
        ax[i, j].set_title(f"{lead}  {','.join(sorted(data.codes[r10[k]] - {'SR'}))}"[:28] if j == 0 else lead, fontsize=7)
        ax[i, j].tick_params(labelsize=6)
plt.tight_layout()
plt.savefig(OUT / "fold10_examples.png", dpi=110)
plt.show()
