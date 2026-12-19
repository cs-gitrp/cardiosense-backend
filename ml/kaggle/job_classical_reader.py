"""Kaggle CPU notebook: the classical reader (gradient-boosted trees on our own measurements) and the council of readers.

PRE-REGISTRATION (written 19 Dec 2026, before any feature was extracted on PTB-XL, any model trained or any agreement
computed; not changed after results. Amendments, if any, are added below with their date and reason, never edited in.)
=====================================================================================================================

Question
  CardioSense shows three readers side by side for each finding: the deep model (the served combined bundle and its
  wander twin), the textbook rules (criteria.py) and a classical model on measurements. Plan v2 feature 7 and B3.5.
  Two things must be known before that panel is honest: how good the classical reader is, finding by finding, and
  what it means for a visitor when the readers disagree.

1. The serving rule (decides the features)
  PTB-XL+ (Strodthoff et al. 2023) has measurements from GE 12SL, Uni-G and ECGDeli. We cannot run those programs on a
  visitor's ECG, so a reader trained on them could never be served. The served classical reader may use only what our
  own code computes from the raw signal when the visitor uploads it, and it is trained on PTB-XL measurements computed
  by that same code: cardiosense_ml/classical/features.py, 293 measurements (intervals and axis from measure_learned,
  per-lead Q/R/S/ST/T/P on the criteria's median beat, beat-to-beat rhythm and shape, activity between beats, pacing
  spikes, 3D vectors, voltage sums, counts of leads). No age, no sex, no signal-quality values, nothing from the deep
  model. Not changed after this commit.
  Models on PTB-XL+ features are trained only as an offline reference ("what would the commercial measurements have
  given?"): (a) 12SL alone, (b) 12SL + Uni-G + ECGDeli together, same recipe, same folds. They are never exported.

2. Data and labels
  PTB-XL 1.0.3, 500 Hz records, read as uploads (io.readers). Labels: every PTB-XL statement (any likelihood, the 71-
  statement "all" task the main model was trained on) with at least 50 positives in folds 1-8: 54 statements by the
  metadata (counted before this was written). Folds 1-8 train; fold 9 calibrates and decides; fold 10 is tested once,
  at the end of the run, after every choice has been written to choices.json. PTB-XL's folds keep each patient in one
  fold. A record whose beats or QRS boundaries cannot be measured is not read by the classical reader: it is left out
  of training and counted as "not read" in the test.

3. The model
  LightGBM, one binary model per statement, no class weights (the probabilities must mean something). Fixed: learning
  rate 0.04, at least 20 records per leaf, 30% of features per tree, 80% of records per tree, L2 5, seed 0. Chosen by
  4-fold cross-validation inside folds 1-8 (fold pairs 1-2, 3-4, 5-6, 7-8; never fold 9 or 10): the tree size, one for
  all statements, from {7 leaves depth 3, 15 leaves depth 5}, by mean cross-validated AUC; and per statement the number of
  trees, where the mean cross-validated log loss is lowest (20 to 600). Then refitted on all of folds 1-8.
  Calibration: Platt scaling on fold 9 (Platt's smoothed targets, slope between 0.2 and 5).
  Calls: exactly the main model's way and its numbers: class-conditional split conformal per statement on fold 9
  (conformal.py), alpha 0.1 for a wrong "unlikely" and 0.005 for a wrong "likely"; likely / can't tell / unlikely.
  Reasons: exact Shapley contributions of the trees (path-dependent TreeSHAP), computed by our own numpy code; they must
  add up to the model's raw output (tolerance 1e-4) and equal LightGBM's own contributions (1e-4).
  Export: ONNX, parity with LightGBM on every fold-10 record: the largest difference in raw output must be below 1e-4.

4. Which findings the classical reader speaks on ("shipped")
  Decided on fold 9: at least 10 positives there (below that the main model's cut-offs are not trusted either) and a
  fold-9 AUC of at least 0.80. Confirmed on fold 10, which can only remove a finding: removed if its AUC there is below
  0.75, or (with at least 10 positives) if more than 20% of the true findings are called "unlikely", or more than 1%
  of the absent ones "likely" (twice the promised rates). Removed findings are listed with the reason.
  If the macro AUC over the shipped findings on fold 10 is below 0.80 the classical reader is not shipped at all.

5. The three votes and their agreement (per finding, per ECG)
  Deep model and classical reader: likely = yes, unlikely = no, can't tell = no vote.
  Textbook rules (criteria.STATEMENT_RULES; only some findings have one): "met" votes yes only if the rule's "met" was
  right at least half of the time on fold 9 (PPV >= 0.5, at least 5 met); "not met" votes no only if the rule finds at
  least half of the finding's cases on fold 9 (sensitivity >= 0.5); otherwise, and when not measurable, no vote. Reason:
  many published rules are specific but miss most cases (Q waves find 12-24% of infarcts), so "not met" from them is no
  evidence of absence, and counting it would make "disagreement" mean nothing. The rules' numbers on folds 9 and 10
  were already known (FINDINGS, 17 Dec 2026), hence the round thresholds of one half. Sex and age are taken from
  PTB-XL's metadata; the same analysis without them is reported as a sensitivity check.
  Agreement: AGREE when at least two readers vote and all votes are the same; DISAGREE when there is at least one yes
  and at least one no; CAN'T TELL when fewer than two readers vote.

6. What disagreement is worth (fold 10, shipped findings, the served main model's calls from the evidence run of
  17 Dec 2026, code 1237cd8, same five bundles as served today)
  Primary, two separate questions, pooled over findings:
    (a) when the deep model says "likely": how often it is right when the readers agree, and when they disagree;
    (b) when it says "unlikely": how often it is wrong when they agree, and when they disagree.
  Intervals: 2,000 bootstrap resamples of patients (all of a patient's ECGs and findings together).
  Rule for (a): disagreement "carries information" if the difference is at least 10 points and its 95% interval
  excludes 0. Rule for (b): if the wrong rate under disagreement is at least 3 times that under agreement and the
  interval of the difference excludes 0. If a rule is not met, FINDINGS and the panel's wording say so plainly.
  Secondary (reported, decide nothing): the same per finding (where both groups have at least 10 calls); the same
  with each finding compared only with itself (Mantel-Haenszel); whether disagreement adds anything to the model's own
  probability (logistic regression of "right" on logit probability plus disagree / can't-tell indicators, patient
  bootstrap); how often the finding is there when the deep model can't tell but the other two vote yes or no; agreement
  rates per finding and per ECG.
  Experiment (plan feature 7: "whether disagreement should feed can't tell"): turn the deep model's "likely" into "can't
  tell" where the readers disagree, against the obvious alternative of dropping, per finding, the same number of its
  least probable "likely" calls. Recommended only if disagreement removes more wrong calls with a 95% interval above 0.
  Whatever the result, the main model's calls are not changed by this work.

7. Metrics for the classical reader (fold 10)
  AUC per finding and macro AUC (over all 54 and over the shipped ones) with 2,000-resample patient-bootstrap intervals,
  next to the deep model on the same records, and the paired difference; expected calibration error and Brier score; call
  error rates (missed findings, wrong "likely" per ECG, can't tell); the same AUCs for the PTB-XL+ references and the
  paired difference (what the serving rule costs).

Limits, known beforehand
  - Same dataset, same labels as the deep model. Where a label is wrong or a habit of these cardiologists, both learned
    models learned it, so their agreement is not independent evidence. Only the textbook rules did not learn from PTB-XL.
  - The measurements come from our own delineation network, which was trained on PTB-XL records too (folds 1-8).
  - One country, one kind of device. Nothing here says how often the readers agree on other hospitals' ECGs.
  - Fold 10 has been used before to report the deep model and the rules; the classical reader sees it once.

A smoke run (CR_SMOKE=1) checks the pipeline on folds 1-8 only: 1-6 train, 7 calibrates, 8 is "tested", 40 trees.
"""
# %% Setup
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime", "lightgbm==4.5.0"], check=True)
CODE = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0]))
sys.path.insert(0, CODE)
OUT = Path("/kaggle/working/classical")
SMOKE = os.environ.get("CR_SMOKE") == "1"
print("code build:", open(os.path.join(CODE, "cardiosense_ml", "BUILD")).read().strip(), "| CPU cores", os.cpu_count())


def one(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    assert hits, f"{pattern} is not attached"
    return Path(hits[0])


# %% Our measurements (chandan294/cardiosense-classical-features), PTB-XL's labels, the served readings of 17 Dec
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cardiosense_ml.classical import experiment  # noqa: E402
from cardiosense_ml.classical.features import NAMES  # noqa: E402
from cardiosense_ml.evidence import labels as L  # noqa: E402

f = np.load(one("features.npz"))
assert tuple(f["names"]) == NAMES
bundle = json.loads(one("ptbxl71-combined-v1/bundle.json").read_text())
names = {s["code"]: s["name"] for s in bundle["statements"]}
codes = list(names)
meta, _ = L.load_meta(one("ptbxl_database.csv").parent)
meta = meta.loc[f["ecg_id"]]
y = L.multi_hot(meta, codes)
labelled = y.any(axis=1)
r = np.load(one("readings.npz"))
assert list(r["codes"]) == codes
row = {int(i): k for k, i in enumerate(r["ecg_id"])}
at = np.array([row.get(int(i), -1) for i in f["ecg_id"]])
deep = {"p": np.where(at[:, None] >= 0, r["p"][at], np.nan), "calls": np.where(at[:, None] >= 0, r["calls"][at], -2)}
fold = meta["strat_fold"].to_numpy()
assert (at[labelled & (fold >= 9)] >= 0).all()
print("records:", len(fold), "| labelled:", labelled.sum(), "| measured:", f["ok"].sum())

# %% PTB-XL+ 1.0.1 (offline reference only: these programs cannot run on a visitor's ECG)
SHA = {}
refs = {}
if not SMOKE:
    import hashlib
    import urllib.request

    def fetch(name):
        req = urllib.request.Request(f"https://physionet.org/files/ptb-xl-plus/1.0.1/{name}", headers={"User-Agent": "Mozilla/5.0"})
        return urllib.request.urlopen(req, timeout=900).read()

    published = {p.strip(): h for h, p in (v.split(maxsplit=1) for v in fetch("SHA256SUMS.txt").decode().splitlines() if v.strip())}
    parts = {}
    for tool in ("12sl", "unig", "ecgdeli"):
        path = Path(f"/kaggle/temp/{tool}.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(fetch(f"features/{tool}_features.csv"))
        SHA[tool] = hashlib.sha256(path.read_bytes()).hexdigest()
        assert SHA[tool] == published[f"features/{tool}_features.csv"], f"{tool}: not PhysioNet's file"
        d = pd.read_csv(path).set_index("ecg_id").select_dtypes("number").reindex(f["ecg_id"])
        parts[tool] = d.to_numpy(np.float32)
        print(tool, d.shape, "records without values:", int(d.isna().all(axis=1).sum()), SHA[tool])
    refs = {"12sl": parts["12sl"], "ptbxl_plus": np.concatenate(list(parts.values()), axis=1)}

# %% The run (choices first, then the test fold once)
data = {"ecg_id": f["ecg_id"][labelled], "fold": fold[labelled], "patient": meta["patient_id"].to_numpy()[labelled],
        "x": f["x"][labelled], "ok": f["ok"][labelled], "y": y[labelled], "codes": codes, "names": names,
        "rules": f["rules"][labelled], "rules_unknown": f["rules_unknown"][labelled], "rule_codes": list(f["rule_codes"]),
        "deep": None if SMOKE else {k: v[labelled] for k, v in deep.items()},
        "refs": {k: v[labelled] for k, v in refs.items()}}
kw = dict(train_folds=range(1, 7), cal_fold=7, test_fold=8, max_trees=40, n_boot=100) if SMOKE else {}
res = experiment.run(data, OUT, threads=os.cpu_count() or 4, **kw)

# %% The classical reader, finding by finding
t = pd.DataFrame([{**{k: s[k] for k in ("code", "shown", "not_shown_because", "test_positives", "missed", "wrong_likely", "cant_tell")},
                   **{k: v["auc"] for k, v in s["auc"].items()}} for s in res["reader"]["statements"]]).set_index("code")
pd.set_option("display.max_rows", 100)
display(t)  # noqa: F821
print(json.dumps({k: res["reader"][k] for k in ("macro", "paired", "calls_per_ecg", "mean_ece", "parity")}, indent=1))

# %% What agreement and disagreement were worth
if res["council"]:
    print(json.dumps({k: v for k, v in res["council"].items() if k not in ("per_finding", "rules")}, indent=1))
    display(pd.DataFrame([{"code": p["code"], **{f"{c}_{g}": p[c][g]["share"] for c in ("likely", "unlikely")  # noqa: F821
                                                 for g in ("agree", "disagree", "cant_tell")}, **p["share_of_ecgs"]}
                          for p in res["council"]["per_finding"]]).set_index("code"))
(OUT / "ptbxl_plus_sha256.json").write_text(json.dumps(SHA, indent=1))
