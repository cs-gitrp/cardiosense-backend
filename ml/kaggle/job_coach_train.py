"""Kaggle GPU job: the camera coach model (plan B3.2, feature 2), trained, tested once, exported.

PRE-REGISTRATION (written 19 Dec 2026, before any picture of this study was drawn on Kaggle, digitised or scored, and
before any model existed; not changed after results)
===============================================================================================================

Question
  Can a network of about 3 MB that sees only a small camera frame predict how well our pinned digitiser will read the
  full picture, on photographs from sources it never saw? Known before: the digitiser's own confidence cannot
  (Spearman -0.18, FINDINGS 18 Dec 2026). Seen before writing this: the benchmark's SNR by image kind (20 D0 records)
  and a speed probe on 18 of those same images (job_coach_probe.py; a T4 gives the CPU's numbers within 0.25 dB).

Target (cardiosense_ml/vision/coach/labels.py)
  Per lead, the Challenge 2024 SNR (dB) of the signal Open-ECG-Digitizer 345f44e gets from the picture at the served
  settings (resample 3000, served layout file, told the page's true layout), on the printed samples. Nothing
  recovered = 0 dB. Page SNR = mean over the printed leads. Training target clipped to -5..25 dB.

Sources and licences (checked 19 Dec 2026)
  - PTB-XL 1.0.3, CC BY 4.0: signals of our own drawn pages and camera damage (coach/page.py, camera.py): TRAIN on
    folds 1-8, VALIDATE on fold 9, TEST on fold 10. Every patient with an ECG in a real source below is left out of the
    drawings. 9 page layouts; 17 damage types with graded amounts.
  - ECG-Image-Database (Kaggle physionet/ecg-image-database), CC BY-ND 4.0: "no derivatives" leaves it unclear whether
    weights trained on these pictures may be given away, and this model is sent to every visitor. So the model that
    can ship never trains on them. D0 (PTB-XL, printed and captured): fold 9 chooses checkpoint and threshold, fold 10
    tests. D1 (Emory; another hospital, another phone) and D2 (Akershus; real thermal paper, 6x1 pages): test only.
  - PM-ECG-ID (Zenodo 13617673), GPL-3.0-or-later: test only. Real photos by three phones, bent and crumpled pages,
    scans and screens, of 94 PTB-XL ECGs printed whole on one page in 3x4, 6x2 and 12x1 layouts.
  - ECG Images dataset of Cardiac Patients (Pakistan; Mendeley gwbz3fsgp8), CC BY 4.0: no digital signals, so no
    SNR exists and the acceptance tests CANNOT be run on it. Described only: which layout the model sees.
  - Skipped: the 2025-26 Kaggle digitisation competition's images (competition rules; the same 977 ECGs as D0); a
    PhysioNet Challenge 2024 image set (the organisers published the ECG-Image-Kit generator and the database above,
    nothing else with its own signals).
  No ECG is in two splits. Pictures of one ECG stay together.

Label budget (measured: about 2 s per picture on two T4s, one process each; more processes run out of GPU memory)
  12,000 drawn pictures (10,000 train, 1,000 validation, 1,000 test), one per ECG: about 7 h. Real: D0 880
  validation, 1,100 test, 2,000 for the research arm; D1 1,000; D2 780; PM 658: about 3.6 h. Total about 11 of the 30
  free GPU hours of the week. If a job stops early, missing pictures are training ones; the counts are reported.
  Layout, corners and turn need no digitiser: 10,000 more drawings and 2,400 frames without an ECG train those only.

Models (coach/net.py)
  MobileNetV3-small (torchvision, ImageNet weights) on the 320 px frame -> layout (3x4, 6x2, 12x1, 6x1 limb, 6x1
  chest, none), turn, corners of the 12-lead block, SNR per lead.
  - S-frame: that. S-detail: plus a small branch on six full-resolution patches (blur is invisible at 320 px).
    Trained on drawings only. One of the two ships: S-detail if its validation score V (below) is better by 0.02 or
    more, else S-frame.
  - R (research, never shipped): the chosen variant, drawings plus 2,000 D0 pictures of 400 fold 1-8 ECGs (drawn 3x as
    often). It measures what real training pictures would add, should their use be cleared.
  Loss: net.loss (cross-entropy for layout and turn, smooth L1 for corners, Huber at 3 dB for lead and page SNR).
  AdamW lr 2e-3 (body 5e-4), weight decay 0.02, batch 128, 40 epochs, 2 warm-up epochs then cosine, weight average
  (decay 0.998). Augmentation: brightness, contrast, colour cast, noise, shift and zoom of the frame by up to 6%.
  Seeds: 0. One run per arm.

Choices, all on validation only
  - Page score: net.page_score (mean predicted SNR over the leads of the layout the model itself sees; -5 for none).
  - V = mean of two Spearman correlations of page score with real page SNR: drawings of fold 9, D0 fold 9.
  - Checkpoint: the epoch with the highest V (weight average; the earliest on a tie).
  - Capture threshold: study.choose_threshold on the two validation sets, equal weight: best Youden's J for "real page
    SNR >= 6 dB", rounded to 0.1 dB. 6 dB = noise at half the signal's size, about the poorer flat colour scans of the
    benchmark (lower quartile 6.4 dB). The number is fixed here because nobody has yet measured which SNR a reading needs.
  - int8 file ships if on validation its page scores agree with the float model: Spearman >= 0.99 and median absolute
    difference <= 0.5 dB; else the float file ships.

Acceptance (test pictures, read once; the file that ships, in ONNX Runtime; study.analyse)
  Four real sources: D0 fold 10, D1, D2, PM. 2,000 bootstrap resamples of whole ECGs, 95% intervals.
  A1 "predicted error tracks real error": Spearman(page score, real page SNR), per source. Pass: interval above 0.
     "Useful" is a higher bar, reported next to it: Spearman >= 0.4.
  A2 "accepted frames digitise better": median real page SNR of pictures at or above the threshold minus that of
     the others, per source. Pass: interval above 0, with at least 10 pictures on each side (fewer = not testable = no
     pass). The paired version (within ECGs that have both) is reported next to it.
  Both are also reported for every capture kind inside a source (scan, phone photo, monitor photo, crumpled,
  stained, ...). Pooled over kinds a model can pass by telling kinds apart; within a kind it must tell good
  photos from bad. The plan's box "on every source" is ticked only if every kind passes.
  Ship rule: the learned score decides captures and is shown as predicted error only if A1 and A2 pass on all four
  sources. Layout, turn and corners ship if the layout is right on at least 90% of the pictures of each source.
  If the score does not pass, the coach runs on its classical checks and says nothing about predicted error.
Reported, not targets: lead-level Spearman, over leads and within pictures; mean absolute error; results on drawings of
  fold 10, by damage; arm R and the unchosen variant on the same test pictures; the Pakistani set's layouts.

Outputs (/kaggle/working/coach): coach.onnx (+ float file), bundle.json, results.json, predictions.npz,
  fixtures/, and run_<arm>.json + <arm>.pt per arm as each finishes. ARMS_THIS_LAUNCH picks the arms a launch trains
  (default all three); attach an earlier launch's output to carry its arms forward. The rules above are
  unchanged by how many launches it takes.
"""
# %% Setup
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime"], check=True)
CODE = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0]))
sys.path.insert(0, CODE)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from cardiosense_ml.vision.coach import frames, net, study, train  # noqa: E402

OUT = Path("/kaggle/working/coach")
OUT.mkdir(parents=True, exist_ok=True)
EPOCHS = int(os.environ.get("COACH_EPOCHS", "40"))
# Which arms THIS launch trains. Set here, not in the environment: Kaggle does not carry the launching shell's
# environment into the kernel, so COACH_ARMS only works when running this file by hand. Same pattern as PART in
# job_coach_label.py. Attach an earlier launch's output to carry its arms forward.
# 24 Dec: S-frame took 22.8 min for its 40 epochs, so all three arms fit in one kernel with room to spare; the
# per-arm structure stays because it costs nothing and a stopped run keeps what it finished.
ARMS_THIS_LAUNCH = "S-frame,S-detail,R"   # all three; an arm already in an attached output is skipped, not redone
BUILD = open(os.path.join(CODE, "cardiosense_ml", "BUILD")).read().strip()
print("code", BUILD, "|", torch.cuda.device_count(), "GPU(s)", "| torch", torch.__version__)

# %% Pictures and labels
D = train.load("/kaggle/input")
print(json.dumps(D.summary(), indent=1))

# %% The arms, one kernel or several
# All three arms at 40 epochs can run past Kaggle's 12 h session limit, and a kernel killed there writes no results at
# all - `fit` keeps the best checkpoint as it goes, but the V that chooses between the arms would be lost with it. So
# each arm writes its own run_<arm>.json the moment it finishes, and COACH_ARMS picks which arms this launch trains;
# an earlier launch's outputs, attached as kernel sources, are read back here. Nothing about the method changes: same
# data, same seed, same rule for choosing.
ARMS = [a for a in os.environ.get("COACH_ARMS", ARMS_THIS_LAUNCH).split(",") if a]
runs = {}
for prior in sorted(glob.glob("/kaggle/input/**/coach/run_*.json", recursive=True)):
    r = json.load(open(prior))
    runs[r["arm"]] = r
    for w in glob.glob(os.path.join(os.path.dirname(prior), "*.pt")):  # its checkpoints come along
        if not (OUT / os.path.basename(w)).exists():
            shutil.copy(w, OUT / os.path.basename(w))
print("already trained:", sorted(runs), "| this launch:", ARMS, flush=True)


def _keep(arm: str, got: dict) -> dict:
    runs[arm] = {"arm": arm, **got}
    json.dump(runs[arm], open(OUT / f"run_{arm}.json", "w"))
    print(arm, "done:", got["best"], round(got["minutes"], 1), "min", flush=True)
    return runs[arm]


for name, detail in (("S-frame", False), ("S-detail", True)):
    if name in ARMS and name not in runs:
        _keep(name, train.fit(D, detail=detail, real=False, epochs=EPOCHS, out=OUT / f"{name}.pt", seed=0))

# A launch that trains only some of the arms is a finished run, not a failure, so it must not raise: Kaggle marks a
# raised SystemExit as ERROR, and a real failure would then look exactly the same (it did, on 24 Dec, when S-frame had
# trained perfectly well). It writes the arms it trained and stops.
READY = {"S-frame", "S-detail"} <= set(runs)
chosen = detail = None
if READY:
    gain = runs["S-detail"]["best"]["V"] - runs["S-frame"]["best"]["V"]
    chosen = "S-detail" if gain >= 0.02 else "S-frame"
    print("chosen", chosen, "V gain of detail", round(gain, 4))
else:
    print("trained", sorted(runs), "and stopping here: attach this output and launch the rest before testing")

# %% The research arm (adds D0 folds 1-8; never shipped)
if READY:
    detail = chosen == "S-detail"
    if "R" in ARMS and "R" not in runs:
        _keep("R", train.fit(D, detail=detail, real=True, epochs=EPOCHS, out=OUT / "R.pt", seed=0))
    READY = "R" in runs
    if not READY:
        print("the two S arms are done; launch R with this output attached and the test runs then")

# Everything from here needs all three arms, so a partial launch simply ends above.
# %% Export the chosen model, int8 by the rule
if READY:
    exp = train.export(D, OUT / f"{chosen}.pt", detail, OUT)
    print(json.dumps(exp, indent=1))
    ship = OUT / exp["file"]

# %% Threshold on validation, then the test pictures, once
if READY:
    res = {"created": time.strftime("%Y-%m-%d"), "code": BUILD, "data": D.summary(), "runs": runs, "chosen": chosen,
           "export": exp, "arms": {}}
    preds = {}
    for arm in ("shipped", "S-frame", "S-detail", "R"):
        if arm == "shipped":
            f = train.onnx_predictor(ship, detail)
        else:
            f = train.torch_predictor(OUT / f"{arm}.pt", detail=(detail if arm == "R" else arm == "S-detail"))
        res["arms"][arm], preds[arm] = train.evaluate(D, f)
        r = res["arms"][arm]
        print(arm, "threshold", r["threshold"], {s: (round(v["tracking"]["spearman"], 3), v["tracking"]["ci95"],
                                                  v["acceptance"]["difference"], v["acceptance"]["ci95"],
                                                  round(v["layout_accuracy"], 3)) for s, v in r["test"]["sources"].items()})
    print("SCORE SHIPS:", res["arms"]["shipped"]["test"]["score_ships"], "| LAYOUT SHIPS:",
          res["arms"]["shipped"]["test"]["layout_ships"])

# %% The Pakistani printouts: described only (no signals)
if READY:
    pk = train.describe_unlabelled("/kaggle/input", train.onnx_predictor(ship, detail), OUT, n=100)
    res["pakistan"] = pk
    print(pk)

# %% Files
if READY:
    np.savez_compressed(OUT / "predictions.npz", keys=np.array(D.keys), **{f"{a}_{k}": v for a, p in preds.items()
                                                                         for k, v in p.items()})
    json.dump(res, open(OUT / "results.json", "w"), indent=1)
    train.fixtures(D, ship, detail, OUT / "fixtures")
    train.bundle(res, ship, detail, OUT / "bundle.json")
    for p in sorted(OUT.iterdir()):
        if p.is_file():
            print(p.name, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()[:16])
    print("total", round((time.time() - T0) / 60), "min")
