# Findings log

Things worth keeping for the papers and the product's "How good is this?" page. Each entry: date, what was found, how it
was measured, where the numbers and figures live. Newest first. Numbers come from `results/`, never from memory.

## 12 Dec 2026: digitiser benchmark harness (Paper 2), first probe numbers; the full runs are still on Kaggle

`cardiosense_ml/vision/` (`metrics.py`, `digitisers.py`, `bench.py`, `tools.py`, `oxford_driver.py`, `report.py`), jobs
`kaggle/job_digit_*.py`. Two open digitisers, pinned to a commit with their weights checked by SHA-256: Open-ECG-Digitizer
(Akershus, 345f44e) and ECG-Digitiser (Oxford, 2024 winner, e6f62aa). Probe numbers: `results/digitisation/digitisation_probe.json`.
- **The Challenge SNR, reproduced exactly:** a port of the official `helper_code.py`/`evaluate_model.py`, matched to the
  official code on 250 random cases (independent reviewer) and pinned by golden values in the tests. Each lead is
  scored only over the time it is printed on the page (GE 3x4: 2.5 s per lead, lead II 10 s).
- **The official scoring code has a bug today.** An edit to `evaluation-2024` on 17 Oct 2025 (1a51354, "Clarify shift")
  keeps only the first k samples of an estimate that has to be shifted later (negative offset). The 2024 Challenge was
  scored before that edit. On the probe, the same Open-ECG-Digitizer output of a clean D0 page scores 17.4 dB with the
  2024 code and 0.01 dB with today's: its output sits 1-3 samples early in every lead. Anyone scoring with the
  current repository gets numbers like that. Both versions are reported (`snr`, `snr_head`).
- **Probe, n = 1 ECG per row (not the benchmark):**

  | Image | Open-ECG-Digitizer | Oxford |
  | --- | --- | --- |
  | D0 clean printout (02) | 17.4 dB | 17.0 dB with test-time mirroring, 16.9 without |
  | D0 phone photo (06) | 1.1 dB | -7.7 dB (only 36% of the printed window found) |
  | D0 crumpled paper (10) | 7.9 dB | not run |
  | D1 colour scan (04) | 6.0 dB | no output ("Signal is empty") |
  | D2 scanner / iPhone (both pages) | 15.6 / 7.1 dB | not run (layout not supported) |

  The SNR moves a lot with alignment: the D1 scan scores 6.0 dB aligned and -0.2 dB without shifting.
- **Seeds:** Open-ECG-Digitizer with seeds 42 and 43 gave bit-identical outputs on both probe images (clean page and
  phone photo). Its randomness (Hough subsampling, 1e-6 tie-break jitter) may give no digitisation uncertainty at
  all; the seed job will say how often.
- **Cabrera pages work:** Open-ECG-Digitizer flips '-aVR' back itself. Digitised aVR correlates 0.996 with the true
  aVR on the D2 scan, so the adapter must not flip it again (tested).
- **Cost on a Kaggle CPU:**
  - Open-ECG-Digitizer: about 85 s per image, 110 s per D2 page.
  - Oxford (nnU-Net, made for GPUs): 15 min per image with test-time mirroring; 4 min without (13 min for a phone
    photo).

  The benchmark sample was sized from these timings:
  - D0: 20 PTB-XL fold-10 records x 10 variants
  - D1: 20 x 4
  - D2: 24 ECGs x 3 captures
  - seeds: 10 D0 records x 4 variants x seeds 43/44
  - Oxford: 24 D0 images, no mirroring
- **Fairness and leakage rules built in:**
  - D0 IDs are PTB-XL ecg_ids, so the D0 sample comes from fold 10 only, and the digitised signals can test our
    classifiers without memorisation (`vision/d0_ptbxl_folds.json`: 779 train, 88 val, 110 test).
  - Oxford's short leads are placed in their printed columns. The tool's own output would put them all at 0-2.5 s
    and score about 0 dB, so this favours the tool.
  - A D2 page missing from the database is not counted against the tool.

## 12 Dec 2026: Clinical Risk Lab, UCI Heart Disease (4 hospitals, 918 patients after 2 exact duplicates)

Separate from the ECG work. Ten models (logistic regression, random forest, HistGB, each with all 13 features + missing
flags / all 13 / the 8 recorded at every hospital, plus a 6-item points score); all preprocessing fitted inside each
training set; hyperparameters fixed in advance. `results/clinical/clinical_lab.json`, `model_card.md`, `figures/`.
Uncalibrated AUC, 95% bootstrap CI:

| Model | Random CV, pooled | Random CV, within hospital (mean of 4) | Hospital held out (mean of 4) |
| --- | --- | --- | --- |
| Random forest + missing flags (the original approach) | 0.895 (0.873-0.914) | 0.815 (0.749-0.871) | 0.812 (0.742-0.865) |
| Logistic regression + missing flags | 0.900 (0.878-0.918) | 0.815 (0.759-0.870) | 0.811 (0.745-0.869) |
| Random forest, 8 core features (best held out) | 0.866 (0.841-0.889) | 0.810 (0.748-0.861) | 0.812 (0.747-0.865) |
| **Points score, 6 items (shipped)** | 0.871 (0.846-0.892) | 0.814 (0.742-0.869) | 0.808 (0.729-0.868) |

- **The 0.90 was mostly the hospital, not the patient.** Pooled over four hospitals whose disease rates run from 36% to
  93%, AUC also rewards telling the hospitals apart. Hospital name alone scores 0.705 (0.672-0.734); the missing-value
  flags alone 0.746 (0.716-0.775), and they name the hospital for 84.5% of patients (chance 33%). Measured within each
  hospital, every model sits near 0.80-0.82, and holding the hospital out costs only 0.00-0.03 more.
- **The flags add AUC on random CV only** (random forest +0.013, CI 0.007-0.018); held out, +0.004 on average and
  inconsistent by hospital. Proxies by missingness: chol, fbs, slope, ca, thal.
- **Shipped: the points score.** Rule fixed in advance: no flag models (on a web form "missing" means "not typed", not
  "this hospital"), best mean held-out AUC, simplest within 0.01. It is within 0.004 of the best, needs 6 answers, and
  is a table a person can check. Calibration: none (lowest held-out Brier; sigmoid and isotonic did not help).
- **Held out, by hospital (points):** Cleveland 0.886, Hungary 0.861, Switzerland 0.743 (only 8 without disease; CI
  0.473-0.954), VA 0.740.
- **The real cost of a new hospital is the average risk, not the ranking.** Calibration-in-the-large: Switzerland +2.53
  (predicted 66% vs 93% observed), Hungary -0.87 (49% vs 36%), Cleveland -0.44. Recalibration inside the other three
  hospitals cannot fix a different base rate.
- Bug caught by a test while building: the calibration-in-the-large Newton solver diverged for constant predictions;
  replaced by a bracketed root finder. A reviewer agent caught that bare numeric codes still let the old form's
  `cp=3` (asymptomatic) pass as UCI non-anginal pain; numeric codes for multi-level fields now need `uci_codes=True`.

## 12 Dec 2026: the real-world image test set (PhysioNet ECG-Image-Database on Kaggle)

37,191 images of 2,243 ECGs, each beside its true signal: D0 = 977 PTB-XL, D1 = 1,000 Emory, D2 = 266 Akershus
thermal-paper ECGs. Variant IDs were labelled by eye (the paper has no ID table): `cardiosense_ml/vision/image_variants.json`.
Contact sheet: `G:/chandan/.tools/kaggle/cardiosense/out-thumbs/sheet.jpg` (local).
- **Design consequence:** D0/D1 use the GE 3x4 layout, so each lead shows only 2.5 s (plus a 10 s lead II strip); no
  digitiser can recover the rest. The classifier for digitised ECGs must be trained with the same lead-time masking.
- **D2 uses the Cabrera display** (aVL, I, -aVR, II, aVF, III; 50 mm/s). This exposed a real bug: the input layer read
  "-aVR" as aVR, upside down. Fixed (`is_inverted`), with a test.
- The database authors themselves note that SNR "may not fully indicate" whether QRS duration, T-wave offset or ST
  morphology survive digitisation: the exact question of Paper 2.
- Digitisers: Oxford ECG-Digitiser (2024 winner, BSD-2, weights in repo, expects the 3x4 + rhythm-strip layout) and
  Akershus Open-ECG-Digitizer (CC BY-SA 4.0, weights in repo, seeded random sampling per ECG: a ready source of
  digitisation variance for Paper 1).

## 12 Dec 2026: demo ECGs (PTB-XL fold 10) and what they exposed

`ml/samples/`: 11 real held-out ECGs (normal, AF, LBBB, RBBB, inferior and anterior MI, LVH, first-degree AV block,
PVCs, pacemaker, non-diagnostic T changes), cardiologist-validated, 500 Hz, mV, built by `tools/make_samples.py`
through the product's own input layer. CSV/JSON copies round-trip to the WFDB originals exactly (3 decimals = 1 uV).
- **Measurement failure found:** the anterior MI record (`ptbxl01014_ami`) gives QRS 50 ms, implausibly short; the
  wide-QRS records read correctly (LBBB 138, RBBB 128, paced 134 ms). Add it to the boundary-model test set.
- **Quality gate:** the record PTB-XL's technicians marked with static and burst noise passed as "good"; it was dropped
  from the demos (it would show nothing) and confirms the gate's weak agreement with those notes.

## 12 Dec 2026: browser export (ONNX), checked end to end

The exported graph takes raw millivolts at 100 Hz ([1, 12, T], T from 250 to 60,000) and returns calibrated
probabilities: per-lead scaling, 2.5 s windows every 1.25 s, ensemble mean, per-label temperature and sigmoid are all
inside it, so the web page cannot get preprocessing wrong. torch.export-based exporter, one self-contained file.

| Pilot model (superdiagnostic) | ONNX size | CPU time per 10 s ECG | Max difference vs the evaluation path |
| --- | --- | --- | --- |
| resnet1d_wang | 2.3 MB | 8 ms | 1.8e-7 (300 real ECGs) |
| xresnet1d101 | 134.8 MB | 38 ms | 1.8e-7 (300 real ECGs) |

- **The browser runtime agrees:** onnxruntime-web 1.31 (WASM, run in Node) matches Python to 1.2e-7 on 8 real ECGs of
  10 s and 6.4 s.
- **Product consequence:** resnet1d_wang is 1/60 the size of xresnet1d101 for 0.001 less AUC on the pilot (0.9307 vs
  0.9316, inside each other's intervals). Small models (or a distilled one) are the right choice for the browser; the
  big ones serve as teachers and as the server-side reference.

## 12 Dec 2026: first models on the PTB-XL benchmark (superdiagnostic, 5 labels, official folds)

One seed each, 50 epochs on a Kaggle T4; epoch chosen on fold 9; fold 10 (2,158 ECGs) read once. `results/ptbxl_superdiagnostic_*.json`,
figures under `results/figures/` and `results/runs/*/figures/`.

| Model | Test macro AUC (95% CI) | Label ECE before -> after calibration | Minutes |
| --- | --- | --- | --- |
| xresnet1d101 | 0.9316 (0.9245-0.9382) | 0.0375 -> 0.0256 | 13.5 |
| resnet1d_wang | 0.9307 (0.9237-0.9370) | 0.0293 -> 0.0232 | 2.8 |
| inception1d | 0.9298 (0.9231-0.9363) | 0.0380 -> 0.0282 | 4.1 |

- **In line with the published benchmark** (best superdiagnostic 0.930, Strodthoff et al. 2021); the three are within
  each other's intervals, as the literature says for PTB-XL.
- **Calibration:** per-label temperature, chosen on fold 9 for all three, cut label ECE by about a quarter to a third.
  The reliability curve sits on the diagonal (`reliability_calibrated.png`).
- **Subgroups (xresnet1d101):** women 0.922 vs men 0.941 (n 1,048 / 1,110); age 75+ 0.906 vs under 40 0.931. The same
  pattern holds for all three models. Worth a proper look (intervals, per-label) in the fairness report.
- **HYP (hypertrophy) is the hardest label** (0.907-0.912); NORM the easiest (0.949-0.950).
- Validation loss starts rising after about epoch 25 while AUC keeps creeping up: mild overfitting, handled by choosing
  the epoch on fold 9. Candidates for later: stronger augmentation, label smoothing, shorter schedules.
- xresnet1d101 weights are 129 MB (about 32M parameters): too big for the browser as is; the plan's distillation step matters.

## 12 Dec 2026: signal-quality gate on PTB-XL fold 10 (2,198 ECGs at 500 Hz)

`results/quality_gate.json`, figure `results/figures/quality/quality_gate.png`.
- **No false refusals:** 0 of 1,670 ECGs without a technician noise note were refused; 8% got a warning.
- **Catches real damage:** 3 or 6 leads off, clipping, 0.3 mV and 1 mV noise: refused in 100% (99.9% at 0.3 mV).
  One lead off: always warned, never refused (by design: 11 leads are still readable).
- **Too strict, first version:** 0.1 mV noise refused in 55%, and any 1-3 mV baseline wander refused in 100%, though
  filtering removes wander. Fixed: wander now warns only. Noise strictness must be set by whether the classifier's
  accuracy actually drops at each noise level (to do once the models exist), not by hand.
- **Little agreement with technicians' notes:** flagged 5% of "static noise" records, 30% "burst noise", 34%
  "baseline drift". Their notes include mild noise a reader would ignore; not a target to copy.

## 12 Dec 2026: classical measurements vs GE 12SL (PTB-XL+), fold 10, 2,198 ECGs

Settings tuned on 600 records from folds 1-8 (`qrs_thr` 0.06, T end by threshold 5%), reported once on fold 10.
`results/measurements_vs_12sl.json`, figure `results/figures/measurements/bland_altman.png`. 12SL is a commercial
algorithm, not ground truth: this is agreement, not accuracy.

| | median abs error | within tolerance |
| --- | --- | --- |
| Heart rate | 0.3 bpm | 94.6% within 5 bpm |
| PR | 8 ms | 86.1% within 20 ms |
| QRS | 6 ms | 72.8% within 10 ms |
| QT | 28 ms | 35.5% within 20 ms (only 1,531 of 2,198 had both values) |
| QRS axis | 5.3 deg | 86.8% within 15 deg |

- **QT is the weak point:** a second cluster overshoots by 100-200 ms at long QT (the T-end search runs into the next
  wave), and the main cluster is about 25 ms short. QRS has a smaller cluster 50-100 ms too wide (likely wide or
  fragmented complexes). Next: a small learned boundary model trained against 12SL on folds 1-8.
- The QRS threshold chosen (0.06) sits next to the edge of the grid (0.04 scored almost the same); widen the grid next time.
- The first version found QRS edges by walking out from the R apex, where the slope is briefly zero, and stopped
  early. Scanning in from the window edges fixed it.

## 12 Dec 2026: the original ECG branch, rebuilt from raw PTB-XL 1.0.1 on Kaggle

- **Reproduced exactly:** AUC 0.9423 (95% CI 0.9347-0.9504), ECE 0.0340, Brier 0.0943 on the legacy test split
  (3,207 ECGs, 1,842 abnormal). `results/legacy-cnn-v1_ptbxl-legacy-test.json`.
- **Platt scaling made calibration worse:** ECE 0.0213 and Brier 0.0929 before it, 0.0340 and 0.0943 after. The original
  README claimed Platt scaling "reduced" ECE to 0.034. Lesson for the new models: compare calibration methods on the
  validation fold, and keep "no calibration" as a candidate.
- **Preprocessing is part of the model:** fed raw millivolts instead of per-record z-scored signals, the same network
  drops to AUC 0.749 and flags every healthy ECG (specificity 0.0). The product must apply the exact training
  preprocessing, and a test must guard it.

## 11 Dec 2026: audit of the original system (local reruns, `G:\chandan\.tools\cardiosense-audit`)

- With no ECG uploaded, the old app fed a flat line that the model scores 96% abnormal; 69 of 82 healthy UCI test
  patients came out "Disease".
- The web form encoded chest pain 0-3 and thalassemia 1-3; the model learned 1-4 and 3/6/7. Sensitivity fell from 0.90
  to 0.57 and AUC from 0.93 to 0.80.
- The UCI clinical model falls from AUC 0.93 (random split) to 0.71-0.86 when a whole hospital is held out; the
  "missing value" flags mostly identify the hospital (hospital name alone gives AUC 0.74).
