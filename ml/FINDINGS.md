# Findings log

Things worth keeping for the papers and the product's "How good is this?" page. Each entry: date, what was found, how it
was measured, where the numbers and figures live. Newest first. Numbers come from `results/`, never from memory.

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
