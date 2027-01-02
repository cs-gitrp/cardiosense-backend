# CardioSense

**An ECG reader that says when it can't tell.**

CardioSense reads a heart recording and explains it in plain words: which findings are likely, which are only possible, and where
the recording isn't enough to say. It's an open study project about one question: how do you build a health AI that knows its limits?

[Live demo of the first version](https://cardiosense-gamma.vercel.app/) ·
[The rebuild: code](https://github.com/cs-gitrp/cardiosense-backend/tree/rebuild/phase-0) ·
[Research log](https://github.com/cs-gitrp/cardiosense-backend/blob/rebuild/phase-0/ml/FINDINGS.md) ·
[Website code](https://github.com/cs-gitrp/cardiosense-frontend)

> **Not a medical device, never a diagnosis.** A normal result doesn't rule out a heart attack. With chest pain, trouble breathing or
> fainting, call your emergency number now (112 in India).

## Two versions live in this repository

| | First version | Rebuild |
| --- | --- | --- |
| Branch | `main` (this one) | [`rebuild/phase-0`](https://github.com/cs-gitrp/cardiosense-backend/tree/rebuild/phase-0) |
| When | July 2026 | December 2026 onwards |
| What | one ECG score and one clinical score, combined into a risk percentage | 71 findings on a 12-lead ECG, each called likely, possible, unlikely or "can't tell" |
| Live site | **the demo above still runs this version** | replaces it at launch |

In December 2026 the first version was audited from scratch, as if a stranger had written it. Some of its numbers held, some didn't, and
that led to the rebuild. This page used to advertise the old numbers. Here is what is true.

## What the audit of the first version found

| This page used to say | Measured again |
| --- | --- |
| ECG model: AUC 0.942 | **Holds.** 0.942 (95% interval 0.935 to 0.950) on 3,207 held-out ECGs, rebuilt from the raw data |
| Calibration reduced the error to 0.034 | **The opposite.** The error was 0.021 before that step and 0.034 after it |
| Clinical model: AUC 0.927 | **Only on a random split.** Leave a whole hospital out and it falls to between 0.71 and 0.86. Part of what it had learned was which hospital a patient came from |
| Both scores combined give one risk | **Not safe.** With no ECG uploaded, the app fed the model a flat line, which it scores as 96% abnormal. 69 of 82 healthy test patients came out as "Disease" |

The web form also sent some answers in codes the clinical model had never learned, and its sensitivity fell from 0.90 to 0.57. So look
at the demo as a piece of software, and **don't use its result for your own heart**.

## How good the rebuild is

Everything below was measured on ECGs the models never saw. Each number leads to the file it comes from.

**Reading a 12-lead ECG** (PTB-XL, official test fold, 2,198 ECGs, 71 findings)

- Average AUC **0.938** (1.0 is perfect, 0.5 is a coin toss; 95% interval 0.929 to 0.950), calibration error 0.006
  ([model card](https://github.com/cs-gitrp/cardiosense-backend/blob/rebuild/phase-0/ml/registry/ptbxl71-combined-v1/bundle.json)).
- It uses the word "likely" only for findings where that call has earned it: **88%** of those 1,724 calls matched the cardiologists'
  label. Rarer findings say "possible", because there only 24% did
  ([every finding](https://github.com/cs-gitrp/cardiosense-backend/blob/rebuild/phase-0/ml/results/evidence/call_accuracy.json)).
- On an average ECG it answers "can't tell" for about 30 of the 71 findings. That is the price of not guessing.

**In hospitals it had never seen** (five hospitals in the US and China, 15,000 ECGs, no retraining)

| Hospital | Findings compared | There | At home, same findings |
| --- | --- | --- | --- |
| SPH, Shandong | 12 | 0.950 | 0.976 |
| CPSC 2018, China | 6 | 0.934 | 0.979 |
| Ningbo | 14 | 0.913 | 0.959 |
| Chapman-Shaoxing | 17 | 0.910 | 0.961 |
| Georgia, US | 17 | 0.875 | 0.962 |

Every hospital is a drop, and the website says so
([files](https://github.com/cs-gitrp/cardiosense-backend/tree/rebuild/phase-0/ml/results/external)).

**Measuring the waves** (against GE's 12SL hospital software): half of the QT, QRS and PR intervals are within **3.8, 2.6 and 3.6 ms**
([file](https://github.com/cs-gitrp/cardiosense-backend/blob/rebuild/phase-0/ml/results/delineation/delineation_vs_12sl.json)).

**Where it ends.** One lead, as on a watch, can only speak about rhythm. Phone photos of paper are the hardest input. No version claims to
detect a heart attack.

## How it's built

- **Rules before results.** The pass mark is written down before a test is run and isn't moved afterwards. What fails is published too:
  an [image test for doubt](https://github.com/cs-gitrp/cardiosense-backend/blob/rebuild/phase-0/ml/FINDINGS.md) that didn't beat the simple way, a
  generated "normal twin" that didn't ship.
- **No patient in both training and test**, and every choice is made on a separate fold.
- **Every number on the site comes from a result file** in the repository, never typed by hand.
- **Emergencies are decided by fixed rules**, not by a model.
- FastAPI, ONNX Runtime (no PyTorch on the server), a fine-tuned ECG foundation model beside small networks, LightGBM, and tests that read
  the same demo ECGs on every change.

## Run the rebuild

```bash
git clone -b rebuild/phase-0 https://github.com/cs-gitrp/cardiosense-backend
cd cardiosense-backend
git lfs pull                                  # the models
pip install -r api/requirements.txt           # Python 3.11
PYTHONPATH=ml uvicorn api.main:app --port 8000
```

Then open `http://localhost:8000/docs`. The
[API guide](https://github.com/cs-gitrp/cardiosense-backend/blob/rebuild/phase-0/api/README.md) explains every answer.

## What is on this branch

The first version as it runs today: `app/` (the API), `ml_artifacts/` (its models), `research/` (its notebooks and the decisions behind
them) and `sample_data/`. It stays as it was until the rebuild goes live.

## Data

[PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) (CC BY 4.0),
[PhysioNet Challenge 2021](https://physionet.org/content/challenge-2021/1.0.3/), SPH Shandong, and
[UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease). All public and de-identified.

## Author

**Chandan Singh**, B.Tech CSE (AI/ML) ·
[LinkedIn](https://linkedin.com/in/chandan-singh-a23563304) · [GitHub](https://github.com/cs-gitrp) ·
[Certifications](https://credly.com/users/chandan-singh.f55fc216)
