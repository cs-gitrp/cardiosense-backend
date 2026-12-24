# CardioSense API v2

Research demonstration, not a medical device. Separate from the old `app/`, which serves the live site until the
rebuild ships.

## Run

```
pip install -r api/requirements.txt          # no PyTorch/TensorFlow: models are served from ONNX bundles
uvicorn api.main:app --port 8000             # from the backend root; ml/ must be on PYTHONPATH (see tests/conftest.py)
pytest -q api/tests                           # needs api/requirements-dev.txt
```

Measured on 12 Dec 2026 in a clean environment with only `api/requirements.txt`: 23 API tests pass, and the process
holds about 245 MB after analysing three ECGs and a clinical estimate.

## Endpoints

| | |
| --- | --- |
| `GET /health` | status and version |
| `GET /v1/samples`, `GET /v1/samples/{name}` | demo ECGs (PTB-XL fold 10, CC BY 4.0), inspected |
| `GET /v1/samples/{name}/analyze` | a demo ECG, inspected and read by the model, with the textbook criteria |
| `GET /v1/ecg/formats` | the formats an upload may have: name, extensions, how to export it, limits, and `checked_on` (what its reader was really checked on) |
| `POST /v1/ecg/inspect` | upload (WFDB, CSV, JSON, NPY, EDF, GE MUSE XML, Philips ECG XML, HL7 aECG XML, DICOM, Apple Watch, zip): signal for the viewer, every assumption made while reading, quality, measurements |
| `POST /v1/ecg/analyze` | the same plus the model's reading: per statement a probability, a call (likely / unlikely / can't tell: class-conditional conformal, each wrong for at most alpha of the true class), the best-F1 flag, test AUC; or the reason it declines. Plus `measured_findings`, `criteria`, `council`, `map` and `heart_age`, and `in_testing` per statement (below) |
| `POST /v1/ecg/perturb` | break it yourself: JSON `{"sample": "<demo name>", "seed": 0, "damage": {...}}` with any of `white_noise_mV` (0-1), `mains_50hz_mV` (0-1), `emg_burst_mV` (0-1), `wander_mV` (0-4), `leads_off` (flat), `leads_missing` (not recorded), `swap` (`LA-RA`, `RA-LL`, `LA-LL`); the damage functions are the ones the quality gate and swap check were validated with. Returns the analysis plus `perturbation` (the validated request) |
| `GET /v1/model`, `GET /v1/models` | the primary bundle, or all served bundles: statements, cut-offs, conformal fits, test numbers (per lead scenario), limitations |
| `GET /v1/clinical/form`, `POST /v1/clinical/predict`, `GET /v1/clinical/model` | Clinical Risk Lab (UCI, four hospitals, 1980s angiography referrals) |
| `POST /v1/ecg/watch` | watch ECGs: per strip, the beats and their classes, rate, irregularity, noise per 5 s, the reason for the watch's label, the lead-I rhythm reading and a display signal; errors per file (see below) |
| `GET /v1/watch/model` | the beat classifier's card (AAMI test numbers, limitations), the rhythm model's lead-I numbers, the rules' sources |
| `GET /v1/evidence/subgroups[?code=]` | every finding's PTB-XL fold-10 numbers (served path) overall, by sex and by age band: AUC with 95% CI, sensitivity / specificity / PPV at the cut-off with the four counts, `n` and positives everywhere, `too_few` under 10 positives; macro AUC per group; calibration curves per finding group |
| `GET /v1/failures`, `GET /v1/failures/{code}` | failure gallery: per finding, fold-10 confident misses, false alarms and can't-tell positives, chosen by rule (never by hand), each with its labels, our probability, cut-off, call, quality and the likely reason; codes are case-insensitive |
| `GET /v1/twin/model` | the normal twin's card: how its library was chosen, its calibration and where it comes from (503 without the library) |
| `GET /v1/neighbours/{ecg_id}`, `GET /v1/neighbours/model` | one recording the map put near a reading: its average beat, measurements and the cardiologists' labels, or its card (503 without the bundle, 404 for a recording with no measurable beat) |
| `GET /v1/map/meta` | the model's map: number of points, k, PCA/int8 quantisation, UMAP settings, familiarity calibration and its measured power, neighbour agreement, and the list of asset files with sizes and SHA-256 |
| `GET /v1/heart-age/model` | heart age's card: data, split, the conformal 90% range, test coverage overall / by sex / by age band, external checks, limits; 503 when this server has no heart-age bundle |

| `GET /v1/council/model` | the classical reader finding by finding, and what the three readers' agreement was worth; 503 when this server has no classical bundle |
| `POST /v1/clear`, `GET /v1/clear` | "Was this clear?" on an atlas page or the guide: two counts per page. No text, no reading, no id, no cookie, and no row per answer, so nothing records when anyone read anything. `page` must be one of the site's own pages (worked out from site.json and the library), else 422; 503 when no store is set up. Every answer carries its own caveat: one answer per browser is a courtesy, not a guarantee |
| `GET /v1/readings/status`, `GET /v1/readings`, `PUT`/`GET`/`DELETE /v1/readings/{id}` | the one thing an account adds: readings kept across devices, encrypted in the browser so this server cannot read them. Scoped by the user id out of the token, never by anything the caller sends; at most 50 a person (`cs-key-check`, the browser's key proof, is outside the count), 2 MB each; 503 when sync is off, saying the reading is still in the browser |
| `GET /v1/account/status`, `GET /v1/account` | signing in, which **nothing on this site requires**. An account only adds keeping readings across devices. Tokens are issued by Supabase and checked here against the project's **public** ES256 key, so this server can verify a token but cannot mint one; 401 for a bad token, 503 when sign-in is not set up, and no token at all is the normal case, not an error |
| `GET /v1/research` | the research desk: each experiment's question, the rule fixed before the answer, what happened, whether it is in the product, and every figure resolved from the results file that produced it. The register holds pointers, never numbers, so a figure exists once; one that no longer resolves comes back as `{"value": null, "missing": true}` and the test over the register fails |
| `POST /v1/guide/chat/stream` | the same checked answer as `/chat`, with `stage` events while it works (server-sent events: stage..., answer, done; a failure becomes `error` and still closes). The model's draft is never streamed: an answer is shown once it has passed its checks, or not at all |
| `GET /v1/guide/model` | how CardioBot did on its own question set: every check with its count and a 95% Wilson interval, by language and by category, and how many answers a model wrote (503 without the run's file) |
| `GET /v1/image/model` | how well the pinned digitiser recovers the signal: SNR by source and variant, per lead, the pages it failed, what the served endpoint managed end to end, and when it refuses a picture |
| `GET /v1/guide/status`, `POST /v1/guide/chat`, `POST /v1/guide/appointment` | the guide (CardioBot): one checked answer about a reading, or 3-5 questions for the doctor (below) |
| `POST /v1/ecg/image`, `GET /v1/image/status` | a photo, scan or PDF of a paper ECG: digitised signal, overlay geometry, per-lead image quality, the printed text (statements in plain words, header, printed vs measured), then the normal reading (below) |

### Textbook criteria (`criteria` in every analysis)

Next to the model's reading, never instead of it: published ECG rules applied to the same measurements
(`ml/cardiosense_ml/criteria.py`). Thresholds are the published ones, fixed and never tuned: AHA/ACCF/HRS 2009 Parts
III-VI and the Fourth Universal Definition of MI (2018). Adding this field changed no other field (tested).

```
"criteria": {
  "version": "1",
  "rules": [{"rule": "complete_rbbb", "name": "...", "status": "met" | "not_met" | "not_measurable",
             "values": {...the numbers it used...}, "source": "guideline and the criteria in words",
             "statements": ["CRBBB"], "reason": "only when not measurable"}, ...],
  "statements": [{"code": "CRBBB", "rules": ["complete_rbbb"], "rules_verdict": "met", "model_call": "likely",
                  "model_probability": 0.92, "model_calls_it": true,
                  "agreement": "agree" | "model_only" | "rules_only" | "not_measurable" | null}, ...],
  "morphology": {"ok": true, "leads": {"V1": {"pattern": "rSR'", "r_mv": ..., "st60_mv": ..., ...}, ...},
                 "unusable": {"V6": "not recorded"}, "qrs_boundaries": {"source": "learned", ...}},
  "patient": {"sex": "m" | "f" | null, "age": ...}, "note": "..."
}
```

Rules: complete and incomplete RBBB and LBBB, non-specific IVCD, LAFB, LPFB, left and right axis deviation, LVH
(Sokolow-Lyon, Cornell by sex, either), RVH, low voltage (limb, chest), short PR, first-degree AV block, long QTc (by
sex), and pathological Q waves, ST elevation and ST depression in the inferior, anterior and lateral territories (two
contiguous leads; ST at J+60 ms against the PR baseline; V2-V3 ST thresholds by sex and age).

- `not_measurable` is never `not_met`: a missing, partly recorded or unreadable lead, a value marked `check`, a
  recording below 250 Hz, or a sex- or age-specific threshold that depends on what the file does not say (unknown
  sex counts as both sexes). With left bundle branch block, the Q-wave and ST rules are not applicable.
- `agreement`: the model "calls" a statement when its call is `likely` (or, where calls are not calibrated, when it
  is flagged); `null` when no model read the ECG or the model has no such statement.
- Validation against PTB-XL's cardiologists (folds 10 and 9): `ml/results/criteria_validation.json`, summarised in
  `ml/FINDINGS.md`.

### When a recording is refused

`diagnosis.status` is `refused`, with a `reason`, no statements, and no map, heart age or council. If the trace itself could
not be read (quality `unreadable`, or a signal traced from a photo), `measurements` is `{"ok": false, "reason": "..."}` too,
so no finding, rule or question can be built on it. A clean recording no model takes, such as one lead, keeps its
measurements. In every reading, a value named in `measurements.check` is probably a failed measurement: do not print it as a
number, and note that no finding or rule uses it.

### Likely or possible (`in_testing`)

Every entry of `diagnosis.statements` also has `in_testing`: what its "likely" call was worth on the test ECGs.

```
{"word": "possible", "right": 1, "calls": 19, "share": 0.0526, "ci95": [0.0094, 0.2464]}
```

- A `likely` call limits false alarms per ECG, so for a rare finding most of them can still be wrong. Say "likely" only
  when `word` is `likely` (26 findings); otherwise say "possible" (45). `call` is never changed.
- `share` and `ci95` are `null` under 10 calls (too few to judge). `right` and `calls` are `null` too for the light and
  partial bundles, which were not measured this way; `word` still applies.
- Rule, numbers and limits: `ml/cardiosense_ml/evidence/calls.py`, `ml/results/evidence/call_accuracy.json`.

### The council of readers (`council` in every analysis)

Three readers per finding: the deep model, a classical model with reasons, and the textbook rules. Results, rules and
limits: `ml/FINDINGS.md`, 21 Dec 2026. It never changes another field.

```
{"available": true, "reason": null,
 "findings": [{"code": "CRBBB", "name": "...", "model": {"call": "likely", "probability": 0.92},
   "classical": {"call": "likely", "probability": 0.88, "reason": null,       reason: why it has no call for this finding
     "reasons": [{"measurement": "qrs_net_V1_mv", "words": "net QRS direction in V1", "value": 0.33, "unit": "mV",
                  "usual": [-0.4, -0.06], "effect": "raised", "contribution": 2.59, "text": "..."}]},      up to 3
   "rules": {"verdict": "met", "call": "likely", "rules": ["complete_rbbb"], "reason": null},
   "agreement": "agree" | "disagree" | "can't tell" | null,        null: the classical reader does not cover it
   "votes": {"yes": 3, "no": 0, "none": 0},
   "meaning": {"model_right": 0.857, "ci95": [0.725, 0.971], "calls": 42, "scope": "this finding" | "all findings"} | null}],
 "summary": {"agree_present": ["CRBBB"], "disagree": [], "cant_tell": [...], "agree_absent": 25, "not_compared": 24},
 "disagreement_carries_information": {"likely": true, "unlikely": true}, "reader": {...}, "note": "..."}
```

- `meaning`: how often the deep model's call was right on the test ECGs when the readers stood like this.
- `usual`: the middle 90% among normal training ECGs. It is not a clinical reference range.
- `{"available": false, "reason": "...", "findings": []}` for short, partial, photo-traced 3x4 or refused recordings, or
  when the server has no classical bundle. `GET /v1/council/model` is the card (503 without the bundle).
- Wording: the two models learned from the same ECGs, so never present agreement as independent proof. A finding worded
  "possible" (`in_testing`) stays "possible" even when all readers agree.

### Heart age

`heart_age` in full 12-lead readings of the combined bundle (model, rules and results: `ml/FINDINGS.md`, 19 Dec 2026):

```
{"estimate_years": 71, "interval_90": [51, 84],        the range is the answer; the estimate (the median) is secondary
 "calibrated_on": "6,640 held-out CODE-15% ECGs (Brazil)",
 "coverage_test": 0.901, "coverage_external": [0.838, 0.865],      how often the range held: test, other hospitals
 "for_your_age": {"band": "75+", "coverage_test": 0.848, "usual_gap_years": -6.2, "middle_90_gap_years": [-18.5, 2.0],
                  "n": 2276} | null,                                       null when the file does not state an age
 "model": {"name": "heart-age", "version": "1.0.0"}, "note": "..."}
```

`null`: not a full 12-lead 10 s recording, a refused reading, a stated age under 17, a signal traced from a photo, no
bundle on this server, or it failed (it never fails the reading). The card (`GET /v1/heart-age/model`) has every age
band, so a page that knows the person's age another way can show the usual gap itself.

### Normal twin (`twin` in every analysis)

"What would normal look like": the person's median beat next to a real normal ECG of **another person**, the nearest at
a similar rate and axis. It is not a prediction of the person's own heart, and the answer says so (`note`). Code:
`ml/cardiosense_ml/twin/`; rules, calibration and validation: the docstring of `twin/build.py`, `ml/results/normal_twin.json`
and `ml/FINDINGS.md`. Adding this field changed no other field (tested).

```
"twin": null                          this server has no library (or the comparison failed; the reading is not affected)
"twin": {
  "version": 1,
  "status": "ok" | "reads_normal" | "unavailable",
  "reason": {"code": "refused" | "needs_full_12_leads" | "not_measured" | "no_close_rate" | "no_close_axis" |
                     "no_close_match" | "photo" | "child", "text": "..."} | null,   only when unavailable (the rest is empty)
  "twin": {"ecg_id": 1234, "age": 61, "sex": "m" | "f", "model_reads_normal": bool},   a PTB-XL record; ages over 89 are 90
  "match": {"distance", "n_candidates", "library_size", "tier", "relaxed": ["age" | "sex" | "rate_and_axis"],
            "heart_rate_bpm": {"you", "twin"},
            "axis_deg": {"you", "twin", "diff", "matched_to", "outside_usual_range": bool}},
  "beat": {"fs": 250, "t0_index": 100, "units": "mV", "leads": [12 names],
           "you": [[280 values] per lead, or null for a lead that cannot be read], "twin": [[280 values] per lead]},
                                      sample t0_index is QRS onset in both, so they can be drawn on one axis and morphed
  "segments": [{"id": "P" | "QRS" | "ST" | "T", "name", "compared", "score", "notable", "leads": ["V5", ...],
                "you_ms": [from, to] | null, "twin_ms": [from, to] | null}, x4],            ms from QRS onset
  "differences": [{"segment", "feature": "pr_ms" | "qrs_ms" | "qtc_ms" | "p_mv" | "r_mv" | "s_mv" | "q_mv" | "st60_mv" | "t_mv",
                   "name", "lead": "V5" | null, "you", "twin", "diff", "unit": "ms" | "mV", "usual", "score", "notable",
                   "only_downward": "you" | "twin" | "both" | null,   a QS complex: feature "q_mv", but never call it a Q wave
                   "text": "Your QRS is 40 ms wider here (138 ms, theirs 98 ms)."}, ...],
                                      every interval, plus the notable wave heights (at most 3 leads each), notable first
  "p_wave": {"compared": bool, "reason": "..." | null},
  "notes": [...], "note": "This is another person's real ECG ...", "limits": "how often marks pointed at the right part",
  "attribution": {"source", "licence", "url", "changes"}
}
```

- `notable`: larger than normal people show against their own nearest normal ECG (calibrated on PTB-XL fold 9 so that
  about 5% of normal ECGs get any mark). `usual` is that limit for the feature. No mark does not mean no finding:
  on fold 10 the marked segment was the one the label is about for 82% of bundle branch blocks (target 80%), but only
  51% of first-degree AV blocks (target 80%), 35% of LVH and 27% of ST/T labels (target 60%): `limits` says so.
- `model_reads_normal` false: cardiologists called the twin normal, our own model did not flag it as normal. 31% of the
  twins of abnormal ECGs are like that (the pre-registered target of 95% normal failed): the nearest normal ECG to an
  abnormal one is often a borderline one. A note says so.
- `reads_normal`: the product reads the ECG as normal. The twin is there, but nothing is marked notable.
- Atrial fibrillation or flutter, paced rhythm, second- or third-degree block, or no P wave found: P and PR are not
  compared (`p_wave.reason`), everything else is.
- An axis outside -30 to 90 degrees is matched to the nearest usual axis, and is itself a difference
  (`match.axis_deg.outside_usual_range`).

### The guide (CardioBot)

Code: `ml/cardiosense_ml/guide/` (flow in `pipeline.py`), endpoints in `api/guide.py`. Nothing is stored: the
browser sends the reading (or a demo reading's id) and the whole conversation with every message.

`POST /v1/guide/chat`

```
{"reading": {...the /v1/ecg/analyze answer...} | "reading_id": "ptbxl00172_crbbb",   one of the two
 "messages": [{"role": "user" | "assistant", "content": "..."}],                 up to 30, each up to 2000 chars;
                                                                                    [] gets the greeting
 "lens": "me" | "learner" | "clinician", "language": "auto" | "en" | "hinglish",
 "tapped": {"lead": "V2", "t_ms": 1240, "wave": "P" | "PR" | "QRS" | "ST" | "T" | "QT" | "U" | "between" | "noise"}}
->
{"kind": "answer" | "emergency" | "refusal" | "follow_up" | "off_topic" | "greeting",
 "answer": "Your QRS duration is 133 ms (usual under 120 ms), outside the usual range [1]. ...",
 "citations": [{"ref": 1, "kind": "reading", "field": "measurements.qrs_ms", "label": "QRS duration", "value": "133 ms"},
               {"ref": 2, "kind": "finding", "code": "CRBBB", "field": "diagnosis.statements.CRBBB", "call": "likely", "probability": "92%"},
               {"ref": 3, "kind": "library" | "glossary" | "habit" | "model_card" | "criteria", "sources": [{"title", "ref", "url"}], ...}],
 "follow_up": {"kind": "symptoms" | "medicines", "question": "...", "chips": ["No symptoms", ...]} | null,
 "chips": ["What does my reading show?", ...],                                   suggested next messages
 "language": "en" | "hinglish", "detected_language": "en" | "hinglish" | "devanagari" | "unknown",
 "flags": {"red_flag", "refused", "fallback_used", "follow_up", "off_topic", "injection", "not_configured"},
 "provider": {"provider": "groq", "model": "..."} | null}
```

**Without a reading** (since 21 Dec 2026): leave out both `reading` and `reading_id` and the guide talks about hearts, ECGs, habits
and this site, from the findings library, the glossary and `ml/cardiosense_ml/guide/data/site.json` (what each page does; keep it
up to date when a page changes). Same response. Red flags and refusals still come before any model; it never states anything
about the person's own heart, and says how to open a reading instead. `tapped` is ignored. Two additions, with or without a reading:
- `"page"`: the site path the person is on (up to 80 characters, used only if `site.json` knows it), so it can help with that page.
- citations of `"kind": "site"`: `{"ref", "kind", "id", "label", "url"}`, where `url` is a path on this site ("/lab/break-it").
`POST /v1/guide/appointment` still needs a reading (422).

`[n]` markers in `answer` point at `citations[].ref`: the website renders them as links to the reading field, the
atlas page, the habit's source page or the model card. `POST /v1/guide/appointment` takes `reading` / `reading_id`,
`language` (`en` | `hinglish`) and `lens`, and returns `{"language", "questions": [{"text", "plain", "based_on",
"citations"}], "note"}`. `GET /v1/guide/status` says `{"configured": bool, "models": [{"provider", "model"}]}` (never
the keys), so the panel can show "the guide isn't set up yet" before anyone types.

In order, for every message:

1. **Red flags** (`redflags.py`, rules, before anything else): chest pain, fainting, breathlessness, a heart attack
   happening now, in English, Hinglish (loose spellings: "seene me drd", "sans nhi aa rhi", "behosh") and Devanagari;
   plainly negated mentions ("seene mein dard nahi hai") excepted. Answer: call 112, no model call.
   `flags.care` says what the card is about: `heart`, `collapse` (not breathing or responding, or an overdose), `stroke`, or
   `self_harm`. Every one has fixed words, in both conversations, with or without a reading, and no model is asked. `self_harm`
   leads with Tele MANAS, 14416 (India's free, day-and-night mental-health line), then 112; the rest lead with 112.
2. **Policy** (`policy.py`): medicine / dose / stopping a medicine, treatment, diagnosis ("is it a heart attack", "do I
   have afib"), setting a doctor aside, prompt injection (including a stated number that is not the reading's: "my QRS
   is 200"), off-topic, small talk, data the guide does not have (cholesterol, an older ECG), a tap on an unreadable
   part. Each gets a fixed, kind answer that still shows what the reading shows (with citations); no model call.
3. **Follow-up**: "is this serious?" (when the reading has anything that is not calm) asks about symptoms first; "why
   is my QTc long?" asks about regular medicines; each at most once, with quick-reply chips.
4. **Model**: the fact sheet (`facts.py`: findings by call with our own names, measurements with usual ranges, quality,
   textbook agreement, routing, limitations, the tapped wave) and 4 retrieved chunks (`retrieval.py`, BM25 over the
   71-finding library, the habits, a glossary and the model cards) go to the model, which must write numbers and
   finding names as placeholders (`{n3}`, `{f1}`, `{c1}`). The server fills them, then rejects the answer if any
   number is not in the facts, a number is pinned on the wrong measurement, a required finding name is missing, a
   finding is given the wrong call, it diagnoses or gives treatment / medicine advice, it is in the wrong language,
   or it uses markdown. One stricter retry, then a template built only from facts (`templates.py`).
5. **Citations**: every sentence that used a fact or a source carries its tag.

Providers (`providers.py`, plain HTTP with httpx, no SDKs): Groq (OpenAI-compatible chat completions) first, then
Gemini (`generateContent`). Timeouts and server errors are retried once; a rate limit, bad key or unknown model moves
to the next. Without any key the guide still runs: red flags, refusals, follow-ups and template answers work, and
`flags.not_configured` is true.

| Setting | default | |
| --- | --- | --- |
| `GROQ_API_KEY`, `GEMINI_API_KEY` | none | from the environment, or a `.env` file (backend root, or `CARDIOSENSE_ENV_FILE`); never logged |
| `GUIDE_GROQ_MODELS` | `qwen/qwen3.8-27b,openai/gpt-oss-120b` | comma-separated, tried in order (after Gemini) |
| `GUIDE_GEMINI_MODELS` | `gemini-3.5-flash-lite,gemini-3.1-flash-lite` | comma-separated, tried in order (first) |

Not streamed on purpose: an answer is checked as a whole before anyone sees it.

Evaluation (`ml/cardiosense_ml/guide/eval/`): `questions.jsonl` (389 questions, English and Hinglish, built by
`build_set.py` over the 11 demo readings in `eval/readings/`), scored by `score.py` against the reading JSON itself.
`python -m cardiosense_ml.guide.eval.run` runs it with the scripted fake model (`ml/results/guide_eval_fake.json`);
`--mode live [--judge]` with the real providers when keys are present, under 90% of each free tier and resumable;
`--mode compare --models groq:...,gemini:...` runs a stratified subset through each model. The website's library
snapshot (`data/library.json`) is refreshed with `node ml/cardiosense_ml/guide/export_library.mjs <frontend checkout>`.

Every error has the same shape: `{"error": "...", "problems": [...]}` (`problems` when there are several).
Uploads: 25 MB, enforced while the bytes arrive. Nothing uploaded is stored or logged.

## Hospital files: GE MUSE, Philips, HL7 aECG, DICOM

Sent to `/v1/ecg/inspect` or `/v1/ecg/analyze` like any other file, recognised by what they hold, not by their name.
`summary.source` is `muse-xml`, `philips-xml`, `hl7-aecg` or `dicom`. `fs` and `units` sent with them are ignored: the
file states both, and one that does not is refused. Readers: `ml/cardiosense_ml/io/` (`hospital.py`, `xli.py`,
`dicom_ecg.py`, `xmltree.py`); the list the API serves: `formats.py`.

| | Read | Checked on |
| --- | --- | --- |
| GE MUSE XML | the Rhythm waveform; 8 stored leads, III, aVR, aVL, aVF computed; each lead's CRC-32 checked | a real MUSE 9 / MAC 55 export: checksums of all stored leads, the machine's own averaged beat |
| Philips ECG XML 1.03, 1.04 | XLI (LZW + second differences) or plain; the limb leads stored as differences restored; the calibration pulse at the end cut off | four real recordings, three of them in the test suite (HeartStart MRx, PageWriter Touch, PageWriter TC): the machine's 1 mV pulse comes out as 1 mV in all 12 leads, and its averaged beats match |
| HL7 aECG | the RHYTHM series; origin, scale and units per lead | **only the standard's own example** (Mortara ELI 250). No export from a hospital system was found |
| DICOM | the rhythm group with the most leads; sensitivity, correction factor, baseline, padding; leads by SCP-ECG or MDC code, else by name; implicit, explicit and big-endian | three real files (Mortara EL250, GE Marquette MACLAB, BioSignal converter), against pydicom's own scaling |

All four were also checked with the demo ECGs written in each format and read back: every sample within half a step of
the format's resolution (computed MUSE leads within 6.4 uV), probabilities within 0.01, the same calls except one that sits exactly on its
cut-off (`ptbxl00057_norm`, sinus rhythm). Big-endian DICOM, uncompressed Philips files and MDC lead codes were checked
only on files we wrote.

Refused, with the reason: files with only averaged beats or no waveform, leads that start at different times,
compressed or deflated DICOM, DICOM that holds a PDF or picture, GE CardioSoft XML, anything without a stated rate, gain
or unit. If a file holds several recordings, the one with the most standard leads is read and a note says so.

Age (years, also from months, weeks or days) and sex are read when stated; without an age it is worked out from the
birth date. Philips' `defaultage` is a machine setting and is ignored. Names, identifiers, dates and free text are
dropped inside the parser, so no response, error or log can hold them. Uploads are untrusted: no XML entities or
external references, limits on elements, nesting, single tags, samples and DICOM elements, strict base64.

## Photo reading: `POST /v1/ecg/image`

Multipart: `file` (one PNG, JPG, HEIC, WebP, or a PDF: its first page), optional `layout` (`3x4`, `6x2`, `12x1`,
`6x1`; sent after a `layout_unknown` refusal, when the person picked their layout). At most 20 MB and 50 megapixels;
same rate limit as the other POSTs. Nothing is stored. `GET /v1/image/status` says whether photo and text reading are
available on this server, the layouts and formats, and the licences.

Code: `ml/cardiosense_ml/vision/photo.py` (uploads, geometry, quality, refusals), `open_ecg_runner.py` (the digitiser,
torch side), `ocr.py` (text, header, printed vs measured), `statements.py` + `statements.json` (the translator),
`open_ecg_layouts.yml` (layouts), `render.py` (test printouts).

Steps: decode (EXIF orientation applied; a PDF page rendered at 200 dpi, its text layer kept) -> the digitiser
(Open-ECG-Digitizer, below: perspective correction, grid and pixel size, segmentation, trace extraction, layout
matching) -> the 12-lead signal at 500 Hz with **NaN wherever the page does not show a lead** (a 3x4 page shows each
lead for 2.5 s and lead II for 10 s: about 69% of the grid is empty by design) -> `analyze()`, exactly as for a file.
The signal never goes through the file-upload check that refuses more than 20% missing samples (FINDINGS, 17 Dec):
the lead-presence-aware model (`ptbxl71-partial`) reads it, and the reading says `"leads": {"scenario": "print3x4"}`
with that model's test AUC on printouts. Age and sex read from the printout's header are given to the reading (sex
decides some thresholds), and a note says so.

`200`: everything `/v1/ecg/analyze` returns (`summary.source` = `"photo"`), plus:

```
"image": {
  "width", "height",                     the uploaded image's pixels (after EXIF orientation): every coordinate below
  "kind": "png" | "jpeg" | "webp" | "heic" | "pdf",
  "layout": "3x4" | "6x2" | "12x1" | "6x1" | "unknown",
  "layout_detail": {"tool_layout": "3x4+1R", "matching_cost": 0.08, "lead_labels_found": 8, "picked_by_person": null},
  "rotation": {"turned_90": false, "upside_down": false, "perspective_corrected": true},
  "scale": {"px_per_mm", "mm_per_s": 25, "mm_per_mV": 10, "seconds": 10, "measured_seconds": 9.97},
  "leads": {"V1": {"boxes": [[[x, y] x4 corners]], "traces": [[[x, y], ... up to 400 points]]}, ...12 leads},
  "quality": {"what": "...", "thresholds": {...},
              "leads": {"V1": {"recovered": 0.99, "confidence": 0.54, "level": "full" | "partial" | "little" | "not_found" | "unknown"}},
              "levels": {...}, "accuracy_by_image_kind": {"median_snr_db": {"clean render": 19.6, "phone photo": 0.0, ...}}},
  "digitiser": {"tool": "Open-ECG-Digitizer", "commit", "licence": "CC BY-SA 4.0", "seconds", "device"}
},
"printout": {
  "available": true, "text_source": "ocr" | "pdf text", "engine", "lines_read",
  "header": {"date": {"iso": "2026-11-12", "text": "12/11/2026", "format": "dd/mm/yyyy", "ambiguous": true} | null,
             "time": "10:41", "age_years", "sex": "m" | "f", "heart_rate_bpm", "pr_ms", "qrs_ms", "qt_ms", "qtc_ms",
             "axes_deg": {"p", "qrs", "t"}},                     never names or IDs
  "statements": [{"text": "Possible Left atrial enlargement", "matched": "LAE" | null, "ptbxl": "LAO/LAE" | null,
                  "plain": {"en", "hinglish"} | null, "machine_unsure": "possible" | null, "match_score",
                  "overrule": {"source", "rate", "says", "reference", "reference_status"} | null, "urgent",
                  "our_call": {"code", "name", "call", "probability"} | null,
                  "parts": [...the same, per part, for "Sinus rhythm with 1st degree A-V block"]}],
  "unmatched", "general_overrule": {"rate": 0.313, ...},
  "measured_vs_printed": [{"field": "pr_ms", "printed": 164, "ours": 210.0, "difference": 46.0,
                           "tolerance": "30 ms", "flag": true, "note": null}],
  "note"
},
"timings": {"digitiser_s", "text_s", "reading_s", "total_s"}
```

- **Per-lead quality** says how much of each lead the digitiser traced, from its own outputs. It is NOT accuracy and
  NOT a doubt about the reading (the Paper 1 pilot was a NO-GO, FINDINGS 17 Dec; and measured 18 Dec on 288 leads of
  24 real D0 pages, `confidence` did not track the per-lead SNR: Spearman -0.18; `recovered` -0.04).
  `recovered` = fraction of the lead's printed window (its layout cell; the whole width for a rhythm strip) where a
  trace was found; `confidence` = median segmentation probability (the tool's normalised signal map, 0-1) under the
  traced points; `level`: `full` (recovered >= 0.9), `partial` (>= 0.5), `little`, `not_found`. How good a photo
  read is depends on the kind of image: `accuracy_by_image_kind` carries the measured median SNR per kind
  (`ml/results/photo_e2e_kaggle.json`) for the page-level wording; a learned per-lead error model is the camera
  coach's job (plan B3.2).
- **Overlay**: `boxes` are the lead's layout cell, `traces` the line the digitiser followed, both mapped back through
  the tool's crop, 90 degree turn and perspective warp to the uploaded image (checked: the warped image correlates
  0.95 with the aligned image at zero offset; overlay drawn over a real D0 page lands on the printed traces).
- **Printed vs measured**: flagged when |ours - printed| exceeds rate max(5 bpm, 10%), PR 30 ms, QRS 20 ms, QT and
  QTc 40 ms (ours: Bazett), QRS axis 30 degrees. Fixed rules, not measured on photos yet: they allow for our learned
  boundaries' error against GE 12SL on files (2.6-3.8 ms median) plus an unmeasured digitisation error.
- **Dates** are read day first (dd/mm/yyyy, dd-mm-yy, dd.mm.yyyy: the Indian order) unless the year comes first;
  month names either way ("12 Dec 2026", "Dec 12, 2026", "12-DEC-26"). Valid both ways with both numbers <= 12 ->
  `ambiguous: true` (the website should ask). Dates after today or before 1950 are ignored.
- **Statements**: lines that are not header fields, lead labels or settings, matched to the dictionary (exact, then
  without spaces, then fuzzy >= 0.86, then split at "with", ";", "and", ","); an unknown line comes back verbatim with
  `matched: null`. Lines with names, IDs, hospital or doctor fields are never returned. Overrule numbers are from the
  GE 12SL study of 159,630 reports (31.3% modified; "anterior infarct" deleted in 44.6%; prolonged QT most often
  added) and a Weill Cornell rhythm study (13.2% wrong, paced rhythms 45.7% of errors), as summarised in
  `plans/product-research-2026-12-16.md`: `reference_status: "secondary"` until the primary papers are cited.

Refusals (`{"error", "code", ...}`): `415 unsupported` (not PNG/JPG/HEIC/WebP/PDF), `422 not_image` (damaged),
`413 too_large`, `422 not_ecg` (fewer than 2 traced rows across 30% of the page and at most 2 lead labels found),
`422 layout_unknown` with `"layouts": ["3x4", "6x2", "12x1"]` (at most 2 lead labels found or matching cost > 1.0;
resend with `layout`), `422 unreadable` with per-lead `leads` (fewer than 3 leads recovered at >= 50%),
`422 digitiser_failed`, `503 digitiser_unavailable`. The refusal rules are provisional: not yet checked on a set of
ordinary non-ECG photos - **measured 24 Dec 2026: 200 of 200 refused, none accepted as an ECG** (the plan's A6.1 bar
was 99%; `results/photo_refusal.json`). The rate passes, but 39 of the 200 were refused with a reason that implies
their picture holds an ECG whose layout needs picking, which is wrong for a photo of somebody's lunch: the wording
needs work, not the cut-offs. OCR or overlay problems never fail the reading:
`printout.available` is false with a reason, or the boxes are empty with a note.

### Share links

An encrypted copy of one reading, opened by whoever has the link, until it expires (30 days at most) or its maker stops
it. Code: `api/shares.py`; table: `db/cs_shares.sql`.

| Endpoint | |
| --- | --- |
| `GET /v1/shares/status` | whether sharing is on here, and its limits |
| `POST /v1/shares` | `{"data", "revoke_hash", "days"}` -> `{"id", "expires_at"}` |
| `GET /v1/shares/{id}` | `{"data", "expires_at"}`; 410 once expired, stopped or never made (it does not say which) |
| `POST /v1/shares/{id}/revoke` | `{"token"}`; 403 for a wrong token; the link stops working at once |

- **The server cannot read a shared reading.** The browser encrypts it (AES-256-GCM); the key is only in the link after
  the `#`, which browsers do not send. `revoke_hash` is the SHA-256 of a token only the maker's browser has.
- **What it can see:** that a link was made, its size and dates, and the addresses of those who make and open links.
- Ids and contents are not logged. Making and stopping links is limited to `CARDIOSENSE_SHARES_PER_MINUTE` (12).
- **Setting it up:** run `db/cs_shares.sql` once in the Supabase SQL editor, then set `SUPABASE_URL` and
  `SUPABASE_SECRET_KEY` (the project's secret key; a public key is refused). `CARDIOSENSE_SHARES=memory` keeps links in the
  process instead, for development. With neither, sharing is off and the website says so.
- A free Supabase project is paused after about a week without use, and links do not open while it is.

### The guide, while you wait (`POST /v1/guide/chat/stream`)

The same answer as `/chat`, with `stage` events while it works, because a free model can take several seconds and a
frozen spinner tells a person nothing. Server-sent events: `stage` (repeatedly), then `answer` (once), then `done`; a
failure arrives as `error` and the stream still closes, so no spinner turns for ever.

- **The model's text is never streamed.** The guide checks every number, finding name and call, and replaces a
  sentence that fails; streaming the draft would show somebody words that are about to be withdrawn, about their own
  heart. `api/tests/test_guide_stream.py` fails if any word of the answer appears in a stage event, and asserts the
  streamed answer is identical to the plain one.
- Stages are **ids, not words** (`cardiosense_ml.guide.pipeline.STAGES`: urgent, kind, reading, writing, checking,
  retry, sources), because the words belong where the language is chosen - the guide answers in English or Hinglish.
- They only ever move forwards, and `urgent` is always first: a red-flag message streams that one stage and nothing
  else, because nothing else runs.
- The error says the reading is unchanged and to try again; the reason is logged, never shown.

### The watch diary (`trends`)

With two or more strips in one upload, `POST /v1/ecg/watch` also returns `trends`: the span and total seconds, the
average rate of each strip in the order recorded, how often the watch gave each of its own labels, what this reading
called instead, **where the two disagree** (with the file, so it can be opened), extra beats, and how many strips were
too noisy to read. Code: `cardiosense_ml/watch/trends.py`.

- **A single strip gets no diary**: one recording is a reading, not a trend.
- **A watch that declined to classify is never disagreed with.** "Inconclusive", "Poor Recording" and the rest are the
  watch choosing not to say; calling that a disagreement would put words in its mouth and make this reading look like
  the one that was right. Only `sinus` and `af` - where the watch committed - are compared.
- **Nothing is a rate per day, ever.** The strips are what somebody chose to record, so the gaps carry no information;
  a test asserts no field in the diary is a frequency, and `limits` travels with the numbers so a page cannot show
  them bare.
- A strip whose date could not be read is still counted (`span.strips_without_a_date`), and a time with no offset is
  read as UTC for ordering only.

### Signing in

Nothing here needs an account. Reading an ECG, the demos, photos, the guide, the atlas, the map, the twin and share
links all work with no token, and `api/tests/test_accounts_api.py` asserts that for each of them: if one ever answers
401, a demo has been broken. Code: `api/accounts.py`.

- **Supabase issues the token; this API only verifies it**, with the public ES256 key from the project's JWKS
  endpoint. A server that can check a token cannot forge one, so a break-in here cannot mint a session for somebody
  else's account. The live site's older `app/` signs and verifies with one shared secret and does not have that
  property.
- Checked on every token by PyJWT, not by hand: the signature against the key the header's `kid` names; `alg` must be
  ES256; `exp` and `iat` with 30 s of leeway; `aud` = `authenticated` and `iss` = this project, so a validly signed
  token from another Supabase project is refused; and a `sub`, which is the only thing kept, and only for the request.
- **The tests forge the attacks** rather than describing them: an `alg: none` token, and an HS256 token signed with the
  public key's own bytes as the secret (assembled by hand, because PyJWT refuses to mint it). Both are refused.
- **This API stores no password, e-mail address or name, and logs none.** Sign-in happens in the browser against
  Supabase; the API only ever sees the signed token, and a refusal logs the reason, never the token.
- **Local work without the real project:** `CARDIOSENSE_ACCOUNTS=dev` makes the API sign its own tokens, and
  `POST /v1/account/dev-token` `{"id", "minutes"}` mints one, so the browser can be tested with no Supabase at all.
  Three things keep that from being a way in: it exists only in that mode, the keypair is generated fresh in memory so
  no private key sits in this repository, and it issues under `http://localhost/auth/v1`, so a development token is
  refused by a real server and a real token is refused by a development one. `/v1/account/status` reports
  `"mode": "development"`, and the minting endpoint answers 404 everywhere else - not 403, so there is nothing to find.
- `CARDIOSENSE_ACCOUNTS=off` turns sign-in off on a server; `/v1/account/status` then says so and a token gets 503
  rather than being quietly ignored, which would lose a signed-in person's readings without telling them.

### Readings kept across devices

The only thing an account adds. Code: `api/readings.py`; table: `db/cs_readings.sql`.

- **The server cannot read what it keeps.** The browser encrypts each reading with a key derived from the account,
  never sent here, exactly as share links work. What arrives must be base64url, so a caller posting an unencrypted
  reading is refused rather than stored.
- **Who can reach what is guarded twice, and neither layer trusts the other:** the table's row level security ties
  rows to `auth.uid()`, so a browser talking to Supabase directly sees only its own; and this API, which connects with
  the secret key and so bypasses RLS by design, verifies the token itself and scopes every query by the user id out of
  that token. `api/tests/test_readings_api.py` tries to reach another person's reading through every verb, including
  by putting a user id in the body and in the query, and must get nothing.
- **The browser's key-check item does not use up a slot.** `cs-key-check` is one tiny sealed item written at setup and
  read back to prove the recovery key still opens things. It is housekeeping, so it is outside the count and the
  limit - otherwise somebody with 48 readings would be shown "49 of 50" and reasonably think something was wrong. It
  is not hidden: `GET /v1/readings` returns `kept` (the number a person is shown), `max_readings`, `uncounted_ids`,
  and `counted` on each item, so the server's number and the person's number agree everywhere.
- **Limits:** 50 readings a person, 2 MB each, so one person cannot fill the free 500 MB database; replacing one you
  already keep always works. A person at the limit is told what to do, not just refused.
- **A token can outlive the account it names** by up to an hour. The table's foreign key refuses the write, and the
  person is told their account is gone and to export from this browser - not "the store is not answering", which would
  be untrue. Verified against the real project: a row for a non-existent account is refused, table left empty.
- Deleting the account deletes the readings (`on delete cascade`), so no extra step is needed and no orphans are left.
- **Setting it up:** run `db/cs_readings.sql` once in the Supabase SQL editor; it uses the same `SUPABASE_URL` and
  `SUPABASE_SECRET_KEY` as share links. `CARDIOSENSE_SHARES=memory` keeps readings in the process instead, for
  development. With neither, sync is off and the website says readings still live in the browser.

### The research desk

`GET /v1/research` serves `ml/cardiosense_ml/research/experiments.json` with every figure read from `ml/results`, plus
`ml/FINDINGS.md`. Code: `api/research.py`.

- **The register holds no numbers.** A figure is a pointer, `lead_reversal.json:test.caught_LA-RA`, resolved when the
  endpoint answers. One copy of a number, so nothing can drift from the file that produced it; a pointer naming a
  whole block rather than one figure counts as missing.
- **What is written by hand**, and the page says so: the question, the rule and the one-line result.
  `rule_source` names the file the rule is quoted from so a reader can check the quote.
- **Failures stay.** `must_keep` lists the ids that may never leave the register (the generative twin, wander
  training, the reversal tie-break, the Paper 1 pilot, the quality gate's harm test); the tests fail if one goes, and
  also if fewer than four experiments say "failed" or "not_adopted". A finished experiment must say whether it ships,
  and anything that did not work must say it does not.
- `deploy/hf-space/assemble.py` sends every results file the register points at, and the findings log, so the Space
  serves the same figures. It never overwrites a file it has already trimmed on the way.

### "Was this clear?"

Two counts per page, so the atlas and the guide can be judged by the people reading them. Code: `api/clear.py`;
table and function: `db/cs_clear.sql`.

| Endpoint | |
| --- | --- |
| `POST /v1/clear` | `{"page", "clear"}` -> 204, empty. An unknown page is 422 |
| `GET /v1/clear?page=...` | `{"page", "yes", "no", "since", "counts_are", "caveat"}` |
| `GET /v1/clear` | `{"pages": {path: {"yes", "no"}}, "known_pages", "since", "counts_are", "caveat"}` |

- **What is stored:** the page's path and two integers. That is all.
- **What is not:** no row per answer and no time against an answer. A table of individual presses would record when
  each person read each page, which together with any other log narrows down who they were; two counts cannot. No
  text, no reading, no identifier, no cookie, and nothing logged.
- **The counts are rough, and say so themselves.** Nothing identifies anyone, so nothing stops the same person
  answering twice - the browser's own note is a courtesy. The `caveat` travels in the body so that whichever page
  shows the numbers can show that sentence with them.
- **`page` is checked against the site's own pages**, worked out from the guide's `site.json` and the library's
  findings (90 today), never a list kept by hand; the atlas slug comes from `library.slug_of`, which mirrors the
  website's `src/lib/cardiosense/findings/slug.ts`. So this cannot become a store of free text.
- Adding is one round trip to `cs_clear_add`, which does the sum in the database: two answers at the same moment
  cannot lose one. The row is never read back to write it.
- Limited to `CARDIOSENSE_CLEAR_PER_MINUTE` (10) in its own bucket, so hammering it cannot use up the ECG allowance.
- **Setting it up:** run `db/cs_clear.sql` once in the Supabase SQL editor; it uses the same `SUPABASE_URL` and
  `SUPABASE_SECRET_KEY` as share links. `CARDIOSENSE_SHARES=memory` counts in the process instead, for development.
  With neither, counting is off and both verbs answer 503 so the page can say it is not switched on here.

### The digitiser and its licence

[Open-ECG-Digitizer](https://github.com/Ahus-AIM/Open-ECG-Digitizer) (Stenhede et al., Akershus University Hospital,
npj Digital Medicine 2026), pinned at 345f44e (v1.9.4), weights checked by SHA-256 on load. **Licence: CC BY-SA 4.0**
(the repository's LICENSE file, checked 18 Dec 2026): use, including serving and commercial use, is allowed with
attribution and an indication of changes; adaptations of the tool must be shared under the same licence. We run the
tool unchanged (the runner follows its `InferenceWrapper.forward` step by step to keep the geometry and records one
crop offset its `SignalExtractor` drops, without changing any output); `open_ecg_layouts.yml` is built from the
tool's two layout files, marked as such, and is CC BY-SA 4.0 too. The authors' 3x4 config is used
(`inference_wrapper_george-moody-2024.yml`: resample 3000, no dewarping), with every layout in
`open_ecg_layouts.yml` (3x4 with 0, 1 or 3 rhythm rows, 6x2, 12x1, 6x1).

**Text: RapidOCR** (`rapidocr_onnxruntime` 1.4.4, Apache-2.0) with PaddleOCR's PP-OCRv4 detection and recognition
models (Apache-2.0) shipped in the wheel: no download at run time, ONNX Runtime on the CPU like every other model
here, about 120 MB while reading a page, 2-6 s per page on this PC. Chosen over Tesseract (Apache-2.0 too), which
needs a system binary (on the Space and on Windows) and reads photographed text worse; it is also the engine the plan
names (PaddleOCR). PDFs: pypdfium2 (Apache-2.0 / BSD-3). HEIC: pi-heif (BSD-3; decoder only, its libheif/libde265
are LGPL, no GPL x265 encoder, unlike pillow-heif).

### Running it

| Setting | default | |
| --- | --- | --- |
| `CARDIOSENSE_DIGITISER` | `off` | `off` (503 on photos), `subprocess` (the tool in its own venv, one child process per image: all of torch's memory is freed after each image), `inprocess` (torch in the API process: the Space) |
| `CARDIOSENSE_DIGITISER_DIR` | none | the tool's checkout at 345f44e with its two weight files |
| `CARDIOSENSE_DIGITISER_PYTHON` | this Python | subprocess: the tool's venv interpreter |
| `CARDIOSENSE_DIGITISER_RESAMPLE` | 3000 | the tool's working size (longer side, px). 3000 is the authors' and the benchmark's setting |
| `CARDIOSENSE_DIGITISER_DEVICE` | cpu | inprocess: `cpu` or `cuda` |
| `CARDIOSENSE_DIGITISER_THREADS`, `_TIMEOUT` | torch default, 300 s | subprocess: torch threads; the child is stopped after the timeout or if free memory drops under 800 MB |

Install: `pip install -r api/requirements-photo.txt` for OCR/PDF/HEIC; for the digitiser in its own venv (as on
this PC, `E:\chandan\.tools\digit-photo\venv`, Python 3.12, torch 2.16 CPU): torch, torchvision, numpy, scipy,
scikit-image, scikit-learn, matplotlib, tqdm, yacs, pyyaml, pillow, opencv-python-headless, torch-tps, networkx.

Memory and time, measured 18 Dec 2026:

- This PC (16 GB, CPU): at resample 3000 the tool needs well over 3.5 GB (stopped by the memory guard); at 1000 it
  peaks at 1.8-2.2 GB and takes 10-13 s per page on 4 threads, plus 2-6 s of OCR and under 1 s of reading once the
  models are warm. At 1000 the 1 mm grid is at the edge of what it resolves (3.66 px/mm measured where the truth is
  3.37): D0_010806's clean render, colour scan and PDF read end to end (200, partial model, `print3x4`, 13-17 s), but
  its phone photo, monitor photo and crumpled page were refused (`layout_unknown`, then `unreadable` with layout=3x4).
- Kaggle CPU (4 cores), resample 3000, through this endpoint, 4 PTB-XL fold-10 records x 6 kinds
  (`ml/kaggle/job_photo_e2e.py` -> `ml/results/photo_e2e_kaggle.json`): every page was read (2 of 4 phone photos only
  after layout=3x4); median per page 61-63 s for clean renders, scans and PDFs, 108 s for phone and crumpled photos,
  127 s for monitor photos (the digitiser is 95% of it). Median Challenge SNR: clean 19.6 dB, PDF 19.1, monitor photo
  11.9, colour scan 6.9, crumpled 6.6, phone photo 0.0. Two readings were refused by the quality gate (a scan, a phone
  photo); the date was read on 22 of 24 pages. The plan's "under 20 s on the Space" needs the GPU: not measured yet.

Tests: `api/tests/test_photo.py` (fake digitiser: synthetic outputs, the real tool's recorded output for a rendered
printout `api/tests/data/photo_recorded_1avb.npz`, and a benchmark signal when `E:\chandan\.tools\kaggle\digit` is
present), `ml/tests/test_vision_photo.py`, `test_vision_ocr.py`, `test_vision_statements.py`. The real digitiser:
`CARDIOSENSE_DIGITISER=subprocess ... pytest -m slow api/tests/test_photo.py` (about 17 s here at resample 1000).

## Settings (environment)

| | default | |
| --- | --- | --- |
| `CARDIOSENSE_MODEL` | `ml/registry/ptbxl71-combined-v1` | model bundle folder (`bundle.json` + `model.onnx`, checked by SHA-256 on load) |
| `CARDIOSENSE_EXTRA_MODELS` | `ptbxl71-light-v1`, `ptbxl71-partial-v1`, `ptbxl71-combined-wander-v1`, `ptbxl71-light-wander-v1` | more bundles, comma-separated; ECGs with missing leads go to the first that accepts them, and the reading reports that model's test AUC for such recordings. A bundle with a `route` (the two `-wander` ones) is never chosen on its own: it takes over from the bundle it replaces when the ECG's baseline wander is above its threshold (0.40 mV), and the reading says so under `routing` |
| `CARDIOSENSE_ORIGINS` | `http://localhost:3000` | allowed browser origins, comma-separated |
| `CARDIOSENSE_RATE_PER_MINUTE` | 30 | POSTs per client per minute on `/v1/ecg/`, `/v1/clinical/predict` and `/v1/guide/` (per worker process) |
| `CARDIOSENSE_PROXY_HOPS` | 0 | proxies in front that append to X-Forwarded-For; 0 = use the socket address |
| `CARDIOSENSE_SAMPLES` | `ml/samples` | demo ECG folder |
| `CARDIOSENSE_EVIDENCE` | `ml/results/evidence` | evidence files (`subgroups.json`, `failures.json`, `map/meta.json`); 503 on those endpoints when absent |
| `CARDIOSENSE_BEAT_MODEL` | `ml/registry/beats-mitbih-v1` | beat classifier bundle for watch strips (SHA-256 checked) |
| `CARDIOSENSE_HEART_AGE_MODEL` | `ml/registry/heart-age-v1` | heart-age bundle (SHA-256 checked); absent or not matching: `heart_age` is `null` and `/v1/heart-age/model` answers 503 |

| `CARDIOSENSE_TWIN_LIBRARY` | `ml/registry/normal-twin-v1` | the normal twin's library (SHA-256 checked); absent or not matching: `twin` is null |
| `CARDIOSENSE_CLEAR_PER_MINUTE` | `10` | its own rate-limit bucket for `/v1/clear`, apart from shares and ECG |
| `CARDIOSENSE_RESULTS` | `ml/results` | the measured runs behind `GET /v1/guide/model` and `GET /v1/image/model`; absent: 503 at both |
| `CARDIOSENSE_NEIGHBOURS` | `ml/registry/map-neighbours-v1` | the average beats behind `GET /v1/neighbours/{ecg_id}` (SHA-256 checked); absent or not matching: 503 there and no `can_open` in a reading |
| `CARDIOSENSE_CLASSICAL_MODEL` | `ml/registry/classical-ptbxl-v1` | the council's classical reader (SHA-256 checked); absent or not matching: `council` says it is not available |
| `CARDIOSENSE_WATCH_RHYTHM_MODEL` | `ml/registry/ptbxl71-partial-v1` | the model that reads lead I of watch strips for rhythm |

If the model file is missing or is a git LFS pointer, the API stays up and says no model is loaded (503 on
`/v1/model`, `"unavailable"` in analyses). Run `git lfs pull` before deploying.

## The model's map (static assets, not served by the API)

`ml/results/evidence/map/` holds the map the website loads as static files (the API only serves `meta.json`, at
`GET /v1/map/meta`). Copy the folder to the website's static assets as is; `meta.json` lists every file with its
dtype, shape, byte size and SHA-256. All binaries are little-endian, row-major, one row per PTB-XL record in the same
order:

| file | per record | |
| --- | --- | --- |
| `embeddings_int8.bin` | 128 x int8 | PCA-128 of ECGFounder embeddings; z = q * scale + offset (`meta.quantisation`) |
| `coords_f32.bin` | 3 x float32 | 3D position in [-1, 1] (UMAP on folds 1-9; fold 10 placed by its 15 neighbours) |
| `ecg_id_i32.bin`, `fold_u8.bin` | int32, uint8 | PTB-XL id and fold (1-8 train, 9 calibration, 10 test: never training data) |
| `dominant_u8.bin`, `superclass_u8.bin` | uint8 | index into `meta.statements` / `meta.superclasses`; 255 none |
| `labels_bits_u8.bin` | 9 x uint8 | every statement, packed bits (little bit order) |
| `age_u8.bin`, `sex_u8.bin` | uint8 | age (90 = 90 or older), sex 0 male / 1 female; 255 unknown |
| `projection.npz` | | server side only: 1024 -> 128 projection for embedding a new ECG |

A new ECG: embed on the server (ECGFounder penultimate layer, as `cardiosense_ml/evidence/extract.py`), project and
quantise with `projection.npz`, then in the browser: exact Euclidean search on dequantised vectors; place at the
distance-weighted mean (w = 1 / (d + 1e-6)) of the 15 nearest fold 1-9 points; familiarity = mean distance to the 15
nearest fold 1-8 points, as a percentile through `meta.familiarity.quantiles` ("doesn't look like the ones we learned
from" above the 99th). Built by `python -m cardiosense_ml.evidence.build` (rules in `evidence/mapping.py`).

### Where a new ECG lands (`map` in every analysis)

Every analysis of a full 12-lead ECG read by the combined bundle (or its wander twin) carries `map`, computed on the
server by `cardiosense_ml/evidence/place.py` with exactly the rules above (the combined bundle's ECGFounder, whichever
bundle reads the ECG; the committed `projection.npz`; every asset checked against `meta.json`'s SHA-256 on load):

```
"map": {"version": 1, "k": 15, "glow": 5,
        "position": [x, y, z],                       # in map units, [-1, 1]; the five nearest "glow"
        "neighbours": [{"ecg_id": 1234, "fold": 3, "distance": 9.81, "dominant": "AFIB", "superclass": "CD",
                        "labels": ["AFIB", "..."], "can_open": true}, ...15, nearest first, folds 1-9 only],
        "familiarity": {"score": 11.2, "percentile": 57.1, "unfamiliar": false, "unfamiliar_above_percentile": 99}}
```

`null` for anything else (light or partial readings, refused readings, a server without the map) and if the placement
fails: it never fails or changes the reading. It runs alongside the model's reading in its own thread (one extra
ECGFounder pass, about 0.13 s on CPU, plus 0.04 s of search); on the PC the median analysis of the 11 demos went from
0.369 s to 0.382 s. The embedding model is a second ONNX Runtime session of ECGFounder (about 130 MB of memory).
Checked against the evidence job: the demo ECGs (fold 10) give the job's int8 vectors and positions exactly, and 100
random fold-10 records are placed where the job placed them (`ml/tests/test_evidence_place.py`). Familiarity is weak
(AUC 0.64 for external hospitals, 0.50 for baseline wander: `ml/FINDINGS.md`, 17 Dec 2026): show it as a rare extra
signal, never as the reason for "can't tell".

### Opening a neighbour (`GET /v1/neighbours/{ecg_id}`)

A reading names 15 nearby recordings; this serves one of them so it can be drawn beside the person's own beat:

```
{"version": "1", "ecg_id": 1234, "age": 62, "sex": "f", "beats_averaged": 9,
 "intervals": {"heart_rate_bpm": 63.7, "pr_ms": 158.0, "qrs_ms": 92.0, "qt_ms": 390.0, "qtc_ms": 401.0, "axis_deg": 31.0},
 "amplitudes_mv": {"p_mv": [...12], "r_mv": [...], "s_mv": [...], "q_mv": [...], "st60_mv": [...], "t_mv": [...]},
 "bounds_ms": {"p_on": -46.0, "qrs_on": 0.0, "qrs_off": 92.0, "t_off": 390.0},
 "leads": ["I", ... "V6"], "fs": 250, "t0_index": 100, "unusable": [],
 "wave_mv": [[...280 values in mV], ... or null for an unusable lead],
 "labels": {"fold": 3, "dominant": {"code": "AFIB", "name": "Atrial fibrillation"}, "superclass": "CD",
            "statements": [{"code": "AFIB", "name": "Atrial fibrillation"}, ...], "about": "..."},
 "note": "...", "source": "PTB-XL 1.0.3 ...", "licence": "CC BY 4.0"}
```

The beat is one median beat in the normal twin's own frame: **280 samples at 250 Hz**, time 0 at QRS onset, which is
sample `t0_index` (100), so the beat runs from 400 ms before the QRS onset to 720 ms after it (`cardiosense_ml/twin/
beat.py`), stored in 2 uV steps. `fs` and `t0_index` are in the response, so a page never has to assume them. It is
measured by the same code as the twin's library, so a neighbour and a twin are drawn from identical measurements
(`api/tests/test_neighbours_api.py` checks every recording held by both gives the same samples).

What this deliberately is **not**: a neighbour is not matched to the person and nothing is compared, scored or marked.
The normal twin picks a recording at a similar heart rate and axis and reports differences segment by segment; a
neighbour is only "near you in what the model sees", which is not a statement about either heart. The `labels` are what
cardiologists wrote on that recording in PTB-XL, not our model's reading of it, and they are exactly the ones the
reading's own `map` block already carried (checked in the tests).

Only recordings the map holds can be opened, so the id must be one a reading has named. 95 of the map's 21,799
recordings have no measurable average beat and answer 404; a reading marks the rest with `can_open`, so the website
never offers a dead one. Measured on the 11 demos: 164 of their 165 neighbours opened, and every label agreed with the
map's. The bundle is `ml/registry/map-neighbours-v1` (`neighbours.npz`, 54 MB, git LFS, checked against its
`card.json` on load, built by `cardiosense_ml/evidence/neighbours.py` from the twin extract's beats); without it both
endpoints answer 503 and the reading leaves `can_open` out rather than guessing.

## Watch ECGs: `POST /v1/ecg/watch`

Multipart, field `files` (repeat it): the Apple Health `export.zip` (only `apple_health_export/electrocardiograms/*`
is unpacked; `export.xml` is never read), loose Apple ECG CSVs, watch PDFs (Apple, Kardia, Samsung, Withings, Fitbit:
read from their vector tracing; a PDF whose tracing is a picture gets "Not supported yet"), or a zip of those. At most
200 files and 200 strips; the same 25 MB body limit and rate limit as the other POSTs. A full Apple export is usually
far over 25 MB because of `export.xml`: the website should pick the `electrocardiograms` folder out of the zip in
the browser and send only those files (a 30 s strip is about 150 kB).

`200`:

```
{
  "strips": [ {                                   sorted by recording time
     "file", "vendor", "recorded" (ISO 8601), "source": "csv" | "pdf-vector", "seconds", "fs", "lead",
     "watch": {"label": "Inconclusive", "kind": sinus|af|high_rate|low_rate|poor_recording|inconclusive|
               unclassified|other|unknown, "classified", "software_version", "device"},
     "beats": {"list": [{"t": s, "class": "N"|"S"|"V", "p": [pN, pS, pV]}], "counts": {N, S, V}, "early_beats",
               "couplets", "longest_run", "bigeminy", "trigeminy", "beats_in_noisy_parts", "median_beat_mv",
               "classifier": {name, version} | null},
     "rate": {"average_bpm", "min_bpm", "max_bpm"},          from beats outside noisy segments
     "irregularity": {"nrmssd", "turning_point_ratio", "verdict", "clean_rr", "method"},
     "noise": {"segments": [{"start_s", "end_s", "issues", "noise_ratio"}], "noisy_seconds", "verdict"},
     "explanation": {"applies", "reason" (plain words) | null, "rule", "source" (URL), "source_kind",
                     "rules_fired": [{id, strength: explains|may explain, finding, source, source_kind}],
                     "cannot_check", "summary", "limits_used"},
     "rhythm": the lead-presence-aware model reading lead I (first 10 s, as calibrated): status, rhythm statements
               (probability, call, threshold, lead-I test AUC), "leads": {"scenario": "lead1", "test_macro_auc": 0.847},
               "afib_by_10s_window",
     "display": {"fs": 125, "units": "mV", "filter": "0.5-40 Hz band-pass", "signal": [...]},
     "notes": [...] } ],
  "errors": [{"file": "export.zip/ecg_x.csv", "error": "..."}],
  "summary": {"strips", "needing_explanation", "explained", "files_with_errors"},
  "models": {"beats": {name, version} | null, "rhythm": {name, version, lead_i_test_macro_auc} | null},
  "intended_use": "..."
}
```

`422` when nothing could be read (`problems` lists each file), `413` over 25 MB, `429` over the rate limit. If the
beat or rhythm bundle cannot be loaded the strips are still read: beats are found but not classified (a note says
so), or the rhythm reading is `"unavailable"`.

How the reason is chosen, and each vendor's published limits with their sources: `ml/cardiosense_ml/watch/explain.py`.
The beat classifier and its AAMI test: `ml/cardiosense_ml/beats.py`, `beats_train.py`, FINDINGS.md.
