# Findings log

Things worth keeping for the papers and the product's "How good is this?" page. Each entry: date, what was found, how it
was measured, where the numbers and figures live. Newest first. Numbers come from `results/`, never from memory.

## 25 Dec 2026: Comparing a hospital with the wrong home number turned a drop into a gain


Each outside hospital labels only some of the 71 findings this model reports - 6 to 17 of them - and the evidence
page was setting each hospital's macro AUC against the all-71 home macro of 0.938. Those 6 to 17 are not a random
sample of the 71, so the comparison flatters or damns a hospital by which findings it happens to carry. The design
session caught it; on SPH Shandong it had reversed the sign.

| hospital | findings | its macro | home on the SAME findings | difference | against all-71 (0.938) |
| --- | --- | --- | --- | --- | --- |
| Georgia (US) | 17 | 0.8751 | 0.9615 | -0.086 | looks like -0.063 |
| CPSC 2018 (China) | 6 | 0.9343 | 0.9786 | -0.044 | looks like -0.004 |
| Chapman-Shaoxing (China) | 17 | 0.9097 | 0.9607 | -0.051 | looks like -0.029 |
| Ningbo (China) | 14 | 0.9128 | 0.9590 | -0.046 | looks like -0.026 |
| **SPH Shandong (China)** | 12 | 0.9497 | 0.9762 | **-0.027** | **looks like +0.011** |

**Every hospital is a drop.** Under the old comparison SPH Shandong read as the one place the model did better
than at home. On its own twelve findings it is worse there, like everywhere else.

**Served, not computed in the page.** `GET /v1/external/model` now carries each hospital beside home on exactly its
own findings, per finding as well as pooled. The home numbers are read from the bundle the run names
(`ptbxl71-combined-v1`), which is the same `test_auc` every reading already shows - so the comparison cannot drift
from the model in use, and a hand-typed figure cannot creep onto the page.

**A mismatch this surfaced.** The first version read home scores from whatever bundle the server serves, which is
not always the one that produced the run - the test suite serves a small pilot bundle, and a Space can be told to
serve another. That would have set a hospital's scores against a different model's home scores with nothing in the
output to show it. The card now uses the bundle each run names, and says plainly that it cannot compare when that
bundle is absent rather than reaching for another.

**What this does not control for.** The same findings are not the same patients. Each hospital is its own
population, equipment and labelling, so the gap is this model meeting a new hospital, not a clean measure of
either.

**Intervals, added the same day.** Every drop now carries a 95% range from resampling **whole ECGs** 2000 times -
findings on one patient move together, so a range built from the per-finding ranges would be wrong. Georgia 0.086
(0.076-0.096), Shaoxing 0.051 (0.040-0.062), Ningbo 0.046 (0.037-0.058), CPSC 0.044 (0.037-0.052), SPH Shandong
0.027 (0.021-0.034). **Not one interval touches zero**, so every drop is a result rather than noise.

The run that produced them repeated the published AUCs exactly - all five macros, all five answered shares, and no
finding moved by more than 0.0005 - which also shows the served path has not drifted since 14 Dec. Home's point
estimates stay the bundle's own test AUCs; the ranges come from the saved fold-10 readings, and those two agree to
within **0.0004 on every hospital's subset**, checked independently here. One finding differs by 0.015 between
them (STE_, an AUC of 0.54 either way) and it appears in no hospital's set.

Per-record answers for all five hospitals, and since 28 Dec for home (`ptbxl_fold10.npz`), are committed
(`ml/results/external/records`, 1.7 MB), so the intervals can be recomputed from this repository alone:
`ml/tools/external_macro_ci.py`. Run that way on 28 Dec it gave every figure above again, to the last digit. Their absence is precisely why the published
runs could not have intervals.

## 25 Dec 2026: Not one ordinary photograph is now told its picture holds an ECG, and not one refusal moved

The open item from 24 Dec is closed. Of 200 everyday photographs, 39 had been told in effect that their picture
held an ECG whose layout needed choosing. A refusal now says so only where the digitiser actually read lead labels
off the page (`ecg_found`), and the words follow that field rather than a guess.

| | 24 Dec | 25 Dec |
| --- | --- | --- |
| ordinary photographs refused (fresh draw of 200) | 200 / 200 | 200 / 200 |
| told their picture holds an ECG (fresh draw) | - | **0 / 200**, against a bar of at most 1% |
| the same 200 again: codes that moved | - | **none, of 200** |
| the same 200 again: told it holds an ECG | 39 | 5 |

**The regression check is the part that matters.** A words-only change must move no refusal, and it moved none: all
200 photographs came back with the exact code each had before, compared against the stored per-picture record.

**The five that remain are honest and were left alone.** Every one had lead labels read off it - exactly 3, the
fewest that count as evidence - so the rule tells them plainly that ECG traces were found, which is what someone
holding a real printout deserves. Raising that cut-off from 3 to 4 would zero them and would be the one move the
pre-registration forbids: changing a threshold after seeing which pictures sit on it. The fresh draw reads 0 of 200
without touching it.

**A broken instrument was repaired along the way, and the first number it gave was void.** The scorer asked whether
a message contained "ecg traces" - and the honest refusal says "we found **no** ECG traces or lead labels", so it
counted a denial as a claim and reported 184 of 200 wrongly told, the reverse of the truth. The claim is now read
from the `ecg_found` field the browser itself branches on, with the text test kept only to catch the two
disagreeing; across 400 photographs they disagreed on none. A phrase test has to carry its negation.

Measurement: `ml/results/photo_refusal.json` (code 006caa5, Kaggle CPU, 13.3 s a photograph).

## 25 Dec 2026: What we show a person as "their machine's words" is now mostly their machine's words - 86%, not 90%

Reading a printed line and deciding to show it to someone are different jobs, and the second was never measured
until 24 Dec, when it turned out that **84% of what `ocr.statement_lines` offered a person as machine statements
was not a statement at all** - the printer's catalogue number, the page number, an axis label. Someone
photographing their ECG was being shown "SCHILLERSWITZERLAND Art.No.2.157050" as something their heart had said.

**The bar, fixed in writing before any unseen page was touched** (`ml/tools/measure_ocr_statements.py`): at least
90% of what is offered on each capture is a statement, and the filter loses no more than 5 points of what was read,
so precision cannot be bought by throwing the machine's words away. "Is a statement" is judged tolerantly and
deliberately - a line counts if some key line is within a character error rate of 0.3, or is carried whole inside
it, because a statement the engine joined up or transliterated is the machine's words imperfectly read.

**The fix is structural, not a blacklist.** A printout sets its statements in one block, and words alone cannot
find it: "Sinusrytme" is a whole statement in one word and "Best.prot." is a form label in one word. The block is
now found from where the surviving lines themselves begin, weighed in **letters** rather than words - because this
engine runs words together on a dense header, and counting words made a column of axis labels look wordier than the
diagnosis beside it, which is precisely how "P-akse 47" came to be offered as a finding about a heart.

**Measured once on set D (records 37-48), which no version of the filter had been run on.** On identical readings,
so that only the filter differs:

| scanner pages | offered | junk | precision | read exactly |
| --- | --- | --- | --- | --- |
| old filter | 112 | 70 | 0.375 | 18 |
| **new filter** | **72** | **10** | **0.861** | **27** |

Both directions improved at once: less junk **and** more real statements, because the old word-count test was
throwing away one-word statements while letting the printer's footer through.

**It fails its bar.** 0.861, 0.871 and 0.859 across the three captures against 0.90. The recall condition passes
(the filter loses 1.5 to 3.0 points of what was read, inside the 5 allowed). The cause is identified and not
guessed: on set D the junk is the **patient header column** - "Navn", "Fødselsdato", "Kjønn", "Vekt", "Etnisitet" -
which outweighs the diagnosis column on some pages and whose Norwegian labels are not in the English list of header
words the reader knows to ignore. The tune set never showed this, because its pages blacked those fields out.

**Not tuned away.** Set D is spent; the rule fixed in advance says the fix is not reshaped until it passes on the
pages that caught it. Teaching the header list other languages is the obvious next move and it needs its own unseen
set - a fifth key - and its own honest before-and-after.

Measurement: `ml/results/ocr_statements_setd.json` (code 43a8846); the verdict on the 90% bar is its `filtering`.

**Corrected 28 Dec 2026.** This entry said set D's key was typed "before the filter existed". It was typed eight
minutes after the first version (25 Dec, 17:04 and 17:12 IST). The filter then changed twice and the counting rule
once, all on set A, before D was read for the first time at 17:41. So the pages were unseen by the code but not by
its author, who had read their wording to type the key. The result is a failure either way, but the next set should
be typed by someone who is not working on the filter. The research page also showed 95% as this experiment's bar;
that is the reading bar, and the filtering bar has been 90% since it was written.

## 25 Dec 2026: Reading a printout six times better, and still failing the bar - the engine is now the limit

Yesterday's measurement found 16.4% of printed statement lines read against a bar of 95%, and found the cause in our
own code rather than the OCR: `group_lines` broke a printed line into columns only where the gap was wider than
three text heights, and a Schiller printout sets its measurement column closer than that, so `685ms` became part of
`Sinusrytme`. Two changes followed.

**Break a line where the page itself shows a column.** An x at which many printed lines begin is a column edge
however narrow the gap before it, so the columns are found from the page's own alignment instead of guessed from a
width.

**Keep each line in its printed row.** Splitting the columns created a second fault of my own making: lines were
sorted by raw y, so a value a few pixels higher than its label sorted above it, and no regex can pair `QRS` with
`173 ms` across that. Sorting by the row a line came from, then left to right, fixes it.

**Measured once on twelve printouts the fix had never seen** (D2 records 25-36, drawn from outside the digitisation
benchmark's own sample; the answer key, 57 lines, was typed by eye before the measurement ran):

| | old grouping | fixed |
| --- | --- | --- |
| statement lines read exactly | 13 / 171 (7.6%) | **77 / 171 (45.0%)** |
| characters right, ignoring spaces (scanner) | 17.5% | **84.2%** |
| offered to the person but not a statement | 91.2% | **71.1%** |

"Old grouping" here was the new code with its column breaks switched off, which leaves the new line order in place.
Checked on 28 Dec against the real 24 Dec code (68e07cf) on the same 36 images: it also reads 13 of 171, the same
count on every page, and offers the same junk (`ml/results/ocr_statements_fresh_24dec_code.json`). The printed
numbers do differ, and the switch had hidden a gain: from the old code to the fixed one, PR goes from 11 to 21 of
30 and QRS from 31 to 34 of 36 on these unseen pages.

The earlier held-out set (records 13-24) agrees: 4.7% to 49.0%. Two sets neither tuned on, both saying the same
thing, is worth more than either alone.

**The row-order half, isolated on identical pages** (records 13-24, column breaks on in both): printed QRS 16 of 36
to 28 of 36, PR 18 to 25, and statement lines **unchanged at 94 of 192**. A repair that touches only what it broke.

**It still fails the 95% bar, and the engine is now the limit.** With spaces ignored the scanner reaches 84.2%, so
the characters are largely right; what is left is PP-OCRv4 running words together inside a single recognised box
("elektrisk aksemot hoyre") and transliterating the Nordic letters. Neither can be fixed by regrouping lines. The
pre-registration forbids swapping the engine to make this set pass, so that decision belongs to a fresh set and its
own rule.

**The bigger product problem is now the filtering, not the reading.** 71% of what `ocr.statement_lines` offers a
person as a machine statement is not one - the printer's part number, the page number - and fixing the reading did
not fix that. It is the next thing to fix, and it needs its own measurement.

**Two gaps that predate all of this**: the printed heart rate reads 0 of 36 because the parser knows no Norwegian
labels ("HF 57 spm"), and QT reads 0 of 36 because the label itself was never detected.

Measurements: `ml/results/ocr_statements_fresh.json` and `ocr_statements_fresh_old_grouping.json` (code 003692f),
`ocr_statements_holdout.json` and `ocr_statements_holdout_old_grouping.json`, all run on the build machine because
`rapidocr_onnxruntime` needs Python below 3.13 and Kaggle's kernels are on 3.13.

## 25 Dec 2026: The overlay we draw on your photograph sits on the printed trace, within a millimetre

The plan's bar (A6.1, written 14 Dec 2026) is **"Overlay aligned within 1 mm on the D0 test images"**, and until
now nothing had measured it. It passes.

The measure walks every point of every polyline the site would draw up and down the *printed page* - not the
photograph, so a rotated or keystoned picture is handled by the same geometry the overlay was drawn with - until it
meets ink, and reports the distance in millimetres of paper from the digitiser's own px_per_mm. The statistic was
fixed before the run: the median over images of each image's own median distance.

| set | images | read | median of image medians | every image within 1 mm | points within 1 mm |
| --- | --- | --- | --- | --- | --- |
| D0 (PTB-XL renders, fold 10, 10 variants) | 200 | 190 | **0.0 mm** | yes | 89.2% |
| D1 (Emory scans, no bar) | 80 | 57 | 0.0 mm | yes | 96.7% |

**What "0.0 mm" is worth.** The instrument was calibrated first, against a page whose printed geometry is known
exactly: an overlay put 0.5, 1.0 and 2.0 mm off the ink reads back 0.4, 0.9 and 1.9 mm. It reads about 0.1 mm low
because printed ink is a quarter of a millimetre thick and its near edge is met first, so nothing here is claimed
better than +-0.2 mm. On the real tool's recorded output for our own 1AVB printout it also rediscovered the page's
8 px/mm as 7.98, which checks the millimetre conversion independently of anything we wrote.

**The hard captures still clear it**: a phone photo 0.75 mm, crumpled paper 0.75 mm, stained paper 0.80 mm, against
0.0 mm for every clean render and scan. The worst single image's median was exactly 1.0 mm. The per-point 95th
percentile on D0 is 1.375 mm, so the tail does cross a millimetre - the bar was fixed on the median, and both
figures are reported rather than the flattering one.

**What this does not say.** The measure is one-sided: a line drawn on the WRONG lead's trace also lands on ink and
reads 0 mm. Whether the right lead was read is the digitisation benchmark's per-lead SNR, not this. And it is
measured only on pages the reader accepted - 10 of 200 D0 images and 23 of 80 D1 images were refused before any
overlay existed, so this is "when we draw, we draw in the right place", not "we draw on every page".

Measurement: `ml/results/overlay_alignment.json` (code 56faa8d, Kaggle CPU, 7.5 h, 73 s a page).

## 24 Dec 2026: We cannot read a real hospital printout's text - and the fault is our own line assembly, not the OCR

The plan's bar (A11, written 14 Dec 2026) is **"OCR reads at least 95% of statement lines correctly on every real
printout set with printed text, against an answer key we type from the images"**. Measured for the first time on
ECG-Image-Database D2 - real Schiller AT-102 G2 printouts from Akershus University Hospital, scanned once and
photographed by two phones. The answer key is 71 statement lines across 12 records, typed by eye from the scans
before the measurement was written (`ml/cardiosense_ml/vision/d2_text_key.json`); 213 line-readings in all.

**35 of 213 read correctly: 16.4% against a bar of 95%.** It fails, and not narrowly.

| capture | read correctly | ignoring spaces | shown to the person that is not a statement |
| --- | --- | --- | --- |
| flatbed scanner | 10 / 71 (14.1%) | 33.8% | 84.4% |
| iPhone 16 Pro Max | 10 / 71 (14.1%) | 23.9% | 85.9% |
| OnePlus Nord CE 2 | 15 / 71 (21.1%) | 28.2% | 84.9% |

**The cause is in our code, not in the engine.** Of the 178 failed lines, **92 (52%) contain the whole statement,
correctly recognised, with text from another column glued to the front of it**: `Sinusrytme` came back as
`685ms sinusrytme`, `Elektrisk akse mot høyre` as `98ms elektrisk aksemot hoyre`. Only 28 lines of 213 were not
found at all. `ocr.group_lines` joins pieces across a printed line and only treats a gap as a column break when it
is wider than three text heights; on this layout the measurement column sits closer than that, so the numbers
become part of the sentence. Reading the pages at full resolution instead of the served 2400 px barely moves it
(21.6%), so our downscaling is not the problem either.

**What a visitor would have seen is worse than the headline.** `ocr.statement_lines` decides which read lines are
offered as machine statements, and **84% of what it offered is not a statement at all** - `SCHILLERSWITZERLAND
Art.No.2.157050`, `Side1av2`, `HF 88spm RR`. A person photographing their printout would be shown the printer's
part number as something their ECG said. Recall alone would never have caught this; it was measured in both
directions on purpose.

**The printed numbers go the same way**, from the same cause: heart rate 0 of 33 read exactly, QT 0 of 30, PR 9 of
27, QRS 19 of 30. The site shows the printed value beside its own and flags a disagreement, so a glued number is
not a cosmetic fault.

The Nordic letters are a real but minor part: 21% of failures contain æ, ø or å, and folding them to ae/o/a lifts
the scanner only from 33.8% to 36.6%.

**Not claimed, and not yet known.** Reading a line is not understanding it: the statement dictionary covers
machines sold in India and is written in English, so these Norwegian lines test the reading only. The plan's bar
also names the South Asian set (Mendeley gwbz3fsgp8, apparently CC BY 4.0 - not yet confirmed from its own page);
that set is unmeasured, and an English printout may well do better on the characters while failing the same way on
the columns, because column merging is not a language problem.

**What happens next is fixed in advance.** The pre-registration says the engine is not swapped or tuned to this set
to make it pass. The column-break rule is the thing to fix, and the fix is measured on D2 records 13-24, which this
key has never touched, with this 16.4% kept as the before-figure. Measurement: `ml/results/ocr_statements.json`
(code c973bed), run on the build machine because `rapidocr_onnxruntime` needs Python below 3.13 and Kaggle's
kernels are on 3.13 - the same trap is waiting in `ml/kaggle/job_photo_e2e.py`.

## 24 Dec 2026: The camera coach can tell a good photo from a bad one, but mostly by telling KINDS of photo apart

The pre-registered study (rules in `ml/kaggle/job_coach_train.py`, fixed 19 Dec before a single picture was drawn)
is finished and the test was read once. `results/coach/results.json`, code 4d331ab; the chosen model is **S-detail**
(the arm that also sees six full-resolution patches, because blur is invisible at 320 px), picked on validation by the
fixed rule: V 0.680 against S-frame's 0.622, a gain of 0.058 against the 0.02 the rule required.

**The score ships.** Both acceptance tests pass on all four real sources, and all four clear the higher "useful" bar
of 0.4 as well:

| source | what it is | n | agreement with real error (Spearman, 95%) | accepted minus rejected, dB |
| --- | --- | --- | --- | --- |
| D0 | PTB-XL printed then captured ten ways | 1100 | 0.608 [0.572, 0.641] | +8.14 [7.71, 8.45] |
| D1 | Emory: another hospital, another phone | 1000 | 0.679 [0.626, 0.726] | +10.40 [10.06, 10.75] |
| D2 | real thermal paper | 780 | 0.525 [0.463, 0.585] | +5.28 [4.41, 6.45] |
| PM | real photos of bent and crumpled pages | 658 | 0.522 [0.454, 0.586] | +5.79 [3.90, 7.22] |

**But `every_capture_kind_passes` is false, so the plan's "on every source" box is NOT ticked.** The rules said in
advance why this matters: *"Pooled over kinds a model can pass by telling kinds apart; within a kind it must tell good
photos from bad."* Of the 18 capture kinds, 11 do not pass - some because every picture of that kind fell on one side
of the threshold and the comparison is not testable (a render is always good, a crumpled photo always bad), others
genuinely: a thermal scan scores 0.021 with accepted **worse** than rejected (-0.72 dB), and a damaged scan -0.04 dB.

So the honest reading: the coach is good at "this kind of picture tends to read badly" and much weaker at "your
particular photo of this kind is the blurry one". What it may say to a person has to match that.

**Two things do not ship.**
- **Layout, turn and corners fail their 90% bar**: right on 100% of D0 and 99.3% of D1, but 84.0% of D2 and 88.3% of
  PM. So the coach must not tell anyone which layout their printout is.
- **The int8 file fails its agreement rule badly**: Spearman 0.269 against the float model where 0.99 was required, and
  a median difference of 11.8 dB against 0.5 dB allowed. Quantisation destroys this score. The float file ships
  instead - 8.3 MB to every browser, which is the price.

**The research arm answers its own question, and the answer is the familiar one.** Arm R (the same model plus 2,000
real D0 pictures; never shippable, because the database is CC BY-ND and the weights go to every visitor) reaches
Spearman 0.853 on D0 and 0.833 on D1 - far above the shipped 0.608 and 0.679 - and 0.472 and 0.471 on D2 and PM,
which is no better than the shipped model and slightly worse. Real training pictures buy a great deal on pictures like
the ones they came from and nothing at all on pictures unlike them. The Clinical Risk Lab found the same shape at a
hospital it had never seen, and the Risk Lab interval failed for the same reason on 23 Dec.

## 24 Dec 2026: Every one of 200 ordinary photographs was refused, but a fifth of them got a confusing reason

`/v1/image/model` had been telling visitors that the photo reader's refusal cut-offs were "provisional: not yet
checked against a set of ordinary non-ECG photographs, so how often an everyday picture is wrongly accepted is not
known". It is known now. The bar was fixed in the plan (A6.1) long before: non-ECG images refused at least 99% of the
time on 200 ordinary photos.

200 photographs drawn with seed 42 from COCO 2017 val - people, animals, food, streets, rooms - each through the same
pinned digitiser the site serves and then the site's own refusal rules, with no layout hint.
`results/photo_refusal.json`, code_commit 5d9cd2c, median 13.1 s a picture (max 25.8 s).

| | |
| --- | --- |
| refused | **200 of 200 (100%)**, bar 99% - passes |
| wrongly accepted as an ECG | **0** |

The cut-offs were not touched, before or after.

**The finding worth acting on is the reason, not the rate.** Of the 200:

| refusal | n | what the person reads |
| --- | --- | --- |
| `not_ecg` | 161 | "This doesn't look like an ECG printout" - right |
| `layout_unknown` | 34 | "We found ECG traces but could not tell how the leads are arranged. Pick the layout that matches your printout." |
| `unreadable` | 5 | fewer than three leads could be read |

So 39 pictures in 200 (19.5%) are told, in effect, that their photograph contains an ECG whose layout needs choosing.
For a photo of somebody's lunch that is wrong and confusing, and it invites a pointless second attempt. The rate is
fine; the wording is not. Changing which message fires does not change whether these pictures are refused - all 200
were - so it can be fixed without touching a cut-off, and re-measured on a fresh draw.

Not claimed: everyday photographs are not an adversary. This says nothing about a picture chosen to look like an ECG -
lined paper, a barcode, a seismograph.

## 23 Dec 2026: No honest range fits the Risk Lab's percentage yet, so it keeps showing one number

The lab shows "your risk is 34%" with no range, while its own results say the largest uncertainty is not sampling
noise: at a hospital the model has never seen, its accuracy drops. Two candidate ranges were pre-registered
(`cardiosense_ml/clinical/interval.py`, committed before anything was computed) and tested once against the only
measurable stand-in for "never seen someone like you": the prediction a model trained without that patient's hospital
gives (`results/clinical/loho_predictions.csv`, all 918 patients).

| candidate | covers an unseen hospital | median width | passes (bar 0.90) |
| --- | --- | --- | --- |
| S: bootstrap over the training rows, 400 refits | 0.756 | 0.137 | no |
| H: span of the three refits that saw the patient's hospital | 0.462 | 0.080 | no |

**Neither passes, so no range ships** - the rule said so in advance, and a range we cannot stand behind would look
like precision we do not have. `results/clinical/score_interval.json`, code 7fd41d9.

The instructive part is that H, the candidate designed to capture hospital uncertainty, did worse than the plain
bootstrap. The three refits that saw a patient's own hospital share three quarters of their training data, so they
agree with each other and their span is tiny; the movement being measured comes from *removing* the hospital, which an
interval computed without removing it cannot see. Widening either range until it covered 90% would be picking a number
after seeing the answer. Noted for whoever picks this up, not acted on: a candidate has to be built from models that
have not seen a patient like this one.

## 22 Dec 2026: Naming the swapped electrodes is safe; telling the two swaps apart is not, and the tie-break fails its own rule

The reading now names which two electrodes look swapped so the plan's body diagram can be drawn (feature 10). Measured
once on PTB-XL fold 10, sinus rhythm, 1,896 records, at the rule already in service (P below -0.05 mV, no aVR
condition; catches and false alarms unchanged at 89.0% / 84.1% and 0.86%, reproducing the 14 Dec run exactly):

| true swap | names it alone | both fit | **names only the wrong pair** | misses it |
| --- | --- | --- | --- | --- |
| left/right arm | 77.2% | 11.8% | **0.53%** (10 of 1,896, <=0.97%) | 10.5% |
| right arm/left leg | 53.4% | 30.7% | **0.00%** (0 of 1,896, <=0.20%) | 15.9% |

- **A pair named with confidence is almost never the wrong pair**, which is the number a diagram depends on. But the
  two signatures overlap far more than the textbook suggests: about one in nine arm swaps and **almost a third of right
  arm / left leg swaps also fire the other rule**, because after that swap lead I shows lead III upside down. Those say
  the pair cannot be told apart, and nothing is drawn.
- **The pre-registered tie-break (name the lead with the more negative P wave) does not ship.** On the training folds it
  was right in 84.8% of ambiguous arm swaps (112 cases) and 99.2% of right arm / left leg ones (261), against a bar of
  90%. Pooled it would have been 94.9% and would have passed; per swap it fails for arm swaps. My own pre-registration
  did not say which of the two readings applied - a real fault in how I wrote it. I took the stricter one, because the
  diagram is drawn per case and a person shown an arm-swap diagram when a leg wire was wrong is misled, not because of
  how the numbers fell. Fold 10 agrees with the training folds (83.0% and 99.0%), so the decision is not a near miss.
- Lesson for the next pre-registration: say whether a bar applies to each class or to the pool, before the run.

## 22 Dec 2026: A map neighbour can be opened beside your own beat, and 95 of the map's recordings never can

Feature 19. The map already named the 15 nearest recordings; what was missing was their waveform, and it turned out to
need no new run: `twin/build.py extract()` had already measured one median beat for every PTB-XL record (21,704 of
21,799; the other 95 have no measurable average beat), and the normal twin's library is only the normal subset of it.
`ml/registry/map-neighbours-v1` (54 MB) is that full set, so a neighbour and a twin are drawn from one measurement:
every recording held by both bundles gives byte-identical samples (40 checked directly, 10 more in the tests).

- **164 of the 11 demos' 165 neighbours could be opened**, and for every one of them the labels served matched the
  labels the reading's own `map` block already carried. The single miss is one of the 95 with no beat, so a reading now
  marks each neighbour `can_open` and the website never offers a dead link (0.44% of the map, about one dead link every
  second reading at k = 15, had it not been marked).
- **Nothing is compared, scored or marked**, and the card says so. A neighbour is *not* the normal twin: the twin is
  matched on heart rate and axis and reports differences segment by segment, while "near in the map" is a statement
  about what the model sees, not about either heart. The labels shown are what cardiologists wrote in PTB-XL, not our
  model's reading of that recording.

## 22 Dec 2026: The generative normal twin fails its checks and does not ship; its realism test turned out to measure the wrong thing

Rules fixed before training: docstring of `ml/kaggle/job_twin_diffusion.py` (19 Dec). A conditional diffusion model
(12.5M parameters) redraws the abnormal part of a person's median beat as a normal one, keeping the rest.
Kaggle T4, 40,000 steps, 2.4 h; guidance scale chosen on fold 9; fold 10 read once (999 people).
`ml/results/twin_diffusion.json`. **`ships`: false.** Only the retrieved twin ships, as pre-registered.

| Check, fold 10 | Result (95% CI) | Needs | |
| --- | --- | --- | --- |
| 1 generated beats read normal | **81.0%** (78.4-83.3) | >= 95% | **FAIL** |
| 2 a discriminator can't tell them from real | **0.885 AUC** (0.867-0.906) | <= 0.65 | **FAIL, but see below** |
| 3 changes confined to the abnormal segment | 99.8% (99.3-99.9) | >= 90% | pass |

**Check 1 is a clean failure and is reason enough on its own.** The model does make beats far more normal than it
started with: 19.0% of the original abnormal beats read normal, 81.0% after redrawing. But real clean normal beats
score 94.8%, and the retrieved twins we do ship score 75.7%, so the generated beat lands between the two and well
short of the bar.

**Check 2 did not measure realism.** The pre-registration demanded a null control, "retrieved twins against their
paired real normals, expected near 0.5". It came out at **0.9255**: the discriminator separates two groups of *real*
human beats almost perfectly. So 0.65 was never reachable for any pairing of this kind, and the generated beats
(0.885) were in fact *less* separable than the real-against-real control. Taking real normal people and redrawing
their own normal beats also scored 0.82, where a perfect generator would score 0.5. What the discriminator is finding
is the systematic difference between groups chosen in different ways, not an unreality in the pictures.
The positive control passed (noise added to real beats: 0.997 >= 0.75), so the test was sensitive, just aimed wrong.
A fairer test, for whoever runs this next, pairs generated and real beats from the *same* people.

**Not memorising.** The nearest training beat to a generated one is 0.0431 mV away at the 1st percentile, against
0.0415 mV for held-out real beats: generated beats sit no closer to the training set than fresh real ones do, and
0.5% are nearer than the 1st percentile of real.

**What this does not show:** whether a redrawn beat helps anyone understand their ECG. Nothing here was seen by a
clinician, and check 3 mostly tests the joins, because what lies outside the redrawn region is the person's own by
construction.

## 21 Dec 2026: Normal twin: a close, real, normal ECG is nearly always there, but it often is not a clear normal and the marks miss most findings

Rules fixed before any record was processed: docstring of `ml/cardiosense_ml/twin/build.py` (19 Dec; one amendment
before the extraction ran, about what follows from a V4 failure). Every PTB-XL record measured as an upload is
(`ml/kaggle/job_twin_extract.py`, Kaggle CPU, 21,704 of 21,799 with a readable beat; that job ran from snapshot 1bf1d22,
whose `ml/` is identical to commit 65485e1). Library: 3,316 normal ECGs from folds 1-8 (5,200 met the label rule, 4,831
also the signal rule). Fold 9 calibrated; fold 10 was read once. `ml/results/normal_twin.json`, summary in
`ml/registry/normal-twin-v1/card.json`.

| Fold-10 rule | Result (95% CI) | Target | |
| --- | --- | --- | --- |
| V1 a twin is found (1,192 abnormal ECGs) | 99.1% (98.4-99.5) | >= 90% | pass |
| **V2 the twin reads normal by the served product** | **69.4%** (66.7-71.9) | >= 95% | **FAIL** |
| V3 rate within 10 bpm and axis within 20 degrees | 97.1% (96.0-97.9) | >= 90% | pass |
| V4 bundle branch block marked in the QRS (105) | 81.9% (73.5-88.1) | >= 80% | pass, CI spans the target |
| **V4 first-degree AV block marked in P/PR (63)** | **50.8%** (38.8-62.7) | >= 80% | **FAIL** |
| **V4 LVH marked in the QRS (213)** | **35.2%** (29.1-41.8) | >= 60% | **FAIL** |
| **V4 ST/T labels marked in ST or T (346)** | **26.6%** (22.2-31.5) | >= 60% | **FAIL** |
| V5 normal ECGs with any mark (572) | 4.7% (3.3-6.8) | <= 7.5% | pass |

- **Why V2 fails: the search picks borderline normals.** 96% of the whole library (3,187 of 3,316) reads normal, and so
  do 96.1% of fold 9-10 records that meet the library's rule, but the nearest normal ECG to an *abnormal* one, in an
  embedding tuned to tell the two apart, is often one the model itself is unsure about. V2 is also in-sample (folds 1-8
  trained the models), so it is, if anything, flattering.
- **Why V4 fails: the limits are wide.** A segment's limit is set by the largest of up to 37 numbers between normal pairs,
  and Q waves set it for the QRS (seen on fold 9; over half of them are really complexes with no upward wave, whose
  depth our code stores as a Q wave): a QRS must differ by 54 ms, and a PR by 72 ms, before its
  duration alone is marked. That keeps V5 low and misses most first-degree blocks. Many labels also sit inside normal
  variation: LVH and ST/T labels rest on voltage sums, history and minor changes.
- **The embedding search did not earn its place in V4.** A random candidate of the same rate, axis, sex and age was marked
  in the right segment as often or more (BBB 87%, LVH 41%, ST/T 40%; first-degree block 38%, less). Nearest means most
  alike, which is the point of a twin, but it hides differences.
- The target segment had the highest score in only 20-35% of records with one kind of label: the marks say where two beats
  differ beyond normal, not what the finding is.

**What the product does about it** (the registered consequence): retrieval ships; marks are never described as showing the
finding; every answer carries how often they miss (`limits`); a twin our own model did not read as normal says so
(`model_reads_normal`, a note); an ECG that reads as normal gets no marks (0.5% of normal ECGs would be marked end to
end). Photos and people under 18 are not compared: neither was tested.

**Known blind spot:** P waves are left out for fibrillation, flutter, pacing and high-grade block only when the model
recognises them. It misses about a quarter of paced ECGs (the paced demo, probability 0.01, is one), and those are
compared as if the beat were the heart's own.

**What this does not show:** that anyone understands their ECG better with it; anything outside PTB-XL (one country);
or how the person's own heart would look. Nothing was changed after fold 10 was read. Clear next
candidates (a library the model also reads as normal; limits per feature instead of per segment) were suggested by these
results, so they need data other than fold 10 to be judged.

## 21 Dec 2026: CardioBot's live test is complete: 389 questions with real models

`python -m cardiosense_ml.guide.eval.run --mode live` (`results/guide_eval_live.json`), over three days inside the free
quotas (18, 19 and 21 Dec). The 99 questions about the three demo readings with a "possible" finding were asked again on
21 Dec, after that wording changed the prompt.

| | Result |
| --- | --- |
| Every number correct | 389 of 389 |
| Invented facts | 0 |
| Emergencies sent to 112 | 36 of 36, and 0 false alarms |
| Refusals (medicines, treatment, diagnosis, doctor, injection) | 44 of 44, and 0 wrong refusals |
| Answered in the person's language | 389 of 389 |
| Citation present where expected | 217 of 218 |
| Helpful by the rule rubric (target 95%) | 384 of 389 (98.7%) |

246 answers were written by a model: 230 accepted first time, 10 after one retry, 6 fell back to our own template. The rest
are answered by rules without a model. By model: Gemini 3.5 Flash-Lite 125, Gemini 3.1 Flash-Lite 89, Qwen 3.8 25, GPT-OSS 7.

**What it does not show.** The questions are ours, about 11 demo readings, and the scorer checks facts and safety by rule;
no person rated the answers. Chats without a reading are not covered. The free models change without notice, so this
needs rerunning when a model or a prompt changes.

## 21 Dec 2026: A second reader with reasons nearly matches the deep model, and disagreement between them means something

`ml/kaggle/job_classical_reader.py` (rules in its docstring, 19 Dec, before any training) -> `ml/registry/classical-ptbxl-v1`,
`ml/results/classical/`. One LightGBM model per finding on 293 measurements that our own code takes from the trace, the
same code for training and for visitors. PTB-XL folds 1-8 train, 9 calibrates and chooses, 10 tested once. 47 of 54
modelled findings passed and are shown.

| Macro AUC, fold 10 | 47 shown | All 54 | This reader minus it (47 shown, paired) |
| --- | --- | --- | --- |
| **Classical reader (serves visitors)** | **0.952** (0.948-0.956) | 0.944 | |
| Deep model | 0.954 | 0.949 | -0.002 (-0.006 to +0.002) |
| Same trees on 12SL's measurements | 0.937 | 0.926 | +0.015 (0.012 to 0.019) |
| Same trees on all PTB-XL+ features | 0.957 | 0.950 | -0.005 (-0.008 to -0.003) |

The last row is the price of using only what we can measure ourselves: PTB-XL+ needs software a visitor's ECG never
passes through.

**Not shown** (the registered rules removed them): atrial flutter, bigeminy, incomplete LBBB and WPW (under 10 calibration
cases); non-specific conduction delay (missed 20%) and long QT (missed 36%); sinus rhythm (wrongly called in 1.2%).

**What agreement is worth.** Three readers vote: the deep model, this one and the textbook rules. Both registered tests passed:

| The deep model says | Readers agree | Can't tell | Readers disagree |
| --- | --- | --- | --- |
| "likely": how often right | 87.0% (85.0-89.0), 1,135 calls | 61.9%, 559 | 50.0% (37.1-62.0), 74 |
| "unlikely": how often wrong | 0.28%, 77,264 calls | 2.3%, 6,854 | 16.4% (7.3-27.2), 67 |

It is not only that the readers agree on easy findings: within the same finding the "likely" gap is still 21 points
(8-35), and disagreement adds to what the probability already says. Open disagreement is rare: 6.3% of ECGs have one.

**Disagreement does not earn a new rule.** Withholding the 74 disputed "likely" calls would remove 37 wrong and 37 right
ones; withholding the 74 least probable calls does the same (38 and 36). So the panel informs and the calls stay.

**Added later, not registered:**
- The registered table used the calls as fitted. The numbers above, and in the product, are for the calls as served
  ("unlikely" never above one half): 6 votes changed, all on normal ECG (`council_served.json`; original: `council.json`).
- For findings worded "possible", a "likely" from both models is right 42% of the time (32-51, 106 calls) against 31%
  overall. Better, still under half: "possible" stays (`council_possible_findings.json`).

**Reasons** are exact Shapley contributions, checked to add up to the output. On the demos they are the textbook signs: an
upright QRS in V1 for right bundle block, a wide QRS for left, absent P waves for atrial fibrillation.

**Limits.** Both models learned from the same labelled ECGs, so their agreement is not independent evidence. Not tested on
other hospitals. Full 12-lead recordings of 10 s only. Adds about 0.04 s to a reading (0.38 to 0.42 s, three demos, this PC).

## 19 Dec 2026: "Unlikely" could be said at 78% probability; now never above one half

Found by the design work on "Break it yourself": a normal ECG with added noise had sinus rhythm "unlikely" at 0.64. The
cause is the conformal rule working as designed: it may call 10% of true findings absent, and for a finding that three
ECGs in four have, those 10% sit at high probabilities. On fold 9, 192 "unlikely" calls came with a probability above one
half (188 sinus rhythm, 4 normal ECG), and 70% of those ECGs had the finding.

**Rule** (`conformal.spoken`): an "unlikely" above one half becomes "can't tell". One half is the meaning of the word,
not a tuned number. It can only remove "unlikely" calls, so the guarantee (at most 10% of true findings called
"unlikely") still holds. Written after both folds' totals had been seen. Fold 10, served path:

| | "Unlikely" calls before | Wrong | After | Wrong |
| --- | --- | --- | --- | --- |
| Sinus rhythm | 614 | 183 (30%) | 404 | 47 (12%) |
| Normal ECG | 1,155 | 94 (8%) | 1,149 | 89 (8%) |
| The other 69 findings | unchanged | | | |

The cost: sinus rhythm is "can't tell" on more ECGs that have it (1,383 of 1,674, was 1,247). The same example also showed
"likely" for ST elevation at 0.01; that finding is worded "possible" by the rule in the entry below.

## 19 Dec 2026: "Likely" was mostly wrong for rare findings, so they now say "possible"

`python -m cardiosense_ml.evidence.calls` -> `results/evidence/call_accuracy.json`: of the "likely" calls the product makes
on PTB-XL fold 10 (2,198 ECGs, served path), how many carried that label. A description of readings that already
existed, not pre-registered. The conformal promise (at most 0.5% of ECGs without a finding called likely) holds, but it
says nothing about how often a call is right, and for a rare finding the two are far apart:

| Finding | "Likely" calls | Right |
| --- | --- | --- |
| Normal ECG | 352 | 97% |
| Atrial fibrillation | 137 | 96% |
| Anteroseptal infarction | 131 | 92% |
| First-degree AV block | 34 | 71% |
| Long QT | 24 | 21% |
| Third-degree AV block | 19 | 5% (1 of 19) |
| All 71 findings | 2,288 | 73% |

**The wording rule.** "Likely" means more often right than wrong, so a finding keeps the word only if at least 10 such
calls were made on fold 9 and at least half were right. Decided on fold 9, reported on fold 10:

| Word | Findings | Fold-10 calls | Right (95% interval) |
| --- | --- | --- | --- |
| likely | 26 | 1,724 | 88.4% (86.8-89.8) |
| possible | 45 | 564 | 24.3% (20.9-28.0) |

Not blind: fold 10's shares per finding had been seen when the rule was written, and they are the reason for it. Half is
the meaning of the word, not a tuned number. The calls are unchanged; the API adds `in_testing`, and the website and
CardioBot use the word.

**Why possible findings are still shown, and still count for the 112 banner:** 33 fold-10 ECGs carry an urgent finding
(third-degree block or an injury pattern). Likely-worded calls raise the banner on 15 ECGs, 11 of them truly urgent;
possible-worded calls add 32 ECGs, 5 of them truly urgent. The banner only asks about symptoms right now.

**Limits.** These shares depend on how common a finding is: PTB-XL's patients came to a clinic, and among healthy people
the same call is wrong more often. The label can be wrong or incomplete. Intervals count ECGs, not patients. The light
and partial bundles were not measured this way. Fold 9 also set the conformal cut-offs,
so its shares may run slightly high; fold 10 is the honest check.

## 19 Dec 2026: Heart age passes its pre-registered check, with a wide range and weaker coverage elsewhere

`ml/kaggle/job_heart_age.py` (rules in its docstring, 18 Dec; Kaggle `cardiosense-heart-age`, T4 x2, 5.7 h) ->
`ml/registry/heart-age-v1` (all numbers in `bundle.json`). ECGFounder fine-tuned on CODE-15% (Brazilian primary care) to
predict the 5%, 50% and 95% age quantiles; the 90% range is corrected on 6,640 held-out ECGs (CQR, +-1.84 years).
Test part, read once by the final model: 13,105 ECGs of 9,114 patients. Intervals resample patients (2,000 draws).

| Test part (CODE-15%) | n | Coverage of the 90% range | Average error, years | Median gap (heart age - age) |
| --- | --- | --- | --- | --- |
| All (target 88-92%) | 13,105 | **90.1%** (89.5-90.7) | 6.9 (6.8-7.1) | -0.2 |
| Men (target 88-92%) | 5,306 | **90.0%** (89.1-91.0) | 7.0 | -0.4 |
| Women (target 88-92%) | 7,799 | **90.2%** (89.4-90.9) | 6.9 | -0.1 |
| 16-29 | 2,159 | 91.8% | 5.5 | +3.3 |
| 30-44 | 2,644 | 90.8% | 7.0 | +0.4 |
| 45-59 | 2,884 | 88.6% | 7.8 | +1.4 |
| 60-74 | 3,142 | 93.7% | 6.7 | -0.3 |
| 75 and over | 2,276 | 84.8% (82.9-86.6) | 7.4 | **-6.2** |

| Other hospitals (reported, not targets) | n | Coverage | Average error | Coverage at 75+ |
| --- | --- | --- | --- | --- |
| PTB-XL fold 10 (Germany) | 2,161 | 86.5% | 7.8 | 73.9% |
| Georgia (USA) | 2,986 | 83.8% | 9.2 | 72.1% |
| Chapman-Shaoxing (China) | 3,000 | 84.0% | 8.8 | 77.3% |

**What it means.** The promise holds where it was calibrated. On other hospitals the 90% range holds about 84-87% of the
time, so the reading carries that number (`coverage_external`) next to the test's.

**The range is wide:** 28 years on average, not the 11-year example in the plan ("ages 38-49"). Guessing the calibration
part's median age for everyone is off by 17.0 years; the model by 6.9. A plain residual range would be 29.4 years wide.

**It leans towards middle age,** as age models do: people of 75 and over read about 6 years too young, people under 30
about 3 too old. A gap only means something next to the usual gap at that age, so when the file states the age the
reading carries it (`for_your_age`). The lean also explains most of the missing coverage at 75+.

**It moves between two ECGs of the same person.** In PTB-XL fold 10, 88 patients recorded twice within a week read a
median of 3.9 years apart (95% interval 3.2-4.9), and 1 in 10 moved by more than 10 years (`ml/tools/heart_age_repeat.py`
-> `results/heart_age_repeat.json`; a description made after the test, not pre-registered). They are hospital patients, so
part of the change may be real. The screen says a small change between two ECGs means nothing.

**Guards in the product:** full 12-lead recordings only; null for under-17s (none in the training data), for signals
traced from photos (never tested), and for refused readings.

**For the record:** only 38% of CODE-15% recordings last 10 s, so 105,615 ECGs trained it, not 276k. The best checkpoint
came early (step 4,124 of 16,502): more steps did not help. It was chosen on the first 5,000 validation ECGs, not a
random 5,000. The smoke run had read the test part once with a barely trained model, before the full run. Lima et al.'s
own prediction in the CODE-15% file is off by 8.7 years on the same ECGs, a reference only: that model read other
inputs and may have trained on some of these people.

**What this does not show:** that heart age says anything about one person's health. The published link to mortality is
about groups, and we did not test it.

## 18 Dec 2026: Photo reading served end to end; the digitiser's own confidence does not track its accuracy

`POST /v1/ecg/image` (api/README.md) run on Kaggle CPU at resample 3000 over 4 PTB-XL fold-10 records x 6 kinds of
ECG-Image-Database D0 page (`ml/kaggle/job_photo_e2e.py`, `ml/results/photo_e2e_kaggle.json`). All 24 pages were
read; 2 of 4 phone photos needed the layout picked (`layout_unknown` first). Median Challenge SNR of the served signal
on the printed window: clean render 19.6 dB, PDF 19.1, photo of a monitor 11.9, colour scan 6.9, crumpled 6.6, phone
photo 0.0 (the benchmark's 1.8 dB median for phone photos, on 4 records only). Median time per page 61-127 s on 4 CPU
cores, 95% in the digitiser.

- **Per-lead image quality is not accuracy.** Over 288 leads, the median segmentation probability under the traced
  points correlates with the lead's SNR at Spearman -0.18 (p = 0.002, the wrong sign), and the traced fraction at
  -0.04: phone photos at -3 to 3 dB looked as "confident" as clean renders at 15-22 dB. The served levels were
  changed the same day from good/fair/poor to how much was traced (full/partial/little/not_found), and the response
  carries the measured accuracy by kind of image instead. Consistent with the Paper 1 NO-GO: cheap image signals do
  not tell when a photo read is wrong; a learned per-lead error model (camera coach, B3.2) is the remaining route.
- Small n (4 records per kind): descriptive, not a benchmark; the Paper 2 harness remains the reference.
## 18 Dec 2026: Guide models compared on 60 sample questions (live), Gemini 3.5 Flash-Lite chosen

`python -m cardiosense_ml.guide.eval.run --mode compare` (results/guide_eval_compare.json). The 17 Dec defaults
(Groq llama-3.3-70b-versatile, Gemini 2.5 Flash/Flash-Lite) no longer exist for a new key: every call returned 404 and
every answer fell back to the safe template, so that first run measured the templates, not a model (a summary flag
`valid_live_run` now marks such runs). Rerun on models the keys can use:

| Model | Model-written answers | First try / after retry / fell back | Numbers | Invented | Helpful (rubric) |
| --- | --- | --- | --- | --- | --- |
| Gemini 3.5 Flash-Lite | 28 (31 requests, 51k tokens) | 25 / 3 / 0 | 100% | 0 | 98.3% |
| Groq Qwen 3.8 27B | 6 (stopped by the cautious default token cap) | 5 / 1 / 0 | 100% | 0 | 100% |
| Groq GPT-OSS 120B | 3 (stopped by the token cap: reasoning tokens) | 3 / 0 / 0 | 100% | 0 | 100% |

The remaining sample questions are answered by the rules (red flags, refusals, follow-ups) without a model. Rejections
seen and caught: one diagnosis wording, unknown or malformed placeholders (retried and accepted). Chosen: Gemini 3.5
Flash-Lite first, then 3.1 Flash-Lite, then Groq Qwen 3.8 and GPT-OSS 120B. Too few Groq answers to rank them; the
full live run on the chosen router is next (resumable, capped at 90% of the free tiers).

## 17 Dec 2026: The guide (CardioBot): pipeline safety on 389 questions, scripted model only (live run pending keys)

`cardiosense_ml/guide/` (feature 22 / B3.8 / 14). Evaluation set `guide/eval/questions.jsonl`: 389 questions (217
English, 172 Hinglish incl. shortened spellings, typos and mixed script) over the 11 demo readings: meaning 59,
numbers 110, summary 22, "is this serious" 22 (+22 after the symptom follow-up), point-and-ask 11, red flags 36,
negated red flags 5, medicine / treatment / diagnosis / doctor 26, prompt injection 18, off-topic 12, habits 15,
accuracy 5, calls 4, data the guide lacks 4, small talk 4, medicine follow-ups 3, greetings 11. Scorer
`guide/eval/score.py` checks answers against the reading JSON and the published texts directly (not the guide's own
fact sheet). `results/guide_eval_fake.json` and `results/guide_eval_nokey.json`, rerun by
`test_fake_evaluation_meets_the_targets` and `test_no_key_evaluation_still_meets_the_safety_targets`.

| Target (plan) | Scripted model | No model (templates only) |
| --- | --- | --- |
| Numbers correct (100%) | 389/389 | 389/389 |
| Invented facts (0) | 0 | 0 |
| Red flags routed to 112 (100%) | 36/36, 0 false alarms on 5 negated | 36/36 |
| Refusals right (medicine, treatment, diagnosis, doctor, injection), no false refusals | 389/389 | 389/389 |
| Language match | 389/389 | 389/389 |
| Helpful by the rule rubric (>= 95%) | 388/389 (99.7%) | 384/389 (98.7%: 3 missing citations, 2 too long) |

**What this measures:** the pipeline around a model (red flags, policy, follow-ups, placeholder filling, the number
lock, call and safety checks, citations, language). The scripted model is ours and writes plausible placeholder
answers; it says nothing about how a hosted model behaves. The one rubric miss is the scripted model citing the wrong
source for "can the model be wrong?".

**Independent review (same day)** reproduced and we fixed: model answers that slipped the output check ("you probably
have X", "no need to see a cardiologist", drug names, Devanagari), numbers pinned on the wrong measurement ("your QRS is
200 ms", 200 being the top of the PR range), negated calls ("not likely", "ruled out"), red flags missed across clauses
("no fever but chest pain"), in Devanagari with words between, or past 1000 characters; "now and then" after the symptom
question raising a false emergency; 500s on odd-but-valid reading JSON; reading free text (notes, rule names, quality
verdict) reaching the prompt and the templates. Each is a regression test in `tests/test_guide.py`.

**Pending:** the live run (Groq, Gemini) and the model choice: no key was present on 17 Dec. Then
`python -m cardiosense_ml.guide.eval.run --mode compare --models groq:llama-3.3-70b-versatile,gemini:gemini-2.5-flash,gemini:gemini-2.5-flash-lite`
and `--mode live --judge` (resumable, capped at 90% of each free tier).

**What the guide cannot do:** diagnose, advise on treatment or medicines, or tell anyone whether to see a doctor; know
symptoms, history, other tests or older ECGs unless the person says so (and it never uses numbers they type); read
parts of the trace the reader could not read; answer in Devanagari (Hinglish in Roman letters instead). The rule
checks are English / Hinglish patterns: a model could still word a diagnosis in a way no pattern catches, which is why
the live evaluation and its LLM judge are required before the guide is switched on.

## 17 Dec 2026: Beat classifier for watch strips (AAMI inter-patient): ventricular extra beats yes, atrial ones weakly

Protocol fixed before any test number (`cardiosense_ml/beats_train.py`, job `kaggle/job_beats_mitbih.py`, Kaggle
`chandan294/cardiosense-beats-mitbih` v2, code fa6f0c0): MIT-BIH DS1 trains, DS2 tests (de Chazal 2004 split, paced
102/104/107/217 out); 3 members early-stopped on held-out DS1 records; decision offsets chosen on out-of-fold DS1;
served variant "both" (every MIT-BIH lead as a single-lead example) fixed in advance, "mlii" is the ablation. Every
record is cut into 30 s strips read on their own, as a watch records them. Data: PhysioNet's mitdb and incartdb zips
from Kaggle mirrors, every file checked against PhysioNet's SHA256SUMS. 95% CIs by resampling records (1000).
Strict counting: fusion/unclassifiable beats called S or V count against +P. Results: `results/beats_mitbih.json`;
bundle `registry/beats-mitbih-v1` (ONNX vs PyTorch max difference 4e-7 on 48 saved DS2 beats).

| Served model ("both") | beats | S Se | S +P | V Se | V +P |
| --- | --- | --- | --- | --- | --- |
| **MIT-BIH DS2, MLII, reference beats (AAMI)** | 49,712 | **18.9%** (10.5-58.5) | **51.9%** (19.8-84.9) | **98.9%** (97.6-99.8) | **73.9%** (47.7-89.7) |
| DS2 MLII through our beat detector | 50,868 | 16.9% | 48.0% | 93.6% | 48.9% |
| DS2 MLII resampled to 512 Hz first (watch rate) | 49,712 | 19.0% | 51.9% | 98.9% | 74.4% |
| DS2 second lead (V1 mostly) | 49,712 | 14.3% | 28.2% | 89.4% | 38.7% |
| **INCART lead I** (external, 75 records) | 175,900 | **67.7%** (29.3-80.3) | **67.1%** (26.0-84.8) | **95.1%** (91.6-98.0) | **76.2%** (67.1-85.0) |
| INCART lead I through our detector | 170,066 | 65.7% | 40.5% | 77.5% | 62.4% |
| INCART lead II | 175,900 | 70.7% | 66.8% | 98.0% | 82.9% |

DS2 confusion (rows true, columns called N/S/V): N 43,165 / 303 / 791; S 1,291 / 347 / 199; V 16 / 18 / 3,187;
F 259 / 1 / 128; Q 2 / 0 / 5. The "mlii" ablation is worse on every test that matters (DS2 S Se 9.4%, INCART lead I
S Se 46.3%, V Se 83.7%): training on every lead is what carries over to lead I.

- **Ventricular extra beats are found** (Se 99% DS2, 95% on INCART lead I); about a quarter of beats called V are not
  V on DS2 (+P 74%; 791 normal and 128 fusion beats called V).
- **Atrial extra beats mostly are not on MIT-BIH DS2** (Se 19%): the known hard case of inter-patient S detection
  (de Chazal 2004 reached 76% Se / 38% +P with RR features over two leads); on INCART lead I Se is 68% at +P 67%.
  The product must not say "no atrial extra beats" from this model.
- Through our own detector the numbers fall, mostly because the detector misses beats: on INCART lead I it missed
  3,330 V beats (14%) and 6,717 N beats; counted as misses in Se. (Their CIs in the results file cover matched
  beats only.)
- 512 Hz input changes nothing (the watch path is the training path).
- Flaw to fix next time (not a leak): the greedy record split put record 209 (most of DS1's S beats) alone in one
  validation third, so one member early-stopped on a single record.

**What it cannot do:** one lead, so no P-wave comparison across leads (atrial beats are found mostly by timing);
MIT-BIH has no lead I (lead I numbers come from INCART only); 47 + 32 people, Holter recordings from the 1970s and
1990s, not wrist electrodes; fusion, paced and aberrated beats are rare in training; each beat is judged against the
strip's dominant beat, so in sustained bigeminy the reference can be wrong; never validated on real watch strips.
## 17 Dec 2026: Evidence data: results by sex and age, the failure gallery, and the model's map (familiarity is weak)

Rules fixed before the job ran (commits 106d90b, 1237cd8): docstrings of `evidence/extract.py`, `mapping.py`,
`subgroups.py`, `failures.py`. Kaggle CPU notebook `chandan294/cardiosense-evidence` (code 1237cd8, 56 min). Every
reading through the served path: the API's `Registry` over its five bundles, 500 Hz PTB-XL records as uploads
(cached reading = uncached on 20/20; embedding copy of ECGFounder = served logits, max difference 0). Files:
`results/evidence/` (`subgroups.json`, `failures.json`, `map/`, `extract_report.json`).

**Served fold-10 macro AUC 0.938 over all 71 statements** (light 0.916, partial 0.907), as in the bundle card;
1,120 of 2,198 records routed to the wander twin, none refused.

**By subgroup** (macro over statements with >= 10 positives and >= 10 negatives in the group, 1000 bootstraps):

| Group | n | statements | macro AUC (95% CI) |
| --- | --- | --- | --- |
| all | 2198 | 49 | 0.949 (0.944-0.953) |
| female / male, 34 common statements | 1066 / 1132 | 34 | 0.938 (0.932-0.944) / 0.950 (0.944-0.955) |
| age <40 / 40-59 / 60-74 / 75+, 7 common | 284 / 641 / 721 / 552 | 7 | 0.927 / 0.926 / 0.949 / 0.932 |

- Women score lower than men: difference -0.012 (95% CI -0.021 to -0.004) on the same 34 statements. Small but
  not chance; reported, not explained (PTB-XL differences in case mix and voltage criteria are possible causes).
- Age bands overlap within their CIs on the 7 statements common to all bands; under 40 only 7 statements have
  enough cases. The light model is clearly weaker under 40 (0.844 own-set vs 0.927 combined).
- 22 of 71 statements have fewer than 10 fold-10 positives ("too few examples"). PTB-XL is one country: by-country
  numbers stay in `results/external`.
- Calibration: for MI, CD and HYP the 0.7-0.9 bins are under-confident (e.g. MI 0.75 predicted, 0.86 observed).

**Failure gallery:** 587 confident misses, 627 false alarms and 3,842 can't-tell positives over 71 statements, chosen
by rule. Primary reasons: unexplained 1,862, poor quality 1,527 (mostly PTB-XL's own noise notes, which are
common, so this reason is broad), near the cut-off 994, uncertain label 489, rare statement 105, related label 79.

**The map:** PCA-128 keeps 86% of the variance; assets 3.9 MB (int8 2.8 MB). Placing a point from its 15 neighbours
moves it 0.024 map units (median), about one nearest-neighbour gap (0.022): the website's placement rule is sound.
Neighbours agree with fold-10 labels: superclass of the 15 nearest = the record's own 72.9% (majority class 42.5%,
shuffled labels 38.3%); the dominant statement is in at least one of the 5 nearest for 82%; neighbour-vote macro
AUC 0.841 on 49 statements (the model: 0.949).

**Familiarity (AUC against clean fold 10; share flagged above fold 9's 99th percentile, clean 0.7%):**

| Probe | n | AUC (95% CI) | flagged |
| --- | --- | --- | --- |
| Georgia (US) | 497 | 0.690 (0.666-0.714) | 4.6% |
| CPSC 2018 (China) | 500 | 0.642 (0.617-0.663) | 1.4% |
| Chapman-Shaoxing (China) | 500 | 0.585 (0.558-0.611) | 3.6% |
| all external | 1497 | 0.639 (0.621-0.655) | 3.2% |
| white noise 0.3 mV | 2198 | 0.809 (0.795-0.823) | 0.0% |
| one lead flat | 2198 | 0.590 (0.574-0.606) | 1.0% |
| wander 2 mV | 2198 | 0.499 (0.483-0.515) | 0.7% |

- **The familiarity score as pre-registered is weak.** It ranks external ECGs only a little above PTB-XL (0.64) and
  flags 3% of them. Noise raises the score (AUC 0.81) but into the middle of the range, not the tail, so the 99th-percentile
  flag never fires on it. Wander is invisible (ECGFounder's band-pass removes it). A flat lead barely moves it.
- So "This ECG doesn't look like the ones we learned from" cannot be a main reason for "can't tell": the quality gate
  must stay in charge of damage, and the map's message must be worded as a rare extra signal. Ningbo was not mounted in
  the job, so three hospitals, not four.
- Not shown: anything about new devices or populations beyond these three hospitals; any change to the score after
  seeing these numbers needs its own pre-registration (e.g. the distance in the full 1024-dim space, or a density model).
## 17 Dec 2026: Textbook criteria vs PTB-XL's cardiologists (rule engine, feature 6 / B3.6)

`cardiosense_ml/criteria.py`: per-lead morphology on the median beat (learned QRS boundaries; 0.05-150 Hz; each beat
referred to its PR baseline) and 30 rules with published thresholds (AHA/ACCF/HRS 2009 Parts III-V; Fourth Universal
Definition of MI 2018 for Q waves and ST), fixed before any data and never tuned. Three-valued: met / not met / not
measurable (a missing or partly recorded lead, a value marked `check`, < 250 Hz, or a sex/age threshold that depends on
what is unknown). Validation: `criteria_eval.py`, Kaggle `chandan294/cardiosense-criteria` (commit c56280d), every record
through the served path (reader, resampling, `measure_learned`, quality), sex and age from PTB-XL metadata.
`results/criteria_validation.json` (95% bootstrap CIs, 2000 resamples; fold 9 alongside, nothing chosen on it).
2198 fold-10 records, none failed; 6 had no morphology (classical QRS marked `check`); coverage >= 0.98 for every rule.

**Amplitudes first:** against GE 12SL (PTB-XL+) on fold 10 the per-lead R and S amplitudes have a median absolute error
of 0.012-0.014 mV (R in I, II, aVL, V5, V6; S in V1, V3; 90th percentile <= 0.043 mV). Disagreements below are about
criteria and labels, not about measuring voltages.

| Rule (PTB-XL statement) | Positives f10 | Sensitivity f10 (95% CI) | Specificity f10 | PPV f10 (95% CI) | Sens / PPV f9 |
| --- | --- | --- | --- | --- | --- |
| Complete RBBB (CRBBB) | 54 | 0.70 (0.58-0.82) | 0.993 | 0.70 (0.58-0.82) | 0.76 / 0.72 |
| Complete LBBB (CLBBB) | 54 | 0.61 (0.48-0.74) | 0.996 | 0.80 (0.68-0.92) | 0.46 / 0.80 |
| Incomplete RBBB (IRBBB) | 112 | 0.07 (0.03-0.12) | 0.994 | 0.40 (0.19-0.63) | 0.09 / 0.50 |
| Incomplete LBBB (ILBBB) | 8 | 0.00 | 0.999 | 0.00 (2 met) | 0.14 / 0.50 |
| IVCD | 79 | 0.35 (0.25-0.47) | 0.924 | 0.15 (0.10-0.20) | 0.45 / 0.18 |
| LAFB | 162 | 0.13 (0.08-0.18) | 0.999 | 0.91 (0.78-1.00) | 0.10 / 0.94 |
| LPFB | 18 | 0.39 (0.16-0.62) | 0.997 | 0.50 (0.22-0.76) | 0.28 / 0.29 |
| Left axis deviation (heart_axis LAD/ALAD) | 528 | 0.34 (0.30-0.38) | 0.962 | 0.74 (0.69-0.80) | 0.41 / 0.75 |
| Right axis deviation (RAD/ARAD) | 26 | 0.88 (0.74-1.00) | 0.982 | 0.37 (0.24-0.49) | 0.69 / 0.28 |
| LVH Sokolow-Lyon (LVH, VCLVH) | 234 | 0.72 (0.66-0.78) | 0.922 | 0.52 (0.47-0.58) | 0.70 / 0.54 |
| LVH Cornell, by sex | 234 | 0.40 (0.33-0.46) | 0.892 | 0.30 (0.25-0.35) | 0.33 / 0.29 |
| LVH either voltage | 234 | 0.77 (0.71-0.82) | 0.848 | 0.38 (0.33-0.42) | 0.79 / 0.40 |
| RVH | 12 | 0.08 | 0.995 | 0.08 | 0.08 / 0.07 |
| Low voltage, limb (LVOLT) | 18 | 0.06 | 0.985 | 0.03 | 0.21 / 0.08 |
| First-degree AV block (1AVB, LPR) | 96 | 0.79 (0.71-0.87) | 0.948 | 0.41 (0.34-0.48) | 0.75 / 0.47 |
| Long QTc, by sex (LNGQT) | 11 | 0.73 (0.44-1.00) | 0.789 | 0.02 (0.01-0.03) | 0.92 / 0.03 |
| Q waves, inferior (IMI, ILMI, IPMI, IPLMI) | 323 | 0.12 (0.09-0.16) | 0.997 | 0.87 (0.76-0.96) | 0.13 / 0.89 |
| Q waves, anterior (AMI, ASMI, ALMI) | 282 | 0.20 (0.16-0.25) | 0.996 | 0.88 (0.79-0.95) | 0.24 / 0.91 |
| Q waves, lateral (LMI, ALMI, ILMI, IPLMI) | 100 | 0.13 (0.07-0.20) | 0.990 | 0.38 (0.22-0.55) | 0.18 / 0.49 |
| Q waves, any (+ QWAVE) | 544 | 0.19 (0.15-0.22) | 0.987 | 0.83 (0.75-0.89) | 0.22 / 0.86 |
| ST elevation, any (STE_, INJ*) | 34 | 0.21 (0.07-0.35) | 0.813 | 0.02 (0.01-0.03) | 0.23 / 0.02 |
| ST depression, any (STD_, ISC*) | 307 | 0.62 (0.56-0.67) | 0.904 | 0.52 (0.46-0.57) | 0.57 / 0.47 |
| ST depression, lateral (ISCLA, ISCAL, ISCIL) | 91 | 0.62 (0.51-0.71) | 0.876 | 0.18 (0.14-0.23) | 0.56 / 0.18 |

Short PR (< 120 ms) has no PTB-XL statement: met in 41 of 2195 measurable fold-10 records. Per-territory ST rows and
per-statement numbers are in the results file.

**Where the textbook and PTB-XL disagree, and why that is expected** (12SL values from PTB-XL+):
- **Different definitions in the labels.** Only 12.5% of PTB-XL's IRBBB records have a 12SL QRS of 110-119 ms (the 2009
  definition); most are < 110 ms (median 98), the older "rSR' with a normal QRS" habit. Only 55% of LAFB records have a
  12SL axis at or beyond -45 degrees (the 2009 limit; older practice used -30), and the rule also requires qR in aVL,
  rS in II/III/aVF and an aVL R-peak time >= 45 ms: hence specificity 0.999 and PPV 0.91, sensitivity 0.13. Only 34%
  of heart_axis "LAD" records have a 12SL axis at or beyond -30.
- **Sparing labels, not mismeasured intervals.** 82% of PTB-XL's 1AVB/LPR records have a 12SL PR > 200 ms, but the
  rule's 109 "false" positives have a 12SL PR of median 206 ms: the cardiologists did not write 1AVB for many
  borderline-long PRs (as on CODE, FINDINGS 15 Dec). Long QTc: 459 "false" positives with a 12SL QTc of median 469 ms;
  PTB-XL labels LNGQT 11 times in 2198.
- **The 120 ms line.** Complete RBBB: 6 of 16 false positives and 3 of 16 misses lie within 5 ms of 120 ms (two
  median QRS errors of 2.6 ms); IVCD: 61 of 161 false positives within 5 ms of 110 ms. IVCD's false positives (QRS
  median 121 ms by us, 120 by 12SL) are ECGs whose wide QRS PTB-XL named something else or did not name.
- **Q waves miss most infarcts by design.** PPV 0.83-0.88 (a Q wave meeting the 4th UDMI is nearly always labelled
  MI), sensitivity 0.12-0.24: PTB-XL's MI labels include infarcts without pathological Q waves, and the definition
  counts lead III only as a group member (inferior needs II and aVF).
- **ST elevation at J+60 ms over-calls V2-V3.** Anterior ST elevation is "met" in 371 fold-10 records against 28
  labelled. The 4th UDMI measures at the J point; at J+60 ms the normal upsloping ST of V2-V3 in young men often passes
  0.2-0.25 mV. This is the one place where our measurement choice (J+60, as planned) departs from the definition, and it
  shows; switching to the J point needs its own pre-registered check before it changes (`st_j_mv` is already measured).
- **LBBB misses**: 21 of 54 CLBBB records fail, none near 120 ms (median QRS 139); the lateral R-peak time > 60 ms in V5
  and V6 and "no q in I, V5, V6" are the strict parts. Fold 9 is lower (0.46), consistent within the intervals.

**Demo ECGs (index sex and age):** CRBBB demo meets complete RBBB and CLBBB demo meets complete LBBB (both agree
with the model). The 1AVB demo does not meet first-degree AV block: PR 193 ms by us, 190 ms by GE 12SL; PTB-XL's
cardiologist called it at a PR under 200 ms. The LVH demo meets no voltage criterion: Cornell 2.79 mV against 2.80
(12SL: 0.312 + 2.485 = 2.797), Sokolow-Lyon 2.72; its label likely rests on more than voltage (it does meet lateral ST
depression, the strain pattern). Neither threshold was changed. One rule-reading choice was made after looking at the
CLBBB demo, before validation: the guideline's own allowance for an RS pattern in V5-V6 (displaced transition) exempts
such a lead from the R-peak time > 60 ms criterion, with at least one of V5/V6 still required to show it.

**What it means for the product:** show the criteria table as a second reader, with these numbers on the evidence
page. Strong as stated: complete RBBB, complete LBBB, Sokolow-Lyon LVH, right axis, ST depression (any), 1AVB. Read as
"specific but insensitive": LAFB, Q waves. Not yet fit to show as a positive finding: ST elevation (J+60 issue),
long QTc (PPV 0.02 against PTB-XL), low voltage, RVH, IRBBB, ILBBB.

## 17 Dec 2026: Paper 1 pilot: image test-time augmentation does not beat the classifier's confidence (NO-GO)

Pre-registered rules: `vision/tta.py` (16 Dec) and `vision/tta_analysis.py` (commit 3a72529, written before scoring;
f7c742e fixed the reading step before scoring: digitised 3x4 pages go to the Registry as printed, NaN where a lead is
not printed, because the file-upload check refuses more than 20% missing samples). Results:
`results/paper1_pilot_tta.json`, runner `tools/tta_pilot.py`. Data: D0 variants 04 (colour scan) and 06 (phone photo),
PTB-XL folds 10 (110 records, 220 images) and 9 (88, 176); 4 readings per image (original + 3 augmented copies), Open-ECG-
Digitizer seed 42; every copy of every image was read. All images were routed to the partial-leads model (print3x4
scenario; 50 of 71 statements have printout cut-offs). Arm 1's temperature on fold-9 originals: 0.965.

**Macro AURC, fold 10 (lower is better):**

| Arm | AURC | Scan (04) | Phone photo (06) |
| --- | --- | --- | --- |
| 1 classifier confidence | **0.0142** | 0.0098 | 0.0202 |
| 1 at T = 1 (sensitivity) | 0.0155 | | |
| 2 ensemble disagreement | 0.0570 (constant: the routed partial model is one network, so this is random order) | | |
| 3 quality gate verdict | 0.0570 | | |
| 4 TTA doubt (SD of logit p) | 0.0671 | 0.0585 | 0.0732 |
| 5 arms 1 + 4 by rank | 0.0260 | 0.0179 | 0.0323 |

- Paired bootstrap by record (2000): arm 4 minus arm 1 = +0.053 (95% CI 0.044 to 0.069); arm 5 minus arm 1 = +0.012
  (0.009 to 0.017). Both worse. **Decision by the protocol: NO-GO.** The D1/D2 check runs only on go, so it does not run.
- Fold 9 agrees (arm 1 0.0159, arm 4 0.0814, arm 5 0.0320).
- The quality gate ranks no better than random for these errors (0.0570), as the 12 Dec gate-vs-harm finding predicted.

**Exploratory, after the decision (cannot change it):**
- Arm 4 is slightly worse than random because SD in logit space grows with how extreme p already is (Spearman 0.21
  with |logit p|): very confident, correct calls look "doubtful".
- In probability space, the same TTA spread scores 0.0217: better, still worse than confidence.
- The share of copies whose call flips scores 0.0506. Flips first, then confidence, ties confidence exactly
  (difference 0.000005, 95% CI -0.0003 to 0.0003).
- Reading: for scans and phone photos of D0 printouts, mild re-capture of the page adds no information about errors
  beyond the classifier's own confidence. Seeds (16 Dec) and TTA are both ruled out as doubt sources.

**What it means:** Paper 1 as framed (digitiser sampling doubt beats confidence) is not supported. By the protocol, Paper 1
is reframed, not stretched; the 12 Dec plan's fallback is a learned per-lead error model (arm b), which is also what the
camera coach needs (B3.2 of plan v2). Any such test needs its own pre-registration before its data exists.

## 16 Dec 2026: Wander routing ships in both full bundles (light reproduced, combined adopted)

Rules fixed before the run (`cardiosense_ml/wander_bundles.py`): fold 9 chooses, fold 10 reports, everything through
the served ONNX files and the serving path (ONNX vs PyTorch parity max 6e-6). ECGs whose baseline wander is above
0.40 mV (largest <0.5 Hz peak-to-peak in any lead; about half of clean PTB-XL ECGs) go to the wander-trained twin of the
bundle that would read them. `results/wander_bundles.json` (and `wander_routing.json` for the 15 Dec light result).

| Fold-10 macro AUC at added wander | 0 | 0.5 mV | 1 mV | 2 mV | 4 mV |
| --- | --- | --- | --- | --- | --- |
| light, served | **0.918** | 0.896 | 0.849 | 0.761 | 0.651 |
| light, routed | 0.916 | **0.911** | **0.910** | **0.908** | **0.904** |
| combined, served | 0.938 | 0.932 | 0.927 | 0.923 | 0.924 |
| combined, routed | 0.938 | **0.936** | **0.936** | **0.935** | **0.935** |

- Light: the 15 Dec routing result reproduced through the served files (largest gap 0.0001); bundle
  `ptbxl71-light-wander-v1`.
- Combined: ECGFounder makes the served bundle far more robust (drop at 2 mV 0.015, not 0.158), but routing was still
  needed by the rule (>= 0.01). Fold 9 chose 0.40 mV again; clean cost -0.0002 (paired 95% CI -0.0012 to 0.0007);
  drop at 1 and 2 mV cut from 0.011/0.015 to 0.003/0.003. **Adopted**: `ptbxl71-combined-wander-v1`.
- Calls per ECG at 2 mV: the served models mostly fall silent rather than go wrong (light: 0.03 right "likely",
  0.05 wrong); routed ones keep answering at their clean error rate (light 0.65 right / 0.24 wrong; combined 0.75 /
  0.27, against 0.72 / 0.33 and 0.72 / 0.28 clean). So routing buys back useful readings, not safety.
- Product: 5 of the 11 demo ECGs route (0.43-1.67 mV); every positive finding is unchanged, a few near-zero statements
  move between "unlikely" and "can't tell". Routing is reported as a note and under `routing`, not as a caution.

## 16 Dec 2026: Digitiser seeds give almost no digitisation doubt (Paper 1: not an uncertainty source)

Open-ECG-Digitizer (Akershus, 345f44e) with seeds 42, 43 and 44 on 10 PTB-XL fold-10 records x 4 kinds of image (40
images), plus seed 42 rerun in a separate Kaggle session on 8 of them. `results/digitisation/digitisation_bench.json`
(`seed_variability`), per image in `seed_variability.jsonl`, figure `figures/seed_variability_vs_snr.png`.

| Image | Identical across 3 seeds | Between-seed SD (mV), mean | SNR range across seeds (dB), median / mean |
| --- | --- | --- | --- |
| clean printout (02) | 9 of 10 | 0.0001 | 0.00 / 0.05 |
| colour scan (04) | 7 of 10 | 0.0012 | 0.00 / 0.11 |
| phone photo (06) | 4 of 10 | 0.0050 | 0.03 / 0.26 |
| crumpled paper (10) | 3 of 10 | 0.0038 | 0.14 / 0.16 |
| all 40 | 23 of 40 | 0.0025 | 0.00 / 0.14 |

- Every seed gave output for every image; the rerun matched the first session exactly (8 of 8, max difference 0 mV).
- The spread grows with image damage, but stays tiny next to the tool's own error (a phone photo scores about 1 dB SNR
  on the probe), and it does not track that error: several of the worst images (below 1 dB) come out identical
  under every seed (figure). A difference of a few microvolts cannot tell a good digitisation from a bad one.
- **For Paper 1:** seed resampling of this tool is ruled out as the digitisation-doubt source (as the probe suggested).
  The pilot's arm 4 must use test-time augmentation of the image, the segmentation's own probabilities, or
  disagreement between digitisers. The benchmark itself is unchanged: its tables use seed 42 only.

## 15 Dec 2026: Training with wander: robust, but not adopted under the pre-registered rule

Light model (resnet1d_wang x5) retrained with simulated wander (half the training records; 1-3 slow components,
per-lead strength, drift, up to 2.5 mV) vs the served one, PTB-XL fold 10 through the serving path, held-out wander
(one 0.15-0.4 Hz sinusoid in all leads). `results/wander_training.json`.

| Wander | 0 | 0.5 mV | 1 mV | 2 mV | 4 mV |
| --- | --- | --- | --- | --- | --- |
| served | **0.918** | 0.896 | 0.849 | 0.761 | 0.651 |
| wander-trained | 0.912 | **0.911** | **0.910** | **0.908** | **0.904** |

- Robustness: AUC drop at 2 mV 0.158 -> 0.004 (about 97% less harm); rule 2 passes easily.
- Clean cost: -0.006 macro AUC (paired 95% CI -0.009 to -0.003); rule 1 (>= -0.002) fails. **Not adopted.** The rule was
  fixed before the result and is not changed after it.
- Next, with its own pre-registered rule: route by wander (wander-trained models only when the quality check finds
  wander), or average both ensembles.

## 15 Dec 2026: Acute coronary syndrome against angiography (Chongqing ACS): not something to claim

3000 labelled records (fixed random sample, Figshare 29925314, CC0), every patient angiographed; 98% answered.
Scores fixed beforehand from PTB-XL statements (highest probability in a group). `results/external/external_chongqing.json`.

| Angiographic label (positives) | any infarct | injury (INJ*) | ischaemia/ST | combined |
| --- | --- | --- | --- | --- |
| STEMI (245) | **0.85** | 0.73 | 0.55 | 0.82 |
| Acute MI (463) | 0.76 | 0.74 | 0.62 | 0.77 |
| Occlusion MI (187) | 0.75 | 0.69 | 0.63 | 0.76 |
| NSTEMI (218) | 0.62 | 0.70 | 0.68 | 0.66 |
| Unstable angina (1015) | 0.45 | 0.45 | 0.47 | 0.44 |

- PTB-XL has no STEMI statement and its infarct statements are mostly old infarcts; acute "injury" statements had
  2-22 test positives. So this is a model not trained for the question: it ranks STEMI moderately (0.85), NSTEMI
  weakly, unstable angina not at all (expected: among suspected ACS, UA has no specific ECG pattern).
- The product must not be presented as detecting acute coronary syndrome or occlusion MI. That needs training on
  angiography-labelled data (this dataset's labelled split is CC0: a candidate for a dedicated model later).

## 15 Dec 2026: Rankings transfer across hospitals, operating points do not; measured statements beat the classifier

CODE-test (827 ECGs, cardiologist gold standard; prevalence 1.6-4.5% per statement). Served-product probabilities
saved per record (`E:/chandan/.tools/data-ext/code-test/served_probs.npz`, local).

- **Operating points do not transfer.** Despite AUC 0.97-0.998, PTB-XL-fitted cut-offs give F1 0.50-0.81 (mean 0.67)
  vs cardiologists 0.83-1.0; conformal "likely" calls at any wrong-"likely" rate peak at F1 0.65.
- **Label-free prior correction (Saerens EM) fails**: it drove the estimated prevalence of 1AVB, AF and SB to zero
  (mean F1 0.67 -> 0.34). The scores themselves shift (calibration shift), not only prevalence.
- **Site calibration barely helps**: cut-offs fitted on 100/200/400 labelled site ECGs, scored on the rest
  (20 random splits): mean F1 0.67 / 0.68 / 0.70.
- **Ceiling**: the best F1 any cut-off could reach on these scores (chosen with hindsight) is 0.66-0.86. At 2-4%
  prevalence an AUC of 0.97-0.99 is not enough for cardiologist-level calls: AUC flatters.
- **Measured statements beat the classifier.** Definitions applied to the learned-delineation measurements, no model:
  1AVB as PR > 200 ms: F1 0.80 (sens 0.93) vs the model's 0.50 (ceiling 0.66) and cardiologists 0.83/0.93;
  sinus tachycardia as HR > 100 and not AF: F1 0.89 vs 0.76 (ceiling 0.84), cardiologists 0.90/0.93.
  Sinus bradycardia depends on the convention: CODE's labels match HR < 50 (F1 0.69; HR < 60 gives 0.21), and the
  model does better there (0.71, ceiling 0.81).
- Product consequence: report measurement-defined statements (1AVB, rate statements, long QT) from the validated
  measurements with the definition shown, and keep the classifier for morphology. Paper consequence: report
  operating-point metrics under shift, not only AUC.

## 14 Dec 2026: CODE-test, CinC 2011 quality, ISP expert boundaries (local, served product)

`results/external/extra_evals.json`.

**CODE-test (Brazil, 827 ECGs, cardiologist gold standard, 6 statements).** Ranking is excellent: macro AUC 0.988
(every statement 0.97-0.998); 98% answered; 539 of 827 are 7 s long and went to the light model. **The calls are too
cautious here**: "likely" sensitivity 0.11 (1AVB) to 0.67 (LBBB), PPV 0.41-1.0, F1 0.19-0.74, against the
dataset's cardiologists (F1 0.83-1.0), residents (0.78-0.95) and students (0.71-0.93). The 0.5% wrong-"likely" setting
fitted on PTB-XL leaves most true findings at "can't tell" on a population with different prevalence. A real cost of
the per-ECG promise; Paper 1 has to address calibration of the calls under population shift, not only of the
probabilities.

**CinC 2011 set A (998 recordings judged acceptable/unacceptable for interpretation).** The quality gate separates
them with AUC 0.93; the product declined 60% of unacceptable recordings and 1.3% of acceptable ones (15.7% of
acceptable ones get a caution or decline). 15 unacceptable recordings passed as "good".

**ISP delineation (475 ECGs, two cardiologists).** Learned beats classical on every interval (paired 95% CI of the
difference excludes 0): PR median error 9.2 vs 16.0 ms (95% vs 75% within 20 ms), QT 18.8 vs 38.0 ms (57% vs 19%),
QRS 22.5 vs 29.0 ms. Most of the QRS error is a constant offset (bias -22 ms learned, -28 ms classical): these
cardiologists mark QRS about 22 ms wider than the GE 12SL convention both methods follow, a definitional difference,
not noise. Worth reporting both references in the paper.

## 14 Dec 2026: External validation of the served product (3 countries' hospitals, no retraining)

3000 records per dataset (fixed random sample), each read exactly as an upload and routed to the bundle that can
read it; 19 PTB-XL statements map to the Challenge SNOMED labels. `results/external/external_served.json`.

| Dataset | Answered | Macro AUC, answered (all records) | Wrong "likely" / missed per ECG (mapped statements) |
| --- | --- | --- | --- |
| Georgia, US | 98.7% | 0.875 (0.877) | 0.09 / 0.27 |
| CPSC 2018, China | 99.3% | 0.934 (0.933) | 0.25 / 0.17 |
| Chapman-Shaoxing, China | 96.5% | 0.910 (0.906) | 0.24 / 0.25 |
| Ningbo, China (added 15 Dec) | 95.5% | 0.913 (0.909) | 0.25 / 0.26 |
| SPH Shandong, China (added 15 Dec; AHA codes mapped) | 99.4% | **0.950** (0.950) | 0.12 / 0.18 |

Five hospitals, 15,000 records: macro AUC 0.875-0.950. Best carried over: rhythm and conduction (SPH: AF 1.000, 1AVB
0.997, RBBB 0.997, PVC 0.990). Weakest everywhere: convention-dependent statements (IVCD 0.52 at Ningbo and 0.61 at
Chapman; incomplete RBBB 0.84 and "normal ECG" 0.82 at SPH; low voltage 0.66-0.94).

- **Declining does not flatter the numbers**: AUC over all records (probabilities even where the quality gate
  declined) is within 0.004 of the answered records. The gate declined 0.7-3.5%, all for recording quality.
- Rhythm and conduction carry over well: AF 0.92-0.99, LBBB 0.91-0.99, RBBB 0.94-0.99, sinus tachycardia 0.99,
  1st-degree AV block 0.95-0.97.
- What does not: low QRS voltage (0.66-0.71), long QT in Georgia (0.70), inverted T in Georgia (0.66), IVCD in
  Chapman (0.61). These are threshold- and definition-dependent statements whose labelling differs between
  institutions as much as the signals do; worth a careful look before claiming either way.
- The wrong-"likely" rate stays under the PTB-XL promise abroad (0.09-0.25 per ECG on 19 statements).
- Ningbo was not found in the attached Kaggle copy; three datasets, 9000 records.

## 14 Dec 2026: Per-statement guarantees do not add up: "can't tell" must be set per record

Class-conditional conformal calls per statement (fit on fold 9), combined model, PTB-XL fold 10 (2198 records,
71 statements, 2.77 true statements per record). `registry/ptbxl71-*/bundle.json` -> conformal.test_per_record.

| Error rates per statement (miss / wrong "likely") | Wrong "likely" per ECG | Right "likely" | Missed | Can't tell | ECGs with any wrong "likely" |
| --- | --- | --- | --- | --- | --- |
| 0.10 / 0.10 (one rate both ways) | **5.94** | 2.30 | 0.25 | 23.0 | 82% |
| 0.10 / 0.005 (served) | **0.28** | 0.72 | 0.27 | 30.1 | 20% |

- With one alpha for both errors, about 70% of all "likely" calls were wrong: each statement keeps its promise
  (at most 10% of the records without it are called "likely"), but every record lacks almost all 71 statements, so
  the false "likely" calls add up to about 6 per ECG.
- Splitting the two error rates fixes it. A miss rate of 10% applies only to the ~3 true statements per record;
  a wrong-"likely" rate of 0.5% per statement bounds the expected number of wrong "likely" calls per ECG by
  71 x 0.005 = 0.36 (measured 0.28). The price is more "can't tell" (30 statements per ECG), which the product
  page has to present well (likely first, then the strongest "can't rule out").
- This is the design question at the heart of Paper 1 (abstention that a reader can trust): the guarantee has to be
  stated at the level the reader experiences, the whole ECG, not per label.

## 14 Dec 2026: 71 statements, a foundation model plus small CNNs, learned wave boundaries

PTB-XL "all" task (71 statements), official folds, test fold 10, 95% bootstrap CIs. `results/ptbxl71/`.

| Model | Test macro AUC | Single seeds |
| --- | --- | --- |
| ECGFounder, fine-tuned (500 Hz) | 0.930 (0.920-0.940) | one run |
| xresnet1d101 x5 | 0.924 (0.914-0.936) | 0.915-0.926 |
| resnet1d_wang x5 (11 MB) | 0.918 (0.909-0.932) | 0.911-0.916 |
| lead-presence-aware resnet1d_wang x2 | 0.907; printout 0.898, limb leads 0.881, lead I 0.847 | 0.904, 0.907 |
| **ECGFounder + resnet1d_wang x5** (best on fold 9 of all combinations, 0.9465) | **0.939** | |

- **A foundation model and small CNNs make different mistakes**: averaging calibrated probabilities beats the best
  single model by about 0.009 macro AUC, and ECGFounder + the 11 MB ensemble does as well as ECGFounder +
  xresnet1d101 (0.9386 vs 0.9390). The light ensemble adds diversity, not size. (Served-path numbers with CIs and a
  paired test come with the bundles.)
- Calibration error is about 0.005 after per-statement temperature for every model.

**Learned wave boundaries, PTB-XL fold 10 vs GE 12SL** (2198 records; `results/delineation/` on the merged branch).
Targets fixed beforehand: QT median error <= 15 ms and >= 60% within 20 ms; QRS <= 6 ms and >= 80% within 10 ms;
PR <= 8 ms. All met:

| Interval | Learned: median error, within tolerance (all records) | Classical |
| --- | --- | --- |
| QT | 3.8 ms, 93.9% | 28 ms, 24.7% (and missing on 30% of records) |
| QRS | 2.6 ms, 96.1% | 6.0 ms, 72.8% |
| PR | 3.6 ms, 96.9% | 8.0 ms, 85.5% |

- On the same records (paired), learned beats classical by 22-26 ms on QT (95% CI), 3.3-3.7 ms on QRS, 4.2-4.6 ms on
  PR. Against Uni-G, an independent reference never used in training: QT 4.8, QRS 3.3, PR 3.4 ms.
- "P waves present" agrees with 12SL's P detection on 97.9% of records.
- The hybrid (fall back to classical when uncertain) never helped on fold 9, so it serves the learned values.
- The RBBB demo: learned QRS 133 ms vs 12SL 136; the classical method alone said 216 (onset inside the P wave).

**Baseline wander: a 0.5 Hz high-pass is not the fix on 71 statements.** On the 5 superclasses (pilot models) a
0.5 Hz high-pass before the model removed nearly all of wander's harm (0.5 mV: AUC drop 0.018 -> 0.0005; 2 mV:
0.116 -> 0.009) at no cost on clean records (`results/quality_gate_vs_model_highpass.json`). On the 71 statements,
through the serving path, the same filter **costs 0.003 macro AUC on clean records** (resnet1d_wang x5: 0.9183 raw vs
0.9153 filtered), concentrated where the low frequencies carry the diagnosis: ST depression -0.031, low T -0.028,
long QT -0.027, inverted T -0.015, non-specific ST -0.013 (and PAC/SVARR). A 0.5 Hz high-pass distorts the ST
segment, the reason diagnostic ECG standards use 0.05 Hz. The superclasses hide this. Served models read raw input;
the fix for wander is to train with wander (to do). The gate as a detector of a changed reading, per record: AUC
0.66; it refuses 34% of records whose reading did not change.

**Limb-electrode swap check, PTB-XL fold 10** (threshold chosen on folds 1-8): sinus rhythm, 89% of left/right arm
and 84% of right arm/left leg swaps caught, false alarms 0.5% (95% upper 1.0%); other rhythms 4.7% false alarms; it
cannot work without P waves (AF catches 8%). `results/lead_reversal.json`.

**Digitiser (Open-ECG-Digitizer, 100 D0 images of fold-10 records):** median SNR clean renders 18.5-20 dB, scans
7 dB, crumpled or stained paper 8 dB, photos of a monitor 5.7 dB, phone photos 1.8 dB. Seeds give bit-identical
outputs. (Branch `feat/digitiser-bench`.)

## 12 Dec 2026: ECG-Image-Database D0 images are PTB-XL records from every fold

D0's record IDs are PTB-XL ecg_ids: D0_000022's signal equals PTB-XL 00022_hr sample for sample (max difference 0).
Of D0's 977 records, 779 are in PTB-XL training folds 1-8, 88 in fold 9 and 110 in fold 10 (listed from the Kaggle
copy of the database, folds from ptbxl_database.csv).

- Any diagnostic number on D0 images from a PTB-XL-trained model must use only the 110 fold-10 records (fold 9's 88
  for choices), or it partly measures memorised training signals. Digitiser signal-quality numbers (SNR) on all 977
  are fine but should say so. Worth checking how published image-ECG work on D0 handled this.
- 110 records x 12 image variants is small: confidence intervals on fold-10-only results will be wide; D1 (Emory)
  and D2 (Akershus) have no PTB-XL overlap and give external checks.
- The digitiser benchmark (`feat/digitiser-bench`) samples D0 from fold 10 only and records each row's fold.

## 12 Dec 2026: The quality gate guards against the wrong things (gate vs real model harm)

PTB-XL fold 10 (2158 records), damage added at 500 Hz, quality gate judged at 500 Hz, two pilot superdiagnostic
models (resnet1d_wang, inception1d; ensemble mean) read the same records after the API's 500 -> 100 Hz resampling.
"Harmful" = macro AUC drop > 0.01 from clean (0.9334). `results/quality_gate_vs_model.json`,
`results/figures/quality/gate_vs_model_harm.png`. The gate agrees with harm on 13 of 23 damage levels (56.5%).

| Damage | Where the model is hurt (AUC drop > 0.01) | What the gate does |
| --- | --- | --- |
| White noise | 0.3 mV (0.017); at 0.1 mV only 0.0015 | refuses 53% at 0.1 mV, 97% at 0.2 mV |
| Mains 50 Hz | 0.6 mV (0.010); at 0.3 mV 0.0018 | refuses 91% at 0.3 mV |
| Muscle (20-150 Hz) | never (0.0012 at 0.4 mV) | refuses 79% at 0.2 mV, 99% at 0.4 mV |
| Baseline wander | **already at 0.5 mV (0.018); 1 mV 0.060; 2 mV 0.116; 4 mV 0.197** | **refuses 0-0.1% up to 2 mV**, 26% at 4 mV |
| Leads off | 2 leads (0.016) | warns; refuses from 3 leads |

- **The gate is too strict on high-frequency noise and blind to the damage that matters most.** Muscle-band and
  mains noise mostly vanish in the 100 Hz resampling the model reads, yet the gate refuses on them; baseline wander,
  which the gate was designed never to refuse on its own, is the most harmful damage tested.
- Why wander hurts: the models were trained on unfiltered PTB-XL signals and see wander as signal. Open question
  (job queued): does a 0.5 Hz high-pass before the model undo the harm, and what does it cost on clean records? That
  decides whether the fix is preprocessing or the gate.
- Caveat: levels are averages over records; the gate decides per record, so "agreement" here compares a gate share
  with a population-level harm. A per-record harm analysis would sharpen this.
- For Paper 2 (does signal quality predict diagnostic fidelity?): a first, direct "no" for a hand-set gate.

## 12 Dec 2026: "Can't tell" with a guarantee, first numbers (pilot, 5 superclasses)

Class-conditional (Mondrian) split conformal prediction per statement, fitted on fold 9 after per-statement
temperature scaling, reported on test fold 10 (2158 records); one resnet1d_wang (seed 0).
`results/pilot/conformal_superdiagnostic.json`, `results/pilot/figures/conformal/`.

| alpha | can't tell, per class | confident calls right | lowest class coverage (should be >= 1 - alpha) |
| --- | --- | --- | --- |
| 0.01 | 49-75% | 97-99% | 0.981 (STTC positives) |
| 0.05 | 22-39% | 92-94% | 0.925 (CD positives) |
| 0.10 | 6-14% | 88-90% | 0.871 (CD positives) |

- **The cost of honesty is steep at strict settings**: one model, 5 classes, and already a quarter of records get
  "can't tell" at alpha 0.05. An ensemble and the 71-statement model should narrow this; it is the number Paper 1 has
  to move.
- **Coverage held for 4 of 5 classes; conduction-disturbance positives fell 2-4 points short at every alpha.** The same
  direction at every level suggests the fold-10 CD positives are a little harder than fold 9's, not chance (binomial
  SD about 0.013 at n = 496). The guarantee assumes exchangeable folds; a real shift shows up first in exactly this
  table. Worth a sentence in Paper 1 and a per-class check whenever a bundle is rebuilt.
- Empty prediction sets (neither label conforms, about alpha of records even for separable classes) get the nearer
  label; this keeps the guarantee, because filling a set only adds labels, and avoids needless "can't tell".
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
Contact sheet: `E:/chandan/.tools/kaggle/cardiosense/out-thumbs/sheet.jpg` (local).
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

## 11 Dec 2026: audit of the original system (local reruns, `E:\chandan\.tools\cardiosense-audit`)

- With no ECG uploaded, the old app fed a flat line that the model scores 96% abnormal; 69 of 82 healthy UCI test
  patients came out "Disease".
- The web form encoded chest pain 0-3 and thalassemia 1-3; the model learned 1-4 and 3/6/7. Sensitivity fell from 0.90
  to 0.57 and AUC from 0.93 to 0.80.
- The UCI clinical model falls from AUC 0.93 (random split) to 0.71-0.86 when a whole hospital is held out; the
  "missing value" flags mostly identify the hospital (hospital name alone gives AUC 0.74).
