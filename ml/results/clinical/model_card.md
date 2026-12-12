# Model card: CardioSense Clinical Risk Lab (Points score (6 core features))

Generated from `clinical_lab.json` (code commit `046717b`, 2026-12-12T11:45:55+00:00). Every number below is read from that file.

## Intended use

- **Education and research demo only. Not a medical device.** It must not be used to diagnose, rule out or triage heart disease, or to make any decision about a person's care.
- It shows how a classical risk model is built and, more importantly, how its performance changes when it meets a hospital it has never seen.
- It is separate from CardioSense's ECG analysis and is not combined with it.

## Data

UCI Heart Disease, processed files of 4 hospitals (Janosi et al. 1988), CC BY 4.0. Outcome: any angiographic disease (num > 0, i.e. > 50% narrowing in any major vessel).

| Hospital | Patients | With disease | Men |
| --- | --- | --- | --- |
| Cleveland Clinic Foundation | 303 | 46% | 68% |
| Hungarian Institute of Cardiology, Budapest | 293 | 36% | 73% |
| University Hospitals Zurich and Basel | 123 | 93% | 92% |
| VA Medical Center, Long Beach | 199 | 74% | 97% |
| **All** | 918 | 55% | 79% |

- 920 rows read; exact duplicates dropped: hungarian row 103, va row 188. Ages 28-77. Cholesterol 0 recoded as missing in 172 rows (resting blood pressure 0: 1).
- Patients referred for angiography in the 1980s. Missingness differs sharply by hospital (figure `missingness_by_hospital`); not recorded for half or more of a hospital's patients: chol (Switzerland 100%); fbs (Switzerland 61%); slope (Hungary 65%, VA Long Beach 51%); ca (Hungary 99%, Switzerland 96%, VA Long Beach 99%); thal (Hungary 90%, VA Long Beach 83%).

## How it was tested

- **cv**: repeated stratified 5-fold CV, 10 repeats, all rows; metrics = mean over repeats of metrics on pooled out-of-fold predictions
- **loho**: train on 3 hospitals, test on the 4th; mean_* = mean of the 4 per-hospital values
- **pooled_vs_within**: a pooled AUC over several hospitals also rewards telling the hospitals apart (their disease rates differ from 36% to 93%); compare LOHO mean_auc with the CV mean_auc_over_hospitals, which is measured the same way
- **ci**: 95% percentile bootstrap over patients, 1000 resamples (test-sample uncertainty only)
- **threshold**: Youden on inner 5-fold out-of-fold predictions within the training data
- **calibration**: CalibratedClassifierCV(method, cv=inner 5-fold, ensemble=False) within the training data
- All preprocessing (imputation, scaling, one-hot encoding, missing flags) is fitted inside each training set only. Hyperparameters were fixed in advance, not tuned.

## Performance by protocol (uncalibrated AUC, 95% CI)

| Model | Random CV, pooled | Random CV, within hospital (mean of 4) | Hospital held out (mean of 4) | Cost of a new hospital |
| --- | --- | --- | --- | --- |
| Logistic regression, 13 features + missing flags | 0.900 (0.878-0.918) | 0.815 (0.759-0.870) | 0.811 (0.745-0.869) | -0.005 |
| Logistic regression, 13 features | 0.879 (0.855-0.900) | 0.818 (0.763-0.871) | 0.803 (0.742-0.860) | -0.014 |
| Logistic regression, 8 core features | 0.873 (0.848-0.893) | 0.815 (0.751-0.869) | 0.806 (0.738-0.865) | -0.009 |
| Random forest, 13 features + missing flags | 0.895 (0.873-0.914) | 0.815 (0.749-0.871) | 0.812 (0.742-0.865) | -0.004 |
| Random forest, 13 features | 0.882 (0.860-0.903) | 0.817 (0.753-0.868) | 0.807 (0.742-0.863) | -0.009 |
| Random forest, 8 core features | 0.866 (0.841-0.889) | 0.810 (0.748-0.861) | 0.812 (0.747-0.865) | +0.002 |
| Gradient boosting (HistGB), 13 features + missing flags | 0.891 (0.868-0.910) | 0.804 (0.738-0.859) | 0.790 (0.724-0.850) | -0.014 |
| Gradient boosting (HistGB), 13 features | 0.883 (0.861-0.903) | 0.807 (0.749-0.859) | 0.780 (0.717-0.836) | -0.027 |
| Gradient boosting (HistGB), 8 core features | 0.861 (0.836-0.884) | 0.799 (0.740-0.852) | 0.798 (0.738-0.850) | -0.001 |
| Points score (6 core features) **(shipped)** | 0.871 (0.846-0.892) | 0.814 (0.742-0.869) | 0.808 (0.729-0.868) | -0.006 |

The pooled random-split number is what the original CardioSense model was judged by. It is inflated: over several hospitals pooled, a model also scores by telling the hospitals apart, and their disease rates range from 36% to 93%. Measured the same way (AUC within each hospital, mean of 4), the cost of meeting a hospital the model has never seen is the last column. The held-out number is the honest estimate for a new setting.

## Which model ships, and why

```
Rule fixed before looking at results:
1. no *_flags model: on the web form 'missing' means 'the person didn't type it', not 'this hospital didn't
   record it', so the flags would carry the wrong meaning (and they mostly encode the hospital);
2. rank by mean per-hospital leave-one-hospital-out AUC (uncalibrated);
3. among those within `tolerance` of the best, take the simplest (SIMPLICITY order);
4. calibration: the method with the lowest mean per-hospital LOHO Brier score.
```

- Best mean leave-one-hospital-out AUC among models without flags: **rf_core** (0.812); within 0.01 of it: points, lr_core, lr_all, rf_core, rf_all.
- Shipped: **Points score (6 core features)** with **uncalibrated** calibration (mean per-hospital Brier: uncalibrated 0.1603, sigmoid (Platt) 0.1619, isotonic 0.1656).
- Refitted on all 918 patients. Features used: age, sex, cp, exang, oldpeak, thalach. Youden threshold (from inner out-of-fold predictions): 0.540.
- Caveat: the choice was made on the leave-one-hospital-out results, so the shipped model's numbers there are slightly optimistic; no untouched fifth hospital remains.

## Shipped model by held-out hospital (uncalibrated)

| Held-out hospital | n (disease) | AUC | Sensitivity | Specificity | Brier | ECE | Mean predicted vs observed | Calibration-in-the-large |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cleveland | 303 (139) | 0.886 (0.847-0.921) | 0.871 (0.812-0.923) | 0.707 (0.639-0.778) | 0.140 (0.119-0.164) | 0.064 (0.056-0.119) | 0.52 vs 0.46 | -0.44 (-0.73--0.15) |
| Hungary | 293 (106) | 0.861 (0.814-0.903) | 0.726 (0.639-0.814) | 0.834 (0.783-0.886) | 0.161 (0.135-0.185) | 0.131 (0.098-0.180) | 0.49 vs 0.36 | -0.87 (-1.18--0.55) |
| Switzerland | 123 (115) | 0.743 (0.473-0.954) | 0.687 (0.602-0.769) | 0.750 (0.400-1.000) | 0.162 (0.125-0.199) | 0.271 (0.224-0.324) | 0.66 vs 0.93 | 2.53 (1.83-3.57) |
| VA Long Beach | 199 (148) | 0.740 (0.663-0.817) | 0.784 (0.716-0.852) | 0.569 (0.436-0.702) | 0.178 (0.143-0.215) | 0.106 (0.073-0.173) | 0.71 vs 0.74 | 0.29 (-0.20-0.77) |

Same model, AUC within each hospital: random CV (that hospital's patients were also in training) vs held out (never seen):

| Hospital | Random CV | Held out |
| --- | --- | --- |
| Cleveland | 0.883 (0.845-0.917) | 0.886 (0.847-0.921) |
| Hungary | 0.879 (0.834-0.918) | 0.861 (0.814-0.903) |
| Switzerland | 0.752 (0.498-0.946) | 0.743 (0.473-0.954) |
| VA Long Beach | 0.740 (0.660-0.817) | 0.740 (0.663-0.817) |

Random CV, same model and calibration, all patients: AUC 0.871 (0.846-0.892), sensitivity 0.781 (0.746-0.813), specificity 0.778 (0.742-0.813), Brier 0.143 (0.130-0.157), ECE 0.032 (0.032-0.059).

ECE intervals: 106 of 120 held-out-hospital intervals reach further above the point value than below it. Resampling noise adds apparent miscalibration, so treat ECE intervals as rough and read the reliability figures.

Calibration-in-the-large is the intercept a in logit(observed) = a + logit(predicted): 0 is right on average, positive means the model predicts too little risk for that hospital.

### Calibration methods compared (leave one hospital out, mean of 4 hospitals)

| Model | Method | Mean AUC | Mean Brier |
| --- | --- | --- | --- |
| Logistic regression, 13 features + missing flags | uncalibrated | 0.811 (0.745-0.869) | 0.1554 (0.1404-0.1706) |
| Logistic regression, 13 features + missing flags | sigmoid (Platt) | 0.811 (0.745-0.869) | 0.1557 (0.1413-0.1702) |
| Logistic regression, 13 features + missing flags | isotonic | 0.809 (0.745-0.866) | 0.1552 (0.1398-0.1706) |
| Logistic regression, 13 features | uncalibrated | 0.803 (0.742-0.860) | 0.1787 (0.1617-0.1951) |
| Logistic regression, 13 features | sigmoid (Platt) | 0.803 (0.742-0.860) | 0.1792 (0.1629-0.1949) |
| Logistic regression, 13 features | isotonic | 0.800 (0.736-0.857) | 0.1845 (0.1678-0.2009) |
| Logistic regression, 8 core features | uncalibrated | 0.806 (0.738-0.865) | 0.1622 (0.1467-0.1782) |
| Logistic regression, 8 core features | sigmoid (Platt) | 0.806 (0.738-0.865) | 0.1625 (0.1472-0.1782) |
| Logistic regression, 8 core features | isotonic | 0.803 (0.734-0.862) | 0.1666 (0.1507-0.1826) |
| Random forest, 13 features + missing flags | uncalibrated | 0.812 (0.742-0.865) | 0.1788 (0.1669-0.1904) |
| Random forest, 13 features + missing flags | sigmoid (Platt) | 0.812 (0.742-0.865) | 0.1734 (0.1586-0.1881) |
| Random forest, 13 features + missing flags | isotonic | 0.806 (0.735-0.860) | 0.1726 (0.1581-0.1878) |
| Random forest, 13 features | uncalibrated | 0.807 (0.742-0.863) | 0.1777 (0.1644-0.1903) |
| Random forest, 13 features | sigmoid (Platt) | 0.807 (0.742-0.863) | 0.1772 (0.1607-0.1929) |
| Random forest, 13 features | isotonic | 0.805 (0.739-0.858) | 0.1818 (0.1654-0.1973) |
| Random forest, 8 core features | uncalibrated | 0.812 (0.747-0.865) | 0.1671 (0.1529-0.1804) |
| Random forest, 8 core features | sigmoid (Platt) | 0.812 (0.747-0.865) | 0.1672 (0.1516-0.1820) |
| Random forest, 8 core features | isotonic | 0.807 (0.742-0.861) | 0.1685 (0.1531-0.1837) |
| Gradient boosting (HistGB), 13 features + missing flags | uncalibrated | 0.790 (0.724-0.850) | 0.1810 (0.1652-0.1970) |
| Gradient boosting (HistGB), 13 features + missing flags | sigmoid (Platt) | 0.790 (0.724-0.850) | 0.1805 (0.1659-0.1952) |
| Gradient boosting (HistGB), 13 features + missing flags | isotonic | 0.787 (0.719-0.847) | 0.1846 (0.1686-0.2003) |
| Gradient boosting (HistGB), 13 features | uncalibrated | 0.780 (0.717-0.836) | 0.1878 (0.1708-0.2043) |
| Gradient boosting (HistGB), 13 features | sigmoid (Platt) | 0.780 (0.717-0.836) | 0.1867 (0.1711-0.2019) |
| Gradient boosting (HistGB), 13 features | isotonic | 0.781 (0.722-0.835) | 0.1888 (0.1725-0.2044) |
| Gradient boosting (HistGB), 8 core features | uncalibrated | 0.798 (0.738-0.850) | 0.1734 (0.1566-0.1897) |
| Gradient boosting (HistGB), 8 core features | sigmoid (Platt) | 0.798 (0.738-0.850) | 0.1742 (0.1588-0.1890) |
| Gradient boosting (HistGB), 8 core features | isotonic | 0.800 (0.738-0.852) | 0.1753 (0.1600-0.1910) |
| Points score (6 core features) | uncalibrated | 0.808 (0.729-0.868) | 0.1603 (0.1445-0.1757) |
| Points score (6 core features) | sigmoid (Platt) | 0.808 (0.729-0.868) | 0.1619 (0.1456-0.1780) |
| Points score (6 core features) | isotonic | 0.806 (0.726-0.866) | 0.1656 (0.1497-0.1821) |

## The hospital shortcut

- Hospital name alone predicts disease with AUC 0.705 (0.672-0.734) (random CV).
- The missing-value flags alone: AUC 0.746 (0.716-0.775) on random CV, but 0.617 (0.569-0.656) (mean) when the hospital is held out: Cleveland 0.494 (0.477-0.509), Hungary 0.712 (0.651-0.771), Switzerland 0.630 (0.486-0.769), VA Long Beach 0.633 (0.550-0.720).
- The flags name the hospital correctly for 0.845 (0.821-0.866) of patients (balanced accuracy 0.828; always guessing the largest hospital: 0.330).
- Logistic regression: adding the flags changes AUC by 0.021 (0.012-0.030) on random CV and by +0.007 (mean) leave-one-hospital-out (Cleveland 0.030 (0.006-0.055), Hungary 0.010 (-0.004-0.024), Switzerland -0.023 (-0.056-0.002), VA Long Beach 0.012 (-0.030-0.055)).
- Random forest: adding the flags changes AUC by 0.013 (0.007-0.018) on random CV and by +0.004 (mean) leave-one-hospital-out (Cleveland 0.008 (-0.003-0.020), Hungary -0.001 (-0.014-0.013), Switzerland -0.004 (-0.047-0.050), VA Long Beach 0.015 (-0.009-0.040)).
- Gradient boosting (HistGB): adding the flags changes AUC by 0.008 (0.003-0.012) on random CV and by +0.011 (mean) leave-one-hospital-out (Cleveland 0.027 (0.006-0.050), Hungary 0.007 (-0.008-0.022), Switzerland -0.002 (-0.044-0.036), VA Long Beach 0.011 (-0.011-0.037)).
- Features that act as hospital proxies (missing-rate spread >= 50 points or the feature alone names the hospital with balanced accuracy >= 0.5): chol, fbs, slope, ca, thal.

## Explanations

- Permutation importance on held-out hospitals (drop in AUC, mean of 4): cp 0.109, exang 0.034, oldpeak 0.020, sex 0.014, age 0.003, thalach 0.003.
- For comparison, the original approach (random forest + missing flags), same measure: cp 0.110, exang 0.023, oldpeak 0.009, thalach 0.009, age 0.006, trestbps 0.004 (permuting a column also permutes its missing pattern).
- SHAP for Points score (6 core features): skipped: points score (its points table is the explanation).
- SHAP for Random forest, 8 core features (TreeExplainer, shap 0.46.0, mean |SHAP| on probability, all patients): cp 0.170, exang 0.068, oldpeak 0.068, thalach 0.056, sex 0.052, age 0.051, restecg 0.014, trestbps 0.014.

### Points table

| Finding | Points |
| --- | --- |
| age 45-54 | 1 |
| age 55-64 | 3 |
| age 65+ | 3 |
| male | 4 |
| referred without chest pain (asymptomatic) | 5 |
| angina on exercise | 3 |
| ST depression 1-1.9 mm | 1 |
| ST depression 2+ mm | 4 |
| max heart rate 120-149 | 1 |
| max heart rate < 120 | 2 |

| Total | Probability (what predict() returns) |
| --- | --- |
| 0 | 0.03 |
| 1 | 0.05 |
| 2 | 0.06 |
| 3 | 0.09 |
| 4 | 0.12 |
| 5 | 0.17 |
| 6 | 0.22 |
| 7 | 0.29 |
| 8 | 0.37 |
| 9 | 0.45 |
| 10 | 0.54 |
| 11 | 0.63 |
| 12 | 0.71 |
| 13 | 0.77 |
| 14 | 0.83 |
| 15 | 0.88 |
| 16 | 0.91 |
| 17 | 0.93 |
| 18 | 0.95 |
| 19 | 0.97 |
| 20 | 0.98 |
| 21 | 0.98 |

## Known failure modes

- **Some hospitals are simply harder:** within-hospital AUC is 0.814 on random CV and 0.808 with the hospital held out (mean of 4); lowest on VA Long Beach (0.740 (0.663-0.817) held out). The pooled random-CV AUC (0.871) overstates what a single new hospital should expect.
- **Average risk off where the case mix differs:** largest at Switzerland: predicted 66% on average against 93% observed (calibration-in-the-large 2.53 (1.83-3.57)). Calibration fitted on other hospitals cannot know a new hospital's base rate.
- **Referral population, 1980s:** every patient was sent for angiography because a doctor suspected heart disease. Risks are far higher than in the general population and do not apply to people without symptoms.
- **Mostly men** (79%); ages 28-77. Women and people outside that age range are poorly represented; ages under 18 are refused.
- **Missing inputs:** a missing value is filled with the training median or most common value, which can hide real risk; the prediction lists every filled field as a warning.
- **The outcome is narrow:** > 50% narrowing on angiography; it says nothing about heart attack risk, rhythm problems or heart failure.

## Encoding table (original UCI codes)

The web form may send the form field or the UCI name, with either the label or the code. Anything else is refused with a message.

| Form field | UCI name | Meaning | Values | Required | Note |
| --- | --- | --- | --- | --- | --- |
| `age` | `age` | Age | 18 to 100 years | yes | Adults only: the four studies enrolled ages 28-77. |
| `sex` | `sex` | Sex | 0 = female; 1 = male | yes |  |
| `chest_pain` | `cp` | Chest pain type | 1 = typical angina; 2 = atypical angina; 3 = non-anginal pain; 4 = asymptomatic | yes | UCI code 4 = asymptomatic: referred for angiography without chest pain (for another reason). Codes are 1-4, not 0-3. |
| `resting_bp` | `trestbps` | Resting systolic blood pressure | 60 to 260 mmHg | no | 0 in the source files means 'not recorded'. |
| `cholesterol` | `chol` | Serum total cholesterol | 70 to 800 mg/dl | no | 0 in the source files means 'not recorded' (all of Switzerland). |
| `fasting_blood_sugar_high` | `fbs` | Fasting blood sugar > 120 mg/dl | 0 = no; 1 = yes | no |  |
| `resting_ecg` | `restecg` | Resting ECG | 0 = normal; 1 = st-t wave abnormality; 2 = left ventricular hypertrophy | no |  |
| `max_heart_rate` | `thalach` | Maximum heart rate on exercise test | 50 to 250 bpm | no |  |
| `exercise_angina` | `exang` | Angina brought on by exercise | 0 = no; 1 = yes | no |  |
| `st_depression` | `oldpeak` | ST depression on exercise relative to rest | -5 to 10 mm | no | Negative values (ST elevation) occur in the Swiss and VA data. |
| `st_slope` | `slope` | Slope of the peak exercise ST segment | 1 = upsloping; 2 = flat; 3 = downsloping | no |  |
| `major_vessels` | `ca` | Major vessels coloured by fluoroscopy | 0 to 3 count | no | Recorded almost only at Cleveland. |
| `thallium_scan` | `thal` | Thallium stress scan | 3 = normal; 6 = fixed defect; 7 = reversible defect | no |  |

## Figures

- `figures/missingness_by_hospital.png` (and `.pdf`)
- `figures/auc_cv_vs_loho.png` (and `.pdf`)
- `figures/loho_auc_by_hospital.png` (and `.pdf`)
- `figures/hospital_shortcut.png` (and `.pdf`)
- `figures/reliability_loho_none.png` (and `.pdf`)
- `figures/reliability_loho_sigmoid.png` (and `.pdf`)
- `figures/reliability_loho_isotonic.png` (and `.pdf`)
- `figures/reliability_by_hospital.png` (and `.pdf`)
- `figures/citl_by_hospital.png` (and `.pdf`)
- `figures/permutation_importance.png` (and `.pdf`)
- `figures/shap_beeswarm.png` (and `.pdf`)
