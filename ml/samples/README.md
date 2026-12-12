# Demo ECGs

11 real 12-lead ECGs from PTB-XL fold 10, which no CardioSense model is trained on. 500 Hz, 10 s, millivolts. Formats: WFDB (`.hea` + `.dat`); `make_samples.py --all-formats` adds CSV and JSON.

| File | Cardiologist label | Age | Sex | Quality gate | Heart rate | QRS |
| --- | --- | --- | --- | --- | --- | --- |
| `ptbxl00057_norm` | normal ECG | 26.0 | male | good | 64.8 bpm | 80 ms |
| `ptbxl08215_afib` | atrial fibrillation | 71.0 | female | good | 81.1 bpm | 90 ms |
| `ptbxl00598_clbbb` | complete left bundle branch block | 73.0 | female | good | 73.2 bpm | 146 ms |
| `ptbxl00172_crbbb` | complete right bundle branch block | 62.0 | male | good | 80.9 bpm | 216 ms (check) |
| `ptbxl01391_imi` | inferior myocardial infarction | 59.0 | male | good | 78.1 bpm | 116 ms |
| `ptbxl01014_ami` | anterior myocardial infarction | 78.0 | male | good | 103.8 bpm | 62 ms |
| `ptbxl00271_lvh` | left ventricular hypertrophy | 75.0 | male | usable | 91.9 bpm | 106 ms |
| `ptbxl00218_1avb` | first-degree AV block | 60.0 | male | good | 86.5 bpm | 80 ms |
| `ptbxl00452_pvc` | premature ventricular complexes | 78.0 | male | good | 72.6 bpm | 102 ms |
| `ptbxl01717_pace` | pacemaker | 71.0 | male | usable | 55.6 bpm | 150 ms |
| `ptbxl00318_ndt` | non-diagnostic T-wave abnormality | 56.0 | male | good | 94.3 bpm | 92 ms |

Heart rate and QRS are CardioSense's own measurements, shown as a check that the files read correctly. '(check)' marks a value outside the physiological range: a known measurement failure, not a finding.

For research and demonstration only; not for clinical use.

Source: Wagner, P., Strodthoff, N., Bousseljot, R., Samek, W., & Schaeffter, T. (2022). PTB-XL, a large publicly available electrocardiography dataset (version 1.0.3). PhysioNet. https://doi.org/10.13026/kfzx-aw45 (CC BY 4.0)
